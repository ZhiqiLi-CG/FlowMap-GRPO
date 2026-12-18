from collections import defaultdict
import contextlib
import datetime
import hashlib
import json
import os
from concurrent import futures
from pathlib import Path
import random
import re
import shutil
import sys
import tempfile
import time
from functools import partial
from types import SimpleNamespace

from absl import app, flags
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import ProjectConfiguration, set_seed
from diffusers import AutoencoderKL, SCMScheduler
from diffusers.utils.torch_utils import is_compiled_module
from ml_collections import config_flags
import numpy as np
from peft import LoraConfig, PeftModel, get_peft_model
from PIL import Image, ImageDraw, ImageFont
import torch
from torch.utils.data import DataLoader, Dataset, Sampler
import tqdm
from transformers import CLIPTokenizer, T5TokenizerFast
from transformers.integrations.deepspeed import (
    is_deepspeed_zero3_enabled,
    set_hf_deepspeed_config,
    unset_hf_deepspeed_config,
)
import wandb

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
T2I_DISTILL_ROOT = REPO_ROOT / "third_party" / "T2I-Distill"
sys.path.insert(0, str(T2I_DISTILL_ROOT))

import flow_grpo.prompts
# The sCM GenEval run was trained with flow_grpo/geneval_scorer_scm_legacy.py (see docs/CONSISTENCY.md).
os.environ.setdefault("GENEVAL_SCORER_IMPL", "scm_legacy")
import flow_grpo.rewards
from flow_grpo.diffusers_patch.scm_flux_pipeline_with_logprob import (
    scm_compute_log_prob,
    scm_pipeline_with_logprob,
)
from flow_grpo.diffusers_patch.train_dreambooth_lora_flux import encode_prompt
from flow_grpo.ema import EMAModuleWrapper
from flow_grpo.stat_tracking import PerPromptStatTracker
from model.mmdit_flux import FluxTransformer2DModelTimestepX1GuidanceX1
from model.pipeline import FluxPipeline_sCM
from model.utils import import_model_class_from_model_name_or_path, load_text_encoders


tqdm = partial(tqdm.tqdm, dynamic_ncols=True)

FLAGS = flags.FLAGS
config_flags.DEFINE_config_file("config", "config/base.py", "Training configuration.")
logger = get_logger(__name__)

CHECKPOINT_COMPARE_PROMPTS = [
    (
        'A weathered cave explorer\'s journal page, with the phrase "Lost City Near" '
        "prominently written in faded ink, surrounded by sketches of ancient ruins "
        "and cryptic symbols, under a dim, mystical light."
    ),
    (
        'A realistic photograph of a modern highway scene with a large billboard prominently '
        'displaying the text "Gas Next Exit 2 Miles" against a backdrop of rolling hills '
        "and clear blue sky."
    ),
    (
        'A realistic photo of a tech campus courtyard at night, featuring a glowing '
        '"AI Training Zone" hologram floating in the center, surrounded by futuristic '
        "buildings and greenery, with soft ambient lighting enhancing the futuristic atmosphere."
    ),
]
CHECKPOINT_COMPARE_SEEDS = [42, 43, 44]


class TextPromptDataset(Dataset):
    def __init__(self, dataset, split="train"):
        self.file_path = os.path.join(dataset, f"{split}.txt")
        with open(self.file_path, "r") as f:
            self.prompts = [line.strip() for line in f.readlines()]

    def __len__(self):
        return len(self.prompts)

    def __getitem__(self, idx):
        return {"prompt": self.prompts[idx], "metadata": {}}

    @staticmethod
    def collate_fn(examples):
        return [example["prompt"] for example in examples], [example["metadata"] for example in examples]


class GenevalPromptDataset(Dataset):
    def __init__(self, dataset, split="train"):
        self.file_path = os.path.join(dataset, f"{split}_metadata.jsonl")
        with open(self.file_path, "r", encoding="utf-8") as f:
            self.metadatas = [json.loads(line) for line in f]
            self.prompts = [item["prompt"] for item in self.metadatas]

    def __len__(self):
        return len(self.prompts)

    def __getitem__(self, idx):
        return {"prompt": self.prompts[idx], "metadata": self.metadatas[idx]}

    @staticmethod
    def collate_fn(examples):
        return [example["prompt"] for example in examples], [example["metadata"] for example in examples]


class DistributedKRepeatSampler(Sampler):
    def __init__(self, dataset, batch_size, k, num_replicas, rank, seed=0):
        self.dataset = dataset
        self.batch_size = batch_size
        self.k = k
        self.num_replicas = num_replicas
        self.rank = rank
        self.seed = seed
        self.total_samples = self.num_replicas * self.batch_size
        assert self.total_samples % self.k == 0, (
            f"k can not divide n*b, k{self.k}-num_replicas{self.num_replicas}-batch_size{self.batch_size}"
        )
        self.m = self.total_samples // self.k
        self.epoch = 0

    def __iter__(self):
        while True:
            generator = torch.Generator()
            generator.manual_seed(self.seed + self.epoch)
            indices = torch.randperm(len(self.dataset), generator=generator)[: self.m].tolist()
            repeated_indices = [idx for idx in indices for _ in range(self.k)]
            shuffled_indices = torch.randperm(len(repeated_indices), generator=generator).tolist()
            shuffled_samples = [repeated_indices[i] for i in shuffled_indices]
            per_rank_samples = []
            for rank_index in range(self.num_replicas):
                start = rank_index * self.batch_size
                per_rank_samples.append(shuffled_samples[start : start + self.batch_size])
            yield per_rank_samples[self.rank]

    def set_epoch(self, epoch):
        self.epoch = epoch


def compute_text_embeddings(prompt, text_encoders, tokenizers, max_sequence_length, device):
    with torch.no_grad():
        prompt_embeds, pooled_prompt_embeds, _ = encode_prompt(
            text_encoders, tokenizers, prompt, max_sequence_length
        )
        return prompt_embeds.to(device), pooled_prompt_embeds.to(device)


def calculate_zero_std_ratio(prompts, gathered_rewards):
    prompt_array = np.array(prompts)
    unique_prompts, inverse_indices, counts = np.unique(
        prompt_array,
        return_inverse=True,
        return_counts=True,
    )
    grouped_rewards = gathered_rewards["ori_avg"][np.argsort(inverse_indices)]
    split_indices = np.cumsum(counts)[:-1]
    reward_groups = np.split(grouped_rewards, split_indices)
    prompt_std_devs = np.array([np.std(group) for group in reward_groups])
    zero_std_ratio = np.count_nonzero(prompt_std_devs == 0) / len(unique_prompts)
    return zero_std_ratio, prompt_std_devs.mean()


def create_generator(prompts, base_seed):
    generators = []
    for prompt in prompts:
        digest = hashlib.sha256(prompt.encode()).digest()
        prompt_hash_int = int.from_bytes(digest[:4], "big")
        seed = (base_seed + prompt_hash_int) % (2**31)
        generators.append(torch.Generator().manual_seed(seed))
    return generators


def compute_log_prob(transformer, sample, step_index, config):
    return scm_compute_log_prob(
        transformer,
        sample,
        step_index,
        guidance_scale=config.sample.guidance_scale,
        sigma_data=getattr(config.sample, "sigma_data", 0.5),
    )


def eval(pipeline, test_dataloader, text_encoders, tokenizers, config, accelerator, global_step, epoch, reward_fn, executor, autocast, ema, transformer_trainable_parameters):
    if config.train.ema:
        ema.copy_ema_to(transformer_trainable_parameters, store_temp=True)

    all_rewards = defaultdict(list)
    for test_batch in tqdm(
        test_dataloader,
        desc="Eval: ",
        disable=not accelerator.is_local_main_process,
        position=0,
    ):
        prompts, prompt_metadata = test_batch
        prompt_embeds, pooled_prompt_embeds = compute_text_embeddings(
            prompts,
            text_encoders,
            tokenizers,
            max_sequence_length=config.sample.max_sequence_length,
            device=accelerator.device,
        )
        with autocast():
            with torch.no_grad():
                images, _, _, _, _, _ = scm_pipeline_with_logprob(
                    pipeline,
                    prompt_embeds=prompt_embeds,
                    pooled_prompt_embeds=pooled_prompt_embeds,
                    num_inference_steps=config.sample.eval_num_steps,
                    guidance_scale=config.sample.guidance_scale,
                    output_type="pt",
                    height=config.resolution,
                    width=config.resolution,
                    max_sequence_length=config.sample.max_sequence_length,
                    intermediate_timesteps=1.3 if config.sample.eval_num_steps == 2 else None,
                )
        rewards = executor.submit(reward_fn, images, prompts, prompt_metadata, only_strict=False)
        time.sleep(0)
        rewards, _ = rewards.result()
        for key, value in rewards.items():
            rewards_gather = accelerator.gather(torch.as_tensor(value, device=accelerator.device)).cpu().numpy()
            all_rewards[key].append(rewards_gather)

    last_batch_images_gather = accelerator.gather(torch.as_tensor(images, device=accelerator.device)).cpu().numpy()
    last_batch_prompt_ids = tokenizers[0](
        prompts,
        padding="max_length",
        max_length=256,
        truncation=True,
        return_tensors="pt",
    ).input_ids.to(accelerator.device)
    last_batch_prompt_ids_gather = accelerator.gather(last_batch_prompt_ids).cpu().numpy()
    last_batch_prompts_gather = pipeline.tokenizer.batch_decode(last_batch_prompt_ids_gather, skip_special_tokens=True)
    last_batch_rewards_gather = {}
    for key, value in rewards.items():
        last_batch_rewards_gather[key] = accelerator.gather(torch.as_tensor(value, device=accelerator.device)).cpu().numpy()

    all_rewards = {key: np.concatenate(value) for key, value in all_rewards.items()}
    if accelerator.is_main_process:
        with tempfile.TemporaryDirectory() as tmpdir:
            num_samples = min(15, len(last_batch_images_gather))
            sample_indices = range(num_samples)
            for idx, index in enumerate(sample_indices):
                image = last_batch_images_gather[index]
                pil = Image.fromarray((image.transpose(1, 2, 0) * 255).astype(np.uint8))
                pil = pil.resize((config.resolution, config.resolution))
                pil.save(os.path.join(tmpdir, f"{idx}.jpg"))
            sampled_prompts = [last_batch_prompts_gather[index] for index in sample_indices]
            sampled_rewards = [
                {key: last_batch_rewards_gather[key][index] for key in last_batch_rewards_gather}
                for index in sample_indices
            ]
            eval_metrics = {f"eval_reward_{key}": float(np.mean(value[value != -10])) for key, value in all_rewards.items()}
            eval_record = {
                "step": int(global_step),
                "epoch": int(epoch),
                "num_eval_samples": int(next(iter(all_rewards.values())).shape[0]) if all_rewards else 0,
                **eval_metrics,
            }
            metrics_path = Path(config.save_dir) / "full_eval_metrics.jsonl"
            metrics_path.parent.mkdir(parents=True, exist_ok=True)
            with metrics_path.open("a") as f:
                f.write(json.dumps(eval_record, sort_keys=True) + "\n")
            latest_path = Path(config.save_dir) / "full_eval_latest.json"
            latest_path.write_text(json.dumps(eval_record, indent=2, sort_keys=True) + "\n")

            wandb.log(
                {
                    "eval_images": [
                        wandb.Image(
                            os.path.join(tmpdir, f"{idx}.jpg"),
                            caption=f"{prompt:.1000} | "
                            + " | ".join(f"{key}: {value:.2f}" for key, value in reward.items() if value != -10),
                        )
                        for idx, (prompt, reward) in enumerate(zip(sampled_prompts, sampled_rewards))
                    ],
                    **eval_metrics,
                },
                step=global_step,
            )
    if config.train.ema:
        ema.copy_temp_to(transformer_trainable_parameters)


def _safe_float_tag(value):
    return str(value).replace(".", "p")


def _checkpoint_compare_target(prompt):
    parts = prompt.split("\"")
    return parts[1] if len(parts) > 1 else prompt[:80]


def _save_checkpoint_compare_grid(records, base_images, checkpoint_images, out_path, width, height):
    font = ImageFont.load_default()
    margin = 20
    label_h = 58
    prompt_h = 48
    gap = 16
    row_w = margin * 2 + width * 2 + gap
    row_h = prompt_h + label_h + height + margin
    canvas = Image.new("RGB", (row_w, row_h * len(records)), "white")
    draw = ImageDraw.Draw(canvas)

    for index, rec in enumerate(records):
        y = index * row_h
        draw.text((margin, y + 8), f"Prompt {index} target: {rec['target_text']} | seed {rec['seed']}"[:150], fill="black", font=font)
        y_label = y + prompt_h
        draw.text((margin, y_label + 10), f"Base SCM Flux | OCR reward {rec['base_reward']:.3f}", fill="black", font=font)
        draw.text((margin + width + gap, y_label + 10), f"{rec['checkpoint_name']} | OCR reward {rec['checkpoint_reward']:.3f}", fill="black", font=font)
        y_img = y + prompt_h + label_h
        canvas.paste(base_images[index].resize((width, height)), (margin, y_img))
        canvas.paste(checkpoint_images[index].resize((width, height)), (margin + width + gap, y_img))

    canvas.save(out_path)


def _score_checkpoint_compare_images(images, prompts, skip_ocr):
    if skip_ocr:
        return [0.0 for _ in images]
    from flow_grpo.ocr import OcrScorer

    scorer = OcrScorer(use_gpu=False)
    return [float(value) for value in scorer(images, prompts)]


def _generate_checkpoint_compare_images(pipeline, prompts, seeds, outdir, prefix, height, width, steps, guidance_scale, max_sequence_length, device, force, autocast):
    outdir.mkdir(parents=True, exist_ok=True)
    images = []
    for index, (prompt, seed) in enumerate(zip(prompts, seeds)):
        path = outdir / f"prompt_{index:02d}_{prefix}_seed{seed}.png"
        if path.is_file() and not force:
            image = Image.open(path).convert("RGB")
            logger.info(f"Reusing checkpoint inference image: {path}")
        else:
            generator = torch.Generator(device=device).manual_seed(seed)
            with torch.no_grad():
                with autocast():
                    image, _, _, _, _, _ = scm_pipeline_with_logprob(
                        pipeline,
                        prompt=prompt,
                        height=height,
                        width=width,
                        num_inference_steps=steps,
                        guidance_scale=guidance_scale,
                        num_images_per_prompt=1,
                        generator=generator,
                        output_type="pil",
                        max_sequence_length=max_sequence_length,
                        intermediate_timesteps=1.3 if steps == 2 else None,
                    )
            image = image[0].convert("RGB")
            image.save(path)
            logger.info(f"Saved checkpoint inference image: {path}")
        images.append(image)
    return images


def run_checkpoint_inference(pipeline, transformer, config, accelerator, global_step, autocast):
    infer_cfg = getattr(config, "checkpoint_inference", None)
    if infer_cfg is None or not getattr(infer_cfg, "enabled", False):
        return

    accelerator.wait_for_everyone()
    if global_step == 0 and getattr(infer_cfg, "skip_initial", True):
        accelerator.wait_for_everyone()
        return

    if accelerator.is_main_process:
        checkpoint_name = f"checkpoint-{global_step}"
        height = int(getattr(infer_cfg, "height", getattr(config, "resolution", 512)))
        width = int(getattr(infer_cfg, "width", getattr(config, "resolution", 512)))
        steps = int(getattr(infer_cfg, "steps", config.sample.num_steps))
        guidance_scale = float(getattr(infer_cfg, "guidance_scale", config.sample.guidance_scale))
        max_sequence_length = int(getattr(infer_cfg, "max_sequence_length", config.sample.max_sequence_length))
        force = bool(getattr(infer_cfg, "force", False))
        skip_ocr = bool(getattr(infer_cfg, "skip_ocr", False))
        output_root = Path(getattr(infer_cfg, "output_root", "") or Path(config.save_dir) / "checkpoint_compare")
        run_tag = f"steps{steps}_cfg{_safe_float_tag(guidance_scale)}_seq{max_sequence_length}_scm"
        base_outdir = output_root / f"base_scm_flux_{run_tag}"
        outdir = output_root / f"{checkpoint_name}_{run_tag}"
        metrics_path = outdir / "metrics.json"

        if metrics_path.is_file() and not force:
            logger.info(f"Skipping existing checkpoint inference: {metrics_path}")
        else:
            logger.info(f"Running checkpoint inference for {checkpoint_name}")
            active_transformer = unwrap_model(transformer, accelerator)
            original_transformer = pipeline.transformer
            pipeline.transformer = active_transformer
            pipeline.transformer.eval()
            try:
                disable_adapter = getattr(pipeline.transformer, "disable_adapter", None)
                adapter_context = disable_adapter() if callable(disable_adapter) else contextlib.nullcontext()
                with adapter_context:
                    base_images = _generate_checkpoint_compare_images(
                        pipeline,
                        CHECKPOINT_COMPARE_PROMPTS,
                        CHECKPOINT_COMPARE_SEEDS,
                        base_outdir,
                        "base",
                        height,
                        width,
                        steps,
                        guidance_scale,
                        max_sequence_length,
                        accelerator.device,
                        force,
                        autocast,
                    )
                checkpoint_images = _generate_checkpoint_compare_images(
                    pipeline,
                    CHECKPOINT_COMPARE_PROMPTS,
                    CHECKPOINT_COMPARE_SEEDS,
                    outdir,
                    checkpoint_name,
                    height,
                    width,
                    steps,
                    guidance_scale,
                    max_sequence_length,
                    accelerator.device,
                    force,
                    autocast,
                )
            finally:
                pipeline.transformer = original_transformer
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            base_rewards = _score_checkpoint_compare_images(base_images, CHECKPOINT_COMPARE_PROMPTS, skip_ocr)
            checkpoint_rewards = _score_checkpoint_compare_images(checkpoint_images, CHECKPOINT_COMPARE_PROMPTS, skip_ocr)
            records = []
            for index, prompt in enumerate(CHECKPOINT_COMPARE_PROMPTS):
                records.append(
                    {
                        "prompt_index": index,
                        "target_text": _checkpoint_compare_target(prompt),
                        "seed": CHECKPOINT_COMPARE_SEEDS[index],
                        "base_reward": base_rewards[index],
                        "checkpoint_reward": checkpoint_rewards[index],
                        "checkpoint_name": checkpoint_name,
                        "base_image": str((base_outdir / f"prompt_{index:02d}_base_seed{CHECKPOINT_COMPARE_SEEDS[index]}.png").resolve()),
                        "checkpoint_image": str((outdir / f"prompt_{index:02d}_{checkpoint_name}_seed{CHECKPOINT_COMPARE_SEEDS[index]}.png").resolve()),
                        "prompt": prompt,
                    }
                )

            outdir.mkdir(parents=True, exist_ok=True)
            metrics = {
                "checkpoint": str((Path(config.save_dir) / "checkpoints" / checkpoint_name / "lora").resolve()),
                "height": height,
                "width": width,
                "steps": steps,
                "guidance_scale": guidance_scale,
                "max_sequence_length": max_sequence_length,
                "sigma_data": float(getattr(config.sample, "sigma_data", 0.5)),
                "records": records,
                "mean_base_reward": float(sum(base_rewards) / len(base_rewards)),
                "mean_checkpoint_reward": float(sum(checkpoint_rewards) / len(checkpoint_rewards)),
            }
            metrics_path.write_text(json.dumps(metrics, indent=2))
            grid_path = outdir / "comparison_grid.png"
            _save_checkpoint_compare_grid(records, base_images, checkpoint_images, grid_path, width, height)
            logger.info(f"Saved checkpoint inference metrics: {metrics_path}")
            logger.info(f"Saved checkpoint inference grid: {grid_path}")
            wandb.log(
                {
                    "checkpoint_inference_mean_base_reward": metrics["mean_base_reward"],
                    "checkpoint_inference_mean_checkpoint_reward": metrics["mean_checkpoint_reward"],
                    "checkpoint_inference_grid": wandb.Image(str(grid_path)),
                },
                step=global_step,
            )

    accelerator.wait_for_everyone()


def unwrap_model(model, accelerator):
    model = accelerator.unwrap_model(model)
    return model._orig_mod if is_compiled_module(model) else model


def resolve_resume_checkpoint(resume_from):
    if not resume_from:
        return None
    resume_root = Path(resume_from).expanduser()
    if resume_root.name == "lora":
        resume_root = resume_root.parent
    return resume_root


def checkpoint_lora_path(checkpoint_root):
    checkpoint_root = Path(checkpoint_root)
    lora_path = checkpoint_root / "lora"
    return lora_path if lora_path.is_dir() else None


def get_rng_state():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def set_rng_state(state):
    if not state:
        return
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if torch.cuda.is_available() and state.get("cuda") is not None:
        torch.cuda.set_rng_state_all(state["cuda"])


def ema_state_to_cpu(ema):
    state = ema.state_dict()
    return {
        "decay": state.get("decay"),
        "ema_parameters": [param.detach().cpu() for param in state.get("ema_parameters", [])],
    }


def atomic_torch_save(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp_path)
    os.replace(tmp_path, path)


def save_training_state(save_root, optimizer, epoch, global_step, accelerator, ema, config):
    state_root = Path(save_root) / "training_state"
    state_root.mkdir(parents=True, exist_ok=True)
    atomic_torch_save(get_rng_state(), state_root / f"rng_state_rank{accelerator.process_index}.pt")

    if accelerator.is_main_process:
        config_dict = config.to_dict() if hasattr(config, "to_dict") else dict(config)
        trainer_state = {
            "epoch": epoch,
            "global_step": global_step,
            "optimizer": optimizer.state_dict(),
            "ema": ema_state_to_cpu(ema) if config.train.ema else None,
            "config": config_dict,
        }
        atomic_torch_save(trainer_state, state_root / "trainer_state.pt")


def load_training_state(resume_root, optimizer, accelerator, ema, config):
    state_root = Path(resume_root) / "training_state"
    trainer_state_path = state_root / "trainer_state.pt"
    if not trainer_state_path.is_file():
        logger.warning(f"No trainer_state.pt found under {state_root}; model weights only will be resumed.")
        return 0, 0

    trainer_state = torch.load(trainer_state_path, map_location="cpu", weights_only=False)
    optimizer.load_state_dict(trainer_state["optimizer"])
    base_optimizer = getattr(optimizer, "optimizer", optimizer)
    for param_group in base_optimizer.param_groups:
        param_group["lr"] = config.train.learning_rate
    if config.train.ema and trainer_state.get("ema") is not None:
        ema.load_state_dict(trainer_state["ema"])

    rng_path = state_root / f"rng_state_rank{accelerator.process_index}.pt"
    if not rng_path.is_file():
        rng_path = state_root / "rng_state_rank0.pt"
    if rng_path.is_file():
        set_rng_state(torch.load(rng_path, map_location="cpu", weights_only=False))

    epoch = int(trainer_state.get("epoch", 0))
    global_step = int(trainer_state.get("global_step", 0))
    logger.info(f"Resumed training state from {resume_root}: epoch={epoch}, global_step={global_step}")
    return epoch, global_step


def prune_checkpoints(save_dir, limit):
    if not limit or limit <= 0:
        return
    checkpoints_root = Path(save_dir) / "checkpoints"
    if not checkpoints_root.is_dir():
        return
    checkpoints = []
    for path in checkpoints_root.glob("checkpoint-*"):
        try:
            step = int(path.name.split("-", 1)[1])
        except ValueError:
            continue
        checkpoints.append((step, path))
    checkpoints.sort()
    for _, path in checkpoints[:-limit]:
        shutil.rmtree(path, ignore_errors=True)



def _config_value(config, key, default=None):
    if config is None:
        return default
    if isinstance(config, dict):
        return config.get(key, default)
    return getattr(config, key, default)


def _safe_wandb_artifact_name(name):
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "-", str(name)).strip("-.")
    return safe or "reward-checkpoints"


def _checkpoint_artifact_upload_enabled(config):
    upload_cfg = _config_value(config, "wandb_checkpoint_upload")
    if upload_cfg is None:
        return False
    if isinstance(upload_cfg, bool):
        return upload_cfg
    return bool(_config_value(upload_cfg, "enabled", False))


def log_checkpoint_artifact(checkpoint_root, global_step, config):
    if not _checkpoint_artifact_upload_enabled(config):
        return None

    upload_cfg = _config_value(config, "wandb_checkpoint_upload")
    checkpoint_root = Path(checkpoint_root)
    run_name = _config_value(config, "run_name", "reward")
    artifact_name = _config_value(upload_cfg, "artifact_name")
    if not artifact_name:
        artifact_name = f"{_safe_wandb_artifact_name(run_name)}-checkpoints"
    artifact_type = _config_value(upload_cfg, "artifact_type", "model")
    aliases = _config_value(upload_cfg, "aliases") or ["latest", f"step-{global_step}"]
    aliases = [str(alias).format(step=global_step, global_step=global_step) for alias in aliases]

    metadata = {
        "global_step": int(global_step),
        "checkpoint": checkpoint_root.name,
        "checkpoint_path": str(checkpoint_root),
    }
    artifact = wandb.Artifact(artifact_name, type=artifact_type, metadata=metadata)
    artifact.add_dir(str(checkpoint_root), name=checkpoint_root.name)
    wandb.log_artifact(artifact, aliases=aliases)
    try:
        logger.info(f"Logged checkpoint artifact to W&B: name={artifact_name}, aliases={aliases}")
    except RuntimeError:
        pass
    return artifact


def maybe_log_checkpoint_artifact(checkpoint_root, global_step, config):
    try:
        return log_checkpoint_artifact(checkpoint_root, global_step, config)
    except Exception as exc:
        try:
            logger.warning(f"Failed to log checkpoint artifact to W&B: {exc}")
        except RuntimeError:
            print(f"Failed to log checkpoint artifact to W&B: {exc}")
        return None


def save_ckpt(save_dir, transformer, optimizer, epoch, global_step, accelerator, ema, transformer_trainable_parameters, config):
    save_root = os.path.join(save_dir, "checkpoints", f"checkpoint-{global_step}")
    save_root_lora = os.path.join(save_root, "lora")
    os.makedirs(save_root_lora, exist_ok=True)
    if accelerator.is_main_process:
        if config.train.ema:
            ema.copy_ema_to(transformer_trainable_parameters, store_temp=True)
        unwrap_model(transformer, accelerator).save_pretrained(save_root_lora)
        if config.train.ema:
            ema.copy_temp_to(transformer_trainable_parameters)
    accelerator.wait_for_everyone()
    save_training_state(save_root, optimizer, epoch, global_step, accelerator, ema, config)
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        prune_checkpoints(save_dir, config.num_checkpoint_limit)
        maybe_log_checkpoint_artifact(save_root, global_step, config)


def load_scm_flux_pipeline(config, accelerator):
    scheduler = SCMScheduler(
        num_train_timesteps=1000,
        prediction_type="trigflow",
        sigma_data=float(getattr(config.sample, "sigma_data", 0.5)),
    )
    if config.sample.num_steps != 2:
        scheduler.set_timesteps(num_inference_steps=config.sample.num_steps, intermediate_timesteps=None)

    transformer = FluxTransformer2DModelTimestepX1GuidanceX1.from_pretrained(
        config.pretrained.model,
        subfolder="transformer",
        revision=None,
        variant=None,
    )
    checkpoint = torch.load(config.pretrained.scm_checkpoint, map_location="cpu", weights_only=False)
    state_dict = checkpoint["module"] if isinstance(checkpoint, dict) and "module" in checkpoint else checkpoint
    missing_keys, unexpected_keys = transformer.load_state_dict(state_dict, strict=False)
    logger.info(f"Loaded SCM checkpoint: missing={len(missing_keys)}, unexpected={len(unexpected_keys)}")

    tokenizer_one = CLIPTokenizer.from_pretrained(config.pretrained.model, subfolder="tokenizer", revision=None)
    tokenizer_two = T5TokenizerFast.from_pretrained(config.pretrained.model, subfolder="tokenizer_2", revision=None)
    text_encoder_cls_one = import_model_class_from_model_name_or_path(config.pretrained.model, revision=None)
    text_encoder_cls_two = import_model_class_from_model_name_or_path(
        config.pretrained.model,
        revision=None,
        subfolder="text_encoder_2",
    )
    text_args = SimpleNamespace(
        pretrained_model_name_or_path=config.pretrained.model,
        revision=None,
        variant=None,
    )
    text_encoder_one, text_encoder_two = load_text_encoders(text_encoder_cls_one, text_encoder_cls_two, text_args)
    vae = AutoencoderKL.from_pretrained(config.pretrained.model, subfolder="vae", revision=None, variant=None)

    dtype = torch.bfloat16 if config.mixed_precision == "bf16" else torch.float32
    pipeline = FluxPipeline_sCM.from_pretrained(
        config.pretrained.model,
        scheduler=scheduler,
        vae=vae,
        transformer=transformer,
        text_encoder=text_encoder_one,
        text_encoder_2=text_encoder_two,
        tokenizer=tokenizer_one,
        tokenizer_2=tokenizer_two,
        torch_dtype=dtype,
    )
    pipeline.vae.requires_grad_(False)
    pipeline.text_encoder.requires_grad_(False)
    pipeline.text_encoder_2.requires_grad_(False)
    pipeline.transformer.requires_grad_(not config.use_lora)
    pipeline.safety_checker = None
    pipeline.set_progress_bar_config(
        position=1,
        disable=not accelerator.is_local_main_process,
        leave=False,
        desc="SCM step",
        dynamic_ncols=True,
    )
    return pipeline


def main(_):
    config = FLAGS.config
    unique_id = datetime.datetime.now().strftime("%Y.%m.%d_%H.%M.%S")
    config.run_name = unique_id if not config.run_name else f"{config.run_name}_{unique_id}"

    num_rollout_steps = int(config.sample.num_steps)
    num_train_timesteps = int(getattr(config.sample, "num_train_steps", num_rollout_steps - 1))
    if num_train_timesteps >= num_rollout_steps:
        raise ValueError("SCM reward training optimizes only stochastic steps; set sample.num_train_steps <= sample.num_steps - 1")

    accelerator_config = ProjectConfiguration(
        project_dir=os.path.join(config.logdir, config.run_name),
        automatic_checkpoint_naming=True,
        total_limit=config.num_checkpoint_limit,
    )
    accelerator = Accelerator(
        mixed_precision=config.mixed_precision,
        project_config=accelerator_config,
        gradient_accumulation_steps=config.train.gradient_accumulation_steps * num_train_timesteps,
    )
    if accelerator.is_main_process:
        wandb_dir = Path(config.save_dir) / "wandb"
        wandb_dir.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("WANDB_MODE", "offline")
        os.environ.setdefault("WANDB_DIR", str(wandb_dir))
        os.environ.setdefault("WANDB_CACHE_DIR", str(wandb_dir / "cache"))
        os.environ.setdefault("WANDB_CONFIG_DIR", str(wandb_dir / "config"))
        Path(os.environ["WANDB_CACHE_DIR"]).mkdir(parents=True, exist_ok=True)
        Path(os.environ["WANDB_CONFIG_DIR"]).mkdir(parents=True, exist_ok=True)
        wandb.init(project="reward", name=getattr(config, "run_name", None))
    logger.info(f"\n{config}")

    resume_root = resolve_resume_checkpoint(config.resume_from)
    set_seed(config.seed, device_specific=True)

    pipeline = load_scm_flux_pipeline(config, accelerator)
    text_encoders = [pipeline.text_encoder, pipeline.text_encoder_2]
    tokenizers = [pipeline.tokenizer, pipeline.tokenizer_2]

    inference_dtype = torch.float32
    if accelerator.mixed_precision == "fp16":
        inference_dtype = torch.float16
    elif accelerator.mixed_precision == "bf16":
        inference_dtype = torch.bfloat16

    pipeline.vae.to(accelerator.device, dtype=torch.float32)
    pipeline.text_encoder.to(accelerator.device, dtype=inference_dtype)
    pipeline.text_encoder_2.to(accelerator.device, dtype=inference_dtype)
    pipeline.transformer.to(accelerator.device)
    if getattr(config, "activation_checkpointing", False):
        if not hasattr(pipeline.transformer, "enable_gradient_checkpointing"):
            raise ValueError("Transformer does not support gradient checkpointing")
        pipeline.transformer.enable_gradient_checkpointing()
        logger.info("Enabled transformer gradient checkpointing")

    if config.use_lora:
        target_modules = [
            "attn.to_k",
            "attn.to_q",
            "attn.to_v",
            "attn.to_out.0",
            "attn.add_k_proj",
            "attn.add_q_proj",
            "attn.add_v_proj",
            "attn.to_add_out",
            "ff.net.0.proj",
            "ff.net.2",
            "ff_context.net.0.proj",
            "ff_context.net.2",
        ]
        transformer_lora_config = LoraConfig(
            r=64,
            lora_alpha=128,
            init_lora_weights="gaussian",
            target_modules=target_modules,
        )
        resume_lora_path = checkpoint_lora_path(resume_root) if resume_root else None
        lora_path = config.train.lora_path or (str(resume_lora_path) if resume_lora_path else None)
        if lora_path:
            pipeline.transformer = PeftModel.from_pretrained(pipeline.transformer, lora_path)
            pipeline.transformer.set_adapter("default")
        else:
            pipeline.transformer = get_peft_model(pipeline.transformer, transformer_lora_config)

    transformer = pipeline.transformer
    transformer_trainable_parameters = list(filter(lambda param: param.requires_grad, transformer.parameters()))
    ema = EMAModuleWrapper(transformer_trainable_parameters, decay=0.9, update_step_interval=8, device=accelerator.device)

    if config.allow_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True

    optimizer_cls = torch.optim.AdamW
    if config.train.use_8bit_adam:
        try:
            import bitsandbytes as bnb
        except ImportError as exc:
            raise ImportError("Please install bitsandbytes to use 8-bit Adam.") from exc
        optimizer_cls = bnb.optim.AdamW8bit

    optimizer = optimizer_cls(
        transformer_trainable_parameters,
        lr=config.train.learning_rate,
        betas=(config.train.adam_beta1, config.train.adam_beta2),
        weight_decay=config.train.adam_weight_decay,
        eps=config.train.adam_epsilon,
    )

    if config.prompt_fn == "general_ocr":
        train_dataset = TextPromptDataset(config.dataset, "train")
        test_dataset = TextPromptDataset(config.dataset, "test")
        collate_fn = TextPromptDataset.collate_fn
    elif config.prompt_fn == "geneval":
        train_dataset = GenevalPromptDataset(config.dataset, "train")
        test_dataset = GenevalPromptDataset(config.dataset, "test")
        collate_fn = GenevalPromptDataset.collate_fn
    else:
        raise NotImplementedError("SCM reward training supports general_ocr and geneval datasets")

    train_sampler = DistributedKRepeatSampler(
        dataset=train_dataset,
        batch_size=config.sample.train_batch_size,
        k=config.sample.num_image_per_prompt,
        num_replicas=accelerator.num_processes,
        rank=accelerator.process_index,
        seed=42,
    )
    train_dataloader = DataLoader(
        train_dataset,
        batch_sampler=train_sampler,
        num_workers=1,
        collate_fn=collate_fn,
    )
    test_dataloader = DataLoader(
        test_dataset,
        batch_size=config.sample.test_batch_size,
        collate_fn=collate_fn,
        shuffle=False,
        num_workers=8,
    )

    if config.sample.num_image_per_prompt == 1:
        config.per_prompt_stat_tracking = False
    if config.per_prompt_stat_tracking:
        stat_tracker = PerPromptStatTracker(config.sample.global_std)

    autocast = contextlib.nullcontext if config.use_lora else accelerator.autocast
    if accelerator.state.deepspeed_plugin:
        accelerator.state.deepspeed_plugin.deepspeed_config["train_micro_batch_size_per_gpu"] = config.sample.train_batch_size

    if is_deepspeed_zero3_enabled():
        unset_hf_deepspeed_config()
        reward_fn = getattr(flow_grpo.rewards, "multi_score")(accelerator.device, config.reward_fn)
        eval_reward_fn = getattr(flow_grpo.rewards, "multi_score")(accelerator.device, config.reward_fn)
        set_hf_deepspeed_config(accelerator.state.deepspeed_plugin.dschf)
    else:
        reward_fn = getattr(flow_grpo.rewards, "multi_score")(accelerator.device, config.reward_fn)
        eval_reward_fn = getattr(flow_grpo.rewards, "multi_score")(accelerator.device, config.reward_fn)

    transformer, optimizer, train_dataloader, test_dataloader = accelerator.prepare(
        transformer,
        optimizer,
        train_dataloader,
        test_dataloader,
    )

    resume_epoch = 0
    resume_global_step = 0
    if resume_root is not None:
        resume_epoch, resume_global_step = load_training_state(resume_root, optimizer, accelerator, ema, config)

    executor = futures.ThreadPoolExecutor(max_workers=8)
    samples_per_epoch = config.sample.train_batch_size * accelerator.num_processes * config.sample.num_batches_per_epoch
    total_train_batch_size = config.train.batch_size * accelerator.num_processes * config.train.gradient_accumulation_steps

    logger.info("***** Running SCM reward training *****")
    logger.info(f"  Rollout SCM steps = {num_rollout_steps}")
    logger.info(f"  Optimized stochastic steps = {num_train_timesteps}")
    logger.info(f"  Angle grid starts at pi/2 and ends at 0")
    logger.info(f"  Policy std per step = sigma_data * sin(next_angle), sigma_data={getattr(config.sample, 'sigma_data', 0.5)}")
    logger.info(f"  Sample batch size per device = {config.sample.train_batch_size}")
    logger.info(f"  Train batch size per device = {config.train.batch_size}")
    logger.info(f"  Gradient accumulation steps = {config.train.gradient_accumulation_steps}")
    logger.info(f"  Total number of samples per epoch = {samples_per_epoch}")
    logger.info(f"  Total train batch size = {total_train_batch_size}")
    logger.info(f"  Number of gradient updates per inner epoch = {samples_per_epoch // total_train_batch_size}")

    epoch = resume_epoch
    global_step = resume_global_step
    train_iter = iter(train_dataloader)
    skip_resume_epoch_hooks = resume_root is not None
    save_freq_steps = int(getattr(config, "save_freq_steps", 0) or 0)
    eval_freq_steps = int(getattr(config, "eval_freq_steps", 0) or 0)
    max_train_steps = int(getattr(config, "max_train_steps", 0) or 0)
    use_step_hooks = save_freq_steps > 0 or eval_freq_steps > 0

    while True:
        pipeline.transformer.eval()
        if (
            (not use_step_hooks)
            and (not skip_resume_epoch_hooks)
            and epoch % config.eval_freq == 0
            and not (epoch == 0 and getattr(config, "skip_initial_eval", False))
        ):
            eval(pipeline, test_dataloader, text_encoders, tokenizers, config, accelerator, global_step, epoch, eval_reward_fn, executor, autocast, ema, transformer_trainable_parameters)
        if (not use_step_hooks) and (not skip_resume_epoch_hooks) and epoch % config.save_freq == 0:
            save_ckpt(config.save_dir, transformer, optimizer, epoch, global_step, accelerator, ema, transformer_trainable_parameters, config)
            if config.train.ema:
                ema.copy_ema_to(transformer_trainable_parameters, store_temp=True)
            try:
                run_checkpoint_inference(pipeline, transformer, config, accelerator, global_step, autocast)
            finally:
                if config.train.ema:
                    ema.copy_temp_to(transformer_trainable_parameters)
        skip_resume_epoch_hooks = False

        pipeline.transformer.eval()
        samples = []
        prompts = []
        for batch_index in tqdm(
            range(config.sample.num_batches_per_epoch),
            desc=f"Epoch {epoch}: sampling",
            disable=not accelerator.is_local_main_process,
            position=0,
        ):
            train_sampler.set_epoch(epoch * config.sample.num_batches_per_epoch + batch_index)
            prompts, prompt_metadata = next(train_iter)
            prompt_embeds, pooled_prompt_embeds = compute_text_embeddings(
                prompts,
                text_encoders,
                tokenizers,
                max_sequence_length=config.sample.max_sequence_length,
                device=accelerator.device,
            )
            prompt_ids = tokenizers[0](
                prompts,
                padding="max_length",
                max_length=256,
                truncation=True,
                return_tensors="pt",
            ).input_ids.to(accelerator.device)

            generator = create_generator(prompts, base_seed=epoch * 10000 + batch_index) if config.sample.same_latent else None
            with autocast():
                with torch.no_grad():
                    images, latents, image_ids, text_ids, log_probs, scm_times = scm_pipeline_with_logprob(
                        pipeline,
                        prompt_embeds=prompt_embeds,
                        pooled_prompt_embeds=pooled_prompt_embeds,
                        num_inference_steps=config.sample.num_steps,
                        guidance_scale=config.sample.guidance_scale,
                        output_type="pt",
                        height=config.resolution,
                        width=config.resolution,
                        max_sequence_length=config.sample.max_sequence_length,
                        intermediate_timesteps=1.3 if config.sample.num_steps == 2 else None,
                        generator=generator,
                    )

            latents = torch.stack(latents, dim=1)
            log_probs = torch.stack(log_probs, dim=1)
            rollout_batch_size = prompt_ids.shape[0]
            angles = scm_times["angles"].repeat(rollout_batch_size, 1)
            next_angles = scm_times["next_angles"].repeat(rollout_batch_size, 1)
            stds = scm_times["stds"].repeat(rollout_batch_size, 1)
            stochastic_mask = scm_times["stochastic_mask"].repeat(rollout_batch_size, 1)

            rewards = executor.submit(reward_fn, images, prompts, prompt_metadata, only_strict=True)
            time.sleep(0)

            sample_image_ids = image_ids.unsqueeze(0).repeat(len(prompt_ids), 1, 1) if image_ids.ndim == 2 else image_ids
            sample_text_ids = text_ids.unsqueeze(0).repeat(len(prompt_ids), 1, 1) if text_ids.ndim == 2 else text_ids
            samples.append(
                {
                    "prompt_ids": prompt_ids,
                    "prompt_embeds": prompt_embeds,
                    "pooled_prompt_embeds": pooled_prompt_embeds,
                    "image_ids": sample_image_ids,
                    "text_ids": sample_text_ids,
                    "angles": angles,
                    "next_angles": next_angles,
                    "stds": stds,
                    "stochastic_mask": stochastic_mask,
                    "latents": latents[:, :-1],
                    "next_latents": latents[:, 1:],
                    "log_probs": log_probs,
                    "rewards": rewards,
                }
            )

        for sample in tqdm(
            samples,
            desc="Waiting for rewards",
            disable=not accelerator.is_local_main_process,
            position=0,
        ):
            rewards, _ = sample["rewards"].result()
            sample["rewards"] = {
                key: torch.as_tensor(value, device=accelerator.device).float()
                for key, value in rewards.items()
            }

        samples = {
            key: torch.cat([sample[key] for sample in samples], dim=0)
            if not isinstance(samples[0][key], dict)
            else {
                sub_key: torch.cat([sample[key][sub_key] for sample in samples], dim=0)
                for sub_key in samples[0][key]
            }
            for key in samples[0].keys()
        }

        if epoch % 10 == 0 and accelerator.is_main_process:
            with tempfile.TemporaryDirectory() as tmpdir:
                num_samples = min(15, len(images))
                sample_indices = random.sample(range(len(images)), num_samples)
                for idx, image_index in enumerate(sample_indices):
                    image = images[image_index]
                    pil = Image.fromarray((image.cpu().numpy().transpose(1, 2, 0) * 255).astype(np.uint8))
                    pil = pil.resize((config.resolution, config.resolution))
                    pil.save(os.path.join(tmpdir, f"{idx}.jpg"))
                sampled_prompts = [prompts[index] for index in sample_indices]
                sampled_rewards = [rewards["avg"][index] for index in sample_indices]
                wandb.log(
                    {
                        "images": [
                            wandb.Image(
                                os.path.join(tmpdir, f"{idx}.jpg"),
                                caption=f"{prompt:.100} | avg: {avg_reward:.2f}",
                            )
                            for idx, (prompt, avg_reward) in enumerate(zip(sampled_prompts, sampled_rewards))
                        ],
                    },
                    step=global_step,
                )

        samples["rewards"]["ori_avg"] = samples["rewards"]["avg"]
        samples["rewards"]["avg"] = samples["rewards"]["avg"].unsqueeze(1).repeat(1, num_train_timesteps)
        gathered_rewards = {key: accelerator.gather(value) for key, value in samples["rewards"].items()}
        gathered_rewards = {key: value.cpu().numpy() for key, value in gathered_rewards.items()}
        if accelerator.is_main_process:
            wandb.log(
                {
                    "epoch": epoch,
                    **{
                        f"reward_{key}": value.mean()
                        for key, value in gathered_rewards.items()
                        if "_strict_accuracy" not in key and "_accuracy" not in key
                    },
                },
                step=global_step,
            )

        if config.per_prompt_stat_tracking:
            prompt_ids = accelerator.gather(samples["prompt_ids"]).cpu().numpy()
            decoded_prompts = pipeline.tokenizer.batch_decode(prompt_ids, skip_special_tokens=True)
            advantages = stat_tracker.update(decoded_prompts, gathered_rewards["avg"])
            if accelerator.is_local_main_process:
                print("len(prompts)", len(decoded_prompts))
                print("len unique prompts", len(set(decoded_prompts)))
            group_size, trained_prompt_num = stat_tracker.get_stats()
            zero_std_ratio, reward_std_mean = calculate_zero_std_ratio(decoded_prompts, gathered_rewards)
            if accelerator.is_main_process:
                wandb.log(
                    {
                        "group_size": group_size,
                        "trained_prompt_num": trained_prompt_num,
                        "zero_std_ratio": zero_std_ratio,
                        "reward_std_mean": reward_std_mean,
                    },
                    step=global_step,
                )
            stat_tracker.clear()
        else:
            advantages = (gathered_rewards["avg"] - gathered_rewards["avg"].mean()) / (gathered_rewards["avg"].std() + 1e-4)

        advantages = torch.as_tensor(advantages)
        samples["advantages"] = (
            advantages.reshape(accelerator.num_processes, -1, advantages.shape[-1])[accelerator.process_index]
            .to(accelerator.device)
        )
        if accelerator.is_local_main_process:
            print("advantages: ", samples["advantages"].abs().mean())

        del samples["rewards"]
        del samples["prompt_ids"]

        total_batch_size, num_steps = samples["angles"].shape
        assert num_steps == samples["log_probs"].shape[1]
        assert num_steps == samples["latents"].shape[1]

        for inner_epoch in range(config.train.num_inner_epochs):
            perm = torch.randperm(total_batch_size, device=accelerator.device)
            samples = {key: value[perm] for key, value in samples.items()}
            samples_batched = {
                key: value.reshape(-1, total_batch_size // config.sample.num_batches_per_epoch, *value.shape[1:])
                for key, value in samples.items()
            }
            samples_batched = [dict(zip(samples_batched, values)) for values in zip(*samples_batched.values())]

            pipeline.transformer.train()
            info = defaultdict(list)
            for batch_index, sample in tqdm(
                list(enumerate(samples_batched)),
                desc=f"Epoch {epoch}.{inner_epoch}: training",
                position=0,
                disable=not accelerator.is_local_main_process,
            ):
                for step_index in tqdm(
                    range(num_train_timesteps),
                    desc="SCM step",
                    position=1,
                    leave=False,
                    disable=not accelerator.is_local_main_process,
                ):
                    with accelerator.accumulate(transformer):
                        with autocast():
                            _, log_prob, prev_sample_mean, std_dev_t, _ = compute_log_prob(transformer, sample, step_index, config)
                            if config.train.beta > 0:
                                with torch.no_grad():
                                    with transformer.module.disable_adapter():
                                        _, _, prev_sample_mean_ref, _, _ = compute_log_prob(transformer, sample, step_index, config)

                        advantages_step = torch.clamp(
                            sample["advantages"][:, step_index],
                            -config.train.adv_clip_max,
                            config.train.adv_clip_max,
                        )
                        ratio = torch.exp(log_prob - sample["log_probs"][:, step_index])
                        unclipped_loss = -advantages_step * ratio
                        clipped_loss = -advantages_step * torch.clamp(
                            ratio,
                            1.0 - config.train.clip_range,
                            1.0 + config.train.clip_range,
                        )
                        policy_loss = torch.mean(torch.maximum(unclipped_loss, clipped_loss))
                        if config.train.beta > 0:
                            squared = (prev_sample_mean - prev_sample_mean_ref).square().mean(dim=tuple(range(1, prev_sample_mean.ndim)))
                            std_flat = std_dev_t.reshape(std_dev_t.shape[0], -1)[:, 0]
                            kl_loss = torch.mean(squared / (2 * std_flat.square()))
                            loss = policy_loss + config.train.beta * kl_loss
                        else:
                            loss = policy_loss

                        info["approx_kl"].append(0.5 * torch.mean((log_prob - sample["log_probs"][:, step_index]) ** 2))
                        info["clipfrac"].append(torch.mean((torch.abs(ratio - 1.0) > config.train.clip_range).float()))
                        info["clipfrac_gt_one"].append(torch.mean((ratio - 1.0 > config.train.clip_range).float()))
                        info["clipfrac_lt_one"].append(torch.mean((1.0 - ratio > config.train.clip_range).float()))
                        info["policy_loss"].append(policy_loss)
                        if config.train.beta > 0:
                            info["kl_loss"].append(kl_loss)
                        info["loss"].append(loss)

                        accelerator.backward(loss)
                        if accelerator.sync_gradients:
                            accelerator.clip_grad_norm_(transformer.parameters(), config.train.max_grad_norm)
                        optimizer.step()
                        optimizer.zero_grad()

                    if accelerator.sync_gradients:
                        info = {key: torch.mean(torch.stack(value)) for key, value in info.items()}
                        info = accelerator.reduce(info, reduction="mean")
                        info.update({"epoch": epoch, "inner_epoch": inner_epoch})
                        if accelerator.is_main_process:
                            wandb.log(info, step=global_step)
                        global_step += 1
                        if use_step_hooks:
                            if eval_freq_steps > 0 and global_step % eval_freq_steps == 0:
                                pipeline.transformer.eval()
                                eval(pipeline, test_dataloader, text_encoders, tokenizers, config, accelerator, global_step, epoch, eval_reward_fn, executor, autocast, ema, transformer_trainable_parameters)
                                pipeline.transformer.train()
                            if save_freq_steps > 0 and global_step % save_freq_steps == 0:
                                pipeline.transformer.eval()
                                save_ckpt(config.save_dir, transformer, optimizer, epoch, global_step, accelerator, ema, transformer_trainable_parameters, config)
                                if config.train.ema:
                                    ema.copy_ema_to(transformer_trainable_parameters, store_temp=True)
                                try:
                                    run_checkpoint_inference(pipeline, transformer, config, accelerator, global_step, autocast)
                                finally:
                                    if config.train.ema:
                                        ema.copy_temp_to(transformer_trainable_parameters)
                                pipeline.transformer.train()
                        if max_train_steps > 0 and global_step >= max_train_steps:
                            accelerator.wait_for_everyone()
                            executor.shutdown(wait=True)
                            return
                        info = defaultdict(list)
                if config.train.ema:
                    ema.step(transformer_trainable_parameters, global_step)

        epoch += 1


if __name__ == "__main__":
    app.run(main)
