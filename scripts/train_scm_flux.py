from collections import defaultdict
import contextlib
import datetime
import hashlib
import json
import os
from concurrent import futures
from pathlib import Path
import random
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
import flow_grpo.rewards
from flow_grpo.reward_mixing import MODES as REWARD_MIX_MODES, mix_rewards
from flow_grpo.prompt_mix import MixedTaskPromptDataset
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
        return {"prompt": self.prompts[idx], "metadata": {"_dataset_index": idx}}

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
        metadata = dict(self.metadatas[idx])
        metadata["_dataset_index"] = idx
        return {"prompt": self.prompts[idx], "metadata": metadata}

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


def full_eval_passes(config):
    use_ema = bool(getattr(config.train, "ema", False))
    passes = [("eval", use_ema)]
    if use_ema and bool(getattr(config, "eval_raw", False)):
        passes.append(("eval_raw", False))
    return passes


def eval_reward_metric_name(metric_prefix, reward_key):
    return f"{metric_prefix}_reward_{reward_key}"


def eval_images_metric_name(metric_prefix, prompt_set_tag=""):
    name = "eval_images" if metric_prefix == "eval" else f"{metric_prefix}_images"
    return f"{name}_{prompt_set_tag}" if prompt_set_tag else name


def eval_latest_filename(metric_prefix):
    if metric_prefix == "eval":
        return "full_eval_latest.json"
    if metric_prefix == "eval_raw":
        return "full_eval_latest_raw.json"
    return f"full_eval_latest_{metric_prefix}.json"


PICKSCORE_PROMPT_SET_TAG = "pickscore_prompts"


def pickscore_eval_enabled(config):
    """The mixed OCR + PickScore configs score PickScore on its own test prompts (dataset/pickscore), as the paper
    protocol and the pure-PickScore runs do. The task (OCR) prompts keep a PickScore reading under
    eval_reward_pickscore_ocr_prompts; eval_reward_pickscore then means the PickScore test set."""
    return bool(getattr(config, "eval_pickscore_dataset", None)) and "pickscore" in config.reward_fn


def task_prompt_reward_key(config):
    if not pickscore_eval_enabled(config):
        return lambda key: key
    renamed = {"pickscore": "pickscore_ocr_prompts", "avg": "avg_ocr_prompts"}
    return lambda key: renamed.get(key, key)


def pickscore_prompt_reward_key(key):
    # the raw weighted "avg" of a PickScore-only reward function is PickScore again; drop it
    return "pickscore" if key == "pickscore" else None


def pickscore_eval_targets(dataloader, reward_fn):
    if dataloader is None:
        return ()
    return ((dataloader, reward_fn, pickscore_prompt_reward_key, PICKSCORE_PROMPT_SET_TAG),)


def prompt_mix_enabled(config):
    mix = getattr(config, "train_prompt_mix", None)
    return mix is not None and bool(mix.get("pickscore_dataset", None))


def build_train_prompt_dataset(config):
    """OCR training prompts, or OCR + PickScore training prompts when config.train_prompt_mix is set."""
    if not prompt_mix_enabled(config):
        return TextPromptDataset(config.dataset, "train")
    mix = config.train_prompt_mix
    return MixedTaskPromptDataset(
        config.dataset, mix.pickscore_dataset, ocr_fraction=float(mix.ocr_fraction), seed=int(mix.get("seed", 0)), split="train"
    )


def pickscore_eval_reward_fn_from(eval_score_fns, config):
    if not pickscore_eval_enabled(config):
        return None
    # The same PickScore scorer instance as the task-prompt eval. The OCR scorer needs a quoted target in every
    # prompt and cannot score PickScore prompts, so this reward function carries PickScore alone.
    return flow_grpo.rewards.multi_score_from_fns({"pickscore": eval_score_fns["pickscore"]}, {"pickscore": 1.0})


def _eval_collect(pipeline, test_dataloader, text_encoders, tokenizers, config, accelerator, reward_fn, executor, autocast):
    """Generate and score one prompt set; returns the gathered rewards and the gathered last batch for the image panel."""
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
    return all_rewards, last_batch_images_gather, last_batch_prompts_gather, last_batch_rewards_gather


def _eval_pass(config, accelerator, global_step, epoch, use_ema, metric_prefix, targets, collect):
    """One full eval over several prompt sets. `targets` are (dataloader, reward_fn, reward_key_map, prompt_set_tag)
    and `collect(dataloader, reward_fn)` generates and scores one set. The metrics of all sets go into one record
    per (step, weight type); reward_key_map renames a reward key or drops it (None)."""
    eval_metrics, sample_counts, image_panels = {}, {}, {}
    with tempfile.TemporaryDirectory() as tmpdir:
        for target_index, (dataloader, reward_fn, reward_key_map, prompt_set_tag) in enumerate(targets):
            all_rewards, last_images, last_prompts, last_rewards = collect(dataloader, reward_fn)
            if not accelerator.is_main_process:
                continue
            for key, value in all_rewards.items():
                print(prompt_set_tag or "task_prompts", key, value.shape)
            renamed = {reward_key_map(key): value for key, value in all_rewards.items() if reward_key_map(key) is not None}
            eval_metrics.update({
                eval_reward_metric_name(metric_prefix, key): float(np.nanmean(value[value != -10]))
                for key, value in renamed.items()
            })
            count_key = "num_eval_samples" + (f"_{prompt_set_tag}" if prompt_set_tag else "")
            sample_counts[count_key] = int(next(iter(all_rewards.values())).shape[0]) if all_rewards else 0
            panel = []
            for idx in range(min(15, len(last_images))):
                pil = Image.fromarray((last_images[idx].transpose(1, 2, 0) * 255).astype(np.uint8))
                pil = pil.resize((config.resolution, config.resolution))
                image_path = os.path.join(tmpdir, f"{target_index}_{idx}.jpg")
                pil.save(image_path)
                reward = {key: last_rewards[key][idx] for key in last_rewards}
                panel.append(wandb.Image(
                    image_path,
                    caption=f"{last_prompts[idx]:.1000} | " + " | ".join(f"{k}: {v:.2f}" for k, v in reward.items() if v != -10),
                ))
            image_panels[eval_images_metric_name(metric_prefix, prompt_set_tag)] = panel
        if accelerator.is_main_process:
            eval_record = {
                "step": int(global_step),
                "epoch": int(epoch),
                "eval_weight_type": "ema" if use_ema else "raw",
                "eval_num_steps": int(config.sample.eval_num_steps),
                **sample_counts,
                **eval_metrics,
            }
            metrics_path = Path(config.save_dir) / "full_eval_metrics.jsonl"
            metrics_path.parent.mkdir(parents=True, exist_ok=True)
            with metrics_path.open("a") as f:
                f.write(json.dumps(eval_record, sort_keys=True) + "\n")
            latest_path = Path(config.save_dir) / eval_latest_filename(metric_prefix)
            latest_path.write_text(json.dumps(eval_record, indent=2, sort_keys=True) + "\n")
            wandb.log({**image_panels, **eval_metrics}, step=global_step)


def eval(pipeline, test_dataloader, text_encoders, tokenizers, config, accelerator, global_step, epoch, reward_fn, executor, autocast, ema, transformer_trainable_parameters, use_ema=None, metric_prefix="eval", reward_key_map=None, extra_targets=()):
    use_ema_weights = bool(config.train.ema if use_ema is None else use_ema)
    targets = [(test_dataloader, reward_fn, reward_key_map or (lambda key: key), ""), *extra_targets]

    def collect(dataloader, target_reward_fn):
        return _eval_collect(pipeline, dataloader, text_encoders, tokenizers, config, accelerator, target_reward_fn, executor, autocast)

    if use_ema_weights:
        ema.copy_ema_to(transformer_trainable_parameters, store_temp=True)
    try:
        return _eval_pass(config, accelerator, global_step, epoch, use_ema_weights, metric_prefix, targets, collect)
    finally:
        if use_ema_weights:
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
                with adapter_disabled(pipeline.transformer):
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


def adapter_disabled(model):
    if _adapters_are_disabled(model):
        return contextlib.nullcontext()

    disable_adapter = getattr(model, "disable_adapter", None)
    if callable(disable_adapter):
        return disable_adapter()
    module = getattr(model, "module", None)
    disable_adapter = getattr(module, "disable_adapter", None)
    if callable(disable_adapter):
        return disable_adapter()
    return contextlib.nullcontext()


def _adapters_are_disabled(model):
    module = getattr(model, "module", None)
    candidates = [model, module]
    for candidate in list(candidates):
        if candidate is None:
            continue
        base_model = getattr(candidate, "base_model", None)
        if base_model is not None:
            candidates.append(base_model)

    seen = set()
    for candidate in candidates:
        if candidate is None:
            continue
        for nested in _iter_unique_modules(candidate, seen):
            if _adapter_disabled_flag(nested):
                return True
    return False


def _iter_unique_modules(module, seen):
    modules = getattr(module, "modules", None)
    iterator = modules() if callable(modules) else (module,)
    for candidate in iterator:
        marker = id(candidate)
        if marker in seen:
            continue
        seen.add(marker)
        yield candidate


def _adapter_disabled_flag(candidate):
    if getattr(candidate, "disable_adapters", None) is True:
        return True
    if getattr(candidate, "_disable_adapters", None) is True:
        return True
    return getattr(candidate, "adapter_enabled", None) is False


def resolve_resume_checkpoint(resume_from):
    if not resume_from:
        return None
    resume_root = Path(resume_from).expanduser()
    if resume_root.name == "lora":
        resume_root = resume_root.parent
    return resume_root


def validate_resume_checkpoint(resume_root, lora_path, require_lora=True):
    if resume_root is None:
        return None
    resume_root = Path(resume_root)
    if lora_path:
        raise ValueError(
            "resume_from cannot be combined with config.train.lora_path; "
            "resume checkpoints must use their own lora/ with matching optimizer and EMA state."
        )
    if not resume_root.is_dir():
        raise FileNotFoundError(f"resume checkpoint does not exist: {resume_root}")
    if require_lora and not (resume_root / "lora").is_dir():
        raise FileNotFoundError(f"resume checkpoint is missing lora/: {resume_root / 'lora'}")
    trainer_state_path = resume_root / "training_state" / "trainer_state.pt"
    if not trainer_state_path.is_file():
        raise FileNotFoundError(
            f"resume checkpoint is missing training_state/trainer_state.pt: {trainer_state_path}"
        )
    return resume_root


def checkpoint_lora_path(checkpoint_root):
    checkpoint_root = Path(checkpoint_root)
    lora_path = checkpoint_root / "lora"
    return lora_path if lora_path.is_dir() else None


def reward_mix_mode_from_config(config):
    reward_mix = config.get("reward_mix", None)
    mode = "none" if reward_mix is None else reward_mix.mode
    if mode not in REWARD_MIX_MODES:
        raise ValueError(f"Unknown config.reward_mix.mode {mode!r}; expected one of {REWARD_MIX_MODES}.")
    return mode


def rollout_group_ids_for_batch(dataset_indices, epoch, batch_index, num_batches_per_epoch, dataset_size):
    batch_offset = (int(epoch) * int(num_batches_per_epoch) + int(batch_index)) * int(dataset_size)
    return dataset_indices.long() + batch_offset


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


def resume_start_epoch(saved_epoch, global_step, updates_per_epoch):
    saved_epoch = int(saved_epoch)
    global_step = int(global_step)
    updates_per_epoch = int(updates_per_epoch)
    if updates_per_epoch > 0 and global_step > 0 and global_step % updates_per_epoch == 0:
        return saved_epoch + 1
    return saved_epoch


def should_update_ema(config, accelerator):
    return bool(config.train.ema and accelerator.sync_gradients)


def is_permanent_checkpoint_step(config, global_step):
    permanent_save_freq_steps = int(getattr(config, "permanent_save_freq_steps", 0) or 0)
    return permanent_save_freq_steps > 0 and global_step > 0 and global_step % permanent_save_freq_steps == 0


def should_save_checkpoint(config, epoch, global_step):
    return epoch % config.save_freq == 0 or is_permanent_checkpoint_step(config, global_step)


def prune_checkpoints(save_dir, limit, config=None):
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
    # The sliding window is unchanged; checkpoints on the permanent schedule are only exempt from deletion.
    for step, path in checkpoints[:-limit]:
        if config is not None and is_permanent_checkpoint_step(config, step):
            continue
        shutil.rmtree(path, ignore_errors=True)


def save_ckpt(save_dir, transformer, optimizer, epoch, global_step, accelerator, ema, transformer_trainable_parameters, config):
    save_root = os.path.join(save_dir, "checkpoints", f"checkpoint-{global_step}")
    save_root_lora = os.path.join(save_root, "lora")
    os.makedirs(save_root_lora, exist_ok=True)
    if accelerator.is_main_process:
        unwrapped_transformer = unwrap_model(transformer, accelerator)
        unwrapped_transformer.save_pretrained(save_root_lora)
        if config.train.ema:
            save_root_lora_ema = os.path.join(save_root, "lora_ema")
            os.makedirs(save_root_lora_ema, exist_ok=True)
            ema.copy_ema_to(transformer_trainable_parameters, store_temp=True)
            try:
                unwrapped_transformer.save_pretrained(save_root_lora_ema)
            finally:
                ema.copy_temp_to(transformer_trainable_parameters)
    accelerator.wait_for_everyone()
    save_training_state(save_root, optimizer, epoch, global_step, accelerator, ema, config)
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        prune_checkpoints(save_dir, config.num_checkpoint_limit, config)
    return save_root


def configure_activation_checkpointing(transformer, config):
    if not getattr(config, "activation_checkpointing", False):
        return False

    enable_fn = getattr(transformer, "enable_gradient_checkpointing", None)
    if enable_fn is None:
        enable_fn = getattr(transformer, "gradient_checkpointing_enable", None)
    if enable_fn is None:
        raise AttributeError("activation_checkpointing=True but transformer does not support gradient checkpointing")

    enable_fn()
    try:
        logger.info("Enabled transformer gradient checkpointing")
    except RuntimeError:
        pass
    return True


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
    configure_activation_checkpointing(transformer, config)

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
        raise ValueError("SCM GRPO trains only stochastic steps; set sample.num_train_steps <= sample.num_steps - 1")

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
        wandb.init(project="flow_grpo", name=getattr(config, "run_name", None))
    logger.info(f"\n{config}")

    resume_root = resolve_resume_checkpoint(config.resume_from)
    resume_root = validate_resume_checkpoint(
        resume_root,
        getattr(config.train, "lora_path", None),
        require_lora=config.use_lora,
    )
    # fail on a misspelled mix mode now, not after the first rollout
    reward_mix_mode_from_config(config)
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
        lora_path = str(resume_lora_path) if resume_lora_path else config.train.lora_path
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
        train_dataset = build_train_prompt_dataset(config)
        test_dataset = TextPromptDataset(config.dataset, "test")
        if prompt_mix_enabled(config):
            logger.info(f"Mixed training prompts: {train_dataset.composition()} "
                        f"(OCR fraction {float(config.train_prompt_mix.ocr_fraction):.2f})")
        collate_fn = TextPromptDataset.collate_fn
    elif config.prompt_fn == "geneval":
        train_dataset = GenevalPromptDataset(config.dataset, "train")
        test_dataset = GenevalPromptDataset(config.dataset, "test")
        collate_fn = GenevalPromptDataset.collate_fn
    else:
        raise NotImplementedError("SCM GRPO supports general_ocr and geneval datasets")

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

    pickscore_eval_dataloader = None
    if pickscore_eval_enabled(config):
        pickscore_eval_dataloader = DataLoader(
            TextPromptDataset(config.eval_pickscore_dataset, "test"),
            batch_size=config.sample.test_batch_size,
            collate_fn=TextPromptDataset.collate_fn,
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
        eval_score_fns = flow_grpo.rewards.build_score_fns(accelerator.device, config.reward_fn)
        eval_reward_fn = flow_grpo.rewards.multi_score_from_fns(eval_score_fns, config.reward_fn)
        pickscore_eval_reward_fn = pickscore_eval_reward_fn_from(eval_score_fns, config)
        set_hf_deepspeed_config(accelerator.state.deepspeed_plugin.dschf)
    else:
        reward_fn = getattr(flow_grpo.rewards, "multi_score")(accelerator.device, config.reward_fn)
        eval_score_fns = flow_grpo.rewards.build_score_fns(accelerator.device, config.reward_fn)
        eval_reward_fn = flow_grpo.rewards.multi_score_from_fns(eval_score_fns, config.reward_fn)
        pickscore_eval_reward_fn = pickscore_eval_reward_fn_from(eval_score_fns, config)

    transformer, optimizer, train_dataloader, test_dataloader = accelerator.prepare(
        transformer,
        optimizer,
        train_dataloader,
        test_dataloader,
    )
    if pickscore_eval_dataloader is not None:
        pickscore_eval_dataloader = accelerator.prepare(pickscore_eval_dataloader)

    resume_epoch = 0
    resume_global_step = 0
    if resume_root is not None:
        resume_epoch, resume_global_step = load_training_state(resume_root, optimizer, accelerator, ema, config)

    executor = futures.ThreadPoolExecutor(max_workers=8)
    samples_per_epoch = config.sample.train_batch_size * accelerator.num_processes * config.sample.num_batches_per_epoch
    total_train_batch_size = config.train.batch_size * accelerator.num_processes * config.train.gradient_accumulation_steps
    updates_per_epoch = samples_per_epoch // total_train_batch_size

    logger.info("***** Running SCM GRPO training *****")
    logger.info(f"  Rollout SCM steps = {num_rollout_steps}")
    logger.info(f"  Optimized stochastic steps = {num_train_timesteps}")
    logger.info(f"  Angle grid starts at pi/2 and ends at 0")
    logger.info(f"  Policy std per step = sigma_data * sin(next_angle), sigma_data={getattr(config.sample, 'sigma_data', 0.5)}")
    logger.info(f"  Sample batch size per device = {config.sample.train_batch_size}")
    logger.info(f"  Train batch size per device = {config.train.batch_size}")
    logger.info(f"  Gradient accumulation steps = {config.train.gradient_accumulation_steps}")
    logger.info(f"  Total number of samples per epoch = {samples_per_epoch}")
    logger.info(f"  Total train batch size = {total_train_batch_size}")
    logger.info(f"  Number of gradient updates per inner epoch = {updates_per_epoch}")

    epoch = resume_start_epoch(resume_epoch, resume_global_step, updates_per_epoch)
    global_step = resume_global_step
    train_iter = iter(train_dataloader)
    skip_resume_epoch_hooks = resume_root is not None
    # 0 keeps the open-ended run; otherwise stop once the final eval / checkpoint hooks of that step have run
    max_train_steps = int(getattr(config, "max_train_steps", 0) or 0)

    while True:
        pipeline.transformer.eval()
        if (not skip_resume_epoch_hooks) and epoch % config.eval_freq == 0 and not (epoch == 0 and getattr(config, "skip_initial_eval", False)):
            for metric_prefix, use_ema_weights in full_eval_passes(config):
                eval(
                    pipeline,
                    test_dataloader,
                    text_encoders,
                    tokenizers,
                    config,
                    accelerator,
                    global_step,
                    epoch,
                    eval_reward_fn,
                    executor,
                    autocast,
                    ema,
                    transformer_trainable_parameters,
                    use_ema=use_ema_weights,
                    metric_prefix=metric_prefix,
                    reward_key_map=task_prompt_reward_key(config),
                    extra_targets=pickscore_eval_targets(pickscore_eval_dataloader, pickscore_eval_reward_fn),
                )
        if (not skip_resume_epoch_hooks) and should_save_checkpoint(config, epoch, global_step):
            save_ckpt(config.save_dir, transformer, optimizer, epoch, global_step, accelerator, ema, transformer_trainable_parameters, config)
            if config.train.ema:
                ema.copy_ema_to(transformer_trainable_parameters, store_temp=True)
            try:
                run_checkpoint_inference(pipeline, transformer, config, accelerator, global_step, autocast)
            finally:
                if config.train.ema:
                    ema.copy_temp_to(transformer_trainable_parameters)
        skip_resume_epoch_hooks = False
        if max_train_steps > 0 and global_step >= max_train_steps:
            break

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
            dataset_indices = torch.as_tensor(
                [metadata["_dataset_index"] for metadata in prompt_metadata],
                device=accelerator.device,
                dtype=torch.long,
            )
            rollout_group_ids = rollout_group_ids_for_batch(
                dataset_indices,
                epoch,
                batch_index,
                config.sample.num_batches_per_epoch,
                len(train_dataset),
            )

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
                    "rollout_group_ids": rollout_group_ids,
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
                        f"reward_{key}": float(np.nanmean(value))
                        for key, value in gathered_rewards.items()
                        if "_strict_accuracy" not in key and "_accuracy" not in key
                    },
                },
                step=global_step,
            )

        # Scale-aligned reward mixing. The raw components and their raw weighted sum are logged above;
        # from here on "avg" / "ori_avg" hold the normalised mix that the advantages are built from.
        reward_mix_mode = reward_mix_mode_from_config(config)
        if config.get("reward_mix", None) is not None:
            mix_group_keys = accelerator.gather(samples["rollout_group_ids"]).cpu().numpy()
            mixed_rewards, reward_mix_stats = mix_rewards(
                {name: gathered_rewards[name] for name in config.reward_fn},
                dict(config.reward_fn),
                group_keys=mix_group_keys,
                mode=reward_mix_mode,
                eps=config.reward_mix.eps,
            )
            mixed_rewards = mixed_rewards.astype(gathered_rewards["ori_avg"].dtype)
            gathered_rewards["ori_avg"] = mixed_rewards
            gathered_rewards["avg"] = np.repeat(mixed_rewards[:, None], num_train_timesteps, axis=1)
            if accelerator.is_main_process:
                wandb.log(
                    {
                        "reward_mixed_std": float(mixed_rewards.std()),
                        **{f"reward_mix_{key}": value for key, value in reward_mix_stats.items()},
                    },
                    step=global_step,
                )

        if config.per_prompt_stat_tracking:
            prompt_ids = accelerator.gather(samples["prompt_ids"]).cpu().numpy()
            decoded_prompts = pipeline.tokenizer.batch_decode(prompt_ids, skip_special_tokens=True)
            stat_group_keys = accelerator.gather(samples["rollout_group_ids"]).cpu().numpy()
            advantages = stat_tracker.update(stat_group_keys, gathered_rewards["avg"])
            if accelerator.is_local_main_process:
                print("len(prompts)", len(decoded_prompts))
                print("len unique prompts", len(set(decoded_prompts)))
                print("len rollout groups", len(set(np.asarray(stat_group_keys).reshape(-1).tolist())))
            group_size, trained_prompt_num = stat_tracker.get_stats()
            zero_std_ratio, reward_std_mean = calculate_zero_std_ratio(stat_group_keys, gathered_rewards)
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
        samples.pop("rollout_group_ids", None)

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
                                    with adapter_disabled(transformer):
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
                        info = defaultdict(list)
                if should_update_ema(config, accelerator):
                    ema.step(transformer_trainable_parameters, global_step)

        epoch += 1


if __name__ == "__main__":
    app.run(main)
