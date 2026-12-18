from collections import defaultdict
import contextlib
import os
import shutil
import datetime
from concurrent import futures
import time
import json
import hashlib
from absl import app, flags
from transformers import CLIPTokenizer, T5TokenizerFast
from accelerate import Accelerator
from ml_collections import config_flags
from accelerate.utils import set_seed, ProjectConfiguration
from accelerate.logging import get_logger
from diffusers import AutoencoderKL, FlowMatchEulerDiscreteScheduler
from diffusers.utils.torch_utils import is_compiled_module
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
T2I_DISTILL_ROOT = REPO_ROOT / "third_party" / "T2I-Distill"
sys.path.insert(0, str(T2I_DISTILL_ROOT))
from transformers.integrations.deepspeed import (
    is_deepspeed_zero3_enabled,
    set_hf_deepspeed_config,
    unset_hf_deepspeed_config,
)
import numpy as np
import flow_grpo.prompts
import flow_grpo.rewards
from flow_grpo.reward_mixing import MODES as REWARD_MIX_MODES, mix_rewards
from flow_grpo.prompt_mix import MixedTaskPromptDataset
from flow_grpo.stat_tracking import PerPromptStatTracker
from flow_grpo.diffusers_patch.meanflow_flux_pipeline_with_logprob import (
    meanflow_compute_log_prob,
    meanflow_pipeline_with_logprob,
    prepare_flowmap_timesteps,
)
from flow_grpo.diffusers_patch.train_dreambooth_lora_flux import encode_prompt
import torch

import wandb
from functools import partial
import tqdm
import tempfile
from PIL import Image, ImageDraw, ImageFont
from peft import LoraConfig, get_peft_model, set_peft_model_state_dict, PeftModel
import random
from types import SimpleNamespace
from torch.utils.data import Dataset, DataLoader, Sampler
from flow_grpo.ema import EMAModuleWrapper

from model.mmdit_flux import FluxTransformer2DModelDualTimestepTimestepX1GuidanceX1
from model.pipeline import FluxPipeline_MeanFlow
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
    def __init__(self, dataset, split='train'):
        self.file_path = os.path.join(dataset, f'{split}.txt')
        with open(self.file_path, 'r') as f:
            self.prompts = [line.strip() for line in f.readlines()]
        
    def __len__(self):
        return len(self.prompts)
    
    def __getitem__(self, idx):
        return {"prompt": self.prompts[idx], "metadata": {"_dataset_index": idx}}

    @staticmethod
    def collate_fn(examples):
        prompts = [example["prompt"] for example in examples]
        metadatas = [example["metadata"] for example in examples]
        return prompts, metadatas

class GenevalPromptDataset(Dataset):
    def __init__(self, dataset, split='train'):
        self.file_path = os.path.join(dataset, f'{split}_metadata.jsonl')
        with open(self.file_path, 'r', encoding='utf-8') as f:
            self.metadatas = [json.loads(line) for line in f]
            self.prompts = [item['prompt'] for item in self.metadatas]
        
    def __len__(self):
        return len(self.prompts)
    
    def __getitem__(self, idx):
        metadata = dict(self.metadatas[idx])
        metadata["_dataset_index"] = idx
        return {"prompt": self.prompts[idx], "metadata": metadata}

    @staticmethod
    def collate_fn(examples):
        prompts = [example["prompt"] for example in examples]
        metadatas = [example["metadata"] for example in examples]
        return prompts, metadatas

class DistributedKRepeatSampler(Sampler):
    def __init__(self, dataset, batch_size, k, num_replicas, rank, seed=0):
        self.dataset = dataset
        self.batch_size = batch_size  # Batch size per replica
        self.k = k                    # Number of repetitions per sample
        self.num_replicas = num_replicas  # Total number of replicas
        self.rank = rank              # Current replica rank
        self.seed = seed              # Random seed for synchronization
        
        # Compute the number of unique samples needed per iteration
        self.total_samples = self.num_replicas * self.batch_size
        assert self.total_samples % self.k == 0, f"k can not divide n*b, k{k}-num_replicas{num_replicas}-batch_size{batch_size}"
        self.m = self.total_samples // self.k  # Number of unique samples
        self.epoch = 0

    def __iter__(self):
        while True:
            # Generate a deterministic random sequence to ensure all replicas are synchronized
            g = torch.Generator()
            g.manual_seed(self.seed + self.epoch)
            
            # Randomly select m unique samples
            indices = torch.randperm(len(self.dataset), generator=g)[:self.m].tolist()
            
            # Repeat each sample k times to generate n*b total samples
            repeated_indices = [idx for idx in indices for _ in range(self.k)]
            
            # Shuffle to ensure uniform distribution
            shuffled_indices = torch.randperm(len(repeated_indices), generator=g).tolist()
            shuffled_samples = [repeated_indices[i] for i in shuffled_indices]
            
            # Split samples to each replica
            per_card_samples = []
            for i in range(self.num_replicas):
                start = i * self.batch_size
                end = start + self.batch_size
                per_card_samples.append(shuffled_samples[start:end])
            
            # Return current replica's sample indices
            yield per_card_samples[self.rank]
    
    def set_epoch(self, epoch):
        self.epoch = epoch  # Used to synchronize random state across epochs


def compute_text_embeddings(prompt, text_encoders, tokenizers, max_sequence_length, device):
    with torch.no_grad():
        prompt_embeds, pooled_prompt_embeds, text_ids = encode_prompt(
            text_encoders, tokenizers, prompt, max_sequence_length
        )
        prompt_embeds = prompt_embeds.to(device)
        pooled_prompt_embeds = pooled_prompt_embeds.to(device)
        text_ids = text_ids.to(device)
    return prompt_embeds, pooled_prompt_embeds

def calculate_zero_std_ratio(prompts, gathered_rewards):
    """
    Calculate the proportion of unique prompts whose reward standard deviation is zero.
    
    Args:
        prompts: List of prompts.
        gathered_rewards: Dictionary containing rewards, must include the key 'ori_avg'.
        
    Returns:
        zero_std_ratio: Proportion of prompts with zero standard deviation.
        prompt_std_devs: Mean standard deviation across all unique prompts.
    """
    # Convert prompt list to NumPy array
    prompt_array = np.array(prompts)
    
    # Get unique prompts and their group information
    unique_prompts, inverse_indices, counts = np.unique(
        prompt_array, 
        return_inverse=True,
        return_counts=True
    )
    
    # Group rewards for each prompt
    grouped_rewards = gathered_rewards['ori_avg'][np.argsort(inverse_indices)]
    split_indices = np.cumsum(counts)[:-1]
    reward_groups = np.split(grouped_rewards, split_indices)
    
    # Calculate standard deviation for each group
    prompt_std_devs = np.array([np.std(group) for group in reward_groups])
    
    # Calculate the ratio of zero standard deviation
    zero_std_count = np.count_nonzero(prompt_std_devs == 0)
    zero_std_ratio = zero_std_count / len(prompt_std_devs)
    
    return zero_std_ratio, prompt_std_devs.mean()

def create_generator(prompts, base_seed):
    generators = []
    for prompt in prompts:
        # Use a stable hash (SHA256), then convert it to an integer seed
        hash_digest = hashlib.sha256(prompt.encode()).digest()
        prompt_hash_int = int.from_bytes(hash_digest[:4], 'big')  # Take the first 4 bytes as part of the seed
        seed = (base_seed + prompt_hash_int) % (2**31) # Ensure the number is within a valid range
        gen = torch.Generator().manual_seed(seed)
        generators.append(gen)
    return generators


def _flowmap_image_seq_len(resolution, vae_scale_factor):
    packed_h = 2 * (int(resolution) // vae_scale_factor)
    packed_w = 2 * (int(resolution) // vae_scale_factor)
    return (packed_h // 2) * (packed_w // 2)


def _compute_flowmap_step_stds(flowmap_times, config):
    kernel_type = getattr(config.sample, "flowmap_kernel_type", "renoise")
    valid_mask = flowmap_times["valid_mask"]
    final_sde_mask = flowmap_times["final_sde_mask"]
    t_sigmas = flowmap_times["t_sigmas"].to(torch.float32)
    r_sigmas = flowmap_times["r_sigmas"].to(torch.float32)
    s_sigmas = flowmap_times["s_sigmas"].to(torch.float32)
    h_sigmas = flowmap_times["h_sigmas"].to(torch.float32)
    step_stds = torch.zeros_like(t_sigmas)

    if kernel_type == "renoise":
        valid_stds = (r_sigmas - s_sigmas) / torch.clamp(1 - s_sigmas, min=1e-6)
    elif kernel_type == "cm_t0":
        noise_level = float(getattr(config.sample, "flowmap_endpoint_noise_level", config.sample.noise_level))
        valid_stds = noise_level * r_sigmas
    elif kernel_type == "endpoint_sde":
        noise_level = float(getattr(config.sample, "flowmap_endpoint_noise_level", config.sample.noise_level))
        k_sigmas = (r_sigmas - s_sigmas) / torch.clamp(1 - s_sigmas, min=1e-6)
        valid_stds = noise_level * torch.sqrt(torch.clamp(k_sigmas * s_sigmas, min=0.0))
    elif kernel_type == "post_flow_sde":
        noise_level = float(
            getattr(
                config.sample,
                "flowmap_post_sde_noise_level",
                getattr(config.sample, "flowmap_endpoint_noise_level", config.sample.noise_level),
            )
        )
        valid_stds = noise_level * torch.sqrt(
            torch.clamp(2 * h_sigmas * r_sigmas / torch.clamp(1 - r_sigmas, min=1e-6), min=0.0)
        )
    else:
        raise ValueError(f"unknown flowmap_kernel_type: {kernel_type}")

    step_stds = torch.where(valid_mask, valid_stds, step_stds)
    if torch.any(final_sde_mask):
        if getattr(config.sample, "flowmap_final_step_mode", "deterministic") == "final_tail_ode":
            final_stds = torch.zeros_like(t_sigmas)
        else:
            noise_level = float(getattr(config.sample, "flowmap_final_sde_noise_level", config.sample.noise_level))
            sigma_delta = torch.clamp(t_sigmas - r_sigmas, min=0.0)
            final_stds = noise_level * torch.sqrt(
                torch.clamp(t_sigmas * sigma_delta / torch.clamp(1 - t_sigmas, min=1e-6), min=0.0)
            )
        step_stds = torch.where(final_sde_mask, final_stds, step_stds)
    return step_stds


def log_flowmap_schedule(config, pipeline):
    if not hasattr(config.sample, "flowmap_delta") and not hasattr(config.sample, "flowmap_k"):
        return

    try:
        image_seq_len = _flowmap_image_seq_len(config.resolution, pipeline.vae_scale_factor)
        _, _, flowmap_times = prepare_flowmap_timesteps(
            scheduler=pipeline.scheduler,
            num_inference_steps=config.sample.num_steps,
            device=torch.device("cpu"),
            image_seq_len=image_seq_len,
            flowmap_delta=config.sample.flowmap_delta,
            flowmap_k=getattr(config.sample, "flowmap_k", None),
            randomize_nodes=getattr(config.sample, "flowmap_random_nodes", False),
            min_node_gap=getattr(config.sample, "flowmap_min_node_gap", 0.0),
            final_step_mode=getattr(config.sample, "flowmap_final_step_mode", "deterministic"),
            final_sde_delta=getattr(config.sample, "flowmap_final_sde_delta", None),
            terminal_base_sigma=getattr(config.sample, "flowmap_terminal_base_sigma", None),
            flowmap_sde_h_schedule=getattr(config.sample, "flowmap_sde_h_schedule", None),
            flowmap_sde_h_num_steps=getattr(config.sample, "flowmap_sde_h_num_steps", 6),
            flowmap_kernel_type=getattr(config.sample, "flowmap_kernel_type", "renoise"),
        )
        step_stds = _compute_flowmap_step_stds(flowmap_times, config)
    except Exception as exc:
        logger.warning(f"Failed to summarize flowmap schedule: {exc}")
        return

    logger.info("  Flowmap schedule:")
    logger.info(
        "    kernel=%s steps=%s image_seq_len=%s vae_scale_factor=%s",
        getattr(config.sample, "flowmap_kernel_type", "renoise"),
        config.sample.num_steps,
        image_seq_len,
        pipeline.vae_scale_factor,
    )
    for step_idx in range(len(step_stds)):
        logger.info(
            "    step %d: valid=%s final_sde=%s t=%.9f r=%.9f s=%.9f h=%.9f std=%.9f",
            step_idx,
            bool(flowmap_times["valid_mask"][step_idx].item()),
            bool(flowmap_times["final_sde_mask"][step_idx].item()),
            float(flowmap_times["t_sigmas"][step_idx].item()),
            float(flowmap_times["r_sigmas"][step_idx].item()),
            float(flowmap_times["s_sigmas"][step_idx].item()),
            float(flowmap_times["h_sigmas"][step_idx].item()),
            float(step_stds[step_idx].item()),
        )


def compute_log_prob(transformer, pipeline, sample, j, config):
    return meanflow_compute_log_prob(
        transformer,
        pipeline,
        sample,
        j,
        guidance_scale=config.sample.guidance_scale,
        final_sde_noise_level=getattr(config.sample, "flowmap_final_sde_noise_level", config.sample.noise_level),
        flowmap_kernel_type=getattr(config.sample, "flowmap_kernel_type", "renoise"),
        flowmap_endpoint_noise_level=getattr(config.sample, "flowmap_endpoint_noise_level", config.sample.noise_level),
        flowmap_endpoint_detach_m1=getattr(config.sample, "flowmap_endpoint_detach_m1", True),
        flowmap_post_sde_noise_level=getattr(
            config.sample,
            "flowmap_post_sde_noise_level",
            getattr(config.sample, "flowmap_endpoint_noise_level", config.sample.noise_level),
        ),
    )

def full_eval_passes(config):
    use_ema = bool(getattr(config.train, "ema", False))
    passes = [("eval", use_ema)]
    if use_ema and bool(getattr(config, "eval_raw", False)):
        passes.append(("eval_raw", False))
    return passes


def should_run_full_eval(config, epoch, global_step):
    eval_freq_steps = int(getattr(config, "eval_freq_steps", 0) or 0)
    if eval_freq_steps > 0:
        return global_step > 0 and global_step % eval_freq_steps == 0
    return epoch % config.eval_freq == 0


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


def gather_eval_tensor(accelerator, value):
    gather_for_metrics = getattr(accelerator, "gather_for_metrics", None)
    return gather_for_metrics(value) if callable(gather_for_metrics) else accelerator.gather(value)


def eval_generators_for_metadata(prompt_metadata, device, base_seed):
    return [
        torch.Generator(device=device).manual_seed(int(base_seed) + int(metadata["_dataset_index"]))
        for metadata in prompt_metadata
    ]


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
            max_sequence_length=int(getattr(config.sample, "max_sequence_length", 256)),
            device=accelerator.device
        )
        with autocast():
            with torch.no_grad():
                images, _, _, _, _, _ = meanflow_pipeline_with_logprob(
                    pipeline,
                    prompt_embeds=prompt_embeds,
                    pooled_prompt_embeds=pooled_prompt_embeds,
                    num_inference_steps=config.sample.eval_num_steps,
                    guidance_scale=config.sample.guidance_scale,
                    output_type="pt",
                    height=config.resolution,
                    width=config.resolution, 
                    flowmap_delta=config.sample.flowmap_delta,
                    flowmap_k=getattr(config.sample, "flowmap_k", None),
                        flowmap_terminal_base_sigma=getattr(config.sample, "flowmap_terminal_base_sigma", None),
                    flowmap_final_step_mode=getattr(config.sample, "flowmap_final_step_mode", "deterministic"),
                    flowmap_final_sde_delta=getattr(config.sample, "flowmap_final_sde_delta", None),
                    flowmap_final_sde_noise_level=getattr(config.sample, "flowmap_final_sde_noise_level", config.sample.noise_level),
                    flowmap_kernel_type=getattr(config.sample, "flowmap_kernel_type", "renoise"),
                    flowmap_endpoint_noise_level=getattr(
                        config.sample,
                        "flowmap_eval_endpoint_noise_level",
                        0.0 if getattr(config.sample, "flowmap_kernel_type", "renoise") == "endpoint_sde" else getattr(config.sample, "flowmap_endpoint_noise_level", config.sample.noise_level),
                    ),
                        flowmap_endpoint_detach_m1=getattr(config.sample, "flowmap_endpoint_detach_m1", True),
                        flowmap_post_sde_noise_level=getattr(
                            config.sample,
                            "flowmap_eval_post_sde_noise_level",
                            0.0 if getattr(config.sample, "flowmap_kernel_type", "renoise") == "post_flow_sde" else getattr(config.sample, "flowmap_post_sde_noise_level", getattr(config.sample, "flowmap_endpoint_noise_level", config.sample.noise_level)),
                        ),
                    flowmap_sde_h_schedule=getattr(config.sample, "flowmap_sde_h_schedule", None),
                    flowmap_sde_h_num_steps=getattr(config.sample, "flowmap_sde_h_num_steps", 6),
                    generator=eval_generators_for_metadata(
                        prompt_metadata,
                        accelerator.device,
                        getattr(config, "eval_seed", config.seed),
                    ),
                )
        rewards = executor.submit(reward_fn, images, prompts, prompt_metadata, only_strict=False)
        # yield to to make sure reward computation starts
        time.sleep(0)
        rewards, reward_metadata = rewards.result()

        for key, value in rewards.items():
            rewards_gather = gather_eval_tensor(
                accelerator,
                torch.as_tensor(value, device=accelerator.device),
            ).cpu().numpy()
            all_rewards[key].append(rewards_gather)
    
    last_batch_images_gather = gather_eval_tensor(
        accelerator,
        torch.as_tensor(images, device=accelerator.device),
    ).cpu().numpy()
    last_batch_prompt_ids = tokenizers[0](
        prompts,
        padding="max_length",
        max_length=256,
        truncation=True,
        return_tensors="pt",
    ).input_ids.to(accelerator.device)
    last_batch_prompt_ids_gather = gather_eval_tensor(accelerator, last_batch_prompt_ids).cpu().numpy()
    last_batch_prompts_gather = pipeline.tokenizer.batch_decode(
        last_batch_prompt_ids_gather, skip_special_tokens=True
    )
    last_batch_rewards_gather = {}
    for key, value in rewards.items():
        last_batch_rewards_gather[key] = gather_eval_tensor(
            accelerator,
            torch.as_tensor(value, device=accelerator.device),
        ).cpu().numpy()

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


def eval(
    pipeline,
    test_dataloader,
    text_encoders,
    tokenizers,
    config,
    accelerator,
    global_step,
    epoch,
    reward_fn,
    executor,
    autocast,
    num_train_timesteps,
    ema,
    transformer_trainable_parameters,
    use_ema=None,
    metric_prefix="eval",
    reward_key_map=None,
    extra_targets=(),
):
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


def _delta_tag(value):
    if isinstance(value, (list, tuple)):
        return "deltas" + "-".join(_safe_float_tag(v) for v in value)
    return "delta" + _safe_float_tag(value)


def _last_delta(value):
    if isinstance(value, (list, tuple)):
        return value[-1]
    return value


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

    for i, rec in enumerate(records):
        y = i * row_h
        target_line = "Prompt {} target: {} | seed {}".format(i, rec["target_text"], rec["seed"])
        draw.text((margin, y + 8), target_line[:150], fill="black", font=font)
        base_label = "Base MeanFlow Flux | OCR reward {:.3f}".format(rec["base_reward"])
        ckpt_label = "{} | OCR reward {:.3f}".format(rec["checkpoint_name"], rec["checkpoint_reward"])
        y_label = y + prompt_h
        draw.text((margin, y_label + 10), base_label, fill="black", font=font)
        draw.text((margin + width + gap, y_label + 10), ckpt_label, fill="black", font=font)
        y_img = y + prompt_h + label_h
        canvas.paste(base_images[i].resize((width, height)), (margin, y_img))
        canvas.paste(checkpoint_images[i].resize((width, height)), (margin + width + gap, y_img))

    canvas.save(out_path)


def _score_checkpoint_compare_images(images, prompts, skip_ocr):
    if skip_ocr:
        return [0.0 for _ in images]
    from flow_grpo.ocr import OcrScorer

    scorer = OcrScorer(use_gpu=False)
    return [float(x) for x in scorer(images, prompts)]


def _generate_checkpoint_compare_images(pipeline, prompts, seeds, outdir, prefix, height, width, steps, guidance_scale, flowmap_delta, flowmap_k, max_sequence_length, device, force, autocast, final_step_mode="deterministic", final_sde_delta=None, final_sde_noise_level=0.7, flowmap_correlated_noise=False, flowmap_kernel_type="renoise", flowmap_endpoint_noise_level=0.7, flowmap_endpoint_detach_m1=True, flowmap_terminal_base_sigma=None, flowmap_post_sde_noise_level=None, flowmap_sde_h_schedule=None, flowmap_sde_h_num_steps=6):
    outdir.mkdir(parents=True, exist_ok=True)
    images = []
    for i, (prompt, seed) in enumerate(zip(prompts, seeds)):
        path = outdir / f"prompt_{i:02d}_{prefix}_seed{seed}.png"
        if path.is_file() and not force:
            image = Image.open(path).convert("RGB")
            logger.info(f"Reusing checkpoint inference image: {path}")
        else:
            generator = torch.Generator(device=device).manual_seed(seed)
            with torch.no_grad():
                with autocast():
                    image, _, _, _, _, _ = meanflow_pipeline_with_logprob(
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
                        flowmap_delta=flowmap_delta,
                        flowmap_k=flowmap_k,
                        flowmap_terminal_base_sigma=flowmap_terminal_base_sigma,
                        flowmap_final_step_mode=final_step_mode,
                        flowmap_final_sde_delta=final_sde_delta,
                        flowmap_final_sde_noise_level=final_sde_noise_level,
                        flowmap_correlated_noise=flowmap_correlated_noise,
                        flowmap_kernel_type=flowmap_kernel_type,
                        flowmap_endpoint_noise_level=flowmap_endpoint_noise_level,
                        flowmap_endpoint_detach_m1=flowmap_endpoint_detach_m1,
                        flowmap_post_sde_noise_level=flowmap_post_sde_noise_level,
                        flowmap_sde_h_schedule=flowmap_sde_h_schedule,
                        flowmap_sde_h_num_steps=flowmap_sde_h_num_steps,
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
        flowmap_delta = getattr(infer_cfg, "flowmap_delta", config.sample.flowmap_delta)
        flowmap_k = getattr(infer_cfg, "flowmap_k", getattr(config.sample, "flowmap_k", None))
        flowmap_terminal_base_sigma = getattr(infer_cfg, "flowmap_terminal_base_sigma", getattr(config.sample, "flowmap_terminal_base_sigma", None))
        max_sequence_length = int(getattr(infer_cfg, "max_sequence_length", getattr(config.sample, "max_sequence_length", 256)))
        force = bool(getattr(infer_cfg, "force", False))
        skip_ocr = bool(getattr(infer_cfg, "skip_ocr", False))
        output_root = Path(getattr(infer_cfg, "output_root", "") or Path(config.save_dir) / "checkpoint_compare")
        final_step_mode = getattr(infer_cfg, "final_step_mode", getattr(config.sample, "flowmap_final_step_mode", "deterministic"))
        final_sde_delta = getattr(infer_cfg, "final_sde_delta", getattr(config.sample, "flowmap_final_sde_delta", None))
        final_sde_noise_level = getattr(infer_cfg, "final_sde_noise_level", getattr(config.sample, "flowmap_final_sde_noise_level", config.sample.noise_level))
        flowmap_correlated_noise = bool(getattr(infer_cfg, "flowmap_correlated_noise", False))
        flowmap_kernel_type = getattr(infer_cfg, "flowmap_kernel_type", getattr(config.sample, "flowmap_kernel_type", "renoise"))
        flowmap_endpoint_noise_level = float(getattr(infer_cfg, "flowmap_endpoint_noise_level", getattr(config.sample, "flowmap_endpoint_noise_level", config.sample.noise_level)))
        flowmap_endpoint_detach_m1 = bool(getattr(infer_cfg, "flowmap_endpoint_detach_m1", getattr(config.sample, "flowmap_endpoint_detach_m1", True)))
        flowmap_post_sde_noise_level = getattr(
            infer_cfg,
            "flowmap_post_sde_noise_level",
            0.0 if flowmap_kernel_type == "post_flow_sde" else getattr(config.sample, "flowmap_post_sde_noise_level", flowmap_endpoint_noise_level),
        )
        flowmap_sde_h_schedule = getattr(infer_cfg, "flowmap_sde_h_schedule", getattr(config.sample, "flowmap_sde_h_schedule", None))
        flowmap_sde_h_num_steps = int(getattr(infer_cfg, "flowmap_sde_h_num_steps", getattr(config.sample, "flowmap_sde_h_num_steps", 6)))
        run_tag = f"{_delta_tag(flowmap_delta)}_seq{max_sequence_length}"
        if flowmap_k is not None:
            run_tag = f"{run_tag}_k{_delta_tag(flowmap_k)}"
        if flowmap_terminal_base_sigma is not None:
            run_tag = f"{run_tag}_tnode{_safe_float_tag(flowmap_terminal_base_sigma)}"
        if final_step_mode != "deterministic":
            final_delta_tag = _safe_float_tag(final_sde_delta if final_sde_delta is not None else _last_delta(flowmap_delta))
            run_tag = f"{run_tag}_{final_step_mode}_fd{final_delta_tag}_nl{_safe_float_tag(final_sde_noise_level)}"
        if flowmap_kernel_type != "renoise":
            run_tag = f"{run_tag}_{flowmap_kernel_type}_a{_safe_float_tag(flowmap_post_sde_noise_level if flowmap_kernel_type == 'post_flow_sde' else flowmap_endpoint_noise_level)}"
            if flowmap_kernel_type == "post_flow_sde":
                run_tag = f"{run_tag}_hflowgrpo{flowmap_sde_h_num_steps}"
            if not flowmap_endpoint_detach_m1:
                run_tag = f"{run_tag}_m1grad"
        if flowmap_correlated_noise:
            run_tag = f"{run_tag}_corrnoise"
        base_outdir = output_root / f"base_meanflow_flux_{run_tag}"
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
                        flowmap_delta,
                        flowmap_k,
                        max_sequence_length,
                        accelerator.device,
                        force,
                        autocast,
                        final_step_mode=final_step_mode,
                        final_sde_delta=final_sde_delta,
                        final_sde_noise_level=final_sde_noise_level,
                        flowmap_correlated_noise=flowmap_correlated_noise,
                        flowmap_kernel_type=flowmap_kernel_type,
                        flowmap_endpoint_noise_level=flowmap_endpoint_noise_level,
                    flowmap_endpoint_detach_m1=flowmap_endpoint_detach_m1,
                    flowmap_terminal_base_sigma=flowmap_terminal_base_sigma,
                    flowmap_post_sde_noise_level=flowmap_post_sde_noise_level,
                    flowmap_sde_h_schedule=flowmap_sde_h_schedule,
                    flowmap_sde_h_num_steps=flowmap_sde_h_num_steps,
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
                    flowmap_delta,
                    flowmap_k,
                    max_sequence_length,
                    accelerator.device,
                    force,
                    autocast,
                    final_step_mode=final_step_mode,
                    final_sde_delta=final_sde_delta,
                    final_sde_noise_level=final_sde_noise_level,
                    flowmap_correlated_noise=flowmap_correlated_noise,
                    flowmap_kernel_type=flowmap_kernel_type,
                    flowmap_endpoint_noise_level=flowmap_endpoint_noise_level,
                    flowmap_endpoint_detach_m1=flowmap_endpoint_detach_m1,
                    flowmap_terminal_base_sigma=flowmap_terminal_base_sigma,
                    flowmap_post_sde_noise_level=flowmap_post_sde_noise_level,
                    flowmap_sde_h_schedule=flowmap_sde_h_schedule,
                    flowmap_sde_h_num_steps=flowmap_sde_h_num_steps,
                )
            finally:
                pipeline.transformer = original_transformer
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            base_rewards = _score_checkpoint_compare_images(base_images, CHECKPOINT_COMPARE_PROMPTS, skip_ocr)
            checkpoint_rewards = _score_checkpoint_compare_images(checkpoint_images, CHECKPOINT_COMPARE_PROMPTS, skip_ocr)
            records = []
            for i, prompt in enumerate(CHECKPOINT_COMPARE_PROMPTS):
                records.append(
                    {
                        "prompt_index": i,
                        "target_text": _checkpoint_compare_target(prompt),
                        "seed": CHECKPOINT_COMPARE_SEEDS[i],
                        "base_reward": base_rewards[i],
                        "checkpoint_reward": checkpoint_rewards[i],
                        "checkpoint_name": checkpoint_name,
                        "base_image": str((base_outdir / f"prompt_{i:02d}_base_seed{CHECKPOINT_COMPARE_SEEDS[i]}.png").resolve()),
                        "checkpoint_image": str((outdir / f"prompt_{i:02d}_{checkpoint_name}_seed{CHECKPOINT_COMPARE_SEEDS[i]}.png").resolve()),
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
                "flowmap_delta": flowmap_delta,
                "final_step_mode": final_step_mode,
                "final_sde_delta": final_sde_delta,
                "final_sde_noise_level": final_sde_noise_level,
                "flowmap_kernel_type": flowmap_kernel_type,
                "flowmap_endpoint_noise_level": flowmap_endpoint_noise_level,
                "flowmap_endpoint_detach_m1": flowmap_endpoint_detach_m1,
                "flowmap_post_sde_noise_level": flowmap_post_sde_noise_level,
                "flowmap_sde_h_schedule": flowmap_sde_h_schedule,
                "flowmap_sde_h_num_steps": flowmap_sde_h_num_steps,
                "max_sequence_length": max_sequence_length,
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
    model = model._orig_mod if is_compiled_module(model) else model
    return model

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
            "resume must use its own raw lora/ and matching optimizer and EMA state."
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


def rollout_group_ids_for_batch(dataset_indices, epoch, batch_index, num_batches_per_epoch, dataset_size):
    batch_offset = (int(epoch) * int(num_batches_per_epoch) + int(batch_index)) * int(dataset_size)
    return dataset_indices.long() + batch_offset


def reward_mix_mode_from_config(config):
    reward_mix = config.get("reward_mix", None)
    mode = "none" if reward_mix is None else reward_mix.mode
    if mode not in REWARD_MIX_MODES:
        raise ValueError(f"Unknown config.reward_mix.mode {mode!r}; expected one of {REWARD_MIX_MODES}.")
    return mode


def validate_num_processes(config, actual_num_processes):
    expected = getattr(config, "expected_num_processes", None)
    if expected is not None and int(actual_num_processes) != int(expected):
        raise ValueError(
            f"This MeanFlow OCR GRPO config requires exactly {expected} processes; "
            f"got {actual_num_processes}."
        )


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


RESUME_CONFIG_PATHS = (
    "expected_num_processes",
    "resolution",
    "mixed_precision",
    "use_lora",
    "sample.num_steps",
    "sample.train_batch_size",
    "sample.num_image_per_prompt",
    "sample.num_batches_per_epoch",
    "sample.flowmap_kernel_type",
    "sample.flowmap_post_sde_noise_level",
    "sample.flowmap_final_step_mode",
    "train.batch_size",
    "train.gradient_accumulation_steps",
    "train.num_inner_epochs",
    "train.timestep_fraction",
    "train.learning_rate",
    "train.beta",
    "train.clip_range",
    "train.ema",
)


def _nested_config_value(config, path):
    value = config
    for key in path.split("."):
        if isinstance(value, dict):
            if key not in value:
                return None
            value = value[key]
        else:
            value = getattr(value, key, None)
        if value is None:
            return None
    return value


def validate_resume_training_config(saved_config, current_config, actual_num_processes):
    mismatches = []
    for path in RESUME_CONFIG_PATHS:
        saved_value = _nested_config_value(saved_config, path)
        current_value = _nested_config_value(current_config, path)
        if saved_value != current_value:
            mismatches.append(f"{path}: saved={saved_value!r}, current={current_value!r}")

    saved_processes = _nested_config_value(saved_config, "expected_num_processes")
    if saved_processes != int(actual_num_processes):
        mismatches.append(
            f"actual_num_processes: saved={saved_processes!r}, current={int(actual_num_processes)!r}"
        )
    if mismatches:
        raise ValueError("resume checkpoint config does not match this run: " + "; ".join(mismatches))


def ema_state_to_cpu(ema):
    state = ema.state_dict()
    return {
        "decay": state.get("decay"),
        "ema_parameters": [p.detach().cpu() for p in state.get("ema_parameters", [])],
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

    rng_path = state_root / f"rng_state_rank{accelerator.process_index}.pt"
    atomic_torch_save(get_rng_state(), rng_path)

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
        raise FileNotFoundError(f"resume checkpoint is missing training state: {trainer_state_path}")

    trainer_state = torch.load(trainer_state_path, map_location="cpu", weights_only=False)
    validate_resume_training_config(
        trainer_state.get("config", {}),
        config,
        accelerator.num_processes,
    )
    optimizer.load_state_dict(trainer_state["optimizer"])
    if config.train.ema:
        if trainer_state.get("ema") is None:
            raise RuntimeError(f"resume checkpoint is missing EMA state: {trainer_state_path}")
        ema.load_state_dict(trainer_state["ema"])

    rng_path = state_root / f"rng_state_rank{accelerator.process_index}.pt"
    if not rng_path.is_file():
        raise FileNotFoundError(f"resume checkpoint is missing rank RNG state: {rng_path}")
    set_rng_state(torch.load(rng_path, map_location="cpu", weights_only=False))

    epoch = int(trainer_state.get("epoch", 0))
    global_step = int(trainer_state.get("global_step", 0))
    logger.info(f"Resumed training state from {resume_root}: epoch={epoch}, global_step={global_step}")
    return epoch, global_step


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


def should_update_ema(config, accelerator):
    return bool(config.train.ema and accelerator.sync_gradients)


def ema_optimization_index(global_step):
    return max(int(global_step) - 1, 0)

def main(_):
    # basic Accelerate and logging setup
    config = FLAGS.config

    unique_id = datetime.datetime.now().strftime("%Y.%m.%d_%H.%M.%S")
    if not config.run_name:
        config.run_name = unique_id
    else:
        config.run_name += "_" + unique_id

    # number of stochastic transitions within each trajectory to train on
    num_rollout_timesteps = config.sample.num_steps
    if getattr(config.sample, "flowmap_final_step_mode", "deterministic") == "final_tail_sde":
        num_rollout_timesteps += 1
    num_train_timesteps = int(num_rollout_timesteps * config.train.timestep_fraction)

    accelerator_config = ProjectConfiguration(
        project_dir=os.path.join(config.logdir, config.run_name),
        automatic_checkpoint_naming=True,
        total_limit=config.num_checkpoint_limit,
    )

    accelerator = Accelerator(
        # log_with="wandb",
        mixed_precision=config.mixed_precision,
        project_config=accelerator_config,
        # we always accumulate gradients across timesteps; we want config.train.gradient_accumulation_steps to be the
        # number of *samples* we accumulate across, so we need to multiply by the number of training timesteps to get
        # the total number of optimizer steps to accumulate across.
        gradient_accumulation_steps=config.train.gradient_accumulation_steps * num_train_timesteps,
    )
    if accelerator.is_main_process:
        wandb.init(
            project="flow_grpo",
            name=config.run_name,
            config=config.to_dict() if hasattr(config, "to_dict") else dict(config),
            # mode="disabled"
        )
        # accelerator.init_trackers(
        #     project_name="flow-grpo",
        #     config=config.to_dict(),
        #     init_kwargs={"wandb": {"name": config.run_name}},
        # )
    logger.info(f"\n{config}")

    resume_root = validate_resume_checkpoint(
        resolve_resume_checkpoint(config.resume_from),
        getattr(config.train, "lora_path", None),
        require_lora=config.use_lora,
    )
    validate_num_processes(config, accelerator.num_processes)
    # fail on a misspelled mix mode now, not after the first rollout
    reward_mix_mode_from_config(config)

    # set seed (device_specific is very important to get different prompts on different devices)
    set_seed(config.seed, device_specific=True)

    # load scheduler, tokenizer and MeanFlow Flux models.
    noise_scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
        config.pretrained.model, subfolder="scheduler"
    )
    transformer = FluxTransformer2DModelDualTimestepTimestepX1GuidanceX1.from_pretrained(
        config.pretrained.model,
        subfolder="transformer",
        revision=None,
        variant=None,
        low_cpu_mem_usage=False,
    )
    checkpoint = torch.load(config.pretrained.meanflow_checkpoint, map_location="cpu", weights_only=True)
    state_dict = checkpoint["module"] if isinstance(checkpoint, dict) and "module" in checkpoint else checkpoint
    missing_keys, unexpected_keys = transformer.load_state_dict(state_dict, strict=False)
    logger.info(f"Loaded MeanFlow checkpoint: missing={len(missing_keys)}, unexpected={len(unexpected_keys)}")

    tokenizer_one = CLIPTokenizer.from_pretrained(config.pretrained.model, subfolder="tokenizer", revision=None)
    tokenizer_two = T5TokenizerFast.from_pretrained(config.pretrained.model, subfolder="tokenizer_2", revision=None)
    text_encoder_cls_one = import_model_class_from_model_name_or_path(config.pretrained.model, revision=None)
    text_encoder_cls_two = import_model_class_from_model_name_or_path(
        config.pretrained.model, revision=None, subfolder="text_encoder_2"
    )
    text_args = SimpleNamespace(
        pretrained_model_name_or_path=config.pretrained.model,
        revision=None,
        variant=None,
    )
    text_encoder_one, text_encoder_two = load_text_encoders(text_encoder_cls_one, text_encoder_cls_two, text_args)
    vae = AutoencoderKL.from_pretrained(config.pretrained.model, subfolder="vae", revision=None, variant=None)

    pipeline = FluxPipeline_MeanFlow.from_pretrained(
        config.pretrained.model,
        scheduler=noise_scheduler,
        vae=vae,
        transformer=transformer,
        text_encoder=text_encoder_one,
        text_encoder_2=text_encoder_two,
        tokenizer=tokenizer_one,
        tokenizer_2=tokenizer_two,
        torch_dtype=torch.bfloat16 if config.mixed_precision == "bf16" else torch.float32,
    )
    # freeze parameters of models to save more memory
    pipeline.vae.requires_grad_(False)
    pipeline.text_encoder.requires_grad_(False)
    pipeline.text_encoder_2.requires_grad_(False)
    pipeline.transformer.requires_grad_(not config.use_lora)

    text_encoders = [pipeline.text_encoder, pipeline.text_encoder_2]
    tokenizers = [pipeline.tokenizer, pipeline.tokenizer_2]

    # disable safety checker
    pipeline.safety_checker = None
    # make the progress bar nicer
    pipeline.set_progress_bar_config(
        position=1,
        disable=not accelerator.is_local_main_process,
        leave=False,
        desc="Timestep",
        dynamic_ncols=True,
    )
    if accelerator.is_main_process:
        log_flowmap_schedule(config, pipeline)

    # For mixed precision training we cast all non-trainable weigths (vae, non-lora text_encoder and non-lora transformer) to half-precision
    # as these weights are only used for inference, keeping weights in full precision is not required.
    inference_dtype = torch.float32
    if accelerator.mixed_precision == "fp16":
        inference_dtype = torch.float16
    elif accelerator.mixed_precision == "bf16":
        inference_dtype = torch.bfloat16

    # Move vae and text_encoder to device and cast to inference_dtype
    pipeline.vae.to(accelerator.device, dtype=torch.float32)
    pipeline.text_encoder.to(accelerator.device, dtype=inference_dtype)
    pipeline.text_encoder_2.to(accelerator.device, dtype=inference_dtype)
    
    pipeline.transformer.to(accelerator.device)

    if config.use_lora:
        # Set correct lora layers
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
            pipeline.transformer = PeftModel.from_pretrained(
                pipeline.transformer,
                lora_path,
                is_trainable=True,
            )
            pipeline.transformer.set_adapter("default")
        else:
            pipeline.transformer = get_peft_model(pipeline.transformer, transformer_lora_config)

    if getattr(config, "activation_checkpointing", False):
        checkpointing_target = pipeline.transformer.get_base_model() if isinstance(pipeline.transformer, PeftModel) else pipeline.transformer
        if hasattr(checkpointing_target, "enable_gradient_checkpointing"):
            checkpointing_target.enable_gradient_checkpointing()
        elif hasattr(checkpointing_target, "gradient_checkpointing"):
            checkpointing_target.gradient_checkpointing = True
        else:
            raise AttributeError("Transformer does not support activation checkpointing")
        logger.info("Enabled activation checkpointing on transformer")
    
    transformer = pipeline.transformer
    transformer_trainable_parameters = list(filter(lambda p: p.requires_grad, transformer.parameters()))
    
    # Enable TF32 for faster training on Ampere GPUs,
    # cf https://pytorch.org/docs/stable/notes/cuda.html#tensorfloat-32-tf32-on-ampere-devices
    if config.allow_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True

    # Initialize the optimizer
    if config.train.use_8bit_adam:
        try:
            import bitsandbytes as bnb
        except ImportError:
            raise ImportError(
                "Please install bitsandbytes to use 8-bit Adam. You can do so by running `pip install bitsandbytes`"
            )

        optimizer_cls = bnb.optim.AdamW8bit
    else:
        optimizer_cls = torch.optim.AdamW

    optimizer = optimizer_cls(
        transformer_trainable_parameters,
        lr=config.train.learning_rate,
        betas=(config.train.adam_beta1, config.train.adam_beta2),
        weight_decay=config.train.adam_weight_decay,
        eps=config.train.adam_epsilon,
    )

    if config.prompt_fn == "general_ocr":
        train_dataset = build_train_prompt_dataset(config)
        test_dataset = TextPromptDataset(config.dataset, 'test')
        if prompt_mix_enabled(config):
            logger.info(f"Mixed training prompts: {train_dataset.composition()} "
                        f"(OCR fraction {float(config.train_prompt_mix.ocr_fraction):.2f})")

        # Create an infinite-loop DataLoader
        train_sampler = DistributedKRepeatSampler( 
            dataset=train_dataset,
            batch_size=config.sample.train_batch_size,
            k=config.sample.num_image_per_prompt,
            num_replicas=accelerator.num_processes,
            rank=accelerator.process_index,
            seed=42
        )

        # Create a DataLoader; note that shuffling is not needed here because it’s controlled by the Sampler.
        train_dataloader = DataLoader(
            train_dataset,
            batch_sampler=train_sampler,
            num_workers=0,
            collate_fn=TextPromptDataset.collate_fn,
            # persistent_workers=True
        )

        # Create a regular DataLoader
        test_dataloader = DataLoader(
            test_dataset,
            batch_size=config.sample.test_batch_size,
            collate_fn=TextPromptDataset.collate_fn,
            shuffle=False,
            num_workers=8,
        )
    
    elif config.prompt_fn == "geneval":
        train_dataset = GenevalPromptDataset(config.dataset, 'train')
        test_dataset = GenevalPromptDataset(config.dataset, 'test')

        train_sampler = DistributedKRepeatSampler( 
            dataset=train_dataset,
            batch_size=config.sample.train_batch_size,
            k=config.sample.num_image_per_prompt,
            num_replicas=accelerator.num_processes,
            rank=accelerator.process_index,
            seed=42
        )

        train_dataloader = DataLoader(
            train_dataset,
            batch_sampler=train_sampler,
            num_workers=0,
            collate_fn=GenevalPromptDataset.collate_fn,
            # persistent_workers=True
        )
        test_dataloader = DataLoader(
            test_dataset,
            batch_size=config.sample.test_batch_size,
            collate_fn=GenevalPromptDataset.collate_fn,
            shuffle=False,
            num_workers=8,
        )
    else:
        raise NotImplementedError("Only general_ocr is supported with dataset")

    pickscore_eval_dataloader = None
    if pickscore_eval_enabled(config):
        pickscore_eval_dataloader = DataLoader(
            TextPromptDataset(config.eval_pickscore_dataset, 'test'),
            batch_size=config.sample.test_batch_size,
            collate_fn=TextPromptDataset.collate_fn,
            shuffle=False,
            num_workers=8,
        )

    if config.sample.num_image_per_prompt == 1:
        config.per_prompt_stat_tracking = False
    # initialize stat tracker
    if config.per_prompt_stat_tracking:
        stat_tracker = PerPromptStatTracker(config.sample.global_std)

    # for some reason, autocast is necessary for non-lora training but for lora training it isn't necessary and it uses
    # more memory
    autocast = contextlib.nullcontext if config.use_lora else accelerator.autocast
    # autocast = accelerator.autocast

    # for deepspeed zero
    if accelerator.state.deepspeed_plugin:
        accelerator.state.deepspeed_plugin.deepspeed_config['train_micro_batch_size_per_gpu'] = config.sample.train_batch_size
    # prepare prompt and reward fn
    if is_deepspeed_zero3_enabled():
        # Using deepspeed zero3 will cause the model parameter `weight.shape` to be empty.
        unset_hf_deepspeed_config()
        reward_fn = getattr(flow_grpo.rewards, 'multi_score')(accelerator.device, config.reward_fn)
        eval_score_fns = flow_grpo.rewards.build_score_fns(accelerator.device, config.reward_fn)
        eval_reward_fn = flow_grpo.rewards.multi_score_from_fns(eval_score_fns, config.reward_fn)
        pickscore_eval_reward_fn = pickscore_eval_reward_fn_from(eval_score_fns, config)
        set_hf_deepspeed_config(accelerator.state.deepspeed_plugin.dschf)
    else:
        reward_fn = getattr(flow_grpo.rewards, 'multi_score')(accelerator.device, config.reward_fn)
        eval_score_fns = flow_grpo.rewards.build_score_fns(accelerator.device, config.reward_fn)
        eval_reward_fn = flow_grpo.rewards.multi_score_from_fns(eval_score_fns, config.reward_fn)
        pickscore_eval_reward_fn = pickscore_eval_reward_fn_from(eval_score_fns, config)
    
    # Prepare everything with our `accelerator`.
    transformer, optimizer, train_dataloader, test_dataloader = accelerator.prepare(transformer, optimizer, train_dataloader, test_dataloader)
    if pickscore_eval_dataloader is not None:
        pickscore_eval_dataloader = accelerator.prepare(pickscore_eval_dataloader)
    # DDP has synchronized the initial learner weights before the EMA snapshot is created.
    ema = EMAModuleWrapper(transformer_trainable_parameters, decay=0.9, update_step_interval=8, device=accelerator.device)

    resume_epoch = 0
    resume_global_step = 0
    if resume_root is not None:
        resume_epoch, resume_global_step = load_training_state(resume_root, optimizer, accelerator, ema, config)

    # executor to perform callbacks asynchronously. this is beneficial for the llava callbacks which makes a request to a
    # remote server running llava inference.
    executor = futures.ThreadPoolExecutor(max_workers=8)

    # Train!
    samples_per_epoch = (
        config.sample.train_batch_size
        * accelerator.num_processes
        * config.sample.num_batches_per_epoch
    )
    total_train_batch_size = (
        config.train.batch_size
        * accelerator.num_processes
        * config.train.gradient_accumulation_steps
    )

    logger.info("***** Running training *****")
    logger.info(f"  Sample batch size per device = {config.sample.train_batch_size}")
    logger.info(f"  Train batch size per device = {config.train.batch_size}")
    logger.info(
        f"  Gradient Accumulation steps = {config.train.gradient_accumulation_steps}"
    )
    logger.info("")
    logger.info(f"  Total number of samples per epoch = {samples_per_epoch}")
    logger.info(
        f"  Total train batch size (w. parallel, distributed & accumulation) = {total_train_batch_size}"
    )
    logger.info(
        f"  Number of gradient updates per inner epoch = {samples_per_epoch // total_train_batch_size}"
    )
    logger.info(f"  Number of inner epochs = {config.train.num_inner_epochs}")
    # assert config.sample.train_batch_size >= config.train.batch_size
    # assert config.sample.train_batch_size % config.train.batch_size == 0
    # assert samples_per_epoch % total_train_batch_size == 0

    epoch = resume_epoch
    global_step = resume_global_step
    train_iter = iter(train_dataloader)
    skip_resume_epoch_hooks = resume_root is not None
    max_train_steps = int(getattr(config, "max_train_steps", 0) or 0)
    stop_training = False

    if getattr(config, "eval_only", False):
        logger.info("***** Running eval-only full eval *****")
        logger.info(f"  Eval num steps = {config.sample.eval_num_steps}")
        logger.info(f"  Resume epoch/global_step = {epoch}/{global_step}")
        pipeline.transformer.eval()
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
                num_train_timesteps,
                ema,
                transformer_trainable_parameters,
                use_ema=use_ema_weights,
                metric_prefix=metric_prefix,
                reward_key_map=task_prompt_reward_key(config),
                extra_targets=pickscore_eval_targets(pickscore_eval_dataloader, pickscore_eval_reward_fn),
            )
        accelerator.wait_for_everyone()
        executor.shutdown(wait=True)
        return

    while True:
        #################### EVAL ####################
        pipeline.transformer.eval()
        if (
            not skip_resume_epoch_hooks
            and should_run_full_eval(config, epoch, global_step)
            and not (epoch == 0 and getattr(config, "skip_initial_eval", False))
        ):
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
                    num_train_timesteps,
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

        #################### SAMPLING ####################
        pipeline.transformer.eval()
        samples = []
        prompts = []
        for i in tqdm(
            range(config.sample.num_batches_per_epoch),
            desc=f"Epoch {epoch}: sampling",
            disable=not accelerator.is_local_main_process,
            position=0,
        ):
            train_sampler.set_epoch(epoch * config.sample.num_batches_per_epoch + i)
            prompts, prompt_metadata = next(train_iter)

            prompt_embeds, pooled_prompt_embeds = compute_text_embeddings(
                prompts, 
                text_encoders, 
                tokenizers, 
                max_sequence_length=int(getattr(config.sample, "max_sequence_length", 256)),
            device=accelerator.device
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
                i,
                config.sample.num_batches_per_epoch,
                len(train_dataset),
            )

            # sample
            if config.sample.same_latent:
                generator = create_generator(prompts, base_seed=epoch*10000+i)
            else:
                generator = None
            with autocast():
                with torch.no_grad():
                    images, latents, image_ids, text_ids, log_probs, flowmap_times = meanflow_pipeline_with_logprob(
                        pipeline,
                        prompt_embeds=prompt_embeds,
                        pooled_prompt_embeds=pooled_prompt_embeds,
                        num_inference_steps=config.sample.num_steps,
                        guidance_scale=config.sample.guidance_scale,
                        output_type="pt",
                        height=config.resolution,
                        width=config.resolution, 
                        flowmap_delta=config.sample.flowmap_delta,
                        flowmap_k=getattr(config.sample, "flowmap_k", None),
                        flowmap_random_nodes=getattr(config.sample, "flowmap_random_nodes", False),
                        flowmap_min_node_gap=getattr(config.sample, "flowmap_min_node_gap", 0.0),
                        flowmap_terminal_base_sigma=getattr(config.sample, "flowmap_terminal_base_sigma", None),
                        flowmap_final_step_mode=getattr(config.sample, "flowmap_final_step_mode", "deterministic"),
                        flowmap_final_sde_delta=getattr(config.sample, "flowmap_final_sde_delta", None),
                        flowmap_final_sde_noise_level=getattr(config.sample, "flowmap_final_sde_noise_level", config.sample.noise_level),
                        flowmap_kernel_type=getattr(config.sample, "flowmap_kernel_type", "renoise"),
                        flowmap_endpoint_noise_level=getattr(config.sample, "flowmap_endpoint_noise_level", config.sample.noise_level),
                        flowmap_endpoint_detach_m1=getattr(config.sample, "flowmap_endpoint_detach_m1", True),
                        flowmap_post_sde_noise_level=getattr(
                            config.sample,
                            "flowmap_post_sde_noise_level",
                            getattr(config.sample, "flowmap_endpoint_noise_level", config.sample.noise_level),
                        ),
                        flowmap_sde_h_schedule=getattr(config.sample, "flowmap_sde_h_schedule", None),
                        flowmap_sde_h_num_steps=getattr(config.sample, "flowmap_sde_h_num_steps", 6),
                        generator=generator
                )

            latents = torch.stack(latents, dim=1)  # (batch_size, num_steps + 1, 16, 96, 96)
            log_probs = torch.stack(log_probs, dim=1)  # shape after stack (batch_size, num_steps)

            rollout_batch_size = prompt_ids.shape[0]
            timesteps = flowmap_times["timesteps"].repeat(
                rollout_batch_size, 1
            )  # (batch_size, num_transitions)
            t_sigmas = flowmap_times["t_sigmas"].repeat(rollout_batch_size, 1)
            r_sigmas = flowmap_times["r_sigmas"].repeat(rollout_batch_size, 1)
            s_sigmas = flowmap_times["s_sigmas"].repeat(rollout_batch_size, 1)
            h_sigmas = flowmap_times["h_sigmas"].repeat(rollout_batch_size, 1)
            valid_mask = flowmap_times["valid_mask"].repeat(rollout_batch_size, 1)
            final_sde_mask = flowmap_times["final_sde_mask"].repeat(rollout_batch_size, 1)
            final_sde_tail_sigmas = flowmap_times["final_sde_tail_sigmas"].repeat(rollout_batch_size, 1)

            # compute rewards asynchronously
            rewards = executor.submit(reward_fn, images, prompts, prompt_metadata, only_strict=True)
            # yield to to make sure reward computation starts
            time.sleep(0)

            if image_ids.ndim == 2:
                sample_image_ids = image_ids.unsqueeze(0).repeat(len(prompt_ids), 1, 1)
            else:
                sample_image_ids = image_ids
            if text_ids.ndim == 2:
                sample_text_ids = text_ids.unsqueeze(0).repeat(len(prompt_ids), 1, 1)
            else:
                sample_text_ids = text_ids

            samples.append(
                {
                    "prompt_ids": prompt_ids,
                    "rollout_group_ids": rollout_group_ids,
                    "prompt_embeds": prompt_embeds,
                    "pooled_prompt_embeds": pooled_prompt_embeds,
                    "image_ids": sample_image_ids,
                    "text_ids": sample_text_ids,
                    "timesteps": timesteps,
                    "t_sigmas": t_sigmas,
                    "r_sigmas": r_sigmas,
                    "s_sigmas": s_sigmas,
                    "h_sigmas": h_sigmas,
                    "valid_mask": valid_mask,
                    "final_sde_mask": final_sde_mask,
                    "final_sde_tail_sigmas": final_sde_tail_sigmas,
                    "latents": latents[
                        :, :-1
                    ],  # each entry is the latent before timestep t
                    "next_latents": latents[
                        :, 1:
                    ],  # each entry is the latent after timestep t
                    "log_probs": log_probs,
                    "rewards": rewards,
                }
            )
        # wait for all rewards to be computed
        for sample in tqdm(
            samples,
            desc="Waiting for rewards",
            disable=not accelerator.is_local_main_process,
            position=0,
        ):
            rewards, reward_metadata = sample["rewards"].result()
            # accelerator.print(reward_metadata)
            sample["rewards"] = {
                key: torch.as_tensor(value, device=accelerator.device).float()
                for key, value in rewards.items()
            }

        # collate samples into dict where each entry has shape (num_batches_per_epoch * sample.batch_size, ...)
        samples = {
            k: torch.cat([s[k] for s in samples], dim=0)
            if not isinstance(samples[0][k], dict)
            else {
                sub_key: torch.cat([s[k][sub_key] for s in samples], dim=0)
                for sub_key in samples[0][k]
            }
            for k in samples[0].keys()
        }

        if epoch % 10 == 0 and accelerator.is_main_process:
            # this is a hack to force wandb to log the images as JPEGs instead of PNGs
            with tempfile.TemporaryDirectory() as tmpdir:
                num_samples = min(15, len(images))
                sample_indices = random.sample(range(len(images)), num_samples)

                for idx, i in enumerate(sample_indices):
                    image = images[i]
                    pil = Image.fromarray(
                        (image.cpu().numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
                )
                    pil = pil.resize((config.resolution, config.resolution))
                    pil.save(os.path.join(tmpdir, f"{idx}.jpg"))

                sampled_prompts = [prompts[i] for i in sample_indices]
                sampled_rewards = [rewards['avg'][i] for i in sample_indices]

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
        # The purpose of repeating `adv` along the timestep dimension here is to make it easier to introduce timestep-dependent advantages later, such as adding a KL reward.
        samples["rewards"]["avg"] = samples["rewards"]["avg"].unsqueeze(1).repeat(1, num_train_timesteps)
        # gather rewards across processes
        gathered_rewards = {key: accelerator.gather(value) for key, value in samples["rewards"].items()}
        gathered_rewards = {key: value.cpu().numpy() for key, value in gathered_rewards.items()}
        # log rewards and images
        if accelerator.is_main_process:
            wandb.log(
                {
                    "epoch": epoch,
                    **{f"reward_{key}": float(np.nanmean(value)) for key, value in gathered_rewards.items() if '_strict_accuracy' not in key and '_accuracy' not in key},
                },
                step=global_step,
            )

        # Scale-aligned reward mixing. The raw components and their raw weighted sum are logged above;
        # from here on 'avg' / 'ori_avg' hold the normalised mix that the advantages are built from.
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
            mixed_rewards = mixed_rewards.astype(gathered_rewards['ori_avg'].dtype)
            gathered_rewards['ori_avg'] = mixed_rewards
            gathered_rewards['avg'] = np.repeat(mixed_rewards[:, None], num_train_timesteps, axis=1)
            if accelerator.is_main_process:
                wandb.log(
                    {
                        "reward_mixed_std": float(mixed_rewards.std()),
                        **{f"reward_mix_{key}": value for key, value in reward_mix_stats.items()},
                    },
                    step=global_step,
                )

        # per-prompt mean/std tracking
        if config.per_prompt_stat_tracking:
            stat_group_keys = accelerator.gather(samples["rollout_group_ids"]).cpu().numpy()
            advantages = stat_tracker.update(stat_group_keys, gathered_rewards['avg'])
            if accelerator.is_local_main_process:
                print("len stat groups", len(stat_group_keys))
                print("len unique stat groups", len(set(stat_group_keys.reshape(-1).tolist())))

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
            advantages = (gathered_rewards['avg'] - gathered_rewards['avg'].mean()) / (gathered_rewards['avg'].std() + 1e-4)

        # ungather advantages; we only need to keep the entries corresponding to the samples on this process
        advantages = torch.as_tensor(advantages)
        samples["advantages"] = (
            advantages.reshape(accelerator.num_processes, -1, advantages.shape[-1])[accelerator.process_index]
            .to(accelerator.device)
        )
        if accelerator.is_local_main_process:
            print("advantages: ", samples["advantages"].abs().mean())

        del samples["rewards"]
        del samples["prompt_ids"]
        del samples["rollout_group_ids"]

        total_batch_size, num_timesteps = samples["timesteps"].shape

        assert num_timesteps == samples["log_probs"].shape[1]
        assert num_timesteps == samples["latents"].shape[1]

        #################### TRAINING ####################
        for inner_epoch in range(config.train.num_inner_epochs):
            # shuffle samples along batch dimension
            perm = torch.randperm(total_batch_size, device=accelerator.device)
            samples = {k: v[perm] for k, v in samples.items()}

            # rebatch for training
            samples_batched = {
                k: v.reshape(-1, total_batch_size//config.sample.num_batches_per_epoch, *v.shape[1:])
                for k, v in samples.items()
            }

            # dict of lists -> list of dicts for easier iteration
            samples_batched = [
                dict(zip(samples_batched, x)) for x in zip(*samples_batched.values())
            ]

            # train
            pipeline.transformer.train()
            info = defaultdict(list)
            for i, sample in tqdm(
                list(enumerate(samples_batched)),
                desc=f"Epoch {epoch}.{inner_epoch}: training",
                position=0,
                disable=not accelerator.is_local_main_process,
            ):
                train_timesteps = [step_index  for step_index in range(num_train_timesteps)]
                for j in tqdm(
                    train_timesteps,
                    desc="Timestep",
                    position=1,
                    leave=False,
                    disable=not accelerator.is_local_main_process,
                ):
                    with accelerator.accumulate(transformer):
                        with autocast():
                            prev_sample, log_prob, prev_sample_mean, std_dev_t = compute_log_prob(transformer, pipeline, sample, j, config)
                            if config.train.beta > 0:
                                with torch.no_grad():
                                    with transformer.module.disable_adapter():
                                        _, _, prev_sample_mean_ref, _ = compute_log_prob(transformer, pipeline, sample, j, config)

                        # grpo logic
                        advantages = torch.clamp(
                            sample["advantages"][:, j],
                            -config.train.adv_clip_max,
                            config.train.adv_clip_max,
                        )
                        ratio = torch.exp(log_prob - sample["log_probs"][:, j])
                        unclipped_loss = -advantages * ratio
                        clipped_loss = -advantages * torch.clamp(
                            ratio,
                            1.0 - config.train.clip_range,
                            1.0 + config.train.clip_range,
                        )
                        policy_loss = torch.mean(torch.maximum(unclipped_loss, clipped_loss))
                        if config.train.beta > 0:
                            kl_loss = ((prev_sample_mean - prev_sample_mean_ref) ** 2).mean(dim=(1,2), keepdim=True) / (2 * std_dev_t ** 2)
                            kl_loss = torch.mean(kl_loss)
                            loss = policy_loss + config.train.beta * kl_loss
                        else:
                            loss = policy_loss

                        info["approx_kl"].append(
                            0.5
                            * torch.mean((log_prob - sample["log_probs"][:, j]) ** 2)
                        )
                        info["clipfrac"].append(
                            torch.mean(
                                (
                                    torch.abs(ratio - 1.0) > config.train.clip_range
                                ).float()
                            )
                        )
                        info["clipfrac_gt_one"].append(
                            torch.mean(
                                (
                                    ratio - 1.0 > config.train.clip_range
                                ).float()
                            )
                        )
                        info["clipfrac_lt_one"].append(
                            torch.mean(
                                (
                                    1.0 - ratio > config.train.clip_range
                                ).float()
                            )
                        )
                        info["policy_loss"].append(policy_loss)
                        if config.train.beta > 0:
                            info["kl_loss"].append(kl_loss)

                        info["loss"].append(loss)

                        # backward pass
                        accelerator.backward(loss)
                        if accelerator.sync_gradients:
                            accelerator.clip_grad_norm_(
                                transformer.parameters(), config.train.max_grad_norm
                            )
                        optimizer.step()
                        optimizer.zero_grad()

                    # Checks if the accelerator has performed an optimization step behind the scenes
                    if accelerator.sync_gradients:
                        # assert (j == train_timesteps[-1]) and (
                        #     i + 1
                        # ) % config.train.gradient_accumulation_steps == 0
                        # log training-related stuff
                        info = {k: torch.mean(torch.stack(v)) for k, v in info.items()}
                        info = accelerator.reduce(info, reduction="mean")
                        info.update({"epoch": epoch, "inner_epoch": inner_epoch})
                        if accelerator.is_main_process:
                            wandb.log(info, step=global_step)
                        global_step += 1
                        info = defaultdict(list)
                        if should_update_ema(config, accelerator):
                            ema.step(
                                transformer_trainable_parameters,
                                ema_optimization_index(global_step),
                            )
                        if max_train_steps > 0 and global_step >= max_train_steps:
                            stop_training = True
                            break
                if stop_training:
                    break
            if stop_training:
                break
            # make sure we did an optimization step at the end of the inner epoch
            # assert accelerator.sync_gradients
        
        epoch+=1

    executor.shutdown(wait=True)
        
if __name__ == "__main__":
    app.run(main)
