"""Generate images with a base flow map, or with a Flow-Map GRPO adapter on top of it, and optionally score them.

    python scripts/inference.py --backbone meanflow --adapter checkpoints/flowmap_grpo/flux1lite_meanflow/ocr \
        --prompt-file dataset/ocr/test.txt --reward ocr --output-dir outputs/meanflow_ocr

Sampling is the deterministic 5-step sampler used for evaluation during training. Image i uses seed `--seed + i`.
Without --adapter the base model is sampled.
"""
import argparse
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "third_party" / "T2I-Distill"))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backbone", choices=["meanflow", "scm", "sd35"], required=True)
    parser.add_argument("--adapter", default=None, help="adapter folder (adapter_config.json, adapter_model.safetensors)")
    parser.add_argument("--prompt", action="append", default=None, help="a prompt; may be given several times")
    parser.add_argument(
        "--prompt-file", default=None, help="text file with one prompt per line, or a GenEval metadata .jsonl"
    )
    parser.add_argument("--limit", type=int, default=None, help="use only the first N prompts")
    parser.add_argument("--reward", choices=["none", "ocr", "pickscore", "geneval"], default="none")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--no-images", action="store_true", help="write the metrics only")
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--base-model", default=None, help="FLUX.1-lite directory or SD3.5-Medium id / directory")
    parser.add_argument("--meanflow-checkpoint", default="checkpoints/T2I-Distill/flux1lite_meanflow.pt")
    parser.add_argument("--scm-checkpoint", default="checkpoints/T2I-Distill/flux1lite_scm.pt")
    parser.add_argument("--anyflow-lora-dir", default="checkpoints/MeanFlowNFT_hf")
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def load_adapter(transformer, adapter):
    from peft import PeftModel

    return PeftModel.from_pretrained(transformer, adapter).merge_and_unload()


def load_flux_pipe(args):
    """FLUX.1-lite with the MeanFlow or sCM student weights from T2I-Distill."""
    from diffusers import AutoencoderKL, FlowMatchEulerDiscreteScheduler, SCMScheduler
    from model.mmdit_flux import (
        FluxTransformer2DModelDualTimestepTimestepX1GuidanceX1,
        FluxTransformer2DModelTimestepX1GuidanceX1,
    )
    from model.pipeline import FluxPipeline_MeanFlow, FluxPipeline_sCM
    from model.utils import import_model_class_from_model_name_or_path, load_text_encoders
    from transformers import CLIPTokenizer, T5TokenizerFast

    base = args.base_model or "checkpoints/flux1lite"
    if not Path(base).exists():
        raise FileNotFoundError(f"base model path does not exist: {base}")
    if args.backbone == "meanflow":
        checkpoint_path = args.meanflow_checkpoint
        scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(base, subfolder="scheduler")
        transformer_cls, pipeline_cls = FluxTransformer2DModelDualTimestepTimestepX1GuidanceX1, FluxPipeline_MeanFlow
    else:
        checkpoint_path = args.scm_checkpoint
        scheduler = SCMScheduler(num_train_timesteps=1000, prediction_type="trigflow", sigma_data=0.5)
        if args.steps != 2:
            scheduler.set_timesteps(num_inference_steps=args.steps, intermediate_timesteps=None)
        transformer_cls, pipeline_cls = FluxTransformer2DModelTimestepX1GuidanceX1, FluxPipeline_sCM
    if not Path(checkpoint_path).is_file():
        raise FileNotFoundError(f"student checkpoint does not exist: {checkpoint_path}")

    # the MeanFlow transformer adds parameters that the base checkpoint lacks, so it is loaded without meta tensors
    transformer = transformer_cls.from_pretrained(
        base, subfolder="transformer", low_cpu_mem_usage=args.backbone != "meanflow"
    )
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=args.backbone == "meanflow")
    state = state["module"] if isinstance(state, dict) and "module" in state else state
    missing, unexpected = transformer.load_state_dict(state, strict=False)
    print(f"loaded {args.backbone} student: missing={len(missing)} unexpected={len(unexpected)}", flush=True)

    text_encoder_one, text_encoder_two = load_text_encoders(
        import_model_class_from_model_name_or_path(base, revision=None),
        import_model_class_from_model_name_or_path(base, revision=None, subfolder="text_encoder_2"),
        SimpleNamespace(pretrained_model_name_or_path=base, revision=None, variant=None),
    )
    pipe = pipeline_cls.from_pretrained(
        base,
        scheduler=scheduler,
        vae=AutoencoderKL.from_pretrained(base, subfolder="vae"),
        transformer=transformer,
        text_encoder=text_encoder_one,
        text_encoder_2=text_encoder_two,
        tokenizer=CLIPTokenizer.from_pretrained(base, subfolder="tokenizer"),
        tokenizer_2=T5TokenizerFast.from_pretrained(base, subfolder="tokenizer_2"),
        torch_dtype=torch.bfloat16,
    )
    pipe.safety_checker = None
    pipe = pipe.to(args.device)
    for module in (pipe.vae, pipe.text_encoder, pipe.text_encoder_2, pipe.transformer):
        module.eval()
    return pipe


def flux_sampler(args):
    """FLUX.1-lite MeanFlow / sCM: guidance 3.5, 256 T5 tokens."""
    from flow_grpo.diffusers_patch.meanflow_flux_pipeline_with_logprob import meanflow_pipeline_with_logprob
    from flow_grpo.diffusers_patch.scm_flux_pipeline_with_logprob import scm_pipeline_with_logprob

    pipe = load_flux_pipe(args)
    pipe.set_progress_bar_config(disable=True)
    if args.adapter:
        pipe.transformer = load_adapter(pipe.transformer, args.adapter).to(args.device).eval()
    pipe.transformer.requires_grad_(False)
    if args.backbone == "meanflow":
        # the sampler settings of the training configuration (deterministic at evaluation)
        from config.meanflow_flux import get_config

        cfg = get_config("general_ocr_meanflow_flux_5step_bs3_group24_lr3e4_beta0_group48_noresume_8gpu").sample

    def sample(prompts, generators):
        common = dict(
            prompt=prompts,
            height=args.resolution,
            width=args.resolution,
            num_inference_steps=args.steps,
            guidance_scale=3.5,
            num_images_per_prompt=1,
            generator=generators,
            output_type="pil",
            max_sequence_length=256,
        )
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            if args.backbone == "meanflow":
                images = meanflow_pipeline_with_logprob(
                    pipe,
                    flowmap_delta=cfg.flowmap_delta,
                    flowmap_k=getattr(cfg, "flowmap_k", None),
                    flowmap_terminal_base_sigma=cfg.flowmap_terminal_base_sigma,
                    flowmap_final_step_mode=cfg.flowmap_final_step_mode,
                    flowmap_kernel_type=cfg.flowmap_kernel_type,
                    flowmap_endpoint_noise_level=cfg.flowmap_endpoint_noise_level,
                    flowmap_post_sde_noise_level=cfg.flowmap_eval_post_sde_noise_level,
                    flowmap_sde_h_schedule=cfg.flowmap_sde_h_schedule,
                    flowmap_sde_h_num_steps=cfg.flowmap_sde_h_num_steps,
                    **common,
                )[0]
            else:
                images = scm_pipeline_with_logprob(
                    pipe, intermediate_timesteps=1.3 if args.steps == 2 else None, **common
                )[0]
        return [image.convert("RGB") for image in images]

    return sample


def sd35_sampler(args):
    """SD3.5-Medium AnyFlow: no classifier-free guidance, 128 T5 tokens."""
    from diffusers import StableDiffusion3Pipeline

    from flow_grpo.anyflow_sd35 import (
        anyflow_flowmap_times,
        anyflow_rollout_with_logprob,
        anyflow_sd35_transformer,
        decode_sd35_latents,
        encode_prompts_sd35,
    )

    os.environ["SD35_PATH"] = args.base_model or os.environ.get("SD35_PATH", "stabilityai/stable-diffusion-3.5-medium")
    os.environ["ANYFLOW_SD35_LORA_DIR"] = args.anyflow_lora_dir
    from config.sd35 import get_config

    config = get_config("anyflow_sd35_ocr_warmup10")
    config.resolution = args.resolution
    pipe = StableDiffusion3Pipeline.from_pretrained(config.pretrained.model, torch_dtype=torch.bfloat16)
    pipe.vae.to(dtype=torch.float32)
    anyflow_sd35_transformer(pipe.transformer, list(config.pretrained.anyflow_loras))
    pipe.to(args.device)
    if args.adapter:
        from peft import PeftModel

        # kept unmerged: these adapters are stored in float32 next to the BF16 base
        pipe.transformer = PeftModel.from_pretrained(pipe.transformer, args.adapter).to(args.device)
    pipe.transformer.eval().requires_grad_(False)
    vae_scale = 2 ** (len(pipe.vae.config.block_out_channels) - 1)
    latent_shape = (pipe.transformer.config.in_channels, args.resolution // vae_scale, args.resolution // vae_scale)

    def sample(prompts, generators):
        with torch.no_grad():
            prompt_embeds, pooled_prompt_embeds = encode_prompts_sd35(
                prompts,
                [pipe.text_encoder, pipe.text_encoder_2, pipe.text_encoder_3],
                [pipe.tokenizer, pipe.tokenizer_2, pipe.tokenizer_3],
                args.device,
                max_sequence_length=config.sample.max_sequence_length,
            )
            times = anyflow_flowmap_times(pipe.scheduler, args.steps, prompt_embeds.device, config.sample)
            latents, _ = anyflow_rollout_with_logprob(
                pipe.transformer, prompt_embeds, pooled_prompt_embeds, times, latent_shape, 0.0, generator=generators
            )
            images = decode_sd35_latents(pipe.vae, latents[:, -1])
        images = (images * 255).round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
        return [Image.fromarray(image) for image in images]

    return sample


def build_scorer(name, device):
    if name == "ocr":
        from flow_grpo.ocr import OcrScorer

        scorer = OcrScorer()
        return lambda images, prompts: [float(x) for x in scorer(images, prompts)]
    if name == "pickscore":
        from flow_grpo.pickscore_scorer import PickScoreScorer

        scorer = PickScoreScorer(dtype=torch.float32, device=device)
        return lambda images, prompts: [float(x) for x in scorer(prompts, images)]
    return None


def geneval_overall(images_and_metadata, device):
    """GenEval accuracy: the mean of the six category accuracies."""
    import flow_grpo.rewards
    from flow_grpo.geneval_training import evaluation_metrics

    reward_fn = flow_grpo.rewards.multi_score(device, {"geneval": 1.0})
    collected = {}
    for images, metadata in images_and_metadata:
        details, _ = reward_fn(images, [m["prompt"] for m in metadata], metadata, only_strict=False)
        for key, value in details.items():
            collected.setdefault(key, []).append(np.asarray(torch.as_tensor(value).float().cpu()))
    metrics = evaluation_metrics({key: np.concatenate(value) for key, value in collected.items()}, "eval")
    return metrics["eval_geneval_overall"], metrics


def main():
    args = parse_args()
    prompts = list(args.prompt or [])
    metadata = None
    if args.prompt_file:
        lines = [line.strip() for line in Path(args.prompt_file).read_text().splitlines() if line.strip()]
        if args.prompt_file.endswith(".jsonl"):
            metadata = [json.loads(line) for line in lines]
            lines = [item["prompt"] for item in metadata]
        prompts += lines
    if args.limit:
        prompts = prompts[: args.limit]
    if args.reward == "geneval" and (metadata is None or args.prompt):
        raise SystemExit("--reward geneval needs --prompt-file dataset/geneval/test_metadata.jsonl")
    if not prompts:
        raise SystemExit("Give --prompt or --prompt-file.")

    output_dir = Path(args.output_dir)
    (output_dir / "images").mkdir(parents=True, exist_ok=True)
    sample = sd35_sampler(args) if args.backbone == "sd35" else flux_sampler(args)
    scorer = build_scorer(args.reward, args.device)

    rewards = []
    geneval_batches = []
    with (output_dir / "records.jsonl").open("w") as records:
        for start in range(0, len(prompts), args.batch_size):
            batch = prompts[start : start + args.batch_size]
            generators = [
                torch.Generator(device=args.device).manual_seed(args.seed + start + offset)
                for offset in range(len(batch))
            ]
            images = sample(batch, generators)
            scores = scorer(images, batch) if scorer else [None] * len(batch)
            if args.reward == "geneval":
                geneval_batches.append((images, metadata[start : start + len(batch)]))
            for offset, (prompt, image, score) in enumerate(zip(batch, images, scores)):
                index = start + offset
                if not args.no_images:
                    image.save(output_dir / "images" / f"{index:05d}.png")
                records.write(json.dumps({"index": index, "seed": args.seed + index, "prompt": prompt, "reward": score}) + "\n")
                if score is not None:
                    rewards.append(score)
            print(f"{min(start + len(batch), len(prompts))}/{len(prompts)}", flush=True)

    mean_reward = float(np.nanmean(rewards)) if rewards else None
    details = {}
    if args.reward == "geneval":
        mean_reward, details = geneval_overall(geneval_batches, args.device)
    metrics = {
        "backbone": args.backbone,
        "adapter": args.adapter,
        "num_prompts": len(prompts),
        "steps": args.steps,
        "seed": args.seed,
        "reward": args.reward,
        "mean_reward": mean_reward,
        **details,
    }
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
