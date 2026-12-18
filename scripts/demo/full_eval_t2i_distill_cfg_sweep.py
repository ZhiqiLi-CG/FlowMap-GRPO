import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from peft import PeftModel

if hasattr(torch.backends, "cuda"):
    if hasattr(torch.backends.cuda, "enable_flash_sdp"):
        torch.backends.cuda.enable_flash_sdp(False)
    if hasattr(torch.backends.cuda, "enable_mem_efficient_sdp"):
        torch.backends.cuda.enable_mem_efficient_sdp(False)
    if hasattr(torch.backends.cuda, "enable_math_sdp"):
        torch.backends.cuda.enable_math_sdp(True)

from tqdm.auto import tqdm

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
T2I_DISTILL_ROOT = REPO_ROOT / "third_party" / "T2I-Distill"
sys.path.insert(0, str(T2I_DISTILL_ROOT))

from flow_grpo.diffusers_patch.meanflow_flux_pipeline_with_logprob import meanflow_pipeline_with_logprob
from flow_grpo.diffusers_patch.scm_flux_pipeline_with_logprob import scm_pipeline_with_logprob
from flow_grpo.ocr import OcrScorer
from scripts.demo.base_scm_flux_ocr_inference import load_scm_flux_pipe
from scripts.demo.compare_meanflow_flux_ocr_checkpoint import checkpoint_lora_dir, load_meanflow_flux_pipe


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=["meanflow", "scm"], required=True)
    parser.add_argument("--cfg-scales", default="2.5,3.0,3.5,4.0,4.5,5.0")
    parser.add_argument("--prompt-file", default="dataset/ocr/test.txt")
    parser.add_argument("--output-root", default="outputs/cfg_sweep_base_t2i_distill_ocr")
    parser.add_argument(
        "--base-model",
        default="checkpoints/flux1lite",
    )
    parser.add_argument(
        "--meanflow-checkpoint",
        default="checkpoints/T2I-Distill/flux1lite_meanflow.pt",
    )
    parser.add_argument("--checkpoint", default=None, help="Optional GRPO LoRA checkpoint directory for meanflow eval.")
    parser.add_argument(
        "--scm-checkpoint",
        default="checkpoints/T2I-Distill/flux1lite_scm.pt",
    )
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-sequence-length", type=int, default=256)
    parser.add_argument("--seed-base", type=int, default=12345)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cpu-offload", action="store_true")
    parser.add_argument("--ocr-gpu", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--limit", type=int, default=None)

    # MeanFlow flow-map inference settings used by the current GRPO run.
    parser.add_argument("--flowmap-delta", type=float, default=0.15)
    parser.add_argument("--flowmap-terminal-base-sigma", type=float, default=0.05)
    parser.add_argument("--flowmap-final-step-mode", default="deterministic")
    parser.add_argument("--flowmap-kernel-type", default="post_flow_sde")
    parser.add_argument("--flowmap-endpoint-noise-level", type=float, default=0.7)
    parser.add_argument("--flowmap-post-sde-noise-level", type=float, default=0.0)
    parser.add_argument("--flowmap-sde-h-num-steps", type=int, default=6)
    return parser.parse_args()


def safe_float_tag(value):
    return str(value).replace(".", "p")


def parse_cfg_scales(value):
    return [float(x.strip()) for x in value.split(",") if x.strip()]


def read_prompts(path, limit):
    prompts = [line.strip() for line in Path(path).read_text().splitlines() if line.strip()]
    if limit is not None:
        prompts = prompts[:limit]
    return prompts


def target_text(prompt):
    parts = prompt.split('"')
    return parts[1] if len(parts) > 1 else prompt[:80]


def summarize_rewards(rewards):
    arr = np.asarray(rewards, dtype=np.float64)
    return {
        "n": int(arr.shape[0]),
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "min": float(arr.min()),
        "p05": float(np.quantile(arr, 0.05)),
        "p25": float(np.quantile(arr, 0.25)),
        "median": float(np.quantile(arr, 0.5)),
        "p75": float(np.quantile(arr, 0.75)),
        "p95": float(np.quantile(arr, 0.95)),
        "max": float(arr.max()),
        "nonzero_rate": float(np.mean(arr > 0)),
        "ge_0p5_rate": float(np.mean(arr >= 0.5)),
        "ge_0p8_rate": float(np.mean(arr >= 0.8)),
        "exact_1_rate": float(np.mean(arr >= 1.0)),
    }


def make_generators(device, seed_base, start, count):
    generator_device = device if str(device).startswith("cuda") else "cpu"
    return [
        torch.Generator(device=generator_device).manual_seed(seed_base + start + offset)
        for offset in range(count)
    ]


def load_pipe(args):
    if args.method == "meanflow":
        return load_meanflow_flux_pipe(args)
    return load_scm_flux_pipe(args)


def generate_batch(pipe, prompts, generators, cfg, args):
    with torch.no_grad(), torch.autocast(
        device_type="cuda",
        dtype=torch.bfloat16,
        enabled=str(args.device).startswith("cuda"),
    ):
        if args.method == "meanflow":
            images, _, _, _, _, _ = meanflow_pipeline_with_logprob(
                pipe,
                prompt=prompts,
                height=args.height,
                width=args.width,
                num_inference_steps=args.steps,
                guidance_scale=cfg,
                num_images_per_prompt=1,
                generator=generators,
                output_type="pil",
                max_sequence_length=args.max_sequence_length,
                flowmap_delta=args.flowmap_delta,
                flowmap_terminal_base_sigma=args.flowmap_terminal_base_sigma,
                flowmap_final_step_mode=args.flowmap_final_step_mode,
                flowmap_kernel_type=args.flowmap_kernel_type,
                flowmap_endpoint_noise_level=args.flowmap_endpoint_noise_level,
                flowmap_post_sde_noise_level=args.flowmap_post_sde_noise_level,
                flowmap_sde_h_num_steps=args.flowmap_sde_h_num_steps,
            )
        else:
            images, _, _, _, _, _ = scm_pipeline_with_logprob(
                pipe,
                prompt=prompts,
                height=args.height,
                width=args.width,
                num_inference_steps=args.steps,
                guidance_scale=cfg,
                num_images_per_prompt=1,
                generator=generators,
                output_type="pil",
                max_sequence_length=args.max_sequence_length,
                intermediate_timesteps=1.3 if args.steps == 2 else None,
            )
    return [image.convert("RGB") for image in images]


def eval_cfg(pipe, prompts, cfg, scorer, outdir, args):
    metrics_path = outdir / "metrics.json"
    if metrics_path.is_file() and not args.force:
        print(f"skip existing {metrics_path}", flush=True)
        return json.loads(metrics_path.read_text())

    outdir.mkdir(parents=True, exist_ok=True)
    rewards = []
    records_path = outdir / "records.jsonl"
    start_time = time.time()
    with records_path.open("w") as records_file:
        for start in tqdm(range(0, len(prompts), args.batch_size), desc=f"{args.method} cfg={cfg}"):
            batch_prompts = prompts[start : start + args.batch_size]
            generators = make_generators(args.device, args.seed_base, start, len(batch_prompts))
            images = generate_batch(pipe, batch_prompts, generators, cfg, args)
            batch_rewards = [float(x) for x in scorer(images, batch_prompts)]
            rewards.extend(batch_rewards)
            for offset, (prompt, reward) in enumerate(zip(batch_prompts, batch_rewards)):
                index = start + offset
                records_file.write(
                    json.dumps(
                        {
                            "index": index,
                            "seed": args.seed_base + index,
                            "target_text": target_text(prompt),
                            "reward": reward,
                            "prompt": prompt,
                        },
                        sort_keys=True,
                    )
                    + "\n"
                )

    metrics = {
        "method": args.method,
        "tag": f"{args.method}_steps{args.steps}_cfg{safe_float_tag(cfg)}_seq{args.max_sequence_length}",
        "prompt_file": str(Path(args.prompt_file).resolve()),
        "base_model": str(Path(args.base_model).resolve()),
        "meanflow_checkpoint": str(Path(args.meanflow_checkpoint).resolve()) if args.method == "meanflow" else None,
        "scm_checkpoint": str(Path(args.scm_checkpoint).resolve()) if args.method == "scm" else None,
        "height": args.height,
        "width": args.width,
        "steps": args.steps,
        "guidance_scale": cfg,
        "max_sequence_length": args.max_sequence_length,
        "seed_base": args.seed_base,
        "batch_size": args.batch_size,
        "elapsed_sec": time.time() - start_time,
        "records_path": str(records_path.resolve()),
        "summary": summarize_rewards(rewards),
    }
    if args.method == "meanflow":
        metrics.update(
            {
                "flowmap_delta": args.flowmap_delta,
                "flowmap_terminal_base_sigma": args.flowmap_terminal_base_sigma,
                "flowmap_final_step_mode": args.flowmap_final_step_mode,
                "flowmap_kernel_type": args.flowmap_kernel_type,
                "flowmap_endpoint_noise_level": args.flowmap_endpoint_noise_level,
                "flowmap_post_sde_noise_level": args.flowmap_post_sde_noise_level,
                "flowmap_sde_h_num_steps": args.flowmap_sde_h_num_steps,
            }
        )
    metrics_path.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"cfg": cfg, **metrics["summary"]}, indent=2, sort_keys=True), flush=True)
    return metrics


def main():
    args = parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        args.device = "cpu"
    prompts = read_prompts(args.prompt_file, args.limit)
    cfg_scales = parse_cfg_scales(args.cfg_scales)
    root = Path(args.output_root) / args.method
    root.mkdir(parents=True, exist_ok=True)

    print(f"method={args.method}", flush=True)
    print(f"num_prompts={len(prompts)}", flush=True)
    print(f"cfg_scales={cfg_scales}", flush=True)
    print(f"device={args.device}", flush=True)

    pipe = load_pipe(args)
    if args.method == "meanflow" and args.checkpoint:
        lora_dir = checkpoint_lora_dir(args.checkpoint)
        print(f"loading checkpoint lora={lora_dir.resolve()}", flush=True)
        pipe.transformer = PeftModel.from_pretrained(pipe.transformer, str(lora_dir))
        pipe.transformer = pipe.transformer.merge_and_unload()
        pipe.transformer = pipe.transformer.to(device=pipe.device)
        pipe.transformer.eval()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    scorer = OcrScorer(use_gpu=args.ocr_gpu)
    all_metrics = []
    for cfg in cfg_scales:
        tag = f"steps{args.steps}_cfg{safe_float_tag(cfg)}_seq{args.max_sequence_length}"
        metrics = eval_cfg(pipe, prompts, cfg, scorer, root / tag, args)
        all_metrics.append(metrics)

    summary = [
        {
            "cfg": item["guidance_scale"],
            **item["summary"],
            "metrics_path": str((root / f"steps{args.steps}_cfg{safe_float_tag(item['guidance_scale'])}_seq{args.max_sequence_length}" / "metrics.json").resolve()),
        }
        for item in all_metrics
    ]
    (root / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
