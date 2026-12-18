import argparse
import json
import sys
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from flow_grpo.diffusers_patch.meanflow_flux_pipeline_with_logprob import meanflow_pipeline_with_logprob
from flow_grpo.ocr import OcrScorer
from scripts.demo.compare_meanflow_flux_ocr_checkpoint import PROMPTS, SEEDS, load_meanflow_flux_pipe


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", default="outputs/base_meanflow_flux_ocr")
    parser.add_argument(
        "--base-model",
        default="checkpoints/flux1lite",
    )
    parser.add_argument(
        "--meanflow-checkpoint",
        default="checkpoints/T2I-Distill/flux1lite_meanflow.pt",
    )
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--guidance-scale", type=float, default=3.5)
    parser.add_argument("--flowmap-delta", type=float, default=0.15)
    parser.add_argument("--flowmap-delta-schedule", default=None)
    parser.add_argument("--flowmap-k-schedule", default=None)
    parser.add_argument("--flowmap-terminal-base-sigma", type=float, default=None)
    parser.add_argument("--flowmap-final-step-mode", default="final_tail_ode", choices=["deterministic", "final_tail_sde", "final_tail_ode"])
    parser.add_argument("--flowmap-final-sde-delta", type=float, default=None)
    parser.add_argument("--flowmap-final-sde-noise-level", type=float, default=0.7)
    parser.add_argument("--flowmap-correlated-noise", action="store_true")
    parser.add_argument("--flowmap-kernel-type", default="renoise", choices=["renoise", "endpoint_sde", "cm_t0", "post_flow_sde"])
    parser.add_argument("--flowmap-endpoint-noise-level", type=float, default=0.7)
    parser.add_argument("--flowmap-post-sde-noise-level", type=float, default=None)
    parser.add_argument("--flowmap-sde-h-schedule", default=None)
    parser.add_argument("--flowmap-sde-h-num-steps", type=int, default=6)
    parser.add_argument("--flowmap-endpoint-no-detach-m1", dest="flowmap_endpoint_detach_m1", action="store_false")
    parser.set_defaults(flowmap_endpoint_detach_m1=True)
    parser.add_argument("--max-sequence-length", type=int, default=256)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cpu-offload", action="store_true")
    parser.add_argument("--skip-ocr", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def safe_float_tag(value):
    return str(value).replace(".", "p")


def parse_delta_schedule(value):
    if value is None:
        return None
    return [float(x) for x in value.split(",") if x.strip()]


def delta_tag(delta, schedule):
    if schedule is None:
        return f"delta{safe_float_tag(delta)}"
    return "deltas" + "-".join(safe_float_tag(x) for x in schedule)


def target_text(prompt):
    parts = prompt.split('"')
    return parts[1] if len(parts) > 1 else prompt[:48]


def flowmap_time_summary(flowmap_times, kernel_type, endpoint_noise_level, post_sde_noise_level=None):
    keys = ["base_t_sigmas", "base_r_sigmas", "base_s_sigmas", "base_flowmap_deltas", "t_sigmas", "r_sigmas", "s_sigmas", "h_sigmas"]
    summary = {key: [float(x) for x in flowmap_times[key].detach().cpu()] for key in keys if key in flowmap_times}
    stochastic = flowmap_times["valid_mask"].detach().cpu().bool()
    r = flowmap_times["r_sigmas"].detach().cpu()[stochastic]
    s = flowmap_times["s_sigmas"].detach().cpu()[stochastic]
    k = (r - s) / (1.0 - s)
    if kernel_type == "endpoint_sde":
        std = endpoint_noise_level * torch.sqrt(torch.clamp(k * s, min=0.0))
    elif kernel_type == "post_flow_sde":
        h = flowmap_times["h_sigmas"].detach().cpu()[stochastic]
        a = endpoint_noise_level if post_sde_noise_level is None else post_sde_noise_level
        std = a * torch.sqrt(torch.clamp(2 * h * r / (1.0 - r), min=0.0))
        summary["stochastic_h"] = [float(x) for x in h]
    elif kernel_type == "cm_t0":
        std = endpoint_noise_level * r
    else:
        std = k
    summary["stochastic_k"] = [float(x) for x in k]
    summary["stochastic_std"] = [float(x) for x in std]
    summary["stochastic_var"] = [float(x) for x in std.square()]
    return summary


def generate_one(pipe, prompt, seed, args):
    generator_device = args.device if str(args.device).startswith("cuda") else pipe.device
    generator = torch.Generator(device=generator_device).manual_seed(seed)
    with torch.no_grad():
        image, _, _, _, _, flowmap_times = meanflow_pipeline_with_logprob(
            pipe,
            prompt=prompt,
            height=args.height,
            width=args.width,
            num_inference_steps=args.steps,
            guidance_scale=args.guidance_scale,
            num_images_per_prompt=1,
            generator=generator,
            output_type="pil",
            max_sequence_length=args.max_sequence_length,
            flowmap_delta=args.flowmap_delta_value,
            flowmap_k=args.flowmap_k_value,
            flowmap_terminal_base_sigma=args.flowmap_terminal_base_sigma,
            flowmap_final_step_mode=args.flowmap_final_step_mode,
            flowmap_final_sde_delta=args.flowmap_final_sde_delta,
            flowmap_final_sde_noise_level=args.flowmap_final_sde_noise_level,
            flowmap_correlated_noise=args.flowmap_correlated_noise,
            flowmap_kernel_type=args.flowmap_kernel_type,
            flowmap_endpoint_noise_level=args.flowmap_endpoint_noise_level,
            flowmap_endpoint_detach_m1=args.flowmap_endpoint_detach_m1,
            flowmap_post_sde_noise_level=args.flowmap_post_sde_noise_level,
            flowmap_sde_h_schedule=args.flowmap_sde_h_schedule_value,
            flowmap_sde_h_num_steps=args.flowmap_sde_h_num_steps,
        )
    return image[0].convert("RGB"), flowmap_times


def score_images(images, prompts, skip_ocr):
    if skip_ocr:
        return [0.0 for _ in images]
    scorer = OcrScorer(use_gpu=False)
    return [float(x) for x in scorer(images, prompts)]


def make_grid(records, images, out_path, width, height):
    font = ImageFont.load_default()
    margin = 20
    label_h = 58
    prompt_h = 48
    row_w = margin * 2 + width
    row_h = prompt_h + label_h + height + margin
    canvas = Image.new("RGB", (row_w, row_h * len(records)), "white")
    draw = ImageDraw.Draw(canvas)

    for i, rec in enumerate(records):
        y = i * row_h
        draw.text((margin, y + 8), f"Prompt {i} target: {rec['target_text']} | seed {rec['seed']}", fill="black", font=font)
        label = f"Base MeanFlow Flux | OCR {rec['reward']:.3f}"
        y_label = y + prompt_h
        draw.text((margin, y_label + 10), label, fill="black", font=font)
        canvas.paste(images[i], (margin, y + prompt_h + label_h))

    canvas.save(out_path)
    print(f"saved {out_path.resolve()}", flush=True)


def main():
    args = parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        args.device = "cpu"

    args.flowmap_delta_schedule_value = parse_delta_schedule(args.flowmap_delta_schedule)
    args.flowmap_delta_value = args.flowmap_delta_schedule_value or args.flowmap_delta
    args.flowmap_k_value = parse_delta_schedule(args.flowmap_k_schedule)
    args.flowmap_sde_h_schedule_value = parse_delta_schedule(args.flowmap_sde_h_schedule)
    final_delta = args.flowmap_final_sde_delta if args.flowmap_final_sde_delta is not None else (args.flowmap_delta_schedule_value[-1] if args.flowmap_delta_schedule_value else args.flowmap_delta)
    run_tag = (
        f"{delta_tag(args.flowmap_delta, args.flowmap_delta_schedule_value)}_seq{args.max_sequence_length}_steps{args.steps}"
        f"{'_k' + '-'.join(safe_float_tag(x) for x in args.flowmap_k_value) if args.flowmap_k_value is not None else ''}"
        f"{'_tnode' + safe_float_tag(args.flowmap_terminal_base_sigma) if args.flowmap_terminal_base_sigma is not None else ''}"
        f"_{args.flowmap_final_step_mode}_fd{safe_float_tag(final_delta)}"
        f"{'_' + args.flowmap_kernel_type + '_a' + safe_float_tag(args.flowmap_post_sde_noise_level if args.flowmap_kernel_type == 'post_flow_sde' and args.flowmap_post_sde_noise_level is not None else args.flowmap_endpoint_noise_level) if args.flowmap_kernel_type != 'renoise' else ''}"
        f"{'_hflowgrpo' + str(args.flowmap_sde_h_num_steps) if args.flowmap_kernel_type == 'post_flow_sde' and args.flowmap_sde_h_schedule_value is None else ''}"
        f"{'_m1grad' if args.flowmap_kernel_type != 'renoise' and not args.flowmap_endpoint_detach_m1 else ''}"
        f"{'_corrnoise' if args.flowmap_correlated_noise else ''}"
    )
    outdir = Path(args.output_root) / run_tag
    outdir.mkdir(parents=True, exist_ok=True)
    metrics_path = outdir / "metrics.json"
    if metrics_path.is_file() and not args.force:
        print(f"skip existing {metrics_path}", flush=True)
        return

    print(f"device={args.device}", flush=True)
    print(f"base_model={args.base_model}", flush=True)
    print(f"meanflow_checkpoint={args.meanflow_checkpoint}", flush=True)
    print(f"flowmap_delta={args.flowmap_delta_value}", flush=True)
    print(f"flowmap_k={args.flowmap_k_value}", flush=True)
    print(f"flowmap_terminal_base_sigma={args.flowmap_terminal_base_sigma}", flush=True)
    print(f"flowmap_final_step_mode={args.flowmap_final_step_mode}", flush=True)
    print(f"flowmap_correlated_noise={args.flowmap_correlated_noise}", flush=True)
    print(f"flowmap_kernel_type={args.flowmap_kernel_type}", flush=True)
    print(f"flowmap_endpoint_noise_level={args.flowmap_endpoint_noise_level}", flush=True)
    print(f"flowmap_endpoint_detach_m1={args.flowmap_endpoint_detach_m1}", flush=True)
    print(f"flowmap_post_sde_noise_level={args.flowmap_post_sde_noise_level}", flush=True)
    print(f"flowmap_sde_h_schedule={args.flowmap_sde_h_schedule_value}", flush=True)
    print(f"flowmap_sde_h_num_steps={args.flowmap_sde_h_num_steps}", flush=True)
    print("checkpoint_lora=None", flush=True)

    pipe = load_meanflow_flux_pipe(args)

    images = []
    time_summary = None
    for i, (prompt, seed) in enumerate(zip(PROMPTS, SEEDS)):
        image_path = outdir / f"prompt_{i:02d}_base_seed{seed}.png"
        if image_path.is_file() and not args.force:
            image = Image.open(image_path).convert("RGB")
            print(f"reuse {image_path}", flush=True)
        else:
            image, flowmap_times = generate_one(pipe, prompt, seed, args)
            if time_summary is None:
                time_summary = flowmap_time_summary(flowmap_times, args.flowmap_kernel_type, args.flowmap_endpoint_noise_level, args.flowmap_post_sde_noise_level)
            image.save(image_path)
            print(f"saved {image_path}", flush=True)
        images.append(image)

    rewards = score_images(images, PROMPTS, args.skip_ocr)
    records = []
    for i, prompt in enumerate(PROMPTS):
        records.append(
            {
                "prompt_index": i,
                "target_text": target_text(prompt),
                "seed": SEEDS[i],
                "reward": rewards[i],
                "image": str((outdir / f"prompt_{i:02d}_base_seed{SEEDS[i]}.png").resolve()),
                "prompt": prompt,
            }
        )

    metrics = {
        "base_model": str(Path(args.base_model).resolve()),
        "meanflow_checkpoint": str(Path(args.meanflow_checkpoint).resolve()),
        "checkpoint_lora": None,
        "height": args.height,
        "width": args.width,
        "steps": args.steps,
        "guidance_scale": args.guidance_scale,
        "flowmap_delta": args.flowmap_delta_value,
        "flowmap_delta_schedule": args.flowmap_delta_schedule_value,
        "flowmap_k": args.flowmap_k_value,
        "flowmap_terminal_base_sigma": args.flowmap_terminal_base_sigma,
        "flowmap_final_step_mode": args.flowmap_final_step_mode,
        "flowmap_final_sde_delta": args.flowmap_final_sde_delta,
        "flowmap_final_sde_noise_level": args.flowmap_final_sde_noise_level,
        "flowmap_correlated_noise": args.flowmap_correlated_noise,
        "flowmap_kernel_type": args.flowmap_kernel_type,
        "flowmap_endpoint_noise_level": args.flowmap_endpoint_noise_level,
        "flowmap_endpoint_detach_m1": args.flowmap_endpoint_detach_m1,
        "flowmap_post_sde_noise_level": args.flowmap_post_sde_noise_level,
        "flowmap_sde_h_schedule": args.flowmap_sde_h_schedule_value,
        "flowmap_sde_h_num_steps": args.flowmap_sde_h_num_steps,
        "max_sequence_length": args.max_sequence_length,
        "time_summary": time_summary,
        "records": records,
        "mean_reward": float(sum(rewards) / len(rewards)),
    }
    metrics_path.write_text(json.dumps(metrics, indent=2))
    print(f"saved {metrics_path}", flush=True)
    print(json.dumps({"mean_reward": metrics["mean_reward"], "rewards": rewards}, indent=2), flush=True)
    make_grid(records, images, outdir / "grid.png", args.width, args.height)


if __name__ == "__main__":
    main()
