import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from diffusers import AutoencoderKL, FlowMatchEulerDiscreteScheduler
from peft import PeftModel
from PIL import Image, ImageDraw, ImageFont
from transformers import CLIPTokenizer, T5TokenizerFast

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
T2I_DISTILL_ROOT = REPO_ROOT / "third_party" / "T2I-Distill"
sys.path.insert(0, str(T2I_DISTILL_ROOT))

from flow_grpo.diffusers_patch.meanflow_flux_pipeline_with_logprob import meanflow_pipeline_with_logprob
from flow_grpo.ocr import OcrScorer
from model.mmdit_flux import FluxTransformer2DModelDualTimestepTimestepX1GuidanceX1
from model.pipeline import FluxPipeline_MeanFlow
from model.utils import import_model_class_from_model_name_or_path, load_text_encoders


PROMPTS = [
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
SEEDS = [42, 43, 44]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-root", default="outputs/ocr_meanflow_flux_checkpoint_compare")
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
    parser.add_argument("--flowmap-delta", type=float, default=None)
    parser.add_argument("--flowmap-delta-schedule", default=None)
    parser.add_argument("--flowmap-k-schedule", default=None)
    parser.add_argument("--flowmap-terminal-base-sigma", type=float, default=None)
    parser.add_argument("--flowmap-final-step-mode", default="deterministic", choices=["deterministic", "final_tail_sde", "final_tail_ode"])
    parser.add_argument("--flowmap-final-sde-delta", type=float, default=None)
    parser.add_argument("--flowmap-final-sde-noise-level", type=float, default=0.7)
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


def infer_flowmap_delta(checkpoint):
    text = str(checkpoint)
    if "delta005" in text:
        return 0.05
    if "delta003" in text:
        return 0.03
    if "delta001" in text:
        return 0.01
    return 0.01


def safe_float_tag(value):
    return str(value).replace(".", "p")


def parse_delta_schedule(value):
    if value is None:
        return None
    return [float(x) for x in value.split(",") if x.strip()]


def delta_tag(delta):
    if isinstance(delta, (list, tuple)):
        return "deltas" + "-".join(safe_float_tag(x) for x in delta)
    return f"delta{safe_float_tag(delta)}"


def checkpoint_lora_dir(checkpoint):
    checkpoint = Path(checkpoint)
    if (checkpoint / "lora" / "adapter_model.safetensors").is_file():
        return checkpoint / "lora"
    if (checkpoint / "adapter_model.safetensors").is_file():
        return checkpoint
    raise FileNotFoundError(f"Cannot find adapter_model.safetensors under {checkpoint}")


def load_meanflow_flux_pipe(args):
    base_model = Path(args.base_model)
    if not base_model.exists():
        raise FileNotFoundError(f"base model path does not exist: {base_model}")
    base_model_path = str(base_model)

    noise_scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(base_model_path, subfolder="scheduler")
    transformer = FluxTransformer2DModelDualTimestepTimestepX1GuidanceX1.from_pretrained(
        base_model_path,
        subfolder="transformer",
        revision=None,
        variant=None,
        low_cpu_mem_usage=False,
    )

    checkpoint = torch.load(args.meanflow_checkpoint, map_location="cpu", weights_only=True)
    state_dict = checkpoint["module"] if isinstance(checkpoint, dict) and "module" in checkpoint else checkpoint
    missing_keys, unexpected_keys = transformer.load_state_dict(state_dict, strict=False)
    print(
        f"loaded meanflow checkpoint: missing={len(missing_keys)} unexpected={len(unexpected_keys)}",
        flush=True,
    )

    tokenizer_one = CLIPTokenizer.from_pretrained(base_model_path, subfolder="tokenizer", revision=None)
    tokenizer_two = T5TokenizerFast.from_pretrained(base_model_path, subfolder="tokenizer_2", revision=None)
    text_encoder_cls_one = import_model_class_from_model_name_or_path(base_model_path, revision=None)
    text_encoder_cls_two = import_model_class_from_model_name_or_path(
        base_model_path,
        revision=None,
        subfolder="text_encoder_2",
    )
    text_args = SimpleNamespace(
        pretrained_model_name_or_path=base_model_path,
        revision=None,
        variant=None,
    )
    text_encoder_one, text_encoder_two = load_text_encoders(text_encoder_cls_one, text_encoder_cls_two, text_args)
    vae = AutoencoderKL.from_pretrained(base_model_path, subfolder="vae", revision=None, variant=None)

    pipe = FluxPipeline_MeanFlow.from_pretrained(
        base_model_path,
        scheduler=noise_scheduler,
        vae=vae,
        transformer=transformer,
        text_encoder=text_encoder_one,
        text_encoder_2=text_encoder_two,
        tokenizer=tokenizer_one,
        tokenizer_2=tokenizer_two,
        torch_dtype=torch.bfloat16,
    )
    pipe.safety_checker = None
    pipe.set_progress_bar_config(disable=False)
    if args.cpu_offload and str(args.device).startswith("cuda"):
        pipe.enable_model_cpu_offload(device=args.device)
    else:
        pipe = pipe.to(args.device)
    pipe.vae.eval()
    pipe.text_encoder.eval()
    pipe.text_encoder_2.eval()
    pipe.transformer.eval()
    return pipe


def generate_images(pipe, prompts, seeds, outdir, prefix, args):
    images = []
    for i, (prompt, seed) in enumerate(zip(prompts, seeds)):
        path = outdir / f"prompt_{i:02d}_{prefix}_seed{seed}.png"
        if path.is_file() and not args.force:
            image = Image.open(path).convert("RGB")
            print(f"reuse {path}", flush=True)
        else:
            generator_device = args.device if str(args.device).startswith("cuda") else pipe.device
            generator = torch.Generator(device=generator_device).manual_seed(seed)
            image, _, _, _, _, _ = meanflow_pipeline_with_logprob(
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
                flowmap_delta=args.flowmap_delta,
                flowmap_k=args.flowmap_k,
                flowmap_terminal_base_sigma=args.flowmap_terminal_base_sigma,
                flowmap_final_step_mode=args.flowmap_final_step_mode,
                flowmap_final_sde_delta=args.flowmap_final_sde_delta,
                flowmap_final_sde_noise_level=args.flowmap_final_sde_noise_level,
                flowmap_kernel_type=args.flowmap_kernel_type,
                flowmap_endpoint_noise_level=args.flowmap_endpoint_noise_level,
                flowmap_endpoint_detach_m1=args.flowmap_endpoint_detach_m1,
                flowmap_post_sde_noise_level=args.flowmap_post_sde_noise_level,
                flowmap_sde_h_schedule=args.flowmap_sde_h_schedule,
                flowmap_sde_h_num_steps=args.flowmap_sde_h_num_steps,
            )
            image = image[0].convert("RGB")
            image.save(path)
            print(f"saved {path}", flush=True)
        images.append(image)
    return images


def score_images(images, prompts, skip_ocr):
    if skip_ocr:
        return [0.0 for _ in images]
    scorer = OcrScorer(use_gpu=False)
    return [float(x) for x in scorer(images, prompts)]


def make_grid(records, base_images, checkpoint_images, out_path, width, height):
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
        target_line = f"Prompt {i} target: {rec['target_text']} | seed {rec['seed']}"
        draw.text((margin, y + 8), target_line[:150], fill="black", font=font)
        base_label = f"Base MeanFlow Flux | OCR reward {rec['base_reward']:.3f}"
        ckpt_label = f"{rec['checkpoint_name']} | OCR reward {rec['checkpoint_reward']:.3f}"
        y_label = y + prompt_h
        draw.text((margin, y_label + 10), base_label, fill="black", font=font)
        draw.text((margin + width + gap, y_label + 10), ckpt_label, fill="black", font=font)
        y_img = y + prompt_h + label_h
        canvas.paste(base_images[i], (margin, y_img))
        canvas.paste(checkpoint_images[i], (margin + width + gap, y_img))

    canvas.save(out_path)
    print(f"saved {out_path.resolve()}", flush=True)


def main():
    args = parse_args()
    lora_dir = checkpoint_lora_dir(args.checkpoint)
    delta_schedule = parse_delta_schedule(args.flowmap_delta_schedule)
    args.flowmap_k = parse_delta_schedule(args.flowmap_k_schedule)
    args.flowmap_sde_h_schedule = parse_delta_schedule(args.flowmap_sde_h_schedule)
    if delta_schedule is not None:
        args.flowmap_delta = delta_schedule
    elif args.flowmap_delta is None:
        args.flowmap_delta = infer_flowmap_delta(args.checkpoint)
    checkpoint_root = Path(args.checkpoint)
    checkpoint_name = checkpoint_root.name if checkpoint_root.name.startswith("checkpoint-") else checkpoint_root.parent.name

    output_root = Path(args.output_root)
    run_tag = f"{delta_tag(args.flowmap_delta)}_seq{args.max_sequence_length}"
    if args.flowmap_k is not None:
        run_tag = f"{run_tag}_k{'-'.join(safe_float_tag(x) for x in args.flowmap_k)}"
    if args.flowmap_terminal_base_sigma is not None:
        run_tag = f"{run_tag}_tnode{safe_float_tag(args.flowmap_terminal_base_sigma)}"
    if args.flowmap_final_step_mode != "deterministic":
        final_delta = args.flowmap_final_sde_delta if args.flowmap_final_sde_delta is not None else (args.flowmap_delta[-1] if isinstance(args.flowmap_delta, list) else args.flowmap_delta)
        run_tag = f"{run_tag}_{args.flowmap_final_step_mode}_fd{safe_float_tag(final_delta)}_nl{safe_float_tag(args.flowmap_final_sde_noise_level)}"
    if args.flowmap_kernel_type != "renoise":
        noise_tag = args.flowmap_post_sde_noise_level if args.flowmap_kernel_type == "post_flow_sde" and args.flowmap_post_sde_noise_level is not None else args.flowmap_endpoint_noise_level
        run_tag = f"{run_tag}_{args.flowmap_kernel_type}_a{safe_float_tag(noise_tag)}"
        if args.flowmap_kernel_type == "post_flow_sde" and args.flowmap_sde_h_schedule is None:
            run_tag = f"{run_tag}_hflowgrpo{args.flowmap_sde_h_num_steps}"
        if not args.flowmap_endpoint_detach_m1:
            run_tag = f"{run_tag}_m1grad"
    base_outdir = output_root / f"base_meanflow_flux_{run_tag}"
    outdir = output_root / f"{checkpoint_name}_{run_tag}"
    base_outdir.mkdir(parents=True, exist_ok=True)
    outdir.mkdir(parents=True, exist_ok=True)

    metrics_path = outdir / "metrics.json"
    if metrics_path.is_file() and not args.force:
        print(f"skip existing {metrics_path}", flush=True)
        return

    if args.device == "cuda" and not torch.cuda.is_available():
        args.device = "cpu"
    print(f"device={args.device}", flush=True)
    print(f"base_model={args.base_model}", flush=True)
    print(f"meanflow_checkpoint={args.meanflow_checkpoint}", flush=True)
    print(f"checkpoint={lora_dir.resolve()}", flush=True)
    print(f"flowmap_final_step_mode={args.flowmap_final_step_mode}", flush=True)
    print(f"flowmap_final_sde_delta={args.flowmap_final_sde_delta}", flush=True)
    print(f"flowmap_final_sde_noise_level={args.flowmap_final_sde_noise_level}", flush=True)
    print(f"flowmap_kernel_type={args.flowmap_kernel_type}", flush=True)
    print(f"flowmap_endpoint_noise_level={args.flowmap_endpoint_noise_level}", flush=True)
    print(f"flowmap_endpoint_detach_m1={args.flowmap_endpoint_detach_m1}", flush=True)
    print(f"flowmap_post_sde_noise_level={args.flowmap_post_sde_noise_level}", flush=True)
    print(f"flowmap_sde_h_schedule={args.flowmap_sde_h_schedule}", flush=True)
    print(f"flowmap_sde_h_num_steps={args.flowmap_sde_h_num_steps}", flush=True)

    pipe = load_meanflow_flux_pipe(args)
    base_images = generate_images(pipe, PROMPTS, SEEDS, base_outdir, "base", args)

    pipe.transformer = PeftModel.from_pretrained(pipe.transformer, str(lora_dir))
    pipe.transformer = pipe.transformer.merge_and_unload()
    pipe.transformer = pipe.transformer.to(device=pipe.device)
    pipe.transformer.eval()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    checkpoint_images = generate_images(pipe, PROMPTS, SEEDS, outdir, checkpoint_name, args)

    base_rewards = score_images(base_images, PROMPTS, args.skip_ocr)
    checkpoint_rewards = score_images(checkpoint_images, PROMPTS, args.skip_ocr)

    records = []
    for i, prompt in enumerate(PROMPTS):
        records.append(
            {
                "prompt_index": i,
                "target_text": prompt.split('"')[1],
                "seed": SEEDS[i],
                "base_reward": base_rewards[i],
                "checkpoint_reward": checkpoint_rewards[i],
                "checkpoint_name": checkpoint_name,
                "base_image": str((base_outdir / f"prompt_{i:02d}_base_seed{SEEDS[i]}.png").resolve()),
                "checkpoint_image": str((outdir / f"prompt_{i:02d}_{checkpoint_name}_seed{SEEDS[i]}.png").resolve()),
                "prompt": prompt,
            }
        )

    metrics = {
        "base_model": str(Path(args.base_model).resolve()),
        "meanflow_checkpoint": str(Path(args.meanflow_checkpoint).resolve()),
        "checkpoint": str(lora_dir.resolve()),
        "height": args.height,
        "width": args.width,
        "steps": args.steps,
        "guidance_scale": args.guidance_scale,
        "flowmap_delta": args.flowmap_delta,
        "flowmap_k": args.flowmap_k,
        "flowmap_terminal_base_sigma": args.flowmap_terminal_base_sigma,
        "flowmap_final_step_mode": args.flowmap_final_step_mode,
        "flowmap_final_sde_delta": args.flowmap_final_sde_delta,
        "flowmap_final_sde_noise_level": args.flowmap_final_sde_noise_level,
        "flowmap_kernel_type": args.flowmap_kernel_type,
        "flowmap_endpoint_noise_level": args.flowmap_endpoint_noise_level,
        "flowmap_endpoint_detach_m1": args.flowmap_endpoint_detach_m1,
        "flowmap_post_sde_noise_level": args.flowmap_post_sde_noise_level,
        "flowmap_sde_h_schedule": args.flowmap_sde_h_schedule,
        "flowmap_sde_h_num_steps": args.flowmap_sde_h_num_steps,
        "max_sequence_length": args.max_sequence_length,
        "records": records,
        "mean_base_reward": float(sum(base_rewards) / len(base_rewards)),
        "mean_checkpoint_reward": float(sum(checkpoint_rewards) / len(checkpoint_rewards)),
    }
    metrics_path.write_text(json.dumps(metrics, indent=2))
    print(f"saved {metrics_path}", flush=True)
    print(json.dumps({k: metrics[k] for k in ["mean_base_reward", "mean_checkpoint_reward"]}, indent=2), flush=True)

    make_grid(records, base_images, checkpoint_images, outdir / "comparison_grid.png", args.width, args.height)


if __name__ == "__main__":
    main()
