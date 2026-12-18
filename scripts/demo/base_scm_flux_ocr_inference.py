import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from diffusers import AutoencoderKL, SCMScheduler
from PIL import Image, ImageDraw, ImageFont
from transformers import CLIPTokenizer, T5TokenizerFast

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
T2I_DISTILL_ROOT = REPO_ROOT / "third_party" / "T2I-Distill"
sys.path.insert(0, str(T2I_DISTILL_ROOT))

from flow_grpo.ocr import OcrScorer
from model.mmdit_flux import FluxTransformer2DModelTimestepX1GuidanceX1
from model.pipeline import FluxPipeline_sCM
from model.utils import import_model_class_from_model_name_or_path, load_text_encoders
from scripts.demo.compare_meanflow_flux_ocr_checkpoint import PROMPTS, SEEDS


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", default="outputs/base_scm_flux_ocr")
    parser.add_argument(
        "--base-model",
        default="checkpoints/flux1lite",
    )
    parser.add_argument(
        "--scm-checkpoint",
        default="checkpoints/T2I-Distill/flux1lite_scm.pt",
    )
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--guidance-scale", type=float, default=3.5)
    parser.add_argument("--max-sequence-length", type=int, default=256)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cpu-offload", action="store_true")
    parser.add_argument("--skip-ocr", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def safe_float_tag(value):
    return str(value).replace(".", "p")


def load_scm_flux_pipe(args):
    base_model = Path(args.base_model)
    if not base_model.exists():
        raise FileNotFoundError(f"base model path does not exist: {base_model}")
    if not Path(args.scm_checkpoint).is_file():
        raise FileNotFoundError(f"SCM checkpoint path does not exist: {args.scm_checkpoint}")

    base_model_path = str(base_model)
    scheduler = SCMScheduler(
        num_train_timesteps=1000,
        prediction_type="trigflow",
        sigma_data=0.5,
    )
    if args.steps != 2:
        scheduler.set_timesteps(num_inference_steps=args.steps, intermediate_timesteps=None)

    transformer = FluxTransformer2DModelTimestepX1GuidanceX1.from_pretrained(
        base_model_path,
        subfolder="transformer",
        revision=None,
        variant=None,
    )
    checkpoint = torch.load(args.scm_checkpoint, map_location="cpu", weights_only=False)
    state_dict = checkpoint["module"] if isinstance(checkpoint, dict) and "module" in checkpoint else checkpoint
    missing_keys, unexpected_keys = transformer.load_state_dict(state_dict, strict=False)
    print(f"loaded SCM checkpoint: missing={len(missing_keys)} unexpected={len(unexpected_keys)}", flush=True)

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

    pipe = FluxPipeline_sCM.from_pretrained(
        base_model_path,
        scheduler=scheduler,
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


def target_text(prompt):
    parts = prompt.split('"')
    return parts[1] if len(parts) > 1 else prompt[:48]


def generate_one(pipe, prompt, seed, args):
    generator_device = args.device if str(args.device).startswith("cuda") else pipe.device
    generator = torch.Generator(device=generator_device).manual_seed(seed)
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=str(args.device).startswith("cuda")):
        image = pipe(
            prompt=prompt,
            height=args.height,
            width=args.width,
            guidance_scale=args.guidance_scale,
            num_inference_steps=args.steps,
            num_images_per_prompt=1,
            max_sequence_length=args.max_sequence_length,
            generator=generator,
            intermediate_timesteps=1.3 if args.steps == 2 else None,
        )[0][0]
    return image.convert("RGB")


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
        label = f"Base SCM Flux | OCR {rec['reward']:.3f}"
        y_label = y + prompt_h
        draw.text((margin, y_label + 10), label, fill="black", font=font)
        canvas.paste(images[i], (margin, y + prompt_h + label_h))

    canvas.save(out_path)
    print(f"saved {out_path.resolve()}", flush=True)


def main():
    args = parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        args.device = "cpu"

    run_tag = f"steps{args.steps}_cfg{safe_float_tag(args.guidance_scale)}_seq{args.max_sequence_length}"
    outdir = Path(args.output_root) / run_tag
    outdir.mkdir(parents=True, exist_ok=True)
    metrics_path = outdir / "metrics.json"
    if metrics_path.is_file() and not args.force:
        print(f"skip existing {metrics_path}", flush=True)
        return

    print(f"device={args.device}", flush=True)
    print(f"base_model={args.base_model}", flush=True)
    print(f"scm_checkpoint={args.scm_checkpoint}", flush=True)
    print(f"steps={args.steps}", flush=True)
    print(f"guidance_scale={args.guidance_scale}", flush=True)
    print(f"max_sequence_length={args.max_sequence_length}", flush=True)

    pipe = load_scm_flux_pipe(args)
    images = []
    for i, (prompt, seed) in enumerate(zip(PROMPTS, SEEDS)):
        image_path = outdir / f"prompt_{i:02d}_base_scm_seed{seed}.png"
        if image_path.is_file() and not args.force:
            image = Image.open(image_path).convert("RGB")
            print(f"reuse {image_path}", flush=True)
        else:
            image = generate_one(pipe, prompt, seed, args)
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
                "image": str((outdir / f"prompt_{i:02d}_base_scm_seed{SEEDS[i]}.png").resolve()),
                "prompt": prompt,
            }
        )

    metrics = {
        "base_model": str(Path(args.base_model).resolve()),
        "scm_checkpoint": str(Path(args.scm_checkpoint).resolve()),
        "height": args.height,
        "width": args.width,
        "steps": args.steps,
        "guidance_scale": args.guidance_scale,
        "max_sequence_length": args.max_sequence_length,
        "records": records,
        "mean_reward": float(sum(rewards) / len(rewards)),
    }
    metrics_path.write_text(json.dumps(metrics, indent=2))
    print(f"saved {metrics_path}", flush=True)
    print(json.dumps({"mean_reward": metrics["mean_reward"], "rewards": rewards}, indent=2), flush=True)
    make_grid(records, images, outdir / "grid.png", args.width, args.height)


if __name__ == "__main__":
    main()
