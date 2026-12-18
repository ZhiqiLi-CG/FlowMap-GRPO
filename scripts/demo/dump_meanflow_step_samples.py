import argparse
import json
import sys
from pathlib import Path

import torch
from peft import PeftModel
from tqdm.auto import tqdm

if hasattr(torch.backends, "cuda"):
    if hasattr(torch.backends.cuda, "enable_flash_sdp"):
        torch.backends.cuda.enable_flash_sdp(False)
    if hasattr(torch.backends.cuda, "enable_mem_efficient_sdp"):
        torch.backends.cuda.enable_mem_efficient_sdp(False)
    if hasattr(torch.backends.cuda, "enable_math_sdp"):
        torch.backends.cuda.enable_math_sdp(True)

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
T2I_DISTILL_ROOT = REPO_ROOT / "third_party" / "T2I-Distill"
sys.path.insert(0, str(T2I_DISTILL_ROOT))

from flow_grpo.diffusers_patch.meanflow_flux_pipeline_with_logprob import meanflow_pipeline_with_logprob
from scripts.demo.compare_meanflow_flux_ocr_checkpoint import checkpoint_lora_dir, load_meanflow_flux_pipe


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--prompt-file", default="dataset/ocr/test.txt")
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--steps", default="4,5,6,7")
    parser.add_argument("--num-samples", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed-base", type=int, default=12345)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cpu-offload", action="store_true")
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--guidance-scale", type=float, default=3.5)
    parser.add_argument("--max-sequence-length", type=int, default=256)
    parser.add_argument("--base-model", default="checkpoints/flux1lite")
    parser.add_argument("--meanflow-checkpoint", default="checkpoints/T2I-Distill/flux1lite_meanflow.pt")
    parser.add_argument("--flowmap-delta", type=float, default=0.03)
    parser.add_argument("--flowmap-terminal-base-sigma", type=float, default=0.05)
    parser.add_argument("--flowmap-final-step-mode", default="deterministic")
    parser.add_argument("--flowmap-kernel-type", default="post_flow_sde")
    parser.add_argument("--flowmap-endpoint-noise-level", type=float, default=0.7)
    parser.add_argument("--flowmap-post-sde-noise-level", type=float, default=0.0)
    parser.add_argument("--flowmap-sde-h-num-steps", type=int, default=6)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def read_prompts(path, num_samples):
    prompts = [line.strip() for line in Path(path).read_text().splitlines() if line.strip()]
    return prompts[:num_samples]


def target_text(prompt):
    parts = prompt.split('"')
    return parts[1] if len(parts) > 1 else prompt[:80]


def make_generators(device, seed_base, start, count):
    generator_device = device if str(device).startswith("cuda") else "cpu"
    return [torch.Generator(device=generator_device).manual_seed(seed_base + start + i) for i in range(count)]


def main():
    args = parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        args.device = "cpu"
    steps_list = [int(x.strip()) for x in args.steps.split(",") if x.strip()]
    prompts = read_prompts(args.prompt_file, args.num_samples)
    out_root = Path(args.output_root)
    out_root.mkdir(parents=True, exist_ok=True)

    print(f"checkpoint={args.checkpoint}", flush=True)
    print(f"steps={steps_list}", flush=True)
    print(f"num_prompts={len(prompts)}", flush=True)
    print(f"output_root={out_root.resolve()}", flush=True)

    pipe = load_meanflow_flux_pipe(args)
    lora_dir = checkpoint_lora_dir(args.checkpoint)
    print(f"loading checkpoint lora={lora_dir.resolve()}", flush=True)
    pipe.transformer = PeftModel.from_pretrained(pipe.transformer, str(lora_dir))
    pipe.transformer = pipe.transformer.merge_and_unload()
    pipe.transformer = pipe.transformer.to(device=pipe.device)
    pipe.transformer.eval()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    for steps in steps_list:
        step_dir = out_root / f"steps{steps}"
        step_dir.mkdir(parents=True, exist_ok=True)
        records_path = step_dir / "records.jsonl"
        with records_path.open("w") as records_file:
            for start in tqdm(range(0, len(prompts), args.batch_size), desc=f"dump steps={steps}"):
                batch_prompts = prompts[start:start + args.batch_size]
                generators = make_generators(args.device, args.seed_base, start, len(batch_prompts))
                with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=str(args.device).startswith("cuda")):
                    images, _, _, _, _, _ = meanflow_pipeline_with_logprob(
                        pipe,
                        prompt=batch_prompts,
                        height=args.height,
                        width=args.width,
                        num_inference_steps=steps,
                        guidance_scale=args.guidance_scale,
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
                for offset, (prompt, image) in enumerate(zip(batch_prompts, images)):
                    index = start + offset
                    seed = args.seed_base + index
                    image_path = step_dir / f"sample_{index:03d}_seed{seed}.png"
                    if args.force or not image_path.exists():
                        image.convert("RGB").save(image_path)
                    records_file.write(json.dumps({
                        "index": index,
                        "seed": seed,
                        "steps": steps,
                        "target_text": target_text(prompt),
                        "prompt": prompt,
                        "image": str(image_path.resolve()),
                    }, sort_keys=True) + "\n")
        print(f"saved {records_path.resolve()}", flush=True)


if __name__ == "__main__":
    main()
