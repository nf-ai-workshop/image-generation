"""
generate.py
Sample synthetic dermatology images from the trained LoRA and save a grid.

Usage:
    python generate.py --lora ./ddi_lora --n 16 --out ./samples \
        --prompt "a clinical dermatology photograph of a skin lesion"
"""
import argparse, os, math
import torch
from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler
from PIL import Image

MODEL_ID = "stable-diffusion-v1-5/stable-diffusion-v1-5"


def grid(imgs, cols):
    rows = math.ceil(len(imgs) / cols)
    w, h = imgs[0].size
    canvas = Image.new("RGB", (cols * w, rows * h), "white")
    for i, im in enumerate(imgs):
        canvas.paste(im, ((i % cols) * w, (i // cols) * h))
    return canvas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lora", default="./ddi_lora")
    ap.add_argument("--out", default="./samples")
    ap.add_argument("--prompt", default="a clinical dermatology photograph of a skin lesion")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--guidance", type=float, default=4.0)
    ap.add_argument("--scale", type=float, default=0.9, help="LoRA strength 0-1")
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    pipe = StableDiffusionPipeline.from_pretrained(MODEL_ID, torch_dtype=dtype, safety_checker=None)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    pipe.load_lora_weights(args.lora)
    pipe.fuse_lora(lora_scale=args.scale)
    pipe.to(device)
    pipe.set_progress_bar_config(disable=True)

    imgs = []
    for i in range(args.n):
        g = torch.Generator(device=device).manual_seed(args.seed + i)
        img = pipe(args.prompt, num_inference_steps=args.steps,
                   guidance_scale=args.guidance, generator=g).images[0]
        img.save(os.path.join(args.out, f"sample_{i:03d}.png"))
        imgs.append(img)

    cols = min(4, args.n)
    grid(imgs, cols).save(os.path.join(args.out, "grid.png"))
    print(f"Saved {args.n} images + grid.png to {args.out}")


if __name__ == "__main__":
    main()
