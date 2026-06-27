"""
train_lora.py
Self-contained LoRA fine-tuning of Stable Diffusion v1.5 on the prepared DDI set.

Why LoRA: it freezes the 860M-param UNet and trains only small adapter matrices
(~3M params). On ~650 images this converges in minutes, fits in <10 GB VRAM, and
reuses SD's pretrained image prior so outputs look realistic instead of noise.

Usage (single GPU):
    python train_lora.py --data ./ddi_prepared --out ./ddi_lora \
        --steps 1500 --batch 2 --res 512

Outputs:
    <out>/pytorch_lora_weights.safetensors   (load this in generate.py)
"""
import argparse, json, math, os, random
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from tqdm.auto import tqdm

from diffusers import (
    AutoencoderKL, DDPMScheduler, UNet2DConditionModel, StableDiffusionPipeline,
)
from diffusers.optimization import get_scheduler
from transformers import CLIPTextModel, CLIPTokenizer
from peft import LoraConfig
from diffusers.utils import convert_state_dict_to_diffusers
from peft.utils import get_peft_model_state_dict

# runwayml/stable-diffusion-v1-5 was removed from the Hub in 2024; this is the
# canonical community re-host. Swap for any local SD1.5 path if you have one.
MODEL_ID = "stable-diffusion-v1-5/stable-diffusion-v1-5"


class CaptionedImages(Dataset):
    def __init__(self, data_dir, tokenizer, res):
        self.dir = Path(data_dir)
        self.tok = tokenizer
        self.records = [json.loads(l) for l in open(self.dir / "metadata.jsonl", encoding="utf-8")]
        self.tf = transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),  # -> [-1, 1] for the VAE
        ])

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        r = self.records[i]
        img = Image.open(self.dir / r["file_name"]).convert("RGB")
        pixel = self.tf(img)
        ids = self.tok(r["text"], padding="max_length", truncation=True,
                       max_length=self.tok.model_max_length, return_tensors="pt").input_ids[0]
        return {"pixel_values": pixel, "input_ids": ids}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="./ddi_lora")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--res", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    random.seed(args.seed); torch.manual_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    weight_dtype = torch.float16 if device == "cuda" else torch.float32

    # --- load frozen components ---
    tokenizer = CLIPTokenizer.from_pretrained(MODEL_ID, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(MODEL_ID, subfolder="text_encoder")
    vae = AutoencoderKL.from_pretrained(MODEL_ID, subfolder="vae")
    unet = UNet2DConditionModel.from_pretrained(MODEL_ID, subfolder="unet")
    noise_sched = DDPMScheduler.from_pretrained(MODEL_ID, subfolder="scheduler")

    vae.requires_grad_(False); text_encoder.requires_grad_(False); unet.requires_grad_(False)
    vae.to(device, dtype=weight_dtype)
    text_encoder.to(device, dtype=weight_dtype)
    unet.to(device, dtype=weight_dtype)

    # --- inject LoRA into UNet attention layers ---
    lora_cfg = LoraConfig(
        r=args.rank, lora_alpha=args.rank,
        init_lora_weights="gaussian",
        target_modules=["to_k", "to_q", "to_v", "to_out.0"],
    )
    unet.add_adapter(lora_cfg)
    for p in unet.parameters():
        if p.requires_grad:
            p.data = p.data.float()  # keep trainable LoRA params in fp32
    lora_params = [p for p in unet.parameters() if p.requires_grad]
    print(f"Trainable LoRA params: {sum(p.numel() for p in lora_params)/1e6:.2f}M")

    if device == "cuda":
        unet.enable_gradient_checkpointing()

    ds = CaptionedImages(args.data, tokenizer, args.res)
    dl = DataLoader(ds, batch_size=args.batch, shuffle=True, num_workers=2, drop_last=True)
    print(f"Dataset: {len(ds)} images, {len(dl)} batches/epoch")

    opt = torch.optim.AdamW(lora_params, lr=args.lr)
    lr_sched = get_scheduler("constant", optimizer=opt,
                             num_warmup_steps=0, num_training_steps=args.steps)
    scaler = torch.cuda.amp.GradScaler(enabled=(device == "cuda"))

    step = 0
    pbar = tqdm(total=args.steps, desc="train")
    unet.train()
    while step < args.steps:
        for batch in dl:
            with torch.no_grad():
                pix = batch["pixel_values"].to(device, dtype=weight_dtype)
                latents = vae.encode(pix).latent_dist.sample() * vae.config.scaling_factor
                enc = text_encoder(batch["input_ids"].to(device))[0]

            noise = torch.randn_like(latents)
            bsz = latents.shape[0]
            t = torch.randint(0, noise_sched.config.num_train_timesteps, (bsz,), device=device).long()
            noisy = noise_sched.add_noise(latents, noise, t)

            with torch.autocast(device_type="cuda" if device == "cuda" else "cpu",
                                dtype=weight_dtype, enabled=(device == "cuda")):
                pred = unet(noisy, t, encoder_hidden_states=enc).sample
                target = noise  # epsilon-prediction for SD1.5
                loss = F.mse_loss(pred.float(), target.float(), reduction="mean")

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
            scaler.step(opt); scaler.update(); lr_sched.step(); opt.zero_grad()

            step += 1
            pbar.update(1)
            if step % 50 == 0:
                pbar.set_postfix(loss=f"{loss.item():.4f}")
            if step >= args.steps:
                break

    pbar.close()

    # --- save LoRA weights in diffusers-loadable format ---
    unet_lora = convert_state_dict_to_diffusers(get_peft_model_state_dict(unet))
    StableDiffusionPipeline.save_lora_weights(save_directory=args.out, unet_lora_layers=unet_lora)
    print(f"Saved LoRA to {args.out}/pytorch_lora_weights.safetensors")


if __name__ == "__main__":
    main()
