# 2-Hour Plan: Synthesizing DDI-like Skin Images

**Goal:** a working proof-of-concept generative model that produces images resembling the DDI (Diverse Dermatology Images) photos, trained locally on an NVIDIA GPU within ~2 hours.

## Method choice (and why)

Don't train a generative model from scratch — with ~650 images and a 2-hour budget you'd only get noise. Instead **fine-tune Stable Diffusion v1.5 with LoRA**. LoRA freezes the pretrained model and trains tiny adapter matrices (~3M of 860M params), so it:

- converges in minutes on a few hundred images,
- fits in <10 GB VRAM,
- reuses SD's natural-image prior, so outputs look photographic instead of random.

Alternatives considered: StyleGAN2-ADA is purpose-built for limited data and gives unconditional samples, but setup + training is slower and heavier for a 2-hour POC. A from-scratch DDPM won't look good in time. LoRA is the reliable choice here.

## Timeline

| Time | Step | Command |
|---|---|---|
| 0:00–0:25 | **Environment.** Install PyTorch for your CUDA, then deps. Verify GPU. | see *Setup* below |
| 0:25–0:40 | **Data prep.** Resize/center-crop all DDI images to 512², build captions. | `python prepare_data.py --src "<DDI folder>" --out ./ddi_prepared` |
| 0:40–0:50 | **Smoke test.** Run 50 steps to confirm it trains and saves. | `python train_lora.py --data ./ddi_prepared --out ./ddi_lora --steps 50` |
| 0:50–1:35 | **Real training.** ~1500 steps (≈ 25–45 min on a 3090/4090). | `python train_lora.py --data ./ddi_prepared --out ./ddi_lora --steps 1500 --batch 2` |
| 1:35–1:55 | **Generate & eyeball.** Sample a grid; tune `--scale`/`--guidance`. | `python generate.py --lora ./ddi_lora --n 16` |
| 1:55–2:00 | **Document.** Save the grid + note what worked. | — |

## Setup

This project uses [uv](https://docs.astral.sh/uv/) and is **NVIDIA/CUDA-only**. The
PyTorch CUDA 12.8 (cu128) build and Python 3.11 are pinned in `pyproject.toml` /
`.python-version`, so a single command builds the whole environment:

```bash
# 1) provision Python 3.11 + venv + all deps (incl. the cu128 torch build)
uv sync                     # add --extra bnb for bitsandbytes
# 2) confirm the GPU is visible
uv run python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

The cu128 build is required for recent GPUs (RTX 40/50-series, sm_120); older cu121
wheels will fail with "no kernel image" errors on those cards. The first training run
downloads SD1.5 (~4 GB) from HuggingFace — do this early so it's cached. If you're
behind a login, run `uv run huggingface-cli login` first.

## Files

- `prepare_data.py` — builds `ddi_prepared/` (512² images + `metadata.jsonl` captions). Auto-uses a DDI metadata CSV for disease/skin-tone captions if it finds one, else a generic caption.
- `train_lora.py` — self-contained LoRA training loop; writes `ddi_lora/pytorch_lora_weights.safetensors`.
- `generate.py` — loads the LoRA and saves sample images + `grid.png`.
- `pyproject.toml` / `uv.lock` — pinned dependencies + the cu128 PyTorch index.

## Knobs that matter

- **VRAM tight?** add `--batch 1`; install `bitsandbytes` (already gradient-checkpointed).
- **Outputs too generic / not DDI-like?** train more steps (2000–3000) or raise `--scale` toward 1.0 at generation.
- **Outputs distorted / over-fit?** lower `--steps`, lower `--scale` to ~0.7, or lower `--lr` to 5e-5.
- **Resolution:** 512² is the SD1.5 sweet spot. Going lower hurts quality; higher costs VRAM/time.

## Honest caveats for the workshop

- A few hundred images is small. Expect plausible-looking but limited-diversity samples; the model can memorize/echo training images. Inspect for near-duplicates before claiming "novel synthesis."
- **Clinical use:** synthetic dermatology images can misrepresent disease features and skin-tone distributions. Treat outputs as augmentation/illustration only, not diagnostic data, and keep DDI's licensing/consent terms in mind before redistributing generated images.
- For a stronger result with more time: caption by disease + Fitzpatrick tone for *controllable* generation, add a quick FID check against held-out images, or switch to StyleGAN2-ADA for unconditional sampling.
