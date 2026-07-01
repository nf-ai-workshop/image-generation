# NF AI Workshop — Dermatology Image Generation

A minimal, reproducible pipeline for **synthesizing DDI-like dermatology images** by
LoRA fine-tuning Stable Diffusion v1.5. Built as a ~2-hour proof-of-concept for the
NF AI Workshop.

> **Data is not included in this repository.** The DDI (Diverse Dermatology Images)
> dataset is real patient data released under a research-use-only agreement that
> **prohibits redistribution** (see [Data & licensing](#data--licensing)). You must
> download it yourself from Stanford AIMI. This repo contains **code only**.

## What it does

1. `src/prepare_data.py` — resize/center-crop your local DDI images to 512² and build
   captions (`metadata.jsonl`), using the DDI metadata CSV for disease/skin-tone labels
   when present.
2. `src/train_lora.py` — self-contained LoRA fine-tuning of SD 1.5 (~3M trainable params,
   <10 GB VRAM, ~30 min on a 3090/4090).
3. `src/generate.py` — sample synthetic images from the trained LoRA and save a grid.

## Quick start

This project uses [uv](https://docs.astral.sh/uv/) and is **NVIDIA/CUDA-only** — the
PyTorch CUDA 12.8 (cu128) build is pinned in `pyproject.toml` (required for recent
GPUs such as RTX 40/50-series). `uv sync` provisions Python 3.11, the venv, and all
deps in one step.

```bash
# 0) get the data (see Data & licensing) into ./data/ddi
# 1) install everything (Python + deps + the cu128 torch build)
uv sync                     # add --extra bnb for bitsandbytes (VRAM saver)
uv run python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
# 2) prepare
uv run python src/prepare_data.py --src ./data/ddi --out ./ddi_prepared
# 3) train
uv run python src/train_lora.py --data ./ddi_prepared --out ./ddi_lora --steps 1500 --batch 2
# 4) generate
uv run python src/generate.py --lora ./ddi_lora --n 16 --out ./samples
```

A full timed plan and tuning notes live in [`PLAN.md`](PLAN.md).

## Sample outputs

![Synthetic DDI-like samples](assets/grid.png)

16 synthetic samples from a 1500-step LoRA run (SD 1.5, cu128 on an RTX 5090). The model
reproduces DDI-specific traits — clinical framing, purple surgical-marker annotations, and
lesions across a range of skin tones — rather than generic skin. A small curated set of
these **synthetic** outputs is committed under [`assets/`](assets/) (a downscaled
`grid.png` plus a few full-resolution samples); see the gitignore note in
[Data & licensing](#data--licensing) for how that's allowed while patient data stays out.

**Measured runtime (RTX 5090, 32 GB):** ~3 min for 1500 steps (~8 it/s), and a few seconds
to sample 16 images — well under the 3090/4090 estimate above. The first run also downloads
SD 1.5 (~4 GB), cached afterward. Captions are auto-conditioned from the DDI CSV: on the
full set this yields ~138 distinct `disease + fitzpatrick skin tone` prompts.

## Data & licensing

This project uses the **Diverse Dermatology Images (DDI)** dataset from the Stanford
Center for Artificial Intelligence in Medicine & Imaging (AIMI). Per the DDI Research
Use Agreement, the data is for **personal, non-commercial research use only**, Stanford
retains all rights, and **copies may not be redistributed**. Accordingly:

- The images are **not** committed here and are excluded via `.gitignore`.
- Download the dataset directly (registration + agreement required):
  - Stanford AIMI portal: https://aimi.stanford.edu/datasets/ddi-diverse-dermatology-images
  - Project page: https://ddi-dataset.github.io/
- Place the extracted images under `./data/ddi/` (this path is git-ignored).

The `assets/` folder holds **generated/synthetic** sample outputs and diagrams only. The
`.gitignore` blocks every raster image repo-wide (`*.png`, `*.jpg`, …) so patient data can
never be committed, then re-includes **only** `assets/*.svg` and `assets/*.png` — this is
what lets the small curated set of synthetic samples above live in `assets/`. Never place
real patient images there; every other data path (`data/`, `ddi_prepared/`, `samples/`)
stays ignored.

## Ethics note

Synthetic dermatology images can misrepresent disease features and skin-tone
distributions. Treat generated images as augmentation/illustration only — never as
diagnostic data — and inspect for memorized near-duplicates of training images before
sharing.

## Citation

> Daneshjou R, et al. *Disparities in dermatology AI performance on a diverse, curated
> clinical image set.* Science Advances, 2022.
