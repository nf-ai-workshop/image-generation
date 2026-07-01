"""
prepare_data.py
Build a clean 512x512 training set + captions from the DDI image folder.

Output layout (HuggingFace "imagefolder" format):
    <out_dir>/
        metadata.jsonl   # one line per image: {"file_name": "...", "text": "..."}
        img_0000.png
        img_0001.png
        ...

Usage:
    python prepare_data.py \
        --src "C:/Users/syao1/OneDrive - University of Illinois - Urbana/Desktop/Research/nf_ai_workshop/ddidiversedermatologyimages" \
        --out ./ddi_prepared \
        --size 512
"""
import argparse, json, os, glob
from pathlib import Path
import pandas as pd
from PIL import Image, ImageOps

IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")


def find_images(src):
    files = []
    for ext in IMG_EXTS:
        files += glob.glob(os.path.join(src, "**", f"*{ext}"), recursive=True)
        files += glob.glob(os.path.join(src, "**", f"*{ext.upper()}"), recursive=True)
    return sorted(set(files))


def load_metadata(src):
    """If a DDI metadata CSV is present, map filename -> (disease, skin tone)."""
    csv = None
    for cand in glob.glob(os.path.join(src, "**", "*.csv"), recursive=True):
        if "metadata" in os.path.basename(cand).lower() or "ddi" in os.path.basename(cand).lower():
            csv = cand
            break
    if not csv:
        return {}
    try:
        df = pd.read_csv(csv)
    except Exception:
        return {}
    cols = {c.lower(): c for c in df.columns}

    def pick(keywords):
        # Search keyword-by-keyword in priority order, skipping pandas' unnamed
        # index columns ("Unnamed: 0") — otherwise the "name" token matches the
        # index instead of the real filename column (e.g. DDI's "DDI_file").
        for kw in keywords:
            for lc, orig in cols.items():
                if "unnamed" in lc:
                    continue
                if kw in lc:
                    return orig
        return None

    fcol = pick(["file", "image", "name"])
    dcol = pick(["disease", "diagn", "label"])
    scol = pick(["skin", "tone", "fitz"])
    if not fcol:
        return {}
    out = {}
    for _, row in df.iterrows():
        key = str(row[fcol]).strip()
        disease = str(row[dcol]).strip() if dcol and pd.notna(row[dcol]) else ""
        tone = str(row[scol]).strip() if scol and pd.notna(row[scol]) else ""
        out[key] = (disease, tone)
        out[Path(key).stem] = (disease, tone)  # also index by stem
    return out


def make_caption(meta_entry):
    base = "a clinical dermatology photograph of a skin lesion"
    if not meta_entry:
        return base
    disease, tone = meta_entry
    parts = []
    if disease and disease.lower() not in ("nan", ""):
        parts.append(disease.lower())
    cap = "a clinical dermatology photograph of " + (parts[0] if parts else "a skin lesion")
    if tone and tone.lower() not in ("nan", ""):
        cap += f", fitzpatrick skin tone {tone}"
    return cap


def process(img_path, size):
    im = Image.open(img_path).convert("RGB")
    im = ImageOps.exif_transpose(im)
    # Resize shortest side to `size`, then center-crop to size x size.
    w, h = im.size
    scale = size / min(w, h)
    im = im.resize((round(w * scale), round(h * scale)), Image.LANCZOS)
    w, h = im.size
    left, top = (w - size) // 2, (h - size) // 2
    return im.crop((left, top, left + size, top + size))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="DDI image folder")
    ap.add_argument("--out", default="./ddi_prepared")
    ap.add_argument("--size", type=int, default=512)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    meta = load_metadata(args.src)
    files = find_images(args.src)
    if not files:
        raise SystemExit(f"No images found under {args.src}")
    print(f"Found {len(files)} images. Metadata rows: {len(meta)}")

    records = []
    for i, f in enumerate(files):
        try:
            im = process(f, args.size)
        except Exception as e:
            print(f"  skip {f}: {e}")
            continue
        name = f"img_{i:04d}.png"
        im.save(os.path.join(args.out, name))
        key = os.path.basename(f)
        entry = meta.get(key) or meta.get(Path(key).stem)
        records.append({"file_name": name, "text": make_caption(entry)})

    with open(os.path.join(args.out, "metadata.jsonl"), "w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r) + "\n")
    print(f"Wrote {len(records)} images + captions to {args.out}")


if __name__ == "__main__":
    main()
