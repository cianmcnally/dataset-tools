#!/usr/bin/env python3
"""Render bbox overlays on COCO images to sanity-check annotations.

Picks --n images per split and writes <out>/<split>/<file>.jpg with boxes
drawn from instances_<split>.json. Box label = category name.
"""

import argparse
import colorsys
import json
import random
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def color_for(cat_id, n_cats):
    h = (cat_id * 0.6180339887) % 1.0
    r, g, b = colorsys.hsv_to_rgb(h, 0.75, 1.0)
    return int(r * 255), int(g * 255), int(b * 255)


def font_for(size):
    for path in (
        "/System/Library/Fonts/SFNS.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/Library/Fonts/Arial.ttf",
    ):
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                pass
    return ImageFont.load_default()


def draw_split(src, out, split, n, seed):
    ann_path = src / "annotations" / f"instances_{split}.json"
    if not ann_path.exists():
        print(f"skip {split}: no {ann_path.name}")
        return
    img_dir = src / "images" / split
    out_dir = out / split
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(ann_path) as f:
        coco = json.load(f)

    cats = {c["id"]: c["name"] for c in coco["categories"]}
    n_cats = len(cats)
    anns_by_img = {}
    for a in coco["annotations"]:
        anns_by_img.setdefault(a["image_id"], []).append(a)

    rng = random.Random(seed)
    pool = list(coco["images"])
    rng.shuffle(pool)
    pick = pool[:n]

    for im in pick:
        src_img = img_dir / im["file_name"]
        if not src_img.exists():
            print(f"  missing {src_img}", file=sys.stderr)
            continue
        pil = Image.open(src_img).convert("RGB")
        draw = ImageDraw.Draw(pil)
        line_w = max(2, pil.width // 600)
        font = font_for(max(12, pil.width // 120))

        for a in anns_by_img.get(im["id"], []):
            x, y, w, h = a["bbox"]
            color = color_for(a["category_id"], n_cats)
            draw.rectangle([x, y, x + w, y + h], outline=color, width=line_w)
            label = cats.get(a["category_id"], str(a["category_id"]))
            tw, th = draw.textbbox((0, 0), label, font=font)[2:]
            ty = max(0, y - th - 2)
            draw.rectangle([x, ty, x + tw + 4, ty + th + 2], fill=color)
            draw.text((x + 2, ty), label, fill=(0, 0, 0), font=font)

        out_path = out_dir / im["file_name"]
        pil.save(out_path, "JPEG", quality=88)
        print(f"  {split}/{im['file_name']}  ({len(anns_by_img.get(im['id'], []))} boxes)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="dataset_coco_medium")
    ap.add_argument("--out", default="viz_overlay")
    ap.add_argument("--n", type=int, default=8, help="samples per split")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    src = Path(args.src).resolve()
    out = Path(args.out).resolve()
    if not src.is_dir():
        sys.exit(f"src missing: {src}")
    out.mkdir(parents=True, exist_ok=True)

    for split in ("train", "eval", "test"):
        draw_split(src, out, split, args.n, args.seed)

    print(f"done -> {out}")


if __name__ == "__main__":
    main()
