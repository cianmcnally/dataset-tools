#!/usr/bin/env python3
"""Resize an existing COCO dataset to smaller images + JPEG, rescaling boxes.

Reads <src>/{annotations,images}/, writes <out>/{annotations,images}/.
Each image is resized so its longest side = --max-side, then saved as JPEG
at --quality. Bboxes scaled by the same factor per image.

Defaults aim for ~1GB total on ~1000 images. Tune --max-side / --quality.
"""

import argparse
import json
import sys
from pathlib import Path

from PIL import Image

SPLITS = ("train", "eval", "test")


def process_split(src, out, split, max_side, quality):
    ann_in = src / "annotations" / f"instances_{split}.json"
    ann_out = out / "annotations" / f"instances_{split}.json"
    img_in_dir = src / "images" / split
    img_out_dir = out / "images" / split
    img_out_dir.mkdir(parents=True, exist_ok=True)

    with open(ann_in) as f:
        coco = json.load(f)

    by_img = {im["id"]: im for im in coco["images"]}
    anns_by_img = {}
    for a in coco["annotations"]:
        anns_by_img.setdefault(a["image_id"], []).append(a)

    total_in_bytes = 0
    total_out_bytes = 0
    new_images = []
    new_annotations = []

    for im in coco["images"]:
        src_path = img_in_dir / im["file_name"]
        if not src_path.exists():
            print(f"  missing {src_path}", file=sys.stderr)
            continue
        with Image.open(src_path) as pil:
            pil = pil.convert("RGB")
            w0, h0 = pil.size
            longest = max(w0, h0)
            if longest > max_side:
                scale = max_side / longest
                w1 = round(w0 * scale)
                h1 = round(h0 * scale)
                pil = pil.resize((w1, h1), Image.LANCZOS)
            else:
                scale = 1.0
                w1, h1 = w0, h0
            stem = Path(im["file_name"]).stem
            out_name = f"{stem}.jpg"
            out_path = img_out_dir / out_name
            pil.save(out_path, "JPEG", quality=quality, optimize=True,
                     progressive=True)

        total_in_bytes += src_path.stat().st_size
        total_out_bytes += out_path.stat().st_size

        new_images.append({
            "id": im["id"],
            "file_name": out_name,
            "width": w1,
            "height": h1,
        })

        for a in anns_by_img.get(im["id"], []):
            x, y, w, h = a["bbox"]
            x *= scale
            y *= scale
            w *= scale
            h *= scale
            new_annotations.append({
                "id": a["id"],
                "image_id": a["image_id"],
                "category_id": a["category_id"],
                "bbox": [round(x, 2), round(y, 2), round(w, 2), round(h, 2)],
                "area": round(w * h, 2),
                "iscrowd": a.get("iscrowd", 0),
                "segmentation": a.get("segmentation", []),
            })

    coco_out = {
        "info": {**coco.get("info", {}), "resized_max_side": max_side,
                 "jpeg_quality": quality},
        "licenses": coco.get("licenses", []),
        "images": new_images,
        "annotations": new_annotations,
        "categories": coco["categories"],
    }
    ann_out.parent.mkdir(parents=True, exist_ok=True)
    with open(ann_out, "w") as f:
        json.dump(coco_out, f)

    print(f"  {split}: {len(new_images)} imgs, {len(new_annotations)} anns "
          f"| {total_in_bytes/1e6:.1f}MB -> {total_out_bytes/1e6:.1f}MB")
    return total_out_bytes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="dataset_coco")
    ap.add_argument("--out", default="dataset_coco_medium")
    ap.add_argument("--max-side", type=int, default=3008,
                    help="longest image side in px (default 3008 ~ 1GB total)")
    ap.add_argument("--quality", type=int, default=94,
                    help="JPEG quality 1-95 (default 94)")
    args = ap.parse_args()

    src = Path(args.src).resolve()
    out = Path(args.out).resolve()
    if not src.is_dir():
        sys.exit(f"src missing: {src}")

    print(f"resize {src} -> {out}  max-side={args.max_side} q={args.quality}")
    total = 0
    for split in SPLITS:
        if not (src / "annotations" / f"instances_{split}.json").exists():
            print(f"skip {split} (no annotations)")
            continue
        total += process_split(src, out, split, args.max_side, args.quality)

    print(f"total output: {total/1e9:.2f} GB at {out}")


if __name__ == "__main__":
    main()
