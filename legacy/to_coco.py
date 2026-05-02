#!/usr/bin/env python3
"""Split training_out/ into COCO-format train/eval/test datasets.

Layout produced:
    <out>/
        annotations/
            instances_train.json
            instances_eval.json
            instances_test.json
        images/
            train/*.png
            eval/*.png
            test/*.png

Box coords in source JSON are screen points (top-left origin). PNGs are at
native pixel resolution, so we scale per-image using the recorded screen
point width (default 3008, matching the capture machine). Image paths in the
COCO JSON are relative to <out>/images/<split>/.
"""

import argparse
import json
import random
import shutil
import sys
from pathlib import Path

from PIL import Image

POINT_W = 3008  # assumed screen point width used during capture


def split_files(stems, ratios, seed):
    rng = random.Random(seed)
    stems = sorted(stems)
    rng.shuffle(stems)
    n = len(stems)
    n_train = int(n * ratios[0])
    n_eval = int(n * ratios[1])
    return {
        "train": stems[:n_train],
        "eval": stems[n_train:n_train + n_eval],
        "test": stems[n_train + n_eval:],
    }


def build_coco(stems, src_dir, split_dir, split_name, cat_index):
    images, annotations = [], []
    img_id = 0
    ann_id = 0
    skipped = 0
    for stem in stems:
        json_path = src_dir / f"{stem}.json"
        png_path = src_dir / f"{stem}.png"
        if not (json_path.exists() and png_path.exists()):
            skipped += 1
            continue
        with open(json_path) as f:
            data = json.load(f)
        with Image.open(png_path) as im:
            pxW, pxH = im.size
        scale = pxW / POINT_W

        dst_png = split_dir / png_path.name
        if not dst_png.exists():
            shutil.copy2(png_path, dst_png)

        img_id += 1
        images.append({
            "id": img_id,
            "file_name": png_path.name,  # relative to images/<split>/
            "width": pxW,
            "height": pxH,
        })

        for b in data.get("boxes", []):
            kind = b.get("kind") or "unknown"
            if kind not in cat_index:
                cat_index[kind] = len(cat_index) + 1
            x = float(b["x"]) * scale
            y = float(b["y"]) * scale
            w = float(b["w"]) * scale
            h = float(b["h"]) * scale
            # Clip to image bounds
            x0 = max(0.0, x)
            y0 = max(0.0, y)
            x1 = min(float(pxW), x + w)
            y1 = min(float(pxH), y + h)
            cw = x1 - x0
            ch = y1 - y0
            if cw <= 1 or ch <= 1:
                continue
            ann_id += 1
            annotations.append({
                "id": ann_id,
                "image_id": img_id,
                "category_id": cat_index[kind],
                "bbox": [round(x0, 2), round(y0, 2), round(cw, 2), round(ch, 2)],
                "area": round(cw * ch, 2),
                "iscrowd": 0,
                "segmentation": [],
            })

    return images, annotations, skipped


def main():
    global POINT_W
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="training_out")
    ap.add_argument("--out", default="dataset_coco")
    ap.add_argument("--ratios", default="0.8,0.1,0.1",
                    help="train,eval,test fractions")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--point-width", type=int, default=POINT_W,
                    help="screen point width used during capture")
    args = ap.parse_args()
    POINT_W = args.point_width

    src = Path(args.src).resolve()
    out = Path(args.out).resolve()
    if not src.is_dir():
        sys.exit(f"src dir missing: {src}")

    ratios = [float(r) for r in args.ratios.split(",")]
    if len(ratios) != 3 or abs(sum(ratios) - 1.0) > 1e-6:
        sys.exit("--ratios must be three numbers summing to 1")

    stems = sorted({p.stem for p in src.glob("*.json")
                    if (src / f"{p.stem}.png").exists()})
    if not stems:
        sys.exit(f"no paired .json/.png in {src}")
    print(f"found {len(stems)} paired samples")

    splits = split_files(stems, ratios, args.seed)

    (out / "annotations").mkdir(parents=True, exist_ok=True)
    cat_index = {}  # kind -> id (shared across splits)

    # First pass: assign cat ids deterministically by sorting kinds globally.
    all_kinds = set()
    for stem in stems:
        with open(src / f"{stem}.json") as f:
            for b in json.load(f).get("boxes", []):
                all_kinds.add(b.get("kind") or "unknown")
    for i, k in enumerate(sorted(all_kinds), start=1):
        cat_index[k] = i

    for split_name, split_stems in splits.items():
        split_dir = out / "images" / split_name
        split_dir.mkdir(parents=True, exist_ok=True)
        images, anns, skipped = build_coco(
            split_stems, src, split_dir, split_name, cat_index
        )
        coco = {
            "info": {
                "description": "axscan AX boxes",
                "split": split_name,
            },
            "licenses": [],
            "images": images,
            "annotations": anns,
            "categories": [
                {"id": cid, "name": name, "supercategory": "ax_box"}
                for name, cid in sorted(cat_index.items(), key=lambda kv: kv[1])
            ],
        }
        ann_path = out / "annotations" / f"instances_{split_name}.json"
        with open(ann_path, "w") as f:
            json.dump(coco, f)
        print(f"{split_name}: {len(images)} imgs, {len(anns)} anns, "
              f"skipped {skipped} -> {ann_path.relative_to(out)}")

    print(f"done. dataset at {out}")


if __name__ == "__main__":
    main()
