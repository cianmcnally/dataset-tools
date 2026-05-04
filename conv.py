#!/usr/bin/env python3
"""Build a resized COCO dataset directly from training_out/*.json + *.png.

Input layout:
    training_out/
        sample_001.json
        sample_001.png
        sample_002.json
        sample_002.png
        ...

Output layout:
    <out>/
        annotations/
            instances_train.json
            instances_eval.json
            instances_test.json
        images/
            train/*.jpg
            eval/*.jpg
            test/*.jpg
        viz_overlay/
            train/*.jpg
            eval/*.jpg
            test/*.jpg

What this does in one pass:
1. Finds paired .json/.png files.
2. Splits stems into train/eval/test.
3. Reads source boxes in screen points.
4. Scales boxes from screen points -> native pixels using --point-width.
5. Resizes image to --max-side.
6. Scales boxes again to match resized image.
7. Saves final images as JPEG or PNG.
8. Writes COCO JSON for each split.
9. Renders overlay images from the final COCO JSON and final resized images.

Example:
    python conv.py \
        --src training_out \
        --out dataset_coco_r448_q94 \
        --max-side 448 \
        --quality 94 \
        --viz-n all \
        --clean

 python conv.py \
        --src training_out \
        --out dataset_coco_r896_q94_3 \
        --max-side 896 \
        --quality 94 \
        --viz-n all \
        --clean
        
For RF-DETR sweeps you probably want something like:
    python conv.py --max-side 224 --quality 94 --out dataset_coco_r224
    python make_coco_resized_with_overlays.py --max-side 448 --quality 94 --out dataset_coco_r448
"""

from __future__ import annotations

import argparse
import colorsys
import json
import random
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from PIL import Image, ImageDraw, ImageFont

SPLITS = ("train", "eval", "test")
DEFAULT_POINT_W = 3008


@dataclass(frozen=True)
class BuildStats:
    images: int = 0
    annotations: int = 0
    skipped_pairs: int = 0
    skipped_boxes: int = 0
    input_bytes: int = 0
    output_bytes: int = 0


def parse_ratios(raw: str) -> Tuple[float, float, float]:
    try:
        ratios = tuple(float(x.strip()) for x in raw.split(","))
    except ValueError:
        raise SystemExit("--ratios must look like 0.8,0.1,0.1")

    if len(ratios) != 3:
        raise SystemExit("--ratios must contain exactly three values: train,eval,test")
    if abs(sum(ratios) - 1.0) > 1e-6:
        raise SystemExit(f"--ratios must sum to 1.0, got {sum(ratios):.6f}")
    if any(r < 0 for r in ratios):
        raise SystemExit("--ratios cannot contain negative values")
    return ratios  # type: ignore[return-value]


def clean_output_dirs(out: Path) -> None:
    for child in ("annotations", "images", "viz_overlay"):
        path = out / child
        if path.exists():
            shutil.rmtree(path)


def find_paired_stems(src: Path) -> List[str]:
    stems = sorted({p.stem for p in src.glob("*.json") if (src / f"{p.stem}.png").exists()})
    return stems


def split_files(stems: Iterable[str], ratios: Tuple[float, float, float], seed: int) -> Dict[str, List[str]]:
    rng = random.Random(seed)
    shuffled = sorted(stems)
    rng.shuffle(shuffled)

    n = len(shuffled)
    n_train = int(n * ratios[0])
    n_eval = int(n * ratios[1])

    return {
        "train": shuffled[:n_train],
        "eval": shuffled[n_train:n_train + n_eval],
        "test": shuffled[n_train + n_eval:],
    }


def load_json(path: Path) -> Dict[str, Any]:
    with path.open("r") as f:
        return json.load(f)


def save_json(path: Path, data: Dict[str, Any], pretty: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        if pretty:
            json.dump(data, f, indent=2)
        else:
            json.dump(data, f)


def collect_categories(src: Path, stems: Iterable[str]) -> Dict[str, int]:
    kinds = set()
    for stem in stems:
        json_path = src / f"{stem}.json"
        try:
            data = load_json(json_path)
        except Exception as e:
            print(f"warning: failed to read {json_path}: {e}", file=sys.stderr)
            continue
        for box in data.get("boxes", []):
            kinds.add(box.get("kind") or "unknown")

    if not kinds:
        raise SystemExit("no box categories found in source JSON files")

    return {name: idx for idx, name in enumerate(sorted(kinds), start=1)}


def resize_image(pil: Image.Image, max_side: int) -> Tuple[Image.Image, float]:
    w0, h0 = pil.size
    longest = max(w0, h0)

    if max_side <= 0:
        raise ValueError("max_side must be > 0")

    if longest > max_side:
        resize_scale = max_side / longest
        w1 = max(1, round(w0 * resize_scale))
        h1 = max(1, round(h0 * resize_scale))
        return pil.resize((w1, h1), Image.Resampling.LANCZOS), resize_scale

    return pil, 1.0


def clip_bbox_xywh(x: float, y: float, w: float, h: float, img_w: int, img_h: int) -> Optional[Tuple[float, float, float, float]]:
    x0 = max(0.0, x)
    y0 = max(0.0, y)
    x1 = min(float(img_w), x + w)
    y1 = min(float(img_h), y + h)

    cw = x1 - x0
    ch = y1 - y0
    if cw <= 1.0 or ch <= 1.0:
        return None
    return x0, y0, cw, ch


def output_image_name(stem: str, image_format: str) -> str:
    ext = "jpg" if image_format.lower() in {"jpg", "jpeg"} else "png"
    return f"{stem}.{ext}"


def save_final_image(pil: Image.Image, out_path: Path, image_format: str, quality: int) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fmt = image_format.lower()
    if fmt in {"jpg", "jpeg"}:
        pil.convert("RGB").save(
            out_path,
            "JPEG",
            quality=quality,
            optimize=True,
            progressive=True,
        )
    elif fmt == "png":
        pil.save(out_path, "PNG", optimize=True)
    else:
        raise ValueError(f"unsupported --format {image_format!r}; use jpg or png")


def build_split(
    *,
    src: Path,
    out: Path,
    split_name: str,
    stems: List[str],
    cat_index: Dict[str, int],
    point_width: int,
    max_side: int,
    image_format: str,
    quality: int,
    start_image_id: int,
    start_ann_id: int,
) -> Tuple[Dict[str, Any], BuildStats, int, int]:
    images: List[Dict[str, Any]] = []
    annotations: List[Dict[str, Any]] = []

    img_id = start_image_id
    ann_id = start_ann_id
    skipped_pairs = 0
    skipped_boxes = 0
    input_bytes = 0
    output_bytes = 0

    img_out_dir = out / "images" / split_name
    img_out_dir.mkdir(parents=True, exist_ok=True)

    for stem in stems:
        json_path = src / f"{stem}.json"
        png_path = src / f"{stem}.png"

        if not json_path.exists() or not png_path.exists():
            skipped_pairs += 1
            continue

        try:
            data = load_json(json_path)
        except Exception as e:
            print(f"warning: skip {stem}; bad json: {e}", file=sys.stderr)
            skipped_pairs += 1
            continue

        try:
            with Image.open(png_path) as src_img:
                src_img = src_img.convert("RGB")
                native_w, native_h = src_img.size

                # Source JSON boxes are in screen points. Source PNG is native pixels.
                point_to_native = native_w / float(point_width)

                resized_img, resize_scale = resize_image(src_img, max_side=max_side)
                final_w, final_h = resized_img.size

                out_name = output_image_name(stem, image_format)
                out_path = img_out_dir / out_name
                save_final_image(resized_img, out_path, image_format, quality)
        except Exception as e:
            print(f"warning: skip {stem}; bad image: {e}", file=sys.stderr)
            skipped_pairs += 1
            continue

        input_bytes += png_path.stat().st_size
        output_bytes += out_path.stat().st_size

        img_id += 1
        images.append({
            "id": img_id,
            "file_name": out_name,
            "width": final_w,
            "height": final_h,
        })

        for box in data.get("boxes", []):
            kind = box.get("kind") or "unknown"
            if kind not in cat_index:
                # Should not happen because we do a global category pass, but keep it safe.
                cat_index[kind] = len(cat_index) + 1

            try:
                x_native = float(box["x"]) * point_to_native
                y_native = float(box["y"]) * point_to_native
                w_native = float(box["w"]) * point_to_native
                h_native = float(box["h"]) * point_to_native
            except (KeyError, TypeError, ValueError):
                skipped_boxes += 1
                continue

            clipped = clip_bbox_xywh(x_native, y_native, w_native, h_native, native_w, native_h)
            if clipped is None:
                skipped_boxes += 1
                continue

            x0, y0, cw, ch = clipped

            # Now scale the clipped native-pixel box into final resized-image pixels.
            x = x0 * resize_scale
            y = y0 * resize_scale
            w = cw * resize_scale
            h = ch * resize_scale

            # Clip one more time after rounding/resize, just to be defensive.
            final_clipped = clip_bbox_xywh(x, y, w, h, final_w, final_h)
            if final_clipped is None:
                skipped_boxes += 1
                continue

            x, y, w, h = final_clipped
            ann_id += 1
            annotations.append({
                "id": ann_id,
                "image_id": img_id,
                "category_id": cat_index[kind],
                "bbox": [round(x, 2), round(y, 2), round(w, 2), round(h, 2)],
                "area": round(w * h, 2),
                "iscrowd": 0,
                "segmentation": [],
            })

    categories = [
        {"id": cid, "name": name, "supercategory": "ax_box"}
        for name, cid in sorted(cat_index.items(), key=lambda kv: kv[1])
    ]

    coco = {
        "info": {
            "description": "axscan AX boxes resized COCO dataset",
            "split": split_name,
            "source_point_width": point_width,
            "resized_max_side": max_side,
            "image_format": image_format,
            "jpeg_quality": quality if image_format.lower() in {"jpg", "jpeg"} else None,
        },
        "licenses": [],
        "images": images,
        "annotations": annotations,
        "categories": categories,
    }

    stats = BuildStats(
        images=len(images),
        annotations=len(annotations),
        skipped_pairs=skipped_pairs,
        skipped_boxes=skipped_boxes,
        input_bytes=input_bytes,
        output_bytes=output_bytes,
    )
    return coco, stats, img_id, ann_id


def color_for(cat_id: int) -> Tuple[int, int, int]:
    h = (cat_id * 0.6180339887) % 1.0
    r, g, b = colorsys.hsv_to_rgb(h, 0.75, 1.0)
    return int(r * 255), int(g * 255), int(b * 255)


def font_for(size: int) -> ImageFont.ImageFont:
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


def text_size(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont) -> Tuple[int, int]:
    bbox = draw.textbbox((0, 0), text, font=font)
    return bbox[2] - bbox[0], bbox[3] - bbox[1]


def parse_viz_n(raw: str) -> Optional[int]:
    raw = str(raw).strip().lower()
    if raw in {"none", "off", "false", "0"}:
        return 0
    if raw in {"all", "-1"}:
        return None
    try:
        n = int(raw)
    except ValueError:
        raise SystemExit("--viz-n must be an integer, all, or none")
    if n < 0:
        return None
    return n


def render_overlays_for_split(
    *,
    dataset: Path,
    split_name: str,
    viz_n: Optional[int],
    seed: int,
    quality: int = 88,
) -> int:
    ann_path = dataset / "annotations" / f"instances_{split_name}.json"
    img_dir = dataset / "images" / split_name
    out_dir = dataset / "viz_overlay" / split_name

    if not ann_path.exists():
        print(f"skip overlay {split_name}: no {ann_path.name}")
        return 0

    coco = load_json(ann_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    cats = {c["id"]: c["name"] for c in coco.get("categories", [])}

    anns_by_img: Dict[int, List[Dict[str, Any]]] = {}
    for ann in coco.get("annotations", []):
        anns_by_img.setdefault(ann["image_id"], []).append(ann)

    pool = list(coco.get("images", []))
    rng = random.Random(seed)
    rng.shuffle(pool)
    pick = pool if viz_n is None else pool[:viz_n]

    rendered = 0
    for im in pick:
        src_img = img_dir / im["file_name"]
        if not src_img.exists():
            print(f"  missing overlay source {src_img}", file=sys.stderr)
            continue

        with Image.open(src_img) as pil:
            pil = pil.convert("RGB")

        draw = ImageDraw.Draw(pil)
        line_w = max(2, pil.width // 600)
        font = font_for(max(12, pil.width // 120))

        for ann in anns_by_img.get(im["id"], []):
            x, y, w, h = ann["bbox"]
            cat_id = ann["category_id"]
            color = color_for(cat_id)
            draw.rectangle([x, y, x + w, y + h], outline=color, width=line_w)

            label = cats.get(cat_id, str(cat_id))
            tw, th = text_size(draw, label, font)
            ty = max(0, y - th - 4)
            draw.rectangle([x, ty, x + tw + 6, ty + th + 4], fill=color)
            draw.text((x + 3, ty + 1), label, fill=(0, 0, 0), font=font)

        out_path = out_dir / f"{Path(im['file_name']).stem}_overlay.jpg"
        pil.save(out_path, "JPEG", quality=quality, optimize=True)
        rendered += 1

    return rendered


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="training_out", help="source folder containing paired .json/.png files")
    ap.add_argument("--out", default="dataset_coco_resized", help="output COCO dataset folder")
    ap.add_argument("--ratios", default="0.8,0.1,0.1", help="train,eval,test fractions")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--point-width", type=int, default=DEFAULT_POINT_W, help="screen point width used during capture")
    ap.add_argument("--max-side", type=int, default=3008, help="final image longest side in px")
    ap.add_argument("--format", choices=("jpg", "png"), default="jpg", help="final dataset image format")
    ap.add_argument("--quality", type=int, default=94, help="JPEG quality 1-95; ignored for PNG")
    ap.add_argument("--viz-n", default="8", help="overlay images per split: integer, all, or none")
    ap.add_argument("--pretty-json", action="store_true", help="write indented JSON")
    ap.add_argument("--clean", action="store_true", help="delete existing annotations/images/viz_overlay inside --out first")
    args = ap.parse_args()

    src = Path(args.src).resolve()
    out = Path(args.out).resolve()

    if not src.is_dir():
        raise SystemExit(f"src dir missing: {src}")
    if args.point_width <= 0:
        raise SystemExit("--point-width must be > 0")
    if args.max_side <= 0:
        raise SystemExit("--max-side must be > 0")
    if not (1 <= args.quality <= 95):
        raise SystemExit("--quality must be between 1 and 95")

    ratios = parse_ratios(args.ratios)
    viz_n = parse_viz_n(args.viz_n)

    if args.clean:
        clean_output_dirs(out)

    (out / "annotations").mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        (out / "images" / split).mkdir(parents=True, exist_ok=True)

    stems = find_paired_stems(src)
    if not stems:
        raise SystemExit(f"no paired .json/.png files found in {src}")

    cat_index = collect_categories(src, stems)
    splits = split_files(stems, ratios, args.seed)

    print(f"source: {src}")
    print(f"output: {out}")
    print(f"found {len(stems)} paired samples")
    print(f"categories: {', '.join(cat_index.keys())}")
    print(f"max-side={args.max_side} format={args.format} quality={args.quality} point-width={args.point_width}")

    next_img_id = 0
    next_ann_id = 0
    total_out_bytes = 0

    for split_name in SPLITS:
        coco, stats, next_img_id, next_ann_id = build_split(
            src=src,
            out=out,
            split_name=split_name,
            stems=splits[split_name],
            cat_index=cat_index,
            point_width=args.point_width,
            max_side=args.max_side,
            image_format=args.format,
            quality=args.quality,
            start_image_id=next_img_id,
            start_ann_id=next_ann_id,
        )

        ann_path = out / "annotations" / f"instances_{split_name}.json"
        save_json(ann_path, coco, pretty=args.pretty_json)
        total_out_bytes += stats.output_bytes

        print(
            f"{split_name}: {stats.images} imgs, {stats.annotations} anns, "
            f"skipped_pairs={stats.skipped_pairs}, skipped_boxes={stats.skipped_boxes}, "
            f"{stats.input_bytes / 1e6:.1f}MB -> {stats.output_bytes / 1e6:.1f}MB, "
            f"json={ann_path.relative_to(out)}"
        )

    if viz_n != 0:
        print("rendering overlays from final COCO JSON + final resized images...")
        for split_name in SPLITS:
            rendered = render_overlays_for_split(
                dataset=out,
                split_name=split_name,
                viz_n=viz_n,
                seed=args.seed,
            )
            print(f"overlay {split_name}: {rendered} images")
    else:
        print("overlays disabled")

    print(f"done: {out}")
    print(f"total final image size: {total_out_bytes / 1e9:.3f} GB")


if __name__ == "__main__":
    main()
