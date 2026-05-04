#!/usr/bin/env python3
"""Build ONE merged COCO dataset from training_out.

Two image variants per sample, both in same split folder:
  - "{stem}_window.jpg": full-frame INVERTED image with thick RED border
    drawn inside the frame. Annotations: focused_window, unfocused_window,
    cursor.
  - "{stem}_inside.jpg":  CROPPED to focused_window bbox, no invert, no
    border. Annotations: inside-window kinds + cursor (clipped to crop).

Stems are split evenly (default 1/3 each) across train/eval/test; both
variants of a stem go to the same split.

Output layout:
    <out>/
        annotations/instances_{train,eval,test}.json
        images/{train,eval,test}/*.jpg
        viz_overlay/{train,eval,test}/*.jpg

Example:
    python conv_split.py \\
        --src training_out \\
        --out dataset_merged_r896_q94 \\
        --max-side 896 \\
        --quality 94 \\
        --viz-n all \\
        --clean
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

from PIL import Image, ImageDraw, ImageFont, ImageOps

SPLITS = ("train", "eval", "test")
WINDOW_KINDS = ("focused_window", "unfocused_window")
WINDOWS_CAT_INDEX = {"focused_window": 1, "unfocused_window": 2, "cursor": 3}
MIN_INSIDE_OVERLAP_FRAC = 0.5  # keep box if >=50% of its area lies inside crop
WINDOW_BORDER_COLOR = (255, 0, 0)

# Cursor box geometry (locked from cursor_preview.py tuning):
#   scale_w=1.4, scale_h=1.0, center=hotspot, pad_px=0
CURSOR_SCALE_W = 1.4
CURSOR_SCALE_H = 1.0


def cursor_native_box(cursor: Dict[str, Any]) -> Optional[Tuple[float, float, float, float]]:
    """Return cursor bbox in native pixels using locked tuning (hotspot-centered)."""
    try:
        x = float(cursor["x"])
        y = float(cursor["y"])
        w = float(cursor["w"])
        h = float(cursor["h"])
    except (KeyError, TypeError, ValueError):
        return None
    new_w = w * CURSOR_SCALE_W
    new_h = h * CURSOR_SCALE_H
    left = x - new_w / 2.0
    top = y - new_h / 2.0
    return left, top, new_w, new_h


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


def clean_dataset_dir(root: Path) -> None:
    for child in ("annotations", "images", "viz_overlay"):
        path = root / child
        if path.exists():
            shutil.rmtree(path)


def find_paired_stems(src: Path) -> List[str]:
    return sorted({p.stem for p in src.glob("*.json") if (src / f"{p.stem}.png").exists()})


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


def collect_inside_categories(src: Path, stems: Iterable[str]) -> Dict[str, int]:
    kinds = set()
    for stem in stems:
        try:
            data = load_json(src / f"{stem}.json")
        except Exception as e:
            print(f"warning: failed to read {stem}.json: {e}", file=sys.stderr)
            continue
        for box in data.get("boxes", []):
            kind = box.get("kind") or "unknown"
            if kind in WINDOW_KINDS:
                continue
            kinds.add(kind)
    if not kinds:
        raise SystemExit("no inside-window box categories found")
    return {name: idx for idx, name in enumerate(sorted(kinds), start=1)}


def resize_image(pil: Image.Image, max_side: int) -> Tuple[Image.Image, float]:
    w0, h0 = pil.size
    longest = max(w0, h0)
    if max_side <= 0:
        raise ValueError("max_side must be > 0")
    if longest > max_side:
        s = max_side / longest
        w1 = max(1, round(w0 * s))
        h1 = max(1, round(h0 * s))
        return pil.resize((w1, h1), Image.Resampling.LANCZOS), s
    return pil, 1.0


def clip_bbox_xywh(x: float, y: float, w: float, h: float, img_w: float, img_h: float) -> Optional[Tuple[float, float, float, float]]:
    x0 = max(0.0, x)
    y0 = max(0.0, y)
    x1 = min(float(img_w), x + w)
    y1 = min(float(img_h), y + h)
    cw = x1 - x0
    ch = y1 - y0
    if cw <= 1.0 or ch <= 1.0:
        return None
    return x0, y0, cw, ch


def output_image_name(stem: str, image_format: str, suffix: str = "") -> str:
    ext = "jpg" if image_format.lower() in {"jpg", "jpeg"} else "png"
    return f"{stem}{suffix}.{ext}"


def pad_window_to_square(pil: Image.Image) -> Tuple[Image.Image, int]:
    """Pad top + bottom with solid red bars until image is square.

    Returns (padded_image, top_pad_px). Bboxes in original image coords must
    be shifted down by top_pad_px (and clipped against the new height).
    Only handles landscape input (w > h); otherwise returns image unchanged.
    """
    w, h = pil.size
    if w <= h:
        return pil, 0
    pad = w - h
    top = pad // 2
    new = Image.new("RGB", (w, w), WINDOW_BORDER_COLOR)
    new.paste(pil, (0, top))
    return new, top


def save_final_image(pil: Image.Image, out_path: Path, image_format: str, quality: int) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fmt = image_format.lower()
    if fmt in {"jpg", "jpeg"}:
        pil.convert("RGB").save(out_path, "JPEG", quality=quality, optimize=True, progressive=True)
    elif fmt == "png":
        pil.save(out_path, "PNG", optimize=True)
    else:
        raise ValueError(f"unsupported --format {image_format!r}")


def native_box(box: Dict[str, Any]) -> Optional[Tuple[float, float, float, float]]:
    try:
        return (
            float(box["x"]),
            float(box["y"]),
            float(box["w"]),
            float(box["h"]),
        )
    except (KeyError, TypeError, ValueError):
        return None


def find_focused_native(data: Dict[str, Any], native_w: int, native_h: int) -> Optional[Tuple[float, float, float, float]]:
    """Prefer top-level focused_window field if present, else first focused_window box."""
    fw = data.get("focused_window")
    if isinstance(fw, dict):
        nb = native_box(fw)
        if nb is not None:
            clipped = clip_bbox_xywh(*nb, native_w, native_h)
            if clipped is not None:
                return clipped

    for box in data.get("boxes", []):
        if box.get("kind") == "focused_window":
            nb = native_box(box)
            if nb is None:
                continue
            clipped = clip_bbox_xywh(*nb, native_w, native_h)
            if clipped is not None:
                return clipped
    return None


def build_windows_split(
    *,
    src: Path,
    out_root: Path,
    split_name: str,
    stems: List[str],
    cat_index: Dict[str, int],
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

    img_out_dir = out_root / "images" / split_name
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

                inverted = ImageOps.invert(src_img)
                resized_img, resize_scale = resize_image(inverted, max_side=max_side)
                if resized_img.mode != "RGB":
                    resized_img = resized_img.convert("RGB")
                # pad top + bottom with red to square it; flags this as the inverted
                # full-frame variant (visually distinct from inside crops).
                resized_img, top_pad = pad_window_to_square(resized_img)
                final_w, final_h = resized_img.size

                out_name = output_image_name(stem, image_format, suffix="_window")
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
            kind = box.get("kind")
            if kind not in WINDOW_KINDS:
                continue
            if kind not in cat_index:
                continue
            nb = native_box(box)
            if nb is None:
                skipped_boxes += 1
                continue
            clipped = clip_bbox_xywh(*nb, native_w, native_h)
            if clipped is None:
                skipped_boxes += 1
                continue
            x0, y0, cw, ch = clipped
            x = x0 * resize_scale
            y = y0 * resize_scale + top_pad
            w = cw * resize_scale
            h = ch * resize_scale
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

        cursor = data.get("cursor")
        if isinstance(cursor, dict) and "cursor" in cat_index:
            cb = cursor_native_box(cursor)
            if cb is not None:
                clipped = clip_bbox_xywh(*cb, native_w, native_h)
                if clipped is not None:
                    cx0, cy0, cw, ch = clipped
                    x = cx0 * resize_scale
                    y = cy0 * resize_scale + top_pad
                    w = cw * resize_scale
                    h = ch * resize_scale
                    final_clipped = clip_bbox_xywh(x, y, w, h, final_w, final_h)
                    if final_clipped is not None:
                        x, y, w, h = final_clipped
                        ann_id += 1
                        annotations.append({
                            "id": ann_id,
                            "image_id": img_id,
                            "category_id": cat_index["cursor"],
                            "bbox": [round(x, 2), round(y, 2), round(w, 2), round(h, 2)],
                            "area": round(w * h, 2),
                            "iscrowd": 0,
                            "segmentation": [],
                        })
                    else:
                        skipped_boxes += 1
                else:
                    skipped_boxes += 1

    categories = [
        {"id": cid, "name": name, "supercategory": "window" if name in cat_index and name in WINDOWS_CAT_INDEX else "ax_box"}
        for name, cid in sorted(cat_index.items(), key=lambda kv: kv[1])
    ]
    coco = {
        "info": {
            "description": "axscan windows (inverted full frame, red border)",
            "split": split_name,
            "stage": "windows",
            "resized_max_side": max_side,
            "image_format": image_format,
            "jpeg_quality": quality if image_format.lower() in {"jpg", "jpeg"} else None,
            "color_inverted": True,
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


def build_inside_split(
    *,
    src: Path,
    out_root: Path,
    split_name: str,
    stems: List[str],
    cat_index: Dict[str, int],
    max_side: int,
    image_format: str,
    quality: int,
    start_image_id: int,
    start_ann_id: int,
    overlap_frac: float,
) -> Tuple[Dict[str, Any], BuildStats, int, int]:
    images: List[Dict[str, Any]] = []
    annotations: List[Dict[str, Any]] = []
    img_id = start_image_id
    ann_id = start_ann_id
    skipped_pairs = 0
    skipped_boxes = 0
    input_bytes = 0
    output_bytes = 0

    img_out_dir = out_root / "images" / split_name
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

                fw = find_focused_native(data, native_w, native_h)
                if fw is None:
                    skipped_pairs += 1
                    continue
                fx, fy, fw_w, fw_h = fw

                # crop in native px (integer pixel box)
                left = int(round(fx))
                top = int(round(fy))
                right = int(round(fx + fw_w))
                bottom = int(round(fy + fw_h))
                left = max(0, left)
                top = max(0, top)
                right = min(native_w, right)
                bottom = min(native_h, bottom)
                if right - left <= 1 or bottom - top <= 1:
                    skipped_pairs += 1
                    continue

                cropped = src_img.crop((left, top, right, bottom))
                resized_img, resize_scale = resize_image(cropped, max_side=max_side)
                final_w, final_h = resized_img.size

                out_name = output_image_name(stem, image_format, suffix="_inside")
                out_path = img_out_dir / out_name
                save_final_image(resized_img, out_path, image_format, quality)
        except Exception as e:
            print(f"warning: skip {stem}; bad image: {e}", file=sys.stderr)
            skipped_pairs += 1
            continue

        input_bytes += png_path.stat().st_size
        output_bytes += out_path.stat().st_size

        crop_w = float(right - left)
        crop_h = float(bottom - top)

        img_id += 1
        images.append({
            "id": img_id,
            "file_name": out_name,
            "width": final_w,
            "height": final_h,
        })

        for box in data.get("boxes", []):
            kind = box.get("kind") or "unknown"
            if kind in WINDOW_KINDS:
                continue
            if kind not in cat_index:
                cat_index[kind] = len(cat_index) + 1

            nb = native_box(box)
            if nb is None:
                skipped_boxes += 1
                continue
            bx, by, bw, bh = nb
            orig_area = max(0.0, bw) * max(0.0, bh)
            if orig_area <= 1.0:
                skipped_boxes += 1
                continue

            # intersect with crop in native coords
            ix0 = max(bx, float(left))
            iy0 = max(by, float(top))
            ix1 = min(bx + bw, float(right))
            iy1 = min(by + bh, float(bottom))
            iw = ix1 - ix0
            ih = iy1 - iy0
            if iw <= 1.0 or ih <= 1.0:
                skipped_boxes += 1
                continue

            inter_area = iw * ih
            if inter_area / orig_area < overlap_frac:
                skipped_boxes += 1
                continue

            # to crop space, then to resized space
            cx = (ix0 - left) * resize_scale
            cy = (iy0 - top) * resize_scale
            cw_b = iw * resize_scale
            ch_b = ih * resize_scale

            final_clipped = clip_bbox_xywh(cx, cy, cw_b, ch_b, final_w, final_h)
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

        cursor = data.get("cursor")
        if isinstance(cursor, dict):
            cb = cursor_native_box(cursor)
            if cb is not None:
                bx, by, bw, bh = cb
                orig_area = max(0.0, bw) * max(0.0, bh)
                if orig_area > 1.0:
                    ix0 = max(bx, float(left))
                    iy0 = max(by, float(top))
                    ix1 = min(bx + bw, float(right))
                    iy1 = min(by + bh, float(bottom))
                    iw = ix1 - ix0
                    ih = iy1 - iy0
                    if iw > 1.0 and ih > 1.0 and (iw * ih) / orig_area >= overlap_frac:
                        cx = (ix0 - left) * resize_scale
                        cy = (iy0 - top) * resize_scale
                        cw_b = iw * resize_scale
                        ch_b = ih * resize_scale
                        final_clipped = clip_bbox_xywh(cx, cy, cw_b, ch_b, final_w, final_h)
                        if final_clipped is not None:
                            x, y, w, h = final_clipped
                            ann_id += 1
                            annotations.append({
                                "id": ann_id,
                                "image_id": img_id,
                                "category_id": cat_index["cursor"],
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
            "description": "axscan inside-focused-window crops",
            "split": split_name,
            "stage": "inside",
            "resized_max_side": max_side,
            "image_format": image_format,
            "jpeg_quality": quality if image_format.lower() in {"jpg", "jpeg"} else None,
            "color_inverted": False,
            "min_overlap_frac": overlap_frac,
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


def merge_coco(dst: Dict[str, Any], src_part: Dict[str, Any]) -> None:
    dst["images"].extend(src_part["images"])
    dst["annotations"].extend(src_part["annotations"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="training_out")
    ap.add_argument("--out", default="dataset_merged", help="single output dataset root")
    ap.add_argument("--ratios", default="0.34,0.33,0.33",
                    help="train,eval,test fractions (default: even 1/3 each)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-side", type=int, default=896)
    ap.add_argument("--format", choices=("jpg", "png"), default="jpg")
    ap.add_argument("--quality", type=int, default=94)
    ap.add_argument("--viz-n", default="8")
    ap.add_argument("--pretty-json", action="store_true")
    ap.add_argument("--clean", action="store_true")
    ap.add_argument("--overlap-frac", type=float, default=MIN_INSIDE_OVERLAP_FRAC,
                    help="min fraction of original box area that must lie inside focused window crop")
    args = ap.parse_args()

    src = Path(args.src).resolve()
    out_root = Path(args.out).resolve()
    if not src.is_dir():
        raise SystemExit(f"src dir missing: {src}")
    if args.max_side <= 0:
        raise SystemExit("--max-side must be > 0")
    if not (1 <= args.quality <= 95):
        raise SystemExit("--quality must be between 1 and 95")
    if not (0.0 < args.overlap_frac <= 1.0):
        raise SystemExit("--overlap-frac must be in (0, 1]")

    ratios = parse_ratios(args.ratios)
    viz_n = parse_viz_n(args.viz_n)

    if args.clean:
        clean_dataset_dir(out_root)

    (out_root / "annotations").mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        (out_root / "images" / split).mkdir(parents=True, exist_ok=True)

    stems = find_paired_stems(src)
    if not stems:
        raise SystemExit(f"no paired .json/.png files found in {src}")
    splits = split_files(stems, ratios, args.seed)

    # Unified category index: window kinds first (stable IDs), then inside kinds.
    cat_index: Dict[str, int] = dict(WINDOWS_CAT_INDEX)
    for name in sorted(collect_inside_categories(src, stems)):
        if name not in cat_index:
            cat_index[name] = len(cat_index) + 1

    print(f"source: {src}")
    print(f"output root: {out_root}")
    print(f"found {len(stems)} paired samples")
    print(f"split sizes: train={len(splits['train'])} eval={len(splits['eval'])} test={len(splits['test'])}")
    print(f"max-side={args.max_side} format={args.format} quality={args.quality}")
    print(f"categories ({len(cat_index)}): {', '.join(f'{n}={i}' for n, i in cat_index.items())}")

    next_img_id = 0
    next_ann_id = 0
    total_out_bytes = 0

    for split_name in SPLITS:
        win_coco, win_stats, next_img_id, next_ann_id = build_windows_split(
            src=src,
            out_root=out_root,
            split_name=split_name,
            stems=splits[split_name],
            cat_index=cat_index,
            max_side=args.max_side,
            image_format=args.format,
            quality=args.quality,
            start_image_id=next_img_id,
            start_ann_id=next_ann_id,
        )
        ins_coco, ins_stats, next_img_id, next_ann_id = build_inside_split(
            src=src,
            out_root=out_root,
            split_name=split_name,
            stems=splits[split_name],
            cat_index=cat_index,
            max_side=args.max_side,
            image_format=args.format,
            quality=args.quality,
            start_image_id=next_img_id,
            start_ann_id=next_ann_id,
            overlap_frac=args.overlap_frac,
        )

        merged = {
            "info": {
                "description": "axscan merged (window=inverted+red border, inside=crop)",
                "split": split_name,
                "resized_max_side": args.max_side,
                "image_format": args.format,
                "jpeg_quality": args.quality if args.format.lower() in {"jpg", "jpeg"} else None,
                "min_overlap_frac": args.overlap_frac,
            },
            "licenses": [],
            "images": [],
            "annotations": [],
            "categories": [
                {"id": cid, "name": name,
                 "supercategory": "window" if name in WINDOWS_CAT_INDEX else "ax_box"}
                for name, cid in sorted(cat_index.items(), key=lambda kv: kv[1])
            ],
        }
        merge_coco(merged, win_coco)
        merge_coco(merged, ins_coco)

        ann_path = out_root / "annotations" / f"instances_{split_name}.json"
        save_json(ann_path, merged, pretty=args.pretty_json)

        total_out_bytes += win_stats.output_bytes + ins_stats.output_bytes
        print(
            f"{split_name}: window {win_stats.images} imgs/{win_stats.annotations} anns | "
            f"inside {ins_stats.images} imgs/{ins_stats.annotations} anns | "
            f"skipped_pairs(w/i)={win_stats.skipped_pairs}/{ins_stats.skipped_pairs} "
            f"skipped_boxes(w/i)={win_stats.skipped_boxes}/{ins_stats.skipped_boxes} | "
            f"{(win_stats.input_bytes + ins_stats.input_bytes) / 1e6:.1f}MB -> "
            f"{(win_stats.output_bytes + ins_stats.output_bytes) / 1e6:.1f}MB"
        )

    if viz_n != 0:
        print("rendering overlays...")
        for split_name in SPLITS:
            rendered = render_overlays_for_split(
                dataset=out_root,
                split_name=split_name,
                viz_n=viz_n,
                seed=args.seed,
            )
            print(f"overlay {split_name}: {rendered} images")

    print(f"\ndone: {out_root}")
    print(f"total final image size: {total_out_bytes / 1e9:.3f} GB")


if __name__ == "__main__":
    main()
