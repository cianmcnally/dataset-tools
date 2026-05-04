#!/usr/bin/env python3
"""Preview a cursor bounding box on one training_out sample.

JSON cursor field shape:
    { "x": <hotspot_x_screen>, "y": <hotspot_y_screen>,
      "hotspot_x": <px inside cursor image>, "hotspot_y": <px inside cursor image>,
      "w": <cursor image width px>, "h": <cursor image height px> }

Natural cursor image bbox in screen px:
    left = x - hotspot_x
    top  = y - hotspot_y
    w, h = w, h

This script lets you tweak:
    --scale-w / --scale-h : multipliers on width / height (default 1.0)
    --center {natural,hotspot} :
        natural -> keep top-left at (x-hotspot_x, y-hotspot_y), grow from there
        hotspot -> center the (possibly scaled) box on the hotspot point (x, y)
    --pad-px : extra pixels added on each side AFTER scaling

Outputs one JPG with the cursor box drawn, plus prints final bbox so you
can lock numbers in once they look right.

Example:
    python cursor_preview.py --src training_out \\
        --stem 2026-05-03_20-02-30-359 \\
        --scale-w 1.4 --scale-h 1.4 --center hotspot \\
        --out cursor_preview.jpg
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from PIL import Image, ImageDraw, ImageFont


def load_json(path: Path) -> Dict[str, Any]:
    with path.open("r") as f:
        return json.load(f)


def font_for(size: int) -> ImageFont.ImageFont:
    for path in (
        "/System/Library/Fonts/SFNS.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ):
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                pass
    return ImageFont.load_default()


def pick_stem(src: Path, requested: Optional[str], seed: int) -> str:
    if requested:
        if not (src / f"{requested}.json").exists() or not (src / f"{requested}.png").exists():
            raise SystemExit(f"requested stem missing files in {src}")
        return requested
    stems = sorted({p.stem for p in src.glob("*.json") if (src / f"{p.stem}.png").exists()})
    if not stems:
        raise SystemExit(f"no paired files in {src}")
    rng = random.Random(seed)
    return rng.choice(stems)


def cursor_bbox(
    cursor: Dict[str, Any],
    *,
    scale_w: float,
    scale_h: float,
    center_mode: str,
    pad_px: float,
) -> Tuple[float, float, float, float]:
    cx_screen = float(cursor["x"])
    cy_screen = float(cursor["y"])
    hx = float(cursor.get("hotspot_x", 0.0))
    hy = float(cursor.get("hotspot_y", 0.0))
    w = float(cursor["w"])
    h = float(cursor["h"])

    new_w = w * scale_w
    new_h = h * scale_h

    if center_mode == "hotspot":
        left = cx_screen - new_w / 2.0
        top = cy_screen - new_h / 2.0
    elif center_mode == "natural":
        # natural top-left is the original bbox's top-left; grow from there
        nat_left = cx_screen - hx
        nat_top = cy_screen - hy
        # keep top-left fixed, expand bottom-right
        left = nat_left
        top = nat_top
    elif center_mode == "image":
        # keep original bbox center fixed, scale around it
        nat_left = cx_screen - hx
        nat_top = cy_screen - hy
        cx_img = nat_left + w / 2.0
        cy_img = nat_top + h / 2.0
        left = cx_img - new_w / 2.0
        top = cy_img - new_h / 2.0
    else:
        raise SystemExit(f"unknown --center {center_mode!r}")

    left -= pad_px
    top -= pad_px
    new_w += 2 * pad_px
    new_h += 2 * pad_px
    return left, top, new_w, new_h


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="training_out")
    ap.add_argument("--stem", default=None, help="sample stem; default: random")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--scale-w", type=float, default=1.0)
    ap.add_argument("--scale-h", type=float, default=1.0)
    ap.add_argument("--center", choices=("natural", "hotspot", "image"), default="natural")
    ap.add_argument("--pad-px", type=float, default=0.0)
    ap.add_argument("--out", default="cursor_preview.jpg")
    ap.add_argument("--max-side", type=int, default=1600, help="resize preview output, 0 = keep native")
    ap.add_argument("--draw-hotspot", action="store_true", help="also mark hotspot point")
    args = ap.parse_args()

    src = Path(args.src).resolve()
    if not src.is_dir():
        raise SystemExit(f"src dir missing: {src}")

    stem = pick_stem(src, args.stem, args.seed)
    data = load_json(src / f"{stem}.json")
    cursor = data.get("cursor")
    if not isinstance(cursor, dict):
        raise SystemExit(f"{stem}: no cursor field")

    img = Image.open(src / f"{stem}.png").convert("RGB")
    iw, ih = img.size

    bx, by, bw, bh = cursor_bbox(
        cursor,
        scale_w=args.scale_w,
        scale_h=args.scale_h,
        center_mode=args.center,
        pad_px=args.pad_px,
    )

    # clip to image
    cx0 = max(0.0, bx)
    cy0 = max(0.0, by)
    cx1 = min(float(iw), bx + bw)
    cy1 = min(float(ih), by + bh)
    cw = cx1 - cx0
    ch = cy1 - cy0

    print(f"sample: {stem}")
    print(f"image: {iw}x{ih}")
    print(f"cursor raw: x={cursor['x']} y={cursor['y']} hotspot=({cursor.get('hotspot_x')},{cursor.get('hotspot_y')}) w={cursor['w']} h={cursor['h']}")
    print(f"params: scale_w={args.scale_w} scale_h={args.scale_h} center={args.center} pad_px={args.pad_px}")
    print(f"bbox (pre-clip): x={bx:.2f} y={by:.2f} w={bw:.2f} h={bh:.2f}")
    print(f"bbox (clipped):  x={cx0:.2f} y={cy0:.2f} w={cw:.2f} h={ch:.2f}")

    draw = ImageDraw.Draw(img)
    line_w = max(3, iw // 500)
    color = (0, 255, 0)
    draw.rectangle([cx0, cy0, cx1, cy1], outline=color, width=line_w)

    if args.draw_hotspot:
        hx_pt = float(cursor["x"])
        hy_pt = float(cursor["y"])
        r = max(4, iw // 400)
        draw.ellipse([hx_pt - r, hy_pt - r, hx_pt + r, hy_pt + r], outline=(255, 0, 0), width=line_w)

    label = f"cursor sw={args.scale_w} sh={args.scale_h} c={args.center} pad={args.pad_px}"
    font = font_for(max(14, iw // 100))
    tb = draw.textbbox((0, 0), label, font=font)
    tw, th = tb[2] - tb[0], tb[3] - tb[1]
    ty = max(0, cy0 - th - 6)
    draw.rectangle([cx0, ty, cx0 + tw + 8, ty + th + 6], fill=color)
    draw.text((cx0 + 4, ty + 2), label, fill=(0, 0, 0), font=font)

    out = img
    if args.max_side > 0 and max(iw, ih) > args.max_side:
        s = args.max_side / max(iw, ih)
        out = img.resize((max(1, round(iw * s)), max(1, round(ih * s))), Image.Resampling.LANCZOS)

    out_path = Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.save(out_path, "JPEG", quality=92, optimize=True)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
