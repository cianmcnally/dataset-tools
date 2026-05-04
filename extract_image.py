#!/usr/bin/env python3
"""Extract single image + its COCO annotations + bbox crops into output folder.

Usage:
    python3 extract_image.py <image_path_or_filename> [--dataset DIR] [--out DIR]

Image arg can be:
    - full path: dataset_coco_r896_q94_3/images/train/foo.jpg
    - relative:  train/foo.jpg
    - bare name: foo.jpg  (searches train/eval/test)
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

try:
    from PIL import Image
except ImportError:
    sys.exit("Need Pillow. pip install Pillow")

SPLITS = ("train", "eval", "test")


def find_image(arg: str, dataset: Path):
    """Return (image_path, split, dataset_root)."""
    p = Path(arg)
    if p.is_file():
        full = p.resolve()
        # expect .../<dataset_root>/images/<split>/<file>
        if full.parent.name in SPLITS and full.parent.parent.name == "images":
            split = full.parent.name
            root = full.parent.parent.parent
            if (root / "annotations").is_dir():
                return full, split, root
        # fallback: use parent dir as split, given dataset
        return full, p.parent.name, dataset

    # relative split/name under given dataset
    if len(p.parts) == 2 and p.parts[0] in SPLITS:
        cand = dataset / "images" / p
        if cand.is_file():
            return cand, p.parts[0], dataset

    # bare filename — search splits under given dataset
    name = p.name
    for s in SPLITS:
        cand = dataset / "images" / s / name
        if cand.is_file():
            return cand, s, dataset
    sys.exit(f"Image not found: {arg}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--dataset", default="/Users/cianmcnally/Desktop/axscan/dataset_coco_r896_q94_3")
    ap.add_argument("--out", default=None, help="output folder (default: ./extracted/<stem>)")
    args = ap.parse_args()

    dataset = Path(args.dataset)
    img_path, split, dataset = find_image(args.image, dataset)
    ann_path = dataset / "annotations" / f"instances_{split}.json"
    if not ann_path.is_file():
        sys.exit(f"Missing annotations: {ann_path}")

    coco = json.loads(ann_path.read_text())
    img_entry = next((i for i in coco["images"] if i["file_name"] == img_path.name), None)
    if img_entry is None:
        sys.exit(f"{img_path.name} not in {ann_path.name}")

    anns = [a for a in coco["annotations"] if a["image_id"] == img_entry["id"]]
    cats = {c["id"]: c for c in coco["categories"]}

    out_dir = Path(args.out) if args.out else Path.cwd() / "extracted" / img_path.stem
    crops_dir = out_dir / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)

    # copy image
    dest_img = out_dir / img_path.name
    shutil.copy2(img_path, dest_img)

    # crop bboxes
    img = Image.open(img_path).convert("RGB")
    W, H = img.size
    crop_records = []
    for a in anns:
        x, y, w, h = a["bbox"]
        l = max(0, int(round(x)))
        t = max(0, int(round(y)))
        r = min(W, int(round(x + w)))
        b = min(H, int(round(y + h)))
        if r <= l or b <= t:
            continue
        cat = cats.get(a["category_id"], {})
        cat_name = cat.get("name", f"cat{a['category_id']}")
        crop_name = f"ann{a['id']:06d}_{cat_name}.png"
        img.crop((l, t, r, b)).save(crops_dir / crop_name)
        crop_records.append({
            "annotation_id": a["id"],
            "category_id": a["category_id"],
            "category_name": cat_name,
            "bbox": a["bbox"],
            "bbox_xyxy": [l, t, r, b],
            "area": a.get("area"),
            "iscrowd": a.get("iscrowd", 0),
            "crop_file": f"crops/{crop_name}",
            "source_image": img_path.name,
        })

    # write per-image COCO subset (so it still loads with COCO tools)
    subset = {
        "info": coco.get("info", {}),
        "licenses": coco.get("licenses", []),
        "images": [img_entry],
        "annotations": anns,
        "categories": coco["categories"],
    }
    (out_dir / "coco_subset.json").write_text(json.dumps(subset, indent=2))

    # write friendly index linking crops <-> annotations
    index = {
        "split": split,
        "source_dataset": str(dataset),
        "source_annotation_file": ann_path.name,
        "image": {
            **img_entry,
            "local_file": img_path.name,
        },
        "crops": crop_records,
    }
    (out_dir / "index.json").write_text(json.dumps(index, indent=2))

    print(f"split:       {split}")
    print(f"image:       {dest_img}")
    print(f"annotations: {len(anns)}  crops written: {len(crop_records)}")
    print(f"out:         {out_dir}")


if __name__ == "__main__":
    main()
