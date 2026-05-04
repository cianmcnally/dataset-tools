# dataset-tools

Python tools that convert the **sample-generator** output
(`training_out/*.{png,json}`) into resized **COCO-format** detection datasets
(train/eval/test), plus utilities to inspect, tune, and extract crops.

Output datasets feed the **rfdetr-finetune** training notebook.

![Labeled detection sample](docs/detection_sample_1.jpg)

*A `viz_overlay` sample: every UI element the accessibility tree exposed —
tabs, links, buttons, rows, headings, url field, window — drawn as a labeled
box. This is what the datasets teach the detector to find.*

![Another labeled sample](docs/detection_sample_2.jpg)

## Scripts

- `conv.py` — build a resized COCO dataset from `training_out`; scales boxes
  screen-points → pixels, resizes to `--max-side`, writes
  `annotations/instances_{train,eval,test}.json` + JPEGs + `viz_overlay/`.
  13 categories (tabs, links, buttons, rows/columns, headings, url_field, …).
  ```bash
  python conv.py --src training_out --out datasets/dataset_coco_r448_q94 \
                 --max-side 448 --quality 94 --viz-n all --clean
  ```
- `conv_split.py` — variant emitting **two images per sample**: a full-frame
  `_window.jpg` (adds `focused_window` / `unfocused_window` / `cursor` classes →
  15 categories) and a cropped `_inside.jpg`.
- `cursor_preview.py` — tune cursor bounding-box geometry on a single sample.
- `extract_image.py` — pull one image + its COCO annotations + per-box crops into
  a folder.
- `legacy/` — earlier versions: `to_coco.py` (PNG COCO writer), `viz_coco.py`
  (bbox sanity viz), `resize_dataset.py` (standalone resizer).

## Datasets (`datasets/`)

All COCO format: `images/{train,eval,test}/`,
`annotations/instances_{split}.json`, optional `viz_overlay/`. (No `data.yaml` —
that's YOLO; these are COCO.)

| dir | notes |
|-----|-------|
| `dataset_coco_small` | 998 imgs, 13 categories, full-res |
| `dataset_coco_r448`, `_r448_q94`, `_r448_q94_2` | 13 cats, resized to 448px |
| `dataset_coco_r896_q94_2` | 15 cats (adds window classes), 896px — `conv_split.py` output |
| `extracted/` | `extract_image.py` output: source jpg + `coco_subset.json` + `crops/` |

## Requires

Python 3 + Pillow (`pip install pillow`).

---

Part of the **axscan** accessibility-tree toolset — see also `axtree-scanner`
(the AX dumper), `sample-generator` (produces the raw samples), and
`rfdetr-finetune` (trains on these datasets).
