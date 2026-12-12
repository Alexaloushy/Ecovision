r"""Convert a Roboflow COCO export (train/valid/test folders with _annotations.coco.json) to YOLO.

The output keeps the dataset's own class names in data.yaml. train_5_categories.py --extra then maps
those names onto the 5 categories through classes.to_category, so no class ids are decided here.

    .\.venv\Scripts\python.exe coco_to_yolo.py --source "$ds\external\garbage-classification-3\x" `
        --output "$ds\external\garbage-classification-3\yolo"
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path

import yaml


def convert_split(split_dir: Path, out_root: Path, split: str, names: list[str] | None) -> list[str]:
    data = json.loads((split_dir / "_annotations.coco.json").read_text(encoding="utf-8"))
    cats = sorted(data["categories"], key=lambda c: c["id"])
    split_names = [c["name"] for c in cats]
    if names is not None and split_names != names:
        raise SystemExit(f"{split_dir}: categories {split_names} differ from {names}")
    # Roboflow adds a supercategory entry (often id 0) that no box uses; ids stay as listed.
    id_to_idx = {c["id"]: i for i, c in enumerate(cats)}

    boxes = defaultdict(list)
    for ann in data["annotations"]:
        boxes[ann["image_id"]].append(ann)

    img_out = out_root / "images" / split
    lbl_out = out_root / "labels" / split
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    for img in data["images"]:
        w, h = img["width"], img["height"]
        lines = []
        for ann in boxes[img["id"]]:
            x, y, bw, bh = ann["bbox"]
            x0, y0 = max(0.0, x), max(0.0, y)
            x1, y1 = min(float(w), x + bw), min(float(h), y + bh)
            if x1 <= x0 or y1 <= y0:
                continue
            cx, cy = (x0 + x1) / 2 / w, (y0 + y1) / 2 / h
            lines.append(f"{id_to_idx[ann['category_id']]} {cx:.6f} {cy:.6f} {(x1 - x0) / w:.6f} {(y1 - y0) / h:.6f}")
        src = split_dir / img["file_name"]
        shutil.copy2(src, img_out / src.name)
        (lbl_out / f"{src.stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    print(f"{split}: {len(data['images'])} images")
    return split_names


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if args.output.exists() and any(args.output.iterdir()):
        print(f"{args.output} is not empty; pick a new folder.")
        return 1

    names = None
    splits = {}
    for split in ("train", "valid", "test"):
        split_dir = args.source / split
        if (split_dir / "_annotations.coco.json").is_file():
            names = convert_split(split_dir, args.output, split, names)
            splits[split] = f"images/{split}"

    if names is None:
        print(f"No */_annotations.coco.json under {args.source}")
        return 1
    meta = {"path": str(args.output.resolve()), "train": splits.get("train"), "val": splits.get("valid"),
            "test": splits.get("test"), "names": dict(enumerate(names))}
    (args.output / "data.yaml").write_text(yaml.safe_dump(meta, sort_keys=False), encoding="utf-8")
    print(f"names: {names}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
