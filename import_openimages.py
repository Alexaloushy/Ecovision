r"""Turn Open Images boxes of metal objects (spoons, forks, cans, tools) into a YOLO dataset.

Photos are cropped around the objects, so a spoon fills a useful part of the frame as it does on the
webcam. Open Images only labels the classes asked for, so other waste in a crop (a glass, a plate of
food) is labelled by the current 5-class model instead of being taught as background.

    .\.venv\Scripts\python.exe import_openimages.py --ann "$ds\external\openimages-metal\ann" `
        --images <folder with train/ validation/ test/> --output "$ds\external\openimages-metal\yolo" `
        --weights yolov8-waste-5cat-v2.pt

--reject takes a text file with one "ImageID,XMin,YMin" per line (as written in the CSV) for objects
that are not metal, such as wooden spoons. Crops that contain one are skipped.
"""

from __future__ import annotations

import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path

import cv2
import yaml

from classes import CATEGORIES, to_category

METAL_ID = CATEGORIES.index("Metal")
MIN_CROP = 200      # px, smaller crops are too blurry to be useful
MAX_SIDE = 640
PSEUDO_CONF = 0.5


def load_boxes(csv_path: Path) -> dict[str, list[dict]]:
    images = defaultdict(list)
    with csv_path.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            images[r["ImageID"]].append(
                {
                    "key": f"{r['ImageID']},{r['XMin']},{r['YMin']}",
                    "box": tuple(float(r[k]) for k in ("XMin", "YMin", "XMax", "YMax")),
                    "usable": r["IsGroupOf"] == "0" and r["IsDepiction"] == "0",
                }
            )
    return images


def overlap(a, b) -> float:
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    return max(0.0, w) * max(0.0, h)


def area(b) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def make_crop(target, w: int, h: int, rng: random.Random):
    x0, y0, x1, y1 = target
    side = max(x1 - x0, y1 - y0) * rng.uniform(1.2, 2.5)
    cw, ch = min(side, w), min(side, h)
    # Random placement that still contains the whole target.
    left = rng.uniform(max(0, x1 - cw), min(x0, w - cw))
    top = rng.uniform(max(0, y1 - ch), min(y0, h - ch))
    return int(left), int(top), int(left + cw), int(top + ch)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ann", type=Path, required=True, help="Folder with train.csv, validation.csv, test.csv.")
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--weights", required=True, help="Model that labels the non-Metal waste in each crop.")
    parser.add_argument("--reject", type=Path, default=None)
    parser.add_argument("--per-image", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.output.exists() and any(args.output.iterdir()):
        print(f"{args.output} is not empty; pick a new folder.")
        return 1

    from ultralytics import YOLO

    model = YOLO(args.weights)
    rejected = set(args.reject.read_text(encoding="utf-8").split()) if args.reject else set()
    rng = random.Random(args.seed)

    for split in ("train", "validation", "test"):
        img_out, lbl_out = args.output / "images" / split, args.output / "labels" / split
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)
        crops = boxes = pseudo = 0
        for image_id, rows in sorted(load_boxes(args.ann / f"{split}.csv").items()):
            path = args.images / split / f"{image_id}.jpg"
            image = cv2.imread(str(path)) if path.is_file() else None
            if image is None:
                continue
            h, w = image.shape[:2]
            px = [(r["box"][0] * w, r["box"][1] * h, r["box"][2] * w, r["box"][3] * h) for r in rows]
            bad = [b for b, r in zip(px, rows) if not r["usable"] or r["key"] in rejected]
            good = [b for b, r in zip(px, rows) if r["usable"] and r["key"] not in rejected]
            targets = sorted(good, key=area, reverse=True)
            used: list[tuple] = []
            for target in targets:
                if len(used) >= args.per_image:
                    break
                if any(overlap(target, u) > 0.5 * area(target) for u in used):
                    continue  # already visible in an earlier crop
                crop = make_crop(target, w, h, rng)
                cx0, cy0, cx1, cy1 = crop
                cw, ch = cx1 - cx0, cy1 - cy0
                if min(cw, ch) < MIN_CROP or any(overlap(b, crop) > 0.1 * area(b) for b in bad):
                    continue
                used.append(crop)

                found = []
                for b in good:
                    if overlap(b, crop) >= 0.3 * area(b):
                        found.append((METAL_ID, max(b[0], cx0) - cx0, max(b[1], cy0) - cy0,
                                      min(b[2], cx1) - cx0, min(b[3], cy1) - cy0))
                patch = image[cy0:cy1, cx0:cx1]
                scale = min(1.0, MAX_SIDE / max(cw, ch))
                result = model.predict(patch, conf=PSEUDO_CONF, verbose=False)[0]
                for cls, xyxy in zip(result.boxes.cls.tolist(), result.boxes.xyxy.tolist()):
                    cat = to_category(model.names[int(cls)])
                    inter = [overlap(xyxy, f[1:]) / max(1.0, min(area(xyxy), area(f[1:]))) for f in found]
                    if cat and cat != "Metal" and max(inter, default=0.0) < 0.5:
                        found.append((CATEGORIES.index(cat), *xyxy))
                        pseudo += 1

                stem = f"{image_id}_{len(used)}"
                if scale < 1.0:
                    patch = cv2.resize(patch, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                cv2.imwrite(str(img_out / f"{stem}.jpg"), patch, [cv2.IMWRITE_JPEG_QUALITY, 90])
                lines = [
                    f"{c} {(x0 + x1) / 2 / cw:.6f} {(y0 + y1) / 2 / ch:.6f} {(x1 - x0) / cw:.6f} {(y1 - y0) / ch:.6f}"
                    for c, x0, y0, x1, y1 in found
                ]
                (lbl_out / f"{stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
                crops += 1
                boxes += sum(f[0] == METAL_ID for f in found)
        print(f"{split}: {crops} crops, {boxes} Metal boxes, {pseudo} other boxes from {args.weights}")

    meta = {
        "path": str(args.output.resolve()),
        "train": "images/train",
        "val": "images/validation",
        "test": "images/test",
        "names": dict(enumerate(CATEGORIES)),
    }
    (args.output / "data.yaml").write_text(yaml.safe_dump(meta, sort_keys=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
