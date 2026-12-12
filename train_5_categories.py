r"""Prepare a unified 5-category YOLOv8 dataset and train Ecovision.

Drop Roboflow YOLOv8 exports (zip files or extracted folders) or raw images
into:
    training_data/Plastic/
    training_data/Paper/
    training_data/Glass/
    training_data/Metal/
    training_data/Organic/

Then run (datasets live in OneDrive, so pass the paths explicitly):
    $ds = "$env:USERPROFILE\OneDrive\Documents\Ecovision"
    .\.venv\Scripts\python.exe train_5_categories.py --source "$ds\training_data" --output "$ds\merged_dataset" --prepare-only
    .\.venv\Scripts\python.exe train_5_categories.py --source "$ds\training_data" --output "$ds\merged_dataset" `
        --base-model yolov8-plastic-paper.pt --name waste_5cat_v2 --epochs 60 --deploy

Note: every box found under <Category>/ is relabelled as that category. Only put single-class
exports in each folder; a mixed export (e.g. glass + plastic) would have all its boxes become one class.
"""

from __future__ import annotations

import argparse
import random
import shutil
import tempfile
import zipfile
from pathlib import Path
import yaml

from classes import CATEGORIES, to_category

CATEGORY_TO_ID = {name: idx for idx, name in enumerate(CATEGORIES)}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def find_label_file(image_path: Path) -> Path | None:
    """Locate a matching YOLO .txt label file for an image if one exists."""
    parts = list(image_path.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i].lower() == "images":
            label_parts = parts[:i] + ["labels"] + parts[i + 1 :]
            candidate = Path(*label_parts).with_suffix(".txt")
            if candidate.is_file():
                return candidate

    sibling_labels = image_path.parent.parent / "labels" / f"{image_path.stem}.txt"
    if sibling_labels.is_file():
        return sibling_labels

    beside_image = image_path.with_suffix(".txt")
    if beside_image.is_file():
        return beside_image

    return None


def infer_split(image_path: Path, rng: random.Random, val_split: float) -> str:
    """Infer train/val split from directory names or assign randomly."""
    lowered = {part.lower() for part in image_path.parts}
    if "valid" in lowered or "val" in lowered or "test" in lowered:
        return "val"
    if "train" in lowered:
        return "train"
    return "val" if rng.random() < val_split else "train"


def convert_label_lines(label_path: Path, class_id: int | dict[int, int]) -> list[str]:
    """Remap YOLO label lines (box or polygon) to class_id.

    class_id is either one id for every box, or a {source id: target id} map; boxes whose source id
    is not in the map are dropped.
    """
    remapped = []
    for raw_line in label_path.read_text(encoding="utf-8").splitlines():
        parts = raw_line.strip().split()
        if len(parts) < 5:
            continue
        if isinstance(class_id, dict):
            target = class_id.get(int(float(parts[0])))
            if target is None:
                continue
        else:
            target = class_id

        coords = [float(v) for v in parts[1:]]
        if len(coords) == 4:
            cx, cy, w, h = coords
        elif len(coords) >= 6 and len(coords) % 2 == 0:
            # Convert YOLO segmentation polygon to an axis-aligned bounding box
            xs = coords[0::2]
            ys = coords[1::2]
            x_min, x_max = max(0.0, min(xs)), min(1.0, max(xs))
            y_min, y_max = max(0.0, min(ys)), min(1.0, max(ys))
            cx = (x_min + x_max) / 2.0
            cy = (y_min + y_max) / 2.0
            w = max(0.0, x_max - x_min)
            h = max(0.0, y_max - y_min)
        else:
            continue

        if w <= 0.0 or h <= 0.0:
            continue
        remapped.append(f"{target} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    return remapped


def extract_zips(category_dir: Path, extract_dir: Path) -> None:
    """Extract any .zip archives inside category_dir into extract_dir."""
    for idx, zip_path in enumerate(sorted(category_dir.glob("*.zip"))):
        target = extract_dir / f"{zip_path.stem}_{idx}"
        target.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(target)


def collect_category_samples(
    category: str,
    source_root: Path,
    temp_root: Path,
    rng: random.Random,
    val_split: float,
    skip_unlabeled: bool,
) -> tuple[list[dict], dict]:
    """Collect and normalize all labeled/unlabeled samples for one category."""
    class_id = CATEGORY_TO_ID[category]
    category_dir = source_root / category
    stats = {"train": 0, "val": 0, "boxes": 0, "unlabeled_fallback": 0}

    if not category_dir.exists():
        return [], stats

    extract_dir = temp_root / category
    extract_zips(category_dir, extract_dir)

    search_roots = [category_dir]
    if extract_dir.exists():
        search_roots.append(extract_dir)

    seen_paths: set[Path] = set()
    samples: list[dict] = []

    for root in search_roots:
        for path in sorted(root.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            resolved = path.resolve()
            if resolved in seen_paths:
                continue
            seen_paths.add(resolved)

            label_path = find_label_file(path)
            if label_path is not None:
                label_lines = convert_label_lines(label_path, class_id)
                if not label_lines:
                    # Empty label file (negative/background image) -> keep empty
                    label_lines = []
            elif skip_unlabeled:
                continue
            else:
                label_lines = [f"{class_id} 0.500000 0.500000 0.900000 0.900000"]
                stats["unlabeled_fallback"] += 1

            split = infer_split(path, rng, val_split)
            samples.append(
                {
                    "image": path,
                    "labels": label_lines,
                    "split": split,
                    "category": category,
                }
            )

    # Guarantee at least one validation sample if all images lacked split folders
    if len(samples) >= 2 and all(s["split"] == "train" for s in samples):
        samples[-1]["split"] = "val"

    for sample in samples:
        stats[sample["split"]] += 1
        stats["boxes"] += len(sample["labels"])

    return samples, stats


def collect_extra_samples(dataset_root: Path) -> tuple[list[dict], dict]:
    """Collect a labelled YOLO dataset (data.yaml + names), mapping its class names to CATEGORIES.

    Unlike the <Category>/ folders, every box keeps its own class: names go through
    classes.to_category (e.g. cardboard -> Paper, biodegradable -> Organic) and unmapped classes are
    dropped. Its train split stays train; its val/valid/test splits all go to val.
    """
    meta = yaml.safe_load((dataset_root / "data.yaml").read_text(encoding="utf-8"))
    names = meta["names"]
    names = dict(enumerate(names)) if isinstance(names, list) else {int(k): v for k, v in names.items()}
    id_map = {}
    for src_id, name in names.items():
        cat = to_category(str(name))
        if cat is not None:
            id_map[src_id] = CATEGORY_TO_ID[cat]
    dropped = sorted(n for i, n in names.items() if i not in id_map)
    mapping = {names[i]: CATEGORIES[t] for i, t in id_map.items()}
    stats = {"train": 0, "val": 0, "boxes": {c: 0 for c in CATEGORIES}, "mapping": mapping, "dropped": dropped}

    slug = dataset_root.name.lower().replace(" ", "-")
    samples: list[dict] = []
    for key in ("train", "val", "test"):
        rel = meta.get(key)
        if not rel:
            continue
        split = "train" if key == "train" else "val"
        img_dir = Path(rel) if Path(rel).is_absolute() else dataset_root / rel
        for path in sorted(img_dir.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            label_path = find_label_file(path)
            lines = convert_label_lines(label_path, id_map) if label_path else []
            samples.append({"image": path, "labels": lines, "split": split, "category": slug})
            stats[split] += 1
            for line in lines:
                stats["boxes"][CATEGORIES[int(line.split()[0])]] += 1
    return samples, stats


def build_merged_dataset(
    source_root: Path,
    output_root: Path,
    val_split: float = 0.2,
    skip_unlabeled: bool = False,
    seed: int = 42,
    extra: list[Path] | None = None,
) -> tuple[Path, dict[str, dict]]:
    """Build a clean YOLOv8 dataset directory and return (data_yaml_path, stats)."""
    rng = random.Random(seed)
    all_samples: list[dict] = []
    summary: dict[str, dict] = {}

    with tempfile.TemporaryDirectory() as tmp_dir:
        temp_root = Path(tmp_dir)
        for category in CATEGORIES:
            samples, stats = collect_category_samples(
                category=category,
                source_root=source_root,
                temp_root=temp_root,
                rng=rng,
                val_split=val_split,
                skip_unlabeled=skip_unlabeled,
            )
            all_samples.extend(samples)
            summary[category] = stats
        for dataset_root in extra or []:
            samples, stats = collect_extra_samples(dataset_root)
            all_samples.extend(samples)
            summary[f"extra:{dataset_root}"] = stats

        for sub in ("images", "labels"):
            sub_dir = output_root / sub
            for split in ("train", "val"):
                split_dir = sub_dir / split
                split_dir.mkdir(parents=True, exist_ok=True)
                for existing in split_dir.iterdir():
                    if existing.is_file():
                        existing.unlink()
            for cache_file in sub_dir.glob("*.cache"):
                cache_file.unlink()

        for idx, sample in enumerate(all_samples):
            split = sample["split"]
            cat_slug = sample["category"].lower()
            stem = f"{cat_slug}_{idx:05d}"
            img_dest = output_root / "images" / split / f"{stem}{sample['image'].suffix.lower()}"
            lbl_dest = output_root / "labels" / split / f"{stem}.txt"

            shutil.copy2(sample["image"], img_dest)
            lbl_content = "\n".join(sample["labels"])
            if lbl_content:
                lbl_content += "\n"
            lbl_dest.write_text(lbl_content, encoding="utf-8")

    data_yaml = {
        "path": str(output_root.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": {idx: name for idx, name in enumerate(CATEGORIES)},
    }
    data_yaml_path = output_root / "data.yaml"
    data_yaml_path.write_text(yaml.safe_dump(data_yaml, sort_keys=False), encoding="utf-8")
    return data_yaml_path, summary


def ensure_category_folders(source_root: Path) -> None:
    """Create the 5 expected category folders if they do not already exist."""
    for category in CATEGORIES:
        (source_root / category).mkdir(parents=True, exist_ok=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Merge 5-category trash datasets and train a YOLOv8 detector."
    )
    parser.add_argument("--source", type=Path, required=True, help="training_data folder with <Category>/ subfolders.")
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Merged dataset folder. Its images/ and labels/ train+val files are replaced on every run.",
    )
    parser.add_argument(
        "--base-model",
        type=str,
        default="yolov8n.pt",
        help="Starting weights. yolov8-plastic-paper.pt reuses what it learned (same ids for Plastic/Paper).",
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--val-split", type=float, default=0.2)
    parser.add_argument("--name", type=str, default="waste_5cat")
    parser.add_argument(
        "--extra",
        type=Path,
        action="append",
        default=[],
        help="Labelled YOLO dataset folder (with data.yaml) to add; its class names map via classes.py. Repeatable.",
    )
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--skip-unlabeled", action="store_true")
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument(
        "--deploy",
        action="store_true",
        help="Copy trained best.pt to yolov8-<name>.pt in the project folder after training.",
    )
    return parser.parse_args()


def deploy_path_for(name: str) -> Path:
    return Path(f"yolov8-{name.replace('_', '-')}.pt")


def main() -> int:
    args = parse_args()
    if args.deploy and not args.prepare_only and deploy_path_for(args.name).exists():
        print(f"{deploy_path_for(args.name)} already exists; pick a new --name so existing weights are kept.")
        return 1
    ensure_category_folders(args.source)

    data_yaml_path, summary = build_merged_dataset(
        source_root=args.source,
        output_root=args.output,
        val_split=args.val_split,
        skip_unlabeled=args.skip_unlabeled,
        extra=args.extra,
    )

    print("\n=== 5-Category Dataset Summary ===")
    missing = []
    used_fallback = False
    for category in CATEGORIES:
        st = summary[category]
        total = st["train"] + st["val"]
        if total == 0:
            missing.append(category)
        if st["unlabeled_fallback"] > 0:
            used_fallback = True
        print(
            f"  {category:<8} | train: {st['train']:4d} | val: {st['val']:4d} "
            f"| boxes: {st['boxes']:5d} | unlabeled_fallback: {st['unlabeled_fallback']}"
        )

    totals = {c: summary[c]["boxes"] for c in CATEGORIES}
    for key, st in summary.items():
        if not key.startswith("extra:"):
            continue
        dropped = f" | dropped: {', '.join(st['dropped'])}" if st["dropped"] else ""
        print(f"\n  {key[6:]}\n    train: {st['train']} | val: {st['val']} | map: {st['mapping']}{dropped}")
        print("    boxes: " + ", ".join(f"{c} {n}" for c, n in st["boxes"].items()))
        for c, n in st["boxes"].items():
            totals[c] += n
            if n and c in missing:
                missing.remove(c)
    print("\n  Total boxes: " + ", ".join(f"{c} {n}" for c, n in totals.items()))

    if used_fallback:
        print(
            "\nNote: Some images had no YOLO .txt bounding-box labels and used a "
            "center fallback box. Annotated Roboflow/YOLO datasets give much better accuracy."
        )

    if missing and not args.allow_partial:
        print(
            f"\nMissing images for: {', '.join(missing)}.\n"
            f"Add images or Roboflow YOLOv8 zips into {args.source}/<Category>/ "
            f"(or pass --allow-partial to train anyway)."
        )
        return 1

    print(f"\nPrepared dataset config: {data_yaml_path}")
    if args.prepare_only:
        return 0

    from ultralytics import YOLO

    model = YOLO(args.base_model)
    results = model.train(
        data=str(data_yaml_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        project="Ecovision_Model",
        name=args.name,
        exist_ok=True,
    )

    best_weights = Path(results.save_dir) / "weights" / "best.pt"
    print(f"\nTraining complete. Best weights: {best_weights}")
    if args.deploy and best_weights.is_file():
        deploy_path = deploy_path_for(args.name)
        shutil.copy2(best_weights, deploy_path)
        print(
            f"Copied weights to {deploy_path}. Run the server with: "
            f"$env:ECOVISION_MODEL='{deploy_path}'; $env:ECOVISION_CATEGORIES='all'; .\\.venv\\Scripts\\python.exe app.py"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
