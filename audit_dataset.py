"""Audit a YOLOv8 waste dataset (2-class plastic/paper or the 5-class set) and export a visual grid."""

from __future__ import annotations

import argparse
import random
from pathlib import Path
import cv2
import yaml

from classes import CATEGORIES, CATEGORY_COLORS, UNKNOWN_COLOR, hex_to_bgr

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_data_yaml(yaml_path: Path) -> tuple[Path, dict[int, str], dict[str, str]]:
    """Load and validate data.yaml schema."""
    cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    raw_names = cfg.get("names", {})
    if isinstance(raw_names, list):
        names = {idx: str(name) for idx, name in enumerate(raw_names)}
    elif isinstance(raw_names, dict):
        names = {int(k): str(v) for k, v in raw_names.items()}
    else:
        raise ValueError(f"Unexpected names structure in {yaml_path}: {raw_names!r}")

    # Class ids must follow classes.CATEGORIES order (0 Plastic, 1 Paper, 2 Glass, ...),
    # so 2-class and 5-class datasets share ids and weights can be fine-tuned across them.
    expected = {idx: CATEGORIES[idx].lower() for idx in range(len(names)) if idx < len(CATEGORIES)}
    normalized = {k: v.strip().lower() for k, v in names.items()}
    if normalized != expected or len(names) > len(CATEGORIES):
        raise ValueError(
            f"data.yaml names must follow classes.CATEGORIES order {expected or CATEGORIES}, got {names}"
        )

    dataset_root = Path(cfg.get("path", yaml_path.parent))
    if not dataset_root.is_absolute():
        dataset_root = (yaml_path.parent / dataset_root).resolve()

    splits = {
        "train": str(cfg.get("train", "images/train")),
        "val": str(cfg.get("val", "images/val")),
    }
    return dataset_root, names, splits


def resolve_label_path(image_path: Path, dataset_root: Path, split_rel: str) -> Path:
    """Resolve the corresponding YOLO .txt label file for an image."""
    img_root = dataset_root / split_rel
    lbl_rel = split_rel.replace("images", "labels", 1)
    lbl_root = dataset_root / lbl_rel
    rel = image_path.relative_to(img_root)
    return (lbl_root / rel).with_suffix(".txt")


def audit_split(dataset_root: Path, split_name: str, split_rel: str, names: dict[int, str]) -> dict:
    """Audit all images and YOLO label files in a single split."""
    img_dir = dataset_root / split_rel
    images = sorted(p for p in img_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)

    stats = {
        "images": len(images),
        "empty_labels": 0,
        "missing_labels": [],
        "class_counts": {cid: 0 for cid in names},
        "invalid_class_ids": [],
        "out_of_bounds": [],
        "oversized_boxes": [],
        "tiny_boxes": [],
        "samples": [],
    }

    for img_path in images:
        lbl_path = resolve_label_path(img_path, dataset_root, split_rel)
        if not lbl_path.is_file():
            stats["missing_labels"].append(str(lbl_path))
            continue

        raw_lines = [ln.strip() for ln in lbl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not raw_lines:
            stats["empty_labels"] += 1
            stats["samples"].append((img_path, []))
            continue

        parsed_boxes = []
        for line_no, line in enumerate(raw_lines, start=1):
            parts = line.split()
            if len(parts) != 5:
                stats["out_of_bounds"].append(f"{lbl_path}:{line_no} malformed ({line})")
                continue

            cid = int(float(parts[0]))
            cx, cy, w, h = (float(v) for v in parts[1:5])

            if cid not in names:
                stats["invalid_class_ids"].append(f"{lbl_path}:{line_no} invalid class {cid}")
                continue

            x1, y1 = cx - w / 2.0, cy - h / 2.0
            x2, y2 = cx + w / 2.0, cy + h / 2.0
            if w <= 0 or h <= 0 or x1 < -1e-4 or y1 < -1e-4 or x2 > 1.0 + 1e-4 or y2 > 1.0 + 1e-4:
                stats["out_of_bounds"].append(
                    f"{lbl_path}:{line_no} out-of-bounds ({cx:.4f}, {cy:.4f}, {w:.4f}, {h:.4f})"
                )

            area = w * h
            if area > 0.75:
                stats["oversized_boxes"].append(f"{lbl_path}:{line_no} area={area:.3f}")
            if area < 0.005:
                stats["tiny_boxes"].append(f"{lbl_path}:{line_no} area={area:.4f}")

            stats["class_counts"][cid] += 1
            parsed_boxes.append((cid, cx, cy, w, h))

        stats["samples"].append((img_path, parsed_boxes))

    return stats


def save_visual_grid(
    samples: list[tuple[Path, list[tuple]]],
    names: dict[int, str],
    out_path: Path,
    count: int = 20,
    seed: int = 42,
) -> Path:
    """Draw ground-truth boxes on 20 random train images and save as a 5x4 grid."""
    rng = random.Random(seed)
    labeled = [s for s in samples if s[1]]
    pool = labeled if len(labeled) >= count else samples
    chosen = rng.sample(pool, min(count, len(pool)))

    tile_w, tile_h = 320, 240
    cols, rows = 5, 4
    canvas = cv2.UMat(rows * tile_h, cols * tile_w, cv2.CV_8UC3).get()
    canvas[:] = (18, 24, 38)

    colors = {cid: hex_to_bgr(CATEGORY_COLORS.get(CATEGORIES[cid], UNKNOWN_COLOR)) for cid in names}

    for idx, (img_path, boxes) in enumerate(chosen):
        r, c = divmod(idx, cols)
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        tile = cv2.resize(img, (tile_w, tile_h))
        for cid, cx, cy, w, h in boxes:
            x1 = max(0, int((cx - w / 2.0) * tile_w))
            y1 = max(0, int((cy - h / 2.0) * tile_h))
            x2 = min(tile_w - 1, int((cx + w / 2.0) * tile_w))
            y2 = min(tile_h - 1, int((cy + h / 2.0) * tile_h))
            color = colors.get(cid, (200, 200, 200))
            cv2.rectangle(tile, (x1, y1), (x2, y2), color, 2)
            label = f"{names[cid]} {w * h * 100:.0f}%"
            cv2.putText(tile, label, (x1 + 2, max(14, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

        cv2.putText(tile, img_path.name[:24], (6, tile_h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (230, 230, 230), 1)
        canvas[r * tile_h : (r + 1) * tile_h, c * tile_w : (c + 1) * tile_w] = tile

    cv2.imwrite(str(out_path), canvas)
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit a YOLOv8 waste dataset (2 or 5 classes).")
    parser.add_argument("--data", type=Path, default=Path("paper_plastic_dataset/data.yaml"))
    parser.add_argument("--grid-out", type=Path, default=Path("dataset_audit_grid.jpg"))
    args = parser.parse_args()

    dataset_root, names, splits = load_data_yaml(args.data)
    print(f"Verified data.yaml names: {names}")
    print(f"Dataset root: {dataset_root}")

    has_errors = False
    train_samples = []

    for split_name, split_rel in splits.items():
        st = audit_split(dataset_root, split_name, split_rel, names)
        if split_name == "train":
            train_samples = st["samples"]

        bg_pct = (st["empty_labels"] / max(1, st["images"])) * 100.0
        counts_str = ", ".join(f"{names[cid]}={cnt}" for cid, cnt in st["class_counts"].items())
        print(
            f"\n[{split_name}] images={st['images']} | empty_bg={st['empty_labels']} ({bg_pct:.1f}%) | boxes: {counts_str}"
        )

        vals = [v for v in st["class_counts"].values() if v > 0]
        if len(vals) == len(names):
            ratio = max(vals) / min(vals)
            if ratio > 1.5:
                print(f"  [FLAG] Class imbalance ratio={ratio:.2f}x (> 1.5x)")
        else:
            missing = [names[cid] for cid, cnt in st["class_counts"].items() if cnt == 0]
            print(f"  [FLAG] Missing class instances in split: {missing}")
            has_errors = True

        for key in ("missing_labels", "invalid_class_ids", "out_of_bounds"):
            if st[key]:
                has_errors = True
                print(f"  [ERROR] {key}: {len(st[key])} (first 3: {st[key][:3]})")

        if st["oversized_boxes"]:
            print(f"  [FLAG] Oversized boxes (area > 0.75): {len(st['oversized_boxes'])} (first 3: {st['oversized_boxes'][:3]})")
        if st["tiny_boxes"]:
            print(f"  [FLAG] Tiny noisy boxes (area < 0.005): {len(st['tiny_boxes'])} (first 3: {st['tiny_boxes'][:3]})")

    grid_path = save_visual_grid(train_samples, names, args.grid_out)
    print(f"\nSaved visual verification grid: {grid_path}")
    return 1 if has_errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
