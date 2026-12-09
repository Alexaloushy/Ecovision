"""Validate YOLOv8 box precision (mAP50-95) per class, baseline parity, and human false positives."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path
import cv2
from ultralytics import YOLO
from classes import DEFAULT_BASE_CONF
from predict import WasteTracker, parse_min_conf

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def evaluate_val(weights: str, data_yaml: str, imgsz: int) -> dict[str, dict[str, float]]:
    model = YOLO(weights)
    metrics = model.val(
        data=data_yaml,
        imgsz=imgsz,
        iou=0.45,
        agnostic_nms=False,
        verbose=False,
    )

    summary: dict[str, dict[str, float]] = {
        "overall": {
            "P": float(metrics.box.mp),
            "R": float(metrics.box.mr),
            "mAP50": float(metrics.box.map50),
            "mAP50-95": float(metrics.box.map),
        }
    }
    for idx, cls_id in enumerate(metrics.box.ap_class_index):
        name = model.names.get(int(cls_id), str(cls_id)).lower()
        p, r, ap50, ap50_95 = metrics.box.class_result(idx)
        summary[name] = {
            "P": float(p),
            "R": float(r),
            "mAP50": float(ap50),
            "mAP50-95": float(ap50_95),
        }
    return summary


def print_summary(title: str, summary: dict[str, dict[str, float]]) -> None:
    print(f"\n=== {title} ===")
    ov = summary["overall"]
    print(
        f"Overall | mAP50={ov['mAP50']:.4f} | mAP50-95={ov['mAP50-95']:.4f} "
        f"| P={ov['P']:.4f} | R={ov['R']:.4f}"
    )
    for cls_name, st in summary.items():
        if cls_name == "overall":
            continue
        print(
            f"  {cls_name:<8} | P={st['P']:.4f} | R={st['R']:.4f} "
            f"| mAP50={st['mAP50']:.4f} | mAP50-95={st['mAP50-95']:.4f}"
        )


def check_human_false_positives(
    weights: str,
    human_dir: Path,
    hard_neg_dir: Path,
    base_conf: float,
    min_conf: dict[str, float],
    imgsz: int,
) -> int:
    if not human_dir.exists():
        print(f"\nHuman test directory not found: {human_dir}")
        return 0

    hard_neg_dir.mkdir(parents=True, exist_ok=True)
    for existing in hard_neg_dir.iterdir():
        if existing.is_file():
            existing.unlink()

    tracker = WasteTracker(
        weights_path=weights,
        base_conf=base_conf,
        min_conf=min_conf,
        imgsz=imgsz,
    )

    images = sorted(p for p in human_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    fp_images = 0
    total_fp_boxes = 0

    thresholds = ", ".join(f"{c}>={tracker.threshold(c):.2f}" for c in tracker.model_categories)
    print(f"\n=== Human-Only False-Positive Check ({len(images)} images, {thresholds}) ===")
    for img_path in images:
        frame = cv2.imread(str(img_path))
        if frame is None:
            continue
        dets = tracker.predict_image(frame)
        if dets:
            fp_images += 1
            total_fp_boxes += len(dets)
            dest_img = hard_neg_dir / img_path.name
            dest_lbl = dest_img.with_suffix(".txt")
            shutil.copy2(img_path, dest_img)
            dest_lbl.write_text("", encoding="utf-8")
            summary = [(d["class"], round(d["confidence"], 3)) for d in dets]
            print(f"  [FP] {img_path.name}: {summary} -> saved to {dest_img}")

    print(
        f"Human false positives: {fp_images}/{len(images)} images ({total_fp_boxes} boxes). "
        f"Saved hard negatives to: {hard_neg_dir}"
    )
    return fp_images


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate box precision and human false positives.")
    parser.add_argument("--weights", type=str, default="yolov8-plastic-paper.pt")
    parser.add_argument("--baseline-weights", type=str, default="")
    parser.add_argument("--data", type=str, default="paper_plastic_dataset/data.yaml")
    parser.add_argument("--human-dir", type=Path, default=Path("human_test"))
    parser.add_argument("--hard-neg-dir", type=Path, default=Path("hard_negatives"))
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=DEFAULT_BASE_CONF, help="Base threshold for all classes.")
    parser.add_argument(
        "--min-conf",
        action="append",
        default=[],
        metavar="CATEGORY=VALUE",
        help="Per-category floor, e.g. --min-conf Plastic=0.42 (repeatable; defaults from classes.py).",
    )
    parser.add_argument(
        "--regression-classes",
        type=str,
        default="paper",
        help="Comma-separated classes checked against --baseline-weights (e.g. paper,plastic).",
    )
    parser.add_argument("--assert-no-regression", action="store_true")
    args = parser.parse_args()

    current = evaluate_val(args.weights, args.data, args.imgsz)
    print_summary(f"Validation Metrics ({args.weights}, agnostic_nms=False, iou=0.45)", current)

    if args.baseline_weights:
        baseline = evaluate_val(args.baseline_weights, args.data, args.imgsz)
        print_summary(f"Baseline Metrics ({args.baseline_weights})", baseline)
        for cls_name in (c.strip().lower() for c in args.regression_classes.split(",") if c.strip()):
            cur, base = current.get(cls_name, {}), baseline.get(cls_name, {})
            if not (cur and base):
                print(f"\n(skip {cls_name}: not in both models' results)")
                continue
            print(f"\n=== {cls_name.title()} Non-Regression Check ===")
            for k in ("P", "R", "mAP50-95"):
                diff = cur[k] - base[k]
                print(f"  {cls_name} {k:<8}: {cur[k]:.4f} vs baseline {base[k]:.4f} ({diff:+.4f})")
            if args.assert_no_regression:
                for k in ("P", "R", "mAP50-95"):
                    assert cur[k] >= base[k], f"{cls_name} {k} dropped: {cur[k]} < {base[k]}"
                print(f"  PASSED: {cls_name} Precision, Recall, and mAP50-95 did not drop below baseline.")

    check_human_false_positives(
        weights=args.weights,
        human_dir=args.human_dir,
        hard_neg_dir=args.hard_neg_dir,
        base_conf=args.conf,
        min_conf=parse_min_conf(args.min_conf),
        imgsz=args.imgsz,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
