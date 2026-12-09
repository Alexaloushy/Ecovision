"""High-precision YOLOv8 training for 2-class plastic and paper detection."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train YOLOv8 for edge-hugging plastic & paper detection."
    )
    parser.add_argument("--data", type=str, default="paper_plastic_dataset/data.yaml")
    parser.add_argument("--base-model", type=str, default="yolov8n.pt")
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--cache", type=str, default="ram")
    parser.add_argument("--box", type=float, default=8.5)
    parser.add_argument("--dfl", type=float, default=1.8)
    parser.add_argument("--close-mosaic", type=int, default=15)
    parser.add_argument("--copy-paste", type=float, default=0.15)
    parser.add_argument("--lr0", type=float, default=0.01)
    parser.add_argument("--name", type=str, default="plastic_paper_tight_v2")
    parser.add_argument(
        "--output-weights",
        type=Path,
        default=None,
        help="Where to copy best.pt (default: yolov8-<name>.pt). Existing files are never overwritten.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_weights = args.output_weights or Path(f"yolov8-{args.name.replace('_', '-')}.pt")
    if output_weights.exists():
        raise SystemExit(f"{output_weights} already exists; pick a new --name or --output-weights.")
    model = YOLO(args.base_model)
    results = model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        cache=False if args.cache.lower() == "false" else args.cache,
        box=args.box,
        dfl=args.dfl,
        lr0=args.lr0,
        cos_lr=True,
        close_mosaic=args.close_mosaic,
        scale=0.3,
        translate=0.05,
        hsv_h=0.01,
        hsv_s=0.35,
        hsv_v=0.45,
        copy_paste=args.copy_paste,
        project="Ecovision_Model",
        name=args.name,
        exist_ok=True,
    )

    best_weights = Path(results.save_dir) / "weights" / "best.pt"
    if best_weights.is_file():
        shutil.copy2(best_weights, output_weights)
        print(f"Saved trained weights to {output_weights}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
