"""Real-time YOLOv8 inference with ByteTrack, per-class thresholds, and EMA box smoothing.

Works with any model whose class names map to a category in classes.py (the 2-class
plastic/paper model, the 5-class model, or third-party waste models via CLASS_ALIASES).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO

from classes import (
    CATEGORIES,
    CATEGORY_COLORS,
    DEFAULT_BASE_CONF,
    DEFAULT_MIN_CONF,
    GUARD_CATEGORIES,
    GUARD_CONTAINER_CONF,
    GUARD_CONTAINER_IOU,
    GUARD_IMGSZ,
    GUARD_PERSON_CONF,
    GUARD_PERSON_INSIDE,
    GUARD_PERSON_IOU,
    GUARD_SAME_OBJECT_IOU,
    GUARD_WEIGHTS,
    UNKNOWN_COLOR,
    hex_to_bgr,
    to_category,
)


class WasteTracker:
    """Stateful ByteTrack + EMA smoother for every waste category the model knows."""

    def __init__(
        self,
        weights_path: str = "yolov8-plastic-paper.pt",
        base_conf: float = DEFAULT_BASE_CONF,
        min_conf: dict[str, float] | None = None,
        active_categories: list[str] | None = None,
        max_area_ratio: float = 0.80,
        ema_alpha: float = 0.65,
        imgsz: int = 640,
    ) -> None:
        self.model = YOLO(weights_path)
        self.weights_path = weights_path
        self._stateless_model: YOLO | None = None
        self.base_conf = base_conf
        self.min_conf = dict(DEFAULT_MIN_CONF if min_conf is None else min_conf)
        self.max_area_ratio = max_area_ratio
        self.ema_alpha = ema_alpha
        self.imgsz = imgsz
        self._ema_boxes: dict[int, list[float]] = {}

        # Model class id -> category, for the classes that are waste at all.
        self.id_to_category: dict[int, str] = {}
        for cls_id, name in self.model.names.items():
            cat = to_category(name)
            if cat is not None:
                self.id_to_category[int(cls_id)] = cat
        self.set_active_categories(active_categories or list(CATEGORIES))

    @property
    def model_categories(self) -> list[str]:
        """Categories this model can detect, in CATEGORIES order."""
        present = set(self.id_to_category.values())
        return [c for c in CATEGORIES if c in present]

    def set_active_categories(self, categories: list[str]) -> None:
        self.active_categories = set(categories)
        self.class_ids = sorted(
            cid for cid, cat in self.id_to_category.items() if cat in self.active_categories
        )

    def threshold(self, category: str) -> float:
        return max(self.base_conf, self.min_conf.get(category, 0.0))

    def reset(self) -> None:
        """Clear EMA history and reset ByteTrack predictor state cleanly."""
        self._ema_boxes.clear()
        self.model.predictor = None

    def _filter_and_smooth(self, results, frame_shape: tuple[int, int], use_ema: bool) -> list[dict]:
        frame_h, frame_w = frame_shape
        frame_area = max(1.0, float(frame_w * frame_h))
        detections: list[dict] = []
        active_ids: set[int] = set()

        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue

            for idx in range(len(boxes)):
                cls_id = int(boxes.cls[idx].item())
                category = self.id_to_category.get(cls_id)
                if category is None or category not in self.active_categories:
                    continue

                conf = float(boxes.conf[idx].item())
                if conf < self.threshold(category):
                    continue

                x1, y1, x2, y2 = boxes.xyxy[idx].tolist()
                box_area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
                if box_area > self.max_area_ratio * frame_area:
                    continue

                track_id = (
                    int(boxes.id[idx].item())
                    if boxes.id is not None and idx < len(boxes.id)
                    else None
                )

                raw_xyxy = [x1, y1, x2, y2]
                if use_ema and track_id is not None:
                    active_ids.add(track_id)
                    prev = self._ema_boxes.get(track_id)
                    if prev is not None:
                        a = self.ema_alpha
                        smooth_xyxy = [a * raw_xyxy[i] + (1.0 - a) * prev[i] for i in range(4)]
                    else:
                        smooth_xyxy = raw_xyxy
                    self._ema_boxes[track_id] = smooth_xyxy
                else:
                    smooth_xyxy = raw_xyxy

                sx1, sy1, sx2, sy2 = smooth_xyxy
                detections.append(
                    {
                        "class": result.names.get(cls_id, category.lower()),
                        "class_id": cls_id,
                        "category": category,
                        "confidence": conf,
                        "bbox": [sx1, sy1, sx2, sy2],
                        "center": [(sx1 + sx2) / 2.0, (sy1 + sy2) / 2.0],
                        "track_id": track_id,
                    }
                )

        if use_ema and self._ema_boxes:
            stale = [tid for tid in self._ema_boxes if tid not in active_ids]
            for tid in stale:
                del self._ema_boxes[tid]

        return detections

    def _base_model_conf(self) -> float:
        """Lowest threshold among active classes, so the model returns everything we might keep."""
        cats = [c for c in self.active_categories if c in self.id_to_category.values()]
        return min((self.threshold(c) for c in cats), default=self.base_conf)

    def track_frame(self, frame: np.ndarray) -> list[dict]:
        """Run ByteTrack + Kalman filter + EMA smoothing on a video/webcam frame."""
        if not self.class_ids:
            return []
        results = self.model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            classes=self.class_ids,
            iou=0.45,
            agnostic_nms=False,
            conf=self._base_model_conf(),
            imgsz=self.imgsz,
            verbose=False,
        )
        return self._filter_and_smooth(results, frame.shape[:2], use_ema=True)

    def predict_image(self, frame: np.ndarray) -> list[dict]:
        """Run stateless single-image detection without disturbing ByteTrack state."""
        if not self.class_ids:
            return []
        if self._stateless_model is None:
            self._stateless_model = YOLO(self.weights_path)
        results = self._stateless_model.predict(
            frame,
            classes=self.class_ids,
            iou=0.45,
            agnostic_nms=False,
            conf=self._base_model_conf(),
            imgsz=self.imgsz,
            verbose=False,
        )
        return self._filter_and_smooth(results, frame.shape[:2], use_ema=False)


# Backwards-compatible name used by older scripts.
PlasticPaperTracker = WasteTracker


def _box_iou(a: list[float], b: list[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(1e-6, area_a + area_b - inter)


def _box_intersection_over_box(a: list[float], b: list[float]) -> float:
    """Fraction of box a that lies inside box b."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    return inter / area_a


class PersonGuard:
    """Drop Plastic boxes sitting on a person (clothing) unless COCO also sees a bottle or cup there.

    Shared by the server and validate_model.py so both measure the same output.
    """

    def __init__(self, weights_path: str = GUARD_WEIGHTS) -> None:
        self.model = YOLO(weights_path)

    def _on_person(self, bx: list[float], humans: list[list[float]]) -> bool:
        cx, cy = (bx[0] + bx[2]) / 2.0, (bx[1] + bx[3]) / 2.0
        for hb in humans:
            iou = _box_iou(bx, hb)
            if iou >= GUARD_SAME_OBJECT_IOU:
                continue  # the "person" is this same object, e.g. a close-up bottle misread by COCO
            if (
                iou >= GUARD_PERSON_IOU
                or _box_intersection_over_box(bx, hb) >= GUARD_PERSON_INSIDE
                or (hb[0] <= cx <= hb[2] and hb[1] <= cy <= hb[3])
            ):
                return True
        return False

    def filter(self, frame_bgr: np.ndarray, predictions: list[dict]) -> list[dict]:
        if not any(p["category"] in GUARD_CATEGORIES for p in predictions):
            return predictions

        humans: list[list[float]] = []
        containers: list[list[float]] = []
        min_conf = min(GUARD_PERSON_CONF, GUARD_CONTAINER_CONF)
        for result in self.model(frame_bgr, imgsz=GUARD_IMGSZ, classes=[0, 39, 41], conf=min_conf, verbose=False):
            for box in result.boxes:
                cls = int(box.cls[0].item())
                conf = box.conf[0].item()
                coords = box.xyxy[0].tolist()
                if cls == 0 and conf >= GUARD_PERSON_CONF:
                    humans.append(coords)
                elif cls in {39, 41} and conf >= GUARD_CONTAINER_CONF:
                    containers.append(coords)
        if not humans:
            return predictions

        kept = []
        for pred in predictions:
            bx = pred["bbox"]
            if (
                pred["category"] in GUARD_CATEGORIES
                and not any(_box_iou(bx, cb) >= GUARD_CONTAINER_IOU for cb in containers)
                and self._on_person(bx, humans)
            ):
                continue
            kept.append(pred)
        return kept


def draw_detections(frame: np.ndarray, detections: list[dict]) -> np.ndarray:
    """Render tight tracked boxes and center coordinates onto frame."""
    annotated = frame.copy()
    for det in detections:
        x1, y1, x2, y2 = [int(round(v)) for v in det["bbox"]]
        cx, cy = int(round(det["center"][0])), int(round(det["center"][1]))
        color = hex_to_bgr(CATEGORY_COLORS.get(det["category"], UNKNOWN_COLOR))
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        cv2.circle(annotated, (cx, cy), 4, color, -1)

        tid_str = f"#{det['track_id']} " if det["track_id"] is not None else ""
        label = f"{tid_str}{det['category']} {det['confidence'] * 100:.1f}%"
        cv2.putText(
            annotated,
            label,
            (x1, max(18, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )
    return annotated


def parse_min_conf(items: list[str]) -> dict[str, float]:
    floors = dict(DEFAULT_MIN_CONF)
    for item in items:
        cat, _, value = item.partition("=")
        floors[cat.strip().title()] = float(value)
    return floors


def main() -> int:
    parser = argparse.ArgumentParser(description="Run ByteTrack waste-category inference.")
    parser.add_argument("--weights", type=str, default="yolov8-plastic-paper.pt")
    parser.add_argument("--source", type=str, default="0", help="Camera index, video, or image path.")
    parser.add_argument("--conf", type=float, default=DEFAULT_BASE_CONF, help="Base threshold for all classes.")
    parser.add_argument(
        "--min-conf",
        action="append",
        default=[],
        metavar="CATEGORY=VALUE",
        help="Per-category floor, e.g. --min-conf Plastic=0.42 (repeatable).",
    )
    parser.add_argument("--max-area-ratio", type=float, default=0.80)
    parser.add_argument("--ema-alpha", type=float, default=0.65)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--save", type=Path, default=None, help="Optional output path for image mode.")
    args = parser.parse_args()

    tracker = WasteTracker(
        weights_path=args.weights,
        base_conf=args.conf,
        min_conf=parse_min_conf(args.min_conf),
        max_area_ratio=args.max_area_ratio,
        ema_alpha=args.ema_alpha,
        imgsz=args.imgsz,
    )
    print(f"Model categories: {tracker.model_categories}")

    src_path = Path(args.source)
    if src_path.is_file() and src_path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
        frame = cv2.imread(str(src_path))
        if frame is None:
            raise FileNotFoundError(f"Could not read image: {src_path}")
        dets = tracker.predict_image(frame)
        print("Detections:", dets)
        if args.save:
            cv2.imwrite(str(args.save), draw_detections(frame, dets))
        return 0

    cap_src: int | str = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(cap_src)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {args.source}")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            dets = tracker.track_frame(frame)
            vis = draw_detections(frame, dets)
            cv2.imshow("Ecovision Waste Tracker (q to quit)", vis)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
