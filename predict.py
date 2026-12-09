"""Real-time YOLOv8 inference with ByteTrack, per-class thresholds, and EMA box smoothing."""

from __future__ import annotations

import argparse
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO

CATEGORY_LABELS = {0: "Plastic", 1: "Paper"}
CLASS_COLORS = {
    0: (8, 179, 234),  # Yellow-amber (BGR) for plastic
    1: (246, 130, 59), # Blue (BGR) for paper
}


class PlasticPaperTracker:
    """Stateful ByteTrack + EMA smoother for plastic (0) and paper (1) detections."""

    def __init__(
        self,
        weights_path: str = "yolov8-plastic-paper.pt",
        plastic_conf: float = 0.42,
        paper_conf: float = 0.35,
        max_area_ratio: float = 0.80,
        ema_alpha: float = 0.65,
        imgsz: int = 640,
    ) -> None:
        self.model = YOLO(weights_path)
        self.weights_path = weights_path
        self._stateless_model: YOLO | None = None
        self.plastic_conf = plastic_conf
        self.paper_conf = paper_conf
        self.max_area_ratio = max_area_ratio
        self.ema_alpha = ema_alpha
        self.imgsz = imgsz
        self._ema_boxes: dict[int, list[float]] = {}

    def reset(self) -> None:
        """Clear EMA history and reset ByteTrack predictor state cleanly."""
        self._ema_boxes.clear()
        self.model.predictor = None

    def _class_threshold(self, cls_id: int) -> float:
        if cls_id == 0:
            return self.plastic_conf
        if cls_id == 1:
            return self.paper_conf
        return max(self.plastic_conf, self.paper_conf)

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
                if cls_id not in (0, 1):
                    continue

                conf = float(boxes.conf[idx].item())
                if conf < self._class_threshold(cls_id):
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
                x_center = (sx1 + sx2) / 2.0
                y_center = (sy1 + sy2) / 2.0
                cls_name = result.names.get(cls_id, CATEGORY_LABELS[cls_id].lower())
                category = CATEGORY_LABELS.get(cls_id, cls_name.title())

                detections.append(
                    {
                        "class": cls_name,
                        "class_id": cls_id,
                        "category": category,
                        "confidence": conf,
                        "bbox": [sx1, sy1, sx2, sy2],
                        "center": [x_center, y_center],
                        "track_id": track_id,
                    }
                )

        if use_ema and self._ema_boxes:
            stale = [tid for tid in self._ema_boxes if tid not in active_ids]
            for tid in stale:
                del self._ema_boxes[tid]

        return detections

    def track_frame(self, frame: np.ndarray) -> list[dict]:
        """Run ByteTrack + Kalman filter + EMA smoothing on a video/webcam frame."""
        base_conf = min(self.plastic_conf, self.paper_conf)
        results = self.model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            classes=[0, 1],
            iou=0.45,
            agnostic_nms=False,
            conf=base_conf,
            imgsz=self.imgsz,
            verbose=False,
        )
        return self._filter_and_smooth(results, frame.shape[:2], use_ema=True)

    def predict_image(self, frame: np.ndarray) -> list[dict]:
        """Run stateless single-image detection without disturbing ByteTrack state."""
        if self._stateless_model is None:
            self._stateless_model = YOLO(self.weights_path)
        base_conf = min(self.plastic_conf, self.paper_conf)
        results = self._stateless_model.predict(
            frame,
            classes=[0, 1],
            iou=0.45,
            agnostic_nms=False,
            conf=base_conf,
            imgsz=self.imgsz,
            verbose=False,
        )
        return self._filter_and_smooth(results, frame.shape[:2], use_ema=False)


def draw_detections(frame: np.ndarray, detections: list[dict]) -> np.ndarray:
    """Render tight tracked boxes and center coordinates onto frame."""
    annotated = frame.copy()
    for det in detections:
        x1, y1, x2, y2 = [int(round(v)) for v in det["bbox"]]
        cx, cy = int(round(det["center"][0])), int(round(det["center"][1]))
        color = CLASS_COLORS.get(det["class_id"], (200, 200, 200))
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


def main() -> int:
    parser = argparse.ArgumentParser(description="Run ByteTrack plastic/paper inference.")
    parser.add_argument("--weights", type=str, default="yolov8-plastic-paper.pt")
    parser.add_argument("--source", type=str, default="0", help="Camera index, video, or image path.")
    parser.add_argument("--plastic-conf", type=float, default=0.42)
    parser.add_argument("--paper-conf", type=float, default=0.35)
    parser.add_argument("--max-area-ratio", type=float, default=0.80)
    parser.add_argument("--ema-alpha", type=float, default=0.65)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--save", type=Path, default=None, help="Optional output path for image mode.")
    args = parser.parse_args()

    tracker = PlasticPaperTracker(
        weights_path=args.weights,
        plastic_conf=args.plastic_conf,
        paper_conf=args.paper_conf,
        max_area_ratio=args.max_area_ratio,
        ema_alpha=args.ema_alpha,
        imgsz=args.imgsz,
    )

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
            cv2.imshow("Ecovision Plastic & Paper Tracker (q to quit)", vis)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
