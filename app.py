import io
import os
import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from ultralytics import YOLO
from PIL import Image
from classes import (
    CATEGORY_COLORS,
    UNKNOWN_COLOR,
    active_from_env,
    base_conf_from_env,
    min_conf_from_env,
)
from predict import WasteTracker

# Initialize the FastAPI app
app = FastAPI(title="Ecovision YOLOv8 Edge Inference")

# Allow CORS for development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Default weights if ECOVISION_MODEL is not set (first file that exists wins)
if os.path.exists("yolov8-plastic-paper.pt"):
    DEFAULT_MODEL = "yolov8-plastic-paper.pt"
elif os.path.exists("yolov8-paper-plastic.pt"):
    DEFAULT_MODEL = "yolov8-paper-plastic.pt"
elif os.path.exists("yolov8-paper.pt"):
    DEFAULT_MODEL = "yolov8-paper.pt"
elif os.path.exists("yolov8-5cat.pt"):
    DEFAULT_MODEL = "yolov8-5cat.pt"
else:
    DEFAULT_MODEL = "yolov8-waste.pt"

MODEL_PATH = os.getenv("ECOVISION_MODEL", DEFAULT_MODEL)
DEFAULT_CONF = base_conf_from_env()
MIN_CONF = min_conf_from_env()
MAX_BOX_AREA_RATIO = float(os.getenv("ECOVISION_MAX_BOX_RATIO", "0.80"))
ACTIVE_CATEGORIES = active_from_env()
PERSON_GUARD_ENABLED = os.getenv("ECOVISION_PERSON_GUARD", "1").strip().lower() not in {"0", "false", "no"}

# Every model goes through the same tracker; categories come from the model's own class names.
tracker = WasteTracker(
    weights_path=MODEL_PATH,
    base_conf=DEFAULT_CONF,
    min_conf=MIN_CONF,
    active_categories=ACTIVE_CATEGORIES,
    max_area_ratio=MAX_BOX_AREA_RATIO,
    ema_alpha=0.65,
    imgsz=640,
)
SHOWN_CATEGORIES = [c for c in tracker.model_categories if c in ACTIVE_CATEGORIES]
print(f"[ecovision] model={MODEL_PATH} model_categories={tracker.model_categories} active={SHOWN_CATEGORIES}")

person_guard = YOLO("yolov8n.pt") if PERSON_GUARD_ENABLED and os.path.exists("yolov8n.pt") else None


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


def _filter_human_plastic_overlaps(
    predictions: list[dict], human_boxes: list[list[float]], container_boxes: list[list[float]]
) -> list[dict]:
    """Suppress Plastic detections overlapping detected humans unless confirmed as bottle/cup."""
    if not human_boxes:
        return predictions

    filtered = []
    for pred in predictions:
        if pred["category"] == "Plastic":
            bx = pred["bbox"]
            cx, cy = (bx[0] + bx[2]) / 2.0, (bx[1] + bx[3]) / 2.0
            is_confirmed_container = any(
                _box_iou(bx, cb) >= 0.25 for cb in container_boxes
            )
            if not is_confirmed_container:
                hits_human = any(
                    _box_iou(bx, hb) >= 0.20
                    or _box_intersection_over_box(bx, hb) >= 0.45
                    or (hb[0] <= cx <= hb[2] and hb[1] <= cy <= hb[3])
                    for hb in human_boxes
                )
                if hits_human:
                    continue
        filtered.append(pred)
    return filtered


def apply_person_guard(frame_bgr: np.ndarray, predictions: list[dict]) -> list[dict]:
    """Drop Plastic boxes sitting on a person (clothing) unless COCO also sees a bottle or cup there."""
    if person_guard is None or not any(p["category"] == "Plastic" for p in predictions):
        return predictions

    human_boxes: list[list[float]] = []
    container_boxes: list[list[float]] = []
    for result in person_guard(frame_bgr, imgsz=320, classes=[0, 39, 41], conf=0.30, verbose=False):
        for box in result.boxes:
            cls = int(box.cls[0].item())
            conf = box.conf[0].item()
            coords = box.xyxy[0].tolist()
            if cls == 0 and conf >= 0.35:  # COCO person
                human_boxes.append(coords)
            elif cls in {39, 41} and conf >= 0.30:  # COCO bottle or cup
                container_boxes.append(coords)
    return _filter_human_plastic_overlaps(predictions, human_boxes, container_boxes)


def clamp_conf(conf: float) -> float:
    """Keep confidence threshold in a safe [0.05, 0.95] range."""
    return max(0.05, min(0.95, float(conf)))


def detect_frame(image: Image.Image, conf: float, track: bool = False):
    """Run detection (or ByteTrack+EMA tracking) for every active category the model knows."""
    tracker.base_conf = clamp_conf(conf)
    frame_bgr = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    predictions = tracker.track_frame(frame_bgr) if track else tracker.predict_image(frame_bgr)
    return apply_person_guard(frame_bgr, predictions)


@app.get("/api/config")
async def config():
    """Categories, colours and thresholds for the frontend, so it never hard-codes classes."""
    return {
        "model": os.path.basename(MODEL_PATH),
        "default_conf": DEFAULT_CONF,
        "categories": [
            {
                "name": cat,
                "color": CATEGORY_COLORS.get(cat, UNKNOWN_COLOR),
                "min_conf": MIN_CONF.get(cat),
            }
            for cat in SHOWN_CATEGORIES
        ],
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...), conf: float = DEFAULT_CONF):
    try:
        # Read the uploaded image file
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
        predictions = detect_frame(image, conf, track=False)
        return JSONResponse(content={"predictions": predictions})
        
    except Exception as e:
        return JSONResponse(content={"error": str(e)}, status_code=500)

@app.websocket("/ws/predict")
async def websocket_predict(websocket: WebSocket):
    await websocket.accept()
    tracker.reset()
    conf = clamp_conf(websocket.query_params.get("conf", DEFAULT_CONF))
    try:
        while True:
            message = await websocket.receive()
            if message.get("type") == "websocket.disconnect":
                break
            if message.get("text"):
                import json
                try:
                    payload = json.loads(message["text"])
                    if "conf" in payload:
                        conf = clamp_conf(payload["conf"])
                except (ValueError, TypeError):
                    pass
                continue
            contents = message.get("bytes")
            if not contents:
                continue

            image = Image.open(io.BytesIO(contents)).convert("RGB")
            predictions = detect_frame(image, conf, track=True)
            
            # Send back JSON predictions
            await websocket.send_json({"predictions": predictions})
            
    except WebSocketDisconnect:
        print("Client disconnected")
    except Exception as e:
        print(f"Error processing frame: {e}")

# Mount the static directory to serve the frontend
app.mount("/", StaticFiles(directory="static", html=True), name="static")

if __name__ == "__main__":
    import uvicorn
    # Run the application on port 8000
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
