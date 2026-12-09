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
from predict import PlasticPaperTracker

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

# Prefer the 2-class edge-tight tracker weights when available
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
DEFAULT_PAPER_CONF = float(os.getenv("ECOVISION_PAPER_CONF", os.getenv("ECOVISION_CONF", "0.35")))
DEFAULT_PLASTIC_CONF = float(os.getenv("ECOVISION_PLASTIC_CONF", "0.42"))
MAX_BOX_AREA_RATIO = float(os.getenv("ECOVISION_MAX_BOX_RATIO", "0.80"))

# Active categories filter (only Paper and Plastic enabled; other categories disabled)
_env_cats = os.getenv("ECOVISION_CATEGORIES")
if _env_cats:
    ACTIVE_CATEGORIES = {c.strip() for c in _env_cats.split(",") if c.strip()}
else:
    ACTIVE_CATEGORIES = {"Paper", "Plastic"}

USING_TRACKER_MODEL = (MODEL_PATH == "yolov8-plastic-paper.pt")
if USING_TRACKER_MODEL:
    tracker = PlasticPaperTracker(
        weights_path=MODEL_PATH,
        plastic_conf=DEFAULT_PLASTIC_CONF,
        paper_conf=DEFAULT_PAPER_CONF,
        max_area_ratio=MAX_BOX_AREA_RATIO,
        ema_alpha=0.65,
        imgsz=640,
    )
    model = tracker.model
else:
    tracker = None
    model = YOLO(MODEL_PATH)

person_guard = YOLO("yolov8n.pt") if os.path.exists("yolov8n.pt") else None

# Map the model's classes (case-insensitive) to the requested categories
WASTE_CATEGORIES = {
    'plastic': 'Plastic',
    'paper': 'Paper',
    'cardboard': 'Paper',
    'glass': 'Glass',
    'brown-glass': 'Glass',
    'green-glass': 'Glass',
    'white-glass': 'Glass',
    'metal': 'Metal',
    'organic': 'Organic',
    'biological': 'Organic',
}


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


def extract_predictions(results, image_size: tuple[int, int] | None = None, guard_results=None):
    """Extract tight Paper/Plastic bounding boxes while suppressing Human overlaps."""
    predictions = []
    human_boxes = []
    container_boxes = []
    max_area = None
    if image_size is not None and MAX_BOX_AREA_RATIO > 0:
        max_area = image_size[0] * image_size[1] * MAX_BOX_AREA_RATIO

    for result in results:
        for box in result.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            conf = box.conf[0].item()
            cls = int(box.cls[0].item())
            name = result.names[cls]
            if name.lower() in {"human", "person"}:
                if conf >= 0.25:
                    human_boxes.append([x1, y1, x2, y2])
                continue

            if max_area is not None and ((x2 - x1) * (y2 - y1)) > max_area:
                continue

            category = WASTE_CATEGORIES.get(name.lower(), 'Unknown')
            if category not in ACTIVE_CATEGORIES:
                continue

            predictions.append({
                "class": name,
                "confidence": conf,
                "bbox": [x1, y1, x2, y2],
                "category": category
            })

    if guard_results:
        for result in guard_results:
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
    """Run Paper/Plastic detection (or ByteTrack+EMA tracking)."""
    paper_conf = clamp_conf(conf)
    if tracker is not None:
        frame_bgr = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        tracker.paper_conf = paper_conf
        tracker.plastic_conf = max(DEFAULT_PLASTIC_CONF, paper_conf)
        predictions = tracker.track_frame(frame_bgr) if track else tracker.predict_image(frame_bgr)
        return [p for p in predictions if p["category"] in ACTIVE_CATEGORIES]

    results = model(
        image, conf=paper_conf, iou=0.45, agnostic_nms=False, max_det=5, verbose=False
    )
    guard_results = None
    if person_guard is not None and "Plastic" in ACTIVE_CATEGORIES:
        guard_results = person_guard(
            image, imgsz=320, classes=[0, 39, 41], conf=0.30, verbose=False
        )
    return extract_predictions(results, image.size, guard_results)


@app.post("/predict")
async def predict(file: UploadFile = File(...), conf: float = DEFAULT_PAPER_CONF):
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
    if tracker is not None:
        tracker.reset()
    conf = clamp_conf(websocket.query_params.get("conf", DEFAULT_PAPER_CONF))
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
