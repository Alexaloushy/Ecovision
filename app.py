import io
import os
import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from classes import (
    CATEGORY_COLORS,
    GUARD_WEIGHTS,
    UNKNOWN_COLOR,
    active_from_env,
    base_conf_from_env,
    min_conf_from_env,
)
from predict import PersonGuard, WasteTracker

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

person_guard = PersonGuard() if PERSON_GUARD_ENABLED and os.path.exists(GUARD_WEIGHTS) else None


def apply_person_guard(frame_bgr: np.ndarray, predictions: list[dict]) -> list[dict]:
    """Drop Plastic boxes sitting on a person (see predict.PersonGuard)."""
    return person_guard.filter(frame_bgr, predictions) if person_guard is not None else predictions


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
