# Ecovision: YOLOv8 plastic and paper detection

## What this is
A FastAPI server that runs a YOLOv8 model to detect Paper and Plastic in images and webcam frames (HTTP `/predict` and WebSocket `/ws/predict`), with a static frontend in `static/`.

## Layout
- `app.py`: FastAPI server, model loading, filtering of human and container overlaps.
- `predict.py`: `PlasticPaperTracker` (ByteTrack + EMA) used by the server.
- `train.py`: YOLOv8 training for the 2-class paper/plastic model. Writes weights to `yolov8-plastic-paper.pt`.
- `validate_model.py`: evaluation script.
- `audit_dataset.py`: dataset checks.
- `static/`: frontend (index.html, script.js, style.css).

## Setup
- Python venv lives at `.venv/` (not in git). Create with `python -m venv .venv`, activate, then `pip install -r requirements.txt`.
- Weights are not in git (`*.pt` is ignored). Needed at the project root: `yolov8-plastic-paper.pt` (default model) and `yolov8n.pt` (person and bottle guard).
- Datasets are not in git and live in OneDrive (`Documents\Ecovision`). Pass them explicitly, e.g. `python train.py --data "C:\Users\alexa\OneDrive\Documents\Ecovision\paper_plastic_dataset\data.yaml"`.

## Run
- Server: `python app.py` (uvicorn on port 8000, reload on).
- Config via env vars: `ECOVISION_MODEL`, `ECOVISION_PAPER_CONF` (default 0.35), `ECOVISION_PLASTIC_CONF` (0.42), `ECOVISION_MAX_BOX_RATIO` (0.80), `ECOVISION_CATEGORIES` (default "Paper,Plastic").

## Conventions
- Do not overwrite existing `.pt` weights. Save new weights with a version or experiment name.
- Make one change at a time and verify it (run the server or the relevant script) before moving on.
- Keep thresholds and class mappings in one place when refactoring.
