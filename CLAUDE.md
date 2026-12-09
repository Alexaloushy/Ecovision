# Ecovision: YOLOv8 waste detection (Plastic, Paper, Glass, Metal, Organic)

## What this is
A FastAPI server that runs a YOLOv8 model to detect waste categories in images and webcam frames (HTTP `/predict` and WebSocket `/ws/predict`), with a static frontend in `static/`. The deployed model is still the 2-class Plastic/Paper one; the code handles any model whose class names map to the 5 categories.

## Layout
- `classes.py`: single source of truth for categories (training id order), colours, name aliases, confidence defaults and env parsing. Change classes or thresholds here only.
- `app.py`: FastAPI server, model loading, person/bottle guard for Plastic, `/api/config` for the frontend.
- `predict.py`: `WasteTracker` (ByteTrack + EMA, per-category thresholds) used by the server. `PlasticPaperTracker` is an alias.
- `train.py`: YOLOv8 training on an existing dataset yaml. Copies best.pt to `yolov8-<name>.pt` and refuses to overwrite.
- `train_5_categories.py`: merges `training_data/<Category>/` into a 5-class dataset and trains. Relabels every box in a folder as that folder's category.
- `validate_model.py`: per-class metrics, baseline regression check, human false-positive check.
- `audit_dataset.py`: dataset checks (2 or 5 classes, ids must follow `classes.CATEGORIES` order).
- `static/`: frontend (index.html, script.js, style.css). Legend and colours come from `/api/config`.

## Setup
- Python venv lives at `.venv/` (not in git). Create with `python -m venv .venv`, activate, then `pip install -r requirements.txt`.
- GPU (RTX 3050): pip installs CPU-only torch. Replace it with `pip install --force-reinstall --no-deps torch torchvision --index-url https://download.pytorch.org/whl/cu130`, then check `torch.cuda.is_available()`. Stop the server first, it locks the torch DLLs.
- Weights are not in git (`*.pt` is ignored). Needed at the project root: `yolov8-plastic-paper.pt` (default model) and `yolov8n.pt` (person and bottle guard). Other weights (`yolov8-5cat.pt`, `yolov8-waste.pt`) are in OneDrive.
- Datasets are not in git and live in OneDrive (`Documents\Ecovision`). Pass them explicitly, e.g. `python train.py --data "C:\Users\alexa\OneDrive\Documents\Ecovision\paper_plastic_dataset\data.yaml"`.

## Run
- Server: `python app.py` (uvicorn on port 8000, reload on).
- Config via env vars:
  - `ECOVISION_MODEL`: weights path.
  - `ECOVISION_CATEGORIES`: comma list or `all` (default "Paper,Plastic").
  - `ECOVISION_CONF` / `ECOVISION_PAPER_CONF`: base threshold for every class, also the slider default (0.35).
  - `ECOVISION_<CATEGORY>_CONF` (e.g. `ECOVISION_PLASTIC_CONF`): floor for that category (Plastic 0.42 by default).
  - `ECOVISION_MAX_BOX_RATIO` (0.80), `ECOVISION_PERSON_GUARD` (1; 0 disables the yolov8n person/bottle check).

## Conventions
- Do not overwrite existing `.pt` weights. Save new weights with a version or experiment name.
- Make one change at a time and verify it (run the server or the relevant script) before moving on.
- Keep thresholds and class mappings in `classes.py`.
