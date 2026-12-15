# Ecovision

Ecovision is a trash sorting system that detects waste in images and live webcam video. It is a FastAPI server running a YOLOv8n model, with a browser frontend.

The 5-class model detects:

| Id | Class |
|----|---------|
| 0 | Plastic |
| 1 | Paper |
| 2 | Glass |
| 3 | Metal |
| 4 | Organic |

## Setup

These commands are for Windows PowerShell. The 5-class code is on the `five-class-support` branch.

```powershell
git clone -b five-class-support https://github.com/Alexaloushy/Ecovision.git
cd Ecovision
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

## Model weights

The weights (`*.pt`) are not in git. Download them from the [v2-5class release](https://github.com/Alexaloushy/Ecovision/releases/tag/v2-5class) into the project root.

| File | Purpose | SHA-256 |
|------|---------|---------|
| [yolov8-waste-5cat-v2.pt](https://github.com/Alexaloushy/Ecovision/releases/download/v2-5class/yolov8-waste-5cat-v2.pt) | 5-class model, validation mAP50 0.66 | `98061b67ebd48c764d15237891a515f5d5690658be174c90c0b101dec7f6af44` |
| [yolov8-plastic-paper.pt](https://github.com/Alexaloushy/Ecovision/releases/download/v2-5class/yolov8-plastic-paper.pt) | 2-class model (Plastic, Paper), the app default | `5331bede36ecd43cb73f0f7352cf349ffae9f40dbb1aec84f7887e0c979139e5` |
| [yolov8n.pt](https://github.com/Alexaloushy/Ecovision/releases/download/v2-5class/yolov8n.pt) | Person and bottle guard, from Ultralytics (AGPL-3.0) | `f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36` |

To download all three, run this in the project root:

```powershell
'yolov8-waste-5cat-v2.pt','yolov8-plastic-paper.pt','yolov8n.pt' | ForEach-Object { Invoke-WebRequest "https://github.com/Alexaloushy/Ecovision/releases/download/v2-5class/$_" -OutFile $_ }
```

To check the files, compare the output of `Get-FileHash *.pt` with the table.

## Run

With the 5-class model:

```powershell
$env:ECOVISION_MODEL='yolov8-waste-5cat-v2.pt'; $env:ECOVISION_CATEGORIES='all'; python app.py
```

Then open http://localhost:8000.

Without these variables, `python app.py` uses `yolov8-plastic-paper.pt` and detects Paper and Plastic only.

## Data credit

Glass, Metal and Organic training data: ["GARBAGE CLASSIFICATION 3"](https://universe.roboflow.com/material-identification/garbage-classification-3) by Material Identification, Roboflow Universe, CC BY 4.0.
