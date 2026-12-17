# SETUP — quick start for development

Prerequisites: Python 3.10 or newer.

## 1. Create and activate a virtual environment

```bash
python -m venv .venv
# Windows (PowerShell): .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
```

## 2. Install in editable mode with dev tools

```bash
pip install -e ".[dev]"
```

## 3. Run checks

```bash
ruff check .
pytest
```

## 4. Put the dataset in place

`data/` is ignored by git. Download the AVM-SLAM dataset from the link in `docs/DATASET.md`
and put it in `data/avm_slam/`. The folder layout is in `data/README.md`.

## 5. Object detection (optional, module D)

```bash
pip install -e ".[detection]"
```

This installs Ultralytics (YOLO) and PyTorch, a big download. The tests and everything except the
real detector work without it. On Windows this gives the CPU version of PyTorch. On Linux, install the
CPU version first to avoid the much bigger GPU packages:
`pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu`.

The weights (`yolov8s.pt`, about 22 MB) are downloaded by Ultralytics from its GitHub releases
(<https://github.com/ultralytics/assets/releases>) to `data/models/` (ignored by git) the first time the
detector runs; this needs internet once. Without internet, download the file by hand and put it there.
The weights path, input size, classes and confidence threshold are in `configs/detection.json`.

Ultralytics sends anonymous usage statistics by default. Our code does not change this setting; turn it off
once per computer with `yolo settings sync=False`.

```bash
python scripts/show_detections.py --root data/avm_slam/data1 --config configs/avm_slam_data1.json --index 700 790
```

Do not commit datasets, model weights, or secrets.
