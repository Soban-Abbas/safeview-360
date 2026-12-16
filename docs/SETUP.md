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
and put it in `data/avm_slam/` like this (see `data/README.md`):

```
data/avm_slam/data1/Camera0/Data/Image/*.png   (and Camera1, Camera2, Camera3, BEV, IMU, Wheel)
data/avm_slam/stitch.json
data/avm_slam/param.yaml
```

Blender renders go to `data/sim/<scene-name>/`.

Do not commit datasets, model weights, or secrets.
