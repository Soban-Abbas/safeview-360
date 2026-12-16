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

Do not commit datasets, model weights, or secrets.
