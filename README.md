# SafeView-360

A low-cost 360° surround-view driver-assistance system for cars.
Final year project, Department of Software Engineering, Faculty of Computing and IT,
International Islamic University Islamabad.

## The problem
Many cars have no surround-view system. Cars that do have one still show a weakness:
tall objects such as people and poles can be cut off or disappear near the lines
where two camera images are joined (the "seams").

## What SafeView-360 does
Four wide-angle camera streams are joined into one live top-down (bird's-eye) view.
The system detects people and vehicles around the car and sounds an alarm when
something enters a danger zone. It also helps with parking.

## Main features
- 360° bird's-eye view from four cameras
- Smart seam: keeps tall objects visible near the joins
- Object detection with green, yellow and red danger zones and an alarm
- Automatic switch to the rear view when reversing
- Parking guide lines, fixed-angle views and empty parking space suggestion
- Works with different cars and cameras through a calibration tool and car profiles

## Quick start (development)
Prerequisites: Python 3.10 or newer.

```bash
# Create and activate a virtual environment (example)
python -m venv .venv
# Windows (PowerShell): .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate

# Install in editable mode with dev tools
pip install -e ".[dev]"

# Run checks
ruff check .
pytest
```

Notes:
- `data/` is ignored by git. See `data/README.md` and `docs/DATASET.md` for dataset setup.
- Do not commit datasets, model weights, or secrets.

## Team
- Muhammad Soban Abbas
- Muhammad Huzaifa
- Muhammad Abdullah Hassan

Supervisor: Mr. Shakir Rasheed Khan Khattak