"""Shared tiny fake dataset for script tests (no real dataset needed).

4 grey images of one frame, an image sequence config, the shared fake calibration and a
canvas config, written to a temporary folder. Used by the bird's-eye script tests.
"""

import json
from pathlib import Path

import cv2
import numpy as np

from fake_calibration import SMALL_SIZE, four_cameras


def make_fake_dataset(root: Path, canvas_config: dict) -> tuple:
    """Write a 1-frame, 4-camera image folder, its config, a calibration and a canvas config.

    The frame file name is "1000", so its timestamp is 1000. canvas_config = canvas JSON dict.

    Returns (dataset_root, sequence_config_path, calibration_path, canvas_path).
    """
    data = root / "data"
    folders = {"CamA": "front", "CamB": "back", "CamC": "left", "CamD": "right"}
    for folder in folders:
        image_dir = data / folder / "img"
        image_dir.mkdir(parents=True)
        image = np.full((SMALL_SIZE[1], SMALL_SIZE[0], 3), 128, dtype=np.uint8)
        cv2.imwrite(str(image_dir / "1000.png"), image)
    config_path = root / "sequence.json"
    config = {"camera_folders": folders, "image_subfolder": "img", "image_extensions": [".png"]}
    config_path.write_text(json.dumps(config), encoding="utf-8")
    calibration_path = root / "calibration.json"
    four_cameras("fisheye").save(calibration_path)
    canvas_path = root / "canvas.json"
    canvas_path.write_text(json.dumps(canvas_config), encoding="utf-8")
    return data, config_path, calibration_path, canvas_path
