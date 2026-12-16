"""Tests for scripts/show_undistort.py: helpers, options and a run on a tiny fake dataset.

The fake dataset is 4 tiny synthetic images plus a fake calibration, made in a temporary
folder. No real dataset is needed.
"""

import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from safeview360.calibration.model import CalibrationFile, CameraCalibration
from safeview360.core.types import CameraId

SCRIPT_PATH = Path(__file__).resolve().parents[2] / "scripts" / "show_undistort.py"

# Tiny fake image size (width, height) in pixels.
FAKE_SIZE = (160, 120)


def _load_script():
    """Import scripts/show_undistort.py as a module (scripts/ is not a package)."""
    spec = importlib.util.spec_from_file_location("show_undistort", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _make_fake_dataset(root: Path) -> tuple:
    """Write a 1-frame, 4-camera image folder, its config and a fake calibration.

    Returns (dataset_root, config_path, calibration_path).
    """
    data = root / "data"
    folders = {"CamA": "front", "CamB": "back", "CamC": "left", "CamD": "right"}
    for folder in folders:
        image_dir = data / folder / "img"
        image_dir.mkdir(parents=True)
        image = np.full((FAKE_SIZE[1], FAKE_SIZE[0], 3), 128, dtype=np.uint8)
        cv2.imwrite(str(image_dir / "1000.png"), image)
    config_path = root / "sequence.json"
    config = {"camera_folders": folders, "image_subfolder": "img", "image_extensions": [".png"]}
    config_path.write_text(json.dumps(config), encoding="utf-8")

    camera = CameraCalibration(
        lens_model="fisheye",
        K=np.array([[41.0, 0.0, 79.5], [0.0, 41.0, 59.5], [0.0, 0.0, 1.0]]),
        D=np.array([0.12, -0.03, 0.007, -0.0013]),
        image_size=FAKE_SIZE,
        T_vehicle_camera=np.eye(4),
    )
    calibration_path = root / "calibration.json"
    CalibrationFile(cameras={cam_id: camera for cam_id in CameraId}).save(calibration_path)
    return data, config_path, calibration_path


def test_draw_grid_draws_lines_and_keeps_input():
    """Grid lines appear every step pixels; the input image is not changed."""
    script = _load_script()
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    result = script.draw_grid(image, step_px=40)
    assert result[10, 40].tolist() == list(script.GRID_COLOUR)
    assert result[40, 10].tolist() == list(script.GRID_COLOUR)
    assert result[10, 10].tolist() == [0, 0, 0]
    assert image.max() == 0


def test_side_by_side_resizes_right_to_left_height():
    """The right image is scaled to the left height, then both are joined."""
    script = _load_script()
    left = np.zeros((60, 80, 3), dtype=np.uint8)
    right = np.zeros((120, 100, 3), dtype=np.uint8)
    assert script.side_by_side(left, right).shape == (60, 130, 3)


def test_parse_args_needs_exactly_one_calibration_source():
    """--calibration and --stitch together (or neither) is an error."""
    script = _load_script()
    base = ["--root", "r", "--config", "c"]
    with pytest.raises(SystemExit):
        script.parse_args(base)
    with pytest.raises(SystemExit):
        script.parse_args(base + ["--calibration", "a.json", "--stitch", "s.json"])
    assert script.parse_args(base + ["--stitch", "s.json"]).stitch == "s.json"


def test_main_refuses_output_inside_repo():
    """Images must never be written inside the repo."""
    script = _load_script()
    out = str(script.REPO_ROOT / "renders_test")
    args = ["--root", "r", "--config", "c", "--calibration", "a.json", "--out", out]
    assert script.main(args) == 1
    assert not Path(out).exists()


def test_main_saves_one_image_per_camera(tmp_path):
    """On a tiny fake dataset, one raw | undistorted JPEG is written per camera."""
    script = _load_script()
    data, config_path, calibration_path = _make_fake_dataset(tmp_path)
    out = tmp_path / "out"
    args = ["--root", str(data), "--config", str(config_path)]
    args += ["--calibration", str(calibration_path), "--index", "0", "--out", str(out)]
    assert script.main(args) == 0
    for cam_id in CameraId:
        saved = cv2.imread(str(out / f"undistort_{cam_id.value}_0.jpg"))
        assert saved.shape == (FAKE_SIZE[1], 2 * FAKE_SIZE[0], 3)
