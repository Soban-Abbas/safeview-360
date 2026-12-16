"""Tests for scripts/show_birdseye_warp.py: helpers and a run on a tiny fake dataset.

The fake dataset is 4 tiny grey images plus the shared fake calibration (4 cameras tilted
down), made in a temporary folder. No real dataset is needed.
"""

import importlib.util
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from safeview360.birdseye.canvas import BirdseyeCanvas
from safeview360.birdseye.warp import build_ground_warp_maps
from safeview360.core.types import CameraId

from fake_calibration import SMALL_SIZE, four_cameras

SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts"
SCRIPT_PATH = SCRIPTS_DIR / "show_birdseye_warp.py"

# Small canvas for the fake car: 10 px/m, 12 m x 16 m = 120 x 160 pixels.
CANVAS_CONFIG = {"pixels_per_meter": 10, "x_range_m": [-6, 6], "y_range_m": [-8, 8]}


@pytest.fixture
def script(monkeypatch):
    """Import the script as a module; scripts/ goes on the path for its helper import."""
    monkeypatch.syspath_prepend(str(SCRIPTS_DIR))
    spec = importlib.util.spec_from_file_location("show_birdseye_warp", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    yield module
    sys.modules.pop("show_ground_points", None)


def _make_fake_dataset(root: Path) -> tuple:
    """Write a 1-frame, 4-camera image folder, its config, a calibration and a canvas config.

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
    canvas_path.write_text(json.dumps(CANVAS_CONFIG), encoding="utf-8")
    return data, config_path, calibration_path, canvas_path


def test_average_of_cameras_mixes_only_seen_pixels(script):
    """Where front and left both see a pixel it is (200 + 100) / 2 = 150; unseen pixels are 0."""
    canvas = BirdseyeCanvas(10.0, -6.0, 6.0, -8.0, 8.0)
    maps = build_ground_warp_maps(four_cameras("fisheye"), canvas)
    shape = (canvas.size[1], canvas.size[0], 3)
    warped = {CameraId.FRONT: np.zeros(shape, np.uint8), CameraId.LEFT: np.zeros(shape, np.uint8)}
    warped[CameraId.FRONT][maps[CameraId.FRONT].valid] = 200
    warped[CameraId.LEFT][maps[CameraId.LEFT].valid] = 100
    mean = script.average_of_cameras(warped, maps)
    front, left = maps[CameraId.FRONT].valid, maps[CameraId.LEFT].valid
    assert (front & left).any()
    assert np.all(mean[front & left] == 150)
    assert np.all(mean[front & ~left] == 200)
    assert np.all(mean[~front & ~left] == 0)


def test_side_by_side_resizes_the_reference(script):
    """The reference is resized to our size and put on the right."""
    ours = np.zeros((40, 30, 3), dtype=np.uint8)
    reference = np.full((80, 60, 3), 255, dtype=np.uint8)
    both = script.side_by_side(ours, reference)
    assert both.shape == (40, 60, 3)
    assert both[:, :30].max() == 0 and both[:, 30:].min() == 255


def test_main_refuses_output_inside_repo(script):
    """Images must never be written inside the repo."""
    out = str(script.REPO_ROOT / "renders_test")
    args = ["--root", "r", "--config", "c", "--calibration", "a.json", "--out", out]
    assert script.main(args) == 1
    assert not Path(out).exists()


def test_main_saves_warps_average_and_reference(script, tmp_path):
    """On a tiny fake dataset: one canvas image per camera, overview, average, comparison."""
    data, config_path, calibration_path, canvas_path = _make_fake_dataset(tmp_path)
    reference = tmp_path / "reference.png"
    cv2.imwrite(str(reference), np.zeros((50, 40, 3), dtype=np.uint8))
    out = tmp_path / "out"
    args = ["--root", str(data), "--config", str(config_path), "--calibration"]
    args += [str(calibration_path), "--canvas", str(canvas_path), "--index", "0"]
    args += ["--reference", str(reference), "--out", str(out)]
    assert script.main(args) == 0
    for cam_id in CameraId:
        assert cv2.imread(str(out / f"warp_{cam_id.value}_0.jpg")).shape == (160, 120, 3)
    assert cv2.imread(str(out / "warp_overview_0.jpg")).shape == (320, 240, 3)
    assert cv2.imread(str(out / "warp_average_0.jpg")).shape == (160, 120, 3)
    assert cv2.imread(str(out / "warp_vs_reference_0.jpg")).shape == (160, 240, 3)
