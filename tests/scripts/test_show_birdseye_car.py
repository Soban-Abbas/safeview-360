"""Tests for scripts/show_birdseye_car.py: zoom helper and a run on a tiny fake dataset.

The fake dataset (tests/fake_dataset.py) is 4 tiny grey images of frame "1000" plus the
shared fake calibration; the vehicle profile is a fake 2 m x 4 m car. No real dataset.
"""

import importlib.util
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from safeview360.birdseye.canvas import BirdseyeCanvas
from safeview360.vehicle.profile import VehicleProfile

from fake_dataset import make_fake_dataset

SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts"
SCRIPT_PATH = SCRIPTS_DIR / "show_birdseye_car.py"

# Small canvas for the fake car: 10 px/m, 12 m x 16 m = 120 x 160 pixels.
CANVAS_CONFIG = {"pixels_per_meter": 10, "x_range_m": [-6, 6], "y_range_m": [-8, 8]}
CANVAS = BirdseyeCanvas(10.0, -6.0, 6.0, -8.0, 8.0)

# Fake car 2 m wide, 4 m long.
PROFILE = VehicleProfile(
    name="test car",
    length_m=4.0,
    width_m=2.0,
    wheelbase_m=2.4,
    front_overhang_m=0.8,
    rear_overhang_m=0.8,
)


@pytest.fixture
def script(monkeypatch):
    """Import the script as a module; scripts/ goes on the path for its helper imports."""
    monkeypatch.syspath_prepend(str(SCRIPTS_DIR))
    spec = importlib.util.spec_from_file_location("show_birdseye_car", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    yield module
    for name in ("show_ground_points", "show_birdseye_warp", "show_birdseye_stitch"):
        sys.modules.pop(name, None)


def test_zoom_is_the_car_plus_the_margin(script):
    """2 x 4 m car + 1.5 m each side = 5 x 7 m = 50 x 70 pixels at 10 px/m."""
    image = np.zeros((160, 120, 3), np.uint8)
    assert script.zoom_on_car(image, CANVAS, PROFILE).shape == (70, 50, 3)


def test_zoom_is_clipped_at_the_image_edge(script):
    """A canvas smaller than car + margin: the crop is the whole image."""
    canvas = BirdseyeCanvas(10.0, -2.0, 2.0, -3.0, 3.0)
    image = np.zeros((60, 40, 3), np.uint8)
    assert script.zoom_on_car(image, canvas, PROFILE).shape == (60, 40, 3)


def test_main_refuses_output_inside_repo(script):
    """Images must never be written inside the repo."""
    out = str(script.REPO_ROOT / "renders_test")
    args = ["--root", "r", "--config", "c", "--calibration", "a.json", "--out", out]
    assert script.main(args) == 1
    assert not Path(out).exists()


def test_main_saves_before_after_images(script, tmp_path):
    """On a tiny fake dataset: stitch, stitch with car, and the zoomed before | after pair."""
    data, config_path, calibration_path, canvas_path = make_fake_dataset(tmp_path, CANVAS_CONFIG)
    vehicle_path = tmp_path / "car.json"
    PROFILE.save(vehicle_path)
    out = tmp_path / "out"
    args = ["--root", str(data), "--config", str(config_path), "--calibration"]
    args += [str(calibration_path), "--canvas", str(canvas_path), "--vehicle", str(vehicle_path)]
    args += ["--index", "0", "--out", str(out)]
    assert script.main(args) == 0
    before = cv2.imread(str(out / "stitch_0.jpg"))
    after = cv2.imread(str(out / "car_0.jpg"))
    assert before.shape == after.shape == (160, 120, 3)
    assert cv2.imread(str(out / "before_after_0.jpg")).shape == (70, 100, 3)
    # The car area changed; a far corner (top-right, away from the scale bar) did not.
    assert np.abs(after[80, 60].astype(int) - before[80, 60].astype(int)).max() > 20
    np.testing.assert_allclose(after[:20, -20:], before[:20, -20:], atol=2)
