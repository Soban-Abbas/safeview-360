"""Tests for scripts/show_coverage.py: count tint and a run on a tiny fake dataset.

The fake dataset (tests/fake_dataset.py) is 4 tiny grey images plus the shared fake
calibration; the vehicle profile is a fake 2 m x 4 m car. No real dataset.
"""

import importlib.util
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from fake_dataset import make_fake_dataset

from safeview360.vehicle.profile import VehicleProfile

SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts"
SCRIPT_PATH = SCRIPTS_DIR / "show_coverage.py"

# Small canvas for the fake car: 10 px/m, 12 m x 16 m = 120 x 160 pixels.
CANVAS_CONFIG = {"pixels_per_meter": 10, "x_range_m": [-6, 6], "y_range_m": [-8, 8]}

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
    spec = importlib.util.spec_from_file_location("show_coverage", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    yield module
    for name in ("show_ground_points", "show_birdseye_stitch", "show_birdseye_car"):
        sys.modules.pop(name, None)


def test_count_tint_colours(script):
    """0 cameras -> red tint, 1 -> yellow, 2 and 3 -> green; black pixels get 35 % of it."""
    image = np.zeros((1, 4, 3), np.uint8)
    counts = np.array([[0, 1, 2, 3]])
    tinted = script.draw_counts(image, counts)
    assert tinted[0, 0].tolist() == [0, 0, 89]  # 0.35 x 255 = 89.25
    assert tinted[0, 1].tolist() == [0, 77, 89]  # 0.35 x (0, 220, 255)
    assert tinted[0, 2].tolist() == tinted[0, 3].tolist() == [0, 70, 0]  # 0.35 x 200


def test_main_refuses_output_inside_repo(script):
    out = str(script.REPO_ROOT / "renders_test")
    args = ["--root", "r", "--config", "c", "--calibration", "a.json", "--out", out]
    assert script.main(args) == 1
    assert not Path(out).exists()


def test_main_saves_both_images(script, tmp_path, capsys):
    data, config_path, calibration_path, canvas_path = make_fake_dataset(tmp_path, CANVAS_CONFIG)
    vehicle_path = tmp_path / "car.json"
    PROFILE.save(vehicle_path)
    out = tmp_path / "out"
    args = ["--root", str(data), "--config", str(config_path), "--calibration"]
    args += [str(calibration_path), "--canvas", str(canvas_path), "--vehicle", str(vehicle_path)]
    args += ["--index", "0", "--out", str(out)]
    assert script.main(args) == 0
    assert cv2.imread(str(out / "coverage_0.jpg")).shape == (160, 120, 3)
    assert cv2.imread(str(out / "blind_0.jpg")).shape == (160, 120, 3)
    assert "region up to 2.0 m from the car" in capsys.readouterr().out
