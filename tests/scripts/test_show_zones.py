"""Tests for scripts/show_zones.py: the text line and a run on a tiny fake dataset.

No real dataset and no YOLO: a fixed fake detector always reports one box.
"""

import importlib.util
import sys
from pathlib import Path
from typing import List

import cv2
import numpy as np
import pytest

from fake_dataset import make_fake_dataset
from safeview360.core.types import CameraId
from safeview360.detection.detector import Detection, Detector
from safeview360.detection.ground_position import GroundDetection
from safeview360.detection.zones import Zone, ZoneResult
from safeview360.vehicle.profile import VehicleProfile

SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts"
SCRIPT_PATH = SCRIPTS_DIR / "show_zones.py"

# Small canvas: 10 px/m, 12 m x 16 m = 120 x 160 pixels.
CANVAS_CONFIG = {"pixels_per_meter": 10, "x_range_m": [-6, 6], "y_range_m": [-8, 8]}

PROFILE = VehicleProfile(
    name="test car",
    length_m=4.0,
    width_m=2.0,
    wheelbase_m=2.4,
    front_overhang_m=0.8,
    rear_overhang_m=0.8,
)


class FixedDetector(Detector):
    """Always finds one "car" just below the image centre (ground in front of each camera)."""

    def detect(self, frame: np.ndarray) -> List[Detection]:
        """Return the same box for every frame."""
        return [Detection("car", 0.9, (70.0, 50.0, 90.0, 80.0))]


@pytest.fixture
def script(monkeypatch):
    """Import the script as a module; scripts/ goes on the path for its helper imports."""
    monkeypatch.syspath_prepend(str(SCRIPTS_DIR))
    spec = importlib.util.spec_from_file_location("show_zones", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    yield module
    for name in (
        "show_ground_detections",
        "show_ground_points",
        "show_birdseye_warp",
        "show_birdseye_stitch",
        "show_birdseye_car",
        "show_detections",
    ):
        sys.modules.pop(name, None)


def test_describe_zone_says_when_the_cut_rule_moved_it(script):
    """The line starts with the zone and says why it was moved closer."""
    detection = Detection("car", 0.75, (10.0, 20.0, 30.0, 40.0), CameraId.FRONT, (0.0, 3.0))
    placed = GroundDetection(detection, 1.0, True, None)
    text = script.describe_zone(ZoneResult(Zone.RED, 1.0, placed, moved_closer_by_cut=True))
    assert text.startswith("RED")
    assert "moved closer: cut at bottom" in text
    assert "distance to car 1.00 m" in text


def test_main_refuses_output_inside_repo(script):
    """Images must never be written inside the repo."""
    out = str(SCRIPTS_DIR.parent / "renders_test")
    args = ["--root", "r", "--config", "c", "--calibration", "a.json", "--out", out]
    assert script.main(args, FixedDetector()) == 1
    assert not Path(out).exists()


def test_main_prints_zones_and_saves_the_image(script, tmp_path, capsys):
    """On the fake dataset each camera's box gets a zone; the zone image is saved."""
    data, config_path, calibration_path, canvas_path = make_fake_dataset(tmp_path, CANVAS_CONFIG)
    vehicle_path = tmp_path / "car.json"
    PROFILE.save(vehicle_path)
    out = tmp_path / "out"
    args = ["--root", str(data), "--config", str(config_path), "--calibration"]
    args += [str(calibration_path), "--canvas", str(canvas_path), "--vehicle", str(vehicle_path)]
    args += ["--index", "0", "--out", str(out)]
    assert script.main(args, FixedDetector()) == 0
    printed = capsys.readouterr().out
    assert "red <= 0.5 m, yellow <= 1.5 m" in printed
    assert printed.count("ground X") == 4
    assert isinstance(cv2.imread(str(out / "zones_0.jpg")), np.ndarray)


def test_out_with_equals_sign_is_used(script, tmp_path):
    """--out=PATH (with "=") is the folder used; without --out the script's own default."""
    args = ["--root", "r", "--config", "c", "--calibration", "a.json"]
    parse_args = script.parse_args  # the D2 script's parser, as show_zones uses it
    parsed = parse_args(args + [f"--out={tmp_path}"], default_out=script.DEFAULT_OUT_DIR)
    assert parsed.out == str(tmp_path)
    assert parse_args(args, default_out=script.DEFAULT_OUT_DIR).out == str(script.DEFAULT_OUT_DIR)


def test_lens_circle_from_the_coverage_config_is_used(script, tmp_path, capsys):
    """With a 10 degree lens circle every box (about 27 degrees off-axis) has no position:
    the script places boxes like the demo (D2 lens circle from --coverage-config)."""
    data, config_path, calibration_path, canvas_path = make_fake_dataset(tmp_path, CANVAS_CONFIG)
    vehicle_path = tmp_path / "car.json"
    PROFILE.save(vehicle_path)
    coverage_path = tmp_path / "coverage.json"
    coverage_path.write_text(
        '{"max_fisheye_angle_deg": 10.0, "image_border_margin_px": 10, '
        '"region_distance_m": 2.0, "cell_size_m": 0.05}',
        encoding="utf-8",
    )
    args = ["--root", str(data), "--config", str(config_path), "--calibration"]
    args += [str(calibration_path), "--canvas", str(canvas_path), "--vehicle", str(vehicle_path)]
    args += ["--coverage-config", str(coverage_path), "--index", "0", "--out", str(tmp_path / "o")]
    assert script.main(args, FixedDetector()) == 0
    printed = capsys.readouterr().out
    assert printed.count("ground X") == 0
    assert printed.count("valid lens area") == 4
