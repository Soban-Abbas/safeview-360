"""Tests for scripts/show_ground_detections.py: text, dots and a run on a tiny fake dataset.

No real dataset and no YOLO: a fixed fake detector always reports one box.
"""

import importlib.util
import sys
from pathlib import Path
from typing import List

import cv2
import numpy as np
import pytest

from fake_calibration import four_cameras
from fake_dataset import make_fake_dataset
from safeview360.birdseye.canvas import BirdseyeCanvas
from safeview360.core.types import CameraId
from safeview360.detection.detector import Detection, Detector
from safeview360.detection.ground_position import (
    REASON_NO_GROUND_HIT,
    REASON_TOO_FAR,
    GroundDetection,
)
from safeview360.vehicle.profile import VehicleProfile

SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts"
SCRIPT_PATH = SCRIPTS_DIR / "show_ground_detections.py"

# Small canvas: 10 px/m, 12 m x 16 m = 120 x 160 pixels.
CANVAS_CONFIG = {"pixels_per_meter": 10, "x_range_m": [-6, 6], "y_range_m": [-8, 8]}
CANVAS = BirdseyeCanvas(10.0, -6.0, 6.0, -8.0, 8.0)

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
    spec = importlib.util.spec_from_file_location("show_ground_detections", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    yield module
    for name in (
        "show_ground_points",
        "show_birdseye_warp",
        "show_birdseye_stitch",
        "show_birdseye_car",
        "show_detections",
    ):
        sys.modules.pop(name, None)


def _placed(xy, cut=False) -> GroundDetection:
    """A FRONT car detection placed at ground point xy, 1.5 m from the car."""
    detection = Detection("car", 0.75, (10.0, 20.0, 30.0, 40.0), CameraId.FRONT, xy)
    return GroundDetection(detection, 1.5, cut, None)


def test_describe_with_position_and_cut_flag(script):
    """The line shows the ground point, the distance and the cut warning."""
    text = script.describe(_placed((0.5, 3.5), cut=True))
    assert "car 0.75 box (10, 20, 30, 40)" in text
    assert "X +0.50 m, Y +3.50 m" in text
    assert "distance to car 1.50 m" in text
    assert "cut at bottom" in text


def test_describe_without_position_gives_the_reason(script):
    """A detection without a position says why."""
    detection = Detection("person", 0.4, (1.0, 2.0, 3.0, 4.0), CameraId.LEFT)
    text = script.describe(GroundDetection(detection, None, False, REASON_TOO_FAR))
    assert f"no ground position: {REASON_TOO_FAR}" in text
    assert "cut" not in text


def test_dot_lands_on_the_right_canvas_pixel(script):
    """Ground (0.5, 3.5): u = (0.5 + 6) * 10 = 65, v = (8 - 3.5) * 10 = 45."""
    image = np.zeros((160, 120, 3), np.uint8)
    drawn = script.draw_ground_dots(image, CANVAS, {CameraId.FRONT: [_placed((0.5, 3.5))]})
    assert drawn[45, 65].tolist() == list(script.CAMERA_COLOURS[CameraId.FRONT])
    assert image.max() == 0  # the input image is not changed


def test_no_position_and_off_canvas_draw_nothing(script):
    """Detections without a position or outside the canvas leave the image black."""
    detection = Detection("car", 0.5, (1.0, 2.0, 3.0, 4.0), CameraId.BACK)
    missing = GroundDetection(detection, None, False, REASON_TOO_FAR)
    image = np.zeros((160, 120, 3), np.uint8)
    results = {CameraId.BACK: [missing], CameraId.FRONT: [_placed((15.0, 0.0))]}
    assert script.draw_ground_dots(image, CANVAS, results).max() == 0


def test_main_refuses_output_inside_repo(script):
    """Images must never be written inside the repo."""
    out = str(SCRIPTS_DIR.parent / "renders_test")
    args = ["--root", "r", "--config", "c", "--calibration", "a.json", "--out", out]
    assert script.main(args, FixedDetector()) == 1
    assert not Path(out).exists()


def test_main_prints_positions_and_saves_images(script, tmp_path, capsys):
    """On the fake dataset each camera's box gets a ground point; images are saved."""
    data, config_path, calibration_path, canvas_path = make_fake_dataset(tmp_path, CANVAS_CONFIG)
    vehicle_path = tmp_path / "car.json"
    PROFILE.save(vehicle_path)
    out = tmp_path / "out"
    args = ["--root", str(data), "--config", str(config_path), "--calibration"]
    args += [str(calibration_path), "--canvas", str(canvas_path), "--vehicle", str(vehicle_path)]
    args += ["--index", "0", "--out", str(out)]
    assert script.main(args, FixedDetector()) == 0
    printed = capsys.readouterr().out
    assert printed.count("ground X") == 4
    assert isinstance(cv2.imread(str(out / "ground_0.jpg")), np.ndarray)
    for camera_id in CameraId:
        assert isinstance(cv2.imread(str(out / f"raw_{camera_id.value}_0.jpg")), np.ndarray)


def _coverage_config(tmp_path, angle_deg: float) -> str:
    """A coverage config file with the given lens-circle angle (other values as the repo)."""
    path = tmp_path / f"coverage_{angle_deg:g}.json"
    path.write_text(
        f'{{"max_fisheye_angle_deg": {angle_deg}, "image_border_margin_px": 10, '
        '"region_distance_m": 2.0, "cell_size_m": 0.05}',
        encoding="utf-8",
    )
    return str(path)


def test_make_positioner_uses_the_lens_circle(script, tmp_path):
    """Contact pixel (79.5, 79.5) of the fake fisheye is about 27 degrees off the lens axis:
    a 95 degree circle keeps it, a 10 degree circle refuses it (dark ring, like the demo)."""
    detection = Detection("person", 0.7, (70.0, 50.0, 90.0, 80.0), camera=CameraId.FRONT)
    base = ["--root", "r", "--config", "c", "--calibration", "a.json"]
    wide = script.parse_args(base + ["--coverage-config", _coverage_config(tmp_path, 95.0)])
    narrow = script.parse_args(base + ["--coverage-config", _coverage_config(tmp_path, 10.0)])
    calibration = four_cameras("fisheye")
    assert script.make_positioner(wide, calibration, PROFILE).locate(detection).ground_xy_m
    refused = script.make_positioner(narrow, calibration, PROFILE).locate(detection)
    assert refused.no_position_reason == REASON_NO_GROUND_HIT


def test_default_coverage_config_is_the_repo_file(script):
    args = script.parse_args(["--root", "r", "--config", "c", "--calibration", "a.json"])
    assert Path(args.coverage_config).name == "coverage.json"
    assert Path(args.coverage_config).is_file()
