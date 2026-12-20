"""Tests for scripts/show_alarm_timeline.py: text lines and a run on a tiny fake dataset.

No real dataset and no YOLO: a fixed fake detector always reports one box per camera. The fake
dataset gets 4 frames (file names 1000 to 1003, so 1 ns apart: only the order matters here).
"""

import importlib.util
import shutil
import sys
from pathlib import Path
from typing import List

import cv2
import numpy as np
import pytest

from fake_dataset import make_fake_dataset
from safeview360.core.types import CameraId
from safeview360.detection.alarm import AlarmLevel, AlarmState
from safeview360.detection.detector import Detection, Detector
from safeview360.detection.ground_position import REASON_NO_CAMERA, GroundDetection
from safeview360.detection.zones import Zone, ZoneResult
from safeview360.vehicle.profile import VehicleProfile
from safeview360.vehicle.zone_distances import ZoneDistances

SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts"
SCRIPT_PATH = SCRIPTS_DIR / "show_alarm_timeline.py"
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
    spec = importlib.util.spec_from_file_location("show_alarm_timeline", SCRIPT_PATH)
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


def four_frame_dataset(tmp_path: Path, profile: VehicleProfile) -> List[str]:
    """Fake dataset with frames 1000 to 1003 and the given car; returns the base arguments."""
    data, config_path, calibration_path, canvas_path = make_fake_dataset(tmp_path, CANVAS_CONFIG)
    for folder in data.iterdir():
        for name in ("1001", "1002", "1003"):
            shutil.copy(folder / "img" / "1000.png", folder / "img" / f"{name}.png")
    vehicle_path = tmp_path / "car.json"
    profile.save(vehicle_path)
    args = ["--root", str(data), "--config", str(config_path), "--calibration"]
    args += [str(calibration_path), "--canvas", str(canvas_path)]
    return args + ["--vehicle", str(vehicle_path)]


def test_describe_state_lists_level_reason_and_fault(script):
    """ALARM with its reason, and the fault camera."""
    detection = Detection("car", 0.9, (1.0, 2.0, 3.0, 4.0), CameraId.FRONT, (0.0, 2.3))
    red = ZoneResult(Zone.RED, 0.3, GroundDetection(detection, 0.3, False, None))
    anonymous = Detection("car", 0.9, (1.0, 2.0, 3.0, 4.0))  # no camera id
    no_camera = GroundDetection(anonymous, None, False, REASON_NO_CAMERA)
    fault = ZoneResult(Zone.FAULT, None, no_camera)
    state = AlarmState(5, AlarmLevel.ALARM, red, 5, None, (fault,))
    text = script.describe_state(state)
    assert text.startswith("ALARM")
    assert "front car RED 0.30 m" in text
    assert "SYSTEM FAULT" in text and "no camera" in text


def test_main_refuses_output_inside_repo(script):
    """Images must never be written inside the repo."""
    out = str(SCRIPTS_DIR.parent / "renders_test")
    args = ["--root", "r", "--config", "c", "--calibration", "a.json", "--out", out]
    assert script.main(args, FixedDetector()) == 1
    assert not Path(out).exists()


def test_main_without_near_objects_stays_off(script, tmp_path, capsys):
    """Tiny zones (red 0.1 m, yellow 0.2 m): the boxes (0.37 m and more) are GREEN: always OFF."""
    small_zones = VehicleProfile(**{**PROFILE.__dict__, "zones": ZoneDistances(0.1, 0.2)})
    args = four_frame_dataset(tmp_path, small_zones)
    args += ["--start", "0", "--end", "3", "--step", "1", "--no-images"]
    assert script.main(args, FixedDetector()) == 0
    printed = capsys.readouterr().out
    assert "ALARM" not in printed and "WARNING" not in printed
    assert "4 frames in" in printed


def test_main_alarm_turns_on_after_two_red_frames(script, tmp_path, capsys):
    """Default zones: the fake boxes are RED (0.37 m); OFF, then ALARM from the 2nd frame."""
    out = tmp_path / "out"
    args = four_frame_dataset(tmp_path, PROFILE)
    args += ["--start", "0", "--end", "3", "--step", "1", "--out", str(out)]
    assert script.main(args, FixedDetector()) == 0
    lines = [line for line in capsys.readouterr().out.splitlines() if " t " in line]
    assert [line.split()[4] for line in lines] == ["OFF", "ALARM", "ALARM", "ALARM"]
    assert isinstance(cv2.imread(str(out / "alarm_0_off.jpg")), np.ndarray)
    assert isinstance(cv2.imread(str(out / "alarm_1_alarm.jpg")), np.ndarray)


def _coverage_config(tmp_path: Path, angle_deg: float, margin_px: int) -> str:
    """A coverage config file with the given lens circle and border margin."""
    path = tmp_path / "coverage.json"
    path.write_text(
        f'{{"max_fisheye_angle_deg": {angle_deg}, "image_border_margin_px": {margin_px}, '
        '"region_distance_m": 2.0, "cell_size_m": 0.05}',
        encoding="utf-8",
    )
    return str(path)


def test_lens_circle_from_the_coverage_config_is_used(script, tmp_path, capsys):
    """10 degree lens circle: the RED boxes (about 27 degrees off-axis) get no ground position
    (UNKNOWN, not cut), and UNKNOWN never starts an alarm: always OFF."""
    args = four_frame_dataset(tmp_path, PROFILE)
    args += ["--coverage-config", _coverage_config(tmp_path, 10.0, 10)]
    args += ["--start", "0", "--end", "3", "--step", "1", "--no-images"]
    assert script.main(args, FixedDetector()) == 0
    lines = [line for line in capsys.readouterr().out.splitlines() if " t " in line]
    assert [line.split()[4] for line in lines] == ["OFF", "OFF", "OFF", "OFF"]


def test_blind_region_is_used(script, tmp_path, capsys):
    """Tiny zones make the boxes GREEN (0.37 m), but a 70 px border margin leaves no pixel of
    the 160 x 120 image "seen well", so the whole 2 m region is blind: BLIND gives the ALARM."""
    small_zones = VehicleProfile(**{**PROFILE.__dict__, "zones": ZoneDistances(0.1, 0.2)})
    args = four_frame_dataset(tmp_path, small_zones)
    args += ["--coverage-config", _coverage_config(tmp_path, 95.0, 70)]
    args += ["--start", "0", "--end", "3", "--step", "1", "--no-images"]
    assert script.main(args, FixedDetector()) == 0
    lines = [line for line in capsys.readouterr().out.splitlines() if " t " in line]
    assert [line.split()[4] for line in lines] == ["OFF", "ALARM", "ALARM", "ALARM"]
    assert "blind" in lines[1]
