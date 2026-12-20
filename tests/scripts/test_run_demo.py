"""Tests for scripts/run_demo.py: option checks, keys and a run on a tiny fake dataset.

No real dataset, no YOLO and no window: a fixed fake detector, --no-window and a video in the
pytest temp folder. The fake dataset gets 4 frames (file names 1000 to 1003).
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
from safeview360.detection.detector import Detection, Detector
from safeview360.vehicle.profile import VehicleProfile

SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts"
SCRIPT_PATH = SCRIPTS_DIR / "run_demo.py"
CANVAS_CONFIG = {"pixels_per_meter": 10, "x_range_m": [-6, 6], "y_range_m": [-8, 8]}
PROFILE = VehicleProfile(
    name="test car",
    length_m=4.0,
    width_m=2.0,
    wheelbase_m=2.4,
    front_overhang_m=0.8,
    rear_overhang_m=0.8,
)
HELPER_SCRIPTS = (
    "demo_window",
    "show_alarm_timeline",
    "show_ground_points",
    "show_birdseye_warp",
    "show_birdseye_stitch",
    "show_birdseye_car",
    "show_detections",
)


class CountingDetector(Detector):
    """Always finds one "car" below the image centre; counts how often it runs."""

    def __init__(self) -> None:
        self.calls = 0

    def detect(self, frame: np.ndarray) -> List[Detection]:
        """Return the same box for every frame."""
        self.calls += 1
        return [Detection("car", 0.9, (70.0, 50.0, 90.0, 80.0))]


@pytest.fixture
def script(monkeypatch):
    """Import the script as a module; scripts/ goes on the path for its helper imports."""
    monkeypatch.syspath_prepend(str(SCRIPTS_DIR))
    spec = importlib.util.spec_from_file_location("run_demo", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    yield module
    for name in HELPER_SCRIPTS:
        sys.modules.pop(name, None)


def four_frame_dataset(tmp_path: Path) -> List[str]:
    """Fake dataset with frames 1000 to 1003; returns the base arguments."""
    data, config_path, calibration_path, canvas_path = make_fake_dataset(tmp_path, CANVAS_CONFIG)
    for folder in data.iterdir():
        for name in ("1001", "1002", "1003"):
            shutil.copy(folder / "img" / "1000.png", folder / "img" / f"{name}.png")
    vehicle_path = tmp_path / "car.json"
    PROFILE.save(vehicle_path)
    args = ["--root", str(data), "--config", str(config_path), "--calibration"]
    args += [str(calibration_path), "--canvas", str(canvas_path)]
    return args + ["--vehicle", str(vehicle_path), "--view-height", "80"]


BASE = ["--root", "r", "--config", "c", "--calibration", "a.json"]


@pytest.mark.parametrize(
    "extra",
    [
        ["--no-window"],  # nothing shown, nothing saved
        ["--video", "out.avi"],  # not mp4
        ["--step", "0"],
        ["--start", "10", "--end", "5"],
        ["--video", "x.mp4", "--fps", "0"],
    ],
)
def test_bad_options_are_refused(script, extra):
    assert script.main(BASE + extra, CountingDetector()) == 1


def test_video_inside_repo_is_refused(script):
    """Videos must never be written inside the repo."""
    video = SCRIPTS_DIR.parent / "renders_test" / "demo.mp4"
    assert script.main(BASE + ["--video", str(video)], CountingDetector()) == 1
    assert not video.parent.exists()


def test_paused_frame_waits_for_a_key(script, monkeypatch):
    """Space pauses (the same frame stays), then d goes on, still paused."""
    keys = iter([ord(" "), ord("d")])
    monkeypatch.setattr(script.cv2, "getWindowProperty", lambda name, prop: 1.0)
    monkeypatch.setattr(script.cv2, "waitKeyEx", lambda delay: next(keys))
    assert script.handle_keys(False) == (False, True)


def test_quit_keys(script, monkeypatch):
    monkeypatch.setattr(script.cv2, "getWindowProperty", lambda name, prop: 1.0)
    monkeypatch.setattr(script.cv2, "waitKeyEx", lambda delay: 27)
    assert script.handle_keys(False) == (True, False)


def test_closed_window_quits_while_paused(script, monkeypatch):
    """Window closed with X while paused: waitKeyEx gives -1 at once; the demo must quit."""
    calls = []

    def no_key(delay):
        calls.append(delay)
        if len(calls) > 3:
            raise AssertionError("spinning: the closed window was not noticed")
        return -1

    monkeypatch.setattr(script.cv2, "waitKeyEx", no_key)
    monkeypatch.setattr(script.cv2, "getWindowProperty", lambda name, prop: 0.0)
    assert script.handle_keys(True) == (True, True)
    assert calls == [0]


def test_run_writes_every_frame_and_detects_every_nth(script, tmp_path, capsys):
    """4 frames, step 2: the detector runs on frames 0 and 2 (4 cameras each); 4 video frames."""
    video = tmp_path / "demo" / "demo.mp4"
    detector = CountingDetector()
    args = four_frame_dataset(tmp_path)
    args += ["--start", "0", "--end", "3", "--step", "2", "--no-window", "--video", str(video)]
    args += ["--fps", "10"]
    assert script.main(args, detector) == 0
    assert detector.calls == 8
    printed = capsys.readouterr().out
    assert "4 frames (2 with the detector)" in printed
    assert str(video.resolve()) in printed
    capture = cv2.VideoCapture(str(video))
    count = 0
    while capture.read()[0]:
        count += 1
    capture.release()
    assert count == 4


def test_end_past_the_data_is_refused(script, tmp_path, capsys):
    """4 frames (0 to 3): --end 10 gives a short message, before any frame or detector run."""
    detector = CountingDetector()
    video = tmp_path / "demo.mp4"
    args = four_frame_dataset(tmp_path)
    args += ["--start", "0", "--end", "10", "--no-window", "--video", str(video)]
    assert script.main(args, detector) == 1
    assert "--end must be at most 3" in capsys.readouterr().err
    assert detector.calls == 0
    assert not video.exists()


@pytest.mark.parametrize(
    "change",
    [
        lambda args: args[: args.index("--root") + 1] + ["no_such_folder"] + args[2:],
        lambda args: args + ["--vehicle", "no_such_car.json"],
        lambda args: args + ["--view-height", "2"],
    ],
)
def test_setup_errors_are_one_short_line(script, tmp_path, capsys, change):
    """A wrong folder, a missing profile or a bad size: return 1 with a message, no traceback."""
    args = change(four_frame_dataset(tmp_path))
    args += ["--start", "0", "--end", "3", "--no-window", "--video", str(tmp_path / "d.mp4")]
    assert script.main(args, CountingDetector()) == 1
    assert capsys.readouterr().err.startswith("Cannot start the demo:")


def test_show_blind_runs(script, tmp_path, capsys):
    """--show-blind builds the blind overlay once and the demo still writes every frame."""
    video = tmp_path / "demo" / "blind.mp4"
    args = four_frame_dataset(tmp_path)
    args += ["--start", "0", "--end", "1", "--step", "1", "--no-window", "--video", str(video)]
    args += ["--fps", "10", "--show-blind"]
    assert script.main(args, CountingDetector()) == 0
    assert "2 frames (2 with the detector)" in capsys.readouterr().out


def test_bad_coverage_config_is_one_short_line(script, tmp_path, capsys):
    """A coverage config with a bad value stops the demo with a short message."""
    bad = tmp_path / "coverage.json"
    bad.write_text(
        '{"max_fisheye_angle_deg": 200, "image_border_margin_px": 10, '
        '"region_distance_m": 2.0, "cell_size_m": 0.05}',
        encoding="utf-8",
    )
    args = four_frame_dataset(tmp_path) + ["--start", "0", "--end", "1", "--no-window"]
    args += ["--video", str(tmp_path / "v.mp4")]
    args += ["--coverage-config", str(bad)]
    assert script.main(args, CountingDetector()) == 1
    assert "Cannot start the demo: Coverage config" in capsys.readouterr().err
