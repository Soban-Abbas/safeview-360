"""Tests for scripts/show_detections.py with a fake detector and a tiny fake dataset."""

import importlib.util
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from fake_dataset import make_fake_dataset
from fake_detector import FakeDetector, black_image
from safeview360.core.types import CameraId
from safeview360.detection.detector import Detection

SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts"


@pytest.fixture
def script(monkeypatch):
    """Import the script as a module; scripts/ goes on the path for its helper imports."""
    monkeypatch.syspath_prepend(str(SCRIPTS_DIR))
    spec = importlib.util.spec_from_file_location(
        "show_detections", SCRIPTS_DIR / "show_detections.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_draw_detections_draws_on_a_copy(script):
    """The box edge is coloured at the right pixels; the raw frame is not changed."""
    image = black_image()
    detection = Detection("car", 0.9, (40.0, 50.0, 100.0, 90.0))
    result = script.draw_detections(image, [detection])
    assert result[70, 40].tolist() == list(script.BOX_COLOUR)
    assert result[90, 70].tolist() == list(script.BOX_COLOUR)
    assert result[70, 70].tolist() == [0, 0, 0]
    assert image.max() == 0


def test_main_refuses_output_inside_repo(script):
    """Dataset images must never be written inside the repo."""
    out = script.REPO_ROOT / "renders_test"
    args = ["--root", "r", "--config", "c", "--out", str(out)]
    assert script.main(args, FakeDetector()) == 1
    assert not out.exists()


def test_main_saves_one_image_per_camera_and_reports_time(script, tmp_path, capsys):
    """With a fake detector: one JPEG per camera and a time summary; YOLO is never imported."""
    data, config_path, _, _ = make_fake_dataset(tmp_path, {})
    out = tmp_path / "out"
    args = ["--root", str(data), "--config", str(config_path), "--index", "0", "--out", str(out)]
    had_ultralytics = "ultralytics" in sys.modules
    assert script.main(args, FakeDetector()) == 0
    assert ("ultralytics" in sys.modules) == had_ultralytics
    for camera_id in CameraId:
        saved = cv2.imread(str(out / f"detections_{camera_id.value}_0.jpg"))
        assert isinstance(saved, np.ndarray)
    printed = capsys.readouterr().out
    assert "nothing" in printed
    assert "(4 frames)" in printed
