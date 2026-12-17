"""Tests for detection/yolo_detector.py with a fake model: no Ultralytics and no weights needed.

The last test uses the real model. It is skipped when Ultralytics or the weights file is
missing (always the case in CI), and it never downloads anything.
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from fake_detector import black_image
from safeview360.detection.detector_config import DetectorConfig, load_detector_config
from safeview360.detection.yolo_detector import YoloDetector, class_ids_for, load_yolo_model

REPO_ROOT = Path(__file__).resolve().parents[2]
NAMES = {0: "person", 1: "bicycle", 2: "car"}
CONFIG = DetectorConfig("fake.pt", 320, 0.4, ("car", "person"))


class FakeYoloModel:
    """Looks like an Ultralytics model: has `names` and `predict`, and remembers the call."""

    names = NAMES

    def __init__(self, rows_per_frame):
        """rows_per_frame: for each frame, rows of left, top, right, bottom, confidence, class."""
        self.rows_per_frame = rows_per_frame
        self.calls = []

    def predict(self, frames, **settings):
        """Return the prepared rows in the same shape as Ultralytics results."""
        self.calls.append((frames, settings))
        tables = [np.array(rows, dtype=float).reshape(-1, 6) for rows in self.rows_per_frame]
        return [SimpleNamespace(boxes=SimpleNamespace(data=table)) for table in tables]


def test_detect_gives_plain_python_values():
    """A result row becomes a Detection with the class name and normal numbers."""
    model = FakeYoloModel([[[10, 20, 50, 60, 0.75, 2]]])
    detections = YoloDetector(CONFIG, model).detect(black_image())
    assert len(detections) == 1
    assert detections[0].label == "car"
    assert detections[0].confidence == 0.75
    assert detections[0].box_xyxy == (10.0, 20.0, 50.0, 60.0)
    assert type(detections[0].confidence) is float


def test_settings_of_the_config_reach_the_model():
    """Size, threshold, classes and device come from the config, not from the code."""
    model = FakeYoloModel([[]])
    assert YoloDetector(CONFIG, model).detect(black_image()) == []
    settings = model.calls[0][1]
    assert settings["imgsz"] == 320
    assert settings["conf"] == 0.4
    assert settings["classes"] == [2, 0]
    assert settings["device"] == "cpu"


def test_detect_batch_is_one_model_call_in_order():
    """Several frames go to the model together and results keep their order."""
    model = FakeYoloModel([[], [[1, 2, 3, 4, 0.9, 0]]])
    results = YoloDetector(CONFIG, model).detect_batch([black_image(), black_image()])
    assert len(model.calls) == 1
    assert results[0] == []
    assert results[1][0].label == "person"


def test_no_frames_means_no_model_call():
    """An empty batch is answered without asking the model."""
    model = FakeYoloModel([])
    assert YoloDetector(CONFIG, model).detect_batch([]) == []
    assert model.calls == []


@pytest.mark.parametrize(
    "bad_frame",
    [
        np.zeros((120, 160), dtype=np.uint8),
        np.zeros((120, 160, 4), dtype=np.uint8),
        np.zeros((120, 160, 3), dtype=np.float32),
        np.zeros((0, 160, 3), dtype=np.uint8),
        None,
    ],
    ids=["grey", "4 channels", "float", "empty", "None"],
)
def test_bad_frame_is_refused_before_the_model(bad_frame):
    """A wrong frame must be an error, never "nothing found", also inside a batch."""
    model = FakeYoloModel([[], []])
    with pytest.raises(ValueError, match="Frame must"):
        YoloDetector(CONFIG, model).detect_batch([black_image(), bad_frame])
    assert model.calls == []


def test_unknown_class_name_is_refused():
    """A typo in the config must not silently switch a class off."""
    with pytest.raises(ValueError, match="persn"):
        class_ids_for(NAMES, ["car", "persn"])


def test_missing_ultralytics_tells_how_to_install(monkeypatch):
    """Without the package the error message contains the install command."""
    monkeypatch.setitem(sys.modules, "ultralytics", None)  # makes the import fail
    with pytest.raises(ImportError, match=r"\.\[detection\]"):
        load_yolo_model("yolov8s.pt")


def test_failed_download_tells_what_to_do(monkeypatch):
    """Without internet the error says where to get the file and where to save it."""

    def offline(weights):
        raise ConnectionError("offline")

    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(YOLO=offline))
    with pytest.raises(ConnectionError, match="ultralytics/assets.*models/yolov8s.pt"):
        load_yolo_model("models/yolov8s.pt")


def test_real_model_finds_nothing_in_a_black_image():
    """The real weights load and run; skipped if they are not on this computer."""
    config = load_detector_config(REPO_ROOT / "configs" / "detection.json")
    weights = REPO_ROOT / config.weights
    if not weights.exists():
        pytest.skip("YOLO weights are not downloaded")
    pytest.importorskip("ultralytics")
    real = DetectorConfig(str(weights), 320, config.confidence_threshold, config.classes)
    assert YoloDetector(real).detect(black_image()) == []
