"""Tests for detection/detector_config.py: the shipped config and every kind of bad value."""

import json
from pathlib import Path

import pytest

from safeview360.detection.detector_config import (
    detector_config_from_dict,
    load_detector_config,
)

CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "detection.json"


def _good() -> dict:
    """A small valid config dict; tests change one key."""
    return {
        "weights": "model.pt",
        "input_size_px": 320,
        "confidence_threshold": 0.5,
        "classes": ["car"],
    }


def test_shipped_config_is_valid_and_cpu_only():
    """configs/detection.json loads, runs on the CPU and keeps the classes of the spec."""
    config = load_detector_config(CONFIG_PATH)
    assert config.device == "cpu"
    assert set(config.classes) == {"person", "bicycle", "car", "motorcycle", "bus", "truck"}


def test_weights_path_does_not_depend_on_the_current_folder(monkeypatch, tmp_path):
    """The weights stay in data/models of the repo, wherever the program is started."""
    monkeypatch.chdir(tmp_path)
    expected = CONFIG_PATH.parents[1] / "data" / "models" / "yolov8s.pt"
    assert Path(load_detector_config(CONFIG_PATH).weights) == expected


def test_absolute_weights_path_is_kept(tmp_path):
    """A full path in the config is used as it is."""
    weights = tmp_path / "models" / "my.pt"
    config_path = tmp_path / "detection.json"
    config_path.write_text(json.dumps({**_good(), "weights": str(weights)}), encoding="utf-8")
    assert Path(load_detector_config(config_path).weights) == weights.resolve()


def test_device_defaults_to_cpu_and_notes_are_ignored():
    """The key "device" may be left out; keys starting with "_" are comments."""
    config = detector_config_from_dict({**_good(), "_note": "hello"})
    assert config.device == "cpu"
    assert config.classes == ("car",)


@pytest.mark.parametrize(
    "key, value",
    [
        ("weights", ""),
        ("weights", 5),
        ("input_size_px", 0),
        ("input_size_px", 330),
        ("input_size_px", 320.0),
        ("input_size_px", True),
        ("confidence_threshold", -0.1),
        ("confidence_threshold", 1.1),
        ("confidence_threshold", "high"),
        ("confidence_threshold", float("nan")),
        ("classes", []),
        ("classes", "car"),
        ("classes", [1]),
        ("device", ""),
        ("device", 0),
    ],
)
def test_bad_value_names_the_key(key, value):
    """Every bad value is refused and the message says which setting is wrong."""
    with pytest.raises(ValueError, match=key):
        detector_config_from_dict({**_good(), key: value})


def test_missing_and_unknown_keys_are_refused():
    """A missing or misspelled key is an error, not a silent default."""
    data = _good()
    del data["classes"]
    with pytest.raises(ValueError, match="classes"):
        detector_config_from_dict(data)
    with pytest.raises(ValueError, match="confidence"):
        detector_config_from_dict({**_good(), "confidence": 0.5})


def test_ground_distance_key_is_left_for_task_d2():
    """max_ground_distance_m belongs to ground_position.py; the detector must not reject it."""
    config = detector_config_from_dict({**_good(), "max_ground_distance_m": 20.0})
    assert config.weights == "model.pt"
