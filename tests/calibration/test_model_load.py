"""Tests for CalibrationFile.load: errors in the JSON structure of the file.

All data here is small and fake. No dataset is needed.
"""

import json
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pytest

from safeview360.calibration.model import CalibrationError, CalibrationFile
from safeview360.core.types import CameraId


def fake_camera_entry() -> Dict[str, Any]:
    """One valid camera entry, as it looks in the JSON file."""
    return {
        "lens_model": "fisheye",
        "image_size": [1280, 960],
        "K": [[330.0, 0.0, 640.0], [0.0, 330.0, 480.0], [0.0, 0.0, 1.0]],
        "D": [0.08, -0.02, 0.003, -0.0005],
        "T_vehicle_camera": [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 2.3],
            [0.0, -1.0, 0.0, 0.6],
            [0.0, 0.0, 0.0, 1.0],
        ],
    }


def fake_file_data() -> Dict[str, Any]:
    """A valid calibration file as a dict (all four cameras use the same fake entry)."""
    cameras = {name: fake_camera_entry() for name in ("front", "back", "left", "right")}
    return {"schema_version": 1, "description": "fake", "cameras": cameras}


def write_json(tmp_path: Path, data: Dict[str, Any]) -> Path:
    """Write data to calib.json in tmp_path and return the path."""
    path = tmp_path / "calib.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_load_valid_file(tmp_path: Path):
    """The fake file data loads without error."""
    calib = CalibrationFile.load(write_json(tmp_path, fake_file_data()))
    assert calib.description == "fake"


def test_load_unsupported_schema_version(tmp_path: Path):
    """A file from a newer format version gets the schema_version error first."""
    data = fake_file_data()
    data["schema_version"] = 2
    with pytest.raises(CalibrationError, match="Unsupported schema_version 2"):
        CalibrationFile.load(write_json(tmp_path, data))


def test_load_unknown_camera_name(tmp_path: Path):
    """A camera name that is not a CameraId is rejected."""
    data = fake_file_data()
    data["cameras"]["roof"] = fake_camera_entry()
    with pytest.raises(CalibrationError, match='Unknown camera "roof"'):
        CalibrationFile.load(write_json(tmp_path, data))


def test_load_missing_camera_key(tmp_path: Path):
    """A camera entry without "D" is rejected and the message names the key."""
    data = fake_file_data()
    del data["cameras"]["left"]["D"]
    with pytest.raises(CalibrationError, match=r"left.*missing key\(s\) \['D'\]"):
        CalibrationFile.load(write_json(tmp_path, data))


def test_load_ragged_matrix(tmp_path: Path):
    """A K with a short row cannot become a matrix and gives a clear error."""
    data = fake_file_data()
    data["cameras"]["front"]["K"][1] = [0.0, 330.0]
    with pytest.raises(CalibrationError, match="front.*K must be a list of numbers"):
        CalibrationFile.load(write_json(tmp_path, data))


def test_example_file_in_configs_is_valid():
    """configs/calibration_example.json loads, and each camera is on the right side of the car.

    Vehicle frame: X right, Y forward. Column 3 of T is the camera position in meters.
    """
    repo_root = Path(__file__).resolve().parents[2]
    calib = CalibrationFile.load(repo_root / "configs" / "calibration_example.json")
    position = {cam_id.value: cam.T_vehicle_camera[:3, 3] for cam_id, cam in calib.cameras.items()}
    assert position["front"][1] > 0
    assert position["back"][1] < 0
    assert position["left"][0] < 0
    assert position["right"][0] > 0


def test_load_missing_schema_version(tmp_path: Path):
    """A file without schema_version is rejected."""
    data = fake_file_data()
    del data["schema_version"]
    with pytest.raises(CalibrationError, match='missing "schema_version"'):
        CalibrationFile.load(write_json(tmp_path, data))


@pytest.mark.parametrize("bad_version", ["1", True, 1.0])
def test_load_schema_version_not_whole_number(tmp_path: Path, bad_version: Any):
    """schema_version "1", true or 1.0 is not a whole number and is rejected."""
    data = fake_file_data()
    data["schema_version"] = bad_version
    with pytest.raises(CalibrationError, match="schema_version must be a whole number"):
        CalibrationFile.load(write_json(tmp_path, data))


def test_load_unknown_top_level_key(tmp_path: Path):
    """A misspelled top-level key is rejected instead of silently ignored."""
    data = fake_file_data()
    data["camera"] = {}
    with pytest.raises(
        CalibrationError, match=r"Unknown key\(s\) in calibration file: \['camera'\]"
    ):
        CalibrationFile.load(write_json(tmp_path, data))


def test_load_unknown_camera_key(tmp_path: Path):
    """A misspelled key inside a camera entry is rejected."""
    data = fake_file_data()
    data["cameras"]["back"]["distortion"] = [0.0, 0.0, 0.0, 0.0]
    with pytest.raises(CalibrationError, match=r"back.*unknown key\(s\) \['distortion'\]"):
        CalibrationFile.load(write_json(tmp_path, data))


def test_load_description_not_text(tmp_path: Path):
    """description must be text."""
    data = fake_file_data()
    data["description"] = 5
    with pytest.raises(CalibrationError, match='"description" must be text'):
        CalibrationFile.load(write_json(tmp_path, data))


def test_load_cameras_not_an_object(tmp_path: Path):
    """cameras must be a JSON object, not a list."""
    data = fake_file_data()
    data["cameras"] = [fake_camera_entry()]
    with pytest.raises(CalibrationError, match='"cameras" must be an object'):
        CalibrationFile.load(write_json(tmp_path, data))


def test_load_camera_entry_not_an_object(tmp_path: Path):
    """One camera entry must be a JSON object, not a list."""
    data = fake_file_data()
    data["cameras"]["right"] = [1, 2, 3]
    with pytest.raises(CalibrationError, match='"right": entry must be a JSON object'):
        CalibrationFile.load(write_json(tmp_path, data))


def test_load_image_size_float(tmp_path: Path):
    """image_size 1280.0 in the file is rejected: sizes are whole pixels."""
    data = fake_file_data()
    data["cameras"]["front"]["image_size"] = [1280.0, 960]
    with pytest.raises(CalibrationError, match="positive whole numbers"):
        CalibrationFile.load(write_json(tmp_path, data))


def test_worked_example_in_docs_is_correct():
    """The worked example in docs/modules/B-calibration.md: the example front camera maps
    p_cam = (0, 0, 1), one meter in front of the lens, to p_vehicle = (0, 3.3, 0.6)."""
    repo_root = Path(__file__).resolve().parents[2]
    calib = CalibrationFile.load(repo_root / "configs" / "calibration_example.json")
    T = calib.cameras[CameraId.FRONT].T_vehicle_camera
    p_vehicle = T @ np.array([0.0, 0.0, 1.0, 1.0])
    assert np.allclose(p_vehicle[:3], [0.0, 3.3, 0.6])
