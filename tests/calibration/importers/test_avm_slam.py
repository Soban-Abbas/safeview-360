"""Tests for calibration/importers/avm_slam.py, with a tiny fake stitch.json.

The fake file has the same format as the real one. Its Extrinsics are BUILT here from known
camera positions (the ones measured on the real file in task B2) and viewing directions, written
camera-from-vehicle like the dataset. The importer must give those positions back.
No dataset is needed.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from safeview360.calibration.importers.avm_slam import (
    import_stitch_dict,
    import_stitch_json,
    t_vehicle_camera_from_extrinsics,
)
from safeview360.calibration.model import CalibrationError, CalibrationFile
from safeview360.core.types import CameraId

# Camera positions in our vehicle frame (X right, Y forward, Z up, meters), rounded from the
# stage 1 report on the real stitch.json.
POSITIONS = {
    "left": (-1.05, 0.57, 1.14),
    "front": (0.00, 2.42, 0.61),
    "right": (1.03, 0.56, 1.17),
    "back": (-0.05, -2.36, 1.10),
}
# Viewing direction of each camera (outward and tilted down), vehicle frame.
LOOKS_ALONG = {
    "left": (-0.76, 0.0, -0.65),
    "front": (0.0, 0.94, -0.33),
    "right": (0.78, 0.0, -0.63),
    "back": (0.0, -0.82, -0.58),
}
CAM_ID = {"left": 0, "front": 1, "right": 2, "back": 3}
ORI_K = [327.5, 0.0, 639.5, 0.0, 327.5, 479.5, 0.0, 0.0, 1.0]
DISTORTION = [0.12, -0.03, 0.007, -0.001]
TOLERANCE_M = 0.01


def camera_from_vehicle_numbers(position, looks_along) -> list:
    """Build the 12 Extrinsics numbers (camera-from-vehicle, row-major) for a camera pose.

    Camera axes in the vehicle frame (OpenCV): z = viewing direction, x = right = z cross up,
    y = down = z cross x. These are the columns of R_vehicle_camera. The dataset stores the
    inverse: R = R_vehicle_camera^T, t = -R @ position.
    """
    forward = np.asarray(looks_along, dtype=float)
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    R = np.column_stack([right, down, forward]).T
    t = -R @ np.asarray(position, dtype=float)
    return np.hstack([R, t[:, None]]).ravel().tolist()


def make_stitch() -> dict:
    """A tiny fake stitch.json with four cameras, in the dataset's format."""
    cam_params = []
    for name, cam_id in CAM_ID.items():
        cam_params.append(
            {
                "Distortion": DISTORTION,
                "Extrinsics": camera_from_vehicle_numbers(POSITIONS[name], LOOKS_ALONG[name]),
                "Intrinsics": [100.0, 0.0, 639.5, 0.0, 100.0, 479.5, 0.0, 0.0, 1.0],
                "VisualEnd": 7.0,
                "VisualStart": 1.0,
                "camId": cam_id,
                "camInfo": name,
                "oriIntrinsics": ORI_K,
            }
        )
    return {
        "camParams": cam_params,
        "carInfo": [{"carLength": 4.8, "carWidth": 1.9}],
        "inputCfg": [{"isUndistort": 0, "rgbImgH": 960, "rgbImgW": 1280}],
    }


def test_camera_positions_match_the_report():
    calib = import_stitch_dict(make_stitch())
    for name, expected in POSITIONS.items():
        position = calib.cameras[CameraId(name)].T_vehicle_camera[:3, 3]
        assert position == pytest.approx(expected, abs=TOLERANCE_M), name


def test_each_camera_is_on_its_own_side_and_above_ground():
    cameras = import_stitch_dict(make_stitch()).cameras
    assert cameras[CameraId.FRONT].T_vehicle_camera[1, 3] > 2.0
    assert cameras[CameraId.BACK].T_vehicle_camera[1, 3] < -2.0
    assert cameras[CameraId.LEFT].T_vehicle_camera[0, 3] < -0.9
    assert cameras[CameraId.RIGHT].T_vehicle_camera[0, 3] > 0.9
    for cam in cameras.values():
        assert cam.T_vehicle_camera[2, 3] > 0


def test_each_camera_looks_outward_and_down():
    cameras = import_stitch_dict(make_stitch()).cameras
    # Column 3 of the rotation = camera z axis (viewing direction) in the vehicle frame.
    assert cameras[CameraId.FRONT].T_vehicle_camera[1, 2] > 0
    assert cameras[CameraId.BACK].T_vehicle_camera[1, 2] < 0
    assert cameras[CameraId.LEFT].T_vehicle_camera[0, 2] < 0
    assert cameras[CameraId.RIGHT].T_vehicle_camera[0, 2] > 0
    for cam in cameras.values():
        assert cam.T_vehicle_camera[2, 2] < 0


def test_lens_values_are_copied():
    cam = import_stitch_dict(make_stitch()).cameras[CameraId.FRONT]
    assert cam.lens_model == "fisheye"
    assert cam.K.tolist() == [[327.5, 0.0, 639.5], [0.0, 327.5, 479.5], [0.0, 0.0, 1.0]]
    assert cam.D.tolist() == DISTORTION
    assert tuple(cam.image_size) == (1280, 960)


def test_inverse_undoes_the_dataset_transform():
    numbers = camera_from_vehicle_numbers(POSITIONS["left"], LOOKS_ALONG["left"])
    matrix = np.asarray(numbers).reshape(3, 4)
    p_vehicle = np.array([1.5, -2.0, 0.3])
    p_cam = matrix[:, :3] @ p_vehicle + matrix[:, 3]
    T = t_vehicle_camera_from_extrinsics(numbers)
    assert (T @ np.append(p_cam, 1.0))[:3] == pytest.approx(p_vehicle)


def test_cam_info_that_disagrees_with_cam_id_is_an_error():
    data = make_stitch()
    data["camParams"][0]["camInfo"] = "front"
    with pytest.raises(CalibrationError, match="camInfo"):
        import_stitch_dict(data)


def test_unknown_cam_id_is_an_error():
    data = make_stitch()
    data["camParams"][0]["camId"] = 7
    with pytest.raises(CalibrationError, match="Unknown camId"):
        import_stitch_dict(data)


def test_missing_camera_is_an_error():
    data = make_stitch()
    data["camParams"].pop()
    with pytest.raises(CalibrationError, match="missing camera"):
        import_stitch_dict(data)


def test_missing_key_is_an_error():
    data = make_stitch()
    del data["camParams"][1]["Extrinsics"]
    with pytest.raises(CalibrationError, match="Extrinsics"):
        import_stitch_dict(data)


def test_duplicate_cam_id_is_an_error():
    data = make_stitch()
    data["camParams"][1]["camId"] = 0
    data["camParams"][1]["camInfo"] = "left"
    with pytest.raises(CalibrationError, match="appears twice"):
        import_stitch_dict(data)


@pytest.mark.parametrize("key", ["inputCfg", "camParams"])
def test_missing_input_cfg_or_cam_params_is_an_error(key: str):
    data = make_stitch()
    del data[key]
    with pytest.raises(CalibrationError, match="inputCfg"):
        import_stitch_dict(data)


def test_extrinsics_without_12_numbers_is_an_error():
    data = make_stitch()
    data["camParams"][0]["Extrinsics"] = data["camParams"][0]["Extrinsics"][:11]
    with pytest.raises(CalibrationError, match="12 numbers"):
        import_stitch_dict(data)


def test_import_from_file_then_save_and_load(tmp_path: Path):
    stitch_path = tmp_path / "stitch.json"
    stitch_path.write_text(json.dumps(make_stitch()), encoding="utf-8")
    calib = import_stitch_json(stitch_path)
    out_path = tmp_path / "calibration.json"
    calib.save(out_path)
    loaded = CalibrationFile.load(out_path)
    front = loaded.cameras[CameraId.FRONT].T_vehicle_camera
    assert front[:3, 3] == pytest.approx(POSITIONS["front"], abs=TOLERANCE_M)
