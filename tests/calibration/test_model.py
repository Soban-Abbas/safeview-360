"""Tests for calibration/model.py: CalibrationFile save, load and validate.

All data here is small and fake. No dataset is needed.
"""

from pathlib import Path

import numpy as np
import pytest

from safeview360.calibration.model import CalibrationError, CalibrationFile, CameraCalibration
from safeview360.core.types import CameraId


def make_pose(yaw: float, x: float, y: float, z: float) -> np.ndarray:
    """Build a valid 4x4 rigid transform: a rotation of `yaw` radians about Z plus a shift."""
    c = np.cos(yaw)
    s = np.sin(yaw)
    T = np.eye(4)
    T[:3, :3] = [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
    T[:3, 3] = [x, y, z]
    return T


def make_camera(yaw: float = 0.3) -> CameraCalibration:
    """A fake but valid fisheye camera."""
    return CameraCalibration(
        lens_model="fisheye",
        K=np.array([[330.5, 0.0, 640.25], [0.0, 331.75, 480.5], [0.0, 0.0, 1.0]]),
        D=np.array([0.08, -0.02, 0.003, -0.0005]),
        image_size=(1280, 960),
        T_vehicle_camera=make_pose(yaw, 0.1, 2.3, 0.65),
    )


def make_calibration() -> CalibrationFile:
    """A fake but valid calibration with all four cameras (different poses)."""
    cameras = {cam_id: make_camera(yaw=0.4 * i) for i, cam_id in enumerate(CameraId)}
    return CalibrationFile(cameras=cameras, description="fake test calibration")


def test_round_trip_save_load_gives_same_data(tmp_path: Path):
    """Saving and loading again gives exactly the same numbers and fields."""
    original = make_calibration()
    path = tmp_path / "calib.json"
    original.save(path)
    loaded = CalibrationFile.load(path)

    assert loaded.schema_version == original.schema_version
    assert loaded.description == original.description
    assert set(loaded.cameras) == set(original.cameras)
    for cam_id, cam in original.cameras.items():
        other = loaded.cameras[cam_id]
        assert other.lens_model == cam.lens_model
        assert other.image_size == cam.image_size
        assert np.array_equal(other.K, cam.K)
        assert np.array_equal(other.D, cam.D)
        assert np.array_equal(other.T_vehicle_camera, cam.T_vehicle_camera)


def test_valid_calibration_passes_validate():
    """The fake calibration is valid, so validate() raises nothing."""
    make_calibration().validate()


def test_missing_camera_is_an_error():
    """A calibration without the LEFT camera is rejected and the message names it."""
    calib = make_calibration()
    del calib.cameras[CameraId.LEFT]
    with pytest.raises(CalibrationError, match="missing camera.*left"):
        calib.validate()


def test_k_wrong_shape_is_an_error():
    """K must be 3x3; a 2x3 matrix is rejected."""
    calib = make_calibration()
    calib.cameras[CameraId.FRONT].K = np.array([[330.0, 0.0, 640.0], [0.0, 330.0, 480.0]])
    with pytest.raises(CalibrationError, match="front.*K must be 3x3"):
        calib.validate()


def test_k_non_positive_focal_length_is_an_error():
    """A focal length of 0 or less is rejected."""
    calib = make_calibration()
    calib.cameras[CameraId.FRONT].K[1, 1] = -5.0
    with pytest.raises(CalibrationError, match="focal lengths in K must be positive"):
        calib.validate()


def test_k_not_invertible_is_an_error():
    """A K whose first two rows have the same first two numbers has determinant 0."""
    calib = make_calibration()
    calib.cameras[CameraId.FRONT].K[:2, :2] = [[330.0, 330.0], [330.0, 330.0]]
    with pytest.raises(CalibrationError, match="K is not invertible"):
        calib.validate()


def test_unknown_lens_model_is_an_error():
    """Only "fisheye" and "pinhole" are allowed."""
    calib = make_calibration()
    calib.cameras[CameraId.BACK].lens_model = "omni"
    with pytest.raises(CalibrationError, match='back.*unknown lens_model "omni"'):
        calib.validate()


def test_fisheye_wrong_distortion_length_is_an_error():
    """A fisheye camera needs exactly 4 distortion values; 5 is rejected."""
    calib = make_calibration()
    calib.cameras[CameraId.BACK].D = np.zeros(5)
    with pytest.raises(CalibrationError, match="fisheye.*length 4, got length 5"):
        calib.validate()


def test_pinhole_wrong_distortion_length_is_an_error():
    """A pinhole camera accepts 4, 5, 8, 12 or 14 values; 3 is rejected, 5 is fine."""
    calib = make_calibration()
    calib.cameras[CameraId.BACK].lens_model = "pinhole"
    calib.cameras[CameraId.BACK].D = np.zeros(5)
    calib.validate()
    calib.cameras[CameraId.BACK].D = np.zeros(3)
    with pytest.raises(CalibrationError, match="pinhole.*got length 3"):
        calib.validate()


def test_pose_wrong_shape_is_an_error():
    """T_vehicle_camera must be 4x4; a 3x4 matrix is rejected."""
    calib = make_calibration()
    calib.cameras[CameraId.RIGHT].T_vehicle_camera = np.eye(4)[:3]
    with pytest.raises(CalibrationError, match="right.*T_vehicle_camera must be 4x4"):
        calib.validate()


def test_pose_wrong_last_row_is_an_error():
    """The last row of T must be 0 0 0 1."""
    calib = make_calibration()
    calib.cameras[CameraId.RIGHT].T_vehicle_camera[3] = [0.0, 0.0, 1.0, 1.0]
    with pytest.raises(CalibrationError, match=r"last row .* must be \[0, 0, 0, 1\]"):
        calib.validate()


def test_pose_scaled_rotation_is_an_error():
    """A rotation part scaled by 2 is not orthonormal and is rejected."""
    calib = make_calibration()
    calib.cameras[CameraId.RIGHT].T_vehicle_camera[:3, :3] *= 2.0
    with pytest.raises(CalibrationError, match="not orthonormal"):
        calib.validate()


def test_pose_mirror_rotation_is_an_error():
    """A mirror (det(R) = -1) is orthonormal but not a rotation, so it is rejected."""
    calib = make_calibration()
    calib.cameras[CameraId.RIGHT].T_vehicle_camera[:3, 0] *= -1.0
    with pytest.raises(CalibrationError, match="mirror"):
        calib.validate()


def test_unsupported_schema_version_is_an_error():
    """A schema_version this code does not know is rejected."""
    calib = make_calibration()
    calib.schema_version = 99
    with pytest.raises(CalibrationError, match="Unsupported schema_version 99"):
        calib.validate()


def test_bad_image_size_is_an_error():
    """image_size must be two positive whole numbers."""
    calib = make_calibration()
    calib.cameras[CameraId.FRONT].image_size = (1280, 0)
    with pytest.raises(CalibrationError, match="image_size values must be positive"):
        calib.validate()


def test_save_refuses_invalid_calibration(tmp_path: Path):
    """save() validates first, so a broken calibration never reaches the disk."""
    calib = make_calibration()
    calib.cameras[CameraId.FRONT].K[0, 0] = 0.0
    path = tmp_path / "calib.json"
    with pytest.raises(CalibrationError):
        calib.save(path)
    assert not path.exists()


def test_saved_file_has_one_matrix_row_per_line(tmp_path: Path):
    """In the saved text, the last row of T is on one line (readable by a human)."""
    path = tmp_path / "calib.json"
    make_calibration().save(path)
    assert "[0.0, 0.0, 0.0, 1.0]" in path.read_text(encoding="utf-8")


def test_pose_rotation_rounded_to_4_decimals_passes():
    """A rotation written with only 4 decimals (like some dataset files) is still accepted."""
    calib = make_calibration()
    T = calib.cameras[CameraId.FRONT].T_vehicle_camera
    T[:3, :3] = np.round(T[:3, :3], 4)
    calib.validate()


def test_k_wrong_last_row_is_an_error():
    """The last row of K must be exactly 0 0 1."""
    calib = make_calibration()
    calib.cameras[CameraId.FRONT].K[2] = [0.0, 0.0, 2.0]
    with pytest.raises(CalibrationError, match=r"last row of K must be \[0, 0, 1\]"):
        calib.validate()


@pytest.mark.parametrize("field", ["K", "D", "T_vehicle_camera"])
def test_nan_in_matrix_is_an_error(field: str):
    """A NaN anywhere in K, D or T is rejected and the message names the field."""
    calib = make_calibration()
    getattr(calib.cameras[CameraId.LEFT], field)[0] = np.nan
    with pytest.raises(CalibrationError, match=f"left.*{field} contains NaN"):
        calib.validate()


def test_distortion_not_flat_is_an_error():
    """D must be a flat list, not a 2x2 matrix."""
    calib = make_calibration()
    calib.cameras[CameraId.LEFT].D = np.zeros((2, 2))
    with pytest.raises(CalibrationError, match="D must be a flat list"):
        calib.validate()


def test_image_size_wrong_length_is_an_error():
    """image_size must have exactly 2 values."""
    calib = make_calibration()
    calib.cameras[CameraId.LEFT].image_size = (1280, 960, 3)
    with pytest.raises(CalibrationError, match=r"image_size must be \[width, height\]"):
        calib.validate()


def test_image_size_float_is_an_error():
    """1280.0 is not a whole number type, so it is rejected."""
    calib = make_calibration()
    calib.cameras[CameraId.LEFT].image_size = (1280.0, 960)
    with pytest.raises(CalibrationError, match="positive whole numbers"):
        calib.validate()
