"""Shared fake calibrations for tests (no dataset needed).

A small fake car with 4 cameras tilted down, like real surround cameras, plus helpers to
build camera poses by hand. Used by the geometry tests and the bird's-eye tests, so the
same fake car is not copied into every test file. Found by pytest because pyproject.toml
puts tests/ on the import path (pythonpath = ["tests"]).
"""

import numpy as np

from safeview360.calibration.model import CalibrationFile, CameraCalibration
from safeview360.core.types import CameraId

# Small fake image size (width, height) in pixels.
SMALL_SIZE = (160, 120)

# Fake lenses for the small image.
FISHEYE_K = np.array([[41.0, 0.0, 79.5], [0.0, 41.0, 59.5], [0.0, 0.0, 1.0]])
FISHEYE_D = np.array([0.12, -0.03, 0.007, -0.0013])
PINHOLE_K = np.array([[100.0, 0.0, 80.0], [0.0, 100.0, 60.0], [0.0, 0.0, 1.0]])
PINHOLE_D = np.array([-0.2, 0.05, 0.0, 0.0, 0.0])


def pose(x_axis, y_axis, z_axis, position) -> np.ndarray:
    """T_vehicle_camera from the camera axes written in the vehicle frame and its position."""
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2] = x_axis, y_axis, z_axis
    T[:3, 3] = position
    return T


def tilted_pose(yaw_axes, pitch_down_rad: float, position) -> np.ndarray:
    """Camera looking out along `forward` and tilted down by pitch_down_rad.

    yaw_axes = (right, forward) unit vectors on the ground for this camera.
    """
    right, forward = np.asarray(yaw_axes[0], float), np.asarray(yaw_axes[1], float)
    up = np.array([0.0, 0.0, 1.0])
    c, s = np.cos(pitch_down_rad), np.sin(pitch_down_rad)
    z_axis = c * forward - s * up  # viewing direction, pointing down
    y_axis = -s * forward - c * up  # image "down"
    return pose(right, y_axis, z_axis, position)


def four_cameras(lens_model: str) -> CalibrationFile:
    """A fake car with 4 cameras tilted 40 degrees down (like real surround cameras)."""
    K, D = (FISHEYE_K, FISHEYE_D) if lens_model == "fisheye" else (PINHOLE_K, PINHOLE_D)
    pitch = np.radians(40.0)
    layout = {
        CameraId.FRONT: (((1, 0, 0), (0, 1, 0)), (0.0, 2.3, 0.6)),
        CameraId.BACK: (((-1, 0, 0), (0, -1, 0)), (0.0, -2.3, 0.9)),
        CameraId.LEFT: (((0, 1, 0), (-1, 0, 0)), (-0.95, 0.9, 1.0)),
        CameraId.RIGHT: (((0, -1, 0), (1, 0, 0)), (0.95, 0.9, 1.0)),
    }
    cameras = {
        camera_id: CameraCalibration(lens_model, K, D, SMALL_SIZE, tilted_pose(axes, pitch, pos))
        for camera_id, (axes, pos) in layout.items()
    }
    calibration = CalibrationFile(cameras=cameras)
    calibration.validate()
    return calibration
