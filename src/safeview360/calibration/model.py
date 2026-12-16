"""CalibrationFile: our own camera calibration format (schema, load, save, validate).

Every other module reads camera calibration ONLY through this file format, so the system works
for any car and any 4 cameras. Importers (calibration/importers/) and our calibration tool
write it. The file is JSON with plain number lists so a human can read and edit it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

# Lens model names allowed in the file.
LENS_FISHEYE = "fisheye"
LENS_PINHOLE = "pinhole"
LENS_MODELS = (LENS_FISHEYE, LENS_PINHOLE)


class CalibrationError(ValueError):
    """Raised when a calibration file or CalibrationFile object is not valid.

    Why a separate class: callers (UI, CLI) can catch calibration problems and show the
    message to the user, without catching every other ValueError in the program.
    """


@dataclass
class CameraCalibration:
    """Calibration of ONE camera.

    - lens_model: "fisheye" (OpenCV fisheye model) or "pinhole" (OpenCV normal model).
    - K: 3x3 intrinsic matrix in pixels [[fx, 0, cx], [0, fy, cy], [0, 0, 1]].
    - D: distortion coefficients (1D). Fisheye needs exactly 4 (k1, k2, k3, k4).
    - image_size: (width, height) in pixels of the images this calibration is for.
    - T_vehicle_camera: 4x4 rigid transform. It moves a point from the camera frame into the
      vehicle frame (meters): p_vehicle = T_vehicle_camera @ p_camera. So its last column is
      the camera position in the vehicle frame. Camera frame is the OpenCV one
      (x right, y down, z forward = viewing direction).

    Why a dataclass: clear field names and one obvious place to see what a camera needs.
    """

    lens_model: str
    K: np.ndarray
    D: np.ndarray
    image_size: Tuple[int, int]
    T_vehicle_camera: np.ndarray
