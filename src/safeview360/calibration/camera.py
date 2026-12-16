"""Calibration of one camera (CameraCalibration) and the shared CalibrationError.

Kept apart from model.py so that validation.py can use these names without a circular import
(model.py uses validation.py). Other modules should import them from calibration.model.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Tuple

import numpy as np

# Lens model names allowed in the file.
LENS_FISHEYE = "fisheye"
LENS_PINHOLE = "pinhole"
LENS_MODELS = (LENS_FISHEYE, LENS_PINHOLE)

# Keys of one camera entry in the JSON file.
CAMERA_KEYS = ("lens_model", "image_size", "K", "D", "T_vehicle_camera")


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


def camera_to_dict(cam: CameraCalibration) -> Dict[str, Any]:
    """Turn one camera calibration into plain Python lists and numbers (ready for JSON).

    Why: JSON cannot store numpy arrays. Plain nested lists keep the file readable:
    K is written as 3 rows of 3 numbers, T as 4 rows of 4 numbers.
    """

    return {
        "lens_model": cam.lens_model,
        "image_size": [int(cam.image_size[0]), int(cam.image_size[1])],
        "K": np.asarray(cam.K, dtype=float).tolist(),
        "D": np.asarray(cam.D, dtype=float).tolist(),
        "T_vehicle_camera": np.asarray(cam.T_vehicle_camera, dtype=float).tolist(),
    }


def _to_float_array(name: str, key: str, value: Any) -> np.ndarray:
    """Convert a JSON list (maybe nested) to a float numpy array, with a clear error.

    Why: a typo in the file (a missing number in a row, a word instead of a number)
    makes numpy raise a hard-to-read error; this names the camera and the field.
    """

    try:
        return np.asarray(value, dtype=float)
    except (TypeError, ValueError) as e:
        raise CalibrationError(
            f'Camera "{name}": {key} must be a list of numbers with equal-length rows'
        ) from e


def camera_from_dict(name: str, data: Any) -> CameraCalibration:
    """Build a CameraCalibration from one camera entry of the JSON file.

    Inputs: name = camera name (for error messages), data = the parsed JSON object.
    Output: CameraCalibration (not validated yet; CalibrationFile.validate() does that).

    Why: checks only the structure (keys present, lists of numbers). Value checks such as
    "K is invertible" live in validation.py so they also run on objects built in code.
    """

    if not isinstance(data, dict):
        raise CalibrationError(f'Camera "{name}": entry must be a JSON object')
    missing = [key for key in CAMERA_KEYS if key not in data]
    if missing:
        raise CalibrationError(f'Camera "{name}": missing key(s) {missing}')
    unknown = [key for key in data if key not in CAMERA_KEYS]
    if unknown:
        raise CalibrationError(
            f'Camera "{name}": unknown key(s) {unknown}. Allowed: {list(CAMERA_KEYS)}'
        )
    size = data["image_size"]
    if not isinstance(size, list):
        raise CalibrationError(f'Camera "{name}": image_size must be a list [width, height]')
    return CameraCalibration(
        lens_model=data["lens_model"],
        K=_to_float_array(name, "K", data["K"]),
        D=_to_float_array(name, "D", data["D"]),
        image_size=tuple(size),
        T_vehicle_camera=_to_float_array(name, "T_vehicle_camera", data["T_vehicle_camera"]),
    )
