"""Checks used by CalibrationFile.validate().

Each function checks ONE thing and raises CalibrationError with a message that says which
camera and which field is wrong, so a person can fix the JSON file by hand.
"""

from __future__ import annotations

from typing import Dict, Iterable

import numpy as np

from safeview360.calibration.camera import (
    LENS_FISHEYE,
    LENS_MODELS,
    LENS_PINHOLE,
    CalibrationError,
    CameraCalibration,
)
from safeview360.core.types import CameraId

# Schema versions this code can read. Add a number here only together with code that reads it.
SUPPORTED_SCHEMA_VERSIONS = (1,)

# Allowed number of distortion coefficients per lens model.
# Fisheye (cv2.fisheye): always 4. Pinhole (cv2.calibrateCamera): OpenCV accepts 4, 5, 8, 12 or 14.
DISTORTION_LENGTHS = {
    LENS_FISHEYE: (4,),
    LENS_PINHOLE: (4, 5, 8, 12, 14),
}

# |det(K)| below this (pixels^2) counts as "not invertible". Real K has det = fx * fy,
# which is many thousands, so this only catches broken matrices.
MIN_ABS_DET_K = 1e-9

# Tolerance (no unit) for "T is a rigid transform": every entry of R^T R may differ from the
# identity (and the last row of T from 0 0 0 1) by at most this much. 1e-3 accepts rotations
# written with only 4 decimals (as in some dataset files), but still catches scaled or skewed
# matrices. rtol=0 is used with it, so the diagonal and off-diagonal get the same tolerance.
ROTATION_TOLERANCE = 1e-3


def check_lens_model(name: str, cam: CameraCalibration) -> None:
    """Check that lens_model is one we support ("fisheye" or "pinhole").

    Inputs: name = camera name for the error message, cam = the camera calibration.
    Why: the lens model decides which OpenCV functions are used later.
    """

    if cam.lens_model not in LENS_MODELS:
        raise CalibrationError(
            f'Camera "{name}": unknown lens_model "{cam.lens_model}". Allowed: {list(LENS_MODELS)}'
        )


def check_image_size(name: str, cam: CameraCalibration) -> None:
    """Check that image_size is two positive whole numbers (width, height) in pixels.

    Why: K only makes sense for one image size; a wrong size gives a wrong projection.
    """

    size = cam.image_size
    if len(size) != 2:
        raise CalibrationError(f'Camera "{name}": image_size must be [width, height], got {size}')
    for value in size:
        # bool is a subclass of int in Python, so reject it explicitly.
        if not isinstance(value, (int, np.integer)) or isinstance(value, bool) or value <= 0:
            raise CalibrationError(
                f'Camera "{name}": image_size values must be positive whole numbers, got {size}'
            )


def check_intrinsics(name: str, cam: CameraCalibration) -> None:
    """Check K: shape 3x3, finite numbers, positive focal lengths, last row 0 0 1, invertible.

    Why: projection divides by fx and fy and uses the inverse of K. A bad K would give
    NaN or nonsense later, far away from the real mistake.
    """

    K = np.asarray(cam.K, dtype=float)
    if K.shape != (3, 3):
        raise CalibrationError(f'Camera "{name}": K must be 3x3, got shape {K.shape}')
    if not np.all(np.isfinite(K)):
        raise CalibrationError(f'Camera "{name}": K contains NaN or infinite values')
    fx = K[0, 0]
    fy = K[1, 1]
    if fx <= 0 or fy <= 0:
        raise CalibrationError(
            f'Camera "{name}": focal lengths in K must be positive, got fx={fx}, fy={fy}'
        )
    # Exact compare: OpenCV and hand-written files always store exactly 0, 0, 1 here.
    if not np.array_equal(K[2], [0.0, 0.0, 1.0]):
        raise CalibrationError(
            f'Camera "{name}": last row of K must be [0, 0, 1], got {K[2].tolist()}'
        )
    if abs(np.linalg.det(K)) < MIN_ABS_DET_K:
        raise CalibrationError(f'Camera "{name}": K is not invertible (determinant is 0)')


def check_distortion(name: str, cam: CameraCalibration) -> None:
    """Check D: a flat list of finite numbers with a length allowed for the lens model.

    Why: OpenCV fails with an unclear error (or silently wrong result) for a wrong length.
    Call check_lens_model first, so the lens model is known to be valid here.
    """

    D = np.asarray(cam.D, dtype=float)
    if D.ndim != 1:
        raise CalibrationError(f'Camera "{name}": D must be a flat list, got shape {D.shape}')
    allowed = DISTORTION_LENGTHS[cam.lens_model]
    if len(D) not in allowed:
        raise CalibrationError(
            f'Camera "{name}": lens_model "{cam.lens_model}" needs a D with length '
            f"{' or '.join(str(n) for n in allowed)}, got length {len(D)}"
        )
    if not np.all(np.isfinite(D)):
        raise CalibrationError(f'Camera "{name}": D contains NaN or infinite values')


def check_pose(name: str, cam: CameraCalibration) -> None:
    """Check T_vehicle_camera is a valid rigid transform (rotation + translation in meters).

    A rigid transform is [[R, t], [0, 0, 0, 1]] where R is a rotation: its columns are
    unit length and at right angles (R^T R = I), and det(R) = +1 (not a mirror image).

    Why: a scaled, skewed or mirrored matrix is not a real camera pose. It would silently
    stretch or flip the bird's-eye view.
    """

    T = np.asarray(cam.T_vehicle_camera, dtype=float)
    if T.shape != (4, 4):
        raise CalibrationError(
            f'Camera "{name}": T_vehicle_camera must be 4x4, got shape {T.shape}'
        )
    if not np.all(np.isfinite(T)):
        raise CalibrationError(f'Camera "{name}": T_vehicle_camera contains NaN or infinite values')
    if not np.allclose(T[3], [0.0, 0.0, 0.0, 1.0], rtol=0.0, atol=ROTATION_TOLERANCE):
        raise CalibrationError(
            f'Camera "{name}": last row of T_vehicle_camera must be [0, 0, 0, 1], '
            f"got {T[3].tolist()}"
        )
    R = T[:3, :3]
    if not np.allclose(R.T @ R, np.eye(3), rtol=0.0, atol=ROTATION_TOLERANCE):
        raise CalibrationError(
            f'Camera "{name}": rotation part of T_vehicle_camera is not orthonormal '
            "(R^T R must be the identity)"
        )
    if np.linalg.det(R) < 0:
        raise CalibrationError(
            f'Camera "{name}": rotation part of T_vehicle_camera is a mirror (det(R) = -1), '
            "it must be a proper rotation (det(R) = +1)"
        )


def check_camera(name: str, cam: CameraCalibration) -> None:
    """Run every check for ONE camera, in a fixed order.

    Why: the lens model must be checked before D (the allowed D length depends on it).
    """

    check_lens_model(name, cam)
    check_image_size(name, cam)
    check_intrinsics(name, cam)
    check_distortion(name, cam)
    check_pose(name, cam)


def check_schema_version(version: object) -> None:
    """Check that the file's schema_version is one this code can read.

    Why: if the format changes later, an old program must refuse a new file clearly
    instead of reading it wrongly.
    """

    # bool is a subclass of int in Python, so reject it explicitly.
    if not isinstance(version, int) or isinstance(version, bool):
        raise CalibrationError(f"schema_version must be a whole number, got {version!r}")
    if version not in SUPPORTED_SCHEMA_VERSIONS:
        raise CalibrationError(
            f"Unsupported schema_version {version}. Supported: {list(SUPPORTED_SCHEMA_VERSIONS)}"
        )


def check_cameras_present(
    cameras: Dict[CameraId, CameraCalibration], required: Iterable[CameraId]
) -> None:
    """Check that every required camera has a calibration.

    Inputs: cameras = calibrations by CameraId, required = the cameras that must be there.
    Why: the bird's-eye view needs all 4 cameras; a missing one should fail at load time,
    not in the middle of building the view.
    """

    missing = [cam_id.value for cam_id in required if cam_id not in cameras]
    if missing:
        raise CalibrationError(f"Calibration is missing camera(s): {missing}")
