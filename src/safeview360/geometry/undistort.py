"""Undistort helper: turn a raw (curved, fisheye or wide) camera image into a straight-line one.

Uses only a CameraCalibration (lens model, K, D), so it works for any camera. The heavy work
(a pixel lookup table, "maps") is done once per camera; each frame is then a fast cv2.remap.
Used by scripts/show_undistort.py (task B3) and later by the bird's-eye warp (module C).
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from safeview360.calibration.model import CameraCalibration

# Default zoom of the undistorted picture: 1.0 keeps the lens focal length (same scale in the
# middle of the image). A smaller value shows a wider view (more of the fisheye edge).
DEFAULT_FOCAL_SCALE = 1.0


def output_camera_matrix(
    camera: CameraCalibration,
    focal_scale: float = DEFAULT_FOCAL_SCALE,
    output_size: Optional[Tuple[int, int]] = None,
) -> np.ndarray:
    """Build the 3x3 K of the undistorted (straight-line, pinhole) output image.

    Inputs:
    - camera: calibration of the raw camera.
    - focal_scale: multiplies fx and fy of the camera (1.0 = same scale, 0.5 = wider view).
    - output_size: (width, height) of the output image in pixels; default = camera image size.

    Output: K_new = [[fx*s, 0, cx_new], [0, fy*s, cy_new], [0, 0, 1]] with the principal point
    in the middle of the output image.

    Why: a fisheye sees about 180 degrees, but a straight-line image can only show less than
    180 degrees. The focal length of the output decides how much of the view fits, so the
    caller chooses it with one simple number instead of building a matrix by hand.
    """
    if focal_scale <= 0:
        raise ValueError(f"focal_scale must be > 0, got {focal_scale}")
    width, height = output_size if output_size is not None else camera.image_size
    if width <= 0 or height <= 0:
        raise ValueError(f"output_size must be positive (width, height), got {output_size}")
    K = np.asarray(camera.K, dtype=float)
    # Middle of the image in OpenCV pixel coordinates: pixel centres are at 0, 1, ..., w-1.
    cx_new = (width - 1) / 2.0
    cy_new = (height - 1) / 2.0
    return np.array(
        [
            [K[0, 0] * focal_scale, 0.0, cx_new],
            [0.0, K[1, 1] * focal_scale, cy_new],
            [0.0, 0.0, 1.0],
        ]
    )
