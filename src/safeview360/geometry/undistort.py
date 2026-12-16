"""Undistort helper: turn a raw (curved, fisheye or wide) camera image into a straight-line one.

Uses only a CameraCalibration (lens model, K, D), so it works for any camera. The heavy work
(a pixel lookup table, "maps") is done once per camera; each frame is then a fast cv2.remap.
Used by scripts/show_undistort.py (task B3) and later by the bird's-eye warp (module C).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

from safeview360.calibration.model import LENS_FISHEYE, LENS_PINHOLE, CameraCalibration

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


@dataclass(frozen=True)
class UndistortMaps:
    """Pixel lookup table that turns one raw camera image into an undistorted image.

    - map_x, map_y: float32 arrays of shape (out_height, out_width). Output pixel (u, v)
      takes its colour from raw pixel (map_x[v, u], map_y[v, u]).
    - K_new: 3x3 K of the undistorted output image (a distortion-free pinhole camera).
    - input_size: (width, height) the raw image must have.
    - output_size: (width, height) of the undistorted image.

    Why a class: the maps, the new K and the sizes always belong together; later code
    (ground projection, bird's-eye warp) needs K_new to use the undistorted picture.
    """

    map_x: np.ndarray
    map_y: np.ndarray
    K_new: np.ndarray
    input_size: Tuple[int, int]
    output_size: Tuple[int, int]


def build_undistort_maps(
    camera: CameraCalibration,
    focal_scale: float = DEFAULT_FOCAL_SCALE,
    output_size: Optional[Tuple[int, int]] = None,
) -> UndistortMaps:
    """Compute the undistort lookup table of one camera (do this once, not every frame).

    Inputs: camera (lens_model, K, D, image_size), focal_scale and output_size as in
    output_camera_matrix.
    Output: UndistortMaps.

    How: for every output pixel, OpenCV takes the straight ray of the new pinhole camera
    (K_new), bends it with the lens model (fisheye: K, D with k1..k4; pinhole: K, D with
    k1, k2, p1, p2, ...) and stores where that ray hits the raw image.
    Why both lens models: the system must work for any camera (fisheye or normal wide lens).
    """
    width, height = output_size if output_size is not None else camera.image_size
    size = (int(width), int(height))
    K_new = output_camera_matrix(camera, focal_scale, size)
    K = np.asarray(camera.K, dtype=float)
    D = np.asarray(camera.D, dtype=float)
    no_rotation = np.eye(3)
    if camera.lens_model == LENS_FISHEYE:
        map_x, map_y = cv2.fisheye.initUndistortRectifyMap(
            K, D.reshape(4, 1), no_rotation, K_new, size, cv2.CV_32FC1
        )
    elif camera.lens_model == LENS_PINHOLE:
        map_x, map_y = cv2.initUndistortRectifyMap(K, D, no_rotation, K_new, size, cv2.CV_32FC1)
    else:
        raise ValueError(f'Unknown lens_model "{camera.lens_model}"')
    return UndistortMaps(
        map_x=map_x,
        map_y=map_y,
        K_new=K_new,
        input_size=(int(camera.image_size[0]), int(camera.image_size[1])),
        output_size=size,
    )


def undistort_image(image: np.ndarray, maps: UndistortMaps) -> np.ndarray:
    """Undistort one raw image with precomputed maps.

    Inputs: image = raw camera image (height, width) or (height, width, channels);
    maps = from build_undistort_maps for the same camera.
    Output: undistorted image of size maps.output_size. Pixels that look outside the
    raw image (for example behind a fisheye lens) are black.

    Why the size check: an image of the wrong size (for example resized by --dev mode) would
    silently give a wrong picture, because K is only valid for the calibrated size.
    """
    height, width = image.shape[:2]
    if (width, height) != tuple(maps.input_size):
        raise ValueError(
            f"Image size {(width, height)} does not match the calibration image_size "
            f"{tuple(maps.input_size)}"
        )
    return cv2.remap(
        image,
        maps.map_x,
        maps.map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
