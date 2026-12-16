"""Lens math of one camera: viewing ray in the camera frame <-> pixel in the RAW image.

Works for both lens models of our calibration file ("fisheye" and "pinhole", OpenCV models).
Only the lens (K, D) is used here, not the camera pose; ground_projection.py adds the pose.
Invalid results (ray the lens cannot see, pixel the lens model cannot explain) are NaN, so a
caller never gets a wrong number by accident.
"""

from __future__ import annotations

import cv2
import numpy as np

from safeview360.calibration.model import LENS_FISHEYE, LENS_PINHOLE, CameraCalibration
from safeview360.geometry.fisheye_model import project_fisheye, unproject_fisheye
from safeview360.geometry.pinhole_model import max_valid_radius

# A pinhole camera sees only rays whose forward part (camera z of a unit ray) is above this.
# Why: z = 0 is the plane of the lens; a normal lens cannot see on or behind it.
MIN_PINHOLE_RAY_Z = 1e-6

# Iterative pinhole undistortion: up to this many steps, stop when the change is this small.
# Why: OpenCV's default runs only 5 steps, which leaves visible errors near the image
# corners of a strongly distorted lens.
UNDISTORT_MAX_ITERATIONS = 100
UNDISTORT_EPSILON = 1e-12

# A pinhole pixel -> ray result is kept only if the ray projects back onto the same pixel
# within this many pixels. Why: far outside the calibrated area the distortion formula can
# fold back, and the inverse then returns a ray that does not belong to the pixel.
MAX_ROUND_TRIP_ERROR_PX = 0.5


def project_rays(camera: CameraCalibration, rays: np.ndarray) -> np.ndarray:
    """Project viewing rays (or 3D points) in the camera frame to raw-image pixels.

    Inputs: camera (lens_model, K, D); rays = (N, 3) array or one (x, y, z), camera frame
    (x right, y down, z forward). A 3D point works too: only its direction matters.
    Output: (N, 2) pixels (u, v) = (column, row). Rows are NaN for rays the lens cannot see:
    behind the lens plane, or beyond the lens formula limit (where the distortion folds back).

    Why: this is the "ground point -> pixel" half of the ground projector.
    """
    rays = np.asarray(rays, dtype=np.float64).reshape(-1, 3)
    if camera.lens_model == LENS_FISHEYE:
        return project_fisheye(rays, camera.K, camera.D)
    if camera.lens_model == LENS_PINHOLE:
        return _project_pinhole(camera, rays)
    raise ValueError(f'Unknown lens_model "{camera.lens_model}"')


def pixels_to_rays(camera: CameraCalibration, pixels: np.ndarray) -> np.ndarray:
    """Turn raw-image pixels into unit-length viewing rays in the camera frame.

    Inputs: camera (lens_model, K, D); pixels = (N, 2) array of (u, v), or one pixel.
    Output: (N, 3) unit rays: every 3D point t * ray with t > 0 is seen at that pixel.
    Rows are NaN where the lens model cannot explain the pixel (beyond the lens formula
    limit). Note: the visible image circle of a fisheye can be smaller than that limit, so a
    pixel in the black corner area may still get a ray.

    Why: a pixel alone has no depth; the ray plus the ground plane gives the ground point.
    """
    pixels = np.asarray(pixels, dtype=np.float64).reshape(-1, 2)
    if camera.lens_model == LENS_FISHEYE:
        return unproject_fisheye(pixels, camera.K, camera.D)
    if camera.lens_model == LENS_PINHOLE:
        return _unproject_pinhole(camera, pixels)
    raise ValueError(f'Unknown lens_model "{camera.lens_model}"')


def _project_pinhole(camera: CameraCalibration, rays: np.ndarray) -> np.ndarray:
    """Pinhole projection with OpenCV; NaN behind the lens plane or past the lens fold."""
    pixels = np.full((len(rays), 2), np.nan)
    length = np.linalg.norm(rays, axis=1)
    in_front = rays[:, 2] > MIN_PINHOLE_RAY_Z * length
    # Undistorted radius x/z, y/z; beyond max_valid_radius the distortion folds back.
    safe_z = np.where(in_front, rays[:, 2], 1.0)
    radius = np.hypot(rays[:, 0], rays[:, 1]) / safe_z
    in_front &= radius < max_valid_radius(camera.D)
    if not np.any(in_front):
        return pixels
    # Divide by z so OpenCV sees points at depth 1 (same pixel, better numbers).
    points = rays[in_front] / rays[in_front, 2:3]
    no_rotation = np.zeros((3, 1))
    no_translation = np.zeros((3, 1))
    projected, _ = cv2.projectPoints(
        points.reshape(-1, 1, 3),
        no_rotation,
        no_translation,
        np.asarray(camera.K, dtype=np.float64),
        np.asarray(camera.D, dtype=np.float64),
    )
    pixels[in_front] = projected.reshape(-1, 2)
    return pixels


def _unproject_pinhole(camera: CameraCalibration, pixels: np.ndarray) -> np.ndarray:
    """Pinhole undistortion with OpenCV, then a round-trip check (NaN if it fails)."""
    rays = np.full((len(pixels), 3), np.nan)
    finite = np.all(np.isfinite(pixels), axis=1)
    if not np.any(finite):
        return rays
    criteria = (
        cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS,
        UNDISTORT_MAX_ITERATIONS,
        UNDISTORT_EPSILON,
    )
    normalized = cv2.undistortPoints(
        pixels[finite].reshape(-1, 1, 2),
        np.asarray(camera.K, dtype=np.float64),
        np.asarray(camera.D, dtype=np.float64),
        criteria=criteria,
    ).reshape(-1, 2)
    found = np.hstack([normalized, np.ones((len(normalized), 1))])
    found /= np.linalg.norm(found, axis=1, keepdims=True)
    rays[finite] = found
    # Keep only rays that land back on their own pixel.
    error_px = np.linalg.norm(_project_pinhole(camera, rays) - pixels, axis=1)
    rays[~(error_px <= MAX_ROUND_TRIP_ERROR_PX)] = np.nan  # also catches NaN
    return rays
