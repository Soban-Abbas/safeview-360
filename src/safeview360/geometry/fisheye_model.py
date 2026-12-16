"""OpenCV fisheye lens formula, written out so it also works for rays more than 90 degrees off-axis.

OpenCV's own fisheye point functions (projectPoints, undistortPoints) use x/z and y/z, which
break down at 90 degrees. Car fisheyes see more than that (the AVM-SLAM lenses about 95 to
117 degrees), and the ground along the car body is in that outer ring. The formula is the same
as OpenCV's, so the numbers match OpenCV wherever OpenCV works (checked in the tests).

The model, in plain words:
- theta = angle between the viewing ray and the optical axis (camera z axis).
- theta_d = theta * (1 + k1 theta^2 + k2 theta^4 + k3 theta^6 + k4 theta^8), D = (k1..k4).
- The pixel lies at distance theta_d (times the focal length) from the image centre, in the
  same direction as the ray. Rays beyond the lens limit (see max_valid_angle) give NaN.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Tuple

import numpy as np

# Step (radians) of the table used to find the lens limit and to invert the formula.
ANGLE_TABLE_STEP_RAD = 1e-3

# Newton steps after the table lookup when turning theta_d back into theta. Each step
# roughly doubles the number of correct digits, so a few are plenty.
NEWTON_STEPS = 5

# The lens formula counts as usable only while theta_d grows at least this fast with theta.
# Why: where the growth (slope) reaches 0 the formula folds back. Just before that point one
# pixel covers a large range of angles, so answers there are not trustworthy, and the inverse
# cannot be computed reliably. 0.1 costs less than 1 degree of view on the AVM-SLAM lens.
MIN_LENS_SLOPE = 0.1


def distorted_angle(theta: np.ndarray, D: np.ndarray) -> np.ndarray:
    """theta_d = theta (1 + k1 t^2 + k2 t^4 + k3 t^6 + k4 t^8): the fisheye distortion formula."""
    t2 = theta * theta
    return theta * (1.0 + D[0] * t2 + D[1] * t2**2 + D[2] * t2**3 + D[3] * t2**4)


def _distorted_angle_slope(theta: np.ndarray, D: np.ndarray) -> np.ndarray:
    """d(theta_d)/d(theta): how fast the pixel radius grows with the ray angle."""
    t2 = theta * theta
    return 1.0 + 3 * D[0] * t2 + 5 * D[1] * t2**2 + 7 * D[2] * t2**3 + 9 * D[3] * t2**4


def max_valid_angle(D: np.ndarray) -> float:
    """Largest ray angle (radians, at most pi) where the lens formula is still usable.

    Input: D = fisheye coefficients (k1, k2, k3, k4).
    Output: the first angle where theta_d grows slower than MIN_LENS_SLOPE, or pi.

    Why: past the angle where theta_d stops growing, two different rays would land on the
    same pixel radius, so the formula no longer describes a real lens. Rays beyond the limit
    are treated as "not seen".
    """
    D = np.asarray(D, dtype=np.float64).reshape(-1)
    return _max_valid_angle_cached(tuple(float(value) for value in D))


@lru_cache(maxsize=64)
def _max_valid_angle_cached(D: Tuple[float, ...]) -> float:
    """max_valid_angle for one D, cached.

    Why: the table has about 3100 angles and is the same for every call with the same lens,
    so it is built once per camera instead of once per projection call.
    """
    angles = np.arange(0.0, np.pi, ANGLE_TABLE_STEP_RAD)
    slope = _distorted_angle_slope(angles, D)
    not_growing = np.flatnonzero(slope < MIN_LENS_SLOPE)
    if len(not_growing) == 0:
        return float(np.pi)
    return float(angles[not_growing[0]])


def project_fisheye(rays: np.ndarray, K: np.ndarray, D: np.ndarray) -> np.ndarray:
    """Project rays (N, 3) in the camera frame to raw fisheye pixels (N, 2).

    Rays need not have length 1. Rows are NaN when the ray angle is at or beyond
    max_valid_angle(D) (behind the lens, or outside what the formula can describe).
    """
    rays = np.asarray(rays, dtype=np.float64).reshape(-1, 3)
    D = np.asarray(D, dtype=np.float64).reshape(-1)
    K = np.asarray(K, dtype=np.float64)
    x, y, z = rays[:, 0], rays[:, 1], rays[:, 2]
    r = np.hypot(x, y)
    theta = np.arctan2(r, z)
    theta_d = distorted_angle(theta, D)
    # Direction of the ray around the axis (cos, sin). On the axis (r = 0) any direction works.
    safe_r = np.where(r > 0, r, 1.0)
    xd = theta_d * x / safe_r
    yd = theta_d * y / safe_r
    u = K[0, 0] * xd + K[0, 1] * yd + K[0, 2]
    v = K[1, 1] * yd + K[1, 2]
    pixels = np.stack([u, v], axis=1)
    pixels[~(theta < max_valid_angle(D))] = np.nan
    return pixels


def unproject_fisheye(pixels: np.ndarray, K: np.ndarray, D: np.ndarray) -> np.ndarray:
    """Turn raw fisheye pixels (N, 2) into unit-length viewing rays (N, 3) in the camera frame.

    Rows are NaN for pixels beyond the lens formula limit (farther from the centre than the
    pixel radius at max_valid_angle). Note: the visible image circle can be smaller than that
    limit, so a pixel in the black corner area may still get a ray.

    How: undo K to get (xd, yd); its length is theta_d. Find theta with theta_d(theta) by
    a table lookup, refine with Newton steps, then build the ray from theta and the direction.
    """
    pixels = np.asarray(pixels, dtype=np.float64).reshape(-1, 2)
    D = np.asarray(D, dtype=np.float64).reshape(-1)
    K = np.asarray(K, dtype=np.float64)
    yd = (pixels[:, 1] - K[1, 2]) / K[1, 1]
    xd = (pixels[:, 0] - K[0, 2] - K[0, 1] * yd) / K[0, 0]
    theta_d = np.hypot(xd, yd)

    limit = max_valid_angle(D)
    # The table ends exactly at the limit, so every ray project_fisheye accepts can come back.
    table_theta = np.append(np.arange(0.0, limit, ANGLE_TABLE_STEP_RAD), limit)
    table_theta_d = distorted_angle(table_theta, D)
    inside = theta_d < table_theta_d[-1]
    theta = np.interp(np.where(inside, theta_d, 0.0), table_theta_d, table_theta)
    for _ in range(NEWTON_STEPS):
        theta = theta - (distorted_angle(theta, D) - theta_d) / _distorted_angle_slope(theta, D)
    theta = np.clip(theta, 0.0, limit)

    safe_theta_d = np.where(theta_d > 0, theta_d, 1.0)
    sin_theta = np.sin(theta)
    rays = np.stack(
        [sin_theta * xd / safe_theta_d, sin_theta * yd / safe_theta_d, np.cos(theta)], axis=1
    )
    rays[~inside] = np.nan
    return rays
