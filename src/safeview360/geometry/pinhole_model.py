"""Lens limit of the OpenCV pinhole (normal) distortion model.

The pinhole model bends a ray at undistorted radius r = sqrt((x/z)^2 + (y/z)^2) to the radius
r_d = r * (1 + k1 r^2 + k2 r^4 + k3 r^6) / (1 + k4 r^2 + k5 r^4 + k6 r^6).
With a strong barrel lens (k1 < 0) r_d grows, stops, then shrinks again ("folds back"):
past that point a ground point far to the right lands LEFT of the centre, inside the image.
This file finds the largest r before the fold, so lens.py can answer NaN beyond it.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Tuple

import numpy as np

from safeview360.geometry.fisheye_model import MIN_LENS_SLOPE

# Undistorted radii checked for the fold: from 0 to this value (50 = about 89 degrees off-axis)
# in steps of this size. Why: a normal lens never sees close to 90 degrees.
RADIUS_TABLE_MAX = 50.0
RADIUS_TABLE_STEP = 1e-3


def radial_coefficients(D: np.ndarray) -> Tuple[float, ...]:
    """Pick the radial terms (k1, k2, k3, k4, k5, k6) from an OpenCV D; missing ones are 0.

    OpenCV order: k1, k2, p1, p2[, k3[, k4, k5, k6[, s1..s4[, tx, ty]]]]. The tangential (p)
    and thin-prism (s) terms are small and do not decide where the lens folds back.
    """
    D = np.asarray(D, dtype=np.float64).reshape(-1)
    values = [0.0] * 6
    positions = {0: 0, 1: 1, 4: 2, 5: 3, 6: 4, 7: 5}  # index in D -> index in (k1..k6)
    for index_in_d, index_in_k in positions.items():
        if index_in_d < len(D):
            values[index_in_k] = float(D[index_in_d])
    return tuple(values)


def distorted_radius(r: np.ndarray, k: Tuple[float, ...]) -> np.ndarray:
    """r_d = r (1 + k1 r^2 + k2 r^4 + k3 r^6) / (1 + k4 r^2 + k5 r^4 + k6 r^6)."""
    r2 = r * r
    top = 1.0 + k[0] * r2 + k[1] * r2**2 + k[2] * r2**3
    bottom = 1.0 + k[3] * r2 + k[4] * r2**2 + k[5] * r2**3
    return r * top / bottom


def max_valid_radius(D: np.ndarray) -> float:
    """Largest undistorted radius (x/z, y/z units) where the pinhole formula is still usable.

    Input: D = OpenCV pinhole distortion (4, 5, 8, 12 or 14 values).
    Output: the first radius where r_d grows slower than MIN_LENS_SLOPE, or infinity if
    that never happens up to RADIUS_TABLE_MAX.

    Why: past the fold two different rays land on the same pixel, so a projected pixel
    there would be a wrong number. Same rule as the fisheye limit.
    """
    return _max_valid_radius_cached(radial_coefficients(D))


@lru_cache(maxsize=64)
def _max_valid_radius_cached(k: Tuple[float, ...]) -> float:
    """max_valid_radius for given radial terms; cached because it is the same per camera."""
    radii = np.arange(0.0, RADIUS_TABLE_MAX, RADIUS_TABLE_STEP)
    slope = np.gradient(distorted_radius(radii, k), RADIUS_TABLE_STEP)
    too_flat = np.flatnonzero(~(slope >= MIN_LENS_SLOPE))  # also catches NaN / inf
    if len(too_flat) == 0:
        return float("inf")
    return float(radii[too_flat[0]])
