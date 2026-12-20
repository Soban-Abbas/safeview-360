"""Usable lens area of one camera: which raw pixels show a real, trustworthy picture (D2, D5).

Two checks, both on RAW image pixels (u, v) with pixel centres at whole numbers (OpenCV):
- Lens circle (fisheye only): the angle between the pixel's viewing ray and the lens axis must
  be at most a set limit. Why: the lens formula (B4) is valid up to about 116 degrees on data1,
  but the visible picture ends earlier (about 98 to 100 degrees); between the two there is a
  dark ring where B4 still gives a ground point that nothing in the picture backs up.
  A pinhole camera has no such circle, so this check passes for every pixel it can explain.
- Border margin: the pixel must lie at least a set number of pixels inside the image edge.
  Why: at the very edge of the image the picture is the least sharp and objects are cut.
"""

from __future__ import annotations

import numpy as np

from safeview360.calibration.model import LENS_FISHEYE, CameraCalibration
from safeview360.geometry.lens import pixels_to_rays

# Pixel centres are at whole numbers, so the left / top image EDGE is at -0.5 (OpenCV).
PIXEL_CENTRE_TO_EDGE = 0.5


def off_axis_angles_deg(camera: CameraCalibration, pixels: np.ndarray) -> np.ndarray:
    """Angle (degrees) between each pixel's viewing ray and the lens axis (camera z).

    Inputs: camera (lens model, K, D); pixels = (N, 2) array of (u, v), or one pixel.
    Output: (N,) angles in degrees; NaN where the lens model cannot explain the pixel.
    Why: the visible fisheye circle is a fixed angle around the lens axis.
    """
    rays = pixels_to_rays(camera, pixels)
    norms = np.linalg.norm(rays, axis=1)
    cos_angle = np.clip(rays[:, 2] / norms, -1.0, 1.0)
    return np.degrees(np.arccos(cos_angle))


def inside_lens_circle(
    camera: CameraCalibration, pixels: np.ndarray, max_fisheye_angle_deg: float
) -> np.ndarray:
    """True for pixels inside the visible lens circle (always True for a pinhole pixel).

    Inputs: camera; pixels (N, 2) or one pixel; max_fisheye_angle_deg = largest allowed angle
    from the lens axis for a fisheye (a pixel exactly ON the limit counts as inside).
    Output: (N,) bool. NaN pixels and pixels the lens model cannot explain are False.
    """
    pixels = np.asarray(pixels, dtype=np.float64).reshape(-1, 2)
    known = np.all(np.isfinite(pixels), axis=1)
    if camera.lens_model != LENS_FISHEYE:
        return known & np.all(np.isfinite(pixels_to_rays(camera, pixels)), axis=1)
    angles = off_axis_angles_deg(camera, np.where(known[:, None], pixels, 0.0))
    # NaN <= limit is False, so pixels beyond the lens formula limit are outside too.
    return known & (angles <= max_fisheye_angle_deg)


def inside_border_margin(
    camera: CameraCalibration, pixels: np.ndarray, margin_px: float
) -> np.ndarray:
    """True for pixels at least margin_px pixels inside every image edge.

    Inputs: camera (its image_size = width, height); pixels (N, 2) or one pixel; margin_px >= 0.
    Output: (N,) bool; NaN pixels are False.
    Math: the distance from pixel centre u to the left edge is u + 0.5, to the right edge
    width - (u + 0.5); the same for v with the height. Exactly margin_px counts as inside.
    """
    pixels = np.asarray(pixels, dtype=np.float64).reshape(-1, 2)
    width, height = camera.image_size
    from_left = pixels[:, 0] + PIXEL_CENTRE_TO_EDGE
    from_top = pixels[:, 1] + PIXEL_CENTRE_TO_EDGE
    with np.errstate(invalid="ignore"):
        return (
            (from_left >= margin_px)
            & (width - from_left >= margin_px)
            & (from_top >= margin_px)
            & (height - from_top >= margin_px)
        )
