"""Shared painted-ground helpers for tests (no dataset needed).

A smooth colour pattern "painted" on the ground, fake raw camera images of it rendered with
GroundProjector, and a mask of canvas pixels whose raw pixel is not next to the sky. Used by
the warp tests and the stitch tests, so the helpers are not copied. Found by pytest because
pyproject.toml puts tests/ on the import path (pythonpath = ["tests"]).
"""

import numpy as np

from safeview360.calibration.model import CalibrationFile
from safeview360.core.types import CameraId
from safeview360.geometry.ground_projection import GroundProjector


def ground_pattern(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """A smooth colour pattern painted on the ground, different along X and Y.

    Blue changes with X, green with Y, red is fixed. Not symmetric, so a left/right or
    front/back mix-up gives very different colours. Output: float array (..., 3) in 0..255.
    """
    blue = 128 + 100 * np.sin(1.3 * x + 0.2)
    green = 128 + 100 * np.sin(0.9 * y + 0.4)
    red = np.full_like(x, 60.0)
    return np.stack([blue, green, red], axis=-1)


def render_raw_image(calibration: CalibrationFile, camera_id: CameraId) -> np.ndarray:
    """Fake raw camera image of the painted ground: each pixel shows the ground it looks at.

    Pixels that do not see the ground (sky) are 0. Output: uint8 (height, width, 3).
    """
    width, height = calibration.cameras[camera_id].image_size
    u, v = np.meshgrid(np.arange(width, dtype=float), np.arange(height, dtype=float))
    pixels = np.stack([u.ravel(), v.ravel()], axis=1)
    ground = GroundProjector(calibration).pixels_to_ground(camera_id, pixels)
    colours = ground_pattern(ground[:, 0], ground[:, 1])
    colours[np.isnan(ground[:, 0])] = 0
    return np.round(colours).astype(np.uint8).reshape(height, width, 3)


def away_from_sky(calibration, camera_id, maps) -> np.ndarray:
    """Valid canvas pixels whose raw pixel and its neighbours all see the ground.

    Why: bilinear interpolation next to a sky pixel (painted 0) mixes black into the colour,
    which is correct behaviour but not what this test is about.
    """
    raw = render_raw_image(calibration, camera_id)
    sky = np.all(raw == 0, axis=2)
    height, width = sky.shape
    u0 = np.clip(np.floor(maps.map_x).astype(int), 0, width - 1)
    v0 = np.clip(np.floor(maps.map_y).astype(int), 0, height - 1)
    u1, v1 = np.minimum(u0 + 1, width - 1), np.minimum(v0 + 1, height - 1)
    near_sky = sky[v0, u0] | sky[v0, u1] | sky[v1, u0] | sky[v1, u1]
    return maps.valid & ~near_sky
