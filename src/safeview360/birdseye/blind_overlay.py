"""Blind-region overlay on the bird's-eye image (task D5).

build_blind_overlay runs ONCE per run: it asks the D5 coverage map, for every canvas pixel
centre, whether that ground point is blind. draw_blind_overlay tints those pixels on each frame
in the BLIND zone colour (magenta), half see-through so the ground stays visible.
"""

from __future__ import annotations

import numpy as np

from safeview360.birdseye.canvas import BirdseyeCanvas
from safeview360.birdseye.zone_overlay import ZONE_COLOURS
from safeview360.detection.coverage import CoverageMap
from safeview360.detection.zones import Zone

# How much of the magenta tint is mixed into a blind pixel (0 = none, 1 = solid colour).
BLIND_TINT_ALPHA = 0.5


def build_blind_overlay(coverage: CoverageMap, canvas: BirdseyeCanvas) -> np.ndarray:
    """Bool mask (canvas height, canvas width): True where the canvas pixel centre is blind.

    Why once per run: the blind region depends only on the calibration and the car.
    """
    X, Y = canvas.pixel_centres_to_ground()
    return coverage.blind_mask(X, Y)


def draw_blind_overlay(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Return a copy of a BGR canvas image with the blind pixels tinted magenta.

    Inputs: image (height, width, 3) uint8; mask from build_blind_overlay (same height, width).
    Raises ValueError if the sizes differ (a mask built for another canvas).
    """
    if image.shape[:2] != mask.shape:
        raise ValueError(f"Blind mask {mask.shape} does not match the image {image.shape[:2]}")
    result = image.copy()
    colour = np.array(ZONE_COLOURS[Zone.BLIND], dtype=np.float64)
    blended = (1.0 - BLIND_TINT_ALPHA) * result[mask] + BLIND_TINT_ALPHA * colour
    result[mask] = np.round(blended).astype(np.uint8)
    return result
