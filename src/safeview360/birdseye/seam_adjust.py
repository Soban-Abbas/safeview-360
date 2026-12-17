"""Turn a seam to another angle and update the stitch weights (task C4).

The fixed seam (seam_fixed.py, blend.py) stays as it is: it is the fallback and the baseline
for the comparison fixed vs smart (C6). This file makes the angle of every corner a
parameter: seams_with_angles gives a new seam config with other angles, checked against the
overlap limits (seam_overlap.py), and update_weights recomputes only the parts of the
stitch weights around the corners whose seam moved.

It does NOT choose the angle. That is the job of the smart seam (C5).
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Dict, Tuple

import numpy as np

from safeview360.birdseye.blend import build_stitch_weights
from safeview360.birdseye.canvas import BirdseyeCanvas
from safeview360.birdseye.seam_fixed import (
    CORNER_NAMES,
    CORNER_SIDES,
    CornerSeam,
    FixedSeamConfig,
    camera_regions,
)
from safeview360.birdseye.seam_overlap import CornerOverlap
from safeview360.core.types import CameraId

# Extra pixels around the blend band when the weights of one corner are rebuilt, so rounding
# to whole pixels never cuts off a part of the band.
EXTRA_MARGIN_PX = 2


def seams_with_angles(
    config: FixedSeamConfig,
    angles_deg: Dict[str, float],
    overlaps: Dict[str, CornerOverlap],
) -> FixedSeamConfig:
    """The same seams, but with a new angle for the given corners.

    Inputs: config (seams to start from; it is not changed), angles_deg (corner name -> new
    angle in degrees, same convention as configs/seam_fixed.json; corners that are not listed
    keep their angle), overlaps (from corner_overlaps).
    Output: a new FixedSeamConfig, so camera_regions and build_stitch_weights work unchanged.
    Raises ValueError for an unknown corner or an angle outside the allowed range. Use
    CornerOverlap.clamp_angle_deg first to get the nearest allowed angle instead.
    """
    corners = dict(config.corners)
    for name, angle_deg in angles_deg.items():
        if name not in corners:
            raise ValueError(f"Unknown corner {name!r}. Allowed: {list(CORNER_NAMES)}")
        overlap = overlaps[name]
        if not overlap.allows(angle_deg):
            raise ValueError(
                f"Seam {name}: angle {angle_deg} is outside the overlap, allowed is "
                f"{overlap.min_angle_deg:.1f} to {overlap.max_angle_deg:.1f} degrees"
            )
        corners[name] = CornerSeam(corners[name].origin_m, math.radians(angle_deg))
    return replace(config, corners=corners)


def update_weights(
    weights: Dict[CameraId, np.ndarray],
    old_config: FixedSeamConfig,
    new_config: FixedSeamConfig,
    valid: Dict[CameraId, np.ndarray],
    canvas: BirdseyeCanvas,
) -> Dict[CameraId, np.ndarray]:
    """Stitch weights for new_config, rebuilding every corner whose angle changed.

    Inputs: weights (built for old_config; not changed), old_config and new_config (seams
    before and after, same corner points and blend width), valid (CameraId -> maps.valid),
    canvas.
    Output: weights for new_config. If no angle changed, the same `weights` are returned.
    Raises ValueError if a corner point or the blend width changed: that needs a full rebuild
    with build_stitch_weights.
    Why: this finds the changed corners itself, so none can be forgotten. C5 should call this
    and not update_corner_weights.
    """
    if old_config.blend_width_m != new_config.blend_width_m:
        raise ValueError("The blend width changed: build all weights again")
    for name in CORNER_NAMES:
        old_seam, new_seam = old_config.corners[name], new_config.corners[name]
        if old_seam.origin_m != new_seam.origin_m:
            raise ValueError(f"The corner point of {name} changed: build all weights again")
        if old_seam.angle_rad != new_seam.angle_rad:
            weights = update_corner_weights(weights, new_config, valid, canvas, name)
    return weights


def update_corner_weights(
    weights: Dict[CameraId, np.ndarray],
    config: FixedSeamConfig,
    valid: Dict[CameraId, np.ndarray],
    canvas: BirdseyeCanvas,
    corner: str,
) -> Dict[CameraId, np.ndarray]:
    """Stitch weights after the seam of ONE corner got a new angle (see update_weights).

    Inputs: weights (from build_stitch_weights or an earlier update; not changed), config (the
    NEW seams, from seams_with_angles), valid (CameraId -> maps.valid), canvas, corner (the
    corner whose angle is different from the one `weights` was built with).
    Output: new weights, ready for stitch().

    How: turning a seam only changes the canvas between the two car sides at its corner, plus
    half a blend band around it. That window is computed with the same functions as the fixed
    stitch, so the same angle gives the same weights; the rest is copied.
    Why: a full rebuild is too slow to do while the car drives; the smart seam (C5) turns a
    seam while frames come in.
    Limit: only where the camera that owns a pixel cannot see it AND two others can, the
    choice between those two may differ from a full rebuild. The pixel is filled either way.
    """
    if corner not in CORNER_NAMES:
        raise ValueError(f"Unknown corner {corner!r}. Allowed: {list(CORNER_NAMES)}")
    half_band_px = canvas.meters_to_pixels(config.blend_width_m) / 2.0
    margin = math.ceil(half_band_px) + EXTRA_MARGIN_PX
    # Pixels that get new weights, and a window one margin bigger that is used to compute
    # them: a pixel near the edge of the first must still see the seam part just outside it.
    rows, columns = _corner_window(config, canvas, corner, margin)
    big_rows, big_columns = _corner_window(config, canvas, corner, 2 * margin)
    updated = {camera_id: weight.copy() for camera_id, weight in weights.items()}
    if rows.start >= rows.stop or columns.start >= columns.stop:
        return updated  # this corner is outside the canvas, nothing to see there
    big = (big_rows, big_columns)
    regions = {c: region[big] for c, region in camera_regions(config, canvas).items()}
    valid_window = {c: mask[big] for c, mask in valid.items()}
    window = build_stitch_weights(
        regions, valid_window, config.blend_width_m, canvas.pixels_per_meter
    )
    inner = (
        slice(rows.start - big_rows.start, rows.stop - big_rows.start),
        slice(columns.start - big_columns.start, columns.stop - big_columns.start),
    )
    for camera_id, weight in window.items():
        updated[camera_id][rows, columns] = weight[inner]
    return updated


def _corner_window(
    config: FixedSeamConfig, canvas: BirdseyeCanvas, corner: str, margin_px: int
) -> Tuple[slice, slice]:
    """(rows, columns) of the canvas between the two car sides at a corner, plus a margin.

    The window goes from the corner point (margin_px further towards the car) to the edge of
    the canvas. Rows go down while Y goes forward, so a front corner uses the top rows.
    """
    width, height = canvas.size
    u, v = canvas.ground_to_pixel(*config.corners[corner].origin_m)
    sign_x, sign_y = CORNER_SIDES[corner]
    if sign_x > 0:
        columns = slice(_clip(math.floor(u) - margin_px, width), width)
    else:
        columns = slice(0, _clip(math.ceil(u) + margin_px, width))
    if sign_y > 0:
        rows = slice(0, _clip(math.ceil(v) + margin_px, height))
    else:
        rows = slice(_clip(math.floor(v) - margin_px, height), height)
    return rows, columns


def _clip(value: int, size: int) -> int:
    """Keep a pixel index inside 0..size."""
    return min(max(value, 0), size)
