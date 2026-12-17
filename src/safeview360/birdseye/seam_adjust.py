"""Turn a seam to another angle and update the stitch weights (task C4).

The fixed seam (seam_fixed.py, blend.py) stays as it is: it is the fallback and the baseline
for the comparison fixed vs smart (C6). This file makes the angle of every corner a
parameter: seams_with_angles gives a new seam config with other angles, checked against the
overlap limits (seam_overlap.py), and update_corner_weights recomputes only the part of the
stitch weights around the corner whose seam moved.

It does NOT choose the angle. That is the job of the smart seam (C5).
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Dict

from safeview360.birdseye.seam_fixed import (
    CORNER_NAMES,
    CornerSeam,
    FixedSeamConfig,
)
from safeview360.birdseye.seam_overlap import CornerOverlap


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
