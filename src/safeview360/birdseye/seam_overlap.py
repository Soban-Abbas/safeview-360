"""Where a seam may move: the overlap region of two neighbouring cameras (task C4).

Each car corner has a seam between two neighbouring cameras (seam_fixed.py). Near the corner
both cameras see the same ground: the overlap region. The seam can only be turned inside it,
because on both sides of the seam there must be a camera that sees the ground. This file
finds, once per run and per corner:
- the overlap region (a mask on the canvas);
- the smallest and largest angle the seam may have.

It does NOT choose an angle. seam_adjust.py applies a given angle; the smart seam (C5) will
decide which angle is best.

Limits: "sees the ground" is the `valid` mask of warp.py: flat ground, car body not modelled.
A pixel where a camera really sees the car body or a dark lens corner still counts as seen.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np

from safeview360.birdseye.canvas import BirdseyeCanvas
from safeview360.birdseye.seam_fixed import (
    CAMERA_AFTER_CORNER,
    CORNER_ANGLE_LIMITS_DEG,
    CORNER_NAMES,
    CORNER_SIDES,
    CornerSeam,
    FixedSeamConfig,
)
from safeview360.core.config import load_json_config
from safeview360.core.types import CameraId

# Keys of the config. Keys starting with "_" (for example "_note") are comments.
LIMIT_KEYS = ("seam_length_m", "angle_step_deg", "side_margin_deg")

# Largest angle_step_deg we accept (degrees). The search only looks at whole steps, so a big
# step could jump over a blind area. 2 degrees is 35 cm at the end of a 10 m seam.
MAX_ANGLE_STEP_DEG = 2.0

# Two angles closer than this (degrees) count as equal: angles are stored in radians, and
# turning them back into degrees gives tiny rounding errors.
ANGLE_TOLERANCE_DEG = 1e-6


@dataclass(frozen=True)
class SeamLimits:
    """Settings for how far a seam may turn (configs/seam_overlap.json).

    - seam_length_m: the seam must stay in the overlap from the car corner up to this
      distance (or up to the canvas edge, if that is nearer), meters (> 0).
    - angle_step_deg: step of the angle search, degrees (> 0, at most MAX_ANGLE_STEP_DEG).
      A blind area narrower than one step can still be missed.
    - side_margin_deg: smallest angle between the seam and a car side (> 0 and < 45).
    """

    seam_length_m: float
    angle_step_deg: float
    side_margin_deg: float

    def __post_init__(self) -> None:
        """Check the numbers so a bad config fails early with a clear message."""
        if not (math.isfinite(self.seam_length_m) and self.seam_length_m > 0):
            raise ValueError(f"seam_length_m must be > 0, got {self.seam_length_m}")
        if not 0 < self.angle_step_deg <= MAX_ANGLE_STEP_DEG:
            raise ValueError(
                f"angle_step_deg must be > 0 and at most {MAX_ANGLE_STEP_DEG}, "
                f"got {self.angle_step_deg}"
            )
        if not 0 < self.side_margin_deg < 45:
            raise ValueError(
                f"side_margin_deg must be between 0 and 45, got {self.side_margin_deg}"
            )


def seam_limits_from_dict(data: Dict[str, Any]) -> SeamLimits:
    """Build SeamLimits from a parsed config dict; keys starting with "_" are ignored.

    Raises ValueError naming the key if one is missing, unknown or not a number.
    """
    missing = [key for key in LIMIT_KEYS if key not in data]
    if missing:
        raise ValueError(f"Seam overlap config: missing key(s) {missing}")
    unknown = [key for key in data if not str(key).startswith("_") and key not in LIMIT_KEYS]
    if unknown:
        raise ValueError(f"Seam overlap config: unknown key(s) {unknown}")
    for key in LIMIT_KEYS:
        if isinstance(data[key], bool) or not isinstance(data[key], (int, float)):
            raise ValueError(f"Seam overlap config: {key} must be a number, got {data[key]!r}")
    return SeamLimits(*(float(data[key]) for key in LIMIT_KEYS))


def load_seam_limits(path: str | Path) -> SeamLimits:
    """Load the seam limits from a JSON config file (for example configs/seam_overlap.json)."""
    return seam_limits_from_dict(load_json_config(path))


@dataclass(frozen=True)
class CornerOverlap:
    """Where the seam of one corner may move.

    - corner: name of the corner (CORNER_NAMES).
    - cameras: the two neighbours, (camera on the clockwise side of the seam, camera on the
      counter-clockwise side). Turning the seam counter-clockwise (bigger angle) gives more
      ground to the first camera.
    - mask: bool array (canvas height, canvas width), True where both cameras see the ground
      in the corner area (outside the car, between its two sides). The seam moves here.
    - fixed_angle_deg: the angle from the fixed seam config.
    - min_angle_deg, max_angle_deg: smallest and largest allowed angle, same convention as
      the seam config. Both are equal to fixed_angle_deg if the seam cannot move.
    """

    corner: str
    cameras: Tuple[CameraId, CameraId]
    mask: np.ndarray
    fixed_angle_deg: float
    min_angle_deg: float
    max_angle_deg: float

    @property
    def can_move(self) -> bool:
        """True if there is more than one allowed angle."""
        return self.max_angle_deg - self.min_angle_deg > ANGLE_TOLERANCE_DEG

    def allows(self, angle_deg: float) -> bool:
        """True if the seam may have this angle (NaN is never allowed)."""
        low = self.min_angle_deg - ANGLE_TOLERANCE_DEG
        return low <= angle_deg <= self.max_angle_deg + ANGLE_TOLERANCE_DEG

    def clamp_angle_deg(self, angle_deg: float) -> float:
        """The allowed angle nearest to angle_deg; the fixed angle for NaN or infinity.

        Why: C5 can ask for any angle and always gets one that is safe to use. A value that
        is not a real angle says nothing about where to go, so the fixed seam is used.
        """
        if not math.isfinite(angle_deg):
            return self.fixed_angle_deg
        return min(max(angle_deg, self.min_angle_deg), self.max_angle_deg)


def corner_overlaps(
    config: FixedSeamConfig,
    canvas: BirdseyeCanvas,
    valid: Dict[CameraId, np.ndarray],
    limits: SeamLimits,
) -> Dict[str, CornerOverlap]:
    """Find the overlap region and the allowed seam angles of every corner (once per run).

    Inputs: config (fixed seams), canvas, valid (CameraId -> maps.valid of warp.py; a camera
    without an entry sees nothing), limits (configs/seam_overlap.json).
    Output: corner name -> CornerOverlap for all 4 corners.
    """
    X, Y = canvas.pixel_centres_to_ground()
    overlaps = {}
    for index, name in enumerate(CORNER_NAMES):
        # The camera before this corner is the one that starts at the previous corner.
        cameras = (CAMERA_AFTER_CORNER[CORNER_NAMES[index - 1]], CAMERA_AFTER_CORNER[name])
        both_see = _seen_by_both(valid, cameras, X.shape)
        seam = config.corners[name]
        sign_x, sign_y = CORNER_SIDES[name]
        x0, y0 = seam.origin_m
        corner_area = (sign_x * (X - x0) > 0) & (sign_y * (Y - y0) > 0)
        low, high = _allowed_angles_deg(name, seam, both_see, canvas, limits)
        fixed = math.degrees(seam.angle_rad)
        overlaps[name] = CornerOverlap(name, cameras, both_see & corner_area, fixed, low, high)
    return overlaps


def _seen_by_both(
    valid: Dict[CameraId, np.ndarray], cameras: Tuple[CameraId, CameraId], shape: Tuple[int, ...]
) -> np.ndarray:
    """True where both cameras see the ground; all False if one of them has no mask."""
    both = np.ones(shape, dtype=bool)
    for camera_id in cameras:
        if camera_id not in valid:
            return np.zeros(shape, dtype=bool)
        if valid[camera_id].shape != shape:
            raise ValueError(f'Valid mask of "{camera_id.value}" does not match the canvas size')
        both &= valid[camera_id].astype(bool)
    return both


def _allowed_angles_deg(
    name: str,
    seam: CornerSeam,
    both_see: np.ndarray,
    canvas: BirdseyeCanvas,
    limits: SeamLimits,
) -> Tuple[float, float]:
    """(smallest, largest) angle in degrees the seam may have, searched from the fixed angle.

    How: start at the fixed angle and turn step by step to each side. Stop at the first angle
    where the seam leaves the overlap, or at side_margin_deg before the car side. So every
    angle in the result can be reached without passing a forbidden one.
    If the fixed seam itself is not inside the overlap, the seam cannot move: (fixed, fixed).
    """
    fixed = math.degrees(seam.angle_rad)
    if not _seam_inside(fixed, seam, both_see, canvas, limits):
        return fixed, fixed
    low, high = CORNER_ANGLE_LIMITS_DEG[name]
    # A fixed seam nearer to the car side than the margin is kept as it is.
    low = min(low + limits.side_margin_deg, fixed)
    high = max(high - limits.side_margin_deg, fixed)
    found = []
    for end in (low, high):
        steps = math.ceil(abs(end - fixed) / limits.angle_step_deg)
        last_good = fixed
        for angle in np.linspace(fixed, end, steps + 1)[1:]:
            if not _seam_inside(float(angle), seam, both_see, canvas, limits):
                break
            last_good = float(angle)
        found.append(last_good)
    return found[0], found[1]


def _seam_inside(
    angle_deg: float,
    seam: CornerSeam,
    both_see: np.ndarray,
    canvas: BirdseyeCanvas,
    limits: SeamLimits,
) -> bool:
    """True if both cameras see the seam everywhere from the corner to seam_length_m.

    The seam is checked at points half a pixel apart, only on the canvas. A seam that has no
    point on the canvas is not inside (nothing is known about it).
    """
    step_m = canvas.pixels_to_meters(0.5)
    distance = np.arange(0.0, limits.seam_length_m + step_m, step_m)
    angle = math.radians(angle_deg)
    x = seam.origin_m[0] + distance * math.cos(angle)
    y = seam.origin_m[1] + distance * math.sin(angle)
    u, v = canvas.ground_to_pixel(x, y)
    column, row = np.floor(u).astype(int), np.floor(v).astype(int)
    width, height = canvas.size
    on_canvas = (column >= 0) & (column < width) & (row >= 0) & (row < height)
    if not on_canvas.any():
        return False
    return bool(both_see[row[on_canvas], column[on_canvas]].all())
