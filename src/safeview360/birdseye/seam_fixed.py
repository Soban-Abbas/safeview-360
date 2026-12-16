"""Fixed seams between neighbouring cameras on the bird's-eye canvas (task C2).

Each corner of the car has one seam: a straight line on the ground that starts at the car
corner and goes outward at a fixed angle. The 4 seams split the ground around the car into
4 regions, one per camera: the front camera owns the region between the front-right and the
front-left seam, the left camera the region between the front-left and the back-left seam,
and so on. Under the car the regions meet at the car centre (lines from each corner to the
centre); the car body is not modelled, so that area is only filled, not hidden.

The corner points, angles and blend width come from a JSON config (configs/seam_fixed.json),
so the same code works for any car. C4 will make the angle a parameter and C5 moves it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Tuple

from safeview360.core.config import load_json_config
from safeview360.core.types import CameraId

# Corner names, counter-clockwise starting at the front-right (seen from above, forward up).
CORNER_NAMES = ("front_right", "front_left", "back_left", "back_right")

# The camera whose region starts at this corner's seam and goes counter-clockwise to the
# next corner's seam. Example: between front_right and front_left lies the front camera.
CAMERA_AFTER_CORNER = {
    "front_right": CameraId.FRONT,
    "front_left": CameraId.LEFT,
    "back_left": CameraId.BACK,
    "back_right": CameraId.RIGHT,
}

# Allowed seam angle per corner (degrees from +X, counter-clockwise, limits excluded).
# A seam must point outward between the two car sides that meet at its corner; this also
# guarantees that two seams never cross.
CORNER_ANGLE_LIMITS_DEG = {
    "front_right": (0.0, 90.0),
    "front_left": (90.0, 180.0),
    "back_left": (180.0, 270.0),
    "back_right": (270.0, 360.0),
}

# Side of the car centre each corner must be on: (sign of x, sign of y).
CORNER_SIDES = {
    "front_right": (1, 1),
    "front_left": (-1, 1),
    "back_left": (-1, -1),
    "back_right": (1, -1),
}

# Top-level keys of the seam config. Keys starting with "_" (for example "_note") are comments.
SEAM_KEYS = ("blend_width_m", "corners")
CORNER_KEYS = ("origin_m", "angle_deg")


@dataclass(frozen=True)
class CornerSeam:
    """One seam: starts at the car corner and goes outward in a straight line.

    - origin_m: (x, y) of the car corner on the ground, meters, vehicle frame.
    - angle_rad: direction of the seam, radians from +X (right), counter-clockwise.
    """

    origin_m: Tuple[float, float]
    angle_rad: float

    @property
    def direction(self) -> Tuple[float, float]:
        """Unit vector (x, y) along the seam, pointing away from the car."""
        return math.cos(self.angle_rad), math.sin(self.angle_rad)


@dataclass(frozen=True)
class FixedSeamConfig:
    """The 4 fixed seams and the blend width of the stitch.

    - corners: corner name (CORNER_NAMES) -> CornerSeam, all 4 present.
    - blend_width_m: width of the band centred on each seam where the two cameras are mixed,
      meters (>= 0; 0 = hard cut).

    Why frozen and checked here: the regions are built once per run from this; a seam pointing
    into the car or two crossing seams would give regions that make no sense.
    """

    corners: Dict[str, CornerSeam]
    blend_width_m: float

    def __post_init__(self) -> None:
        """Check the corners and the blend width so a bad config fails early."""
        if sorted(self.corners) != sorted(CORNER_NAMES):
            raise ValueError(f"Seam config needs exactly the corners {list(CORNER_NAMES)}")
        if not (math.isfinite(self.blend_width_m) and self.blend_width_m >= 0):
            raise ValueError(f"blend_width_m must be >= 0, got {self.blend_width_m}")
        centre_x, centre_y = self.centre_m
        for name in CORNER_NAMES:
            seam = self.corners[name]
            low, high = CORNER_ANGLE_LIMITS_DEG[name]
            angle_deg = math.degrees(seam.angle_rad)
            if not low < angle_deg < high:
                raise ValueError(
                    f"Seam {name}: angle must be between {low} and {high} degrees, "
                    f"got {angle_deg:.3f}"
                )
            sign_x, sign_y = CORNER_SIDES[name]
            x, y = seam.origin_m
            if not (sign_x * (x - centre_x) > 0 and sign_y * (y - centre_y) > 0):
                raise ValueError(f"Seam {name}: origin_m {seam.origin_m} is on the wrong side")

    @property
    def centre_m(self) -> Tuple[float, float]:
        """Middle of the 4 corner points (x, y in meters): where the regions meet under the car."""
        xs = [self.corners[name].origin_m[0] for name in CORNER_NAMES]
        ys = [self.corners[name].origin_m[1] for name in CORNER_NAMES]
        return sum(xs) / 4.0, sum(ys) / 4.0


def seam_config_from_dict(data: Dict[str, Any]) -> FixedSeamConfig:
    """Build a FixedSeamConfig from a parsed config dict (see configs/seam_fixed.json).

    Input: {"blend_width_m": 0.3, "corners": {"front_right": {"origin_m": [x, y],
    "angle_deg": 45}, ...}}; keys starting with "_" are ignored (comments).
    Output: FixedSeamConfig. Raises ValueError naming the key if something is wrong.
    Why: one clear place that turns the JSON into numbers, so typos are caught at start-up.
    """
    _check_keys(data, SEAM_KEYS, "Seam config")
    corners_data = data["corners"]
    if not isinstance(corners_data, dict):
        raise ValueError("Seam config: corners must be an object")
    _check_keys(corners_data, CORNER_NAMES, "Seam config corners")
    corners = {}
    for name in CORNER_NAMES:
        corner = corners_data[name]
        if not isinstance(corner, dict):
            raise ValueError(f"Seam config: corner {name} must be an object")
        _check_keys(corner, CORNER_KEYS, f"Seam config corner {name}")
        origin = corner["origin_m"]
        if not isinstance(origin, (list, tuple)) or len(origin) != 2:
            raise ValueError(f"Seam config: {name}.origin_m must be a list [x, y] in meters")
        x = _number(origin[0], f"{name}.origin_m")
        y = _number(origin[1], f"{name}.origin_m")
        angle_deg = _number(corner["angle_deg"], f"{name}.angle_deg")
        corners[name] = CornerSeam((x, y), math.radians(angle_deg))
    blend_width_m = _number(data["blend_width_m"], "blend_width_m")
    return FixedSeamConfig(corners, blend_width_m)


def load_seam_config(path: str | Path) -> FixedSeamConfig:
    """Load the fixed seams from a JSON config file (for example configs/seam_fixed.json)."""
    return seam_config_from_dict(load_json_config(path))


def _check_keys(data: Dict[str, Any], allowed: Tuple[str, ...], where: str) -> None:
    """Raise ValueError if a key is missing or unknown (keys starting with "_" are comments)."""
    keys = [key for key in data if not str(key).startswith("_")]
    missing = [key for key in allowed if key not in data]
    if missing:
        raise ValueError(f"{where}: missing key(s) {missing}")
    unknown = [key for key in keys if key not in allowed]
    if unknown:
        raise ValueError(f"{where}: unknown key(s) {unknown}. Allowed: {list(allowed)}")


def _number(value: Any, name: str) -> float:
    """Turn a config value into a finite float; reject text, true/false, inf and NaN."""
    if isinstance(value, bool):
        raise ValueError(f"Seam config: {name} must be a number, got {value}")
    try:
        number = float(value)
    except (TypeError, ValueError) as e:
        raise ValueError(f"Seam config: {name} must be a number") from e
    if not math.isfinite(number):
        raise ValueError(f"Seam config: {name} must be a finite number, got {value}")
    return number
