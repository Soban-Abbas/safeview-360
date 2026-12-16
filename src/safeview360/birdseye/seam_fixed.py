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

import cv2
import numpy as np

from safeview360.birdseye.canvas import BirdseyeCanvas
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

# Fractional bits of the polygon points given to cv2.fillPoly (8 bits = 1/256 pixel), so the
# seams are placed with sub-pixel precision and not rounded to whole pixels.
FILL_SHIFT = 8

# Angle step (degrees) of the far-away arc that closes each region polygon. Small enough that
# the arc stays far outside the canvas (a 5 degree chord bends in by only 0.1 %).
ARC_STEP_DEG = 5.0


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


def camera_regions(config: FixedSeamConfig, canvas: BirdseyeCanvas) -> Dict[CameraId, np.ndarray]:
    """Split the canvas into one region per camera along the fixed seams (once per run).

    Inputs: config (the 4 seams), canvas (scale and ground range).
    Output: dict CameraId -> bool array (canvas height, canvas width). Every canvas pixel is
    True in exactly one camera's region (the regions do not overlap and leave no gap).

    How: the region of a camera is a polygon on the ground: car centre -> first corner ->
    far along that corner's seam -> around, far away -> far along the next corner's seam ->
    next corner -> back to the centre. "Far" is well outside the canvas, so inside the canvas
    only the seams and the lines under the car are borders. The polygons are drawn one after
    the other into one label image, so a pixel on a border belongs to one camera only.
    Ties: a pixel whose centre lies exactly on a border goes to the camera drawn later
    (CAMERA_AFTER_CORNER order of CORNER_NAMES: front, left, back, right). This only matters
    for a 1-pixel line and only with blend_width_m = 0.
    Why regions and not a choice per pixel: they do not depend on the frame, so the stitch
    weights can be built once (blend.py).
    """
    width, height = canvas.size
    labels = np.full((height, width), -1, dtype=np.int8)
    cameras = [CAMERA_AFTER_CORNER[name] for name in CORNER_NAMES]
    for index, name in enumerate(CORNER_NAMES):
        next_name = CORNER_NAMES[(index + 1) % len(CORNER_NAMES)]
        polygon = _region_polygon_m(config, canvas, name, next_name)
        cv2.fillPoly(labels, [_ground_to_fill_points(polygon, canvas)], index, shift=FILL_SHIFT)
    return {camera_id: labels == index for index, camera_id in enumerate(cameras)}


def _region_polygon_m(
    config: FixedSeamConfig, canvas: BirdseyeCanvas, first: str, second: str
) -> np.ndarray:
    """Ground polygon (N, 2) in meters of the region between corner `first` and `second`.

    The region goes counter-clockwise from the seam of `first` to the seam of `second`.
    The far ends of both seams are joined by points on a big arc around the car centre, one
    every ARC_STEP_DEG, so the outer border never cuts back into the canvas.
    """
    centre = np.array(config.centre_m)
    far = _far_distance_m(config, canvas)
    seam_a, seam_b = config.corners[first], config.corners[second]
    origin_a, origin_b = np.array(seam_a.origin_m), np.array(seam_b.origin_m)
    far_a = origin_a + far * np.array(seam_a.direction)
    far_b = origin_b + far * np.array(seam_b.direction)
    # Arc from the direction of far_a to the direction of far_b (seen from the centre),
    # counter-clockwise; the radius changes smoothly from |far_a| to |far_b|.
    start = math.atan2(*(far_a - centre)[::-1])
    end = math.atan2(*(far_b - centre)[::-1])
    if end <= start:
        end += 2.0 * math.pi
    steps = max(1, math.ceil(math.degrees(end - start) / ARC_STEP_DEG))
    radius_a = float(np.linalg.norm(far_a - centre))
    radius_b = float(np.linalg.norm(far_b - centre))
    arc = []
    for step in range(1, steps):
        share = step / steps
        angle = start + share * (end - start)
        radius = radius_a + share * (radius_b - radius_a)
        arc.append(centre + radius * np.array([math.cos(angle), math.sin(angle)]))
    return np.array([centre, origin_a, far_a, *arc, far_b, origin_b])


def _far_distance_m(config: FixedSeamConfig, canvas: BirdseyeCanvas) -> float:
    """A length (meters) that takes any seam from its corner well outside the canvas.

    Twice (canvas diagonal + farthest canvas corner from the car centre) is far enough for
    any corner inside or outside the canvas; the exact value does not change the regions.
    """
    centre_x, centre_y = config.centre_m
    diagonal = math.hypot(canvas.x_max_m - canvas.x_min_m, canvas.y_max_m - canvas.y_min_m)
    farthest = max(
        math.hypot(x - centre_x, y - centre_y)
        for x in (canvas.x_min_m, canvas.x_max_m)
        for y in (canvas.y_min_m, canvas.y_max_m)
    )
    corner_spread = max(
        math.hypot(seam.origin_m[0] - centre_x, seam.origin_m[1] - centre_y)
        for seam in config.corners.values()
    )
    return 2.0 * (diagonal + farthest + corner_spread)


def _ground_to_fill_points(polygon_m: np.ndarray, canvas: BirdseyeCanvas) -> np.ndarray:
    """Ground points (N, 2) in meters -> int32 points for cv2.fillPoly with FILL_SHIFT.

    Math: cv2.fillPoly puts integer point (u, v) at the CENTRE of pixel (u, v), while the
    canvas puts ground x_min_m at the LEFT EDGE of column 0 (canvas.py). So
    u = (x - x_min_m) * pixels_per_meter - 0.5 and v = (y_max_m - y) * pixels_per_meter - 0.5
    (rows go down while Y goes forward). FILL_SHIFT keeps fractions of a pixel.
    """
    scale = canvas.pixels_per_meter
    u = (polygon_m[:, 0] - canvas.x_min_m) * scale - 0.5
    v = (canvas.y_max_m - polygon_m[:, 1]) * scale - 0.5
    points = np.stack([u, v], axis=1) * (1 << FILL_SHIFT)
    return np.round(points).astype(np.int32)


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
