"""Put detections on the ground: box -> contact pixel -> meters in the vehicle frame (task D2).

A detection box from the RAW camera frame says where an object is in the image. Its
bottom-centre is where the object touches the ground (feet of a person, wheels of a car). The
GroundProjector (B4) turns that pixel into a ground point (X right, Y forward, meters, origin at
the car centre). Then the distance to the car rectangle (VehicleProfile footprint) is measured,
because a person 1 m from the bumper is close even if the car centre is 3 m away.

When there is no honest answer, the result says "no ground position" and why, never a made-up
number. Limits (flat ground, cut boxes, tall objects, fisheye corners): docs/modules/D-detection.md.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

from safeview360.core.config import load_json_config

# Key in configs/detection.json: farthest allowed distance from the car rectangle, meters.
MAX_DISTANCE_KEY = "max_ground_distance_m"

# Box corners are edge positions (0 = left/top edge of the image, width = right edge), but the
# GroundProjector puts pixel CENTRES at whole numbers (OpenCV). So an edge position minus half a
# pixel is the same spot in projector pixels. Without this, a box that ends at the bottom edge
# of the image (y = height) would be "outside the image" for the projector.
EDGE_TO_CENTRE_PX = 0.5


def contact_pixel(box_xyxy: Sequence[float]) -> Tuple[float, float]:
    """Return the pixel (u, v) where the object touches the ground: bottom-centre of the box.

    Input: box_xyxy = (left, top, right, bottom), edge positions in raw-frame pixels (D1 format).
    Output: (u, v) in GroundProjector pixels (pixel centres at whole numbers).
    Why bottom-centre: for a standing person or a car on its wheels, the lowest middle point of
    the box is on the ground, and only points ON the ground can be turned into meters.
    """
    left, _top, right, bottom = box_xyxy
    u = (left + right) / 2.0 - EDGE_TO_CENTRE_PX
    v = bottom - EDGE_TO_CENTRE_PX
    return (u, v)


def distance_to_footprint_m(
    point_xy_m: Tuple[float, float], footprint_corners_m: List[Tuple[float, float]]
) -> float:
    """Return the shortest ground distance (meters) from a point to the car rectangle.

    Inputs: point (x, y) in meters; the 4 corners from VehicleProfile.footprint_corners_m().
    Output: 0.0 if the point is on or inside the rectangle, otherwise the distance to its
    nearest edge or corner.
    Why: the danger zones (D3) are measured from the car body, not from the car centre.
    The footprint is a rectangle along the X and Y axes, so the distance is found per axis:
    how far the point is past the rectangle in X, and in Y, then Pythagoras.
    """
    xs = [corner[0] for corner in footprint_corners_m]
    ys = [corner[1] for corner in footprint_corners_m]
    x, y = point_xy_m
    outside_x = max(min(xs) - x, 0.0, x - max(xs))
    outside_y = max(min(ys) - y, 0.0, y - max(ys))
    return float((outside_x**2 + outside_y**2) ** 0.5)


def max_ground_distance_from_dict(data: Dict[str, Any]) -> float:
    """Read max_ground_distance_m (meters) from a parsed detection config dict.

    Raises ValueError if the key is missing, not a number, or not above 0.
    Why a maximum: a pixel just below the horizon hits the flat ground very far away, and a
    tiny pixel error there means meters of error, so such far points are not trusted.
    """
    if MAX_DISTANCE_KEY not in data:
        raise ValueError(f"Detection config: missing key {MAX_DISTANCE_KEY!r}")
    value = data[MAX_DISTANCE_KEY]
    # bool is checked too, because in Python True counts as the number 1.
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not value > 0:
        raise ValueError(
            f"Detection config: {MAX_DISTANCE_KEY} must be a number above 0, got {value!r}"
        )
    return float(value)


def load_max_ground_distance_m(path: str | Path) -> float:
    """Load max_ground_distance_m from a JSON config file (for example configs/detection.json)."""
    return max_ground_distance_from_dict(load_json_config(path))
