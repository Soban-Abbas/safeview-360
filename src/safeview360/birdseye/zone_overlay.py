"""Safety-zone overlay on the bird's-eye image (task D3): zone rings and coloured detections.

The rings show the red and yellow limits of the vehicle profile around the car RECTANGLE
(the same distance as D2 and detection/zones.py, not a circle around the car centre). Points
at a fixed distance from a rectangle form a rounded rectangle: straight beside each side and a
quarter circle around each corner.

How it works (like the car icon): build_zone_rings runs ONCE per run. It measures, for every
canvas pixel centre, the distance to the car rectangle, and keeps the pixels in a thin band
just INSIDE each limit (so the line marks the last pixels that still belong to the zone).
draw_zone_rings paints those pixels on each frame. draw_zone_detections draws one dot per
detection that has a ground position, coloured by its zone; detections without a ground point
(UNKNOWN, FAULT, and RED for a cut box without a ground hit) are not drawn (the caller lists
them in text instead).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Tuple

import cv2
import numpy as np

from safeview360.birdseye.canvas import BirdseyeCanvas
from safeview360.detection.zones import Zone, ZoneResult
from safeview360.vehicle.profile import VehicleProfile

# Colour per zone (blue, green, red as in OpenCV), 0..255.
ZONE_COLOURS: Dict[Zone, Tuple[int, int, int]] = {
    Zone.GREEN: (0, 200, 0),
    Zone.YELLOW: (0, 220, 255),
    Zone.RED: (0, 0, 255),
    Zone.BLIND: (255, 0, 255),  # magenta: different from every distance zone
    Zone.UNKNOWN: (160, 160, 160),  # grey (only used for text or legends; no point to draw)
    Zone.FAULT: (255, 255, 255),  # white (only used for text or legends; no point to draw)
}

RING_WIDTH_PX = 2  # thickness of each zone line, pixels
DOT_RADIUS_PX = 6  # detection dot
DOT_OUTLINE_COLOUR = (0, 0, 0)  # black edge so a dot shows on any ground
CUT_RING_RADIUS_PX = 11  # extra circle around a dot whose box is cut at the image bottom
LINE_THICKNESS_PX = 2
FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 0.45


@dataclass(frozen=True)
class ZoneRings:
    """Pixels of the red and yellow zone lines on one canvas (built once per run).

    - masks: zone (RED, YELLOW) -> boolean array (height, width), True = line pixel.
    """

    masks: Dict[Zone, np.ndarray]


def footprint_distance_map(canvas: BirdseyeCanvas, profile: VehicleProfile) -> np.ndarray:
    """Distance (meters) from every canvas pixel centre to the car rectangle, 0 inside.

    Output: float array (height, width).
    Math (same as D2's distance_to_footprint_m, for a whole array at once): how far the point
    is past the rectangle along X, and along Y (0 when it is between the sides), then
    Pythagoras. Why: one array gives the zone lines without drawing shapes by hand.
    """
    X, Y = canvas.pixel_centres_to_ground()
    half_w = profile.width_m / 2.0
    half_l = profile.length_m / 2.0
    outside_x = np.maximum(np.abs(X) - half_w, 0.0)
    outside_y = np.maximum(np.abs(Y) - half_l, 0.0)
    return np.hypot(outside_x, outside_y)


def build_zone_rings(canvas: BirdseyeCanvas, profile: VehicleProfile) -> ZoneRings:
    """Find the line pixels for the red and yellow limits of this profile on this canvas.

    A pixel is on the line of a limit when its centre is inside the zone but within
    RING_WIDTH_PX pixels of the limit: limit - width < distance <= limit.
    Why inside: the line then belongs to the zone it closes, like the "on the limit = closer
    zone" rule of the classifier.
    """
    distance = footprint_distance_map(canvas, profile)
    limits = profile.zone_distances()
    width_m = canvas.pixels_to_meters(RING_WIDTH_PX)
    masks = {}
    for zone, limit_m in ((Zone.RED, limits.red_m), (Zone.YELLOW, limits.yellow_m)):
        masks[zone] = (distance > limit_m - width_m) & (distance <= limit_m)
    return ZoneRings(masks)


def draw_zone_rings(image: np.ndarray, rings: ZoneRings) -> np.ndarray:
    """Return a copy of the bird's-eye image with the zone lines drawn in their colours.

    Raises ValueError if the image size does not match the canvas the rings were built for.
    """
    result = image.copy()
    for zone, mask in rings.masks.items():
        if mask.shape != result.shape[:2]:
            raise ValueError(f"Image {result.shape[:2]} does not match the rings {mask.shape}")
        result[mask] = ZONE_COLOURS[zone]
    return result


def draw_zone_detections(
    image: np.ndarray, canvas: BirdseyeCanvas, results: Iterable[ZoneResult]
) -> np.ndarray:
    """Return a copy of the image with one dot per detection, coloured by its zone.

    Detections without a ground point (UNKNOWN, FAULT, a cut box without a ground hit) and
    points outside the canvas are skipped.
    A circle around the dot = the box was cut at the image bottom (may be closer).
    The label is "<class> <distance> m <zone>".
    """
    result = image.copy()
    height, width = result.shape[:2]
    for item in results:
        point = item.detection.ground_xy_m
        if point is None or item.distance_m is None:
            continue
        u, v = canvas.ground_to_pixel(*point)
        centre = (int(np.floor(u)), int(np.floor(v)))
        if not (0 <= centre[0] < width and 0 <= centre[1] < height):
            continue
        colour = ZONE_COLOURS[item.zone]
        cv2.circle(result, centre, DOT_RADIUS_PX + 1, DOT_OUTLINE_COLOUR, -1)
        cv2.circle(result, centre, DOT_RADIUS_PX, colour, -1)
        if item.detection.cut_at_bottom:
            cv2.circle(result, centre, CUT_RING_RADIUS_PX, colour, LINE_THICKNESS_PX)
        label = f"{item.detection.detection.label} {item.distance_m:.1f}m {item.zone.value}"
        position = (centre[0] + DOT_RADIUS_PX + 3, centre[1] + 4)
        # Dark outline first, then the text: readable on light and dark ground.
        cv2.putText(result, label, position, FONT, FONT_SCALE, DOT_OUTLINE_COLOUR, 3)
        cv2.putText(result, label, position, FONT, FONT_SCALE, colour, 1)
    return result
