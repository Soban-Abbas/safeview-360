"""Tests for birdseye/zone_overlay.py: distance map, zone lines and coloured detection dots.

Small canvas: 10 px/m, X from -5 to 5 m, Y from -6 to 6 m = 100 x 120 pixels.
Fake car 4.0 m x 2.0 m (rectangle x -1..1, y -2..2), default zones red 0.5 m, yellow 1.5 m.
"""

import numpy as np
import pytest

from safeview360.birdseye.canvas import BirdseyeCanvas
from safeview360.birdseye.zone_overlay import (
    RING_WIDTH_PX,
    ZONE_COLOURS,
    build_zone_rings,
    draw_zone_detections,
    draw_zone_rings,
    footprint_distance_map,
)
from safeview360.core.types import CameraId
from safeview360.detection.detector import Detection
from safeview360.detection.ground_position import (
    REASON_TOO_FAR,
    GroundDetection,
    distance_to_footprint_m,
)
from safeview360.detection.zones import Zone, ZoneResult
from safeview360.vehicle.profile import VehicleProfile
from safeview360.vehicle.zone_distances import ZoneDistances

CANVAS = BirdseyeCanvas(10.0, -5.0, 5.0, -6.0, 6.0)
PROFILE = VehicleProfile(
    name="test car",
    length_m=4.0,
    width_m=2.0,
    wheelbase_m=2.4,
    front_overhang_m=0.8,
    rear_overhang_m=0.8,
)


def test_distance_map_matches_the_d2_distance():
    """Every 7th pixel: the array distance equals D2's distance_to_footprint_m."""
    distance = footprint_distance_map(CANVAS, PROFILE)
    X, Y = CANVAS.pixel_centres_to_ground()
    corners = PROFILE.footprint_corners_m()
    assert distance.shape == (120, 100)
    for v in range(0, 120, 7):
        for u in range(0, 100, 7):
            expected = distance_to_footprint_m((X[v, u], Y[v, u]), corners)
            assert distance[v, u] == pytest.approx(expected)


def test_distance_map_hand_worked_pixels():
    """Pixel (50, 60) centre (0.05, -0.05) is inside: 0. Pixel (70, 60) centre (2.05, -0.05)
    is 1.05 m right of the side. Pixel (15, 15) centre (-3.45, 4.45): corner (-1, 2) is
    2.45 m left and 2.45 m in front, so sqrt(2) x 2.45 = 3.465 m."""
    distance = footprint_distance_map(CANVAS, PROFILE)
    assert distance[60, 50] == 0.0
    assert distance[60, 70] == pytest.approx(1.05)
    assert distance[15, 15] == pytest.approx(2.45 * np.sqrt(2.0))


@pytest.mark.parametrize("zone, limit_m", [(Zone.RED, 0.5), (Zone.YELLOW, 1.5)])
def test_ring_pixels_lie_just_inside_the_limit(zone, limit_m):
    """Every line pixel is at most the limit and within the line width inside it."""
    rings = build_zone_rings(CANVAS, PROFILE)
    distance = footprint_distance_map(CANVAS, PROFILE)
    on_line = distance[rings.masks[zone]]
    assert on_line.size > 0
    assert np.all(on_line <= limit_m)
    assert np.all(on_line > limit_m - RING_WIDTH_PX / CANVAS.pixels_per_meter)


def test_ring_on_the_right_side_hand_worked():
    """Row 60 (Y = -0.05): the right side is at x = 1.0. The red line (0.3 < d <= 0.5 m)
    covers pixel centres x = 1.35 and 1.45, which are columns 63 and 64."""
    rings = build_zone_rings(CANVAS, PROFILE)
    assert list(np.flatnonzero(rings.masks[Zone.RED][60])) == [35, 36, 63, 64]


def test_rings_follow_the_profile_zones_block():
    """With zones red 1.0 / yellow 3.0 the red line moves out to x = 1.85 and 1.95 m."""
    profile = VehicleProfile(
        name="test car",
        length_m=4.0,
        width_m=2.0,
        wheelbase_m=2.4,
        front_overhang_m=0.8,
        rear_overhang_m=0.8,
        zones=ZoneDistances(red_m=1.0, yellow_m=3.0),
    )
    rings = build_zone_rings(CANVAS, profile)
    assert list(np.flatnonzero(rings.masks[Zone.RED][60])) == [30, 31, 68, 69]


def test_draw_rings_colours_only_the_line_pixels():
    """Line pixels get their zone colour; the input image is not changed."""
    rings = build_zone_rings(CANVAS, PROFILE)
    image = np.zeros((120, 100, 3), np.uint8)
    drawn = draw_zone_rings(image, rings)
    assert image.max() == 0
    assert tuple(drawn[60, 64]) == ZONE_COLOURS[Zone.RED]
    assert tuple(drawn[60, 74]) == ZONE_COLOURS[Zone.YELLOW]  # x = 2.45: 1.45 m from the side
    assert drawn[60, 50].max() == 0  # under the car: untouched
    line = rings.masks[Zone.RED] | rings.masks[Zone.YELLOW]
    assert drawn[~line].max() == 0


def test_draw_rings_refuses_a_wrong_image_size():
    """An image of another size than the canvas is refused."""
    rings = build_zone_rings(CANVAS, PROFILE)
    with pytest.raises(ValueError, match="does not match"):
        draw_zone_rings(np.zeros((50, 50, 3), np.uint8), rings)


def zone_result(point, zone, cut=False):
    """A ZoneResult at a ground point (or without one when point is None)."""
    if point is None:
        detection = Detection("person", 0.9, (1.0, 1.0, 2.0, 2.0), CameraId.FRONT)
        return ZoneResult(zone, None, GroundDetection(detection, None, cut, REASON_TOO_FAR))
    distance = distance_to_footprint_m(point, PROFILE.footprint_corners_m())
    detection = Detection("person", 0.9, (1.0, 1.0, 2.0, 2.0), CameraId.FRONT, point)
    return ZoneResult(zone, distance, GroundDetection(detection, distance, cut, None))


def test_dot_has_the_zone_colour():
    """A RED detection at (0, 2.3) is drawn red at pixel (50, 37); a GREEN one green."""
    image = np.zeros((120, 100, 3), np.uint8)
    drawn = draw_zone_detections(
        image, CANVAS, [zone_result((0.0, 2.3), Zone.RED), zone_result((-3.5, -5.0), Zone.GREEN)]
    )
    assert tuple(drawn[37, 50]) == ZONE_COLOURS[Zone.RED]
    assert tuple(drawn[110, 15]) == ZONE_COLOURS[Zone.GREEN]
    assert image.max() == 0


def test_unknown_and_off_canvas_detections_are_not_drawn():
    """No ground point (UNKNOWN) or a point outside the canvas: the image is unchanged."""
    image = np.zeros((120, 100, 3), np.uint8)
    drawn = draw_zone_detections(
        image, CANVAS, [zone_result(None, Zone.UNKNOWN), zone_result((0.0, 9.0), Zone.GREEN)]
    )
    assert drawn.max() == 0


def test_cut_detection_gets_a_circle():
    """A cut box gets a circle 11 px around the dot: pixel (50, 37 - 11) is coloured."""
    image = np.zeros((120, 100, 3), np.uint8)
    plain = draw_zone_detections(image, CANVAS, [zone_result((0.0, 2.3), Zone.RED)])
    cut = draw_zone_detections(image, CANVAS, [zone_result((0.0, 2.3), Zone.RED, cut=True)])
    assert plain[26, 50].max() == 0
    assert tuple(cut[26, 50]) == ZONE_COLOURS[Zone.RED]
