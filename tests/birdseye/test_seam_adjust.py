"""Tests for birdseye/seam_adjust.py: turning a seam and updating the stitch weights.

Uses the shared fake car (tests/fake_calibration.py) and flat colours, no dataset.
"""

import math

import pytest

from safeview360.birdseye.canvas import BirdseyeCanvas
from safeview360.birdseye.seam_adjust import seams_with_angles
from safeview360.birdseye.seam_fixed import CORNER_NAMES, seam_config_from_dict
from safeview360.birdseye.seam_overlap import corner_overlaps, seam_limits_from_dict
from safeview360.birdseye.warp import build_ground_warp_maps

from fake_calibration import four_cameras

# Canvas and seams for the fake car: 20 px/m, 12 m x 16 m, corners where its cameras sit.
CANVAS = BirdseyeCanvas(20.0, -6.0, 6.0, -8.0, 8.0)
SEAMS = seam_config_from_dict(
    {
        "blend_width_m": 0.3,
        "corners": {
            "front_right": {"origin_m": [0.95, 2.3], "angle_deg": 45},
            "front_left": {"origin_m": [-0.95, 2.3], "angle_deg": 135},
            "back_left": {"origin_m": [-0.95, -2.3], "angle_deg": 225},
            "back_right": {"origin_m": [0.95, -2.3], "angle_deg": 315},
        },
    }
)
LIMITS = seam_limits_from_dict({"seam_length_m": 10, "angle_step_deg": 1, "side_margin_deg": 5})


@pytest.fixture(scope="module")
def car():
    """(valid masks, overlaps) of the fake fisheye car, built once."""
    maps = build_ground_warp_maps(four_cameras("fisheye"), CANVAS)
    valid = {camera_id: camera_maps.valid for camera_id, camera_maps in maps.items()}
    return valid, corner_overlaps(SEAMS, CANVAS, valid, LIMITS)


def test_new_angle_changes_only_that_corner(car):
    """The given corner gets the angle; the others, the origin and the input stay the same."""
    _, overlaps = car
    moved = seams_with_angles(SEAMS, {"front_right": 20}, overlaps)
    assert math.degrees(moved.corners["front_right"].angle_rad) == pytest.approx(20)
    assert moved.corners["front_right"].origin_m == SEAMS.corners["front_right"].origin_m
    for name in CORNER_NAMES[1:]:
        assert moved.corners[name] == SEAMS.corners[name]
    assert moved.blend_width_m == SEAMS.blend_width_m
    assert math.degrees(SEAMS.corners["front_right"].angle_rad) == pytest.approx(45)


def test_both_end_angles_are_accepted(car):
    """The smallest and largest allowed angle of every corner can be used."""
    _, overlaps = car
    for name, overlap in overlaps.items():
        assert overlap.can_move
        for angle_deg in (overlap.min_angle_deg, overlap.max_angle_deg):
            seams_with_angles(SEAMS, {name: angle_deg}, overlaps)


@pytest.mark.parametrize("angle_deg", [1, 89, 200, float("nan")])
def test_angle_outside_the_overlap_is_refused(car, angle_deg):
    """An angle outside the allowed range raises an error that names the corner."""
    with pytest.raises(ValueError, match="front_right"):
        seams_with_angles(SEAMS, {"front_right": angle_deg}, car[1])


def test_unknown_corner_is_refused(car):
    """A typo in the corner name is an error."""
    with pytest.raises(ValueError, match="front_rigth"):
        seams_with_angles(SEAMS, {"front_rigth": 45}, car[1])
