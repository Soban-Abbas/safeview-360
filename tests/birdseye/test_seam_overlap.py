"""Tests for birdseye/seam_overlap.py: limits config, overlap regions and allowed angles.

Synthetic valid masks on a small canvas (10 px/m), and the shared fake car. No dataset.
"""

import math
from pathlib import Path

import numpy as np
import pytest

from safeview360.birdseye.canvas import BirdseyeCanvas
from safeview360.birdseye.seam_fixed import CORNER_NAMES, seam_config_from_dict
from safeview360.birdseye.seam_overlap import (
    corner_overlaps,
    load_seam_limits,
    seam_limits_from_dict,
)
from safeview360.birdseye.warp import build_ground_warp_maps
from safeview360.core.types import CameraId

from fake_calibration import four_cameras

REPO_ROOT = Path(__file__).resolve().parents[2]
LIMITS_DICT = {"seam_length_m": 10, "angle_step_deg": 1, "side_margin_deg": 5}
LIMITS = seam_limits_from_dict(LIMITS_DICT)

# 12 m x 16 m at 10 px/m, around a car 2 m wide and 4 m long.
CANVAS = BirdseyeCanvas(10.0, -6.0, 6.0, -8.0, 8.0)
SEAMS = seam_config_from_dict(
    {
        "blend_width_m": 0.3,
        "corners": {
            "front_right": {"origin_m": [1.0, 2.0], "angle_deg": 45},
            "front_left": {"origin_m": [-1.0, 2.0], "angle_deg": 135},
            "back_left": {"origin_m": [-1.0, -2.0], "angle_deg": 225},
            "back_right": {"origin_m": [1.0, -2.0], "angle_deg": 315},
        },
    }
)


def all_valid() -> dict:
    """Every camera sees the whole canvas."""
    width, height = CANVAS.size
    return {camera_id: np.ones((height, width), bool) for camera_id in CameraId}


def angle_from_corner(corner: str) -> np.ndarray:
    """Angle (degrees, 0..360) of every canvas pixel seen from a car corner."""
    X, Y = CANVAS.pixel_centres_to_ground()
    x0, y0 = SEAMS.corners[corner].origin_m
    return np.degrees(np.arctan2(Y - y0, X - x0)) % 360


def near_corner(corner: str) -> np.ndarray:
    """True within 1 m of a car corner.

    Why: so close to the corner one pixel covers many degrees, so an angle limit drawn on
    pixels is only sharp further out. The tests let both cameras see this small area.
    """
    X, Y = CANVAS.pixel_centres_to_ground()
    x0, y0 = SEAMS.corners[corner].origin_m
    return np.hypot(X - x0, Y - y0) < 1.0


def test_repo_config_loads():
    """The config in the repo is valid."""
    limits = load_seam_limits(REPO_ROOT / "configs" / "seam_overlap.json")
    assert limits.seam_length_m > 0


@pytest.mark.parametrize(
    "change, message",
    [
        ({"seam_length_m": 0}, "seam_length_m"),
        ({"angle_step_deg": -1}, "angle_step_deg"),
        ({"angle_step_deg": 60}, "angle_step_deg"),
        ({"angle_step_deg": float("nan")}, "angle_step_deg"),
        ({"side_margin_deg": 45}, "side_margin_deg"),
        ({"side_margin_deg": 0}, "side_margin_deg"),
        ({"seam_length_m": "10"}, "seam_length_m"),
        ({"angle_step_deg": True}, "angle_step_deg"),
        ({"seam_length_m": float("nan")}, "seam_length_m"),
        ({"typo": 1}, "typo"),
    ],
)
def test_bad_limits_are_refused(change, message):
    """A wrong value or an unknown key gives an error that names the key."""
    with pytest.raises(ValueError, match=message):
        seam_limits_from_dict({**LIMITS_DICT, **change})


def test_missing_key_is_refused():
    """A missing key is named in the error."""
    with pytest.raises(ValueError, match="angle_step_deg"):
        seam_limits_from_dict({"seam_length_m": 10, "side_margin_deg": 5})


def test_full_view_allows_every_angle_up_to_the_margin():
    """Both cameras see everything: each seam may turn from 5 to 85 degrees of its corner."""
    overlaps = corner_overlaps(SEAMS, CANVAS, all_valid(), LIMITS)
    assert list(overlaps) == list(CORNER_NAMES)
    for index, name in enumerate(CORNER_NAMES):
        overlap = overlaps[name]
        assert overlap.can_move
        assert overlap.min_angle_deg == pytest.approx(90 * index + 5)
        assert overlap.max_angle_deg == pytest.approx(90 * index + 85)
        assert overlap.fixed_angle_deg == pytest.approx(90 * index + 45)


def test_neighbour_cameras_of_each_corner():
    """(clockwise side, counter-clockwise side) of every seam."""
    overlaps = corner_overlaps(SEAMS, CANVAS, all_valid(), LIMITS)
    assert overlaps["front_right"].cameras == (CameraId.RIGHT, CameraId.FRONT)
    assert overlaps["front_left"].cameras == (CameraId.FRONT, CameraId.LEFT)
    assert overlaps["back_left"].cameras == (CameraId.LEFT, CameraId.BACK)
    assert overlaps["back_right"].cameras == (CameraId.BACK, CameraId.RIGHT)


def test_mask_is_the_corner_area_seen_by_both():
    """The front-right mask covers x > 1, y > 2 and only where front AND right see."""
    valid = all_valid()
    X, Y = CANVAS.pixel_centres_to_ground()
    valid[CameraId.FRONT] = X < 4.0
    valid[CameraId.RIGHT] = Y < 6.0
    mask = corner_overlaps(SEAMS, CANVAS, valid, LIMITS)["front_right"].mask
    np.testing.assert_array_equal(mask, (X > 1) & (Y > 2) & (X < 4) & (Y < 6))


@pytest.mark.parametrize(
    "corner, start_deg, clockwise, counter_clockwise",
    [
        ("front_right", 0, CameraId.RIGHT, CameraId.FRONT),
        ("front_left", 90, CameraId.FRONT, CameraId.LEFT),
        ("back_left", 180, CameraId.LEFT, CameraId.BACK),
        ("back_right", 270, CameraId.BACK, CameraId.RIGHT),
    ],
)
def test_limited_view_limits_the_angles(corner, start_deg, clockwise, counter_clockwise):
    """One camera sees only from 20 degrees on, the other only up to 60: the seam stays between.

    The angles count from the first car side of the corner. 20 and 60 are not symmetric
    around the middle (45), so a flipped direction would fail.
    """
    angle = angle_from_corner(corner) - start_deg
    near = near_corner(corner)
    valid = all_valid()
    valid[counter_clockwise] = (angle > 20) | near
    valid[clockwise] = (angle < 60) | near
    # Only this corner is checked; the masks make no sense for the other corners.
    overlap = corner_overlaps(SEAMS, CANVAS, valid, LIMITS)[corner]
    assert 20 <= overlap.min_angle_deg - start_deg <= 25
    assert 55 <= overlap.max_angle_deg - start_deg <= 60
    assert overlap.allows(start_deg + 45) and not overlap.allows(start_deg + 15)
    assert not overlap.allows(float("nan"))
    assert overlap.clamp_angle_deg(start_deg) == overlap.min_angle_deg
    assert overlap.clamp_angle_deg(start_deg + 90) == overlap.max_angle_deg
    assert overlap.clamp_angle_deg(start_deg + 50) == start_deg + 50


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_clamping_a_value_that_is_no_angle_gives_the_fixed_angle(bad):
    """NaN and infinity never come back from clamp_angle_deg."""
    overlap = corner_overlaps(SEAMS, CANVAS, all_valid(), LIMITS)["front_right"]
    assert overlap.clamp_angle_deg(bad) == pytest.approx(45)


def test_search_stops_at_a_gap():
    """Right is blind between 55 and 60 degrees: angles behind the gap are not allowed."""
    angle = angle_from_corner("front_right")
    valid = all_valid()
    valid[CameraId.RIGHT] = ~((angle > 55) & (angle < 60)) | near_corner("front_right")
    overlap = corner_overlaps(SEAMS, CANVAS, valid, LIMITS)["front_right"]
    assert 50 <= overlap.max_angle_deg <= 55


def test_seam_length_limits_the_check():
    """A blind area 5 m from the corner only matters if the checked seam reaches it."""
    X, Y = CANVAS.pixel_centres_to_ground()
    valid = all_valid()
    valid[CameraId.FRONT] = np.hypot(X - 1.0, Y - 2.0) < 5.0
    long_seam = corner_overlaps(SEAMS, CANVAS, valid, LIMITS)["front_right"]
    short = seam_limits_from_dict({**LIMITS_DICT, "seam_length_m": 4})
    short_seam = corner_overlaps(SEAMS, CANVAS, valid, short)["front_right"]
    assert not long_seam.can_move
    assert short_seam.can_move


@pytest.mark.parametrize("missing", [True, False])
def test_no_overlap_keeps_the_fixed_angle(missing):
    """A missing or blind camera: empty mask, and only the fixed angle is left."""
    valid = all_valid()
    if missing:
        del valid[CameraId.RIGHT]
    else:
        valid[CameraId.RIGHT][:] = False
    overlap = corner_overlaps(SEAMS, CANVAS, valid, LIMITS)["front_right"]
    assert not overlap.mask.any() and not overlap.can_move
    assert overlap.clamp_angle_deg(80) == pytest.approx(45)
    assert overlap.allows(45) and not overlap.allows(46)


def test_wrong_mask_size_is_refused():
    """A mask made for another canvas is an error, not a wrong picture."""
    valid = all_valid()
    valid[CameraId.FRONT] = np.ones((3, 3), bool)
    with pytest.raises(ValueError, match="front"):
        corner_overlaps(SEAMS, CANVAS, valid, LIMITS)


def test_fake_car_allowed_seams_lie_in_both_valid_masks():
    """Real warp masks of the fake car: the two end angles are seen by both cameras."""
    maps = build_ground_warp_maps(four_cameras("fisheye"), CANVAS)
    valid = {camera_id: camera_maps.valid for camera_id, camera_maps in maps.items()}
    limits = seam_limits_from_dict({**LIMITS_DICT, "seam_length_m": 3})
    overlaps = corner_overlaps(SEAMS, CANVAS, valid, limits)
    assert any(overlap.can_move for overlap in overlaps.values())
    for name, overlap in overlaps.items():
        if not overlap.can_move:
            continue
        x0, y0 = SEAMS.corners[name].origin_m
        for angle_deg in (overlap.min_angle_deg, overlap.max_angle_deg):
            for distance in (0.5, 1.5, 2.5):
                x = x0 + distance * math.cos(math.radians(angle_deg))
                y = y0 + distance * math.sin(math.radians(angle_deg))
                u, v = CANVAS.ground_to_pixel(x, y)
                assert all(valid[camera_id][int(v), int(u)] for camera_id in overlap.cameras)
