"""Tests for birdseye/seam_adjust.py: turning a seam and updating the stitch weights.

Uses the shared fake car (tests/fake_calibration.py) and flat colours, no dataset.
"""

import math
from dataclasses import replace

import numpy as np
import pytest

from safeview360.birdseye.blend import build_stitch_weights
from safeview360.birdseye.canvas import BirdseyeCanvas
from safeview360.birdseye.seam_adjust import (
    seams_with_angles,
    update_corner_weights,
    update_weights,
)
from safeview360.birdseye.seam_fixed import CORNER_NAMES, camera_regions, seam_config_from_dict
from safeview360.birdseye.seam_overlap import corner_overlaps, seam_limits_from_dict
from safeview360.birdseye.warp import build_ground_warp_maps
from safeview360.core.types import CameraId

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


def full_weights(config, valid) -> dict:
    """Weights of the whole canvas, built the C2 way."""
    regions = camera_regions(config, CANVAS)
    return build_stitch_weights(regions, valid, config.blend_width_m, CANVAS.pixels_per_meter)


def weight_at(weight: np.ndarray, corner: str, angle_deg: float, distance_m: float) -> float:
    """Weight at a point seen from a car corner in a direction, at a distance."""
    x0, y0 = SEAMS.corners[corner].origin_m
    angle = math.radians(angle_deg)
    x, y = x0 + distance_m * math.cos(angle), y0 + distance_m * math.sin(angle)
    u, v = CANVAS.ground_to_pixel(x, y)
    return float(weight[int(v), int(u)])


@pytest.mark.parametrize("corner", CORNER_NAMES)
@pytest.mark.parametrize("turn_deg", [-25, 25])
def test_changing_the_angle_moves_the_seam(car, corner, turn_deg):
    """The ground between the old and the new seam goes to the other camera."""
    valid, overlaps = car
    clockwise, counter = overlaps[corner].cameras
    fixed_deg = overlaps[corner].fixed_angle_deg
    moved = seams_with_angles(SEAMS, {corner: fixed_deg + turn_deg}, overlaps)
    before = full_weights(SEAMS, valid)
    after = update_corner_weights(before, moved, valid, CANVAS, corner)
    between = fixed_deg + turn_deg / 2
    loser, winner = (counter, clockwise) if turn_deg > 0 else (clockwise, counter)
    assert weight_at(before[loser], corner, between, 2.5) == 1.0
    assert weight_at(after[loser], corner, between, 2.5) == 0.0
    assert weight_at(after[winner], corner, between, 2.5) == 1.0
    # On the new seam the two cameras are mixed half and half (within one pixel).
    on_seam = weight_at(after[winner], corner, fixed_deg + turn_deg, 2.5)
    assert on_seam == pytest.approx(0.5, abs=0.2)


@pytest.mark.parametrize("corner", CORNER_NAMES)
@pytest.mark.parametrize("end", ["min_angle_deg", "max_angle_deg"])
def test_update_equals_a_full_rebuild(car, corner, end):
    """Updating one corner gives the same weights as building everything again."""
    valid, overlaps = car
    moved = seams_with_angles(SEAMS, {corner: getattr(overlaps[corner], end)}, overlaps)
    updated = update_corner_weights(full_weights(SEAMS, valid), moved, valid, CANVAS, corner)
    for camera_id, expected in full_weights(moved, valid).items():
        np.testing.assert_allclose(updated[camera_id], expected, atol=1e-5)


def test_moving_back_restores_the_fixed_seam(car):
    """Away and back again gives the fixed weights; the input weights are never changed."""
    valid, overlaps = car
    fixed = full_weights(SEAMS, valid)
    kept = {camera_id: weight.copy() for camera_id, weight in fixed.items()}
    moved = seams_with_angles(SEAMS, {"back_left": 200}, overlaps)
    away = update_corner_weights(fixed, moved, valid, CANVAS, "back_left")
    back = update_corner_weights(away, SEAMS, valid, CANVAS, "back_left")
    assert any((away[camera_id] != fixed[camera_id]).any() for camera_id in fixed)
    for camera_id in fixed:
        np.testing.assert_array_equal(fixed[camera_id], kept[camera_id])
        np.testing.assert_allclose(back[camera_id], fixed[camera_id], atol=1e-6)


def test_moved_seams_have_no_holes_and_respect_valid(car):
    """All seams at an end angle, right camera half blind: no holes, no blind camera chosen."""
    valid, overlaps = car
    X, _ = CANVAS.pixel_centres_to_ground()
    valid = {**valid, CameraId.RIGHT: valid[CameraId.RIGHT] & (X < 3.0)}
    config, weights = SEAMS, full_weights(SEAMS, valid)
    for corner in CORNER_NAMES:
        config = seams_with_angles(config, {corner: overlaps[corner].max_angle_deg}, overlaps)
        weights = update_corner_weights(weights, config, valid, CANVAS, corner)
    seen = np.any(list(valid.values()), axis=0)
    np.testing.assert_allclose(sum(weights.values()), seen.astype(float), atol=1e-5)
    for camera_id, weight in weights.items():
        assert (weight[~valid[camera_id]] == 0).all()


def test_moved_seam_is_still_smooth(car):
    """Across a moved seam the weight changes by at most one pixel step of the band."""
    valid, overlaps = car
    moved = seams_with_angles(SEAMS, {"front_right": 20}, overlaps)
    weights = update_corner_weights(full_weights(SEAMS, valid), moved, valid, CANVAS, "front_right")
    X, Y = CANVAS.pixel_centres_to_ground()
    corner_rows = (Y[:, 0] > 2.6) & (Y[:, 0] < 4.0)
    part = weights[CameraId.FRONT][corner_rows][:, X[0] > 1.5]
    one_pixel = 1.0 / (CANVAS.pixels_per_meter * SEAMS.blend_width_m)
    assert part.min() == 0.0 and part.max() == 1.0
    assert np.abs(np.diff(part, axis=0)).max() <= one_pixel + 0.02
    assert np.abs(np.diff(part, axis=1)).max() <= one_pixel + 0.02


def test_corner_outside_the_canvas_changes_nothing():
    """A canvas that ends before the car corner: the update is a plain copy."""
    canvas = BirdseyeCanvas(20.0, -6.0, 0.5, -8.0, 8.0)
    width, height = canvas.size
    valid = {camera_id: np.ones((height, width), bool) for camera_id in CameraId}
    regions = camera_regions(SEAMS, canvas)
    weights = build_stitch_weights(regions, valid, 0.3, canvas.pixels_per_meter)
    updated = update_corner_weights(weights, SEAMS, valid, canvas, "front_right")
    for camera_id in weights:
        np.testing.assert_array_equal(updated[camera_id], weights[camera_id])


def test_update_refuses_an_unknown_corner(car):
    """A typo in the corner name is an error."""
    valid, _ = car
    with pytest.raises(ValueError, match="front"):
        update_corner_weights(full_weights(SEAMS, valid), SEAMS, valid, CANVAS, "front")


@pytest.mark.parametrize("corners", [CORNER_NAMES[:2], CORNER_NAMES[1:], CORNER_NAMES])
def test_turning_several_corners_equals_a_full_rebuild(car, corners):
    """2, 3 or 4 seams turned at once, then one turned again: the same as building it all."""
    valid, overlaps = car
    angles = {name: overlaps[name].max_angle_deg for name in corners}
    moved = seams_with_angles(SEAMS, angles, overlaps)
    weights = update_weights(full_weights(SEAMS, valid), SEAMS, moved, valid, CANVAS)
    again = seams_with_angles(moved, {corners[0]: overlaps[corners[0]].min_angle_deg}, overlaps)
    weights_again = update_weights(weights, moved, again, valid, CANVAS)
    for config, result in ((moved, weights), (again, weights_again)):
        for camera_id, expected in full_weights(config, valid).items():
            np.testing.assert_allclose(result[camera_id], expected, atol=1e-5)


def test_no_changed_angle_keeps_the_weights(car):
    """Same seams before and after: nothing is computed, the same weights come back."""
    weights = full_weights(SEAMS, car[0])
    assert update_weights(weights, SEAMS, SEAMS, car[0], CANVAS) is weights


def test_update_weights_refuses_other_changes(car):
    """A new blend width or corner point needs a full rebuild."""
    valid, _ = car
    weights = full_weights(SEAMS, valid)
    with pytest.raises(ValueError, match="blend width"):
        update_weights(weights, SEAMS, replace(SEAMS, blend_width_m=0.5), valid, CANVAS)
    seam = replace(SEAMS.corners["back_left"], origin_m=(-1.0, -2.3))
    other = replace(SEAMS, corners={**SEAMS.corners, "back_left": seam})
    with pytest.raises(ValueError, match="back_left"):
        update_weights(weights, SEAMS, other, valid, CANVAS)
