"""Tests for birdseye/blend.py (stitch weights and stitch), with small synthetic masks.

Two "cameras" split a small canvas down the middle (left half A = LEFT, right half B = RIGHT);
their valid masks are changed by hand to check the fallback. 10 px/m, so 1 pixel = 0.1 m.
"""

import numpy as np
import pytest

from safeview360.birdseye.blend import build_stitch_weights, signed_distance_m, stitch
from safeview360.core.types import CameraId

SCALE = 10.0  # pixels per meter
HEIGHT, WIDTH = 6, 40
A, B = CameraId.LEFT, CameraId.RIGHT


def halves() -> dict:
    """Regions: columns 0..19 belong to A, columns 20..39 to B (seam between 19 and 20)."""
    left = np.zeros((HEIGHT, WIDTH), dtype=bool)
    left[:, :20] = True
    return {A: left, B: ~left}


def all_valid() -> dict:
    """Both cameras see the whole canvas."""
    return {A: np.ones((HEIGHT, WIDTH), bool), B: np.ones((HEIGHT, WIDTH), bool)}


def test_signed_distance_is_half_a_pixel_at_the_border_and_grows_linearly():
    """Column 19 is +0.05 m (half a pixel inside), column 20 is -0.05 m, then 0.1 m per column."""
    distance = signed_distance_m(halves()[A], SCALE)
    assert distance.dtype == np.float32
    row = distance[2]
    assert row[19] == pytest.approx(0.05) and row[20] == pytest.approx(-0.05)
    np.testing.assert_allclose(np.diff(row), -0.1, atol=1e-5)
    # The canvas edge is not a border: column 0 is 1.95 m inside, not 0.05.
    assert row[0] == pytest.approx(1.95)


def test_weights_add_up_to_one_and_cross_linearly():
    """Band 0.4 m = 4 pixels: A goes 1 -> 0 over columns 18..21, outside it is 1 or 0."""
    weights = build_stitch_weights(halves(), all_valid(), 0.4, SCALE)
    np.testing.assert_allclose(weights[A] + weights[B], 1.0, atol=1e-6)
    np.testing.assert_allclose(weights[A][2, 17:23], [1.0, 0.875, 0.625, 0.375, 0.125, 0.0])
    assert (weights[A][:, :17] == 1).all() and (weights[A][:, 23:] == 0).all()


def test_blend_is_smooth_no_jump_bigger_than_one_band_step():
    """Across the seam the weight never jumps by more than pixel size / band width."""
    band_m = 0.6
    weights = build_stitch_weights(halves(), all_valid(), band_m, SCALE)
    steps = np.abs(np.diff(weights[A], axis=1))
    assert steps.max() <= (1.0 / SCALE) / band_m + 1e-6


def test_zero_blend_width_is_a_hard_cut():
    """With width 0 each pixel is 100 % one camera: its region owner."""
    weights = build_stitch_weights(halves(), all_valid(), 0.0, SCALE)
    np.testing.assert_array_equal(weights[A], halves()[A].astype(np.float32))
    np.testing.assert_array_equal(weights[B], halves()[B].astype(np.float32))


def test_owner_not_valid_means_the_neighbour_fills_it():
    """A sees nothing in columns 0..9: B fills them (no black hole), A keeps 10..19."""
    valid = all_valid()
    valid[A][:, :10] = False
    weights = build_stitch_weights(halves(), valid, 0.4, SCALE)
    assert (weights[A][:, :10] == 0).all()
    assert (weights[B][:, :10] == 1).all()
    assert (weights[A][:, 10:17] == 1).all()
    np.testing.assert_allclose(weights[A] + weights[B], 1.0, atol=1e-6)


def test_weight_is_never_given_to_a_camera_that_cannot_see():
    """B is blind in its first columns: inside the band A takes everything there."""
    valid = all_valid()
    valid[B][:, 20:22] = False
    weights = build_stitch_weights(halves(), valid, 0.4, SCALE)
    assert (weights[B][:, 20:22] == 0).all()
    assert (weights[A][:, 20:22] == 1).all()


def test_pixels_no_camera_sees_stay_empty_and_missing_camera_counts_as_blind():
    """No camera valid in column 39 -> all weights 0; camera B without a mask -> weight 0."""
    valid = all_valid()
    valid[A][:, 39] = False
    valid[B][:, 39] = False
    weights = build_stitch_weights(halves(), valid, 0.4, SCALE)
    assert (weights[A][:, 39] == 0).all() and (weights[B][:, 39] == 0).all()
    only_a = build_stitch_weights(halves(), {A: valid[A]}, 0.4, SCALE)
    assert (only_a[B] == 0).all()
    assert (only_a[A][:, :39] == 1).all()


def test_stitch_copies_each_side_and_mixes_in_the_band():
    """A is 200 in every channel, B is 0: left part 200, right part 0, a smooth ramp in between."""
    weights = build_stitch_weights(halves(), all_valid(), 0.4, SCALE)
    image_a = np.full((HEIGHT, WIDTH, 3), 200, np.uint8)
    image_b = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
    result = stitch({A: image_a, B: image_b}, weights)
    assert result.dtype == np.uint8 and result.shape == image_a.shape
    np.testing.assert_array_equal(result[2, 17:23, 0], [200, 175, 125, 75, 25, 0])
    grey = stitch({A: image_a[..., 0], B: image_b[..., 0]}, weights)
    np.testing.assert_array_equal(grey, result[..., 0])


def test_stitch_checks_its_inputs():
    """A camera with weight but no image, or images of different shapes, give ValueError."""
    weights = build_stitch_weights(halves(), all_valid(), 0.4, SCALE)
    image = np.zeros((HEIGHT, WIDTH), np.uint8)
    with pytest.raises(ValueError, match="Missing"):
        stitch({A: image}, weights)
    with pytest.raises(ValueError, match="shape"):
        stitch({A: image, B: np.zeros((HEIGHT, WIDTH, 3), np.uint8)}, weights)


def test_bad_weight_inputs_give_clear_errors():
    """Empty regions, a negative band or a mask of the wrong size are rejected."""
    with pytest.raises(ValueError, match="No camera"):
        build_stitch_weights({}, {}, 0.4, SCALE)
    with pytest.raises(ValueError, match=">= 0"):
        build_stitch_weights(halves(), all_valid(), -1.0, SCALE)
    with pytest.raises(ValueError, match="size"):
        build_stitch_weights(halves(), {A: np.ones((2, 2), bool)}, 0.4, SCALE)


def test_fallback_picks_the_nearest_valid_region_of_three():
    """Three regions: L = columns 0..9, F = 10..29, R = 30..39; F is blind in columns 15..24.

    Band 0.4 m = 4 px, so L and R reach only 2 px into F (columns 10..11 and 28..29): the
    blind strip gets no blend weight and needs the fallback. Signed distance (pixels) of
    column c in F: to L's region -(c - 9.5), to R's region -(29.5 - c). L is nearer when
    c - 9.5 < 29.5 - c, i.e. c <= 19: columns 15..19 go to L, 20..24 go to R.
    """
    left, front, right = CameraId.LEFT, CameraId.FRONT, CameraId.RIGHT
    regions = {camera_id: np.zeros((HEIGHT, WIDTH), bool) for camera_id in (left, front, right)}
    regions[left][:, :10] = True
    regions[front][:, 10:30] = True
    regions[right][:, 30:] = True
    valid = {camera_id: np.ones((HEIGHT, WIDTH), bool) for camera_id in regions}
    valid[front][:, 15:25] = False
    weights = build_stitch_weights(regions, valid, 0.4, SCALE)
    assert (weights[front][:, 15:25] == 0).all()
    assert (weights[left][:, 15:20] == 1).all() and (weights[right][:, 15:20] == 0).all()
    assert (weights[right][:, 20:25] == 1).all() and (weights[left][:, 20:25] == 0).all()
    assert (weights[front][:, 12:15] == 1).all() and (weights[front][:, 25:28] == 1).all()
    np.testing.assert_allclose(sum(weights.values()), 1.0, atol=1e-6)
