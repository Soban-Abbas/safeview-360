"""Tests for birdseye/car_icon.py: the car icon covers exactly the profile footprint.

Fake profiles and synthetic images only (no dataset). Checked: size and place of the
covered pixels, centred on the vehicle origin, front up (not mirrored), wheels at the
profile's axles, and every pixel outside the footprint unchanged.
"""

import numpy as np
import pytest

from safeview360.birdseye import car_icon
from safeview360.birdseye.canvas import BirdseyeCanvas
from safeview360.birdseye.car_icon import build_car_icon, car_footprint_mask, draw_car_icon
from safeview360.vehicle.profile import VehicleProfile

# 10 px/m over X -6..6 m and Y -8..8 m: 120 x 160 pixels, origin at pixel edge (60, 80).
CANVAS = BirdseyeCanvas(10.0, -6.0, 6.0, -8.0, 8.0)


def fake_profile(width=2.0, length=4.0, front=0.8, rear=1.0, track=None) -> VehicleProfile:
    """A valid test car; the wheelbase is what is left of the length."""
    return VehicleProfile(
        name="test car",
        length_m=length,
        width_m=width,
        wheelbase_m=length - front - rear,
        front_overhang_m=front,
        rear_overhang_m=rear,
        track_width_m=track,
    )


def random_image(canvas: BirdseyeCanvas, seed: int = 0) -> np.ndarray:
    """Synthetic stitched image of the canvas size (random colours)."""
    width, height = canvas.size
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, (height, width, 3), dtype=np.uint8)


def changed_pixels(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    """Bool (height, width): True where any colour channel differs."""
    return (before != after).any(axis=2)


def test_footprint_mask_checked_by_hand():
    """A 2 m x 4 m car at 10 px/m: columns 50..69 and rows 60..99, 20 x 40 pixels."""
    mask = car_footprint_mask(fake_profile(), CANVAS)
    expected = np.zeros((160, 120), dtype=bool)
    expected[60:100, 50:70] = True
    np.testing.assert_array_equal(mask, expected)


@pytest.mark.parametrize(
    "width, first_col, last_col",
    [
        # 1.90 m car: edges at x = +-0.95 m. Pixel centre u has X = -7 + (u + 0.5) / 50, so
        # X = -0.95 is u = 302 and X = 0.95 is u = 397, both exactly on the edge: 96 columns.
        (1.90, 302, 397),
        # 2.10 m car: edges at +-1.05 m -> u = 297 and u = 402, 106 columns.
        (2.10, 297, 402),
    ],
)
def test_pixel_centres_exactly_on_the_edge_are_inside(width, first_col, last_col):
    """Hand-worked at 50 px/m, X -7..7 m: centres on the car edge count as car pixels."""
    canvas = BirdseyeCanvas(50.0, -7.0, 7.0, -8.5, 8.5)
    mask = car_footprint_mask(fake_profile(width=width), canvas)
    cols = np.flatnonzero(mask.any(axis=0))
    assert (cols[0], cols[-1]) == (first_col, last_col)
    assert cols.size == last_col - first_col + 1


def test_icon_covers_exactly_the_footprint_and_nothing_else():
    """Every footprint pixel gets an icon colour; every other pixel stays the same."""
    profile = fake_profile()
    before = np.zeros((160, 120, 3), dtype=np.uint8)  # black = "no camera sees"
    after = draw_car_icon(before, build_car_icon(profile, CANVAS))
    footprint = car_footprint_mask(profile, CANVAS)
    np.testing.assert_array_equal(changed_pixels(before, after), footprint)


def test_pixels_outside_stay_unchanged_and_input_is_not_modified():
    """On a random image: outside pixels are equal; the input image is left alone."""
    profile = fake_profile()
    before = random_image(CANVAS)
    copy = before.copy()
    after = draw_car_icon(before, build_car_icon(profile, CANVAS))
    outside = ~car_footprint_mask(profile, CANVAS)
    np.testing.assert_array_equal(after[outside], before[outside])
    np.testing.assert_array_equal(before, copy)


@pytest.mark.parametrize(
    "canvas, width, length",
    [
        (BirdseyeCanvas(10.0, -6.0, 6.0, -8.0, 8.0), 2.0, 4.0),
        (BirdseyeCanvas(20.0, -3.0, 5.0, -4.0, 6.0), 1.8, 4.4),
        (BirdseyeCanvas(50.0, -2.0, 2.0, -3.0, 3.0), 1.96, 4.872),
    ],
)
def test_icon_size_follows_profile_and_scale(canvas, width, length):
    """Covered box = width x length in meters times pixels_per_meter (within 1 pixel)."""
    profile = fake_profile(width=width, length=length)
    icon = build_car_icon(profile, canvas)
    box_height = icon.rows.stop - icon.rows.start
    box_width = icon.cols.stop - icon.cols.start
    assert abs(box_width - canvas.meters_to_pixels(width)) <= 1
    assert abs(box_height - canvas.meters_to_pixels(length)) <= 1
    assert icon.mask.all()  # the footprint is a full rectangle


def test_icon_is_centred_on_the_vehicle_origin_on_an_off_centre_canvas():
    """Canvas not centred on the car: the covered pixels are still centred on ground (0, 0)."""
    canvas = BirdseyeCanvas(10.0, -3.0, 7.0, -2.0, 10.0)
    covered = car_footprint_mask(fake_profile(), canvas)
    rows, cols = np.nonzero(covered)
    x, y = canvas.pixel_to_ground(cols + 0.5, rows + 0.5)
    assert x.mean() == pytest.approx(0.0, abs=1e-9)
    assert y.mean() == pytest.approx(0.0, abs=1e-9)


def _pixels_with_colour(image: np.ndarray, colour) -> np.ndarray:
    """(rows, cols) of the pixels that have exactly this colour."""
    return np.nonzero((image == np.array(colour, dtype=np.uint8)).all(axis=2))


def test_front_is_up_and_back_is_down():
    """Head lights on the top rows (front, +Y), tail lights on the bottom rows (back)."""
    image = draw_car_icon(np.zeros((160, 120, 3), np.uint8), build_car_icon(fake_profile(), CANVAS))
    head_rows, _ = _pixels_with_colour(image, car_icon.HEAD_LIGHT_COLOUR)
    tail_rows, _ = _pixels_with_colour(image, car_icon.TAIL_LIGHT_COLOUR)
    assert head_rows.size > 0 and tail_rows.size > 0
    assert head_rows.max() < 80 < tail_rows.min()  # row 80 = ground Y 0
    window_rows, _ = _pixels_with_colour(image, car_icon.WINDOW_COLOUR)
    assert (window_rows < 80).sum() > (window_rows >= 80).sum()  # windscreen is the larger


def test_left_and_right_are_symmetric_around_the_centre_line():
    """The icon is symmetric left/right, so a wrong X sign would show only as a shift."""
    image = draw_car_icon(np.zeros((160, 120, 3), np.uint8), build_car_icon(fake_profile(), CANVAS))
    box = image[60:100, 50:70]
    np.testing.assert_array_equal(box, box[:, ::-1])


def test_wheels_sit_at_the_profile_axles():
    """Unequal overhangs: the wheel pixels are centred on front_axle_y_m and rear_axle_y_m."""
    canvas = BirdseyeCanvas(50.0, -2.0, 2.0, -3.0, 3.0)
    profile = fake_profile(front=0.7, rear=1.1)
    image = draw_car_icon(np.zeros((300, 200, 3), np.uint8), build_car_icon(profile, canvas))
    rows, cols = _pixels_with_colour(image, car_icon.WHEEL_COLOUR)
    _, y = canvas.pixel_to_ground(cols + 0.5, rows + 0.5)
    front, rear = y[y > 0], y[y < 0]
    assert front.mean() == pytest.approx(profile.front_axle_y_m(), abs=0.02)
    assert rear.mean() == pytest.approx(profile.rear_axle_y_m(), abs=0.02)


def test_wheels_show_on_both_sides_inside_the_footprint():
    """Wheel hints are seen on the left and the right, never outside the 2 m wide car."""
    canvas = BirdseyeCanvas(50.0, -2.0, 2.0, -3.0, 3.0)
    image = draw_car_icon(np.zeros((300, 200, 3), np.uint8), build_car_icon(fake_profile(), canvas))
    rows, cols = _pixels_with_colour(image, car_icon.WHEEL_COLOUR)
    x, _ = canvas.pixel_to_ground(cols + 0.5, rows + 0.5)
    assert np.abs(x).max() <= 1.0
    assert (x < 0).any() and (x > 0).any()


def test_car_partly_outside_the_canvas_is_the_same_crop_as_on_the_full_canvas():
    """A canvas holding only the front-right quarter (X 0..6, Y 0..8) shows exactly the
    matching crop (rows 0..79, columns 60..119) of the icon on the full canvas."""
    profile = fake_profile()
    full = draw_car_icon(np.zeros((160, 120, 3), np.uint8), build_car_icon(profile, CANVAS))
    quarter = BirdseyeCanvas(10.0, 0.0, 6.0, 0.0, 8.0)
    part = draw_car_icon(np.zeros((80, 60, 3), np.uint8), build_car_icon(profile, quarter))
    np.testing.assert_array_equal(part, full[0:80, 60:120])


def test_car_outside_the_canvas_changes_nothing():
    """A canvas that does not contain the car: empty icon, image unchanged."""
    canvas = BirdseyeCanvas(10.0, 5.0, 9.0, 5.0, 9.0)
    before = random_image(canvas)
    icon = build_car_icon(fake_profile(), canvas)
    assert icon.mask.size == 0
    np.testing.assert_array_equal(draw_car_icon(before, icon), before)


def test_wrong_image_size_is_refused():
    """The icon belongs to one canvas; another image size is a clear error."""
    icon = build_car_icon(fake_profile(), CANVAS)
    with pytest.raises(ValueError, match="canvas"):
        draw_car_icon(np.zeros((10, 10, 3), np.uint8), icon)
