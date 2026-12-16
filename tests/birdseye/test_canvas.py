"""Tests for birdseye/canvas.py: canvas size, pixel -> ground mapping and config loading."""

import json
from pathlib import Path

import pytest

from safeview360.birdseye.canvas import BirdseyeCanvas, canvas_from_dict, load_canvas

REPO_ROOT = Path(__file__).resolve().parents[2]


def small_canvas() -> BirdseyeCanvas:
    """10 px/m over X -2..3 m and Y -1..4 m: 50 x 50 pixels."""
    return BirdseyeCanvas(10.0, -2.0, 3.0, -1.0, 4.0)


def test_size_is_range_times_scale():
    """5 m x 5 m at 10 px/m is 50 x 50 pixels; a non-square range gives (width, height)."""
    assert small_canvas().size == (50, 50)
    assert BirdseyeCanvas(20.0, -1.0, 1.0, -2.0, 2.0).size == (40, 80)


def test_pixel_centres_checked_by_hand():
    """Forward up: the top-left pixel is the front-left corner, the bottom-right the back-right.

    Pixel (0, 0) centre = 0.5 px from the left and top edge = 0.05 m:
    X = -2 + 0.05 = -1.95, Y = 4 - 0.05 = 3.95. Pixel (49, 49): X = 2.95, Y = -0.95.
    Pixel (20, 40): X = -2 + 2.05 = 0.05, Y = 4 - 4.05 = -0.05 (just next to the origin).
    """
    X, Y = small_canvas().pixel_centres_to_ground()
    assert X.shape == Y.shape == (50, 50)
    assert (X[0, 0], Y[0, 0]) == pytest.approx((-1.95, 3.95))
    assert (X[49, 49], Y[49, 49]) == pytest.approx((2.95, -0.95))
    assert (X[40, 20], Y[40, 20]) == pytest.approx((0.05, -0.05))


def test_columns_go_right_and_rows_go_back():
    """Moving right in the image increases X; moving down the image decreases Y."""
    X, Y = small_canvas().pixel_centres_to_ground()
    assert X[0, 1] > X[0, 0] and Y[0, 1] == Y[0, 0]
    assert Y[1, 0] < Y[0, 0] and X[1, 0] == X[0, 0]


@pytest.mark.parametrize(
    "args, message",
    [
        ((0.0, -1, 1, -1, 1), "pixels_per_meter"),
        ((10.0, 1, -1, -1, 1), "x range"),
        ((10.0, -1, 1, 2, 2), "y range"),
        ((0.1, 0, 1, 0, 1), "smaller than one pixel"),
        ((10000.0, -5, 5, -5, 5), "too big"),
    ],
)
def test_bad_numbers_give_clear_errors(args, message):
    """Zero scale, reversed ranges, tiny or huge canvases fail when the canvas is made."""
    with pytest.raises(ValueError, match=message):
        BirdseyeCanvas(*args)


def test_canvas_from_dict_reads_ranges_and_ignores_comments():
    """The config keys map to the fields; "_note" is a comment and is ignored."""
    data = {"_note": "hi", "pixels_per_meter": 10, "x_range_m": [-2, 3], "y_range_m": [-1, 4]}
    assert canvas_from_dict(data) == small_canvas()


@pytest.mark.parametrize(
    "data, message",
    [
        ({"pixels_per_meter": 10, "x_range_m": [-1, 1]}, "missing"),
        ({"pixels_per_meter": 10, "x_range_m": [-1, 1], "y_range_m": [-1, 1], "z": 1}, "unknown"),
        ({"pixels_per_meter": 10, "x_range_m": [-1], "y_range_m": [-1, 1]}, "x_range_m"),
        ({"pixels_per_meter": 10, "x_range_m": [-1, 1], "y_range_m": ["a", 1]}, "y_range_m"),
        ({"pixels_per_meter": "big", "x_range_m": [-1, 1], "y_range_m": [-1, 1]}, "number"),
    ],
)
def test_canvas_from_dict_bad_config(data, message):
    """Missing, unknown or malformed keys name the problem."""
    with pytest.raises(ValueError, match=message):
        canvas_from_dict(data)


def test_load_canvas_from_file(tmp_path):
    """A JSON file on disk gives the same canvas as the dict."""
    path = tmp_path / "canvas.json"
    path.write_text(
        json.dumps({"pixels_per_meter": 10, "x_range_m": [-2, 3], "y_range_m": [-1, 4]})
    )
    assert load_canvas(path) == small_canvas()


def test_default_config_in_repo_is_valid():
    """configs/birdseye.json loads and the car centre (0, 0) is inside the canvas."""
    canvas = load_canvas(REPO_ROOT / "configs" / "birdseye.json")
    assert canvas.x_min_m < 0 < canvas.x_max_m
    assert canvas.y_min_m < 0 < canvas.y_max_m
