"""Tests for birdseye/scale_bar.py: bar length from the canvas scale, label, placement."""

import numpy as np
import pytest

from safeview360.birdseye import scale_bar
from safeview360.birdseye.canvas import BirdseyeCanvas
from safeview360.birdseye.scale_bar import (
    choose_scale_bar_length_m,
    draw_scale_bar,
    scale_bar_label,
)


def white_run_on_bar_row(image: np.ndarray) -> int:
    """Number of white pixels on the bar's last row (the text is above the bar)."""
    row = image.shape[0] - 1 - scale_bar.MARGIN_PX - scale_bar.OUTLINE_PX
    return int((image[row] == 255).all(axis=1).sum())


@pytest.mark.parametrize(
    "canvas, length_m, expected_px",
    [
        (BirdseyeCanvas(50.0, -7.0, 7.0, -8.5, 8.5), 2.0, 100),
        (BirdseyeCanvas(95.0, -7.0, 7.0, -8.5, 8.5), 1.0, 95),
        (BirdseyeCanvas(10.0, -6.0, 6.0, -8.0, 8.0), 0.5, 5),
    ],
)
def test_bar_length_follows_the_canvas_scale(canvas, length_m, expected_px):
    """The white bar is length_m x pixels_per_meter pixels long."""
    width, height = canvas.size
    image = np.zeros((height, width, 3), np.uint8)
    assert white_run_on_bar_row(draw_scale_bar(image, canvas, length_m)) == expected_px


def test_only_the_bottom_left_corner_changes_and_input_is_kept():
    """Bar and label stay in the bottom-left corner; the input image is not modified."""
    canvas = BirdseyeCanvas(50.0, -7.0, 7.0, -8.5, 8.5)
    rng = np.random.default_rng(0)
    image = rng.integers(0, 200, (850, 700, 3), dtype=np.uint8)
    copy = image.copy()
    drawn = draw_scale_bar(image, canvas, 2.0)
    changed = (drawn != image).any(axis=2)
    rows, cols = np.nonzero(changed)
    assert rows.min() > 850 - 60 and cols.max() < 10 + 100 + 10
    np.testing.assert_array_equal(image, copy)


def test_automatic_length_is_the_longest_nice_one_that_fits():
    """14 m wide canvas: at most 3.5 m -> 2 m. 40 m wide -> 10 m. 1 m wide -> 0.5 m."""
    assert choose_scale_bar_length_m(BirdseyeCanvas(50.0, -7.0, 7.0, -8.5, 8.5)) == 2.0
    assert choose_scale_bar_length_m(BirdseyeCanvas(10.0, -20.0, 20.0, -5.0, 5.0)) == 10.0
    assert choose_scale_bar_length_m(BirdseyeCanvas(100.0, 0.0, 1.0, 0.0, 1.0)) == 0.5


def test_label_has_no_trailing_zero():
    """1.0 -> "1 m", 0.5 -> "0.5 m"."""
    assert scale_bar_label(1.0) == "1 m"
    assert scale_bar_label(0.5) == "0.5 m"


def test_bar_that_does_not_fit_is_refused():
    """A 20 m bar on a 12 m wide canvas, or a zero length, is a clear error."""
    canvas = BirdseyeCanvas(10.0, -6.0, 6.0, -8.0, 8.0)
    image = np.zeros((160, 120, 3), np.uint8)
    with pytest.raises(ValueError, match="does not fit"):
        draw_scale_bar(image, canvas, 20.0)
    with pytest.raises(ValueError, match="> 0"):
        draw_scale_bar(image, canvas, 0.0)


@pytest.mark.parametrize("height", [10, 15, 25])
def test_image_too_low_for_bar_and_label_is_refused(height):
    """200 pixels wide is enough for the bar, but 10 to 25 rows cannot hold bar + label."""
    canvas = BirdseyeCanvas(50.0, -2.0, 2.0, -2.0, 2.0)
    with pytest.raises(ValueError, match="does not fit"):
        draw_scale_bar(np.zeros((height, 200, 3), np.uint8), canvas, 1.0)


def test_label_wider_than_the_image_is_refused():
    """A 0.5 m bar at 20 px/m is 10 pixels and fits 40 pixels with its margins, but the
    label "0.5 m" (about 36 pixels wide) does not."""
    canvas = BirdseyeCanvas(20.0, -1.0, 1.0, -2.0, 2.0)
    with pytest.raises(ValueError, match="does not fit"):
        draw_scale_bar(np.zeros((80, 40, 3), np.uint8), canvas, 0.5)


def test_drawn_label_is_the_bar_length(monkeypatch):
    """Every text cv2.putText draws is the label of the bar length ("2 m" for 2 m)."""
    texts = []
    real_put_text = scale_bar.cv2.putText

    def recording_put_text(image, text, *args, **kwargs):
        texts.append(text)
        return real_put_text(image, text, *args, **kwargs)

    monkeypatch.setattr(scale_bar.cv2, "putText", recording_put_text)
    canvas = BirdseyeCanvas(50.0, -7.0, 7.0, -8.5, 8.5)
    draw_scale_bar(np.zeros((850, 700, 3), np.uint8), canvas, 2.0)
    assert texts and set(texts) == {"2 m"}
