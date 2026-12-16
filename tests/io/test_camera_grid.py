"""Tests for io/camera_grid.py, using tiny fake images (no window is opened)."""

import numpy as np
import pytest

from safeview360.io.camera_grid import EMPTY_TILE_COLOR, make_tile, scaled_size


def test_scaled_size_rounds_and_never_gives_zero():
    """(width, height) is scaled and rounded; a tiny result is at least 1 x 1."""
    image = np.zeros((40, 60, 3), dtype=np.uint8)  # height 40, width 60
    assert scaled_size(image, 0.5) == (30, 20)
    assert scaled_size(image, 0.001) == (1, 1)
    with pytest.raises(ValueError):
        scaled_size(image, 0)


def test_make_tile_resizes_and_does_not_change_the_input():
    """The tile has the asked size; the original image stays untouched (no text on it)."""
    image = np.full((40, 60, 3), 100, dtype=np.uint8)
    tile = make_tile(image, "FRONT", (30, 20))
    assert tile.shape == (20, 30, 3)
    assert tile.dtype == np.uint8
    assert np.all(image == 100)


def test_make_tile_turns_grey_into_bgr():
    """A grey (2D) image becomes a 3-channel tile, so all tiles can be stacked."""
    grey = np.full((40, 60), 50, dtype=np.uint8)
    assert make_tile(grey, "LEFT", (60, 40)).shape == (40, 60, 3)


def test_make_tile_without_image_is_an_empty_grey_tile():
    """A missing camera gives a dark grey tile of the same size (no text in the bottom-right)."""
    tile = make_tile(None, "BACK", (60, 40))
    assert tile.shape == (40, 60, 3)
    assert tuple(tile[-1, -1]) == EMPTY_TILE_COLOR
