"""Tests for ui/camera_grid.py, using tiny fake images (no window is opened)."""

import numpy as np
import pytest

from safeview360.core.types import CameraId, FrameSet
from safeview360.ui.camera_grid import (
    EMPTY_TILE_COLOR,
    LINE_HEIGHT,
    TEXT_MARGIN,
    build_camera_grid,
    format_frame_info,
    make_tile,
    scaled_size,
)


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


def _frame_set(values: dict, height: int = 120, width: int = 200) -> FrameSet:
    """FrameSet where each camera image is filled with one value (lets tests find each tile)."""
    frames = {
        camera: np.full((height, width, 3), value, dtype=np.uint8)
        for camera, value in values.items()
    }
    return FrameSet(timestamp_ns=0, frames=frames)


ALL_FOUR = {CameraId.FRONT: 10, CameraId.BACK: 20, CameraId.LEFT: 30, CameraId.RIGHT: 40}


def test_grid_puts_each_camera_in_its_cell():
    """Default 2x2 layout: FRONT top-left, BACK top-right, LEFT bottom-left, RIGHT bottom-right."""
    grid = build_camera_grid(_frame_set(ALL_FOUR), scale=0.5)
    assert grid.shape == (120, 200, 3)  # 2 x (60 high), 2 x (100 wide)
    # Bottom-right pixel of each tile (labels are drawn top-left, so this pixel is untouched).
    assert grid[59, 99, 0] == 10
    assert grid[59, 199, 0] == 20
    assert grid[119, 99, 0] == 30
    assert grid[119, 199, 0] == 40


def test_grid_adds_an_info_bar_on_top():
    """Two info lines make the image taller; the grid itself is below the bar."""
    grid = build_camera_grid(_frame_set(ALL_FOUR), scale=0.5, info_lines=["frame 1", "t = 0 s"])
    bar_height = 2 * LINE_HEIGHT + TEXT_MARGIN
    assert grid.shape == (bar_height + 120, 200, 3)
    assert grid[bar_height + 59, 99, 0] == 10


def test_grid_with_a_missing_camera_uses_a_grey_tile():
    """A camera missing from the FrameSet gets an empty tile; the others are still shown."""
    values = dict(ALL_FOUR)
    del values[CameraId.RIGHT]
    grid = build_camera_grid(_frame_set(values), scale=0.5)
    assert grid.shape == (120, 200, 3)
    assert tuple(grid[119, 199]) == EMPTY_TILE_COLOR


def test_grid_resizes_cameras_with_a_different_size():
    """All tiles get the size of the first camera, even when another camera is bigger."""
    frame_set = _frame_set(ALL_FOUR)
    frame_set.frames[CameraId.RIGHT] = np.full((240, 400, 3), 40, dtype=np.uint8)
    grid = build_camera_grid(frame_set, scale=0.5)
    assert grid.shape == (120, 200, 3)


def test_grid_follows_a_custom_layout_and_rejects_a_bad_one():
    """Any layout works (here 1 row of 2); rows of different length are an error."""
    grid = build_camera_grid(_frame_set(ALL_FOUR), 0.5, layout=[[CameraId.LEFT, CameraId.FRONT]])
    assert grid.shape == (60, 200, 3)
    assert grid[59, 99, 0] == 30
    with pytest.raises(ValueError):
        build_camera_grid(_frame_set(ALL_FOUR), 0.5, layout=[[CameraId.LEFT], []])


def test_format_frame_info_shows_name_number_and_seconds_since_start():
    """Names in ms (factor 1_000_000): name 1500 is 2 ms after a start at name 1498."""
    factor = 1_000_000
    lines = format_frame_info(4, 10, 1500 * factor, 1498 * factor, name_to_ns_factor=factor)
    assert lines == ["frame 5 / 10   file 1500", "t = 0.002 s since start"]


def test_format_frame_info_marks_paused():
    """Paused playback is shown, so the user knows the step keys work."""
    lines = format_frame_info(0, 1, 7, 7, name_to_ns_factor=1, paused=True)
    assert lines[1] == "t = 0.000 s since start   PAUSED"
