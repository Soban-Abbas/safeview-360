"""Tests for the blind-region overlay (birdseye/blind_overlay.py)."""

import numpy as np
import pytest

from safeview360.birdseye.blind_overlay import build_blind_overlay, draw_blind_overlay
from safeview360.birdseye.canvas import BirdseyeCanvas
from safeview360.detection.coverage import CoverageMap

# Coverage grid of 1 m cells around a car 2 m wide and 4 m long (x -1..1, y -2..2), region 2 m.
CORNERS = ((-1.0, 2.0), (1.0, 2.0), (1.0, -2.0), (-1.0, -2.0))
GRID = BirdseyeCanvas(1.0, -3.0, 3.0, -4.0, 4.0)  # 6 x 8 cells


def _coverage_seen_except_back() -> CoverageMap:
    """Every cell seen by one camera except the back row (y from -4 to -3): 0 cameras."""
    counts = np.ones((8, 6), dtype=np.int64)
    counts[7, :] = 0
    return CoverageMap(GRID, counts, CORNERS, 2.0)


def test_mask_marks_only_the_unseen_cells():
    # Display canvas: 2 px per meter over the same ground.
    canvas = BirdseyeCanvas(2.0, -3.0, 3.0, -4.0, 4.0)
    mask = build_blind_overlay(_coverage_seen_except_back(), canvas)
    assert mask.shape == (16, 12)
    assert not mask[:14, :].any()  # every cell in front of the back metre is seen
    assert mask[14:, 2:10].all()  # the back metre behind the car (x -2..2) is blind
    # Pixel (column 0, row 15) has its centre at (-2.75, -3.75): 1.75 m past the car side and
    # past the rear bumper, so sqrt(1.75^2 + 1.75^2) = 2.47 m > the 2 m region: not blind.
    assert not mask[15, 0]
    assert not mask[15, 11]


def test_draw_tints_half_magenta():
    image = np.zeros((2, 2, 3), dtype=np.uint8)
    mask = np.array([[True, False], [False, False]])
    result = draw_blind_overlay(image, mask)
    assert result[0, 0].tolist() == [128, 0, 128]  # half of (255, 0, 255), rounded
    assert result[1, 1].tolist() == [0, 0, 0]
    assert image[0, 0].tolist() == [0, 0, 0]  # the input is not changed


def test_draw_refuses_a_mask_of_another_size():
    with pytest.raises(ValueError, match="does not match"):
        draw_blind_overlay(np.zeros((2, 2, 3), np.uint8), np.zeros((3, 2), bool))
