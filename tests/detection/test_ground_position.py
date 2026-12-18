"""Tests for detection/ground_position.py with hand-worked numbers (no dataset, no model)."""

from pathlib import Path

import pytest

from safeview360.detection.ground_position import (
    contact_pixel,
    distance_to_footprint_m,
    load_max_ground_distance_m,
    max_ground_distance_from_dict,
)

CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "detection.json"

# Car rectangle 2 m wide and 4 m long around the origin: x from -1 to 1, y from -2 to 2.
CORNERS = [(-1.0, 2.0), (1.0, 2.0), (1.0, -2.0), (-1.0, -2.0)]


def test_contact_pixel_is_bottom_centre_in_projector_pixels():
    """Box (70, 40, 90, 80): bottom-centre edge position (80, 80) -> pixel centre (79.5, 79.5)."""
    assert contact_pixel((70.0, 40.0, 90.0, 80.0)) == (79.5, 79.5)


@pytest.mark.parametrize(
    "point, expected",
    [
        ((0.0, 0.0), 0.0),  # car centre
        ((1.0, 2.0), 0.0),  # exactly on a corner
        ((-0.5, 1.9), 0.0),  # inside
        ((0.0, 2.6), 0.6),  # in front of the bumper
        ((0.3, -3.0), 1.0),  # behind the rear bumper
        ((-2.5, 0.0), 1.5),  # left of the car
        ((4.0, 1.0), 3.0),  # right of the car
        ((4.0, 6.0), 5.0),  # diagonal from the front-right corner: 3-4-5 triangle
    ],
)
def test_distance_to_footprint(point, expected):
    """Distance is measured to the rectangle, not to the car centre."""
    assert distance_to_footprint_m(point, CORNERS) == pytest.approx(expected)


def test_shipped_config_has_max_ground_distance():
    """configs/detection.json sets the maximum to 20 m (decided for D2)."""
    assert load_max_ground_distance_m(CONFIG_PATH) == 20.0


@pytest.mark.parametrize("value", [None, "20", True, 0, -5.0])
def test_bad_max_ground_distance_is_refused(value):
    """Missing, text, true/false, zero or negative values fail with a clear message."""
    data = {} if value is None else {"max_ground_distance_m": value}
    with pytest.raises(ValueError, match="max_ground_distance_m"):
        max_ground_distance_from_dict(data)
