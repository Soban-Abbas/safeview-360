"""Tests for ZoneDistances: defaults, checks and the `zones` block format."""

import math

import pytest

from safeview360.vehicle.validation import VehicleProfileError
from safeview360.vehicle.zone_distances import DEFAULT_RED_M, DEFAULT_YELLOW_M, ZoneDistances


def test_defaults_are_valid_and_in_order():
    """The defaults (0.5 m and 1.5 m) pass their own checks."""
    zones = ZoneDistances()
    zones.validate()
    assert (zones.red_m, zones.yellow_m) == (DEFAULT_RED_M, DEFAULT_YELLOW_M) == (0.5, 1.5)


def test_round_trip_through_dict():
    """to_dict then from_dict gives the same limits."""
    zones = ZoneDistances(red_m=0.8, yellow_m=2.0)
    assert zones.to_dict() == {"red_m": 0.8, "yellow_m": 2.0}
    assert ZoneDistances.from_dict(zones.to_dict()) == zones


@pytest.mark.parametrize(
    "red, yellow",
    [
        (1.5, 1.5),  # equal: the yellow zone would be empty
        (2.0, 1.5),  # swapped
    ],
)
def test_red_must_be_smaller_than_yellow(red, yellow):
    """red_m < yellow_m is required."""
    with pytest.raises(VehicleProfileError, match="smaller than"):
        ZoneDistances(red_m=red, yellow_m=yellow).validate()


@pytest.mark.parametrize("bad", [0, -0.5, math.nan, math.inf, True, "0.5", None])
def test_bad_numbers_are_refused(bad):
    """Zero, negative, NaN, infinite, bool, text and null are refused for each key."""
    with pytest.raises(VehicleProfileError, match="zones.red_m"):
        ZoneDistances(red_m=bad, yellow_m=1.5).validate()
    with pytest.raises(VehicleProfileError, match="zones.yellow_m"):
        ZoneDistances(red_m=0.5, yellow_m=bad).validate()


def test_block_must_be_an_object():
    """A list or number instead of an object is refused."""
    with pytest.raises(VehicleProfileError, match="must be an object"):
        ZoneDistances.from_dict([0.5, 1.5])


def test_unknown_key_in_block_is_refused():
    """A typo such as green_m is refused, not ignored."""
    with pytest.raises(VehicleProfileError, match="Unknown key"):
        ZoneDistances.from_dict({"red_m": 0.5, "yellow_m": 1.5, "green_m": 3.0})


def test_missing_key_in_block_is_refused():
    """Both keys are required when the block is there."""
    with pytest.raises(VehicleProfileError, match="missing"):
        ZoneDistances.from_dict({"red_m": 0.5})
