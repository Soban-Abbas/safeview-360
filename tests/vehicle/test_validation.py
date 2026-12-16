"""Tests for the single checks in vehicle/validation.py.

All numbers are small and fake. No dataset is needed.
"""

import math

import pytest

from safeview360.vehicle.validation import (
    LENGTH_SUM_TOLERANCE_M,
    VehicleProfileError,
    check_length_sum,
    check_name,
    check_optional_length,
    check_positive_length,
    check_schema_version,
    check_text,
    check_track_width,
)


def test_schema_version_1_is_accepted():
    """Version 1 is the only supported version."""
    check_schema_version(1)


@pytest.mark.parametrize("bad", [2, 0, "1", 1.0, True, None])
def test_schema_version_rejects_bad_values(bad):
    """Other versions, text, floats and bool are refused."""
    with pytest.raises(VehicleProfileError, match="schema_version"):
        check_schema_version(bad)


@pytest.mark.parametrize("bad", ["", "   ", None, 3])
def test_name_rejects_empty_or_not_text(bad):
    """The name must be non-empty text."""
    with pytest.raises(VehicleProfileError, match='"name"'):
        check_name(bad)


def test_text_rejects_number():
    """A description must be text."""
    with pytest.raises(VehicleProfileError, match='"description" must be text'):
        check_text("description", 5)


@pytest.mark.parametrize("good", [1, 0.5, 4.872])
def test_positive_length_accepts_positive_numbers(good):
    """Whole and decimal positive numbers pass."""
    check_positive_length("length_m", good)


@pytest.mark.parametrize("bad", [0, -1.0, math.nan, math.inf])
def test_positive_length_rejects_zero_negative_nan_inf(bad):
    """Zero, negative, NaN and infinite are refused."""
    with pytest.raises(VehicleProfileError, match="positive finite"):
        check_positive_length("length_m", bad)


@pytest.mark.parametrize("bad", [True, False, "4.8", None, [4.8]])
def test_positive_length_rejects_bool_and_non_numbers(bad):
    """bool must not pass as a number (True == 1 in Python); text and lists neither."""
    with pytest.raises(VehicleProfileError, match="must be a number"):
        check_positive_length("width_m", bad)


def test_optional_length_accepts_none():
    """None means unknown and is allowed."""
    check_optional_length("height_m", None)


def test_optional_length_still_checks_numbers():
    """A given value is checked like a required one."""
    with pytest.raises(VehicleProfileError, match='"height_m"'):
        check_optional_length("height_m", -1.0)


def test_length_sum_exact_passes():
    """1 + 2 + 1 = 4."""
    check_length_sum(4.0, 1.0, 2.0, 1.0)


def test_length_sum_within_tolerance_passes():
    """A difference just inside the tolerance is accepted (rounded brochure values)."""
    check_length_sum(4.0, 1.0, 2.0, 1.0 + LENGTH_SUM_TOLERANCE_M * 0.9)


def test_length_sum_outside_tolerance_fails():
    """A difference just outside the tolerance is refused, with the numbers in the message."""
    with pytest.raises(VehicleProfileError, match="must equal length_m"):
        check_length_sum(4.0, 1.0, 2.0, 1.0 + LENGTH_SUM_TOLERANCE_M * 1.1)


def test_track_width_none_and_equal_pass():
    """Unknown track width, or equal to the width, is fine."""
    check_track_width(None, 1.8)
    check_track_width(1.8, 1.8)


def test_track_width_wider_than_car_fails():
    """Wheels cannot be wider apart than the car body."""
    with pytest.raises(VehicleProfileError, match="cannot be larger"):
        check_track_width(1.9, 1.8)
