"""Checks used by VehicleProfile.validate().

Each function checks ONE thing and raises VehicleProfileError with a message that names
the field, so a person can fix the JSON file by hand. All lengths are in meters.
"""

from __future__ import annotations

import math
from typing import Optional


class VehicleProfileError(ValueError):
    """Raised when a vehicle profile file or VehicleProfile object is not valid.

    Why a separate class: callers (UI, CLI) can catch profile problems and show the
    message to the user, without catching every other ValueError in the program.
    """


# Schema versions this code can read. Add a number here only together with code that reads it.
SUPPORTED_SCHEMA_VERSIONS = (1,)

# How far (meters) front overhang + wheelbase + rear overhang may differ from the length.
# 0.005 m = 5 mm: car brochures give lengths rounded to whole millimetres, so a sum of three
# rounded values can be off by about 1.5 mm. 5 mm still catches a real mistake, such as the
# 0.900 m rear overhang in the dataset stitch.json (that sum is 79 mm short).
LENGTH_SUM_TOLERANCE_M = 0.005


def check_schema_version(version: object) -> None:
    """Check that the file's schema_version is one this code can read.

    Inputs: version = the value from the file (any type).
    Why: if the format changes later, an old program must refuse a new file clearly
    instead of reading it wrongly.
    """

    # bool is a subclass of int in Python, so reject it explicitly.
    if not isinstance(version, int) or isinstance(version, bool):
        raise VehicleProfileError(f"schema_version must be a whole number, got {version!r}")
    if version not in SUPPORTED_SCHEMA_VERSIONS:
        raise VehicleProfileError(
            f"Unsupported schema_version {version}. Supported: {list(SUPPORTED_SCHEMA_VERSIONS)}"
        )


def check_name(name: object) -> None:
    """Check that the profile name is non-empty text.

    Why: the installer wizard shows the name in a list; an empty name cannot be chosen.
    """

    if not isinstance(name, str) or not name.strip():
        raise VehicleProfileError(f'"name" must be non-empty text, got {name!r}')


def check_text(field: str, value: object) -> None:
    """Check that an optional free-text field (such as description) is text.

    Inputs: field = key name for the message, value = the value to check.
    """

    if not isinstance(value, str):
        raise VehicleProfileError(f'"{field}" must be text, got {value!r}')


def check_positive_length(field: str, value: object) -> None:
    """Check that a length is a positive, finite number (meters).

    Inputs: field = key name for the message, value = the value to check.
    Why: a zero, negative, NaN or infinite size would draw a broken car icon or a
    zone with no size, far away from the real mistake. bool is rejected because
    Python treats True as the number 1, and `"width_m": true` is surely a typo.
    """

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise VehicleProfileError(f'"{field}" must be a number in meters, got {value!r}')
    if not math.isfinite(value) or value <= 0:
        raise VehicleProfileError(
            f'"{field}" must be a positive finite number in meters, got {value!r}'
        )


def check_optional_length(field: str, value: object) -> None:
    """Like check_positive_length, but None (unknown) is also allowed.

    Why: some numbers (height, track width) are not known for every car, and we
    must not invent them. None means "unknown".
    """

    if value is not None:
        check_positive_length(field, value)


def check_length_sum(
    length_m: float, front_overhang_m: float, wheelbase_m: float, rear_overhang_m: float
) -> None:
    """Check front overhang + wheelbase + rear overhang = length (within the tolerance).

    Seen from the side, the car length is made of exactly these three parts:
    front bumper -> front axle (front overhang), front axle -> rear axle (wheelbase),
    rear axle -> rear bumper (rear overhang). If they do not add up, one number is wrong.
    Call only after each number passed check_positive_length.
    """

    total = front_overhang_m + wheelbase_m + rear_overhang_m
    if abs(total - length_m) > LENGTH_SUM_TOLERANCE_M:
        raise VehicleProfileError(
            "front_overhang_m + wheelbase_m + rear_overhang_m must equal length_m "
            f"(within {LENGTH_SUM_TOLERANCE_M} m): {front_overhang_m} + {wheelbase_m} + "
            f"{rear_overhang_m} = {total:.4f}, but length_m = {length_m}"
        )


def check_track_width(track_width_m: Optional[float], width_m: float) -> None:
    """Check that the track width (if known) is not larger than the car width.

    Track width = distance between the centres of the left and right wheels. The wheels
    sit inside the body, so the track can never be wider than the car.
    Call only after both numbers passed their length checks.
    """

    if track_width_m is not None and track_width_m > width_m:
        raise VehicleProfileError(
            f"track_width_m ({track_width_m}) cannot be larger than width_m ({width_m})"
        )
