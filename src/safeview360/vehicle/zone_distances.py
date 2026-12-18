"""Safety-zone distances of one car: the optional `zones` block of a vehicle profile (task D3).

Zones are measured in meters from the car RECTANGLE (the footprint), not from the car centre:
- red:    distance <= red_m              (very near: the alarm zone, task D4)
- yellow: red_m < distance <= yellow_m   (near: warning)
- green:  distance > yellow_m            (farther; D2 already drops points beyond 20 m)

A profile file without a `zones` block uses the defaults below. They are written ONLY here,
so every module gets the same numbers. The same distances are used on every side of the car
and for every object class (team decision, docs/DECISIONS.md).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict

from safeview360.vehicle.validation import VehicleProfileError

# Default red limit, meters from the car rectangle. Low-speed parking: an object closer than
# half a meter is about to be touched. Also one of the proposal's test distances (0.5, 1, 2 m).
DEFAULT_RED_M = 0.5

# Default yellow limit, meters from the car rectangle: about one step for a person, enough
# warning at parking speed before the red zone is reached.
DEFAULT_YELLOW_M = 1.5

# Keys inside the `zones` block of a profile file (both required when the block is there).
ZONE_KEYS = ("red_m", "yellow_m")


@dataclass(frozen=True)
class ZoneDistances:
    """Outer limits of the red and yellow zones, meters from the car rectangle.

    - red_m: a distance <= red_m is RED.
    - yellow_m: a distance > red_m and <= yellow_m is YELLOW; farther is GREEN.
    Must hold: 0 < red_m < yellow_m, both finite.
    Why one small class: the profile, the zone classifier (detection/zones.py) and the
    drawing helper (birdseye/zone_overlay.py) all read the same two numbers.
    """

    red_m: float = DEFAULT_RED_M
    yellow_m: float = DEFAULT_YELLOW_M

    def validate(self) -> None:
        """Raise VehicleProfileError unless both limits are positive, finite and red < yellow.

        Why: a zero, negative or swapped limit would silently make a zone disappear (for
        example yellow <= red means nothing is ever yellow), so it must be refused loudly.
        """
        for key in ZONE_KEYS:
            value = getattr(self, key)
            # bool is refused too, because in Python True counts as the number 1.
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise VehicleProfileError(
                    f'"zones.{key}" must be a number in meters, got {value!r}'
                )
            if not math.isfinite(value) or value <= 0:
                raise VehicleProfileError(
                    f'"zones.{key}" must be a positive finite number in meters, got {value!r}'
                )
        if not self.red_m < self.yellow_m:
            raise VehicleProfileError(
                f'"zones.red_m" ({self.red_m}) must be smaller than "zones.yellow_m" '
                f"({self.yellow_m}): the red zone lies inside the yellow zone"
            )

    def to_dict(self) -> Dict[str, Any]:
        """Return the block as it is written in the profile file."""
        return {key: getattr(self, key) for key in ZONE_KEYS}

    @classmethod
    def from_dict(cls, data: object) -> "ZoneDistances":
        """Build ZoneDistances from the parsed `zones` block (structure checks only).

        Raises VehicleProfileError if the block is not an object, has an unknown key or misses
        a key. Values are checked by validate(). Why both keys required: a half-filled block
        mixed with a default is easy to misread (for example red 2.0 with the default yellow
        1.5 would be refused with a confusing message).
        """
        if not isinstance(data, dict):
            raise VehicleProfileError(f'"zones" must be an object, got {data!r}')
        unknown = [key for key in data if key not in ZONE_KEYS]
        if unknown:
            raise VehicleProfileError(
                f'Unknown key(s) in "zones": {unknown}. Allowed: {list(ZONE_KEYS)}'
            )
        missing = [key for key in ZONE_KEYS if key not in data]
        if missing:
            raise VehicleProfileError(f'"zones" is missing key(s): {missing}')
        return cls(red_m=data["red_m"], yellow_m=data["yellow_m"])
