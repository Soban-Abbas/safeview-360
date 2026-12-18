"""VehicleProfile: the size of one car, as a JSON file (schema, load, save, validate).

Every other module reads car dimensions ONLY through this class, so the system works for
any car: the car icon in the bird's-eye view (C3), the parking guide lines (E6) and the
distance to the car rectangle for the safety zones (D2, D3). Nothing car-specific is
written in code; a new car is a new JSON file in configs/vehicles/.

Lengths are in meters, in the vehicle frame (docs/ARCHITECTURE.md): X right, Y forward,
Z up, origin on the ground at the centre of the car footprint (middle of length and width).
The format is described in docs/modules/B-calibration.md.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from safeview360.core.config import load_json_config
from safeview360.vehicle.validation import (
    VehicleProfileError,
    check_length_sum,
    check_name,
    check_optional_length,
    check_positive_length,
    check_schema_version,
    check_text,
    check_track_width,
)
from safeview360.vehicle.zone_distances import ZoneDistances

# Names other modules can import from here (one place for everything about the profile).
__all__ = ["SCHEMA_VERSION", "VehicleProfile", "VehicleProfileError", "ZoneDistances"]

# Schema version written into NEW files. Raise it when the file format changes.
SCHEMA_VERSION = 1

# Lengths (meters) that every profile must have.
REQUIRED_LENGTH_KEYS = (
    "length_m",
    "width_m",
    "wheelbase_m",
    "front_overhang_m",
    "rear_overhang_m",
)

# Keys that must be in every file.
REQUIRED_KEYS = ("schema_version", "name") + REQUIRED_LENGTH_KEYS

# Keys that may be left out (or set to null for the numbers = unknown). `zones` (task D3) may
# only be left out, not null: without it the defaults in vehicle/zone_distances.py are used, so
# files written before D3 still load with the same schema_version 1.
OPTIONAL_KEYS = ("description", "height_m", "track_width_m", "zones")

# Order of the keys in a saved file (required and optional mixed, so it reads naturally).
FILE_KEYS = (
    "schema_version",
    "name",
    "description",
    "length_m",
    "width_m",
    "height_m",
    "wheelbase_m",
    "front_overhang_m",
    "rear_overhang_m",
    "track_width_m",
    "zones",
)


@dataclass
class VehicleProfile:
    """Outer size of one car, in meters.

    - name: shown to the user, for example in the installer wizard.
    - length_m, width_m: outer size of the body seen from above (bumper to bumper,
      body side to body side, without mirrors).
    - wheelbase_m: front axle centre to rear axle centre.
    - front_overhang_m, rear_overhang_m: bumper to nearest axle centre.
      front_overhang_m + wheelbase_m + rear_overhang_m must equal length_m.
    - height_m, track_width_m: optional, None when unknown (never invented).
      track_width_m = left wheel centre to right wheel centre.
    - zones: safety-zone limits (task D3), or None = not in the file, use the defaults.
      Read them with zone_distances(), which applies the defaults.
    - description: free text, for example where the numbers came from.
    - schema_version: version of the file format (see SCHEMA_VERSION).

    Why: one object with everything about the car's size that drawing, parking lines
    and zones need, independent of the dataset or the car model.
    """

    name: str
    length_m: float
    width_m: float
    wheelbase_m: float
    front_overhang_m: float
    rear_overhang_m: float
    height_m: Optional[float] = None
    track_width_m: Optional[float] = None
    description: str = ""
    schema_version: int = SCHEMA_VERSION
    # Last field, so code that builds a profile by position keeps working.
    zones: Optional[ZoneDistances] = None

    def validate(self) -> None:
        """Check the whole profile and raise VehicleProfileError on the first problem.

        Output: nothing. Returns normally when everything is valid.
        Why: catch a wrong car size early with a clear message, instead of a car icon
        of the wrong size or a wrong distance to the car later.
        """

        check_schema_version(self.schema_version)
        check_name(self.name)
        check_text("description", self.description)
        for field in REQUIRED_LENGTH_KEYS:
            check_positive_length(field, getattr(self, field))
        check_optional_length("height_m", self.height_m)
        check_optional_length("track_width_m", self.track_width_m)
        check_length_sum(
            self.length_m, self.front_overhang_m, self.wheelbase_m, self.rear_overhang_m
        )
        check_track_width(self.track_width_m, self.width_m)
        if self.zones is not None:
            # A plain dict here (instead of ZoneDistances) would crash later with an unclear
            # AttributeError; say clearly what is expected.
            if not isinstance(self.zones, ZoneDistances):
                raise VehicleProfileError(
                    f'"zones" must be a ZoneDistances (or null), got {type(self.zones).__name__}'
                )
            self.zones.validate()

    def zone_distances(self) -> ZoneDistances:
        """Return the safety-zone limits of this car: its `zones` block, or the defaults.

        Why a method: callers (zones, drawing) never have to know whether the file had the
        block; the defaults stay in one place (vehicle/zone_distances.py).
        """

        if self.zones is None:
            return ZoneDistances()
        return self.zones

    def footprint_corners_m(self) -> List[Tuple[float, float]]:
        """Return the 4 corners of the car seen from above, (x, y) in the vehicle frame.

        Order: front-left, front-right, rear-right, rear-left (clockwise seen from above).
        The origin is the centre of the footprint, so the corners are simply plus/minus
        half the width (x) and half the length (y).

        Why: the car icon (C3), the distance to the car rectangle (D2) and the rear bumper
        line for the guide lines (E6) all need the same rectangle. Writing it once here
        keeps the origin convention in one place.
        """

        half_w = self.width_m / 2.0
        half_l = self.length_m / 2.0
        return [(-half_w, half_l), (half_w, half_l), (half_w, -half_l), (-half_w, -half_l)]

    def front_axle_y_m(self) -> float:
        """Return the Y position (meters) of the front axle centre in the vehicle frame.

        Front bumper is at +length/2; the axle is front_overhang_m behind it.
        Why: the origin is the middle of the LENGTH, not of the wheelbase (they differ
        when the overhangs differ), so callers must not assume the axles are symmetric.
        """

        return self.length_m / 2.0 - self.front_overhang_m

    def rear_axle_y_m(self) -> float:
        """Return the Y position (meters) of the rear axle centre in the vehicle frame.

        Rear bumper is at -length/2; the axle is rear_overhang_m in front of it.
        Why: same as front_axle_y_m (used for drawing wheels and for guide lines).
        """

        return -self.length_m / 2.0 + self.rear_overhang_m

    def to_dict(self) -> Dict[str, Any]:
        """Return the profile as a plain dict in the file's key order.

        Unknown optional numbers are written as null, so a person editing the file sees
        that the field exists. `zones` is written only when it is set, so a file without
        the block is saved back unchanged (still using the defaults).
        Why separate from save(): tests and the UI can use it.
        """

        data = {key: getattr(self, key) for key in FILE_KEYS if key != "zones"}
        if self.zones is not None:
            data["zones"] = self.zones.to_dict()
        return data

    def save(self, path: str | Path) -> None:
        """Validate, then write this profile as a JSON file.

        Inputs: path = where to write (a .json file; folders must exist).
        Why validate first: a broken profile should never reach the disk, because
        other programs trust the file.
        """

        self.validate()
        text = json.dumps(self.to_dict(), indent=2) + "\n"
        Path(path).write_text(text, encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "VehicleProfile":
        """Read a vehicle profile JSON file, check it, and return a VehicleProfile.

        Inputs: path = a .json file written by save() (or by hand, same format).
        Output: a valid VehicleProfile. Raises VehicleProfileError if the content is
        wrong, FileNotFoundError / ValueError (from load_json_config) if the file is
        missing or not valid JSON.

        Why validate here: every user of the file gets a checked profile.
        """

        profile = cls.from_dict(load_json_config(path))
        profile.validate()
        return profile

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "VehicleProfile":
        """Build a VehicleProfile from the parsed JSON object (structure checks only).

        Value checks are done by validate(). The schema version is checked FIRST, so a
        file from a newer program gets the clear "unsupported schema_version" error, not
        a confusing error about a field. Why separate from load(): tests and a future
        "custom car" builder can build from a dict without a file.
        """

        if "schema_version" not in data:
            raise VehicleProfileError('Vehicle profile is missing "schema_version"')
        check_schema_version(data["schema_version"])
        unknown = [key for key in data if key not in FILE_KEYS]
        if unknown:
            raise VehicleProfileError(
                f"Unknown key(s) in vehicle profile: {unknown}. Allowed: {list(FILE_KEYS)}"
            )
        missing = [key for key in REQUIRED_KEYS if key not in data]
        if missing:
            raise VehicleProfileError(f"Vehicle profile is missing key(s): {missing}")

        # description may be missing (empty text); height_m and track_width_m may be
        # missing or null (unknown); zones may be missing (defaults are used).
        zones = None
        if "zones" in data:
            zones = ZoneDistances.from_dict(data["zones"])
        return cls(
            name=data["name"],
            length_m=data["length_m"],
            width_m=data["width_m"],
            wheelbase_m=data["wheelbase_m"],
            front_overhang_m=data["front_overhang_m"],
            rear_overhang_m=data["rear_overhang_m"],
            height_m=data.get("height_m"),
            track_width_m=data.get("track_width_m"),
            zones=zones,
            description=data.get("description", ""),
            schema_version=data["schema_version"],
        )
