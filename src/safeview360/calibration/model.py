"""CalibrationFile: our own camera calibration format (schema, load, save, validate).

Every other module reads camera calibration ONLY through this class, so the system works
for any car and any 4 cameras. Importers (calibration/importers/) and our calibration tool
write it. On disk it is JSON with plain number lists so a human can read and edit it.
The format is described in docs/modules/B-calibration.md.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable

from safeview360.calibration.camera import (
    LENS_FISHEYE,
    LENS_MODELS,
    LENS_PINHOLE,
    CalibrationError,
    CameraCalibration,
    camera_from_dict,
    camera_to_dict,
)
from safeview360.calibration.validation import (
    check_camera,
    check_cameras_present,
    check_schema_version,
)
from safeview360.core.config import load_json_config
from safeview360.core.types import CameraId

# Names other modules can import from here (one place for everything calibration).
__all__ = [
    "LENS_FISHEYE",
    "LENS_MODELS",
    "LENS_PINHOLE",
    "SCHEMA_VERSION",
    "CalibrationError",
    "CalibrationFile",
    "CameraCalibration",
]

# Schema version written into NEW files. Raise it when the file format changes.
SCHEMA_VERSION = 1

# Keys at the top level of the JSON file.
FILE_KEYS = ("schema_version", "description", "cameras")

# Matches a JSON list that holds only numbers, spread over several lines by json.dumps.
# Used to put each matrix row on one line (see _to_readable_json).
_NUMBER_LIST = re.compile(r"\[\s*([-+0-9.eE,\s]+?)\s*\]")


@dataclass
class CalibrationFile:
    """Calibration of all cameras of one car.

    - cameras: calibration per camera position (CameraId.FRONT, ...).
    - schema_version: version of the file format (see SCHEMA_VERSION).
    - description: free text for humans, for example where the numbers came from.

    Why: one object that holds everything the geometry and bird's-eye code needs
    about the cameras, independent of the dataset or the car.
    """

    cameras: Dict[CameraId, CameraCalibration]
    schema_version: int = SCHEMA_VERSION
    description: str = ""

    def validate(self, required_cameras: Iterable[CameraId] = tuple(CameraId)) -> None:
        """Check the whole calibration and raise CalibrationError on the first problem.

        Inputs:
        - required_cameras: cameras that must be present. Default: all four.

        Output: nothing. Returns normally when everything is valid.

        Why: catch a broken calibration early with a clear message, instead of a
        strange bird's-eye image later.
        """

        check_schema_version(self.schema_version)
        check_cameras_present(self.cameras, required_cameras)
        for cam_id, cam in self.cameras.items():
            check_camera(cam_id.value, cam)

    def save(self, path: str | Path) -> None:
        """Validate, then write this calibration as a JSON file.

        Inputs: path = where to write (a .json file; folders must exist).
        Why validate first: a broken calibration should never reach the disk, because
        other programs trust the file.
        """

        self.validate()
        data = {
            "schema_version": self.schema_version,
            "description": self.description,
            "cameras": {cam_id.value: camera_to_dict(cam) for cam_id, cam in self.cameras.items()},
        }
        Path(path).write_text(_to_readable_json(data), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "CalibrationFile":
        """Read a calibration JSON file, check it, and return a CalibrationFile.

        Inputs: path = a .json file written by save() (or by hand, same format).
        Output: a valid CalibrationFile. Raises CalibrationError if the content is wrong,
        FileNotFoundError / ValueError (from load_json_config) if the file is missing or
        not valid JSON.

        Why validate here: every user of the file gets a checked calibration.
        """

        calib = cls.from_dict(load_json_config(path))
        calib.validate()
        return calib

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CalibrationFile":
        """Build a CalibrationFile from the parsed JSON object (structure checks only).

        Why separate from load(): importers and tests can build from a dict without a file.
        The schema version is checked FIRST, so a file from a newer program gets the
        clear "unsupported schema_version" error, not a confusing error about a field.
        """

        if "schema_version" not in data:
            raise CalibrationError('Calibration file is missing "schema_version"')
        check_schema_version(data["schema_version"])
        unknown = [key for key in data if key not in FILE_KEYS]
        if unknown:
            raise CalibrationError(
                f"Unknown key(s) in calibration file: {unknown}. Allowed: {list(FILE_KEYS)}"
            )
        description = data.get("description", "")
        if not isinstance(description, str):
            raise CalibrationError('"description" must be text')
        raw_cameras = data.get("cameras")
        if not isinstance(raw_cameras, dict):
            raise CalibrationError('"cameras" must be an object: camera name -> calibration')

        cameras: Dict[CameraId, CameraCalibration] = {}
        for name, entry in raw_cameras.items():
            try:
                cam_id = CameraId(name)
            except ValueError as e:
                allowed = [c.value for c in CameraId]
                raise CalibrationError(f'Unknown camera "{name}". Allowed: {allowed}') from e
            cameras[cam_id] = camera_from_dict(name, entry)

        return cls(cameras=cameras, schema_version=data["schema_version"], description=description)


def _to_readable_json(data: Dict[str, Any]) -> str:
    """Turn data into indented JSON text with each list of numbers on ONE line.

    Why: plain json.dumps(indent=2) puts every number on its own line, so a 4x4 matrix
    becomes 20 lines. With this, the matrix reads as 4 rows, like on paper.

    Known side effect: the pattern also matches number lists written inside a text value,
    for example a description "see [1,   2]" is saved as "see [1, 2]". Only spaces change,
    never the numbers, so this is harmless and kept simple on purpose.
    """

    text = json.dumps(data, indent=2)

    def join_numbers(match: re.Match) -> str:
        numbers = [part.strip() for part in match.group(1).split(",")]
        return "[" + ", ".join(numbers) + "]"

    return _NUMBER_LIST.sub(join_numbers, text) + "\n"
