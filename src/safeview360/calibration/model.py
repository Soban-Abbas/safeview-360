"""CalibrationFile: our own camera calibration format (schema, load, save, validate).

Every other module reads camera calibration ONLY through this class, so the system works
for any car and any 4 cameras. Importers (calibration/importers/) and our calibration tool
write it. On disk it is JSON with plain number lists so a human can read and edit it.
The format is described in docs/modules/B-calibration.md.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable

from safeview360.calibration.camera import (
    LENS_FISHEYE,
    LENS_MODELS,
    LENS_PINHOLE,
    CalibrationError,
    CameraCalibration,
)
from safeview360.calibration.validation import (
    check_camera,
    check_cameras_present,
    check_schema_version,
)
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
