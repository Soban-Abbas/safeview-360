"""Settings of the camera coverage and blind region (D5), read from configs/coverage.json.

The lens-circle angle is also used by D2 (GroundPositioner) to refuse points in the dark
fisheye ring, so both use the same number. Checked when loaded, so a bad file fails early.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

from safeview360.core.config import load_json_config

# Keys of the config. Keys starting with "_" (for example "_note") are comments.
CONFIG_KEYS = (
    "max_fisheye_angle_deg",
    "image_border_margin_px",
    "region_distance_m",
    "cell_size_m",
)

# Largest allowed fisheye angle from the lens axis, degrees. A ray at 180 degrees points
# straight back into the camera, so no lens can see that far.
MAX_ANGLE_DEG = 180.0

# Largest allowed region around the car, meters. D2 refuses ground points farther than its
# own maximum (20 m in configs/detection.json), so a bigger region would never be used.
MAX_REGION_DISTANCE_M = 20.0


@dataclass(frozen=True)
class CoverageConfig:
    """Settings of the coverage map.

    - max_fisheye_angle_deg: largest angle (degrees) between a fisheye viewing ray and the
      lens axis that still shows a real picture (the visible lens circle). Pinhole cameras
      ignore it.
    - image_border_margin_px: a camera sees a ground point WELL only if its pixel is at least
      this many pixels inside the image edge.
    - region_distance_m: the blind region is looked for only up to this distance (meters)
      from the car rectangle; farther points are never BLIND.
    - cell_size_m: side of one grid cell of the coverage map, meters.
    """

    max_fisheye_angle_deg: float
    image_border_margin_px: float
    region_distance_m: float
    cell_size_m: float

    def __post_init__(self) -> None:
        """Raise ValueError for a value that makes no sense (wrong type, NaN, out of range)."""
        for name in CONFIG_KEYS:
            value = getattr(self, name)
            # bool is refused, because in Python True counts as the number 1.
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"Coverage config: {name} must be a number, got {value!r}")
            if not math.isfinite(value):
                raise ValueError(f"Coverage config: {name} must be finite, got {value!r}")
        if not 0 < self.max_fisheye_angle_deg < MAX_ANGLE_DEG:
            raise ValueError(
                f"Coverage config: max_fisheye_angle_deg must be above 0 and below "
                f"{MAX_ANGLE_DEG}, got {self.max_fisheye_angle_deg!r}"
            )
        if self.image_border_margin_px < 0:
            raise ValueError(
                f"Coverage config: image_border_margin_px must be >= 0, "
                f"got {self.image_border_margin_px!r}"
            )
        if not 0 < self.region_distance_m <= MAX_REGION_DISTANCE_M:
            raise ValueError(
                f"Coverage config: region_distance_m must be above 0 and at most "
                f"{MAX_REGION_DISTANCE_M}, got {self.region_distance_m!r}"
            )
        if not 0 < self.cell_size_m <= self.region_distance_m:
            raise ValueError(
                f"Coverage config: cell_size_m must be above 0 and at most region_distance_m, "
                f"got {self.cell_size_m!r}"
            )


def coverage_config_from_dict(data: Dict[str, Any]) -> CoverageConfig:
    """Build a CoverageConfig from a parsed config dict; keys starting with "_" are ignored.

    Every key is required, and unknown keys are refused (a typo must not be ignored).
    """
    unknown = [key for key in data if not str(key).startswith("_") and key not in CONFIG_KEYS]
    if unknown:
        raise ValueError(f"Coverage config: unknown key(s) {unknown}")
    missing = [key for key in CONFIG_KEYS if key not in data]
    if missing:
        raise ValueError(f"Coverage config: missing key(s) {missing}")
    return CoverageConfig(**{key: data[key] for key in CONFIG_KEYS})


def load_coverage_config(path: str | Path) -> CoverageConfig:
    """Load the coverage settings from a JSON config file (for example configs/coverage.json)."""
    return coverage_config_from_dict(load_json_config(path))
