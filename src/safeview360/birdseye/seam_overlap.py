"""Where a seam may move: the overlap region of two neighbouring cameras (task C4).

Each car corner has a seam between two neighbouring cameras (seam_fixed.py). Near the corner
both cameras see the same ground: the overlap region. The seam can only be turned inside it,
because on both sides of the seam there must be a camera that sees the ground. This file
finds, once per run and per corner:
- the overlap region (a mask on the canvas);
- the smallest and largest angle the seam may have.

It does NOT choose an angle. seam_adjust.py applies a given angle; the smart seam (C5) will
decide which angle is best.

Limits: "sees the ground" is the `valid` mask of warp.py: flat ground, car body not modelled.
A pixel where a camera really sees the car body or a dark lens corner still counts as seen.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

from safeview360.core.config import load_json_config

# Keys of the config. Keys starting with "_" (for example "_note") are comments.
LIMIT_KEYS = ("seam_length_m", "angle_step_deg", "side_margin_deg")


@dataclass(frozen=True)
class SeamLimits:
    """Settings for how far a seam may turn (configs/seam_overlap.json).

    - seam_length_m: the seam must stay in the overlap from the car corner up to this
      distance (or up to the canvas edge, if that is nearer), meters (> 0).
    - angle_step_deg: step of the angle search, degrees (> 0).
    - side_margin_deg: smallest angle between the seam and a car side (> 0 and < 45).
    """

    seam_length_m: float
    angle_step_deg: float
    side_margin_deg: float

    def __post_init__(self) -> None:
        """Check the numbers so a bad config fails early with a clear message."""
        if not (math.isfinite(self.seam_length_m) and self.seam_length_m > 0):
            raise ValueError(f"seam_length_m must be > 0, got {self.seam_length_m}")
        if not (math.isfinite(self.angle_step_deg) and self.angle_step_deg > 0):
            raise ValueError(f"angle_step_deg must be > 0, got {self.angle_step_deg}")
        if not 0 < self.side_margin_deg < 45:
            raise ValueError(
                f"side_margin_deg must be between 0 and 45, got {self.side_margin_deg}"
            )


def seam_limits_from_dict(data: Dict[str, Any]) -> SeamLimits:
    """Build SeamLimits from a parsed config dict; keys starting with "_" are ignored.

    Raises ValueError naming the key if one is missing, unknown or not a number.
    """
    missing = [key for key in LIMIT_KEYS if key not in data]
    if missing:
        raise ValueError(f"Seam overlap config: missing key(s) {missing}")
    unknown = [key for key in data if not str(key).startswith("_") and key not in LIMIT_KEYS]
    if unknown:
        raise ValueError(f"Seam overlap config: unknown key(s) {unknown}")
    for key in LIMIT_KEYS:
        if isinstance(data[key], bool) or not isinstance(data[key], (int, float)):
            raise ValueError(f"Seam overlap config: {key} must be a number, got {data[key]!r}")
    return SeamLimits(*(float(data[key]) for key in LIMIT_KEYS))


def load_seam_limits(path: str | Path) -> SeamLimits:
    """Load the seam limits from a JSON config file (for example configs/seam_overlap.json)."""
    return seam_limits_from_dict(load_json_config(path))
