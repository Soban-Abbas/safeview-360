"""Settings of the alarm state machine (D4), read from a JSON config (configs/alarm.json).

How many frames confirm a zone, how long an alarm is held and what counts as a long gap
between frames are settings, never hard-coded. Checked when loaded, so a bad file fails early.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

from safeview360.core.config import load_json_config

# Keys of the config. Keys starting with "_" (for example "_note") are comments.
CONFIG_KEYS = ("confirm_frames", "hold_s", "max_gap_s", "yellow_warning")

# Largest allowed hold_s / max_gap_s, seconds (one hour). Far above any sensible value; it only
# stops a typo such as 1e300, which would otherwise crash later when turned into nanoseconds.
MAX_TIME_S = 3600.0


@dataclass(frozen=True)
class AlarmConfig:
    """Settings of the alarm state machine.

    - confirm_frames: how many detector frames IN A ROW must show the zone before the level
      turns on (2 = one noisy frame never starts it). 1 = turn on at once.
    - hold_s: seconds (frame time) the level stays on after the last frame that showed the
      zone, so it does not stop the moment the object is missed once.
    - max_gap_s: a gap between two frames longer than this (seconds) restarts a confirmation
      that was not finished, because the frames before the gap are too old to count.
    - yellow_warning: True = YELLOW gives the WARNING level; False = only RED/BLIND matter.
    """

    confirm_frames: int = 2
    hold_s: float = 1.0
    max_gap_s: float = 1.0
    yellow_warning: bool = True

    def __post_init__(self) -> None:
        """Raise ValueError for a value that makes no sense (zero, negative, NaN, infinite).

        Why: a NaN or infinite hold time would keep an alarm on forever or never; a type error
        (for example True for a count) is refused too, because in Python True counts as 1.
        """
        count = self.confirm_frames
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise ValueError(f"confirm_frames must be a whole number >= 1, got {count!r}")
        for name in ("hold_s", "max_gap_s"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be a number, got {value!r}")
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be a finite number > 0, got {value!r}")
            if value > MAX_TIME_S:
                raise ValueError(f"{name} must be at most {MAX_TIME_S} s, got {value!r}")
        if not isinstance(self.yellow_warning, bool):
            raise ValueError(f"yellow_warning must be true or false, got {self.yellow_warning!r}")


def alarm_config_from_dict(data: Dict[str, Any]) -> AlarmConfig:
    """Build an AlarmConfig from a parsed config dict; keys starting with "_" are ignored.

    Every key is required, so the file always says the full behaviour. Raises ValueError naming
    the key if one is missing or unknown (a typo such as "hold_sec" must not be ignored).
    """
    unknown = [key for key in data if not str(key).startswith("_") and key not in CONFIG_KEYS]
    if unknown:
        raise ValueError(f"Alarm config: unknown key(s) {unknown}")
    missing = [key for key in CONFIG_KEYS if key not in data]
    if missing:
        raise ValueError(f"Alarm config: missing key(s) {missing}")
    return AlarmConfig(
        confirm_frames=data["confirm_frames"],
        hold_s=data["hold_s"],
        max_gap_s=data["max_gap_s"],
        yellow_warning=data["yellow_warning"],
    )


def load_alarm_config(path: str | Path) -> AlarmConfig:
    """Load the alarm settings from a JSON config file (for example configs/alarm.json)."""
    return alarm_config_from_dict(load_json_config(path))
