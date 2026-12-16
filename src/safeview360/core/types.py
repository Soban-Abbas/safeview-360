"""Core shared types for SafeView-360.

This file defines small, reusable data structures used across modules.
Keep these simple and stable so other modules can depend on them.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict

import numpy as np


class CameraId(str, Enum):
    """The four camera positions around the car.

    Using an Enum (not free strings) prevents typos like "Left" vs "left".
    Values are short strings that are easy to read in logs and configs.
    """

    FRONT = "front"
    BACK = "back"
    LEFT = "left"
    RIGHT = "right"


@dataclass(frozen=True)
class FrameSet:
    """One synchronized set of frames from all (or some) cameras.

    - timestamp_ns: timestamp in nanoseconds (integer). This is used to sync cameras.
    - frames: mapping from CameraId to a BGR image as a numpy array (OpenCV format).
      Shape is usually (height, width, 3) with dtype uint8.

    Why dataclass: it gives a clear structure and good error messages if fields are missing.
    Why frozen=True: a FrameSet should not change after it is created (safer to pass around).
    """

    timestamp_ns: int
    frames: Dict[CameraId, np.ndarray]
