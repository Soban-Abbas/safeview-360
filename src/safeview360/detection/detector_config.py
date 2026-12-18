"""Settings of the object detector, read from a JSON config (configs/detection.json).

Which model, how big its input image is, which classes count and how sure the detector must be
are settings, never hard-coded. This file does not need YOLO, so a bad config is found early.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Dict, Tuple

from safeview360.core.config import load_json_config

# Keys of the config. Keys starting with "_" (for example "_note") are comments.
CONFIG_KEYS = ("weights", "input_size_px", "confidence_threshold", "classes", "device")

# Keys in the same file that belong to other parts of module D; the detector ignores them.
# max_ground_distance_m is read by detection/ground_position.py (task D2).
OTHER_MODULE_KEYS = ("max_ground_distance_m",)

# YOLOv8 halves the image 5 times (2^5 = 32), so its input size must be a multiple of 32 pixels.
INPUT_SIZE_STEP_PX = 32


@dataclass(frozen=True)
class DetectorConfig:
    """Settings of the detector.

    - weights: path of the model file (*.pt, never committed).
    - input_size_px: longest side of the image given to the model, pixels. Smaller = faster,
      but small or far objects are missed.
    - confidence_threshold: detections below this are dropped (0 to 1).
    - classes: class names to keep, for example ("person", "car").
    - device: "cpu" (default) or a GPU name such as "cuda:0".
    """

    weights: str
    input_size_px: int
    confidence_threshold: float
    classes: Tuple[str, ...]
    device: str = "cpu"

    def __post_init__(self) -> None:
        """Check the values so a bad config fails early with a clear message."""
        if not self.weights:
            raise ValueError("weights must not be empty")
        if self.input_size_px <= 0 or self.input_size_px % INPUT_SIZE_STEP_PX != 0:
            raise ValueError(
                f"input_size_px must be a positive multiple of {INPUT_SIZE_STEP_PX}, "
                f"got {self.input_size_px}"
            )
        if not 0 <= self.confidence_threshold <= 1:
            raise ValueError(
                f"confidence_threshold must be between 0 and 1, got {self.confidence_threshold}"
            )
        if len(self.classes) == 0:
            raise ValueError("classes must name at least one class")
        if not self.device:
            raise ValueError("device must not be empty")


def detector_config_from_dict(data: Dict[str, Any]) -> DetectorConfig:
    """Build a DetectorConfig from a parsed config dict; keys starting with "_" are ignored.

    Raises ValueError naming the key if one is missing, unknown or of the wrong type.
    "device" may be left out (then "cpu").
    """
    unknown = [
        key
        for key in data
        if not str(key).startswith("_") and key not in CONFIG_KEYS + OTHER_MODULE_KEYS
    ]
    if unknown:
        raise ValueError(f"Detection config: unknown key(s) {unknown}")
    missing = [key for key in CONFIG_KEYS if key not in data and key != "device"]
    if missing:
        raise ValueError(f"Detection config: missing key(s) {missing}")

    device = data.get("device", "cpu")
    for key, value in (("weights", data["weights"]), ("device", device)):
        if not isinstance(value, str):
            raise ValueError(f"Detection config: {key} must be text, got {value!r}")
    # bool is checked too, because in Python True counts as the number 1.
    size = data["input_size_px"]
    if isinstance(size, bool) or not isinstance(size, int):
        raise ValueError(f"Detection config: input_size_px must be a whole number, got {size!r}")
    threshold = data["confidence_threshold"]
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise ValueError(
            f"Detection config: confidence_threshold must be a number, got {threshold!r}"
        )
    classes = data["classes"]
    if not isinstance(classes, list) or not all(isinstance(name, str) for name in classes):
        raise ValueError(f"Detection config: classes must be a list of names, got {classes!r}")
    return DetectorConfig(data["weights"], size, float(threshold), tuple(classes), device)


def load_detector_config(path: str | Path) -> DetectorConfig:
    """Load the detector settings from a JSON config file (for example configs/detection.json).

    A relative weights path is read from the folder of the config file and turned into a full
    path. Why: otherwise running from another folder would download a second copy there.
    """
    config = detector_config_from_dict(load_json_config(path))
    weights = (Path(path).resolve().parent / config.weights).resolve()
    return replace(config, weights=str(weights))
