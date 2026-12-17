"""The real object detector: pretrained YOLOv8 from the Ultralytics package (task D1).

Ultralytics (and PyTorch) is an optional install: pip install -e ".[detection]". It is imported
only when a YoloDetector is created, so the rest of the program, the tests and CI work without
it. Everything specific to YOLO stays in this file.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np

from safeview360.detection.detector import Detection, Detector, check_frame
from safeview360.detection.detector_config import DetectorConfig

logger = logging.getLogger(__name__)

# Where Ultralytics publishes its official model files (shown when a download fails).
WEIGHTS_PAGE = "https://github.com/ultralytics/assets/releases"


def load_yolo_model(weights: str) -> Any:
    """Load a YOLO model file with Ultralytics.

    If the file does not exist and has an official name (for example yolov8s.pt), Ultralytics
    downloads it to that path from its GitHub releases (ultralytics/assets). This needs
    internet once; later runs use the saved file.
    Raises ImportError with the install command if Ultralytics is missing, and ConnectionError
    saying where to put the file by hand if the download fails.
    """
    try:
        from ultralytics import YOLO
    except ImportError as e:
        raise ImportError(
            'The YOLO detector needs Ultralytics. Install it with: pip install -e ".[detection]"'
        ) from e
    try:
        return YOLO(weights)
    except ConnectionError as e:
        raise ConnectionError(
            f"Could not download the YOLO weights (no internet?). Download "
            f"{Path(weights).name} by hand from {WEIGHTS_PAGE} and save it as {weights}"
        ) from e


def class_ids_for(names: Dict[int, str], wanted: Sequence[str]) -> List[int]:
    """Turn class names from the config into the numbers the model uses.

    Inputs: names (the model's own table, number -> name), wanted (names from the config).
    Raises ValueError if the model does not know a name. Why: a typo such as "persn" would
    otherwise silently switch off the detection of people.
    """
    id_of_name = {name: class_id for class_id, name in names.items()}
    unknown = [name for name in wanted if name not in id_of_name]
    if unknown:
        raise ValueError(f"The model does not know the class(es) {unknown}")
    return [id_of_name[name] for name in wanted]


class YoloDetector(Detector):
    """Detector that uses a pretrained YOLO model with the settings of a DetectorConfig."""

    def __init__(self, config: DetectorConfig, model: Any = None) -> None:
        """Load the model (slow, do it once per run) and look up the wanted classes.

        Inputs: config, model (only for tests: a fake model instead of real weights).
        """
        self._config = config
        self._model = load_yolo_model(config.weights) if model is None else model
        self._class_ids = class_ids_for(self._model.names, config.classes)
        logger.info("YOLO ready: %s on %s", config.weights, config.device)

    def detect(self, frame: np.ndarray) -> List[Detection]:
        """Find the wanted objects in one raw BGR frame, boxes in pixels of that frame."""
        return self.detect_batch([frame])[0]

    def detect_batch(self, frames: Sequence[np.ndarray]) -> List[List[Detection]]:
        """Find the wanted objects in several frames with one call of the model.

        Ultralytics shrinks each frame to input_size_px, drops weak and unwanted detections and
        scales the boxes back to the size of the raw frame.
        Raises ValueError if a frame is not a normal colour image (check_frame).
        """
        for frame in frames:
            check_frame(frame)
        if len(frames) == 0:
            return []
        results = self._model.predict(
            list(frames),
            imgsz=self._config.input_size_px,
            conf=self._config.confidence_threshold,
            classes=self._class_ids,
            device=self._config.device,
            verbose=False,
        )
        return [self._to_detections(result) for result in results]

    def _to_detections(self, result: Any) -> List[Detection]:
        """Turn one Ultralytics result into our plain list (normal Python numbers, no tensors).

        result.boxes.data is a table with one row per object:
        left, top, right, bottom, confidence, class number.
        """
        detections = []
        for left, top, right, bottom, confidence, class_id in result.boxes.data.tolist():
            detections.append(
                Detection(
                    label=self._model.names[int(class_id)],
                    confidence=confidence,
                    box_xyxy=(left, top, right, bottom),
                )
            )
        return detections
