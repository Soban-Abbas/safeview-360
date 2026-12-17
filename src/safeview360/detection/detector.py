"""What an object detector gives back, and the small interface every detector follows (task D1).

Detection runs on the RAW camera frames, not on the bird's-eye view, so an object can raise an
alarm even if it is cut or hidden at a seam. This file knows nothing about YOLO: the real
detector is in yolo_detector.py, and tests use a fake one. Positions here are only in pixels;
task D2 turns them into ground meters.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from safeview360.core.types import CameraId, FrameSet


@dataclass(frozen=True)
class Detection:
    """One object found in one raw camera frame.

    - label: class name, for example "car" or "person".
    - confidence: how sure the detector is, 0 to 1.
    - box_xyxy: rectangle (left, top, right, bottom) in pixels of the RAW frame, as floats.
      The origin is the top-left corner of the image, x = column (to the right), y = row
      (down). Every detector must keep the box inside the frame: 0 <= left <= right <= width
      and 0 <= top <= bottom <= height. (YOLO: Ultralytics already cuts boxes at the edge.)
    - camera: which camera saw it. None when a single frame was given to the detector,
      because an image does not say which camera made it; detect_frame_set fills it in.
    - ground_xy_m: position on the ground in the vehicle frame, meters. Always None here;
      task D2 fills it in.
    """

    label: str
    confidence: float
    box_xyxy: Tuple[float, float, float, float]
    camera: Optional[CameraId] = None
    ground_xy_m: Optional[Tuple[float, float]] = None


def check_frame(frame: np.ndarray) -> None:
    """Raise ValueError if `frame` is not a normal colour image (height, width, 3) of uint8.

    Why: a model can accept a grey or float image and simply find nothing. That looks like
    "the road is empty", which is dangerous, so every detector calls this first.
    """
    if not isinstance(frame, np.ndarray):
        raise ValueError(f"Frame must be a numpy image, got {type(frame).__name__}")
    if frame.ndim != 3 or frame.shape[2] != 3 or frame.size == 0:
        raise ValueError(f"Frame must have shape (height, width, 3), got {frame.shape}")
    if frame.dtype != np.uint8:
        raise ValueError(f"Frame must be uint8 (0 to 255), got {frame.dtype}")


class Detector(ABC):
    """Something that finds objects in a camera frame.

    Why an interface: the rest of the program only calls these methods, so YOLO can be
    replaced later, and tests can use a fake detector without any model.
    """

    @abstractmethod
    def detect(self, frame: np.ndarray) -> List[Detection]:
        """Find the objects in one raw BGR frame (height, width, 3).

        Empty list = nothing found. A wrong kind of frame is a ValueError (use check_frame).
        """

    def detect_batch(self, frames: Sequence[np.ndarray]) -> List[List[Detection]]:
        """Find the objects in several frames: one result list per frame, in the same order.

        This default simply calls detect() for each frame. A detector that can do several
        frames at once may replace it.
        """
        return [self.detect(frame) for frame in frames]


def detect_frame_set(detector: Detector, frame_set: FrameSet) -> Dict[CameraId, List[Detection]]:
    """Run the detector on every camera of a FrameSet.

    Inputs: detector, frame_set (any number of cameras).
    Output: camera -> its detections, with `camera` filled in. A camera that sees nothing has
    an empty list, so "nothing found" and "camera missing" are not mixed up.
    Why: zones and alarm need to know which camera saw the object.
    """
    cameras = list(frame_set.frames)
    results = detector.detect_batch([frame_set.frames[camera] for camera in cameras])
    if len(results) != len(cameras):
        raise ValueError(f"Detector gave {len(results)} results for {len(cameras)} frames")
    return {
        camera: [replace(detection, camera=camera) for detection in detections]
        for camera, detections in zip(cameras, results)
    }
