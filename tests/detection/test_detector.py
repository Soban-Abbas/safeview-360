"""Tests for detection/detector.py with a fake detector and synthetic images."""

import pytest

from fake_detector import FakeDetector, black_image, image_with_box
from safeview360.core.types import CameraId, FrameSet
from safeview360.detection.detector import Detector, detect_frame_set


def test_detect_returns_plain_list_in_pixels():
    """One painted box gives one detection; camera and ground position are still unknown."""
    detections = FakeDetector().detect(image_with_box(20, 30, 60, 80))
    assert len(detections) == 1
    assert detections[0].label == "car"
    assert detections[0].box_xyxy == (20.0, 30.0, 60.0, 80.0)
    assert detections[0].camera is None
    assert detections[0].ground_xy_m is None


def test_detect_batch_keeps_the_order():
    """Result i belongs to frame i, also when a frame is empty."""
    results = FakeDetector().detect_batch([black_image(), image_with_box(1, 2, 3, 4)])
    assert results[0] == []
    assert results[1][0].box_xyxy == (1.0, 2.0, 3.0, 4.0)


def test_detect_frame_set_names_the_camera():
    """Each detection gets its camera; a camera that sees nothing has an empty list."""
    frames = {
        CameraId.LEFT: image_with_box(5, 5, 10, 10),
        CameraId.FRONT: black_image(),
        CameraId.BACK: image_with_box(50, 50, 70, 70),
    }
    result = detect_frame_set(FakeDetector(), FrameSet(timestamp_ns=1, frames=frames))
    assert set(result) == set(frames)
    assert result[CameraId.FRONT] == []
    assert result[CameraId.LEFT][0].camera == CameraId.LEFT
    assert result[CameraId.LEFT][0].box_xyxy == (5.0, 5.0, 10.0, 10.0)
    assert result[CameraId.BACK][0].camera == CameraId.BACK


def test_detect_frame_set_refuses_a_wrong_number_of_results():
    """A detector that loses a frame is an error, not a silently missing camera."""

    class LosesFrames(FakeDetector):
        def detect_batch(self, frames):
            return []

    with pytest.raises(ValueError, match="0 results for 1 frames"):
        detect_frame_set(LosesFrames(), FrameSet(1, {CameraId.FRONT: black_image()}))


def test_detector_needs_a_detect_method():
    """The interface itself cannot be used as a detector."""
    with pytest.raises(TypeError):
        Detector()
