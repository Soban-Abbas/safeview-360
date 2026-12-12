import numpy as np

from safeview360.core.types import CameraId, FrameSet


def test_camera_id_values():
    assert CameraId.FRONT.value == "front"
    assert CameraId.BACK.value == "back"
    assert CameraId.LEFT.value == "left"
    assert CameraId.RIGHT.value == "right"


def test_frameset_stores_frames():
    img = np.zeros((2, 2, 3), dtype=np.uint8)
    fs = FrameSet(timestamp_ns=123, frames={CameraId.FRONT: img})
    assert fs.timestamp_ns == 123
    assert CameraId.FRONT in fs.frames
    assert fs.frames[CameraId.FRONT].shape == (2, 2, 3)
