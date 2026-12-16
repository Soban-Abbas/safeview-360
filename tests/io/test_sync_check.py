"""Tests for io/sync_check.py (sync report from file names only).

No files are needed: the FrameIndex is built from fake names and fake paths.
"""

from pathlib import Path
from typing import Dict, List

from safeview360.core.types import CameraId
from safeview360.io.frame_index import build_frame_index
from safeview360.io.sync_check import summarize_cameras


def _fake_index(names_per_camera: Dict[CameraId, List[str]]):
    """Build a FrameIndex from camera -> list of names (paths are fake, never opened)."""
    paths = {}
    for camera, names in names_per_camera.items():
        paths[camera] = {name: Path(f"{camera.value}/{name}.jpg") for name in names}
    return build_frame_index(paths)


def test_summarize_cameras_counts_and_first_last_by_number():
    """First/last use the number, so "9" comes before "10"."""
    index = _fake_index(
        {
            CameraId.FRONT: ["10", "9", "11"],
            CameraId.BACK: [],
        }
    )
    front, back = summarize_cameras(index)
    assert front.camera == CameraId.FRONT
    assert (front.frame_count, front.first_name, front.last_name) == (3, "9", "11")
    assert (back.frame_count, back.first_name, back.last_name) == (0, None, None)
