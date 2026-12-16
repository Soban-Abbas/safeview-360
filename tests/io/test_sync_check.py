"""Tests for io/sync_check.py (sync report from file names only).

No files are needed: the FrameIndex is built from fake names and fake paths.
"""

from pathlib import Path
from typing import Dict, List

import pytest

from safeview360.core.types import CameraId
from safeview360.io.frame_index import build_frame_index
from safeview360.io.sync_check import (
    biggest_gaps,
    frame_steps,
    median_step_seconds,
    summarize_cameras,
)

# Fake names in nanoseconds: 0.1 s apart, with one 1.8 s gap after "300000000".
STEP_NAMES = ["100000000", "200000000", "300000000", "2100000000", "2200000000"]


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


def test_frame_steps_uses_factor_and_gives_seconds():
    """Names 1, 2, 4 with factor 0.5e9 ns per unit: steps of 0.5 s and 1.0 s."""
    steps = frame_steps(["1", "2", "4"], name_to_ns_factor=500_000_000)
    assert [step.seconds for step in steps] == [0.5, 1.0]
    assert (steps[1].index, steps[1].from_name, steps[1].to_name) == (1, "2", "4")


def test_frame_steps_empty_for_zero_or_one_name():
    """No neighbours, no steps (and no crash)."""
    assert frame_steps([], 1) == []
    assert frame_steps(["5"], 1) == []


def test_median_step_ignores_one_big_gap():
    """The median stays at the normal 0.1 s step even with a 1.8 s gap."""
    steps = frame_steps(STEP_NAMES, name_to_ns_factor=1)
    assert median_step_seconds(steps) == pytest.approx(0.1)


def test_median_step_none_without_steps():
    """Nothing to measure: None, not an error."""
    assert median_step_seconds([]) is None


def test_biggest_gaps_finds_the_gap_first():
    """The 1.8 s gap is first; it goes from frame 2 to frame 3."""
    gaps = biggest_gaps(frame_steps(STEP_NAMES, name_to_ns_factor=1), count=2)
    assert len(gaps) == 2
    assert gaps[0].index == 2
    assert gaps[0].seconds == pytest.approx(1.8)
    assert gaps[1].seconds == pytest.approx(0.1)
