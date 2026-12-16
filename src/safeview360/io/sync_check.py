"""Sync check: do all camera folders have the same file names (timestamps), and where are gaps?

Works on file NAMES only (from io/frame_index.py); no image is ever opened, so it is fast
and uses little memory. Used by scripts/check_sync.py.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass
from typing import List, Optional

from safeview360.core.types import CameraId
from safeview360.io.frame_index import FrameIndex

# Nanoseconds in one second (timestamps are in ns, the report shows seconds).
NS_PER_SECOND = 1_000_000_000


@dataclass(frozen=True)
class CameraSummary:
    """File names found in one camera folder.

    - camera: which camera.
    - frame_count: number of images in its folder.
    - first_name / last_name: smallest and biggest file-name number (None if the folder is empty).
    """

    camera: CameraId
    frame_count: int
    first_name: Optional[str]
    last_name: Optional[str]


def summarize_cameras(index: FrameIndex) -> List[CameraSummary]:
    """Count the images of every camera and find its first and last name.

    Inputs:
    - index: FrameIndex from build_frame_index / index_camera_folders.

    Output:
    - one CameraSummary per camera, in the order of index.paths.

    Why: if one camera started later or stopped earlier, first/last names show it at once.
    """
    summaries: List[CameraSummary] = []
    for camera, images in index.paths.items():
        names = list(images)
        first_name = min(names, key=int) if names else None
        last_name = max(names, key=int) if names else None
        summaries.append(
            CameraSummary(
                camera=camera,
                frame_count=len(names),
                first_name=first_name,
                last_name=last_name,
            )
        )
    return summaries


@dataclass(frozen=True)
class Gap:
    """The time step between two neighbouring complete frames.

    - index: position of the frame BEFORE the step in the list of complete names
      (the step goes from frame `index` to frame `index + 1`).
    - from_name / to_name: the two file names.
    - seconds: size of the step in seconds (uses name_to_ns_factor).
    """

    index: int
    from_name: str
    to_name: str
    seconds: float


def frame_steps(names: List[str], name_to_ns_factor: int) -> List[Gap]:
    """Compute the time step between every pair of neighbouring names.

    Inputs:
    - names: complete file names in time order (FrameIndex.names).
    - name_to_ns_factor: timestamp_ns = int(name) * factor (same rule as ImageSequenceSource).

    Output:
    - one Gap per neighbouring pair (len(names) - 1 items, empty for 0 or 1 name).

    Why: the median step gives the frame rate; unusually large steps are recording gaps.
    """
    steps: List[Gap] = []
    for i in range(len(names) - 1):
        step_ns = (int(names[i + 1]) - int(names[i])) * name_to_ns_factor
        steps.append(
            Gap(index=i, from_name=names[i], to_name=names[i + 1], seconds=step_ns / NS_PER_SECOND)
        )
    return steps


def median_step_seconds(steps: List[Gap]) -> Optional[float]:
    """Median time step in seconds, or None when there is no step.

    Why the median and not the mean: a few big gaps would pull the mean up;
    the median shows the normal frame step (about 0.1 s at 10 fps).
    """
    if not steps:
        return None
    return statistics.median(step.seconds for step in steps)


def biggest_gaps(steps: List[Gap], count: int) -> List[Gap]:
    """Return the `count` largest steps, biggest first (ties: earlier frame first).

    Why: a human only needs to look at the few worst gaps, not at all of them.
    """
    ordered = sorted(steps, key=lambda step: (-step.seconds, step.index))
    return ordered[:count]


# How many of the largest gaps the report lists by default.
DEFAULT_GAP_COUNT = 5


@dataclass(frozen=True)
class SyncReport:
    """Everything the sync check found, ready to print.

    - cameras: one CameraSummary per camera.
    - complete_count: names present in EVERY camera (these become FrameSets).
    - missing_count: names present in some cameras but missing in at least one.
    - median_step_s: normal time step between complete frames (None if fewer than 2).
    - gaps: the largest steps between complete frames, biggest first.
    - in_sync: True when every camera has exactly the same names (and at least one).
    """

    cameras: List[CameraSummary]
    complete_count: int
    missing_count: int
    median_step_s: Optional[float]
    gaps: List[Gap]
    in_sync: bool


def build_sync_report(
    index: FrameIndex, name_to_ns_factor: int, gap_count: int = DEFAULT_GAP_COUNT
) -> SyncReport:
    """Check one FrameIndex: per-camera counts, missing names, median step and biggest gaps.

    Inputs:
    - index: FrameIndex (file names only) from index_camera_folders.
    - name_to_ns_factor: from the dataset config; turns a name into nanoseconds.
    - gap_count: how many of the largest steps to keep.

    Output:
    - SyncReport.

    Why: before using a dataset we must know the cameras really line up in time,
    and where the recording jumps (a gap would look like a sudden jump in the bird's-eye view).
    Steps are measured on the COMPLETE names only, because only those become FrameSets.
    """
    steps = frame_steps(index.names, name_to_ns_factor)
    in_sync = len(index.missing) == 0 and len(index.names) > 0
    return SyncReport(
        cameras=summarize_cameras(index),
        complete_count=len(index.names),
        missing_count=len(index.missing),
        median_step_s=median_step_seconds(steps),
        gaps=biggest_gaps(steps, gap_count),
        in_sync=in_sync,
    )
