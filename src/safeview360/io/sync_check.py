"""Sync check: do all camera folders have the same file names (timestamps), and where are gaps?

Works on file NAMES only (from io/frame_index.py); no image is ever opened, so it is fast
and uses little memory. Used by scripts/check_sync.py.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

from safeview360.core.types import CameraId
from safeview360.io.frame_index import FrameIndex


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
