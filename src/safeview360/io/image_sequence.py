"""ImageSequenceSource: reads synchronized frames from one image folder per camera.

Made for the AVM-SLAM layout (<root>/Camera0/Data/Image/<number>.jpg), but every
dataset detail (folder names, camera mapping, subfolder, timestamp factor) comes from
ImageSequenceConfig, so other image-folder datasets work too.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import cv2
import numpy as np

from safeview360.core.config import load_json_config
from safeview360.core.types import CameraId, FrameSet
from safeview360.io.base import FrameSource
from safeview360.io.frame_index import FrameIndex, build_frame_index, list_image_names
from safeview360.io.image_sequence_config import ImageSequenceConfig, parse_image_sequence_config

logger = logging.getLogger(__name__)

# How many missing names to show in the log message (the full list is in missing_names).
MAX_MISSING_NAMES_IN_LOG = 10


def read_image(path: Path) -> np.ndarray:
    """Read one image file as a BGR numpy array.

    Why np.fromfile + cv2.imdecode instead of cv2.imread: cv2.imread fails on Windows
    when the path has non-English characters. Reading the bytes first avoids that.
    """
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise IOError(f"Could not read image: {path}")
    return image


def index_camera_folders(root: str | Path, config: ImageSequenceConfig) -> FrameIndex:
    """List the image names in every camera folder and match them (no image is opened).

    Inputs:
    - root: dataset folder, for example data/avm_slam/data1.
    - config: which folder is which camera, image subfolder and extensions.

    Output:
    - FrameIndex (complete names, paths per camera, names missing somewhere).

    Why a separate function: ImageSequenceSource and the sync check (sync_check.py)
    both need the same scan; keeping it here means it is written only once.
    """
    root = Path(root)
    paths = {}
    for folder_name, camera_id in config.camera_folders.items():
        folder = root / folder_name / config.image_subfolder
        paths[camera_id] = list_image_names(folder, config.image_extensions)
    return build_frame_index(paths)


class ImageSequenceSource(FrameSource):
    """Frame source for folders of images, one folder per camera.

    - Frames are sorted by file name (as a number).
    - The same file name in all camera folders = the same moment.
    - Names missing in some camera are logged once and skipped (see missing_names).
    - Only one FrameSet is in memory at a time; images are read when frames() reaches them.
    - timestamp_ns = int(file name) * config.name_to_ns_factor. The unit of the
      file-name number is UNVERIFIED, so timestamp_ns may not be real nanoseconds.
    """

    def __init__(self, root: str | Path, config: ImageSequenceConfig) -> None:
        """Scan the camera folders (file names only) and build the frame index.

        Inputs:
        - root: dataset folder, for example data/avm_slam/data1.
        - config: which folder is which camera, and the other reading options.
        """
        self._root = Path(root)
        self._config = config

        self._index = index_camera_folders(self._root, config)

        if self._index.missing:
            shown = list(self._index.missing)[:MAX_MISSING_NAMES_IN_LOG]
            logger.warning(
                "%d file names are missing in some cameras and will be skipped (first: %s)",
                len(self._index.missing),
                shown,
            )
        if not self._index.names:
            raise ValueError(f"No file name is present in all camera folders under {self._root}")

        self._frame_size: Optional[Tuple[int, int]] = None

    @classmethod
    def from_config_file(cls, root: str | Path, config_path: str | Path) -> "ImageSequenceSource":
        """Create a source from a dataset folder and a JSON config file.

        Why: the usual way to start; keeps the camera mapping in a file, not in code.
        """
        config = parse_image_sequence_config(load_json_config(config_path))
        return cls(root, config)

    @property
    def camera_ids(self) -> List[CameraId]:
        """Cameras in the order they appear in the config."""
        return list(self._config.camera_folders.values())

    @property
    def frame_size(self) -> Tuple[int, int]:
        """(width, height) in pixels, read from the first image of the first camera.

        Why only one image: reading more would be slow; all frames are expected to
        have the same size (a different size will show up when the frame is used).
        """
        if self._frame_size is None:
            first_camera = self.camera_ids[0]
            first_name = self._index.names[0]
            image = read_image(self._index.paths[first_camera][first_name])
            height, width = image.shape[:2]
            self._frame_size = (width, height)
        return self._frame_size

    @property
    def missing_names(self) -> Dict[str, List[CameraId]]:
        """File names missing in some camera -> those cameras. Empty when all is complete."""
        return dict(self._index.missing)

    def __len__(self) -> int:
        """Number of complete FrameSets (names present in every camera)."""
        return len(self._index.names)

    def timestamp_ns(self, name: str) -> int:
        """Convert a file name to timestamp_ns using the config factor (unit UNVERIFIED)."""
        return int(name) * self._config.name_to_ns_factor

    def timestamp_at(self, index: int) -> int:
        """Return timestamp_ns of the FrameSet at position `index`, from its file name only.

        Why: the viewer needs the start time; reading 4 full images just for that is wasteful.
        """
        if index < 0 or index >= len(self._index.names):
            raise IndexError(f"Frame index {index} is outside 0..{len(self._index.names) - 1}")
        return self.timestamp_ns(self._index.names[index])

    def frame_set_at(self, index: int) -> FrameSet:
        """Read the FrameSet at position `index` (0 = first complete file name).

        Inputs:
        - index: 0 .. len(self) - 1.

        Output:
        - FrameSet with one image per camera (read from disk now).

        Why: a viewer must be able to jump back and forth (pause, previous frame)
        while still holding only one FrameSet in memory.
        """
        if index < 0 or index >= len(self._index.names):
            raise IndexError(f"Frame index {index} is outside 0..{len(self._index.names) - 1}")
        name = self._index.names[index]
        frames = {}
        for camera_id in self.camera_ids:
            frames[camera_id] = read_image(self._index.paths[camera_id][name])
        return FrameSet(timestamp_ns=self.timestamp_ns(name), frames=frames)

    def frames(self) -> Iterator[FrameSet]:
        """Yield one FrameSet per complete file name, in time order.

        Each image is read from disk only when its FrameSet is created.
        """
        for index in range(len(self._index.names)):
            yield self.frame_set_at(index)
