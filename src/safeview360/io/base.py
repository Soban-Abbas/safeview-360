"""FrameSource: the one interface every input (image folders, videos, cameras) follows.

The rest of the system only talks to a FrameSource, so it does not care where frames come from.
See docs/ARCHITECTURE.md ("Principle: camera-agnostic").
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Iterator, List, Tuple

from safeview360.core.types import CameraId, FrameSet


class FrameSource(ABC):
    """Base class for all frame sources.

    A subclass must give:
    - camera_ids: which cameras this source has.
    - frame_size: (width, height) of one frame in pixels.
    - frames(): an iterator that yields one FrameSet at a time, in time order.

    Why this exists:
    - The pipeline must work the same with a dataset, 4 video files or live cameras.
      Each input type is a subclass; the pipeline code never changes.

    It also works as a context manager, so `with Source(...) as src:` always calls close().
    """

    @property
    @abstractmethod
    def camera_ids(self) -> List[CameraId]:
        """Return the cameras this source gives frames for (in a fixed order)."""

    @property
    @abstractmethod
    def frame_size(self) -> Tuple[int, int]:
        """Return the size of one frame as (width, height) in pixels."""

    @abstractmethod
    def frames(self) -> Iterator[FrameSet]:
        """Yield FrameSets one at a time, in time order.

        Why an iterator: only one FrameSet is in memory at a time (the 4 GB laptop
        cannot hold thousands of frames).
        """

    def close(self) -> None:
        """Release files, video handles or cameras.

        The default does nothing; subclasses that open resources override it.
        """

    def __enter__(self) -> "FrameSource":
        """Return self so the source can be used in a `with` block."""
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        """Call close() when the `with` block ends, even after an error."""
        self.close()
