"""Tests for io/base.py (the FrameSource interface)."""

from typing import Iterator, List, Tuple

import pytest

from safeview360.core.types import CameraId, FrameSet
from safeview360.io.base import FrameSource


class _FakeSource(FrameSource):
    """Smallest possible FrameSource, used to test the base class behaviour."""

    def __init__(self) -> None:
        """Start with closed = False so the test can see when close() runs."""
        self.closed = False

    @property
    def camera_ids(self) -> List[CameraId]:
        """One fake camera."""
        return [CameraId.FRONT]

    @property
    def frame_size(self) -> Tuple[int, int]:
        """A tiny fake size."""
        return (4, 2)

    def frames(self) -> Iterator[FrameSet]:
        """No frames needed for these tests."""
        return iter([])

    def close(self) -> None:
        """Remember that close() was called."""
        self.closed = True


def test_base_class_cannot_be_created_directly():
    """FrameSource is abstract: a subclass must implement the interface."""
    with pytest.raises(TypeError):
        FrameSource()


def test_with_block_calls_close():
    """Leaving a `with` block must close the source."""
    with _FakeSource() as source:
        assert source.closed is False
    assert source.closed is True


def test_with_block_calls_close_after_error():
    """close() must also run when the code inside the `with` block fails."""
    source = _FakeSource()
    with pytest.raises(RuntimeError):
        with source:
            raise RuntimeError("boom")
    assert source.closed is True
