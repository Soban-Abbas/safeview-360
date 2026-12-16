"""Tests for io/frame_index.py (matching file names across camera folders).

Files here are empty placeholders: the index only looks at names, never at image content.
"""

from pathlib import Path

import pytest

from safeview360.core.types import CameraId
from safeview360.io.frame_index import build_frame_index, list_image_names


def _touch(folder: Path, *file_names: str) -> None:
    """Create empty files with the given names (and the folder if needed)."""
    folder.mkdir(parents=True, exist_ok=True)
    for file_name in file_names:
        (folder / file_name).write_bytes(b"")


def test_list_accepts_jpg_and_png_and_ignores_other_files(tmp_path):
    """Both .jpg and .png count as images (any case); other files are ignored."""
    _touch(tmp_path, "100.jpg", "200.PNG", "data.csv", "notes.txt")
    images = list_image_names(tmp_path, [".jpg", ".png"])
    assert sorted(images) == ["100", "200"]
    assert images["100"] == tmp_path / "100.jpg"


def test_list_rejects_name_that_is_not_a_number(tmp_path):
    """Names are sorted and turned into timestamps, so they must be numbers."""
    _touch(tmp_path, "frame_a.jpg")
    with pytest.raises(ValueError, match="not a whole number"):
        list_image_names(tmp_path, [".jpg"])


@pytest.mark.parametrize("name", ["٣٤", "²"])  # Arabic-Indic "34", superscript "2"
def test_list_rejects_non_ascii_digits(tmp_path, name):
    """Only 0-9 count as digits; other Unicode digits must give the clear error."""
    _touch(tmp_path, f"{name}.jpg")
    with pytest.raises(ValueError, match="not a whole number"):
        list_image_names(tmp_path, [".jpg"])


def test_list_rejects_same_name_with_two_extensions(tmp_path):
    """100.jpg and 100.png in one folder: we cannot know which one to use."""
    _touch(tmp_path, "100.jpg", "100.png")
    with pytest.raises(ValueError, match="same name"):
        list_image_names(tmp_path, [".jpg", ".png"])


def test_list_rejects_same_number_with_leading_zero(tmp_path):
    """1.jpg and 01.jpg are the same number, so the same timestamp: ambiguous."""
    _touch(tmp_path, "1.jpg", "01.jpg")
    with pytest.raises(ValueError, match="same number"):
        list_image_names(tmp_path, [".jpg"])


def test_list_missing_folder_is_an_error(tmp_path):
    """A wrong path must give a clear error, not an empty result."""
    with pytest.raises(FileNotFoundError):
        list_image_names(tmp_path / "nope", [".jpg"])


def test_index_sorts_by_number_not_text():
    """'9' must come before '10' (plain text sorting would put '10' first)."""
    paths = {
        CameraId.FRONT: {"10": Path("f10"), "9": Path("f9")},
        CameraId.BACK: {"10": Path("b10"), "9": Path("b9")},
    }
    index = build_frame_index(paths)
    assert index.names == ["9", "10"]
    assert index.missing == {}


def test_index_reports_and_skips_names_missing_in_some_camera():
    """A name missing in any camera is reported with the cameras that lack it."""
    paths = {
        CameraId.FRONT: {"1": Path("a"), "2": Path("b"), "3": Path("c")},
        CameraId.LEFT: {"1": Path("d"), "3": Path("e")},
        CameraId.BACK: {"1": Path("f"), "3": Path("g"), "4": Path("h")},
    }
    index = build_frame_index(paths)
    assert index.names == ["1", "3"]
    assert index.missing == {
        "2": [CameraId.LEFT, CameraId.BACK],
        "4": [CameraId.FRONT, CameraId.LEFT],
    }
