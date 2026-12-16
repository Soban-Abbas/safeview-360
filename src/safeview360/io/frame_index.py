"""Match image file names across camera folders, so we know which images belong together.

Rule: the same file name in every camera folder is treated as the same moment.
Names that are missing in some camera are reported and skipped.
Only file NAMES are kept here (small); images are read later, one at a time.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List

from safeview360.core.types import CameraId


@dataclass(frozen=True)
class FrameIndex:
    """Which file names can be used, and where each image file is.

    - names: file names (without extension) present in ALL cameras, sorted by their number.
    - paths: camera -> (name -> image file path).
    - missing: name -> cameras where that name is missing (empty dict when all is complete).
    """

    names: List[str]
    paths: Dict[CameraId, Dict[str, Path]]
    missing: Dict[str, List[CameraId]]


def _name_sort_key(name: str) -> tuple:
    """Sort key: by the number in the name, then by the text (for names like "01" and "1").

    Why not plain text sorting: "9" would come after "10". Using the number avoids that.
    """
    return (int(name), name)


def list_image_names(folder: Path, extensions: Iterable[str]) -> Dict[str, Path]:
    """List the images in one folder.

    Inputs:
    - folder: folder that contains the image files.
    - extensions: allowed endings, lower case with the dot (for example ".jpg", ".png").

    Output:
    - dict: file name without extension -> full path.

    Why: names must be whole numbers (we sort by them and turn them into timestamps),
    and two files with the same name (1.jpg and 1.png) or the same number (1.jpg and 01.jpg)
    would be ambiguous (same timestamp). All of these are errors.
    """

    if not folder.is_dir():
        raise FileNotFoundError(f"Image folder not found: {folder}")

    allowed = {ext.lower() for ext in extensions}
    images: Dict[str, Path] = {}
    name_of_number: Dict[int, str] = {}  # number -> first name seen with that number
    for path in folder.iterdir():
        if not path.is_file() or path.suffix.lower() not in allowed:
            continue
        name = path.stem
        # isascii() too: isdigit() alone accepts digits like "٣" or "²", which int() may reject.
        if not (name.isascii() and name.isdigit()):
            raise ValueError(f"Image file name is not a whole number: {path}")
        if name in images:
            raise ValueError(f"Two images with the same name in {folder}: {name}")
        number = int(name)
        if number in name_of_number:
            raise ValueError(
                f"Two images with the same number in {folder}: {name_of_number[number]} and {name}"
            )
        name_of_number[number] = name
        images[name] = path
    return images


def build_frame_index(paths: Dict[CameraId, Dict[str, Path]]) -> FrameIndex:
    """Find the names present in every camera, and the names missing somewhere.

    Inputs:
    - paths: camera -> (name -> path), one entry per camera (from list_image_names).

    Output:
    - FrameIndex with the complete names in time order and the missing-name report.

    Why: a FrameSet must contain one image per camera taken at the same moment.
    """

    all_names = set()
    for camera_images in paths.values():
        all_names.update(camera_images.keys())

    complete: List[str] = []
    missing: Dict[str, List[CameraId]] = {}
    for name in sorted(all_names, key=_name_sort_key):
        missing_cameras = [cam for cam, images in paths.items() if name not in images]
        if missing_cameras:
            missing[name] = missing_cameras
        else:
            complete.append(name)

    return FrameIndex(names=complete, paths=paths, missing=missing)
