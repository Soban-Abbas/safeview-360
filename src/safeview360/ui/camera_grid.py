"""Put the 4 camera images of one FrameSet into one 2x2 grid image, with labels and an info bar.

Used by scripts/view_cameras.py. No window is opened here, so the grid can be tested
with tiny fake images. Which camera goes in which cell is a parameter (no fixed car or dataset).
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from safeview360.core.types import CameraId, FrameSet
from safeview360.io.sync_check import NS_PER_SECOND

# Text drawing settings (OpenCV Hershey font). Sizes are in pixels unless noted.
FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 0.5  # OpenCV font scale (no unit); about 10 px high letters
TEXT_THICKNESS = 1
OUTLINE_THICKNESS = 3  # dark outline around the text, so it is readable on any image
TEXT_MARGIN = 6  # gap between the text and the border
LINE_HEIGHT = 20  # height of one text line in the info bar

TEXT_COLOR = (255, 255, 255)  # BGR white
OUTLINE_COLOR = (0, 0, 0)  # BGR black
EMPTY_TILE_COLOR = (40, 40, 40)  # BGR dark grey, shown when a camera has no image
INFO_BAR_COLOR = (0, 0, 0)  # BGR black background of the info bar above the grid

# Tile size (width, height) in pixels used only when no camera has an image.
EMPTY_GRID_TILE_SIZE = (320, 180)

# Default cells: top row FRONT | BACK, bottom row LEFT | RIGHT.
DEFAULT_GRID_LAYOUT: Tuple[Tuple[CameraId, CameraId], ...] = (
    (CameraId.FRONT, CameraId.BACK),
    (CameraId.LEFT, CameraId.RIGHT),
)


def scaled_size(image: np.ndarray, scale: float) -> Tuple[int, int]:
    """Return (width, height) of `image` after resizing by `scale`, at least 1 x 1 pixel.

    Why: the viewer shows small tiles (the 4 GB laptop); rounding must never give 0 pixels.
    """
    if scale <= 0:
        raise ValueError(f"scale must be greater than 0, got {scale}")
    height, width = image.shape[:2]
    return (max(1, round(width * scale)), max(1, round(height * scale)))


def draw_text(image: np.ndarray, text: str, x: int, y: int) -> None:
    """Draw white text with a black outline at (x, y) = bottom-left of the text. Changes `image`.

    Why the outline: plain white text disappears on bright sky or white cars.
    """
    cv2.putText(
        image, text, (x, y), FONT, FONT_SCALE, OUTLINE_COLOR, OUTLINE_THICKNESS, cv2.LINE_AA
    )
    cv2.putText(image, text, (x, y), FONT, FONT_SCALE, TEXT_COLOR, TEXT_THICKNESS, cv2.LINE_AA)


def make_tile(image: Optional[np.ndarray], label: str, tile_size: Tuple[int, int]) -> np.ndarray:
    """Make one grid cell: the image resized to tile_size, with `label` in the top-left corner.

    Inputs:
    - image: BGR (or grey) image, or None when this camera has no image in the FrameSet.
    - label: text to draw, for example "FRONT".
    - tile_size: (width, height) of the cell in pixels.

    Output:
    - new BGR uint8 image of shape (height, width, 3). The input image is not changed.

    Why: every cell must have the same size to be stacked into a grid, even when a camera
    is missing or has a different resolution.
    """
    width, height = tile_size
    if image is None:
        tile = np.full((height, width, 3), EMPTY_TILE_COLOR, dtype=np.uint8)
        label = f"{label} (no image)"
    else:
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        # INTER_AREA is the usual choice for making images smaller (less flicker than linear).
        tile = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    draw_text(tile, label, TEXT_MARGIN, TEXT_MARGIN + LINE_HEIGHT // 2 + 4)
    return tile


def tile_size_for(
    frame_set: FrameSet, cameras: Sequence[CameraId], scale: float
) -> Tuple[int, int]:
    """Return the (width, height) every cell gets: the first available camera image, scaled.

    Why one size for all: np.vstack/np.hstack need equal sizes. If no camera has an image,
    a small fixed tile is used so the viewer can still show "no image".
    """
    for camera in cameras:
        image = frame_set.frames.get(camera)
        if image is not None:
            return scaled_size(image, scale)
    return (EMPTY_GRID_TILE_SIZE[0], EMPTY_GRID_TILE_SIZE[1])


def make_info_bar(lines: Sequence[str], width: int) -> np.ndarray:
    """Make a black bar of `width` pixels with one text line per entry of `lines`.

    Why a separate bar (not text on the images): it never hides any part of a camera image.
    """
    height = LINE_HEIGHT * len(lines) + TEXT_MARGIN
    bar = np.full((height, width, 3), INFO_BAR_COLOR, dtype=np.uint8)
    for i, line in enumerate(lines):
        draw_text(bar, line, TEXT_MARGIN, LINE_HEIGHT * (i + 1))
    return bar


def build_camera_grid(
    frame_set: FrameSet,
    scale: float,
    info_lines: Sequence[str] = (),
    layout: Sequence[Sequence[CameraId]] = DEFAULT_GRID_LAYOUT,
) -> np.ndarray:
    """Turn one FrameSet into one image: a grid of labelled camera tiles, info bar on top.

    Inputs:
    - frame_set: the camera images of one moment.
    - scale: resize factor for every image (0.25 = a quarter of the width and height).
    - info_lines: text lines for the bar above the grid (for example frame number and time).
      Empty = no bar.
    - layout: rows of cameras; DEFAULT_GRID_LAYOUT is the 2x2 grid. All rows must have the
      same length. A camera that is not in the FrameSet gets a grey "no image" tile.

    Output:
    - one BGR uint8 image. The FrameSet images are not changed.

    Why: the viewer script only has to show this image; all drawing logic lives here,
    where it can be tested without opening a window.
    """
    row_lengths = {len(row) for row in layout}
    if len(layout) == 0 or len(row_lengths) != 1 or 0 in row_lengths:
        raise ValueError("layout must have at least one row, and all rows the same length (> 0)")

    all_cameras = [camera for row in layout for camera in row]
    tile_size = tile_size_for(frame_set, all_cameras, scale)

    rows = []
    for row in layout:
        tiles = [
            make_tile(frame_set.frames.get(camera), camera.value.upper(), tile_size)
            for camera in row
        ]
        rows.append(np.hstack(tiles))
    grid = np.vstack(rows)

    if info_lines:
        grid = np.vstack([make_info_bar(info_lines, grid.shape[1]), grid])
    return grid


def format_frame_info(
    index: int,
    count: int,
    timestamp_ns: int,
    start_timestamp_ns: int,
    name_to_ns_factor: int,
    paused: bool = False,
) -> List[str]:
    """Make the info-bar text: frame position, file-name number and seconds since the start.

    Inputs:
    - index: position of this FrameSet (0-based); shown 1-based to the user.
    - count: number of FrameSets in the source.
    - timestamp_ns / start_timestamp_ns: this FrameSet and the first FrameSet.
    - name_to_ns_factor: from the dataset config; file-name number = timestamp_ns // factor.
    - paused: adds "PAUSED" so the user knows the keys a/d now step frames.

    Output:
    - two short text lines.

    Why: the file-name number lets you find the exact image files on disk; the seconds show
    gaps in the recording. Seconds are only right if the factor is right (unit UNVERIFIED).
    """
    name_number = timestamp_ns // name_to_ns_factor
    seconds = (timestamp_ns - start_timestamp_ns) / NS_PER_SECOND
    second_line = f"t = {seconds:.3f} s since start"
    if paused:
        second_line += "   PAUSED"
    return [f"frame {index + 1} / {count}   file {name_number}", second_line]
