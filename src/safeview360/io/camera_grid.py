"""Put the 4 camera images of one FrameSet into one 2x2 grid image, with labels and an info bar.

Used by scripts/view_cameras.py. No window is opened here, so the grid can be tested
with tiny fake images. Which camera goes in which cell is a parameter (no fixed car or dataset).
"""

from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np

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
