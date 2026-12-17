"""Scale bar on the bird's-eye image (task C3): a white bar of a known length in meters.

The bar sits in the bottom-left corner with its length written above it ("1 m", "2 m"...).
Its length in pixels comes from the canvas scale, so the driver (and the report reader)
can judge distances on any canvas. It is drawn on a copy; the rest of the image is unchanged.
"""

from __future__ import annotations

from typing import Optional, Sequence

import cv2
import numpy as np

from safeview360.birdseye.canvas import BirdseyeCanvas

# Bar lengths that read well (meters); the longest one that fits is used.
NICE_LENGTHS_M = (0.5, 1.0, 2.0, 5.0, 10.0, 20.0)

# Largest part of the canvas width the bar may take when its length is chosen automatically.
MAX_WIDTH_FRACTION = 0.25

# Look of the bar, in canvas pixels (screen sizes, not ground sizes).
MARGIN_PX = 10  # gap to the left and bottom image edges
BAR_THICKNESS_PX = 4
OUTLINE_PX = 1  # black border so the bar shows on white ground too
LABEL_GAP_PX = 4  # between the bar and its text
FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 0.45
FONT_THICKNESS = 1

BAR_COLOUR = (255, 255, 255)
OUTLINE_COLOUR = (0, 0, 0)


def choose_scale_bar_length_m(
    canvas: BirdseyeCanvas, nice_lengths_m: Sequence[float] = NICE_LENGTHS_M
) -> float:
    """Longest nice length (meters) whose bar takes at most MAX_WIDTH_FRACTION of the width.

    If none fits, the shortest nice length is returned.
    Why: a 1 m bar is tiny on a 40 m canvas and a 10 m bar does not fit on a 6 m one.
    """
    canvas_width_m = canvas.x_max_m - canvas.x_min_m
    fitting = [length for length in nice_lengths_m if length <= MAX_WIDTH_FRACTION * canvas_width_m]
    return max(fitting) if fitting else min(nice_lengths_m)


def scale_bar_label(length_m: float) -> str:
    """Text for the bar: "1 m", "0.5 m", "20 m" (no trailing ".0")."""
    return f"{length_m:g} m"


def draw_scale_bar(
    image: np.ndarray, canvas: BirdseyeCanvas, length_m: Optional[float] = None
) -> np.ndarray:
    """Return a copy of the bird's-eye image with a scale bar in the bottom-left corner.

    Inputs: image = uint8 (height, width, 3) of this canvas; length_m = bar length in meters
    (None = chosen with choose_scale_bar_length_m).
    Output: new image. The white part of the bar is exactly round(length_m x pixels_per_meter)
    pixels long. Raises ValueError if the bar or its label does not fit in the image.
    Why: shows the scale of the picture; the length is computed, never hard-coded in pixels.
    """
    if length_m is None:
        length_m = choose_scale_bar_length_m(canvas)
    if not length_m > 0:
        raise ValueError(f"Scale bar length must be > 0 m, got {length_m}")
    height, width = image.shape[:2]
    bar_px = int(round(canvas.meters_to_pixels(length_m)))
    label = scale_bar_label(length_m)
    _check_fits(bar_px, label, length_m, width, height)

    result = image.copy()
    left = MARGIN_PX + OUTLINE_PX
    bottom = height - 1 - MARGIN_PX - OUTLINE_PX  # last row of the white bar
    top = bottom - BAR_THICKNESS_PX + 1
    right = left + bar_px - 1  # cv2.rectangle includes both end pixels
    cv2.rectangle(
        result,
        (left - OUTLINE_PX, top - OUTLINE_PX),
        (right + OUTLINE_PX, bottom + OUTLINE_PX),
        OUTLINE_COLOUR,
        thickness=-1,
    )
    cv2.rectangle(result, (left, top), (right, bottom), BAR_COLOUR, thickness=-1)

    origin = (left, top - OUTLINE_PX - LABEL_GAP_PX)  # bottom-left of the text
    cv2.putText(result, label, origin, FONT, FONT_SCALE, OUTLINE_COLOUR, FONT_THICKNESS + 2)
    cv2.putText(result, label, origin, FONT, FONT_SCALE, BAR_COLOUR, FONT_THICKNESS)
    return result


def _check_fits(bar_px: int, label: str, length_m: float, width: int, height: int) -> None:
    """Raise ValueError when the bar or its label would leave the image.

    Width: margin + outline + the longer of the bar and the label + outline + margin.
    Height: bottom margin + bar with its outline + gap + label height (with its black
    outline, which is FONT_THICKNESS + 2 thick) must fit, so the text is never cut off.
    Why: a cut-off bar or label is silently wrong; a clear error is better.
    """
    (text_w, text_h), _ = cv2.getTextSize(label, FONT, FONT_SCALE, FONT_THICKNESS + 2)
    need_w = 2 * (MARGIN_PX + OUTLINE_PX) + max(bar_px, text_w)
    need_h = MARGIN_PX + 2 * OUTLINE_PX + BAR_THICKNESS_PX + LABEL_GAP_PX + text_h
    if bar_px < 1 or need_w > width or need_h > height:
        raise ValueError(
            f"A {length_m} m scale bar ({bar_px} pixels, label '{label}') needs "
            f"{need_w} x {need_h} pixels, it does not fit a {width} x {height} pixel image"
        )
