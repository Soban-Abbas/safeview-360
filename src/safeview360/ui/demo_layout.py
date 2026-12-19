"""Drawing helpers for the end-to-end demo (DEMO1): alarm text, alarm bar, camera tiles, layout.

No window is opened here, so everything can be tested with tiny synthetic images. The demo
script (scripts/run_demo.py) builds the pieces each frame and puts them together with
`compose_demo_frame`. Layout: an alarm bar on top, the bird's-eye view below it on the left,
and the 4 raw camera images, small, in one column on the right.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import cv2

from safeview360.detection.alarm import AlarmLevel, AlarmState
from safeview360.detection.zones import ZoneResult

# Colour (B, G, R) per alarm level: the level block in the bar and the banner text.
LEVEL_COLOURS = {
    AlarmLevel.OFF: (0, 200, 0),
    AlarmLevel.WARNING: (0, 220, 255),
    AlarmLevel.ALARM: (0, 0, 255),
}

# Alarm bar look, pixels unless noted.
BAR_HEIGHT_PX = 56  # two text lines
BAR_BACKGROUND = (30, 30, 30)  # dark grey
LEVEL_BLOCK_WIDTH_PX = 110  # coloured block on the left with the level word
BAR_TEXT_COLOUR = (255, 255, 255)
LEVEL_TEXT_COLOUR = (0, 0, 0)  # black on the coloured block
FONT = cv2.FONT_HERSHEY_SIMPLEX
BAR_FONT_SCALE = 0.5  # OpenCV font scale (no unit)
LEVEL_FONT_SCALE = 0.7
FONT_THICKNESS = 1
LEVEL_FONT_THICKNESS = 2
TEXT_MARGIN_PX = 8
LINE_1_Y_PX = 22  # baseline of the first bar line
LINE_2_Y_PX = 46  # baseline of the second bar line

# Camera tiles: box line width, label size and the colour of boxes without a zone.
TILE_BOX_THICKNESS_PX = 1
TILE_FONT_SCALE = 0.4
TILE_LABEL_COLOUR = (255, 255, 255)
TILE_LABEL_OUTLINE = (0, 0, 0)

NS_PER_S = 1e9  # nanoseconds in one second


@dataclass(frozen=True)
class DemoLayout:
    """Pixel sizes of the demo picture, computed once per run.

    - birdseye_size: (width, height) of the bird's-eye view after scaling.
    - tile_size: (width, height) of one camera tile; 4 tiles fill the bird's-eye height.
    - frame_size: (width, height) of the whole picture, alarm bar included.
    """

    birdseye_size: Tuple[int, int]
    tile_size: Tuple[int, int]
    frame_size: Tuple[int, int]


def demo_layout(
    canvas_size: Tuple[int, int], camera_size: Tuple[int, int], view_height_px: int
) -> DemoLayout:
    """Work out the picture size: bird's-eye scaled to `view_height_px`, 4 tiles beside it.

    Inputs: canvas_size and camera_size = (width, height) in pixels of the bird's-eye canvas
    and of one raw camera image; view_height_px = height of the bird's-eye part (> 0, at least
    4 so each tile is 1 pixel high).
    Output: DemoLayout. Why: sizes are computed from the inputs, so any canvas, any camera
    and any screen work; the default fits a 1366 x 768 laptop screen.
    """
    if view_height_px < 4:
        raise ValueError(f"view_height_px must be at least 4, got {view_height_px}")
    canvas_w, canvas_h = canvas_size
    camera_w, camera_h = camera_size
    birdseye_w = max(1, round(canvas_w * view_height_px / canvas_h))
    tile_h = view_height_px // 4
    tile_w = max(1, round(camera_w * tile_h / camera_h))
    frame_size = (birdseye_w + tile_w, BAR_HEIGHT_PX + view_height_px)
    return DemoLayout((birdseye_w, view_height_px), (tile_w, tile_h), frame_size)


def describe_result(item: ZoneResult) -> str:
    """Short text for one detection: camera, class, zone and distance (or why there is none)."""
    camera = item.detection.detection.camera
    name = camera.value if camera is not None else "no camera"
    text = f"{name} {item.detection.detection.label} {item.zone.value.upper()}"
    if item.distance_m is not None:
        return f"{text} {item.distance_m:.2f} m"
    return f"{text} ({item.detection.no_position_reason})"


def describe_state(state: AlarmState) -> str:
    """Text for the level: the level, then the reason, the hold restart and any fault."""
    text = f"{state.level.value.upper():<7}"
    if state.reason is not None:
        text += f" {describe_result(state.reason)}"
        if state.holding:
            text += " [held]"
    if state.hold_restarted_by is not None:
        text += f" [hold restarted by {describe_result(state.hold_restarted_by)}]"
    if state.faults:
        cameras = ", ".join(c.value if c else "no camera" for c in state.fault_cameras)
        text += f" [SYSTEM FAULT: check the calibration ({cameras})]"
    return text


def level_colour(level: AlarmLevel) -> Tuple[int, int, int]:
    """Colour (B, G, R) of an alarm level: OFF green, WARNING yellow, ALARM red."""
    return LEVEL_COLOURS[level]
