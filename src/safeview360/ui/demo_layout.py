"""Drawing helpers for the end-to-end demo (DEMO1): alarm text, alarm bar, camera tiles, layout.

No window is opened here, so everything can be tested with tiny synthetic images. The demo
script (scripts/run_demo.py) builds the pieces each frame and puts them together with
`compose_demo_frame`. Layout: an alarm bar on top, the bird's-eye view below it on the left,
and the 4 raw camera images, small, in one column on the right.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np

from safeview360.birdseye.zone_overlay import ZONE_COLOURS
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
FAULT_BOX_COLOUR = (0, 0, 255)  # red box behind the system-fault text
FAULT_BOX_PAD_PX = 4  # red box margin around the fault text

# Camera tiles: box line width, label size and the colour of boxes without a zone.
TILE_BOX_THICKNESS_PX = 1
TILE_FONT_SCALE = 0.4
TILE_LABEL_COLOUR = (255, 255, 255)
TILE_LABEL_OUTLINE = (0, 0, 0)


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


def reason_text(state: AlarmState) -> str:
    """The reason part of the state: the detection behind the level, [held], the hold restart.

    Empty when there is no reason (OFF). Shared by describe_state and the alarm bar.
    """
    text = ""
    if state.reason is not None:
        text = describe_result(state.reason)
        if state.holding:
            text += " [held]"
    if state.hold_restarted_by is not None:
        restart = f"[hold restarted by {describe_result(state.hold_restarted_by)}]"
        text = f"{text} {restart}" if text else restart
    return text


def fault_text(state: AlarmState) -> str:
    """ "SYSTEM FAULT: check the calibration (<cameras>)", or "" when there is no fault."""
    if not state.faults:
        return ""
    cameras = ", ".join(c.value if c else "no camera" for c in state.fault_cameras)
    return f"SYSTEM FAULT: check the calibration ({cameras})"


def describe_state(state: AlarmState) -> str:
    """Text for the level: the level, then the reason, the hold restart and any fault."""
    text = f"{state.level.value.upper():<7}"
    reason = reason_text(state)
    if reason:
        text += f" {reason}"
    fault = fault_text(state)
    if fault:
        text += f" [{fault}]"
    return text


def level_colour(level: AlarmLevel) -> Tuple[int, int, int]:
    """Colour (B, G, R) of an alarm level: OFF green, WARNING yellow, ALARM red."""
    return LEVEL_COLOURS[level]


def alarm_bar_lines(
    state: AlarmState, frame_index: int, seconds: float, detector_frame_index: int
) -> Tuple[str, str]:
    """The two text lines of the alarm bar.

    Line 1: the level, then the system fault (if any) BEFORE the reason, so a long reason can
    never push the fault off the bar. Line 2: frame number, time since the first frame (from
    the frame timestamps) and which frame the detections come from.
    Why line 2: between detector frames the last detections are reused; the viewer must see it.
    """
    parts = [state.level.value.upper(), fault_text(state), reason_text(state)]
    line_1 = "   ".join(part for part in parts if part)
    line_2 = f"frame {frame_index}   t {seconds:.2f} s   "
    if detector_frame_index == frame_index:
        line_2 += "detections from this frame"
    else:
        line_2 += f"detections from frame {detector_frame_index}"
    return line_1, line_2


def draw_bar_text(bar: np.ndarray, text: str, x: int, y: int) -> int:
    """Write white bar text with its bottom-left at (x, y); return the x just after it."""
    cv2.putText(
        bar, text, (x, y), FONT, BAR_FONT_SCALE, BAR_TEXT_COLOUR, FONT_THICKNESS, cv2.LINE_AA
    )
    (width, _), _ = cv2.getTextSize(text, FONT, BAR_FONT_SCALE, FONT_THICKNESS)
    return x + width


def draw_alarm_bar(
    width_px: int, state: AlarmState, frame_index: int, seconds: float, detector_frame_index: int
) -> np.ndarray:
    """Return the alarm bar image (BAR_HEIGHT_PX x width_px): coloured level block, then text.

    The block colour is `level_colour(state.level)`. A system fault comes first on line 1, in
    white on a red box, so it is never cut off. The reason follows; if it is too long it is
    cut by the image edge (the full text is in describe_state, printed by the script).
    """
    bar = np.full((BAR_HEIGHT_PX, width_px, 3), BAR_BACKGROUND, dtype=np.uint8)
    block_right = min(LEVEL_BLOCK_WIDTH_PX, width_px) - 1
    cv2.rectangle(bar, (0, 0), (block_right, BAR_HEIGHT_PX - 1), level_colour(state.level), -1)
    cv2.putText(
        bar,
        state.level.value.upper(),
        (TEXT_MARGIN_PX, LINE_1_Y_PX + 8),
        FONT,
        LEVEL_FONT_SCALE,
        LEVEL_TEXT_COLOUR,
        LEVEL_FONT_THICKNESS,
        cv2.LINE_AA,
    )
    x = LEVEL_BLOCK_WIDTH_PX + TEXT_MARGIN_PX
    fault = fault_text(state)
    if fault:
        (width, _), _ = cv2.getTextSize(fault, FONT, BAR_FONT_SCALE, FONT_THICKNESS)
        top_left = (x - FAULT_BOX_PAD_PX, 0)
        bottom_right = (x + width + FAULT_BOX_PAD_PX, LINE_1_Y_PX + FAULT_BOX_PAD_PX)
        cv2.rectangle(bar, top_left, bottom_right, FAULT_BOX_COLOUR, -1)
        x = draw_bar_text(bar, fault, x, LINE_1_Y_PX) + 2 * TEXT_MARGIN_PX
    draw_bar_text(bar, reason_text(state) or ("" if fault else "nothing near"), x, LINE_1_Y_PX)
    _, line_2 = alarm_bar_lines(state, frame_index, seconds, detector_frame_index)
    draw_bar_text(bar, line_2, LEVEL_BLOCK_WIDTH_PX + TEXT_MARGIN_PX, LINE_2_Y_PX)
    return bar


def draw_tile_text(image: np.ndarray, text: str, x: int, y: int) -> None:
    """Small white text with a black outline at (x, y) = bottom-left. Changes `image`."""
    cv2.putText(image, text, (x, y), FONT, TILE_FONT_SCALE, TILE_LABEL_OUTLINE, 3, cv2.LINE_AA)
    cv2.putText(image, text, (x, y), FONT, TILE_FONT_SCALE, TILE_LABEL_COLOUR, 1, cv2.LINE_AA)


def camera_tile(
    raw: Optional[np.ndarray],
    results: Sequence[ZoneResult],
    tile_size: Tuple[int, int],
    label: str,
) -> np.ndarray:
    """Shrink one raw camera image to `tile_size` and draw its D1 boxes, coloured by zone.

    Inputs: raw = full raw frame (None = no image: a dark tile); results = the D3 results of
    this camera (boxes in raw-frame pixels); label = camera name written in the corner.
    Why: boxes are drawn AFTER shrinking (scaled), so they stay sharp on a small tile.
    """
    tile_w, tile_h = tile_size
    if raw is None:
        tile = np.full((tile_h, tile_w, 3), BAR_BACKGROUND, dtype=np.uint8)
        draw_tile_text(tile, f"{label}: no image", TEXT_MARGIN_PX, tile_h // 2)
        return tile
    tile = cv2.resize(raw, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
    scale_x = tile_w / raw.shape[1]
    scale_y = tile_h / raw.shape[0]
    for item in results:
        left, top, right, bottom = item.detection.detection.box_xyxy
        corner_1 = (int(round(left * scale_x)), int(round(top * scale_y)))
        corner_2 = (int(round(right * scale_x)), int(round(bottom * scale_y)))
        cv2.rectangle(tile, corner_1, corner_2, ZONE_COLOURS[item.zone], TILE_BOX_THICKNESS_PX)
    draw_tile_text(tile, label, TEXT_MARGIN_PX, TEXT_MARGIN_PX + 10)
    return tile


def compose_demo_frame(
    layout: DemoLayout, bar: np.ndarray, birdseye: np.ndarray, tiles: Sequence[np.ndarray]
) -> np.ndarray:
    """Put the alarm bar, the bird's-eye view and the 4 tiles into one picture.

    Inputs: bar from draw_alarm_bar (any width; it is cut or padded to the picture width),
    birdseye = the full-size bird's-eye image (scaled here), tiles = 4 images of
    layout.tile_size, top to bottom. Output: image of layout.frame_size.
    """
    if len(tiles) != 4:
        raise ValueError(f"Need 4 camera tiles, got {len(tiles)}")
    width, height = layout.frame_size
    out = np.zeros((height, width, 3), dtype=np.uint8)
    bar_w = min(width, bar.shape[1])
    out[:BAR_HEIGHT_PX, :bar_w] = bar[:BAR_HEIGHT_PX, :bar_w]
    view_w, view_h = layout.birdseye_size
    scaled = cv2.resize(birdseye, (view_w, view_h), interpolation=cv2.INTER_AREA)
    out[BAR_HEIGHT_PX : BAR_HEIGHT_PX + view_h, :view_w] = scaled
    tile_w, tile_h = layout.tile_size
    for number, tile in enumerate(tiles):
        if tile.shape[:2] != (tile_h, tile_w):
            raise ValueError(
                f"Tile {number} is {tile.shape[1]} x {tile.shape[0]}, need {tile_w} x {tile_h}"
            )
        top = BAR_HEIGHT_PX + number * tile_h
        out[top : top + tile_h, view_w : view_w + tile_w] = tile
    return out
