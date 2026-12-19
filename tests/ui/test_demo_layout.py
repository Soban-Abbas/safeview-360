"""Tests for ui/demo_layout.py: layout sizes, alarm bar text and colour, tiles, composition.

Only small synthetic images; no dataset and no detector.
"""

import numpy as np
import pytest

from safeview360.birdseye.zone_overlay import ZONE_COLOURS
from safeview360.core.types import CameraId
from safeview360.detection.alarm import AlarmLevel, AlarmState
from safeview360.detection.detector import Detection
from safeview360.detection.ground_position import (
    REASON_NO_CAMERA,
    REASON_NO_GROUND_HIT,
    GroundDetection,
)
from safeview360.detection.zones import Zone, ZoneResult
from safeview360.ui.demo_layout import (
    BAR_HEIGHT_PX,
    FAULT_BOX_COLOUR,
    LEVEL_BLOCK_WIDTH_PX,
    TEXT_MARGIN_PX,
    LEVEL_COLOURS,
    alarm_bar_lines,
    camera_tile,
    compose_demo_frame,
    demo_layout,
    draw_alarm_bar,
    level_colour,
)

BOX = (40.0, 40.0, 120.0, 100.0)  # in a 160 x 120 raw frame


def zone_result(zone: Zone, distance_m: float) -> ZoneResult:
    """A detection on the front camera with the given zone and distance."""
    detection = Detection("car", 0.9, BOX, CameraId.FRONT, (0.0, 3.0))
    return ZoneResult(zone, distance_m, GroundDetection(detection, distance_m, False, None))


def fault_result() -> ZoneResult:
    """A FAULT: a detection without a camera id."""
    detection = Detection("car", 0.9, BOX)
    return ZoneResult(Zone.FAULT, None, GroundDetection(detection, None, False, REASON_NO_CAMERA))


STATES = {
    AlarmLevel.OFF: AlarmState(5, AlarmLevel.OFF),
    AlarmLevel.WARNING: AlarmState(5, AlarmLevel.WARNING, zone_result(Zone.YELLOW, 1.2), 5),
    AlarmLevel.ALARM: AlarmState(5, AlarmLevel.ALARM, zone_result(Zone.RED, 0.4), 5),
}


# Free space on a 1366 x 768 Windows laptop: about 30 px title bar and 40 px taskbar.
FREE_SCREEN_PX = (1366, 768 - 30 - 40)


def test_layout_fits_a_laptop_screen_with_the_real_sizes():
    """data1 sizes: canvas 700 x 850, camera 1280 x 960, view 620 px high (the demo default)."""
    layout = demo_layout((700, 850), (1280, 960), 620)
    assert layout.birdseye_size == (511, 620)
    assert layout.tile_size == (207, 155)
    assert layout.frame_size == (718, BAR_HEIGHT_PX + 620)
    assert layout.frame_size[0] <= FREE_SCREEN_PX[0]
    assert layout.frame_size[1] <= FREE_SCREEN_PX[1]


def test_layout_refuses_a_tiny_height():
    with pytest.raises(ValueError):
        demo_layout((700, 850), (1280, 960), 3)


@pytest.mark.parametrize(
    "level, colour",
    [
        (AlarmLevel.OFF, (0, 200, 0)),
        (AlarmLevel.WARNING, (0, 220, 255)),
        (AlarmLevel.ALARM, (0, 0, 255)),
    ],
)
def test_level_colour_and_bar_block(level, colour):
    """OFF green, WARNING yellow, ALARM red, also in the block at the left of the bar."""
    assert level_colour(level) == colour
    bar = draw_alarm_bar(600, STATES[level], 10, 1.5, 10)
    assert bar.shape == (BAR_HEIGHT_PX, 600, 3)
    assert tuple(int(v) for v in bar[BAR_HEIGHT_PX - 2, 2]) == colour


def test_every_level_has_a_colour():
    assert set(LEVEL_COLOURS) == set(AlarmLevel)


def test_bar_text_for_each_level():
    off_1, off_2 = alarm_bar_lines(STATES[AlarmLevel.OFF], 650, 0.0, 650)
    assert off_1.strip() == "OFF"
    assert off_2 == "frame 650   t 0.00 s   detections from this frame"
    warn_1, _ = alarm_bar_lines(STATES[AlarmLevel.WARNING], 651, 0.1, 650)
    assert warn_1.startswith("WARNING") and "front car YELLOW 1.20 m" in warn_1
    alarm_1, _ = alarm_bar_lines(STATES[AlarmLevel.ALARM], 651, 0.1, 650)
    assert alarm_1.startswith("ALARM") and "front car RED 0.40 m" in alarm_1


def test_bar_text_says_when_detections_are_reused():
    _, line_2 = alarm_bar_lines(STATES[AlarmLevel.OFF], 652, 0.2, 650)
    assert line_2.endswith("detections from frame 650")


def test_bar_text_shows_the_fault():
    state = AlarmState(5, AlarmLevel.OFF, faults=(fault_result(),))
    line_1, _ = alarm_bar_lines(state, 650, 0.0, 650)
    assert "SYSTEM FAULT" in line_1 and "no camera" in line_1


def test_camera_tile_size_and_box_colour():
    """The tile has the asked size; the box is drawn in the zone colour at the scaled place."""
    raw = np.full((120, 160, 3), 128, dtype=np.uint8)
    tile = camera_tile(raw, [zone_result(Zone.RED, 0.4)], (80, 60), "front")
    assert tile.shape == (60, 80, 3)
    # Box (40, 40, 120, 100) at half size: left edge at x = 20, from y = 20 to 50.
    assert tuple(int(v) for v in tile[35, 20]) == ZONE_COLOURS[Zone.RED]
    assert tuple(int(v) for v in tile[35, 40]) == (128, 128, 128)  # inside the box: untouched
    assert raw[50, 40].tolist() == [128, 128, 128]  # the raw frame is not changed


def test_camera_tile_without_image_is_dark():
    tile = camera_tile(None, [], (80, 60), "left")
    assert tile.shape == (60, 80, 3)
    assert int(tile[2, 2, 0]) < 60


def test_compose_puts_each_part_in_its_place():
    layout = demo_layout((70, 85), (160, 120), 80)
    bar = np.full((BAR_HEIGHT_PX, layout.frame_size[0], 3), 10, dtype=np.uint8)
    birdseye = np.full((85, 70, 3), 50, dtype=np.uint8)
    tile_w, tile_h = layout.tile_size
    tiles = [np.full((tile_h, tile_w, 3), 100 + n, dtype=np.uint8) for n in range(4)]
    out = compose_demo_frame(layout, bar, birdseye, tiles)
    assert out.shape == (layout.frame_size[1], layout.frame_size[0], 3)
    assert int(out[1, 1, 0]) == 10  # bar
    assert int(out[BAR_HEIGHT_PX + 1, 1, 0]) == 50  # bird's-eye
    view_w = layout.birdseye_size[0]
    for n in range(4):
        assert int(out[BAR_HEIGHT_PX + n * tile_h + 1, view_w + 1, 0]) == 100 + n


def test_compose_refuses_wrong_tiles():
    layout = demo_layout((70, 85), (160, 120), 80)
    bar = np.zeros((BAR_HEIGHT_PX, 10, 3), dtype=np.uint8)
    birdseye = np.zeros((85, 70, 3), dtype=np.uint8)
    with pytest.raises(ValueError):
        compose_demo_frame(layout, bar, birdseye, [])
    with pytest.raises(ValueError):
        compose_demo_frame(layout, bar, birdseye, [np.zeros((1, 1, 3), np.uint8)] * 4)


def long_state_with_fault() -> AlarmState:
    """ALARM held, hold restarted by an UNKNOWN, plus a FAULT: the longest line 1 there is."""
    detection = Detection("person", 0.9, BOX, CameraId.RIGHT)
    unknown = ZoneResult(
        Zone.UNKNOWN, None, GroundDetection(detection, None, False, REASON_NO_GROUND_HIT)
    )
    red = zone_result(Zone.RED, 1.72)
    return AlarmState(5, AlarmLevel.ALARM, red, 3, unknown, (fault_result(),))


def test_fault_comes_before_a_long_reason():
    """The fault is first on line 1, so cutting a long line never hides it."""
    line_1, _ = alarm_bar_lines(long_state_with_fault(), 700, 5.0, 700)
    assert line_1.startswith("ALARM   SYSTEM FAULT: check the calibration (no camera)")
    assert line_1.index("SYSTEM FAULT") < line_1.index("front car RED 1.72 m [held]")
    assert "[hold restarted by right person UNKNOWN" in line_1


def test_fault_is_drawn_in_a_red_box_right_after_the_level_block():
    """Bar of the demo width (718 px): the red fault box starts just after the level block."""
    bar = draw_alarm_bar(718, long_state_with_fault(), 700, 5.0, 700)
    box_x = LEVEL_BLOCK_WIDTH_PX + TEXT_MARGIN_PX - 2  # inside the box padding, left of the text
    assert tuple(int(v) for v in bar[2, box_x]) == FAULT_BOX_COLOUR
    no_fault = draw_alarm_bar(718, STATES[AlarmLevel.ALARM], 700, 5.0, 700)
    assert tuple(int(v) for v in no_fault[2, box_x]) != FAULT_BOX_COLOUR
