"""Tests for detection/alarm.py: the alarm state machine with hand-made zones and fake times.

Settings as in configs/alarm.json: confirm 2 frames, hold 1.0 s, max gap 1.0 s, YELLOW warning.
Times are hand-worked in milliseconds (MS turns them into nanoseconds); frames 100 ms apart
unless the test says otherwise. Each helper makes one D3 ZoneResult for one camera.
"""

from typing import Optional

import pytest

from safeview360.core.types import CameraId
from safeview360.detection.alarm import (
    AlarmLevel,
    AlarmState,
    AlarmStateMachine,
    all_zone_results,
    most_dangerous,
)
from safeview360.detection.alarm_config import AlarmConfig
from safeview360.detection.detector import Detection
from safeview360.detection.ground_position import (
    REASON_NO_CALIBRATION,
    REASON_NO_CAMERA,
    REASON_NO_GROUND_HIT,
    REASON_TOO_FAR,
    GroundDetection,
)
from safeview360.detection.zones import Zone, ZoneResult

MS = 1_000_000  # nanoseconds in one millisecond
FRONT = CameraId.FRONT
BACK = CameraId.BACK
OFF, WARNING, ALARM = AlarmLevel.OFF, AlarmLevel.WARNING, AlarmLevel.ALARM


def placed(zone: Zone, camera: CameraId, distance_m: float, cut: bool = False) -> ZoneResult:
    """A detection with a ground point straight in front, `distance_m` from the car."""
    detection = Detection("person", 0.9, (10.0, 10.0, 20.0, 40.0), camera, (0.0, 2.0 + distance_m))
    return ZoneResult(zone, distance_m, GroundDetection(detection, distance_m, cut, None), cut)


def red(camera: CameraId = FRONT, distance_m: float = 0.3) -> ZoneResult:
    """A RED detection (default 0.3 m from the car)."""
    return placed(Zone.RED, camera, distance_m)


def yellow(camera: CameraId = FRONT) -> ZoneResult:
    """A YELLOW detection at 1.0 m."""
    return placed(Zone.YELLOW, camera, 1.0)


def green(camera: CameraId = FRONT) -> ZoneResult:
    """A GREEN detection at 5.0 m."""
    return placed(Zone.GREEN, camera, 5.0)


def blind(camera: CameraId = FRONT) -> ZoneResult:
    """A BLIND detection at 1.0 m (inside a blind region)."""
    return placed(Zone.BLIND, camera, 1.0)


def unplaced(zone: Zone, camera: Optional[CameraId], reason: str, cut: bool = False) -> ZoneResult:
    """A detection without a ground position (UNKNOWN, FAULT, or RED for cut + no ground hit)."""
    detection = Detection("person", 0.9, (10.0, 10.0, 20.0, 40.0), camera)
    return ZoneResult(zone, None, GroundDetection(detection, None, cut, reason), zone is Zone.RED)


def no_hit(camera: CameraId = FRONT) -> ZoneResult:
    """UNKNOWN: the camera ray does not hit the ground (box not cut)."""
    return unplaced(Zone.UNKNOWN, camera, REASON_NO_GROUND_HIT)


def too_far(camera: CameraId = FRONT) -> ZoneResult:
    """UNKNOWN: farther than D2's maximum."""
    return unplaced(Zone.UNKNOWN, camera, REASON_TOO_FAR)


def fault(camera: Optional[CameraId] = None) -> ZoneResult:
    """FAULT: no camera id (camera None) or a camera without calibration."""
    reason = REASON_NO_CAMERA if camera is None else REASON_NO_CALIBRATION
    return unplaced(Zone.FAULT, camera, reason)


def machine(**changes) -> AlarmStateMachine:
    """A machine with the agreed settings, some of them changed by keyword."""
    settings = {"confirm_frames": 2, "hold_s": 1.0, "max_gap_s": 1.0, "yellow_warning": True}
    return AlarmStateMachine(AlarmConfig(**{**settings, **changes}))


def levels(alarm: AlarmStateMachine, frames) -> list:
    """Feed (time in ms, results) pairs; return the levels in order."""
    return [alarm.update(results, t * MS).level for t, results in frames]


def test_one_red_frame_is_flicker_not_an_alarm():
    """RED, nothing, RED, nothing: never 2 in a row, so always OFF (no warning either)."""
    frames = [(0, [red()]), (100, []), (200, [red()]), (300, [])]
    assert levels(machine(), frames) == [OFF, OFF, OFF, OFF]


def test_two_red_frames_start_the_alarm_with_the_reason():
    """Second RED in a row: ALARM; the reason is that detection, seen in this frame."""
    alarm = machine()
    alarm.update([red()], 0)
    second = red(distance_m=0.2)
    state = alarm.update([second], 100 * MS)
    assert state.level is ALARM and state.alarm_on
    assert state.reason is second
    assert state.reason_timestamp_ns == 100 * MS
    assert not state.holding


def test_hold_after_the_object_leaves():
    """Last RED at 100 ms: ALARM (holding) at 1099 ms with the old reason, OFF at 1100 ms."""
    alarm = machine()
    last = red()
    alarm.update([red()], 0)
    alarm.update([last], 100 * MS)
    held = alarm.update([green()], 1099 * MS)
    assert held.level is ALARM and held.holding
    assert held.reason is last and held.reason_timestamp_ns == 100 * MS
    off = alarm.update([], 1100 * MS)
    assert off.level is OFF and off.reason is None and not off.holding


def test_same_camera_no_hit_unknown_restarts_the_hold():
    """Front RED at 0, 100 ms; front UNKNOWN "no ground hit" at 800 ms: off only at 1800 ms."""
    alarm = machine()
    alarm.update([red()], 0)
    alarm.update([red()], 100 * MS)
    keeper = no_hit(FRONT)
    state = alarm.update([keeper], 800 * MS)
    assert state.level is ALARM and state.hold_restarted_by is keeper
    assert alarm.update([], 1100 * MS).level is ALARM  # the old end of the hold
    assert alarm.update([], 1799 * MS).hold_restarted_by is None
    assert alarm.update([], 1800 * MS).level is OFF


def test_too_far_unknown_never_restarts_the_hold():
    """Same as above but "too far": the hold still ends at 1100 ms."""
    alarm = machine()
    alarm.update([red()], 0)
    alarm.update([red()], 100 * MS)
    assert alarm.update([too_far(FRONT)], 800 * MS).hold_restarted_by is None
    assert alarm.update([too_far(FRONT)], 1100 * MS).level is OFF


def test_no_hit_unknown_on_another_camera_does_not_restart():
    """Only the front camera saw RED; a back UNKNOWN cannot be the same object."""
    alarm = machine()
    alarm.update([red(FRONT)], 0)
    alarm.update([red(FRONT)], 100 * MS)
    alarm.update([no_hit(BACK)], 800 * MS)
    assert alarm.update([no_hit(BACK)], 1100 * MS).level is OFF


def test_unknown_alone_never_starts_anything():
    """Ten frames of UNKNOWN (both kinds): always OFF."""
    frames = [(t * 100, [no_hit(), too_far()]) for t in range(10)]
    assert set(levels(machine(), frames)) == {OFF}


def test_fault_is_reported_only_in_its_frame_and_changes_nothing():
    """FAULT frames: OFF, faults listed with their cameras; the next frame has none."""
    alarm = machine()
    state = alarm.update([fault(), fault(BACK), fault(BACK)], 0)
    assert state.level is OFF
    assert len(state.faults) == 3
    assert state.fault_cameras == (None, BACK)
    assert alarm.update([], 100 * MS).faults == ()


def test_fault_neither_keeps_nor_clears_the_alarm():
    """FAULT next to RED: alarm as usual; FAULT during the hold does not extend it."""
    alarm = machine()
    alarm.update([red(), fault(FRONT)], 0)
    on = alarm.update([red(), fault(FRONT)], 100 * MS)
    assert on.level is ALARM and on.fault_cameras == (FRONT,)
    assert alarm.update([fault(FRONT)], 800 * MS).level is ALARM
    assert alarm.update([fault(FRONT)], 1100 * MS).level is OFF


def test_blind_is_treated_like_red():
    """BLIND then RED is 2 in a row: ALARM; the reason is the closer RED (0.3 m < 1.0 m)."""
    alarm = machine()
    assert alarm.update([blind()], 0).level is OFF
    state = alarm.update([blind(), red()], 100 * MS)
    assert state.level is ALARM and state.reason.zone is Zone.RED


def test_cut_box_without_ground_hit_is_red_and_counts():
    """D3 makes a cut box without a ground hit RED (no distance): it starts the alarm."""
    cut_red = unplaced(Zone.RED, FRONT, REASON_NO_GROUND_HIT, cut=True)
    alarm = machine()
    alarm.update([cut_red], 0)
    assert alarm.update([cut_red], 100 * MS).level is ALARM


def test_yellow_gives_a_warning_and_the_worst_level_wins():
    """YELLOW, YELLOW: WARNING; then RED, RED: ALARM (RED also keeps the WARNING row going)."""
    frames = [(0, [yellow()]), (100, [yellow()]), (200, [red(), yellow()]), (300, [red()])]
    assert levels(machine(), frames) == [OFF, WARNING, WARNING, ALARM]


def test_object_moving_closer_yellow_then_red():
    """YELLOW then RED: 2 in a row for WARNING (reason: the RED), 1 for ALARM; next RED: ALARM."""
    alarm = machine()
    alarm.update([yellow()], 0)
    state = alarm.update([red()], 100 * MS)
    assert state.level is WARNING and state.reason.zone is Zone.RED
    assert alarm.update([red()], 200 * MS).level is ALARM


def test_alarm_ends_into_a_warning_while_yellow_is_still_seen():
    """RED at 0, 100 ms, then only YELLOW: ALARM until the hold ends at 1100 ms, then WARNING."""
    frames = [(0, [red()]), (100, [red()]), (600, [yellow()]), (1100, [yellow()])]
    assert levels(machine(), frames) == [OFF, ALARM, ALARM, WARNING]


def test_yellow_warning_can_be_turned_off():
    """yellow_warning False: YELLOW gives nothing; RED still gives the ALARM."""
    frames = [(0, [yellow()]), (100, [yellow()]), (200, [red()]), (300, [red()])]
    assert levels(machine(yellow_warning=False), frames) == [OFF, OFF, OFF, ALARM]


def test_green_gives_nothing():
    """GREEN in every frame: OFF."""
    frames = [(t * 100, [green(), green(BACK)]) for t in range(5)]
    assert set(levels(machine(), frames)) == {OFF}


def test_irregular_time_steps():
    """Detector every Nth frame, steps 30, 400, 250, 700 ms: the hold is in time, not frames."""
    frames = [(0, [red()]), (30, [red()]), (430, []), (680, []), (1029, []), (1030, [])]
    assert levels(machine(), frames) == [OFF, ALARM, ALARM, ALARM, ALARM, OFF]


def test_long_gap_restarts_an_unfinished_confirmation():
    """RED at 0 ms, then 1834 ms gap (data1 frames 550 -> 551), RED: still OFF; next RED: ALARM."""
    frames = [(0, [red()]), (1834, [red()]), (1934, [red()])]
    assert levels(machine(), frames) == [OFF, OFF, ALARM]


def test_long_gap_ends_an_alarm_unless_red_comes_back():
    """ALARM at 100 ms, gap to 1934 ms: OFF with nothing or a keeper; ALARM if RED again."""
    start = [(0, [red()]), (100, [red()])]
    assert levels(machine(), start + [(1934, [no_hit()])])[-1] is OFF
    assert levels(machine(), start + [(1934, [red()])])[-1] is ALARM


def test_hold_time_from_the_config_is_used():
    """hold_s 0.5: last RED at 100 ms, OFF at 600 ms."""
    frames = [(0, [red()]), (100, [red()]), (599, []), (600, [])]
    assert levels(machine(hold_s=0.5), frames) == [OFF, ALARM, ALARM, OFF]


def test_most_dangerous_prefers_rank_then_distance():
    """RED 0.4 m, BLIND 1.0 m (same rank as RED), RED 0.2 m: the RED at 0.2 m; no distance = 0."""
    closest = red(distance_m=0.2)
    assert most_dangerous([red(distance_m=0.4), blind(), closest]) is closest
    cut_red = unplaced(Zone.RED, FRONT, REASON_NO_GROUND_HIT, cut=True)
    assert most_dangerous([closest, cut_red]) is cut_red


@pytest.mark.parametrize("second_ms", [100, 50])
def test_time_must_go_up(second_ms):
    """A repeated (100 ms) or backwards (50 ms) frame time is an error."""
    alarm = machine()
    alarm.update([], 100 * MS)
    with pytest.raises(ValueError, match="go up"):
        alarm.update([], second_ms * MS)


@pytest.mark.parametrize("bad_time", [1.5, True, None])
def test_time_must_be_a_whole_number(bad_time):
    """Nanoseconds are whole numbers (True is not a time)."""
    with pytest.raises(TypeError):
        machine().update([], bad_time)


def test_results_must_be_zone_results():
    """A D2 GroundDetection (not classified yet) is refused."""
    with pytest.raises(TypeError, match="ZoneResult"):
        machine().update([red().detection], 0)


def test_all_zone_results_flattens_cameras():
    """The per-camera output of classify_all becomes one list."""
    a, b, c = red(FRONT), green(FRONT), yellow(BACK)
    assert all_zone_results({FRONT: [a, b], BACK: [c]}) == [a, b, c]


def test_a_refused_frame_can_be_retried_with_the_same_time():
    """A wrong input does not use up the frame time: the corrected call with it works."""
    alarm = machine()
    with pytest.raises(TypeError):
        alarm.update(["not a zone result"], 100 * MS)
    assert alarm.update([], 100 * MS).level is OFF


@pytest.mark.parametrize(
    "make",
    [
        lambda: AlarmState(5, OFF, red(), 5),  # OFF with a reason
        lambda: AlarmState(5, ALARM),  # ALARM without a reason
        lambda: AlarmState(5, ALARM, red(), 6),  # reason seen after the frame
        lambda: AlarmState(5, ALARM, yellow(), 5),  # ALARM because of a YELLOW
        lambda: AlarmState(5, WARNING, green(), 5),  # WARNING because of a GREEN
        lambda: AlarmState(5, WARNING, yellow(), 5, no_hit()),  # restart without ALARM
        lambda: AlarmState(5, OFF, faults=(red(),)),  # a RED in the faults
    ],
)
def test_contradicting_states_are_refused(make):
    """A state that contradicts itself is a ValueError."""
    with pytest.raises(ValueError):
        make()


def test_warning_with_a_red_reason_is_allowed():
    """The first RED frame after a YELLOW: WARNING whose reason is RED (by design)."""
    assert AlarmState(5, WARNING, red(), 5).reason.zone is Zone.RED
