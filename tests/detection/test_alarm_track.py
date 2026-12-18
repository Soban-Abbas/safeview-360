"""Tests for detection/alarm_track.py: debounce, hold, keepers and long gaps.

Hand-worked times in milliseconds (MS turns them into nanoseconds). Settings as in
configs/alarm.json: confirm 2 frames, hold 1000 ms, max gap 1000 ms. "F" is one camera.
"""

import pytest

from safeview360.detection.alarm_track import LevelTrack

MS = 1_000_000  # nanoseconds in one millisecond
F = "front"
B = "back"


def make_track(confirm_frames: int = 2) -> LevelTrack:
    """Track with the agreed settings: hold 1000 ms, max gap 1000 ms."""
    return LevelTrack(confirm_frames, 1000 * MS, 1000 * MS)


def test_one_frame_is_not_enough():
    """Flicker: seen, not seen, seen, not seen never makes 2 in a row."""
    track = make_track()
    for i, seen in enumerate([{F}, set(), {F}, set()]):
        assert track.update(i * 100 * MS, seen) is False


def test_two_frames_in_a_row_turn_it_on():
    """Second sighting in a row: on."""
    track = make_track()
    assert track.update(0, {F}) is False
    assert track.update(100 * MS, {F}) is True


def test_confirm_frames_one_turns_on_at_once():
    """confirm_frames 1: the first sighting is enough."""
    assert make_track(confirm_frames=1).update(0, {F}) is True


def test_hold_after_the_object_leaves():
    """Last sighting at 100 ms: still on at 1099 ms (999 ms later), off at 1100 ms (1000 ms)."""
    track = make_track()
    track.update(0, {F})
    track.update(100 * MS, {F})
    assert track.update(600 * MS, set()) is True
    assert track.update(1099 * MS, set()) is True
    assert track.update(1100 * MS, set()) is False
    assert track.last_seen_ns is None


def test_a_new_sighting_during_the_hold_restarts_it():
    """Seen again at 900 ms: the hold now ends at 1900 ms."""
    track = make_track()
    track.update(0, {F})
    track.update(100 * MS, {F})
    track.update(500 * MS, set())
    track.update(900 * MS, {F})
    assert track.update(1899 * MS, set()) is True
    assert track.update(1900 * MS, set()) is False


def test_keeper_on_a_camera_that_saw_it_restarts_the_hold():
    """Front saw it (0, 100 ms); front keeper at 800 ms restarts: off only at 1800 ms."""
    track = make_track()
    track.update(0, {F})
    track.update(100 * MS, {F})
    assert track.update(800 * MS, set(), keepers={F}) is True
    assert track.hold_restarted is True
    assert track.update(1799 * MS, set()) is True
    assert track.hold_restarted is False
    assert track.update(1800 * MS, set()) is False


def test_keeper_on_another_camera_does_not_restart():
    """Only the back camera has a keeper; the front camera saw the object: no restart."""
    track = make_track()
    track.update(0, {F})
    track.update(100 * MS, {F})
    track.update(800 * MS, set(), keepers={B})
    assert track.hold_restarted is False
    assert track.update(1100 * MS, set()) is False


def test_keeper_never_turns_it_on():
    """A keeper while off does nothing (UNKNOWN alone never starts an alarm)."""
    track = make_track(confirm_frames=1)
    assert track.update(0, set(), keepers={F}) is False


def test_keeper_after_the_hold_ran_out_does_not_bring_it_back():
    """Hold ends at 1100 ms; a keeper at 1100 ms comes too late: off."""
    track = make_track()
    track.update(0, {F})
    track.update(100 * MS, {F})
    assert track.update(1100 * MS, set(), keepers={F}) is False


def test_cameras_of_the_confirming_row_count_for_keepers():
    """Back confirmed the alarm only in the first frame of the row; it still counts."""
    track = make_track()
    track.update(0, {B})
    track.update(100 * MS, {F})
    track.update(900 * MS, set(), keepers={B})
    assert track.hold_restarted is True


def test_cameras_are_forgotten_when_a_row_breaks_while_off():
    """Back saw it once (row broken), then front confirms: back is no keeper."""
    track = make_track()
    track.update(0, {B})
    track.update(100 * MS, set())
    track.update(200 * MS, {F})
    track.update(300 * MS, {F})
    track.update(900 * MS, set(), keepers={B})
    assert track.hold_restarted is False


def test_irregular_time_steps():
    """Steps of 30, 400, 250, 700 ms: hold is measured in frame time, not frame count."""
    track = make_track()
    assert track.update(0, {F}) is False
    assert track.update(30 * MS, {F}) is True  # confirmed, last seen 30 ms
    assert track.update(430 * MS, set()) is True  # 400 ms since
    assert track.update(680 * MS, set()) is True  # 650 ms since
    assert track.update(1380 * MS, set()) is False  # 1350 ms since: off


def test_gap_longer_than_max_restarts_an_unfinished_row():
    """Seen at 0 and 1001 ms later: the row restarts (still off); the next frame confirms."""
    track = make_track()
    track.update(0, {F})
    assert track.update(1001 * MS, {F}) is False
    assert track.streak == 1
    assert track.update(1101 * MS, {F}) is True


def test_gap_exactly_max_keeps_the_row():
    """A gap of exactly 1000 ms is not "more than" the maximum: 2 in a row, on."""
    track = make_track()
    track.update(0, {F})
    assert track.update(1000 * MS, {F}) is True


def test_long_gap_with_no_sighting_after_it_turns_off():
    """On at 100 ms, then a 1834 ms gap (data1 frames 550 -> 551) with nothing seen: off."""
    track = make_track()
    track.update(0, {F})
    track.update(100 * MS, {F})
    assert track.update(1934 * MS, set(), keepers={F}) is False


def test_long_gap_with_a_sighting_after_it_stays_on():
    """On before the gap and seen again after it: stays on (never cleared without evidence)."""
    track = make_track()
    track.update(0, {F})
    track.update(100 * MS, {F})
    assert track.update(1934 * MS, {F}) is True


@pytest.mark.parametrize("args", [(0, MS, MS), (1, 0, MS), (1, MS, 0)])
def test_bad_settings_are_refused(args):
    """Zero settings make no sense."""
    with pytest.raises(ValueError):
        LevelTrack(*args)
