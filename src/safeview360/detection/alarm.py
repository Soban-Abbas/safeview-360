"""Alarm state machine (D4): the zones of one frame + the frame time -> OFF, WARNING or ALARM.

Input per frame: the D3 ZoneResults of all cameras and the FrameSet timestamp in nanoseconds
(frame time, never the computer clock). Output: an AlarmState (level, the reason, faults).
No sound and no UI here: those use the AlarmState later (module E).

What each zone does (docs/modules/D-detection.md, "Alarm (D4)"):
- RED and BLIND: ALARM, after `confirm_frames` frames in a row, held `hold_s` after the last.
- YELLOW: WARNING with the same confirmation and hold (if `yellow_warning`). A RED or BLIND
  frame also counts for the WARNING row, so an object moving closer (YELLOW, then RED) is not
  missed while each row starts again.
- GREEN: nothing.
- UNKNOWN never turns a level on. While the ALARM is on, an UNKNOWN "no ground hit" on a camera
  that gave RED/BLIND since the confirming row started restarts the hold timer. "Too far" never.
- FAULT: never starts, keeps or clears a level; reported in `faults` for exactly the frames
  where it happens (no debounce, no hold).
The worst level wins. Debounce, hold and long-gap rules: detection/alarm_track.py.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict, Iterable, List, Optional, Tuple

from safeview360.core.types import CameraId
from safeview360.detection.alarm_config import AlarmConfig
from safeview360.detection.alarm_track import LevelTrack
from safeview360.detection.ground_position import REASON_NO_GROUND_HIT
from safeview360.detection.zones import ZONE_RANK, Zone, ZoneResult

NS_PER_S = 1_000_000_000  # nanoseconds in one second

ALARM_ZONES = (Zone.RED, Zone.BLIND)  # zones that give the ALARM
WARNING_ZONES = (Zone.YELLOW, Zone.RED, Zone.BLIND)  # YELLOW or worse: count for WARNING


class AlarmLevel(Enum):
    """What the driver should get. The value is the text for logs and the UI."""

    OFF = "off"
    WARNING = "warning"  # something YELLOW (near): show, no alarm sound
    ALARM = "alarm"  # something RED or BLIND (very near or unseen): alarm


@dataclass(frozen=True)
class AlarmState:
    """The answer for one frame.

    - timestamp_ns: the frame time this state is for.
    - level: OFF, WARNING or ALARM (the worst level that is on).
    - reason: the detection behind the level (None when OFF): the most dangerous one of this
      frame, or, while only the hold keeps the level on, the last one that was seen.
    - reason_timestamp_ns: the frame time when `reason` was seen (earlier than timestamp_ns
      while holding).
    - hold_restarted_by: the UNKNOWN "no ground hit" detection that restarted the ALARM hold in
      this frame, or None.
    - faults: the FAULT detections of this frame (setup error: check the calibration).
    """

    timestamp_ns: int
    level: AlarmLevel
    reason: Optional[ZoneResult] = None
    reason_timestamp_ns: Optional[int] = None
    hold_restarted_by: Optional[ZoneResult] = None
    faults: Tuple[ZoneResult, ...] = ()

    def __post_init__(self) -> None:
        """Raise ValueError for a state that contradicts itself.

        Checks: OFF has no reason and no hold restart; WARNING and ALARM have a reason, seen no
        later than this frame; an ALARM reason is RED or BLIND, a WARNING reason YELLOW or worse
        (a WARNING reason may be RED: the first RED frame, before the ALARM is confirmed); a hold
        restart only with ALARM; every fault is a FAULT zone.
        Why: E2 shows the level and the reason; a state like "OFF because of a RED car" would
        make the screen and the sound disagree.
        """
        if self.level is AlarmLevel.OFF:
            if self.reason is not None or self.reason_timestamp_ns is not None:
                raise ValueError("An OFF state has no reason")
        else:
            if self.reason is None or self.reason_timestamp_ns is None:
                raise ValueError(f"A {self.level.name} state needs a reason and its time")
            if self.reason_timestamp_ns > self.timestamp_ns:
                raise ValueError("The reason cannot be seen after the state's frame")
            allowed = ALARM_ZONES if self.level is AlarmLevel.ALARM else WARNING_ZONES
            if self.reason.zone not in allowed:
                raise ValueError(f"A {self.level.name} reason cannot be {self.reason.zone.name}")
        if self.hold_restarted_by is not None and self.level is not AlarmLevel.ALARM:
            raise ValueError("Only an ALARM hold can be restarted")
        if any(item.zone is not Zone.FAULT for item in self.faults):
            raise ValueError("faults may only hold FAULT detections")

    @property
    def alarm_on(self) -> bool:
        """True when the alarm (sound) should be on: level ALARM."""
        return self.level is AlarmLevel.ALARM

    @property
    def holding(self) -> bool:
        """True when the level is on only because of the hold time (not seen this frame)."""
        return self.reason is not None and self.reason_timestamp_ns != self.timestamp_ns

    @property
    def fault_cameras(self) -> Tuple[Optional[CameraId], ...]:
        """Cameras with a FAULT this frame, each once, in order (None = no camera id)."""
        cameras: List[Optional[CameraId]] = []
        for item in self.faults:
            camera = camera_of(item)
            if camera not in cameras:
                cameras.append(camera)
        return tuple(cameras)


def camera_of(result: ZoneResult) -> Optional[CameraId]:
    """The camera of a ZoneResult's detection (None when the detection has no camera id)."""
    return result.detection.detection.camera


def most_dangerous(results: List[ZoneResult]) -> ZoneResult:
    """The result with the most dangerous zone (ZONE_RANK), then the shortest distance.

    A result without a distance (a cut box without a ground hit, RED) counts as 0 m: it is as
    close as its camera can see. Why: the reason shown to the driver should be the worst object.
    """
    return min(
        results,
        key=lambda item: (ZONE_RANK[item.zone], item.distance_m or 0.0),
    )


def all_zone_results(zones_by_camera: Dict[CameraId, List[ZoneResult]]) -> List[ZoneResult]:
    """Flatten the output of `classify_all` (per camera) into one list for `update`."""
    return [item for items in zones_by_camera.values() for item in items]


class AlarmStateMachine:
    """Turns the zones of each frame into an AlarmState (rules in the file header).

    One machine per run. Feed frames in time order with `update`; the timestamps must go up.
    Pure: no clock, no sound, no files, so tests can feed hand-made zones and times.
    """

    def __init__(self, config: AlarmConfig) -> None:
        """Make a machine that is OFF, with the settings from configs/alarm.json."""
        hold_ns = round(config.hold_s * NS_PER_S)
        max_gap_ns = round(config.max_gap_s * NS_PER_S)
        self.config = config
        self._alarm = LevelTrack(config.confirm_frames, hold_ns, max_gap_ns)
        self._warning = LevelTrack(config.confirm_frames, hold_ns, max_gap_ns)
        self._last_timestamp_ns: Optional[int] = None
        # Last reason seen per level, and when: shown while the hold keeps the level on.
        self._reasons: Dict[AlarmLevel, Tuple[ZoneResult, int]] = {}

    def update(self, results: Iterable[ZoneResult], timestamp_ns: int) -> AlarmState:
        """Feed one frame: its ZoneResults (all cameras) and its time; return the new state.

        Raises ValueError if the time does not go up (repeated or backwards frame time: a
        broken source must not silently confuse the hold time) and TypeError for a wrong input.
        """
        # Results are checked BEFORE the time is saved, so a call that fails here can be
        # retried with the same frame time.
        frame = list(results)
        for item in frame:
            if not isinstance(item, ZoneResult):
                raise TypeError(f"update needs ZoneResult items, got {item!r}")
        self._check_time(timestamp_ns)

        faults = tuple(item for item in frame if item.zone is Zone.FAULT)
        alarm_hits = [item for item in frame if item.zone in ALARM_ZONES]
        warning_hits = []
        if self.config.yellow_warning:
            warning_hits = [item for item in frame if item.zone in WARNING_ZONES]
        keepers = [
            item
            for item in frame
            if item.zone is Zone.UNKNOWN
            and item.detection.no_position_reason == REASON_NO_GROUND_HIT
        ]

        alarm_on = self._alarm.update(timestamp_ns, _cameras(alarm_hits), keepers=_cameras(keepers))
        warning_on = self._warning.update(timestamp_ns, _cameras(warning_hits))
        self._remember(AlarmLevel.ALARM, alarm_hits, alarm_on, timestamp_ns)
        self._remember(AlarmLevel.WARNING, warning_hits, warning_on, timestamp_ns)

        restarted_by = None
        if self._alarm.hold_restarted:
            restarted_by = next(item for item in keepers if camera_of(item) in self._alarm.cameras)
        if alarm_on:
            level = AlarmLevel.ALARM
        elif warning_on:
            level = AlarmLevel.WARNING
        else:
            return AlarmState(timestamp_ns, AlarmLevel.OFF, faults=faults)
        reason, seen_ns = self._reasons[level]
        return AlarmState(timestamp_ns, level, reason, seen_ns, restarted_by, faults)

    def _check_time(self, timestamp_ns: int) -> None:
        """Refuse a time that is not a whole number or does not go up."""
        if isinstance(timestamp_ns, bool) or not isinstance(timestamp_ns, int):
            raise TypeError(f"timestamp_ns must be a whole number, got {timestamp_ns!r}")
        last = self._last_timestamp_ns
        if last is not None and timestamp_ns <= last:
            raise ValueError(
                f"Frame time must go up: {timestamp_ns} ns after {last} ns "
                "(repeated or backwards frame)"
            )
        self._last_timestamp_ns = timestamp_ns

    def _remember(
        self, level: AlarmLevel, hits: List[ZoneResult], on: bool, timestamp_ns: int
    ) -> None:
        """Keep the most dangerous hit of this frame as the level's reason; forget it when off."""
        if hits:
            self._reasons[level] = (most_dangerous(hits), timestamp_ns)
        elif not on:
            self._reasons.pop(level, None)


def _cameras(results: List[ZoneResult]) -> set:
    """The set of cameras of some results."""
    return {camera_of(item) for item in results}
