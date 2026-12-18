"""Debounce and hold for ONE alarm level (D4): "is this level on at this frame?".

The alarm state machine (detection/alarm.py) uses one LevelTrack for ALARM (RED/BLIND) and one
for WARNING (YELLOW or worse). A track knows nothing about zones; each frame it is told:
- seen: the cameras that show the level's zone in this frame (empty = not seen);
- keepers: cameras with a detection that may be the same object, now without a position
  (the per-camera UNKNOWN rule, docs/modules/D-detection.md).

Rules (all times are frame timestamps in nanoseconds, never the computer clock):
1. Confirmation (debounce): the level turns on when it was seen in `confirm_frames` frames in
   a row. A frame without it breaks the row.
2. Long gap: if the time since the previous frame is MORE than `max_gap_ns`, an unfinished row
   starts again from zero (frames before a long gap are too old to confirm anything).
3. Hold: once on, the level stays on while (now - last time it was seen) < hold_ns. At a frame
   with (now - last seen) >= hold_ns and no sighting it turns off. The hold is measured in frame
   time, so a level whose hold ran out during a gap turns off at the next frame, unless that
   frame sees it again.
4. Keepers: while on and the hold has NOT run out at this frame, a keeper camera that saw the
   level since the row started restarts the hold ("last seen" = now). A hold that already ran
   out is not brought back (old evidence after a long gap must not keep an alarm on).
"""

from __future__ import annotations

from typing import Collection, Hashable, Optional, Set


class LevelTrack:
    """On/off state of one level with debounce and hold time (rules in the file header)."""

    def __init__(self, confirm_frames: int, hold_ns: int, max_gap_ns: int) -> None:
        """Make a track that is off.

        Inputs: confirm_frames (>= 1), hold_ns and max_gap_ns (> 0, nanoseconds).
        Why nanoseconds as whole numbers: frame timestamps are whole nanoseconds, so every
        comparison is exact (no rounding surprises in hand-worked tests).
        """
        if confirm_frames < 1 or hold_ns <= 0 or max_gap_ns <= 0:
            raise ValueError("confirm_frames must be >= 1, hold_ns and max_gap_ns > 0")
        self.confirm_frames = confirm_frames
        self.hold_ns = hold_ns
        self.max_gap_ns = max_gap_ns
        self.on = False
        self.streak = 0  # frames in a row that saw the level
        self.last_seen_ns: Optional[int] = None  # frame time of the last sighting (or restart)
        self.hold_restarted = False  # True when a keeper restarted the hold in the last update
        self._last_frame_ns: Optional[int] = None
        # Cameras that saw the level in the current row, and (while on) since it turned on.
        self._cameras: Set[Hashable] = set()

    def update(
        self,
        timestamp_ns: int,
        seen: Collection[Hashable],
        keepers: Collection[Hashable] = (),
    ) -> bool:
        """Feed one frame and return True when the level is on after it.

        Inputs: timestamp_ns of this frame (the caller checks that time goes forward);
        seen = cameras showing the level now; keepers = cameras that may still show the same
        object without a position (only used while on).
        """
        self.hold_restarted = False
        if self._last_frame_ns is not None and timestamp_ns - self._last_frame_ns > self.max_gap_ns:
            self._break_row()
        self._last_frame_ns = timestamp_ns

        if seen:
            self.streak += 1
            self.last_seen_ns = timestamp_ns
            self._cameras.update(seen)
            if self.streak >= self.confirm_frames:
                self.on = True
            return self.on

        self._break_row()
        if not self.on:
            return False
        if timestamp_ns - self.last_seen_ns >= self.hold_ns:
            self._turn_off()
        elif self._cameras.intersection(keepers):
            self.last_seen_ns = timestamp_ns
            self.hold_restarted = True
        return self.on

    @property
    def cameras(self) -> frozenset:
        """Cameras that saw the level in the current row and, while on, since it turned on."""
        return frozenset(self._cameras)

    def _break_row(self) -> None:
        """The row of sightings is broken; while off, its cameras are forgotten too."""
        self.streak = 0
        if not self.on:
            self._cameras.clear()

    def _turn_off(self) -> None:
        """The hold ran out: off, and nothing from this alarm is remembered."""
        self.on = False
        self.last_seen_ns = None
        self._cameras.clear()
