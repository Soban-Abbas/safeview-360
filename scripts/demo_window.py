"""Window and keyboard handling of the end-to-end demo (scripts/run_demo.py).

Keys: space = pause/play, right arrow or d = next frame, q or Esc = quit. Closing the window
with its X button also quits. Kept apart from run_demo.py so each file stays short.
"""

from __future__ import annotations

from typing import Tuple

import cv2

WINDOW_NAME = "SafeView-360 demo"
WINDOW_FLAGS = cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO  # the user can shrink the window

# Key codes from cv2.waitKeyEx. Arrow keys differ between Windows and Linux.
KEYS_QUIT = {ord("q"), 27}  # 27 = Esc
KEY_PAUSE = ord(" ")
KEYS_NEXT = {ord("d"), 2555904, 65363}  # d, right arrow (Windows), right arrow (Linux)
PLAY_WAIT_MS = 1  # while playing: only check the keys, do not slow down


def window_closed() -> bool:
    """True if the demo window was closed with its X button (or does not exist).

    Why: without a window, waitKeyEx(0) returns -1 at once, so a paused demo whose window was
    closed would loop forever at 100% CPU. Closing the window therefore quits the demo.
    """
    try:
        return cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1
    except cv2.error:  # some OpenCV builds raise instead of returning -1
        return True


def wait_for_key(paused: bool) -> str:
    """Read the keyboard: "quit", "pause", "next" or "" (nothing). Blocks while paused."""
    while True:
        key = cv2.waitKeyEx(0 if paused else PLAY_WAIT_MS)
        if key in KEYS_QUIT or window_closed():
            return "quit"
        if key == KEY_PAUSE:
            return "pause"
        if key in KEYS_NEXT:
            return "next"
        if not paused:
            return ""


def handle_keys(paused: bool) -> Tuple[bool, bool]:
    """Handle the keys after a frame is shown; return (quit, paused).

    Returns only when the demo may go on to the next frame (or quit), so a paused frame is
    never processed twice (the alarm refuses a repeated frame time).
    """
    while True:
        action = wait_for_key(paused)
        if action == "quit":
            return True, paused
        if action == "pause":
            paused = not paused
            if paused:
                continue  # stay on this frame until the next key
        return False, paused  # playing, "next", or unpaused
