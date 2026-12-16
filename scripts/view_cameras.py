"""Show the 4 cameras of an image-folder dataset in a 2x2 grid, with file number and time.

Reads one FrameSet at a time (never all frames), so it runs on the 4 GB laptop.
Needs the real dataset, so it is a script and not a unit test. The drawing is done by
safeview360.ui.camera_grid (tested); this file only handles options, keys and the window.

Usage (from the repo root):
    python scripts/view_cameras.py --root data/avm_slam/data1 --config configs/avm_slam_data1.json

Keys:
    space         pause / play
    q or Esc      quit (closing the window also quits)
    a or Left     one frame back (when paused)
    d or Right    one frame forward (when paused)
"""

from __future__ import annotations

import argparse
import sys
import time
from typing import List, Optional

import cv2

from safeview360.core.config import load_json_config
from safeview360.ui.camera_grid import build_camera_grid, format_frame_info
from safeview360.io.image_sequence import ImageSequenceSource
from safeview360.io.image_sequence_config import parse_image_sequence_config

WINDOW_NAME = "SafeView-360 cameras"

# Default resize factor: 1280x960 images become 320x240 tiles (small, for the 4 GB laptop).
DEFAULT_SCALE = 0.25
# Default playback speed in frames per second (the dataset is about 10 fps).
DEFAULT_FPS = 10.0
# While paused, check for a key (and a closed window) this often, in milliseconds.
PAUSED_POLL_MS = 50

# Key codes from cv2.waitKeyEx. Arrow keys have different codes on each operating system.
KEY_SPACE = ord(" ")
KEY_ESC = 27
LEFT_ARROW_CODES = {2424832, 65361, 63234}  # Windows, Linux (GTK), macOS
RIGHT_ARROW_CODES = {2555904, 65363, 63235}  # Windows, Linux (GTK), macOS

# Actions returned by key_to_action.
ACTION_NONE = "none"
ACTION_QUIT = "quit"
ACTION_PAUSE = "pause"
ACTION_BACK = "back"
ACTION_FORWARD = "forward"


def key_to_action(key: int) -> str:
    """Turn a cv2.waitKeyEx key code into one of the ACTION_* names.

    Why a function: the key codes differ per operating system; keeping the mapping in one
    place makes it easy to test and to fix.
    """
    if key in (ord("q"), ord("Q"), KEY_ESC):
        return ACTION_QUIT
    if key == KEY_SPACE:
        return ACTION_PAUSE
    if key in (ord("a"), ord("A")) or key in LEFT_ARROW_CODES:
        return ACTION_BACK
    if key in (ord("d"), ord("D")) or key in RIGHT_ARROW_CODES:
        return ACTION_FORWARD
    return ACTION_NONE


def window_is_closed() -> bool:
    """Return True when the user closed the viewer window with its X button."""
    return cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1


def wait_for_action(paused: bool, delay_ms: int) -> str:
    """Wait for the next key and return its action (ACTION_QUIT if the window was closed).

    Playing: wait at most one frame time; no key gives ACTION_NONE (show the next frame).
    Paused: wait until a known key is pressed. Why a short-wait loop and not waitKeyEx(0):
    waitKeyEx(0) would not notice that the window was closed.
    """
    while True:
        key = cv2.waitKeyEx(PAUSED_POLL_MS if paused else delay_ms)
        if window_is_closed():
            return ACTION_QUIT
        action = key_to_action(key)
        if not paused or action != ACTION_NONE:
            return action


def remaining_wait_ms(frame_time_ms: float, used_seconds: float) -> int:
    """Return how long to wait for a key so one frame takes frame_time_ms in total (at least 1).

    Inputs:
    - frame_time_ms: wanted time per frame (1000 / fps).
    - used_seconds: time already spent reading and drawing this frame.

    Why: reading and drawing take about 0.1 s; without subtracting it, 10 fps plays at ~5 fps.
    At least 1 ms, because waitKeyEx(0) would wait forever.
    """
    return max(1, round(frame_time_ms - used_seconds * 1000))


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Read the command-line options.

    argv: the options as a list (None = the real command line). A list lets tests call it.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", required=True, help="dataset folder, e.g. data/avm_slam/data1")
    parser.add_argument("--config", required=True, help="JSON config with camera_folders")
    parser.add_argument(
        "--scale", type=float, default=DEFAULT_SCALE, help="resize factor for every camera image"
    )
    parser.add_argument("--start", type=int, default=0, help="first frame index (0 = first)")
    parser.add_argument(
        "--fps",
        type=float,
        default=DEFAULT_FPS,
        help="playback frames per second (an upper limit: a slow laptop plays slower)",
    )
    parser.add_argument(
        "--step", type=int, default=1, help="during playback, show every Nth frame (1 = all)"
    )
    args = parser.parse_args(argv)
    if args.scale <= 0:
        parser.error("--scale must be greater than 0")
    if args.fps <= 0:
        parser.error("--fps must be greater than 0")
    if args.step < 1:
        parser.error("--step must be 1 or more")
    if args.start < 0:
        parser.error("--start must be 0 or more")
    return args


def main(argv: Optional[List[str]] = None) -> int:
    """Open the dataset and play it in a window until the user quits. Returns the exit code."""
    args = parse_args(argv)
    config = parse_image_sequence_config(load_json_config(args.config))
    source = ImageSequenceSource(args.root, config)
    count = len(source)
    if args.start >= count:
        print(
            f"--start {args.start} is too big: the dataset has {count} frames (0..{count - 1})",
            file=sys.stderr,
        )
        return 1

    # Start time from the first file name only (no image is read).
    start_ns = source.timestamp_at(0)
    frame_time_ms = 1000 / args.fps

    index = args.start
    paused = False
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_AUTOSIZE)
    while True:
        frame_started = time.perf_counter()
        frame_set = source.frame_set_at(index)  # the only FrameSet in memory
        info = format_frame_info(
            index, count, frame_set.timestamp_ns, start_ns, config.name_to_ns_factor, paused
        )
        cv2.imshow(WINDOW_NAME, build_camera_grid(frame_set, args.scale, info))

        used_seconds = time.perf_counter() - frame_started
        action = wait_for_action(paused, remaining_wait_ms(frame_time_ms, used_seconds))
        if action == ACTION_QUIT:
            break
        if action == ACTION_PAUSE:
            paused = not paused
        elif paused and action == ACTION_BACK:
            index = max(0, index - 1)
        elif paused and action == ACTION_FORWARD:
            index = min(count - 1, index + 1)
        elif not paused:
            if index + args.step < count:
                index += args.step
            else:
                paused = True  # stop on the last frame instead of closing the window

    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
