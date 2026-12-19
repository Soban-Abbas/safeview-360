"""End-to-end demo (DEMO1): bird's-eye view, zones, alarm and the 4 cameras in one OpenCV window.

Plays a stretch of recorded frames like a video. Every frame: warp and stitch the 4 raw images
into the bird's-eye view (C1, C2) with the car icon and scale bar (C3) and the zone lines (D3).
Every `--step`-th frame: detect on the raw frames (D1), place each box on the ground (D2),
decide its zone (D3) and feed the alarm (D4, only detector frames are fed). Frames in between
reuse the last detections and alarm state, and the bar says from which frame they come.
Optional: save every shown frame as an mp4 OUTSIDE the repo (`--video`), with or without the
window (`--no-window`). Keys: space = pause/play, right arrow or d = next frame, q or Esc = quit.
Needs real data and the real model, so it is a script, not a unit test.
Install: pip install -e ".[detection]". One command (from the repo root):
    python scripts/run_demo.py --root data/avm_slam/data1 --config configs/avm_slam_data1.json \
        --stitch data/avm_slam/stitch.json --start 650 --end 800 --step 3
"""

from __future__ import annotations

import argparse
import dataclasses
import statistics
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2

# Same folder (scripts/): reuse the defaults and helpers of the earlier check scripts.
from show_alarm_timeline import DEFAULT_ALARM_CONFIG
from show_birdseye_car import DEFAULT_VEHICLE
from show_birdseye_stitch import DEFAULT_CANVAS, DEFAULT_SEAMS
from show_detections import DEFAULT_DETECTION_CONFIG
from show_ground_points import is_inside_repo, load_calibration

from safeview360.birdseye.blend import build_stitch_weights, stitch
from safeview360.birdseye.canvas import load_canvas
from safeview360.birdseye.car_icon import build_car_icon, draw_car_icon
from safeview360.birdseye.scale_bar import draw_scale_bar
from safeview360.birdseye.seam_fixed import camera_regions, load_seam_config
from safeview360.birdseye.warp import build_ground_warp_maps, warp_to_canvas
from safeview360.birdseye.zone_overlay import (
    build_zone_rings,
    draw_zone_detections,
    draw_zone_rings,
)
from safeview360.core.types import CameraId
from safeview360.detection.alarm import AlarmStateMachine, all_zone_results
from safeview360.detection.alarm_config import load_alarm_config
from safeview360.detection.detector import Detector, detect_frame_set
from safeview360.detection.detector_config import load_detector_config
from safeview360.detection.ground_position import GroundPositioner, load_max_ground_distance_m
from safeview360.detection.zones import ZoneResult, classify_all
from safeview360.io.image_sequence import ImageSequenceSource
from safeview360.ui.demo_layout import (
    camera_tile,
    compose_demo_frame,
    demo_layout,
    describe_state,
    draw_alarm_bar,
)
from safeview360.vehicle.profile import VehicleProfile

WINDOW_NAME = "SafeView-360 demo"
NS_PER_S = 1e9  # nanoseconds in one second
# Bird's-eye height. With the bar the picture is 676 px high for data1: a 1366 x 768 Windows
# laptop has only about 700 px between the title bar and the taskbar.
DEFAULT_VIEW_HEIGHT_PX = 620
WINDOW_FLAGS = cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO  # the user can shrink the window
TILE_ORDER = (CameraId.FRONT, CameraId.BACK, CameraId.LEFT, CameraId.RIGHT)  # top to bottom
# Errors of a wrong path, file or setting during setup: shown as one short line, not a traceback.
# ImportError = the [detection] extra (Ultralytics) is not installed.
SETUP_ERRORS = (OSError, ValueError, KeyError, IndexError, ImportError)
VIDEO_CODEC = "mp4v"  # FourCC that OpenCV can write without extra libraries

# Key codes from cv2.waitKeyEx. Arrow keys differ between Windows and Linux.
KEYS_QUIT = {ord("q"), 27}  # 27 = Esc
KEY_PAUSE = ord(" ")
KEYS_NEXT = {ord("d"), 2555904, 65363}  # d, right arrow (Windows), right arrow (Linux)
PLAY_WAIT_MS = 1  # while playing: only check the keys, do not slow down


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Read the command-line options (exactly one of --calibration or --stitch)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", required=True, help="dataset folder, e.g. data/avm_slam/data1")
    parser.add_argument("--config", required=True, help="image sequence config (JSON)")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--calibration", help="our CalibrationFile (JSON)")
    source.add_argument("--stitch", help="AVM-SLAM stitch.json (imported on the fly)")
    parser.add_argument("--vehicle", default=str(DEFAULT_VEHICLE), help="vehicle profile (zones)")
    parser.add_argument("--canvas", default=str(DEFAULT_CANVAS), help="bird's-eye canvas config")
    parser.add_argument("--seams", default=str(DEFAULT_SEAMS), help="fixed seam config")
    parser.add_argument(
        "--detection-config", default=str(DEFAULT_DETECTION_CONFIG), help="detector config (JSON)"
    )
    parser.add_argument("--alarm-config", default=str(DEFAULT_ALARM_CONFIG), help="alarm config")
    parser.add_argument("--start", type=int, default=650, help="first frame index")
    parser.add_argument("--end", type=int, default=800, help="last frame index (included)")
    parser.add_argument("--step", type=int, default=3, help="run the detector on every Nth frame")
    parser.add_argument("--imgsz", type=int, help="detector input size in pixels (default: config)")
    parser.add_argument("--video", help="save as this .mp4 file (outside the repo)")
    parser.add_argument("--fps", type=float, help="video frames per second (default: from data)")
    parser.add_argument("--no-window", action="store_true", help="do not open a window")
    parser.add_argument(
        "--view-height", type=int, default=DEFAULT_VIEW_HEIGHT_PX, help="bird's-eye height, px"
    )
    return parser.parse_args(argv)


def check_args(args: argparse.Namespace) -> Optional[str]:
    """Return an error message for options that cannot work together, or None if all is fine."""
    if args.step < 1 or args.end < args.start or args.start < 0:
        return "Need --step >= 1, --start >= 0 and --end >= --start"
    if args.no_window and not args.video:
        return "--no-window needs --video (otherwise nothing is shown or saved)"
    if args.video:
        if Path(args.video).suffix.lower() != ".mp4":
            return f"--video must end in .mp4: {args.video}"
        if is_inside_repo(Path(args.video)):
            return f"Refusing to write the video inside the repo: {args.video}"
    if args.fps is not None and not args.fps > 0:
        return f"--fps must be > 0, got {args.fps}"
    return None


def frames_per_second(source: ImageSequenceSource, start: int, end: int) -> float:
    """Video speed from the data: 1 / median time between frames (data1: about 10 fps).

    Why the median: one long gap (data1 has a 1.834 s gap) must not slow the whole video.
    Uses only file names (timestamps), no images are read.
    """
    steps = [source.timestamp_at(i + 1) - source.timestamp_at(i) for i in range(start, end)]
    steps = [step for step in steps if step > 0]
    if not steps:
        return 10.0  # one frame only: any speed shows it
    return NS_PER_S / statistics.median(steps)


def make_detector(args: argparse.Namespace) -> Detector:
    """The real YOLO detector, with --imgsz replacing the config input size if given."""
    from safeview360.detection.yolo_detector import YoloDetector  # needs the [detection] extra

    config = load_detector_config(args.detection_config)
    if args.imgsz is not None:
        config = dataclasses.replace(config, input_size_px=args.imgsz)
    return YoloDetector(config)


def window_closed() -> bool:
    """True if the demo window was closed with its X button (or does not exist).

    Why: without a window, waitKeyEx(0) returns -1 at once, so a paused demo whose window was
    closed would loop forever at 100% CPU. Closing the window therefore quits the demo.
    """
    try:
        return cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1
    except cv2.error:  # some OpenCV builds raise instead of returning -1
        return True


def check_frame_range(args: argparse.Namespace, frame_count: int) -> None:
    """Raise ValueError if --end is past the last frame of the data.

    Why: otherwise the video speed calculation, or the last frame, fails with an IndexError
    traceback (for example --end 999999 on data1, which has 1426 frames).
    """
    if args.end >= frame_count:
        raise ValueError(
            f"--end must be at most {frame_count - 1} (the data has {frame_count} frames)"
        )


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


def main(argv: Optional[List[str]] = None, detector: Optional[Detector] = None) -> int:
    """Play the demo. `detector` is only given by tests (a fake one)."""
    args = parse_args(argv)
    error = check_args(args)
    if error:
        print(error, file=sys.stderr)
        return 1
    # Everything that does not change per frame is built once here. Files and settings are
    # checked first and the slow model load comes last, so a wrong path fails at once with a
    # short message instead of a traceback after the model load.
    source = None
    try:
        calibration = load_calibration(args)
        profile = VehicleProfile.load(args.vehicle)
        limits = profile.zone_distances()
        source = ImageSequenceSource.from_config_file(args.root, args.config)
        check_frame_range(args, len(source))
        canvas = load_canvas(args.canvas)
        layout = demo_layout(canvas.size, source.frame_size, args.view_height)
        positioner = GroundPositioner(
            calibration, profile, load_max_ground_distance_m(args.detection_config)
        )
        alarm = AlarmStateMachine(load_alarm_config(args.alarm_config))
        maps = build_ground_warp_maps(calibration, canvas)
        valid = {camera_id: camera_maps.valid for camera_id, camera_maps in maps.items()}
        seams = load_seam_config(args.seams)
        weights = build_stitch_weights(
            camera_regions(seams, canvas), valid, seams.blend_width_m, canvas.pixels_per_meter
        )
        icon = build_car_icon(profile, canvas)
        rings = build_zone_rings(canvas, profile)
        if detector is None:
            detector = make_detector(args)
    except SETUP_ERRORS as error:
        if source is not None:
            source.close()
        print(f"Cannot start the demo: {error}", file=sys.stderr)
        return 1
    print(f"zones: red <= {limits.red_m} m, yellow <= {limits.yellow_m} m (from the car rectangle)")

    writer = None
    if args.video:
        Path(args.video).parent.mkdir(parents=True, exist_ok=True)
        fps = args.fps or frames_per_second(source, args.start, args.end)
        fourcc = cv2.VideoWriter_fourcc(*VIDEO_CODEC)
        writer = cv2.VideoWriter(args.video, fourcc, fps, layout.frame_size)
        if not writer.isOpened():
            source.close()
            print(f"Could not open the video file: {args.video}", file=sys.stderr)
            return 1
        print(f"video: {fps:.1f} fps, {layout.frame_size[0]} x {layout.frame_size[1]} px")

    if not args.no_window:
        cv2.namedWindow(WINDOW_NAME, WINDOW_FLAGS)
        cv2.resizeWindow(WINDOW_NAME, *layout.frame_size)

    zones: Dict[CameraId, List[ZoneResult]] = {}
    state = None
    detector_index = args.start
    first_ns: Optional[int] = None
    paused = False
    frames_done = 0
    detector_runs = 0
    detect_s = 0.0
    run_start = time.perf_counter()
    index = args.start
    try:
        while index <= args.end:
            frame_set = source.frame_set_at(index)
            if first_ns is None:
                first_ns = frame_set.timestamp_ns
            if (index - args.start) % args.step == 0:
                tick = time.perf_counter()
                detections = detect_frame_set(detector, frame_set)
                detect_s += time.perf_counter() - tick
                detector_runs += 1
                zones = classify_all(positioner.locate_all(detections), limits)  # no blind (D5)
                state = alarm.update(all_zone_results(zones), frame_set.timestamp_ns)
                detector_index = index
                print(f"{index:>5}  {describe_state(state)}")

            warped = {
                camera_id: warp_to_canvas(raw, maps[camera_id])
                for camera_id, raw in frame_set.frames.items()
            }
            view = draw_zone_rings(draw_car_icon(stitch(warped, weights), icon), rings)
            view = draw_scale_bar(
                draw_zone_detections(view, canvas, all_zone_results(zones)), canvas
            )
            seconds = (frame_set.timestamp_ns - first_ns) / NS_PER_S
            bar = draw_alarm_bar(layout.frame_size[0], state, index, seconds, detector_index)
            tiles = [
                camera_tile(
                    frame_set.frames.get(camera_id),
                    zones.get(camera_id, []),
                    layout.tile_size,
                    camera_id.value,
                )
                for camera_id in TILE_ORDER
            ]
            picture = compose_demo_frame(layout, bar, view, tiles)
            if writer is not None:
                writer.write(picture)
            frames_done += 1

            if not args.no_window:
                cv2.imshow(WINDOW_NAME, picture)
                quit_now, paused = handle_keys(paused)
                if quit_now:
                    break
            index += 1
    finally:
        source.close()
        if writer is not None:
            writer.release()
        if not args.no_window:
            cv2.destroyAllWindows()

    total_s = time.perf_counter() - run_start
    per_run = detect_s / max(detector_runs, 1)
    print(
        f"{frames_done} frames ({detector_runs} with the detector) in {total_s:.1f} s "
        f"(detector {detect_s:.1f} s, {per_run:.2f} s per frame of 4 cameras)"
    )
    if args.video:
        print(f"Video: {Path(args.video).resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
