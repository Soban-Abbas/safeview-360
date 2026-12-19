"""Run D1 + D2 + D3 + D4 over a stretch of real frames and print a timeline of the alarm state.

For every `--step`-th frame from `--start` to `--end`: detect on the 4 RAW frames (D1), put each
box on the ground (D2), decide its zone (D3), and feed the zones with the FRAME timestamp to the
alarm state machine (D4, settings in configs/alarm.json). One line per frame: frame index,
time since the first frame (from the timestamps, not the computer clock), the level, the reason
and the zone counts. When the level changes, the bird's-eye image with zone lines, coloured
dots and the level written on top is saved to a folder OUTSIDE the repo (dataset images must
never be committed; --no-images skips them). Needs real data and the real model, so it is a
script, not a unit test. Install: pip install -e ".[detection]".

Usage (from the repo root):
    python scripts/show_alarm_timeline.py --root data/avm_slam/data1 \
        --config configs/avm_slam_data1.json --stitch data/avm_slam/stitch.json \
        --start 650 --end 800 --step 3
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np

# Same folder (scripts/): reuse the defaults and helpers of the earlier check scripts.
from show_birdseye_car import DEFAULT_VEHICLE
from show_birdseye_stitch import DEFAULT_CANVAS, DEFAULT_SEAMS
from show_detections import DEFAULT_DETECTION_CONFIG
from show_ground_points import is_inside_repo, load_calibration, save_image

from safeview360.birdseye.blend import build_stitch_weights, stitch
from safeview360.birdseye.canvas import load_canvas
from safeview360.birdseye.car_icon import build_car_icon, draw_car_icon
from safeview360.birdseye.seam_fixed import camera_regions, load_seam_config
from safeview360.birdseye.warp import build_ground_warp_maps, warp_to_canvas
from safeview360.birdseye.zone_overlay import (
    build_zone_rings,
    draw_zone_detections,
    draw_zone_rings,
)
from safeview360.detection.alarm import AlarmState, AlarmStateMachine, all_zone_results
from safeview360.detection.alarm_config import load_alarm_config
from safeview360.detection.detector import Detector, detect_frame_set
from safeview360.detection.detector_config import load_detector_config
from safeview360.detection.ground_position import GroundPositioner, load_max_ground_distance_m
from safeview360.detection.yolo_detector import YoloDetector
from safeview360.detection.zones import ZoneResult, classify_all
from safeview360.io.image_sequence import ImageSequenceSource
from safeview360.vehicle.profile import VehicleProfile

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ALARM_CONFIG = REPO_ROOT / "configs" / "alarm.json"
DEFAULT_OUT_DIR = Path(tempfile.gettempdir()) / "safeview360_alarm"
NS_PER_S = 1e9  # nanoseconds in one second

# Banner on the saved images: text colour (B, G, R) per level, and text size.
LEVEL_COLOURS = {"off": (0, 200, 0), "warning": (0, 220, 255), "alarm": (0, 0, 255)}
BANNER_SCALE = 0.6
BANNER_THICKNESS_PX = 2
BANNER_ORIGIN_PX = (8, 22)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Read the command-line options (exactly one of --calibration or --stitch)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", required=True, help="dataset folder, e.g. data/avm_slam/data1")
    parser.add_argument("--config", required=True, help="image sequence config (JSON)")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--calibration", help="our CalibrationFile (JSON)")
    source.add_argument("--stitch", help="AVM-SLAM stitch.json (imported on the fly)")
    parser.add_argument("--vehicle", default=str(DEFAULT_VEHICLE), help="vehicle profile (JSON)")
    parser.add_argument("--canvas", default=str(DEFAULT_CANVAS), help="bird's-eye canvas config")
    parser.add_argument("--seams", default=str(DEFAULT_SEAMS), help="fixed seam config")
    parser.add_argument(
        "--detection-config", default=str(DEFAULT_DETECTION_CONFIG), help="detector config (JSON)"
    )
    parser.add_argument("--alarm-config", default=str(DEFAULT_ALARM_CONFIG), help="alarm config")
    parser.add_argument("--start", type=int, default=650, help="first frame index")
    parser.add_argument("--end", type=int, default=800, help="last frame index (included)")
    parser.add_argument("--step", type=int, default=3, help="run the detector on every Nth frame")
    parser.add_argument("--out", default=str(DEFAULT_OUT_DIR), help="image folder, outside repo")
    parser.add_argument("--no-images", action="store_true", help="print the timeline only")
    return parser.parse_args(argv)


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


def zone_counts(results: List[ZoneResult]) -> str:
    """How many detections of each zone this frame, for example "red 1, green 3"."""
    counts = Counter(item.zone.value for item in results)
    return ", ".join(f"{zone} {count}" for zone, count in sorted(counts.items())) or "none"


def draw_banner(image: np.ndarray, state: AlarmState) -> np.ndarray:
    """Return a copy of the image with the level and reason written at the top left."""
    out = image.copy()
    colour = LEVEL_COLOURS[state.level.value]
    cv2.putText(
        out,
        describe_state(state),
        BANNER_ORIGIN_PX,
        cv2.FONT_HERSHEY_SIMPLEX,
        BANNER_SCALE,
        colour,
        BANNER_THICKNESS_PX,
    )
    return out


def main(argv: Optional[List[str]] = None, detector: Optional[Detector] = None) -> int:
    """Detect, place, classify, run the alarm, print the timeline. `detector` only from tests."""
    args = parse_args(argv)
    out_dir = Path(args.out)
    if is_inside_repo(out_dir):
        print(f"Refusing to write images inside the repo: {out_dir}", file=sys.stderr)
        return 1
    if args.step < 1 or args.end < args.start:
        print("Need --step >= 1 and --end >= --start", file=sys.stderr)
        return 1
    if detector is None:
        detector = YoloDetector(load_detector_config(args.detection_config))

    calibration = load_calibration(args)
    profile = VehicleProfile.load(args.vehicle)
    limits = profile.zone_distances()
    positioner = GroundPositioner(
        calibration, profile, load_max_ground_distance_m(args.detection_config)
    )
    alarm_config = load_alarm_config(args.alarm_config)
    alarm = AlarmStateMachine(alarm_config)
    print(f"zones: red <= {limits.red_m} m, yellow <= {limits.yellow_m} m (from the car rectangle)")
    print(f"alarm: {alarm_config}")

    if not args.no_images:
        out_dir.mkdir(parents=True, exist_ok=True)
        canvas = load_canvas(args.canvas)
        maps = build_ground_warp_maps(calibration, canvas)
        valid = {camera_id: camera_maps.valid for camera_id, camera_maps in maps.items()}
        seams = load_seam_config(args.seams)
        weights = build_stitch_weights(
            camera_regions(seams, canvas), valid, seams.blend_width_m, canvas.pixels_per_meter
        )
        icon = build_car_icon(profile, canvas)
        rings = build_zone_rings(canvas, profile)

    source = ImageSequenceSource.from_config_file(args.root, args.config)
    first_ns: Optional[int] = None
    last_level = None
    run_start = time.perf_counter()
    detect_s = 0.0
    frames_done = 0
    try:
        for index in range(args.start, args.end + 1, args.step):
            frame_set = source.frame_set_at(index)
            if first_ns is None:
                first_ns = frame_set.timestamp_ns
            tick = time.perf_counter()
            detections = detect_frame_set(detector, frame_set)
            detect_s += time.perf_counter() - tick
            zones = classify_all(positioner.locate_all(detections), limits)  # no blind until D5
            results = all_zone_results(zones)
            state = alarm.update(results, frame_set.timestamp_ns)
            frames_done += 1
            seconds = (frame_set.timestamp_ns - first_ns) / NS_PER_S
            line = f"{index:>5}  t {seconds:6.2f} s  {describe_state(state)}"
            print(f"{line}  | {zone_counts(results)}")
            if not args.no_images and state.level != last_level:
                warped = {
                    camera_id: warp_to_canvas(raw, maps[camera_id])
                    for camera_id, raw in frame_set.frames.items()
                }
                image = draw_zone_rings(draw_car_icon(stitch(warped, weights), icon), rings)
                image = draw_banner(draw_zone_detections(image, canvas, results), state)
                save_image(out_dir / f"alarm_{index}_{state.level.value}.jpg", image)
            last_level = state.level
    finally:
        source.close()
    total_s = time.perf_counter() - run_start
    print(
        f"{frames_done} frames in {total_s:.1f} s "
        f"(detector {detect_s:.1f} s, "
        f"{detect_s / max(frames_done, 1):.2f} s per frame of 4 cameras)"
    )
    if not args.no_images:
        print(f"Images (level changes): {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
