"""Run D1 + D2 + D3 on real frames: zone rings around the car and detections coloured by zone.

For each frame index: detect on the 4 RAW frames (D1), put each box on the ground (D2, with the
lens circle of `--coverage-config`, like the demo), decide its safety zone (D3, with the D5 blind
region, limits from the vehicle profile, defaults red 0.5 m and yellow 1.5 m from
the car rectangle), print it, and draw it on the stitched bird's-eye image (C1 warp, C2 stitch,
C3 car icon) with the red and yellow zone lines. How to check by eye:
- The red and yellow lines are rounded rectangles around the car icon, 0.5 m and 1.5 m out.
- A dot's colour is its zone: green, yellow, red, magenta = blind (D5).
  A circle around a dot = box cut at the image bottom (moved one zone closer).
- UNKNOWN detections (no ground position) are printed with the reason and not drawn.
Images go to a folder OUTSIDE the repo (dataset images must never be committed). Needs real
data and the real model, so it is a script, not a unit test. Install: pip install -e ".[detection]".

Usage (from the repo root):
    python scripts/show_zones.py --root data/avm_slam/data1 \
        --config configs/avm_slam_data1.json --stitch data/avm_slam/stitch.json --index 700 790
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from typing import List, Optional

# Same folder (scripts/): reuse the argument parser and helpers of the D2 check script.
from show_ground_detections import describe, make_positioner, parse_args
from show_ground_points import is_inside_repo, load_calibration, save_image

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
from safeview360.detection.detector import Detector, detect_frame_set
from safeview360.detection.detector_config import load_detector_config
from safeview360.detection.coverage import build_coverage_map
from safeview360.detection.coverage_config import load_coverage_config
from safeview360.detection.yolo_detector import YoloDetector
from safeview360.detection.zones import ZoneResult, classify_all
from safeview360.io.image_sequence import ImageSequenceSource
from safeview360.vehicle.profile import VehicleProfile

DEFAULT_OUT_DIR = Path(tempfile.gettempdir()) / "safeview360_zones"


def describe_zone(result: ZoneResult) -> str:
    """One text line: the zone (and why, if the cut rule moved it), then the D2 description."""
    text = f"{result.zone.value.upper():<7} "
    if result.moved_closer_by_cut:
        text += "(moved closer: cut at bottom) "
    return text + describe(result.detection)


def main(argv: Optional[List[str]] = None, detector: Optional[Detector] = None) -> int:
    """Detect, place, classify, print and draw. `detector` is only given by tests."""
    args = parse_args(argv, default_out=DEFAULT_OUT_DIR)  # own folder, not the D2 script's
    out_dir = Path(args.out)
    if is_inside_repo(out_dir):
        print(f"Refusing to write images inside the repo: {out_dir}", file=sys.stderr)
        return 1
    if detector is None:
        detector = YoloDetector(load_detector_config(args.detection_config))
    out_dir.mkdir(parents=True, exist_ok=True)

    calibration = load_calibration(args)
    canvas = load_canvas(args.canvas)
    profile = VehicleProfile.load(args.vehicle)
    limits = profile.zone_distances()
    positioner = make_positioner(args, calibration, profile)
    coverage = build_coverage_map(calibration, profile, load_coverage_config(args.coverage_config))
    seams = load_seam_config(args.seams)
    maps = build_ground_warp_maps(calibration, canvas)
    valid = {camera_id: camera_maps.valid for camera_id, camera_maps in maps.items()}
    weights = build_stitch_weights(
        camera_regions(seams, canvas), valid, seams.blend_width_m, canvas.pixels_per_meter
    )
    icon = build_car_icon(profile, canvas)
    rings = build_zone_rings(canvas, profile)
    print(f"zones: red <= {limits.red_m} m, yellow <= {limits.yellow_m} m (from the car rectangle)")

    source = ImageSequenceSource.from_config_file(args.root, args.config)
    try:
        for index in args.index:
            frame_set = source.frame_set_at(index)
            placed = positioner.locate_all(detect_frame_set(detector, frame_set))
            zones = classify_all(placed, limits, coverage.is_blind)
            print(f"frame {index}")
            for camera, camera_zones in zones.items():
                for item in camera_zones:
                    print(f"  {camera.value:<6} {describe_zone(item)}")
            warped = {
                camera_id: warp_to_canvas(raw, maps[camera_id])
                for camera_id, raw in frame_set.frames.items()
            }
            image = draw_zone_rings(draw_car_icon(stitch(warped, weights), icon), rings)
            all_zones = [item for camera_zones in zones.values() for item in camera_zones]
            image = draw_scale_bar(draw_zone_detections(image, canvas, all_zones), canvas)
            save_image(out_dir / f"zones_{index}.jpg", image)
    finally:
        source.close()
    print(f"Images: {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
