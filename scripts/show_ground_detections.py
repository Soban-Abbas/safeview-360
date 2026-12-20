"""Run the detector (D1) and put each box on the ground (D2), drawn on the bird's-eye view.

For each frame index: detect on the 4 RAW frames, turn the bottom-centre of each box into a
ground point in meters (detection/ground_position.py), print it, and draw it as a dot on the
stitched bird's-eye image (C1 warp, C2 stitch, C3 car icon). How to check by eye:
- The dot of a parked car should land on that car's lower edge in the bird's-eye view
  (the side nearest the camera that saw it: wheels touch the ground there).
- A dot with a ring is "cut at the bottom": the real contact point may be closer.
- Boxes without a ground position are printed with the reason and not drawn.
- Like the demo, a fisheye contact pixel outside the lens circle (`max_fisheye_angle_deg` in
  `--coverage-config`, D5) gets no ground position (dark ring).
Also saves each raw frame with its boxes and the contact pixel. Images go to a folder OUTSIDE
the repo (dataset images must never be committed). Needs real data and the real model, so it is
a script, not a unit test. Install once: pip install -e ".[detection]".

Usage (from the repo root):
    python scripts/show_ground_detections.py --root data/avm_slam/data1 \
        --config configs/avm_slam_data1.json --stitch data/avm_slam/stitch.json --index 700 790
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np

# Same folder (scripts/): reuse the helpers of the B4, C2, C3 and D1 check scripts.
from show_birdseye_car import DEFAULT_VEHICLE
from show_birdseye_stitch import DEFAULT_CANVAS, DEFAULT_SEAMS
from show_detections import DEFAULT_DETECTION_CONFIG, draw_detections
from show_ground_points import is_inside_repo, load_calibration, save_image

from safeview360.birdseye.blend import build_stitch_weights, stitch
from safeview360.birdseye.canvas import BirdseyeCanvas, load_canvas
from safeview360.birdseye.car_icon import build_car_icon, draw_car_icon
from safeview360.birdseye.scale_bar import draw_scale_bar
from safeview360.birdseye.seam_fixed import camera_regions, load_seam_config
from safeview360.birdseye.warp import build_ground_warp_maps, warp_to_canvas
from safeview360.calibration.model import CalibrationFile
from safeview360.core.types import CameraId
from safeview360.detection.coverage_config import load_coverage_config
from safeview360.detection.detector import Detector, detect_frame_set
from safeview360.detection.detector_config import load_detector_config
from safeview360.detection.ground_position import (
    GroundDetection,
    GroundPositioner,
    contact_pixel,
    load_max_ground_distance_m,
)
from safeview360.detection.yolo_detector import YoloDetector
from safeview360.io.image_sequence import ImageSequenceSource
from safeview360.vehicle.profile import VehicleProfile

DEFAULT_OUT_DIR = Path(tempfile.gettempdir()) / "safeview360_ground_detections"
DEFAULT_COVERAGE_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "coverage.json"

# Dot colour (B, G, R) per camera, so it is clear which camera placed which dot.
CAMERA_COLOURS = {
    CameraId.FRONT: (0, 0, 255),  # red
    CameraId.BACK: (255, 0, 0),  # blue
    CameraId.LEFT: (0, 255, 0),  # green
    CameraId.RIGHT: (0, 255, 255),  # yellow
}
DOT_RADIUS_PX = 6
CUT_RING_RADIUS_PX = 11  # extra ring around a dot whose box is cut at the image bottom
LINE_THICKNESS_PX = 2
TEXT_SCALE = 0.45
CONTACT_COLOUR = (255, 0, 255)  # contact pixel on the raw frames (magenta)


def parse_args(
    argv: Optional[List[str]] = None, default_out: Path = DEFAULT_OUT_DIR
) -> argparse.Namespace:
    """Read the command-line options (exactly one of --calibration or --stitch).

    default_out: image folder when --out is not given (show_zones.py passes its own).
    """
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
    parser.add_argument(
        "--coverage-config", default=str(DEFAULT_COVERAGE_CONFIG), help="coverage config (D5)"
    )
    parser.add_argument("--index", type=int, nargs="+", default=[700], help="frame index(es)")
    parser.add_argument("--out", default=str(default_out), help="image folder, outside repo")
    return parser.parse_args(argv)


def make_positioner(
    args: argparse.Namespace, calibration: CalibrationFile, profile: VehicleProfile
) -> GroundPositioner:
    """The D2 GroundPositioner as the demo builds it: max distance and lens circle from config.

    Inputs: args with detection_config and coverage_config paths; calibration; profile.
    Why one helper: every check script must place boxes exactly like scripts/run_demo.py.
    """
    return GroundPositioner(
        calibration,
        profile,
        load_max_ground_distance_m(args.detection_config),
        max_fisheye_angle_deg=load_coverage_config(args.coverage_config).max_fisheye_angle_deg,
    )


def describe(result: GroundDetection) -> str:
    """One text line for a detection: class, confidence, box, ground point and distance."""
    d = result.detection
    box = ", ".join(f"{value:.0f}" for value in d.box_xyxy)
    text = f"{d.label} {d.confidence:.2f} box ({box})  "
    if result.ground_xy_m is None:
        text += f"no ground position: {result.no_position_reason}"
    else:
        x, y = result.ground_xy_m
        text += f"ground X {x:+.2f} m, Y {y:+.2f} m, distance to car {result.distance_m:.2f} m"
    if result.cut_at_bottom:
        text += "  [cut at bottom: may be closer]"
    return text


def draw_ground_dots(
    image: np.ndarray, canvas: BirdseyeCanvas, results: Dict[CameraId, List[GroundDetection]]
) -> np.ndarray:
    """Return a copy of the bird's-eye image with one dot per detection that has a position.

    Dots outside the canvas are skipped. Colour = camera; a ring = cut at the bottom.
    """
    result = image.copy()
    height, width = result.shape[:2]
    for camera, camera_results in results.items():
        colour = CAMERA_COLOURS.get(camera, (255, 255, 255))
        for item in camera_results:
            if item.ground_xy_m is None:
                continue
            u, v = canvas.ground_to_pixel(*item.ground_xy_m)
            centre = (int(np.floor(u)), int(np.floor(v)))
            if not (0 <= centre[0] < width and 0 <= centre[1] < height):
                continue
            cv2.circle(result, centre, DOT_RADIUS_PX, colour, -1)
            if item.cut_at_bottom:
                cv2.circle(result, centre, CUT_RING_RADIUS_PX, colour, LINE_THICKNESS_PX)
            label = f"{item.detection.label} {item.distance_m:.1f}m"
            cv2.putText(
                result,
                label,
                (centre[0] + DOT_RADIUS_PX + 2, centre[1]),
                cv2.FONT_HERSHEY_SIMPLEX,
                TEXT_SCALE,
                colour,
                1,
            )
    return result


def draw_contact_pixels(image: np.ndarray, results: List[GroundDetection]) -> np.ndarray:
    """Raw frame with the D1 boxes and a dot on each contact pixel (bottom-centre)."""
    result = draw_detections(image, [item.detection for item in results])
    for item in results:
        u, v = contact_pixel(item.detection.box_xyxy)
        cv2.circle(result, (int(round(u)), int(round(v))), DOT_RADIUS_PX, CONTACT_COLOUR, -1)
    return result


def main(argv: Optional[List[str]] = None, detector: Optional[Detector] = None) -> int:
    """Detect, place on the ground, print and draw. `detector` is only given by tests."""
    args = parse_args(argv)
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
    positioner = make_positioner(args, calibration, profile)
    seams = load_seam_config(args.seams)
    maps = build_ground_warp_maps(calibration, canvas)
    valid = {camera_id: camera_maps.valid for camera_id, camera_maps in maps.items()}
    weights = build_stitch_weights(
        camera_regions(seams, canvas), valid, seams.blend_width_m, canvas.pixels_per_meter
    )
    icon = build_car_icon(profile, canvas)

    source = ImageSequenceSource.from_config_file(args.root, args.config)
    try:
        for index in args.index:
            frame_set = source.frame_set_at(index)
            results = positioner.locate_all(detect_frame_set(detector, frame_set))
            print(f"frame {index}")
            for camera, camera_results in results.items():
                for item in camera_results:
                    print(f"  {camera.value:<6} {describe(item)}")
                raw = draw_contact_pixels(frame_set.frames[camera], camera_results)
                save_image(out_dir / f"raw_{camera.value}_{index}.jpg", raw)
            warped = {
                camera_id: warp_to_canvas(raw, maps[camera_id])
                for camera_id, raw in frame_set.frames.items()
            }
            birdseye = draw_scale_bar(draw_car_icon(stitch(warped, weights), icon), canvas)
            save_image(out_dir / f"ground_{index}.jpg", draw_ground_dots(birdseye, canvas, results))
    finally:
        source.close()
    print(f"Images: {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
