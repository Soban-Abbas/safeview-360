"""Draw the camera coverage and the blind region (D5) on the stitched bird's-eye image.

Stitches the 4 cameras like scripts/show_birdseye_car.py (C2, C3), then tints every canvas pixel
by how many cameras see that ground point WELL (D5 rule: B4 sees it, inside the lens circle and
the image border margin of configs/coverage.json): red = 0, yellow = 1, green = 2 or more.
The blind region (no camera sees it well, outside the car, within region_distance_m) is
magenta, and the zone lines (D3) are drawn for scale.
Saves coverage_<i>.jpg (counts + blind) and blind_<i>.jpg (only the blind tint) OUTSIDE the
repo and prints the blind area. Needs real data, so it is a script, not a unit test.

Usage (from the repo root):
    python scripts/show_coverage.py --root data/avm_slam/data1 \
        --config configs/avm_slam_data1.json --stitch data/avm_slam/stitch.json --index 700
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np

# Same folder (scripts/): reuse the helpers and defaults of the earlier check scripts.
from show_birdseye_car import DEFAULT_VEHICLE
from show_birdseye_stitch import DEFAULT_CANVAS, DEFAULT_SEAMS
from show_ground_points import is_inside_repo, load_calibration, save_image

from safeview360.birdseye.blend import build_stitch_weights, stitch
from safeview360.birdseye.blind_overlay import build_blind_overlay, draw_blind_overlay
from safeview360.birdseye.canvas import load_canvas
from safeview360.birdseye.car_icon import build_car_icon, draw_car_icon
from safeview360.birdseye.scale_bar import draw_scale_bar
from safeview360.birdseye.seam_fixed import camera_regions, load_seam_config
from safeview360.birdseye.warp import build_ground_warp_maps, warp_to_canvas
from safeview360.birdseye.zone_overlay import build_zone_rings, draw_zone_rings
from safeview360.detection.coverage import (
    build_coverage_map,
    camera_counts,
    distances_to_rectangle_m,
)
from safeview360.detection.coverage_config import load_coverage_config
from safeview360.io.image_sequence import ImageSequenceSource
from safeview360.vehicle.profile import VehicleProfile

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = Path(tempfile.gettempdir()) / "safeview360_coverage"
DEFAULT_COVERAGE = REPO_ROOT / "configs" / "coverage.json"

# Tint per number of cameras that see a pixel well (BGR): 0 red, 1 yellow, 2 or more green.
COUNT_COLOURS = {0: (0, 0, 255), 1: (0, 220, 255), 2: (0, 200, 0)}
COUNT_TINT_ALPHA = 0.35  # part of the tint colour mixed into each pixel
LEGEND = "red 0 cameras, yellow 1, green 2+, magenta BLIND"
LEGEND_ORIGIN_PX = (8, 20)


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
    parser.add_argument("--coverage", default=str(DEFAULT_COVERAGE), help="coverage config")
    parser.add_argument("--index", type=int, nargs="+", default=[700], help="frame index(es)")
    parser.add_argument("--out", default=str(DEFAULT_OUT_DIR), help="image folder, outside repo")
    return parser.parse_args(argv)


def draw_counts(image: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Return a copy of the image tinted by camera count (COUNT_COLOURS, 2 = 2 or more)."""
    result = image.astype(np.float64)
    for count, colour in COUNT_COLOURS.items():
        mask = counts >= count if count == max(COUNT_COLOURS) else counts == count
        tint = np.array(colour, dtype=np.float64)
        result[mask] = (1.0 - COUNT_TINT_ALPHA) * result[mask] + COUNT_TINT_ALPHA * tint
    return np.round(result).astype(np.uint8)


def main(argv: Optional[List[str]] = None) -> int:
    """Build the coverage once, then draw it on every frame of `--index` and save the images."""
    args = parse_args(argv)
    out_dir = Path(args.out)
    if is_inside_repo(out_dir):
        print(f"Refusing to write images inside the repo: {out_dir}", file=sys.stderr)
        return 1
    out_dir.mkdir(parents=True, exist_ok=True)

    calibration = load_calibration(args)
    canvas = load_canvas(args.canvas)
    profile = VehicleProfile.load(args.vehicle)
    config = load_coverage_config(args.coverage)
    seams = load_seam_config(args.seams)
    maps = build_ground_warp_maps(calibration, canvas)
    valid = {camera_id: camera_maps.valid for camera_id, camera_maps in maps.items()}
    weights = build_stitch_weights(
        camera_regions(seams, canvas), valid, seams.blend_width_m, canvas.pixels_per_meter
    )
    icon = build_car_icon(profile, canvas)
    rings = build_zone_rings(canvas, profile)

    coverage = build_coverage_map(calibration, profile, config)
    counts = camera_counts(calibration, canvas, config)
    blind = build_blind_overlay(coverage, canvas)
    report_region(coverage, config.cell_size_m)

    source = ImageSequenceSource.from_config_file(args.root, args.config)
    try:
        for index in args.index:
            frame_set = source.frame_set_at(index)
            warped = {
                camera_id: warp_to_canvas(raw, maps[camera_id])
                for camera_id, raw in frame_set.frames.items()
            }
            stitched = stitch(warped, weights)
            only_blind = draw_car_icon(draw_blind_overlay(stitched, blind), icon)
            with_counts = draw_blind_overlay(draw_counts(stitched, counts), blind)
            with_counts = draw_zone_rings(draw_car_icon(with_counts, icon), rings)
            with_counts = draw_scale_bar(with_counts, canvas)
            cv2.putText(
                with_counts, LEGEND, LEGEND_ORIGIN_PX, cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                (255, 255, 255), 1, cv2.LINE_AA,
            )  # fmt: skip
            save_image(out_dir / f"coverage_{index}.jpg", with_counts)
            save_image(out_dir / f"blind_{index}.jpg", only_blind)
            print(f"frame {index} -> {(out_dir / f'coverage_{index}.jpg').resolve()}")
    finally:
        source.close()
    return 0


def report_region(coverage, cell_size_m: float) -> None:
    """Print how many cells of the region (outside the car, within the distance) each count has."""
    X, Y = coverage.grid.pixel_centres_to_ground()
    distance = distances_to_rectangle_m(X, Y, coverage.footprint_corners_m)
    region = (distance > 0.0) & (distance <= coverage.region_distance_m)
    cell_area_m2 = cell_size_m**2
    zero = int(np.sum(region & (coverage.camera_count == 0)))
    one = int(np.sum(region & (coverage.camera_count == 1)))
    more = int(np.sum(region & (coverage.camera_count >= 2)))
    print(
        f"region up to {coverage.region_distance_m} m from the car: "
        f"blind (0 cameras) {zero * cell_area_m2:.2f} m2, 1 camera {one * cell_area_m2:.2f} m2, "
        f"2+ cameras {more * cell_area_m2:.2f} m2"
    )


if __name__ == "__main__":
    sys.exit(main())
