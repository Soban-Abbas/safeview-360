"""Draw the car icon and the scale bar on the stitched bird's-eye image, to check C3.

Stitches the 4 cameras like scripts/show_birdseye_stitch.py (C2), then pastes the car icon
from the vehicle profile (birdseye/car_icon.py) and a scale bar (birdseye/scale_bar.py).
How to check by eye:
- The black hole and the smeared car body in the middle are hidden by the icon.
- The icon points forward (head lights up) and is centred where the car is.
- Its size matches the car: the bird's-eye ground lines beside it should not be covered.
- Known limit: the car body seen by the side cameras is still stretched outward next to
  the icon (flat-ground warp); the icon only covers the footprint.
Saves: stitch_<i>.jpg (before), car_<i>.jpg (after) and before_after_<i>.jpg (side by
side, zoomed on the car). Images go to a folder OUTSIDE the repo. Needs real data, so it
is a script, not a unit test.

Usage (from the repo root):
    python scripts/show_birdseye_car.py --root data/avm_slam/data1 \
        --config configs/avm_slam_data1.json --stitch data/avm_slam/stitch.json \
        --vehicle configs/vehicles/avm_slam_data1.json --canvas <canvas config> --index 700 750
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path
from typing import List, Optional

import numpy as np

# Same folder (scripts/): reuse the helpers of the B4 and C2 check scripts.
from show_birdseye_stitch import DEFAULT_CANVAS, DEFAULT_SEAMS
from show_ground_points import is_inside_repo, load_calibration, save_image

from safeview360.birdseye.blend import build_stitch_weights, stitch
from safeview360.birdseye.canvas import BirdseyeCanvas, load_canvas
from safeview360.birdseye.car_icon import build_car_icon, draw_car_icon
from safeview360.birdseye.scale_bar import draw_scale_bar
from safeview360.birdseye.seam_fixed import camera_regions, load_seam_config
from safeview360.birdseye.warp import build_ground_warp_maps, warp_to_canvas
from safeview360.io.image_sequence import ImageSequenceSource
from safeview360.vehicle.profile import VehicleProfile

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = Path(tempfile.gettempdir()) / "safeview360_birdseye_car"
DEFAULT_VEHICLE = REPO_ROOT / "configs" / "vehicles" / "avm_slam_data1.json"

# Ground shown around the car in the zoomed before/after image (meters past the footprint).
ZOOM_MARGIN_M = 1.5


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
    parser.add_argument("--index", type=int, nargs="+", default=[700], help="frame index(es)")
    parser.add_argument("--out", default=str(DEFAULT_OUT_DIR), help="image folder, outside repo")
    return parser.parse_args(argv)


def zoom_on_car(image: np.ndarray, canvas: BirdseyeCanvas, profile: VehicleProfile) -> np.ndarray:
    """Crop of the image: the car footprint plus ZOOM_MARGIN_M of ground on every side.

    Why: on the full canvas the car is small; the crop shows the icon edges clearly.
    """
    half_w = profile.width_m / 2.0 + ZOOM_MARGIN_M
    half_l = profile.length_m / 2.0 + ZOOM_MARGIN_M
    left, top = canvas.ground_to_pixel(-half_w, half_l)
    right, bottom = canvas.ground_to_pixel(half_w, -half_l)
    height, width = image.shape[:2]
    rows = slice(max(int(np.floor(top)), 0), min(int(np.ceil(bottom)), height))
    cols = slice(max(int(np.floor(left)), 0), min(int(np.ceil(right)), width))
    return image[rows, cols]


def main(argv: Optional[List[str]] = None) -> int:
    """Stitch every frame of `--index`, add the car icon and scale bar, save the images."""
    args = parse_args(argv)
    out_dir = Path(args.out)
    if is_inside_repo(out_dir):
        print(f"Refusing to write images inside the repo: {out_dir}", file=sys.stderr)
        return 1
    out_dir.mkdir(parents=True, exist_ok=True)

    canvas = load_canvas(args.canvas)
    profile = VehicleProfile.load(args.vehicle)
    seams = load_seam_config(args.seams)
    maps = build_ground_warp_maps(load_calibration(args), canvas)
    valid = {camera_id: camera_maps.valid for camera_id, camera_maps in maps.items()}
    regions = camera_regions(seams, canvas)
    weights = build_stitch_weights(regions, valid, seams.blend_width_m, canvas.pixels_per_meter)
    icon = build_car_icon(profile, canvas)
    print(
        f"canvas {canvas.size[0]} x {canvas.size[1]} pixels, car '{profile.name}' "
        f"{profile.width_m} x {profile.length_m} m"
    )

    source = ImageSequenceSource.from_config_file(args.root, args.config)
    try:
        for index in args.index:
            frame_set = source.frame_set_at(index)
            warped = {
                camera_id: warp_to_canvas(raw, maps[camera_id])
                for camera_id, raw in frame_set.frames.items()
            }
            stitched = stitch(warped, weights)
            with_car = draw_scale_bar(draw_car_icon(stitched, icon), canvas)
            save_image(out_dir / f"stitch_{index}.jpg", stitched)
            save_image(out_dir / f"car_{index}.jpg", with_car)
            pair = np.hstack(
                [zoom_on_car(stitched, canvas, profile), zoom_on_car(with_car, canvas, profile)]
            )
            save_image(out_dir / f"before_after_{index}.jpg", pair)
            print(f"frame {index} (timestamp {frame_set.timestamp_ns}) -> {out_dir}")
    finally:
        source.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
