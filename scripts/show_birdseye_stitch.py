"""Stitch the 4 warped cameras into one bird's-eye image with fixed seams, to check C2.

Uses birdseye/seam_fixed.py (one region per camera, seams from configs/seam_fixed.json) and
birdseye/blend.py (narrow blend band at each seam, valid masks respected).
How to check by eye:
- Floor lines continue across the seams without a jump or a double line.
- There are no black holes where a camera sees the ground.
- With --reference-dir, the stitch is saved next to the reference bird's-eye image of the
  same frame (data1: the dataset BEV image, file name = frame timestamp). They only line up
  if the canvas config covers the same ground as the reference (data1: 95 px/m, 1354 x 1632).
Numbers: for each camera, the correlation with the reference near the car on that camera's
own side (default 1.6 to 5 m from the car outline), for the stitch and, as a baseline, for
the C1 average of the cameras. The car body and far, blurred ground are left out on purpose.
Images go to a folder OUTSIDE the repo. Needs real data, so it is a script, not a unit test.

Usage (from the repo root):
    python scripts/show_birdseye_stitch.py --root data/avm_slam/data1 \
        --config configs/avm_slam_data1.json --stitch data/avm_slam/stitch.json \
        --canvas <canvas config> --index 700 300 --reference-dir data/avm_slam/data1/BEV/Data/Image
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

# Same folder (scripts/): reuse the helpers of the B4 and C1 check scripts.
from show_birdseye_warp import average_of_cameras, side_by_side
from show_ground_points import is_inside_repo, load_calibration, save_image

from safeview360.birdseye.blend import build_stitch_weights, stitch
from safeview360.birdseye.canvas import BirdseyeCanvas, load_canvas
from safeview360.birdseye.seam_fixed import FixedSeamConfig, camera_regions, load_seam_config
from safeview360.birdseye.warp import build_ground_warp_maps, warp_to_canvas
from safeview360.core.types import CameraId
from safeview360.io.image_sequence import ImageSequenceSource

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = Path(tempfile.gettempdir()) / "safeview360_birdseye_stitch"
DEFAULT_CANVAS = REPO_ROOT / "configs" / "birdseye.json"
DEFAULT_SEAMS = REPO_ROOT / "configs" / "seam_fixed.json"

# Seam lines drawn on the check image: colour (blue, green, red) and length in meters.
SEAM_COLOUR = (0, 255, 255)
SEAM_DRAW_LENGTH_M = 6.0

# Fractional bits of the drawn seam line points (8 bits = 1/256 pixel), for sub-pixel placement.
DRAW_SHIFT = 8

# Largest shift (pixels) tried when matching with the reference; reported with the best shift
# so a small misalignment is visible as a number. 12 px at 95 px/m is about 13 cm.
MAX_SHIFT_PX = 12

# Correlation is not computed on fewer pixels than this (too few to mean anything).
MIN_PIXELS_FOR_SCORE = 100


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Read the command-line options (exactly one of --calibration or --stitch)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", required=True, help="dataset folder, e.g. data/avm_slam/data1")
    parser.add_argument("--config", required=True, help="image sequence config (JSON)")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--calibration", help="our CalibrationFile (JSON)")
    source.add_argument("--stitch", help="AVM-SLAM stitch.json (imported on the fly)")
    parser.add_argument("--canvas", default=str(DEFAULT_CANVAS), help="bird's-eye canvas config")
    parser.add_argument("--seams", default=str(DEFAULT_SEAMS), help="fixed seam config")
    parser.add_argument("--index", type=int, nargs="+", default=[700], help="frame index(es)")
    parser.add_argument("--reference-dir", help="folder of reference images named <timestamp>.*")
    parser.add_argument("--near-m", type=float, nargs=2, default=[1.6, 5.0], metavar=("MIN", "MAX"))
    parser.add_argument("--out", default=str(DEFAULT_OUT_DIR), help="image folder, outside repo")
    return parser.parse_args(argv)


def distance_to_car_m(canvas: BirdseyeCanvas, seams: FixedSeamConfig) -> np.ndarray:
    """Distance (m) of every canvas pixel's ground point to the car outline (0 inside it).

    The car outline is the rectangle around the 4 seam corner points (axis aligned).
    """
    xs = [seam.origin_m[0] for seam in seams.corners.values()]
    ys = [seam.origin_m[1] for seam in seams.corners.values()]
    X, Y = canvas.pixel_centres_to_ground()
    dx = np.maximum(np.maximum(min(xs) - X, X - max(xs)), 0.0)
    dy = np.maximum(np.maximum(min(ys) - Y, Y - max(ys)), 0.0)
    return np.hypot(dx, dy)


def near_side_masks(
    regions: Dict[CameraId, np.ndarray], distance_m: np.ndarray, near_m: Tuple[float, float]
) -> Dict[CameraId, np.ndarray]:
    """Per camera: its own region, only between near_m[0] and near_m[1] meters from the car."""
    ring = (distance_m >= near_m[0]) & (distance_m <= near_m[1])
    return {camera_id: region & ring for camera_id, region in regions.items()}


def correlation(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    """Normalised correlation (-1..1) of two grey images over the True pixels of mask.

    Returns NaN if there are too few pixels or one image is flat there.
    """
    if mask.sum() < MIN_PIXELS_FOR_SCORE:
        return float("nan")
    x = a[mask].astype(np.float64)
    y = b[mask].astype(np.float64)
    x -= x.mean()
    y -= y.mean()
    norm = np.sqrt((x * x).sum() * (y * y).sum())
    return float((x * y).sum() / norm) if norm > 0 else float("nan")


def best_shift_correlation(
    ours: np.ndarray, reference: np.ndarray, mask: np.ndarray, max_shift: int
) -> Tuple[float, float, Tuple[int, int]]:
    """Correlation at shift 0, and the best one when the reference moves up to max_shift px.

    Output: (score at shift 0, best score, (dx, dy) of the best score). A best shift of
    (0, 0) means our picture lies exactly on the reference.
    """
    at_zero = correlation(ours, reference, mask)
    best, best_shift = at_zero, (0, 0)
    for dy in range(-max_shift, max_shift + 1):
        for dx in range(-max_shift, max_shift + 1):
            moved = np.roll(reference, (dy, dx), axis=(0, 1))
            score = correlation(ours, moved, mask)
            if score > best:
                best, best_shift = score, (dx, dy)
    return at_zero, best, best_shift


def draw_seams(image: np.ndarray, canvas: BirdseyeCanvas, seams: FixedSeamConfig) -> np.ndarray:
    """Copy of the image with every seam drawn as a line from its corner outward."""
    result = image.copy()
    for seam in seams.corners.values():
        start = np.array(seam.origin_m)
        end = start + SEAM_DRAW_LENGTH_M * np.array(seam.direction)
        points = [_ground_to_draw_point(canvas, x, y) for x, y in (start, end)]
        cv2.line(result, points[0], points[1], SEAM_COLOUR, 1, cv2.LINE_AA, shift=DRAW_SHIFT)
    return result


def _ground_to_draw_point(canvas: BirdseyeCanvas, x: float, y: float) -> Tuple[int, int]:
    """Ground point (meters) -> integer point for cv2 drawing with DRAW_SHIFT.

    Same pixel-centre rule as the seam regions (seam_fixed.py): cv2 puts integer point (u, v)
    at the centre of pixel (u, v), so half a pixel is taken off. Without it the drawn line
    would sit half a pixel away from the real seam.
    """
    scale = canvas.pixels_per_meter
    u = (x - canvas.x_min_m) * scale - 0.5
    v = (canvas.y_max_m - y) * scale - 0.5
    return int(round(u * (1 << DRAW_SHIFT))), int(round(v * (1 << DRAW_SHIFT)))


def find_reference(folder: Path, timestamp_ns: int) -> Optional[Path]:
    """The image in `folder` whose file name (without extension) is the frame timestamp."""
    matches = sorted(folder.glob(f"{timestamp_ns}.*"))
    return matches[0] if matches else None


def read_colour_image(path: Path) -> Optional[np.ndarray]:
    """Read a colour image (works with non-English Windows paths); None if unreadable."""
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)


def score_lines(
    stitched: np.ndarray,
    average: np.ndarray,
    reference: np.ndarray,
    masks: Dict[CameraId, np.ndarray],
) -> List[str]:
    """One text line per camera: correlation of stitch and of C1 average with the reference."""
    height, width = stitched.shape[:2]
    resized = cv2.resize(reference, (width, height), interpolation=cv2.INTER_AREA)
    grey_ref = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    grey_stitch = cv2.cvtColor(stitched, cv2.COLOR_BGR2GRAY)
    grey_average = cv2.cvtColor(average, cv2.COLOR_BGR2GRAY)
    lines = []
    for camera_id, mask in masks.items():
        zero, best, shift = best_shift_correlation(grey_stitch, grey_ref, mask, MAX_SHIFT_PX)
        baseline = correlation(grey_average, grey_ref, mask)
        lines.append(
            f"{camera_id.value:<6} stitch {zero:5.2f} (best {best:5.2f} at shift {shift}), "
            f"C1 average {baseline:5.2f}, {int(mask.sum())} px"
        )
    return lines


def main(argv: Optional[List[str]] = None) -> int:
    """Stitch every frame of `--index` and save the images (and scores with a reference)."""
    args = parse_args(argv)
    out_dir = Path(args.out)
    if is_inside_repo(out_dir):
        print(f"Refusing to write images inside the repo: {out_dir}", file=sys.stderr)
        return 1
    out_dir.mkdir(parents=True, exist_ok=True)

    canvas = load_canvas(args.canvas)
    seams = load_seam_config(args.seams)
    maps = build_ground_warp_maps(load_calibration(args), canvas)
    regions = camera_regions(seams, canvas)
    valid = {camera_id: camera_maps.valid for camera_id, camera_maps in maps.items()}
    weights = build_stitch_weights(regions, valid, seams.blend_width_m, canvas.pixels_per_meter)
    masks = near_side_masks(regions, distance_to_car_m(canvas, seams), tuple(args.near_m))
    print(f"canvas {canvas.size[0]} x {canvas.size[1]} pixels, blend {seams.blend_width_m} m")

    source = ImageSequenceSource.from_config_file(args.root, args.config)
    try:
        for index in args.index:
            frame_set = source.frame_set_at(index)
            warped = {
                camera_id: warp_to_canvas(raw, maps[camera_id])
                for camera_id, raw in frame_set.frames.items()
            }
            stitched = stitch(warped, weights)
            save_image(out_dir / f"stitch_{index}.jpg", stitched)
            save_image(out_dir / f"stitch_seams_{index}.jpg", draw_seams(stitched, canvas, seams))
            print(f"frame {index} (timestamp {frame_set.timestamp_ns}) -> {out_dir}")
            if not args.reference_dir:
                continue
            path = find_reference(Path(args.reference_dir), frame_set.timestamp_ns)
            reference = read_colour_image(path) if path else None
            if reference is None:
                print(f"  no readable reference image for frame {index}", file=sys.stderr)
                continue
            pair = side_by_side(stitched, reference)
            save_image(out_dir / f"stitch_vs_reference_{index}.jpg", pair)
            average = average_of_cameras(warped, maps)
            for line in score_lines(stitched, average, reference, masks):
                print("  " + line)
    finally:
        source.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
