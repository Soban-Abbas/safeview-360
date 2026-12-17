"""Show the fixed seams next to seams turned by hand, to check C4.

The angles are given on the command line; nothing here looks at the picture (choosing the
angle is the smart seam, C5). Per frame it saves, OUTSIDE the repo:
- seam_fixed_vs_moved_<index>.jpg: fixed seams | turned seams;
- seam_lines_<index>.jpg: the same with the seam lines drawn;
and once seam_overlap.jpg: the overlap region of every corner, tinted on the first frame.
How to check by eye:
- With the lines: the seam really has the new angle, and only at the given corners.
- Floor lines still continue across the turned seam, and there are no black holes.
- A tall object next to a seam is shown by one camera or the other depending on the angle.
Needs real data, so it is a script, not a unit test.

Usage (from the repo root):
    python scripts/show_birdseye_seam_angle.py --root data/avm_slam/data1 \
        --config configs/avm_slam_data1.json --stitch data/avm_slam/stitch.json \
        --index 700 750 --angles front_left=165 front_right=20
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

# Same folder (scripts/): reuse the helpers of the B4, C1 and C2 check scripts.
from show_birdseye_stitch import draw_seams
from show_birdseye_warp import side_by_side
from show_ground_points import is_inside_repo, load_calibration, save_image

from safeview360.birdseye.blend import build_stitch_weights, stitch
from safeview360.birdseye.canvas import load_canvas
from safeview360.birdseye.seam_adjust import seams_with_angles, update_corner_weights
from safeview360.birdseye.seam_fixed import CORNER_NAMES, camera_regions, load_seam_config
from safeview360.birdseye.seam_overlap import CornerOverlap, corner_overlaps, load_seam_limits
from safeview360.birdseye.warp import build_ground_warp_maps, warp_to_canvas
from safeview360.io.image_sequence import ImageSequenceSource

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = Path(tempfile.gettempdir()) / "safeview360_birdseye_seam_angle"
CONFIGS = REPO_ROOT / "configs"

# Colour (blue, green, red) of the overlap regions and how strongly they are tinted (0..1).
OVERLAP_COLOUR = (0, 200, 0)
OVERLAP_STRENGTH = 0.4


def parse_angle(text: str) -> Tuple[str, float]:
    """Read one "corner=degrees" option, for example "front_left=160"."""
    name, _, value = text.partition("=")
    if name not in CORNER_NAMES:
        raise argparse.ArgumentTypeError(f"corner must be one of {list(CORNER_NAMES)}")
    try:
        return name, float(value)
    except ValueError as e:
        raise argparse.ArgumentTypeError(f'"{text}" is not corner=degrees') from e


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Read the command-line options (exactly one of --calibration or --stitch)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", required=True, help="dataset folder, e.g. data/avm_slam/data1")
    parser.add_argument("--config", required=True, help="image sequence config (JSON)")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--calibration", help="our CalibrationFile (JSON)")
    source.add_argument("--stitch", help="AVM-SLAM stitch.json (imported on the fly)")
    parser.add_argument("--canvas", default=str(CONFIGS / "birdseye.json"), help="canvas config")
    parser.add_argument("--seams", default=str(CONFIGS / "seam_fixed.json"), help="fixed seams")
    parser.add_argument("--limits", default=str(CONFIGS / "seam_overlap.json"), help="seam limits")
    parser.add_argument("--index", type=int, nargs="+", default=[700], help="frame index(es)")
    parser.add_argument(
        "--angles", type=parse_angle, nargs="+", required=True, metavar="CORNER=DEGREES"
    )
    parser.add_argument("--out", default=str(DEFAULT_OUT_DIR), help="image folder, outside repo")
    return parser.parse_args(argv)


def tint_overlaps(image: np.ndarray, overlaps: Dict[str, CornerOverlap]) -> np.ndarray:
    """Copy of the image with the overlap region of every corner tinted."""
    result = image.astype(np.float32)
    for overlap in overlaps.values():
        mixed = (1 - OVERLAP_STRENGTH) * result[overlap.mask]
        result[overlap.mask] = mixed + OVERLAP_STRENGTH * np.array(OVERLAP_COLOUR)
    return np.round(result).astype(np.uint8)


def main(argv: Optional[List[str]] = None) -> int:
    """Save fixed | turned seams for every frame of `--index`."""
    args = parse_args(argv)
    out_dir = Path(args.out)
    if is_inside_repo(out_dir):
        print(f"Refusing to write images inside the repo: {out_dir}", file=sys.stderr)
        return 1

    canvas = load_canvas(args.canvas)
    fixed = load_seam_config(args.seams)
    maps = build_ground_warp_maps(load_calibration(args), canvas)
    valid = {camera_id: camera_maps.valid for camera_id, camera_maps in maps.items()}
    overlaps = corner_overlaps(fixed, canvas, valid, load_seam_limits(args.limits))
    for name, overlap in overlaps.items():
        print(
            f"{name:<11} fixed {overlap.fixed_angle_deg:5.1f}, "
            f"allowed {overlap.min_angle_deg:5.1f} to {overlap.max_angle_deg:5.1f} degrees"
        )
    angles = dict(args.angles)
    try:
        moved = seams_with_angles(fixed, angles, overlaps)
    except ValueError as e:
        print(e, file=sys.stderr)
        return 1
    fixed_weights = build_stitch_weights(
        camera_regions(fixed, canvas), valid, fixed.blend_width_m, canvas.pixels_per_meter
    )
    moved_weights = fixed_weights
    for name in angles:
        moved_weights = update_corner_weights(moved_weights, moved, valid, canvas, name)

    out_dir.mkdir(parents=True, exist_ok=True)
    source = ImageSequenceSource.from_config_file(args.root, args.config)
    try:
        for position, index in enumerate(args.index):
            frames = source.frame_set_at(index).frames
            warped = {c: warp_to_canvas(raw, maps[c]) for c, raw in frames.items()}
            before, after = stitch(warped, fixed_weights), stitch(warped, moved_weights)
            if position == 0:
                tinted = draw_seams(tint_overlaps(before, overlaps), canvas, fixed)
                save_image(out_dir / "seam_overlap.jpg", tinted)
            save_image(out_dir / f"seam_fixed_vs_moved_{index}.jpg", side_by_side(before, after))
            lines = side_by_side(
                draw_seams(before, canvas, fixed), draw_seams(after, canvas, moved)
            )
            save_image(out_dir / f"seam_lines_{index}.jpg", lines)
            print(f"frame {index} -> {out_dir}")
    finally:
        source.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
