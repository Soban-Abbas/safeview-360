"""Warp each raw camera frame onto the bird's-eye canvas and save the images, to check C1.

Uses birdseye/warp.py: every camera is put on the canvas on its own (other pixels black).
How to check by eye:
- Each camera's picture sits on its own side of the car (front at the top, "forward up").
- Painted lines are straight and continue across the area where two cameras overlap.
- The average picture (all cameras mixed where they overlap) shows ONE copy of floor lines
  in the overlaps if the warp is right. It is only a check, not the stitch (that is task C2).
- With --reference, the average is saved next to a reference bird's-eye image (for data1:
  the dataset BEV image of the same frame). They only line up if the canvas config covers
  the same ground as the reference image.
Images go to a folder OUTSIDE the repo (dataset images must never be committed). Needs real
data, so it is a script and not a unit test.

Usage (from the repo root):
    python scripts/show_birdseye_warp.py --root data/avm_slam/data1 \
        --config configs/avm_slam_data1.json --stitch data/avm_slam/stitch.json \
        --canvas configs/birdseye.json --reference <path to the BEV image of the same frame>
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np

# Same folder (scripts/): reuse the helpers of the B4 check script.
from show_ground_points import is_inside_repo, load_calibration, overview, save_image

from safeview360.birdseye.canvas import load_canvas
from safeview360.birdseye.warp import GroundWarpMaps, build_ground_warp_maps, warp_to_canvas
from safeview360.core.types import CameraId
from safeview360.io.image_sequence import ImageSequenceSource

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = Path(tempfile.gettempdir()) / "safeview360_birdseye_warp"
DEFAULT_CANVAS = REPO_ROOT / "configs" / "birdseye.json"


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Read the command-line options (exactly one of --calibration or --stitch)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", required=True, help="dataset folder, e.g. data/avm_slam/data1")
    parser.add_argument("--config", required=True, help="image sequence config (JSON)")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--calibration", help="our CalibrationFile (JSON)")
    source.add_argument("--stitch", help="AVM-SLAM stitch.json (imported on the fly)")
    parser.add_argument("--canvas", default=str(DEFAULT_CANVAS), help="bird's-eye canvas config")
    parser.add_argument("--index", type=int, default=700, help="frame index to use")
    parser.add_argument("--reference", help="optional reference bird's-eye image to put beside")
    parser.add_argument("--out", default=str(DEFAULT_OUT_DIR), help="image folder, outside repo")
    return parser.parse_args(argv)


def average_of_cameras(
    warped: Dict[CameraId, np.ndarray], maps: Dict[CameraId, GroundWarpMaps]
) -> np.ndarray:
    """Mix the warped cameras: each canvas pixel = mean of the cameras that see it.

    Why: where two cameras overlap, a correct warp puts the same floor line on the same
    canvas pixel, so the mean shows one sharp line; a wrong warp shows two copies.
    """
    total = None
    count = None
    for camera_id, image in warped.items():
        valid = maps[camera_id].valid
        if total is None:
            total = np.zeros(image.shape, dtype=np.float64)
            count = np.zeros(valid.shape, dtype=np.float64)
        total[valid] += image[valid]
        count += valid
    mean = total / np.maximum(count, 1)[..., None]
    return np.round(mean).astype(np.uint8)


def side_by_side(ours: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Our image | the reference image resized to our size."""
    height, width = ours.shape[:2]
    resized = cv2.resize(reference, (width, height), interpolation=cv2.INTER_AREA)
    return np.hstack([ours, resized])


def coverage_text(maps: Dict[CameraId, GroundWarpMaps]) -> str:
    """One line per camera with the share of the canvas it fills, plus the empty share."""
    lines = []
    seen_by_any = None
    for camera_id, camera_maps in maps.items():
        lines.append(f"{camera_id.value:<6} fills {100 * camera_maps.valid.mean():5.1f} %")
        if seen_by_any is None:
            seen_by_any = camera_maps.valid.copy()
        else:
            seen_by_any |= camera_maps.valid
    lines.append(f"empty  (no camera) {100 * (1 - seen_by_any.mean()):5.1f} %")
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    """Warp frame `--index` of every camera onto the canvas and save the images."""
    args = parse_args(argv)
    out_dir = Path(args.out)
    if is_inside_repo(out_dir):
        print(f"Refusing to write images inside the repo: {out_dir}", file=sys.stderr)
        return 1
    out_dir.mkdir(parents=True, exist_ok=True)

    canvas = load_canvas(args.canvas)
    maps = build_ground_warp_maps(load_calibration(args), canvas)
    print(f"canvas {canvas.size[0]} x {canvas.size[1]} pixels, {canvas.pixels_per_meter} px/m")
    print(coverage_text(maps))

    source = ImageSequenceSource.from_config_file(args.root, args.config)
    frame_set = source.frame_set_at(args.index)
    source.close()
    warped = {}
    for camera_id, raw in frame_set.frames.items():
        warped[camera_id] = warp_to_canvas(raw, maps[camera_id])
        path = out_dir / f"warp_{camera_id.value}_{args.index}.jpg"
        save_image(path, warped[camera_id])
        print(f"{camera_id.value:<6} -> {path}")
    if all(camera_id in warped for camera_id in CameraId):
        path = out_dir / f"warp_overview_{args.index}.jpg"
        save_image(path, overview(warped))
        print(f"overview -> {path}")
    mean = average_of_cameras(warped, maps)
    path = out_dir / f"warp_average_{args.index}.jpg"
    save_image(path, mean)
    print(f"average -> {path}")
    if args.reference:
        reference = cv2.imdecode(np.fromfile(args.reference, dtype=np.uint8), cv2.IMREAD_COLOR)
        if reference is None:
            print(f"Could not read the reference image {args.reference}", file=sys.stderr)
            return 1
        path = out_dir / f"warp_vs_reference_{args.index}.jpg"
        save_image(path, side_by_side(mean, reference))
        print(f"average | reference -> {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
