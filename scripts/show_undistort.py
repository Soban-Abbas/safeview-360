"""Save one frame of every camera undistorted, to check by eye that straight lines are straight.

For each camera it writes one JPEG: raw image on the left, undistorted image on the right,
with a thin grid on the undistorted side as a ruler (real straight edges should run along it).
Images go to a folder OUTSIDE the repo, because dataset images must never be committed.
Needs real data, so it is a script and not a unit test. The undistort itself is done by
safeview360.geometry.undistort (tested).

Usage (from the repo root), with our calibration file:
    python scripts/show_undistort.py --root data/avm_slam/data1 \
        --config configs/avm_slam_data1.json --calibration my_calibration.json
or with the AVM-SLAM stitch.json (imported on the fly by the B2 importer):
    python scripts/show_undistort.py --root data/avm_slam/data1 \
        --config configs/avm_slam_data1.json --stitch data/avm_slam/stitch.json
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np

from safeview360.calibration.importers.avm_slam import import_stitch_json
from safeview360.calibration.model import CalibrationFile
from safeview360.geometry.undistort import build_undistort_maps, undistort_image
from safeview360.io.image_sequence import ImageSequenceSource

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = Path(tempfile.gettempdir()) / "safeview360_undistort"

# Default zoom of the undistorted view. 0.5 = half the lens focal length: a wide view that
# still shows the ground near the car (1.0 crops most of the fisheye picture away).
DEFAULT_FOCAL_SCALE = 0.5

# Grid drawn on the undistorted side: spacing in pixels, colour (B, G, R) and line width.
GRID_STEP_PX = 80
GRID_COLOUR = (0, 255, 255)
GRID_THICKNESS_PX = 1


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Read the command-line options (exactly one of --calibration or --stitch)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", required=True, help="dataset folder, e.g. data/avm_slam/data1")
    parser.add_argument("--config", required=True, help="image sequence config (JSON)")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--calibration", help="our CalibrationFile (JSON)")
    source.add_argument("--stitch", help="AVM-SLAM stitch.json (imported on the fly)")
    parser.add_argument("--index", type=int, default=700, help="frame index to use")
    parser.add_argument(
        "--focal-scale",
        type=float,
        default=DEFAULT_FOCAL_SCALE,
        help="zoom of the undistorted image (1.0 = lens scale, smaller = wider view)",
    )
    parser.add_argument("--out", default=str(DEFAULT_OUT_DIR), help="image folder, outside repo")
    return parser.parse_args(argv)


def is_inside_repo(path: Path) -> bool:
    """Return True if `path` is inside this git repo (images must never land there)."""
    try:
        path.resolve().relative_to(REPO_ROOT)
        return True
    except ValueError:
        return False


def load_calibration(args: argparse.Namespace) -> CalibrationFile:
    """Load our calibration file, or import it from stitch.json, depending on the options."""
    if args.calibration:
        return CalibrationFile.load(args.calibration)
    return import_stitch_json(args.stitch)


def draw_grid(image: np.ndarray, step_px: int = GRID_STEP_PX) -> np.ndarray:
    """Return a copy of `image` with thin straight lines every `step_px` pixels.

    Why: the eye is bad at judging if a long edge is straight; next to a ruler line it is easy.
    """
    result = image.copy()
    height, width = result.shape[:2]
    for x in range(step_px, width, step_px):
        cv2.line(result, (x, 0), (x, height - 1), GRID_COLOUR, GRID_THICKNESS_PX)
    for y in range(step_px, height, step_px):
        cv2.line(result, (0, y), (width - 1, y), GRID_COLOUR, GRID_THICKNESS_PX)
    return result


def side_by_side(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Put two colour images next to each other (the right one is resized to the left height)."""
    if right.shape[0] != left.shape[0]:
        scale = left.shape[0] / right.shape[0]
        new_size = (int(round(right.shape[1] * scale)), left.shape[0])
        right = cv2.resize(right, new_size, interpolation=cv2.INTER_AREA)
    return np.hstack([left, right])


def save_image(path: Path, image: np.ndarray) -> None:
    """Write an image as JPEG (works with non-English Windows paths)."""
    ok, encoded = cv2.imencode(".jpg", image)
    if not ok:
        raise OSError(f"Could not encode image for {path}")
    encoded.tofile(str(path))


def main(argv: Optional[List[str]] = None) -> int:
    """Undistort frame `--index` of every camera and save raw | undistorted images."""
    args = parse_args(argv)
    out_dir = Path(args.out)
    if is_inside_repo(out_dir):
        print(f"Refusing to write images inside the repo: {out_dir}", file=sys.stderr)
        return 1
    out_dir.mkdir(parents=True, exist_ok=True)

    calibration = load_calibration(args)
    source = ImageSequenceSource.from_config_file(args.root, args.config)
    frame_set = source.frame_set_at(args.index)
    for camera_id, raw in frame_set.frames.items():
        camera = calibration.cameras[camera_id]
        maps = build_undistort_maps(camera, focal_scale=args.focal_scale)
        undistorted = draw_grid(undistort_image(raw, maps))
        path = out_dir / f"undistort_{camera_id.value}_{args.index}.jpg"
        save_image(path, side_by_side(raw, undistorted))
        print(f"{camera_id.value:<6} ({camera.lens_model}) -> {path}")
    source.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
