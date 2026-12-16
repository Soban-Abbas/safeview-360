"""Draw a 1 m ground grid and labelled ground points (meters) on raw camera frames, to check B4.

The GroundProjector (safeview360.geometry.ground_projection) turns each ground point into a
pixel of every camera that sees it. How to check by eye:
- Grid lines should lie flat on the floor and follow painted parking lines in direction.
- A labelled point seen by two neighbouring cameras must sit on the SAME floor spot in both.
- Use --points to mark your own ground points, for example parking line corners in meters.
It writes one JPEG per camera and a 2 x 2 overview, to a folder OUTSIDE the repo (dataset
images must never be committed). Needs real data, so it is a script and not a unit test.

Usage (from the repo root):
    python scripts/show_ground_points.py --root data/avm_slam/data1 \
        --config configs/avm_slam_data1.json --stitch data/avm_slam/stitch.json
    (or --calibration my_calibration.json instead of --stitch; add --points "3,4;-2.5,1")
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from safeview360.calibration.importers.avm_slam import import_stitch_json
from safeview360.calibration.model import CalibrationFile
from safeview360.core.types import CameraId
from safeview360.geometry.ground_projection import GroundProjector
from safeview360.io.image_sequence import ImageSequenceSource

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = Path(tempfile.gettempdir()) / "safeview360_ground_points"

# Ground area covered by the grid (meters, vehicle frame) and grid spacing.
GRID_X_RANGE_M = (-6.0, 6.0)
GRID_Y_RANGE_M = (-8.0, 8.0)
GRID_STEP_M = 1.0
# Distance between samples along a grid line (meters): small, so curved lines look smooth.
GRID_SAMPLE_M = 0.05

# Default labelled points (meters): near the car corners and sides, where two cameras overlap.
DEFAULT_POINTS_M = [(-2.5, 4.0), (2.5, 4.0), (-2.5, -4.0), (2.5, -4.0), (-2.5, 0.5), (2.5, 0.5)]

# Drawing colours (B, G, R) and sizes in pixels.
GRID_COLOUR = (0, 255, 255)
AXIS_COLOUR = (0, 0, 255)  # the lines X = 0 and Y = 0 (through the car centre)
POINT_COLOUR = (255, 0, 255)
LINE_THICKNESS_PX = 1
POINT_RADIUS_PX = 6
FONT_SCALE = 0.6


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Read the command-line options (exactly one of --calibration or --stitch)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", required=True, help="dataset folder, e.g. data/avm_slam/data1")
    parser.add_argument("--config", required=True, help="image sequence config (JSON)")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--calibration", help="our CalibrationFile (JSON)")
    source.add_argument("--stitch", help="AVM-SLAM stitch.json (imported on the fly)")
    parser.add_argument("--index", type=int, default=700, help="frame index to use")
    parser.add_argument("--points", help='ground points in meters, "x,y;x,y" (default: corners)')
    parser.add_argument("--out", default=str(DEFAULT_OUT_DIR), help="image folder, outside repo")
    return parser.parse_args(argv)


def parse_points(text: Optional[str]) -> List[Tuple[float, float]]:
    """Turn "x,y;x,y" into [(x, y), ...] in meters; None gives the default points.

    Why: lets the user mark their own known ground points without editing the code.
    """
    if text is None:
        return list(DEFAULT_POINTS_M)
    points = []
    for part in text.split(";"):
        if not part.strip():
            continue
        values = part.split(",")
        if len(values) != 2:
            raise ValueError(f'Point "{part}" must be "x,y" in meters')
        points.append((float(values[0]), float(values[1])))
    return points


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


def grid_lines() -> List[Tuple[np.ndarray, bool]]:
    """Ground grid lines as (points (N, 2) in meters, is_axis) pairs.

    Lines of constant X and of constant Y, every GRID_STEP_M; is_axis is True for X = 0 and
    Y = 0 so they can be drawn in another colour.
    """
    lines = []
    xs = np.arange(GRID_X_RANGE_M[0], GRID_X_RANGE_M[1] + 1e-9, GRID_STEP_M)
    ys = np.arange(GRID_Y_RANGE_M[0], GRID_Y_RANGE_M[1] + 1e-9, GRID_STEP_M)
    y_samples = np.arange(GRID_Y_RANGE_M[0], GRID_Y_RANGE_M[1] + 1e-9, GRID_SAMPLE_M)
    x_samples = np.arange(GRID_X_RANGE_M[0], GRID_X_RANGE_M[1] + 1e-9, GRID_SAMPLE_M)
    for x in xs:
        lines.append((np.column_stack([np.full_like(y_samples, x), y_samples]), abs(x) < 1e-9))
    for y in ys:
        lines.append((np.column_stack([x_samples, np.full_like(x_samples, y)]), abs(y) < 1e-9))
    return lines


def draw_ground_line(image: np.ndarray, pixels: np.ndarray, colour: Tuple[int, int, int]) -> None:
    """Draw a projected ground line in place; it breaks where points are not seen (NaN).

    Why: a straight ground line becomes a curve in a fisheye image, so it is drawn as many
    short pieces between neighbouring samples.
    """
    for start, end in zip(pixels[:-1], pixels[1:]):
        if np.any(np.isnan(start)) or np.any(np.isnan(end)):
            continue
        p1 = (int(round(start[0])), int(round(start[1])))
        p2 = (int(round(end[0])), int(round(end[1])))
        cv2.line(image, p1, p2, colour, LINE_THICKNESS_PX, cv2.LINE_AA)


def draw_camera(
    image: np.ndarray,
    projector: GroundProjector,
    camera_id: CameraId,
    points_m: List[Tuple[float, float]],
) -> Tuple[np.ndarray, Dict[str, Tuple[float, float]]]:
    """Return a copy of `image` with the grid and labelled points, plus the points it sees.

    Output: (drawn image, {label: (u, v)}) where label is "A", "B", ... in the order of points_m.
    """
    result = image.copy()
    for line_m, is_axis in grid_lines():
        pixels = projector.ground_to_pixels(camera_id, line_m)
        draw_ground_line(result, pixels, AXIS_COLOUR if is_axis else GRID_COLOUR)
    seen = {}
    for number, point in enumerate(points_m):
        label = chr(ord("A") + number % 26)
        pixel = projector.ground_to_pixel(camera_id, point)
        if pixel is None:
            continue
        seen[label] = pixel
        centre = (int(round(pixel[0])), int(round(pixel[1])))
        cv2.circle(result, centre, POINT_RADIUS_PX, POINT_COLOUR, 2, cv2.LINE_AA)
        text = f"{label} ({point[0]:g}, {point[1]:g})"
        text_at = (centre[0] + POINT_RADIUS_PX + 2, centre[1] - POINT_RADIUS_PX)
        cv2.putText(result, text, text_at, cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE, POINT_COLOUR, 2)
    return result, seen


def overview(images: Dict[CameraId, np.ndarray]) -> np.ndarray:
    """2 x 2 picture: front | back on top, left | right below (all resized to the front size)."""
    height, width = images[CameraId.FRONT].shape[:2]

    def fit(camera_id: CameraId) -> np.ndarray:
        return cv2.resize(images[camera_id], (width, height), interpolation=cv2.INTER_AREA)

    top = np.hstack([fit(CameraId.FRONT), fit(CameraId.BACK)])
    bottom = np.hstack([fit(CameraId.LEFT), fit(CameraId.RIGHT)])
    return np.vstack([top, bottom])


def save_image(path: Path, image: np.ndarray) -> None:
    """Write an image as JPEG (works with non-English Windows paths)."""
    ok, encoded = cv2.imencode(".jpg", image)
    if not ok:
        raise OSError(f"Could not encode image for {path}")
    encoded.tofile(str(path))


def main(argv: Optional[List[str]] = None) -> int:
    """Draw grid and points on frame `--index` of every camera and save the images."""
    args = parse_args(argv)
    out_dir = Path(args.out)
    if is_inside_repo(out_dir):
        print(f"Refusing to write images inside the repo: {out_dir}", file=sys.stderr)
        return 1
    out_dir.mkdir(parents=True, exist_ok=True)
    points_m = parse_points(args.points)

    projector = GroundProjector(load_calibration(args))
    source = ImageSequenceSource.from_config_file(args.root, args.config)
    frame_set = source.frame_set_at(args.index)
    drawn = {}
    for camera_id, raw in frame_set.frames.items():
        drawn[camera_id], seen = draw_camera(raw, projector, camera_id, points_m)
        path = out_dir / f"ground_{camera_id.value}_{args.index}.jpg"
        save_image(path, drawn[camera_id])
        listed = ", ".join(f"{label} at ({u:.0f}, {v:.0f})" for label, (u, v) in seen.items())
        print(f"{camera_id.value:<6} sees {listed or 'none of the points'} -> {path}")
    source.close()
    if all(camera_id in drawn for camera_id in CameraId):
        path = out_dir / f"ground_overview_{args.index}.jpg"
        save_image(path, overview(drawn))
        print(f"overview -> {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
