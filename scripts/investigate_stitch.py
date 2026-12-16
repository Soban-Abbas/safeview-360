"""Investigate AVM-SLAM stitch.json before writing its importer (task B2, stage 1).

Prints evidence for each open question in docs/DATASET.md:
  a) distortion model, b) Extrinsics direction and units, c) vehicle frame origin,
  d) meaning of Intrinsics, VisualStart/End, skewingH/W, e) comparison with a reference BEV image.
Images (undistorted frames, our own bird's-eye views) go to a temporary folder OUTSIDE the
repo, because dataset images must never be committed. Needs the real dataset, so it is a
script and not a unit test.

Usage (from the repo root):
    python scripts/investigate_stitch.py --stitch data/avm_slam/stitch.json \
        --param data/avm_slam/param.yaml --root data/avm_slam/data1
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = Path(tempfile.gettempdir()) / "safeview360_stitch_check"

# The two possible meanings of the 12 Extrinsics numbers (a 3x4 [R|t], row-major).
CAMERA_FROM_VEHICLE = "camera_from_vehicle"  # p_camera = R @ p_vehicle + t
VEHICLE_FROM_CAMERA = "vehicle_from_camera"  # p_vehicle = R @ p_camera + t
READINGS = (CAMERA_FROM_VEHICLE, VEHICLE_FROM_CAMERA)

# Where each camera must be in OUR vehicle frame (X right, Y forward, Z up):
# (axis index, required sign). Example: front camera must have Y > 0.
EXPECTED_SIDE = {"left": (0, -1), "right": (0, 1), "front": (1, 1), "back": (1, -1)}

# A rotation matrix is accepted when |R R^T - I| and |det(R) - 1| are below this.
ROTATION_TOLERANCE = 1e-3

MM_PER_M = 1000.0


def parse_args() -> argparse.Namespace:
    """Read the command-line options."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stitch", required=True, help="path to stitch.json")
    parser.add_argument("--param", required=True, help="path to param.yaml")
    parser.add_argument("--root", help="dataset folder (data1) for the image checks; optional")
    parser.add_argument("--index", type=int, default=700, help="frame index used for images")
    parser.add_argument("--out", default=str(DEFAULT_OUT_DIR), help="image folder, outside repo")
    return parser.parse_args()


def is_inside_repo(path: Path) -> bool:
    """Return True if `path` is inside this git repo (images must never land there)."""
    try:
        path.resolve().relative_to(REPO_ROOT)
        return True
    except ValueError:
        return False


def read_param_yaml(path: Path) -> Dict[str, float]:
    """Read the simple `key: number  # comment` lines of param.yaml into a dict.

    Why by hand: param.yaml has only flat number lines, and we decided not to add a YAML
    dependency (docs/DECISIONS.md, 2026-12-16).
    """
    values: Dict[str, float] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        text = line.split("#", 1)[0].strip()
        if ":" not in text:
            continue
        key, value = text.split(":", 1)
        try:
            values[key.strip()] = float(value)
        except ValueError:
            continue
    return values


def split_extrinsics(values: List[float]) -> Tuple[np.ndarray, np.ndarray]:
    """Turn the 12 Extrinsics numbers into R (3x3) and t (3,), reading them row-major."""
    matrix = np.asarray(values, dtype=float).reshape(3, 4)
    return matrix[:, :3], matrix[:, 3]


def camera_pose(R: np.ndarray, t: np.ndarray, reading: str) -> Tuple[np.ndarray, np.ndarray]:
    """Camera position and viewing direction in the vehicle frame, for one reading.

    - camera_from_vehicle: p_cam = R p_veh + t. The camera centre (p_cam = 0) is at
      p_veh = -R^T t. The viewing axis (camera z) in the vehicle frame is R^T (0,0,1) = row 3 of R.
    - vehicle_from_camera: p_veh = R p_cam + t. The camera centre is t, viewing axis = column 3.
    """
    if reading == CAMERA_FROM_VEHICLE:
        return -R.T @ t, R[2, :]
    return t, R[:, 2]


def rotation_errors(R: np.ndarray) -> Tuple[float, float]:
    """Return (max |R R^T - I|, det(R)). A valid rotation has 0 and +1."""
    return float(np.abs(R @ R.T - np.eye(3)).max()), float(np.linalg.det(R))


def on_expected_side(cam_info: str, position: np.ndarray) -> bool:
    """True if the camera lies on its own side of the car and above the ground."""
    axis, sign = EXPECTED_SIDE[cam_info]
    return bool(position[axis] * sign > 0 and position[2] > 0)


def question_b(stitch: dict) -> Tuple[str, Dict[str, np.ndarray]]:
    """Print evidence for the Extrinsics direction; return the passing reading and positions."""
    print("\n=== b) Extrinsics: direction, units, rotation ===")
    passing = None
    positions_of: Dict[str, Dict[str, np.ndarray]] = {}
    for reading in READINGS:
        print(f"\nReading {reading}:")
        all_ok = True
        positions_of[reading] = {}
        for cam in stitch["camParams"]:
            R, t = split_extrinsics(cam["Extrinsics"])
            pos, view = camera_pose(R, t, reading)
            ok = on_expected_side(cam["camInfo"], pos)
            all_ok = all_ok and ok
            print(
                f"  camId {cam['camId']} {cam['camInfo']:<5} position (X,Y,Z) m = "
                f"{np.round(pos, 3)}  looks along {np.round(view, 2)}  "
                f"{'OK' if ok else 'WRONG SIDE or below ground'}"
            )
            positions_of[reading][cam["camInfo"]] = pos
        print(f"  -> all four on the correct side: {all_ok}")
        if all_ok:
            passing = reading
    print("\nRotation check (max |R R^T - I|, det R):")
    for cam in stitch["camParams"]:
        orth, det = rotation_errors(split_extrinsics(cam["Extrinsics"])[0])
        valid = orth < ROTATION_TOLERANCE and abs(det - 1) < ROTATION_TOLERANCE
        print(f"  {cam['camInfo']:<5} {orth:.2e}  det {det:.6f}  valid: {valid}")
    print("\nOpenCV axes (camera_from_vehicle): image-down (camera y) in vehicle frame")
    for cam in stitch["camParams"]:
        R, _ = split_extrinsics(cam["Extrinsics"])
        down = R[1, :]  # camera y axis written in the vehicle frame
        print(f"  {cam['camInfo']:<5} {np.round(down, 2)}  points down (Z < 0): {down[2] < 0}")
    print("Units: positions are meters if t is meters; compare them with the car size below.")
    return passing, positions_of.get(passing, {})


def main() -> int:
    """Run every check and print the evidence."""
    args = parse_args()
    stitch = json.loads(Path(args.stitch).read_text(encoding="utf-8"))
    passing, positions = question_b(stitch)
    print(f"\nReading that passes: {passing}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
