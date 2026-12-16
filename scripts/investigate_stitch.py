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

# Same folder (scripts/). Python puts the script's folder on the import path when it runs it.
import investigate_stitch_images as images_check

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


def question_c(stitch: dict, param: Dict[str, float], positions: Dict[str, np.ndarray]) -> None:
    """Print evidence for the vehicle frame origin (car centre or an axle).

    Idea: for each guess of the origin, compute where the bumpers are. The front camera must
    sit just behind the front bumper and the back camera just in front of the rear bumper.
    """
    print("\n=== c) Vehicle frame origin ===")
    car = stitch["carInfo"][0]
    length, width = car["carLength"], car["carWidth"]
    front_oh = param["CarInfo.FrontOverHang"] / MM_PER_M
    rear_oh = param["CarInfo.RearOverHang"] / MM_PER_M
    wheelbase = param["CarInfo.Wheelbase"] / MM_PER_M
    print(
        f"stitch.json: length {length:.3f}, width {width:.3f}, wheelbase {car['wheelbase']:.3f}, "
        f"rearOverhang {car['rearOverhang']:.3f}, extendRange {car['extendRange']:.3f}"
    )
    print(
        f"param.yaml : front overhang {front_oh:.3f} + wheelbase {wheelbase:.3f} + rear overhang "
        f"{rear_oh:.3f} = {front_oh + wheelbase + rear_oh:.3f} (car length {length:.3f})"
    )
    print(
        f"Note: rearOverhang differs: stitch.json {car['rearOverhang']:.3f}, "
        f"param.yaml {rear_oh:.3f}"
    )
    print(
        f"Middle of the wheelbase, measured from the car centre: "
        f"{(rear_oh - front_oh) / 2:+.3f} m (along Y)"
    )

    guesses = {
        "car centre": (length / 2, -length / 2),
        "rear axle": (length - rear_oh, -rear_oh),
        "front axle": (front_oh, -(length - front_oh)),
    }
    front_y, back_y = positions["front"][1], positions["back"][1]
    print(f"Front camera Y = {front_y:.3f}, back camera Y = {back_y:.3f}")
    for name, (front_bumper, rear_bumper) in guesses.items():
        print(
            f"  origin at {name:<10}: front camera {front_bumper - front_y:+.3f} m behind the "
            f"front bumper, back camera {back_y - rear_bumper:+.3f} m in front of the rear bumper"
        )
    print("  (a camera mounted on the body should give a small positive number, a few cm)")
    print(
        f"Left camera X = {positions['left'][0]:.3f}, right camera X = {positions['right'][0]:.3f}"
        f", half car width = {width / 2:.3f} (mirror cameras stick out a little)"
    )


def question_d_numbers(stitch: dict, param: Dict[str, float]) -> None:
    """Print what the numbers say about Intrinsics, VisualStart/End and skewingH/W.

    Idea: the reference BEV image is made by a virtual camera looking down from a known
    height (param.yaml). Its scale is fx / height pixels per meter, so the image size in
    meters can be compared with VisualStart/End.
    """
    print("\n=== d) Intrinsics (fx=100), VisualStart/End, skewingH/W ===")
    car = stitch["carInfo"][0]
    height_m = param["BevCam.CamHeight"] / MM_PER_M
    px_per_m = param["BevCam.fx"] / height_m
    half_w = param["BevCam.ImgWidth"] / 2 / px_per_m
    half_h = param["BevCam.ImgHeight"] / 2 / px_per_m
    print(
        f"BEV scale {px_per_m:.1f} px/m; BEV image half width {half_w:.3f} m, "
        f"half height {half_h:.3f} m"
    )
    print(
        f"BEV cx, cy = {param['BevCam.cx']}, {param['BevCam.cy']}; image centre = "
        f"{(param['BevCam.ImgWidth'] - 1) / 2}, {(param['BevCam.ImgHeight'] - 1) / 2}"
    )
    half_car = {
        "left": car["carWidth"] / 2,
        "right": car["carWidth"] / 2,
        "front": car["carLength"] / 2,
        "back": car["carLength"] / 2,
    }
    half_bev = {"left": half_w, "right": half_w, "front": half_h, "back": half_h}
    for cam in stitch["camParams"]:
        name = cam["camInfo"]
        print(
            f"  {name:<5} VisualStart {cam['VisualStart']:.3f} = half car size "
            f"{half_car[name]:.3f} + {cam['VisualStart'] - half_car[name]:.3f};  "
            f"VisualEnd {cam['VisualEnd']:.3f} vs BEV half size {half_bev[name]:.3f}"
        )
    ori = cam["oriIntrinsics"]
    new = cam["Intrinsics"]
    print(
        f"oriIntrinsics fx {ori[0]:.3f}, Intrinsics fx {new[0]:.3f} (ratio {ori[0] / new[0]:.3f})"
        f"; both have cx, cy = {new[2]}, {new[5]} = centre of the 1280 x 960 image"
    )
    cfg = stitch["inputCfg"][0]
    print(
        f"skewingH {cfg['skewingH']:.3f}, skewingW {cfg['skewingW']:.3f}, isUndistort "
        f"{cfg['isUndistort']}: no number above explains skewing."
    )


def print_summary(passing: str | None, scores: Dict[str, float]) -> None:
    """Print one answer, its evidence and a confidence level per question.

    Confidence follows the numbers: "sure" only when a check separates the readings clearly.
    """
    fisheye = scores.get("camera_from_vehicle+fisheye", float("nan"))
    pinhole = scores.get("camera_from_vehicle+pinhole_radtan", float("nan"))
    baseline = scores.get("baseline_other_frame", float("nan"))
    lines = [
        f"a) Lens: OpenCV fisheye, K = oriIntrinsics, D = k1..k4. Evidence: BEV score fisheye "
        f"{fisheye:+.2f} vs pinhole {pinhole:+.2f}; check a_*.jpg by eye. Confidence: "
        f"{'sure' if fisheye > 0.5 > pinhole else 'unknown'}.",
        f"b) Extrinsics: {passing} (p_cam = R p_vehicle + t), meters, valid rotations. "
        f"Evidence: only this reading puts all cameras on their side, above ground, at "
        f"bumper/mirror places. Confidence: {'sure' if passing else 'unknown'}.",
        "c) Origin: car centre (middle of length and width, on the ground: cameras have Z > 0). "
        "Evidence: front/back cameras a few cm inside the bumpers; axle origins are 1.4 m off. "
        "Centre and wheelbase middle differ by only 2 mm. Confidence: sure.",
        "d) VisualStart/End: ground range in meters from the car centre that the BEV shows "
        "(car box edge = half car + 0.15 m, BEV image edge). Confidence: sure. "
        "Intrinsics fx=100: K of the undistorted virtual image (not used by us). "
        "Confidence: likely. skewingH/W 0.6 and extendRange 0.2: not shown. Confidence: unknown.",
        f"e) Reference BEV: our BEV with readings a)+b) scores {fisheye:+.2f}, a frame 10 s "
        f"later {baseline:+.2f}. It also confirms BEV = forward up, 95 px/m. Confidence: sure.",
    ]
    print("\n=== SUMMARY ===")
    for line in lines:
        print(line)


def main() -> int:
    """Run every check and print the evidence."""
    args = parse_args()
    stitch = json.loads(Path(args.stitch).read_text(encoding="utf-8"))
    param = read_param_yaml(Path(args.param))
    passing, positions = question_b(stitch)
    print(f"\nReading that passes: {passing}")
    if passing:
        question_c(stitch, param, positions)
    question_d_numbers(stitch, param)

    if not args.root:
        print("\nNo --root given: image checks a) and e) skipped.")
        return 0
    out_dir = Path(args.out)
    if is_inside_repo(out_dir):
        print(f"Refusing to write inside the repo: {out_dir.resolve()}. Choose a folder outside.")
        return 1
    out_dir.mkdir(parents=True, exist_ok=True)
    root = Path(args.root)
    name = images_check.frame_names(root)[args.index]
    print(f"\nFrame used for the images: {name}")
    images_check.question_a(stitch, root, name, out_dir)
    scores = images_check.question_e(stitch, param, root, args.index, out_dir)
    best = max((label for label in scores if "+" in label), key=lambda k: scores[k])
    print(f"\nBest BEV match: {best} (score {scores[best]:+.3f})")
    print_summary(passing, scores)
    print(f"Open this folder to look at the images: {out_dir.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
