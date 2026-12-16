"""Image checks for scripts/investigate_stitch.py (task B2, stage 1): questions a) and e).

a) Saves one real frame per camera undistorted with several possible readings of the lens
   numbers, so a human can see which one makes straight lines straight.
e) Builds our own bird's-eye view (BEV) from the four raw frames for each reading of the
   Extrinsics and of the lens model, and compares it with the dataset's reference BEV image.
All images go to a folder OUTSIDE the repo. Used only by investigate_stitch.py.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

# A ground point is used only if its ray is less than this angle from the optical axis.
# The lenses see about 180 degrees or a bit more; past this the image is the car body or sky.
MAX_RAY_ANGLE_RAD = np.deg2rad(95.0)

# Work at half the reference BEV resolution: enough to compare, light for a 4 GB laptop.
BEV_SCALE = 0.5

# Blur size (pixels) removed before comparing images, so lighting differences do not count,
# only lines and edges do (a simple "high-pass" filter).
HIGH_PASS_BLUR_PX = 31

# A pixel of the reference BEV darker than this (0..255) is the black car box.
CAR_BOX_DARK_LEVEL = 15

# Frames this far apart (10 s at 10 fps) show a different place: the baseline score.
BASELINE_FRAME_OFFSET = 100


def read_image(path: Path) -> np.ndarray:
    """Read an image file (works with non-English Windows paths)."""
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)


def save_image(path: Path, image: np.ndarray) -> None:
    """Write an image as JPEG (works with non-English Windows paths)."""
    ok, encoded = cv2.imencode(".jpg", image)
    if ok:
        encoded.tofile(str(path))


def matrix_3x3(values: List[float]) -> np.ndarray:
    """Turn 9 numbers (row-major) into a 3x3 matrix."""
    return np.asarray(values, dtype=float).reshape(3, 3)


def frame_names(root: Path) -> List[str]:
    """Sorted frame file names of the reference BEV folder (same names in Camera0..3)."""
    return sorted(p.name for p in (root / "BEV" / "Data" / "Image").glob("*.jpg"))


def camera_image(root: Path, cam_id: int, name: str) -> np.ndarray:
    """Raw frame of camera `camId` (folder CameraN, confirmed in docs/DATASET.md)."""
    return read_image(root / f"Camera{cam_id}" / "Data" / "Image" / name)


def undistort_variants(image: np.ndarray, cam: dict) -> Dict[str, np.ndarray]:
    """Undistort one frame with every reading of the lens numbers we can think of.

    Readings:
    - fisheye_Kori_newKfx100: OpenCV fisheye, lens K = oriIntrinsics, output K = Intrinsics.
    - fisheye_Kori_newKfx200: same lens, output zoomed in 2x (centre seen larger).
    - fisheye_Kfx100: OpenCV fisheye but the lens K = Intrinsics (fx=100).
    - pinhole_radtan_Kori: normal OpenCV model, D read as k1, k2, p1, p2.
    - pinhole_radial_Kori: normal OpenCV model, D read as k1, k2, k3 (k4 dropped).
    """
    height, width = image.shape[:2]
    size = (width, height)
    k_ori = matrix_3x3(cam["oriIntrinsics"])
    k_new = matrix_3x3(cam["Intrinsics"])
    k_zoom = k_new.copy()
    k_zoom[0, 0] = k_zoom[1, 1] = 2 * k_new[0, 0]
    d = np.asarray(cam["Distortion"], dtype=float)
    eye = np.eye(3)

    def fisheye(k_lens: np.ndarray, k_out: np.ndarray) -> np.ndarray:
        map1, map2 = cv2.fisheye.initUndistortRectifyMap(k_lens, d, eye, k_out, size, cv2.CV_16SC2)
        return cv2.remap(image, map1, map2, cv2.INTER_LINEAR)

    radial = np.array([d[0], d[1], 0.0, 0.0, d[2]])
    return {
        "raw": image,
        "fisheye_Kori_newKfx100": fisheye(k_ori, k_new),
        "fisheye_Kori_newKfx200": fisheye(k_ori, k_zoom),
        "fisheye_Kfx100": fisheye(k_new, k_new),
        "pinhole_radtan_Kori": cv2.undistort(image, k_ori, d, None, k_new),
        "pinhole_radial_Kori": cv2.undistort(image, k_ori, radial, None, k_new),
    }


def project_fisheye(p_cam: np.ndarray, K: np.ndarray, D: np.ndarray) -> Tuple[np.ndarray, ...]:
    """Project camera-frame points (N,3) with the OpenCV fisheye model.

    The model: theta = angle between the ray and the optical axis; the distorted angle
    theta_d = theta (1 + k1 theta^2 + k2 theta^4 + k3 theta^6 + k4 theta^8); the pixel lies
    at distance f * theta_d from the image centre, in the direction of the ray.
    Returns (u, v, theta). theta is used to drop rays outside the lens.
    """
    x, y, z = p_cam[:, 0], p_cam[:, 1], p_cam[:, 2]
    r = np.maximum(np.hypot(x, y), 1e-12)
    theta = np.arctan2(r, z)
    t2 = theta * theta
    theta_d = theta * (1 + D[0] * t2 + D[1] * t2**2 + D[2] * t2**3 + D[3] * t2**4)
    u = K[0, 0] * theta_d * x / r + K[0, 2]
    v = K[1, 1] * theta_d * y / r + K[1, 2]
    return u, v, theta


def project_pinhole(p_cam: np.ndarray, K: np.ndarray, D: np.ndarray) -> Tuple[np.ndarray, ...]:
    """Project camera-frame points (N,3) with the normal OpenCV model, D = k1, k2, p1, p2.

    Returns (u, v, theta) like project_fisheye. Points behind the camera get theta >= 90 deg.
    """
    x, y, z = p_cam[:, 0], p_cam[:, 1], p_cam[:, 2]
    z_safe = np.where(z > 1e-6, z, 1e-6)
    a, b = x / z_safe, y / z_safe
    r2 = a * a + b * b
    radial = 1 + D[0] * r2 + D[1] * r2 * r2
    xd = a * radial + 2 * D[2] * a * b + D[3] * (r2 + 2 * a * a)
    yd = b * radial + D[2] * (r2 + 2 * b * b) + 2 * D[3] * a * b
    theta = np.arctan2(np.hypot(x, y), z)
    theta = np.where(z > 1e-6, theta, np.pi)
    return K[0, 0] * xd + K[0, 2], K[1, 1] * yd + K[1, 2], theta


def bev_ground_points(param: Dict[str, float], scale: float) -> Tuple[np.ndarray, np.ndarray]:
    """Ground position (X, Y in meters, our vehicle frame) of every pixel of the BEV image.

    The reference BEV is a virtual camera looking straight down from height h (param.yaml),
    so one meter on the ground is fx / h pixels. We ASSUME the picture is "forward up,
    right is right": u = cx + X * px_per_m, v = cy - Y * px_per_m. A good match score
    with the reference image confirms this assumption.
    """
    px_per_m = param["BevCam.fx"] / (param["BevCam.CamHeight"] / 1000.0) * scale
    width = int(round(param["BevCam.ImgWidth"] * scale))
    height = int(round(param["BevCam.ImgHeight"] * scale))
    cx = (param["BevCam.cx"] + 0.5) * scale - 0.5
    cy = (param["BevCam.cy"] + 0.5) * scale - 0.5
    u, v = np.meshgrid(np.arange(width), np.arange(height))
    return (u - cx) / px_per_m, (cy - v) / px_per_m


def camera_from_vehicle(cam: dict, reading: str) -> Tuple[np.ndarray, np.ndarray]:
    """(R, t) with p_camera = R @ p_vehicle + t, for one reading of the 12 Extrinsics.

    If the numbers are vehicle_from_camera instead, we invert them: R' = R^T, t' = -R^T t.
    """
    matrix = np.asarray(cam["Extrinsics"], dtype=float).reshape(3, 4)
    R, t = matrix[:, :3], matrix[:, 3]
    if reading == "camera_from_vehicle":
        return R, t
    return R.T, -R.T @ t


def build_bev(
    images: Dict[int, np.ndarray], stitch: dict, reading: str, lens: str, ground: tuple
) -> np.ndarray:
    """Build a simple BEV image by projecting every ground pixel into the raw frames.

    For each BEV pixel, the camera whose ray is closest to its optical axis is used
    (sharpest part of a fisheye). No blending: this is only a check, not module C.
    """
    X, Y = ground
    points = np.stack([X.ravel(), Y.ravel(), np.zeros(X.size)], axis=1)
    best_theta = np.full(X.size, np.inf)
    result = np.zeros((X.size, 3), dtype=np.uint8)
    for cam in stitch["camParams"]:
        R, t = camera_from_vehicle(cam, reading)
        p_cam = points @ R.T + t
        K = matrix_3x3(cam["oriIntrinsics"])
        D = np.asarray(cam["Distortion"], dtype=float)
        project = project_fisheye if lens == "fisheye" else project_pinhole
        u, v, theta = project(p_cam, K, D)
        image = images[cam["camId"]]
        h, w = image.shape[:2]
        inside = (theta < MAX_RAY_ANGLE_RAD) & (u >= 0) & (u < w - 1) & (v >= 0) & (v < h - 1)
        use = inside & (theta < best_theta)
        map_u = u.reshape(X.shape).astype(np.float32)
        map_v = v.reshape(X.shape).astype(np.float32)
        warped = cv2.remap(image, map_u, map_v, cv2.INTER_LINEAR).reshape(-1, 3)
        result[use] = warped[use]
        best_theta[use] = theta[use]
    return result.reshape(X.shape + (3,))


def high_pass(image: np.ndarray) -> np.ndarray:
    """Grey image minus its blurred self: keeps lines and edges, drops lighting."""
    grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    k = HIGH_PASS_BLUR_PX
    return grey - cv2.GaussianBlur(grey, (k, k), 0)


def match_score(ours: np.ndarray, reference: np.ndarray, mask: np.ndarray) -> float:
    """Normalized correlation (-1..1) of the high-passed images inside `mask`.

    1 = same lines in the same places, about 0 = unrelated pictures.
    """
    a = high_pass(ours)[mask]
    b = high_pass(reference)[mask]
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-9))


def car_box_size(reference: np.ndarray) -> Tuple[int, int]:
    """Width and height in pixels of the black car box in the middle of the reference BEV."""
    dark = (cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY) < CAR_BOX_DARK_LEVEL).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(dark)
    centre_label = labels[labels.shape[0] // 2, labels.shape[1] // 2]
    if centre_label == 0:
        return 0, 0
    return int(stats[centre_label, cv2.CC_STAT_WIDTH]), int(stats[centre_label, cv2.CC_STAT_HEIGHT])


def question_a(stitch: dict, root: Path, name: str, out: Path) -> None:
    """Save every undistort reading of frame `name` for each camera, for checking by eye."""
    print("\n=== a) Distortion model (look at the saved images) ===")
    for cam in stitch["camParams"]:
        image = camera_image(root, cam["camId"], name)
        for variant, result in undistort_variants(image, cam).items():
            save_image(out / f"a_{cam['camInfo']}_{variant}.jpg", result)
    k_ori = matrix_3x3(stitch["camParams"][0]["oriIntrinsics"])
    d = stitch["camParams"][0]["Distortion"]
    theta = np.pi / 2
    t2 = theta * theta
    theta_d = theta * (1 + d[0] * t2 + d[1] * t2**2 + d[2] * t2**3 + d[3] * t2**4)
    print(
        f"Fisheye model: a ray at 90 deg from the axis lands {k_ori[0, 0] * theta_d:.0f} px from"
        " the image centre (image half size 640 x 480), so the lens sees about 180 deg."
    )
    print(f"Saved a_<camera>_<reading>.jpg files in {out}")


def question_e(stitch: dict, param: Dict[str, float], root: Path, index: int, out: Path) -> dict:
    """Build our BEV for each reading, compare with the reference BEV, return the scores."""
    print("\n=== e) Our BEV compared with the reference BEV image ===")
    names = frame_names(root)
    name = names[index]
    reference_full = read_image(root / "BEV" / "Data" / "Image" / name)
    box_w, box_h = car_box_size(reference_full)
    px_per_m = param["BevCam.fx"] / (param["BevCam.CamHeight"] / 1000.0)
    print(
        f"Black car box in the reference BEV: {box_w} x {box_h} px = "
        f"{box_w / px_per_m:.3f} x {box_h / px_per_m:.3f} m (half: "
        f"{box_w / px_per_m / 2:.3f} x {box_h / px_per_m / 2:.3f} m; compare with VisualStart)"
    )

    ground = bev_ground_points(param, BEV_SCALE)
    size = (ground[0].shape[1], ground[0].shape[0])
    reference = cv2.resize(reference_full, size, interpolation=cv2.INTER_AREA)
    other_name = names[(index + BASELINE_FRAME_OFFSET) % len(names)]
    other_reference = cv2.resize(read_image(root / "BEV" / "Data" / "Image" / other_name), size)
    save_image(out / "e_reference_bev.jpg", reference)
    images = {cam["camId"]: camera_image(root, cam["camId"], name) for cam in stitch["camParams"]}
    not_car = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY) >= CAR_BOX_DARK_LEVEL

    scores = {}
    for reading in ("camera_from_vehicle", "vehicle_from_camera"):
        for lens in ("fisheye", "pinhole_radtan"):
            ours = build_bev(images, stitch, reading, lens, ground)
            mask = not_car & (ours.sum(axis=2) > 0)
            label = f"{reading}+{lens}"
            if mask.sum() < 1000:
                scores[label] = float("nan")
            else:
                scores[label] = match_score(ours, reference, mask)
            coverage = 100.0 * mask.mean()
            print(f"  {label:<36} score {scores[label]:+.3f}  (ground covered {coverage:.0f}%)")
            save_image(out / f"e_bev_{reading}_{lens}.jpg", ours)
            blend = cv2.addWeighted(ours, 0.5, reference, 0.5, 0)
            save_image(out / f"e_overlay_{reading}_{lens}.jpg", blend)
            if reading == "camera_from_vehicle" and lens == "fisheye":
                baseline = match_score(ours, other_reference, mask)
                scores["baseline_other_frame"] = baseline
    print(
        f"  baseline: camera_from_vehicle+fisheye vs the reference BEV {BASELINE_FRAME_OFFSET}"
        f" frames later: score {scores['baseline_other_frame']:+.3f} (what 'no match' looks like)"
    )
    print(f"Saved e_*.jpg files in {out}")
    return scores
