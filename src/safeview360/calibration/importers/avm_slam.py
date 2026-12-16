"""Importer: AVM-SLAM dataset stitch.json -> our CalibrationFile.

The meaning of every number in stitch.json was checked with scripts/investigate_stitch.py
and is written down in docs/DATASET.md (task B2). Short version:
- Lens: OpenCV fisheye model. K = "oriIntrinsics" (9 numbers, row-major), D = "Distortion" (k1..k4).
- "Extrinsics": 12 numbers, a 3x4 [R|t] matrix row-major, CAMERA-FROM-VEHICLE, in meters:
  p_camera = R @ p_vehicle + t. Our file needs the opposite direction (T_vehicle_camera),
  so the importer inverts it.
- Vehicle frame of the dataset = ours: X right, Y forward, Z up, origin on the ground at the
  car centre. So no axis change is needed.
- "Intrinsics" (fx=100), VisualStart/End, skewingH/W and extendRange are not used.
This is the only place in the code that knows the stitch.json format.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from safeview360.calibration.model import (
    LENS_FISHEYE,
    CalibrationError,
    CalibrationFile,
    CameraCalibration,
)
from safeview360.core.config import load_json_config
from safeview360.core.types import CameraId

# camId in stitch.json -> our camera. Confirmed by the maintainer on 2026-12-16 by viewing
# frames (docs/DATASET.md). The "camInfo" text of each entry must agree with this.
CAMERA_OF_CAM_ID: Dict[int, CameraId] = {
    0: CameraId.LEFT,
    1: CameraId.FRONT,
    2: CameraId.RIGHT,
    3: CameraId.BACK,
}

# Keys every camParams entry must have for the importer.
REQUIRED_CAMERA_KEYS = ("camId", "oriIntrinsics", "Distortion", "Extrinsics")

DESCRIPTION = (
    "Imported from AVM-SLAM stitch.json (task B2). Lens: OpenCV fisheye, K = oriIntrinsics, "
    "D = Distortion. Extrinsics inverted from camera-from-vehicle."
)


def t_vehicle_camera_from_extrinsics(values: List[float]) -> np.ndarray:
    """Turn the 12 stitch.json Extrinsics numbers into our 4x4 T_vehicle_camera.

    Input: 12 numbers, a 3x4 [R|t] matrix written row by row, with p_cam = R p_vehicle + t.
    Output: 4x4 matrix T with p_vehicle = T @ p_cam.

    Why invert: solve p_cam = R p_vehicle + t for p_vehicle. R is a rotation, so its inverse
    is its transpose: p_vehicle = R^T p_cam - R^T t. So the new rotation is R^T and the new
    shift (= the camera position in the vehicle frame) is -R^T t.
    """
    matrix = np.asarray(values, dtype=float)
    if matrix.size != 12:
        raise CalibrationError(f"Extrinsics must have 12 numbers, got {matrix.size}")
    matrix = matrix.reshape(3, 4)
    R, t = matrix[:, :3], matrix[:, 3]
    T = np.eye(4)
    T[:3, :3] = R.T
    T[:3, 3] = -R.T @ t
    return T


def camera_from_entry(entry: Dict[str, Any], image_size: Tuple[int, int]) -> CameraCalibration:
    """Build our CameraCalibration from one camParams entry of stitch.json.

    Inputs: entry = one object of "camParams"; image_size = (width, height) from "inputCfg".
    Output: CameraCalibration (checked later by CalibrationFile.validate()).
    """
    K = np.asarray(entry["oriIntrinsics"], dtype=float)
    if K.size != 9:
        raise CalibrationError(f"oriIntrinsics must have 9 numbers, got {K.size}")
    return CameraCalibration(
        lens_model=LENS_FISHEYE,
        K=K.reshape(3, 3),
        D=np.asarray(entry["Distortion"], dtype=float),
        image_size=image_size,
        T_vehicle_camera=t_vehicle_camera_from_extrinsics(entry["Extrinsics"]),
    )


def _check_cam_info(entry: Dict[str, Any], camera: CameraId) -> None:
    """Raise if the entry's "camInfo" text disagrees with our camId mapping.

    Why: if a different stitch.json numbers the cameras another way, a silent mix-up
    (front calibration used for the left camera) would give a wrong bird's-eye view.
    If "camInfo" is missing, the check is skipped on purpose (no error, no message):
    the camId mapping alone is then trusted. The AVM-SLAM file always has camInfo.
    """
    cam_info = entry.get("camInfo")
    if cam_info is not None and str(cam_info).strip().lower() != camera.value:
        raise CalibrationError(
            f'camId {entry["camId"]} is "{camera.value}" in our mapping, '
            f'but stitch.json says camInfo "{cam_info}"'
        )


def import_stitch_dict(data: Dict[str, Any]) -> CalibrationFile:
    """Convert the parsed stitch.json content into a validated CalibrationFile.

    Input: data = the JSON object of stitch.json.
    Output: CalibrationFile with front, back, left and right. Raises CalibrationError
    with a clear message if something is missing or wrong.

    Why a dict version: tests can use a tiny fake stitch.json without files.
    """
    try:
        input_cfg = data["inputCfg"][0]
        image_size = (int(input_cfg["rgbImgW"]), int(input_cfg["rgbImgH"]))
        entries = data["camParams"]
    except (KeyError, IndexError, TypeError) as e:
        raise CalibrationError(
            "stitch.json needs inputCfg[0].rgbImgW / rgbImgH and a camParams list"
        ) from e

    cameras: Dict[CameraId, CameraCalibration] = {}
    for entry in entries:
        missing = [key for key in REQUIRED_CAMERA_KEYS if key not in entry]
        if missing:
            raise CalibrationError(f"stitch.json camera entry is missing {missing}")
        camera = CAMERA_OF_CAM_ID.get(entry["camId"])
        if camera is None:
            raise CalibrationError(f"Unknown camId {entry['camId']} in stitch.json")
        if camera in cameras:
            raise CalibrationError(f"camId {entry['camId']} appears twice in stitch.json")
        _check_cam_info(entry, camera)
        cameras[camera] = camera_from_entry(entry, image_size)

    calibration = CalibrationFile(cameras=cameras, description=DESCRIPTION)
    calibration.validate()
    return calibration


def import_stitch_json(path: str | Path) -> CalibrationFile:
    """Read an AVM-SLAM stitch.json file and return our CalibrationFile.

    Input: path to stitch.json. Output: validated CalibrationFile; save it with .save().
    """
    return import_stitch_dict(load_json_config(path))
