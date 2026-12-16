"""GroundProjector: pixel in a RAW camera image <-> point on the ground in meters (vehicle frame).

Uses only a CalibrationFile (lens + camera pose), so it works for any car and any cameras.
The ground is the flat plane Z = 0 of the vehicle frame (X right, Y forward, Z up, origin on
the ground at the car centre). Used to put detections on the ground (module D) and to draw
ground things (guide lines, zones) into camera images.

A point that cannot be answered honestly (pixel above the horizon, ground point behind the
camera or outside its image) gives None / NaN, never a made-up number.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from safeview360.calibration.model import CalibrationFile, CameraCalibration
from safeview360.core.types import CameraId
from safeview360.geometry.lens import pixels_to_rays, project_rays

# Height of the ground plane in the vehicle frame (meters). Our frame puts the origin on it.
GROUND_Z_M = 0.0

# A ray must point down by more than this (Z part of the unit ray in the vehicle frame) to
# hit the ground. It only rejects rays at or above the horizon, with a tiny margin for
# rounding. It does NOT limit the distance: a ray just below the horizon still hits the
# ground very far away (for example about 1000 km for a camera 1 m high). Callers that care
# (zones, detections) must apply their own maximum distance.
MIN_RAY_DOWN = 1e-6

# Pixel (u, v) is inside the image if -0.5 <= u <= width - 0.5 (same for v and height).
# Why: OpenCV puts pixel centres at whole numbers, so the outer pixel edges are half a pixel out.
PIXEL_EDGE = 0.5


class GroundProjector:
    """Convert between raw-image pixels and ground points (meters) for every camera.

    Build it once from a CalibrationFile; it does not change afterwards.
    All methods take a CameraId (FRONT, BACK, LEFT, RIGHT).
    """

    def __init__(self, calibration: CalibrationFile) -> None:
        """Store the calibration and check that every camera is above the ground.

        Why the check: a camera at or below the ground plane cannot look down at it; that
        means a broken calibration, and every answer would be wrong.
        """
        self._cameras = dict(calibration.cameras)
        for camera_id, camera in self._cameras.items():
            height = float(np.asarray(camera.T_vehicle_camera, dtype=np.float64)[2, 3])
            if height <= GROUND_Z_M:
                raise ValueError(
                    f'Camera "{_name(camera_id)}" is not above the ground '
                    f"(height {height} m); check T_vehicle_camera"
                )

    def pixels_to_ground(self, camera_id: CameraId, pixels: np.ndarray) -> np.ndarray:
        """Turn raw-image pixels of one camera into ground points.

        Inputs: camera_id; pixels = (N, 2) array of (u, v) = (column, row), or one pixel.
        Output: (N, 2) array of ground points (x_m, y_m) in the vehicle frame. A row is NaN
        if the pixel is outside the image, the lens cannot explain it, or its ray does not
        go down to the ground (above the horizon).

        How: pixel -> viewing ray (lens), turn the ray into the vehicle frame (pose), then
        walk along it from the camera until Z = 0.
        """
        camera = self._camera(camera_id)
        pixels = np.asarray(pixels, dtype=np.float64).reshape(-1, 2)
        rays_camera = pixels_to_rays(camera, pixels)
        rotation, position = _pose(camera)
        rays = rays_camera @ rotation.T  # same rays, written in the vehicle frame
        # Ray: position + s * ray. It meets Z = 0 at s = (0 - z_camera) / z_ray (s > 0 needed).
        going_down = rays[:, 2] < -MIN_RAY_DOWN  # False for NaN rays too
        steps = np.full(len(pixels), np.nan)
        steps[going_down] = (GROUND_Z_M - position[2]) / rays[going_down, 2]
        ground = position[:2] + steps[:, None] * rays[:, :2]
        ground[~_inside_image(camera, pixels)] = np.nan
        return ground

    def ground_to_pixels(
        self,
        camera_id: CameraId,
        points_m: np.ndarray,
        allow_outside_image: bool = False,
    ) -> np.ndarray:
        """Turn ground points (meters) into raw-image pixels of one camera.

        Inputs: camera_id; points_m = (N, 2) array of (x_m, y_m) on the ground, or one point;
        allow_outside_image = keep pixels that fall outside the image (default: NaN).
        Output: (N, 2) array of pixels (u, v). A row is NaN if the camera cannot see the
        point (behind the camera / beyond the lens limit) or, by default, if the pixel is
        outside the image.

        Why allow_outside_image: drawing a guide line that leaves the picture needs the
        outside end point too; detection code wants only points the camera really sees.
        """
        camera = self._camera(camera_id)
        points = np.asarray(points_m, dtype=np.float64).reshape(-1, 2)
        ground = np.hstack([points, np.full((len(points), 1), GROUND_Z_M)])
        rotation, position = _pose(camera)
        # Inverse of p_vehicle = R p_camera + t is p_camera = R^T (p_vehicle - t).
        points_camera = (ground - position) @ rotation
        pixels = project_rays(camera, points_camera)
        if not allow_outside_image:
            pixels[~_inside_image(camera, pixels)] = np.nan
        return pixels

    def pixel_to_ground(
        self, camera_id: CameraId, xy: Tuple[float, float]
    ) -> Optional[Tuple[float, float]]:
        """One pixel (u, v) -> one ground point (x_m, y_m), or None if there is no answer.

        Why a single-point version: a detection box gives one foot point; None is easier to
        check than NaN. See pixels_to_ground for when the answer is None.
        """
        return _first_or_none(self.pixels_to_ground(camera_id, xy))

    def ground_to_pixel(
        self,
        camera_id: CameraId,
        xy_m: Tuple[float, float],
        allow_outside_image: bool = False,
    ) -> Optional[Tuple[float, float]]:
        """One ground point (x_m, y_m) -> one pixel (u, v), or None if the camera cannot see it.

        See ground_to_pixels for when the answer is None.
        """
        return _first_or_none(self.ground_to_pixels(camera_id, xy_m, allow_outside_image))

    def _camera(self, camera_id: CameraId) -> CameraCalibration:
        """Calibration of one camera, with a clear error if it is not in the file."""
        if camera_id not in self._cameras:
            known = sorted(_name(c) for c in self._cameras)
            raise KeyError(f'No calibration for camera "{_name(camera_id)}"; have {known}')
        return self._cameras[camera_id]


def _pose(camera: CameraCalibration) -> Tuple[np.ndarray, np.ndarray]:
    """Rotation R (3x3) and position t (3,) of the camera from T_vehicle_camera."""
    T = np.asarray(camera.T_vehicle_camera, dtype=np.float64)
    return T[:3, :3], T[:3, 3]


def _inside_image(camera: CameraCalibration, pixels: np.ndarray) -> np.ndarray:
    """True for each pixel (u, v) that lies on the image (NaN pixels give False)."""
    width, height = camera.image_size
    u, v = pixels[:, 0], pixels[:, 1]
    return (
        (u >= -PIXEL_EDGE)
        & (u <= width - PIXEL_EDGE)
        & (v >= -PIXEL_EDGE)
        & (v <= height - PIXEL_EDGE)
    )


def _first_or_none(values: np.ndarray) -> Optional[Tuple[float, float]]:
    """First row as a (float, float) tuple, or None if it contains NaN."""
    row = values[0]
    if np.any(np.isnan(row)):
        return None
    return float(row[0]), float(row[1])


def _name(camera_id: object) -> str:
    """Readable camera name for error messages ("front" instead of "CameraId.FRONT")."""
    return str(getattr(camera_id, "value", camera_id))
