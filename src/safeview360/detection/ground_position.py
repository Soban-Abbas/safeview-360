"""Put detections on the ground: box -> contact pixel -> meters in the vehicle frame (task D2).

A detection box from the RAW camera frame says where an object is in the image. Its
bottom-centre is where the object touches the ground (feet of a person, wheels of a car). The
GroundProjector (B4) turns that pixel into a ground point (X right, Y forward, meters, origin at
the car centre). Then the distance to the car rectangle (VehicleProfile footprint) is measured,
because a person 1 m from the bumper is close even if the car centre is 3 m away.

When there is no honest answer, the result says "no ground position" and why, never a made-up
number. Limits (flat ground, cut boxes, tall objects, fisheye corners): docs/modules/D-detection.md.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from safeview360.calibration.model import CalibrationFile
from safeview360.core.config import load_json_config
from safeview360.core.types import CameraId
from safeview360.detection.detector import Detection
from safeview360.geometry.ground_projection import GroundProjector
from safeview360.geometry.lens_area import inside_lens_circle
from safeview360.vehicle.profile import VehicleProfile

# Key in configs/detection.json: farthest allowed distance from the car rectangle, meters.
MAX_DISTANCE_KEY = "max_ground_distance_m"

# Box corners are edge positions (0 = left/top edge of the image, width = right edge), but the
# GroundProjector puts pixel CENTRES at whole numbers (OpenCV). So an edge position minus half a
# pixel is the same spot in projector pixels. Without this, a box that ends at the bottom edge
# of the image (y = height) would be "outside the image" for the projector.
EDGE_TO_CENTRE_PX = 0.5

# A box whose bottom edge is this close to the bottom of the image (pixels) is "cut at the
# bottom": the real contact point may be hidden below the image. YOLO cuts boxes exactly at the
# edge; one pixel leaves room for rounding.
CUT_AT_BOTTOM_TOLERANCE_PX = 1.0

# Reasons for "no ground position" (text, so logs and the UI can show them as they are).
REASON_NO_CAMERA = "no camera id on the detection"
REASON_NO_CALIBRATION = "camera has no calibration"
# "Valid lens area" includes the visible fisheye circle when GroundPositioner is given
# max_fisheye_angle_deg (D5): a contact pixel in the dark ring outside it gets this reason too.
REASON_NO_GROUND_HIT = "camera ray does not hit the ground in the valid lens area"
REASON_TOO_FAR = "too far"


@dataclass(frozen=True)
class GroundDetection:
    """One detection placed on the ground (or the reason why it could not be).

    - detection: the D1 Detection (label, confidence, camera, box); its ground_xy_m is filled
      when there is a ground position, otherwise None.
    - distance_m: shortest distance from the ground point to the car rectangle, meters
      (0.0 if the point is on or inside it). None when there is no ground position.
    - cut_at_bottom: True if the box touches the bottom of the image. Then the real contact
      point may be hidden below the image and the TRUE distance may be SHORTER than
      distance_m. Zones and alarm (D3, D4) must treat such a detection as possibly closer.
    - no_position_reason: None when there is a position, otherwise one of the REASON_* texts.
    """

    detection: Detection
    distance_m: Optional[float]
    cut_at_bottom: bool
    no_position_reason: Optional[str]

    def __post_init__(self) -> None:
        """Raise ValueError unless the fields agree with each other.

        Allowed: a position with distance >= 0 and no reason, OR no position, no distance and
        a reason. Why: zones (D3) read only one of these fields; a mixed object (a distance
        AND a reason) would make "no position" and "close" disagree.
        """
        has_position = self.detection.ground_xy_m is not None
        if has_position:
            if self.distance_m is None or not self.distance_m >= 0:
                raise ValueError(f"A ground position needs a distance >= 0, got {self.distance_m}")
            if self.no_position_reason is not None:
                raise ValueError("A detection with a ground position must not have a reason")
        else:
            if self.distance_m is not None:
                raise ValueError("A detection without a ground position must not have a distance")
            if not self.no_position_reason:
                raise ValueError("A detection without a ground position needs a reason")

    @property
    def ground_xy_m(self) -> Optional[Tuple[float, float]]:
        """Ground point (x, y) in meters in the vehicle frame, or None."""
        return self.detection.ground_xy_m


def contact_pixel(box_xyxy: Sequence[float]) -> Tuple[float, float]:
    """Return the pixel (u, v) where the object touches the ground: bottom-centre of the box.

    Input: box_xyxy = (left, top, right, bottom), edge positions in raw-frame pixels (D1 format).
    Output: (u, v) in GroundProjector pixels (pixel centres at whole numbers).
    Why bottom-centre: for a standing person or a car on its wheels, the lowest middle point of
    the box is on the ground, and only points ON the ground can be turned into meters.
    """
    left, _top, right, bottom = box_xyxy
    u = (left + right) / 2.0 - EDGE_TO_CENTRE_PX
    v = bottom - EDGE_TO_CENTRE_PX
    return (u, v)


def distance_to_footprint_m(
    point_xy_m: Tuple[float, float], footprint_corners_m: List[Tuple[float, float]]
) -> float:
    """Return the shortest ground distance (meters) from a point to the car rectangle.

    Inputs: point (x, y) in meters; the 4 corners from VehicleProfile.footprint_corners_m().
    Output: 0.0 if the point is on or inside the rectangle, otherwise the distance to its
    nearest edge or corner.
    Why: the danger zones (D3) are measured from the car body, not from the car centre.
    The footprint is a rectangle along the X and Y axes, so the distance is found per axis:
    how far the point is past the rectangle in X, and in Y, then Pythagoras.
    """
    xs = [corner[0] for corner in footprint_corners_m]
    ys = [corner[1] for corner in footprint_corners_m]
    x, y = point_xy_m
    outside_x = max(min(xs) - x, 0.0, x - max(xs))
    outside_y = max(min(ys) - y, 0.0, y - max(ys))
    return float((outside_x**2 + outside_y**2) ** 0.5)


def max_ground_distance_from_dict(data: Dict[str, Any]) -> float:
    """Read max_ground_distance_m (meters) from a parsed detection config dict.

    Raises ValueError if the key is missing, not a number, or not above 0.
    Why a maximum: a pixel just below the horizon hits the flat ground very far away, and a
    tiny pixel error there means meters of error, so such far points are not trusted.
    """
    if MAX_DISTANCE_KEY not in data:
        raise ValueError(f"Detection config: missing key {MAX_DISTANCE_KEY!r}")
    value = data[MAX_DISTANCE_KEY]
    # bool is checked too, because in Python True counts as the number 1.
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not value > 0:
        raise ValueError(
            f"Detection config: {MAX_DISTANCE_KEY} must be a number above 0, got {value!r}"
        )
    return float(value)


def load_max_ground_distance_m(path: str | Path) -> float:
    """Load max_ground_distance_m from a JSON config file (for example configs/detection.json)."""
    return max_ground_distance_from_dict(load_json_config(path))


class GroundPositioner:
    """Place D1 detections on the ground and measure their distance to the car rectangle.

    Build it once per run from the calibration, the vehicle profile and the maximum distance.
    Why one class: the GroundProjector and the car rectangle are prepared once, not per box.
    """

    def __init__(
        self,
        calibration: CalibrationFile,
        profile: VehicleProfile,
        max_ground_distance_m: float,
        max_fisheye_angle_deg: Optional[float] = None,
    ) -> None:
        """Prepare the projector and the car rectangle; check the settings.

        max_fisheye_angle_deg (D5, `configs/coverage.json`): a fisheye contact pixel farther than
        this from the lens axis is in the dark ring outside the visible lens circle and gets
        "no ground position" (REASON_NO_GROUND_HIT). None = no circle check (only B4's lens
        formula limit, the D2 behaviour before D5). Pinhole cameras are not affected.
        Why: in that ring B4 still gives a ground point, but nothing in the picture backs it up.
        """
        if not max_ground_distance_m > 0:
            raise ValueError(f"max_ground_distance_m must be above 0, got {max_ground_distance_m}")
        if max_fisheye_angle_deg is not None and not 0 < max_fisheye_angle_deg < 180:
            raise ValueError(
                f"max_fisheye_angle_deg must be above 0 and below 180, got {max_fisheye_angle_deg}"
            )
        self._cameras = calibration.cameras
        self._max_fisheye_angle_deg = max_fisheye_angle_deg
        self._projector = GroundProjector(calibration)
        self._image_heights = {
            camera_id: camera.image_size[1] for camera_id, camera in calibration.cameras.items()
        }
        self._corners = profile.footprint_corners_m()
        self._max_distance_m = float(max_ground_distance_m)

    def locate(self, detection: Detection) -> GroundDetection:
        """Place one detection on the ground.

        Input: a Detection with `camera` filled (detect_frame_set does that) and its box in
        the raw-frame pixels of that camera (same image size as the calibration).
        Output: a GroundDetection; when there is no honest ground point, ground_xy_m and
        distance_m are None and no_position_reason says why.
        """
        camera = detection.camera
        if camera is None:
            return _no_position(detection, False, REASON_NO_CAMERA)
        if camera not in self._image_heights:
            return _no_position(detection, False, REASON_NO_CALIBRATION)

        bottom = detection.box_xyxy[3]
        cut = bottom >= self._image_heights[camera] - CUT_AT_BOTTOM_TOLERANCE_PX
        pixel = contact_pixel(detection.box_xyxy)
        if not self._inside_lens_circle(camera, pixel):
            return _no_position(detection, cut, REASON_NO_GROUND_HIT)
        ground = self._projector.pixel_to_ground(camera, pixel)
        if ground is None:
            return _no_position(detection, cut, REASON_NO_GROUND_HIT)
        distance = distance_to_footprint_m(ground, self._corners)
        if distance > self._max_distance_m:
            return _no_position(detection, cut, REASON_TOO_FAR)
        return GroundDetection(replace(detection, ground_xy_m=ground), distance, cut, None)

    def _inside_lens_circle(self, camera: CameraId, pixel: Tuple[float, float]) -> bool:
        """True if the pixel is inside the visible lens circle (always True without a limit)."""
        if self._max_fisheye_angle_deg is None:
            return True
        inside = inside_lens_circle(self._cameras[camera], pixel, self._max_fisheye_angle_deg)
        return bool(inside[0])

    def locate_all(
        self, detections: Dict[CameraId, List[Detection]]
    ) -> Dict[CameraId, List[GroundDetection]]:
        """Place the detections of every camera (the output of detect_frame_set) on the ground.

        Output: same cameras and order; every detection is kept, with or without a position,
        so a missing position is never mistaken for "nothing there".
        Raises ValueError if a detection's camera is not the camera it is listed under.
        Why: otherwise one camera's box could go through another camera's calibration and give
        a wrong point without any warning.
        """
        for camera, camera_detections in detections.items():
            for detection in camera_detections:
                if detection.camera != camera:
                    raise ValueError(
                        f"Detection of camera {detection.camera} is listed under camera {camera}"
                    )
        return {
            camera: [self.locate(detection) for detection in camera_detections]
            for camera, camera_detections in detections.items()
        }


def _no_position(detection: Detection, cut: bool, reason: str) -> GroundDetection:
    """A GroundDetection without a ground position (ground_xy_m set to None)."""
    return GroundDetection(replace(detection, ground_xy_m=None), None, cut, reason)
