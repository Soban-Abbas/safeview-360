"""Tests for detection/ground_position.py with hand-worked numbers (no dataset, no model)."""

from pathlib import Path

import numpy as np
import pytest
from fake_calibration import FISHEYE_D, FISHEYE_K, SMALL_SIZE, four_cameras, pose

from safeview360.calibration.model import CalibrationFile, CameraCalibration
from safeview360.core.types import CameraId
from safeview360.detection.detector import Detection
from safeview360.detection.ground_position import (
    REASON_NO_CALIBRATION,
    REASON_NO_CAMERA,
    REASON_NO_GROUND_HIT,
    REASON_TOO_FAR,
    GroundDetection,
    GroundPositioner,
    contact_pixel,
    distance_to_footprint_m,
    load_max_ground_distance_m,
    max_ground_distance_from_dict,
)
from safeview360.geometry.fisheye_model import project_fisheye
from safeview360.vehicle.profile import VehicleProfile

CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "detection.json"

# Car rectangle 2 m wide and 4 m long around the origin: x from -1 to 1, y from -2 to 2.
CORNERS = [(-1.0, 2.0), (1.0, 2.0), (1.0, -2.0), (-1.0, -2.0)]

# The same car as a VehicleProfile (length 4 m = 0.8 + 2.4 + 0.8, width 2 m).
PROFILE = VehicleProfile(
    name="test car",
    length_m=4.0,
    width_m=2.0,
    wheelbase_m=2.4,
    front_overhang_m=0.8,
    rear_overhang_m=0.8,
)

# A simple pinhole camera without distortion, so the numbers can be worked out by hand:
# focal length 100 px, image centre (79.5, 59.5) for the 160 x 120 image.
DOWN_K = np.array([[100.0, 0.0, 79.5], [0.0, 100.0, 59.5], [0.0, 0.0, 1.0]])
NO_DISTORTION = np.zeros(5)


def _looking_down_calibration() -> CalibrationFile:
    """One FRONT camera 2 m above the point (0, 3) looking straight down.

    Image right = vehicle +X, image down = vehicle -Y (backward), viewing direction = down.
    So pixel (u, v) sees the ground point X = 2 * (u - 79.5) / 100, Y = 3 - 2 * (v - 59.5) / 100.
    """
    T = pose((1, 0, 0), (0, -1, 0), (0, 0, -1), (0.0, 3.0, 2.0))
    camera = CameraCalibration("pinhole", DOWN_K, NO_DISTORTION, SMALL_SIZE, T)
    return CalibrationFile(cameras={CameraId.FRONT: camera})


def _front_box(box) -> Detection:
    """A car detection of the FRONT camera with the given box (left, top, right, bottom)."""
    return Detection(label="car", confidence=0.8, box_xyxy=box, camera=CameraId.FRONT)


def test_contact_pixel_is_bottom_centre_in_projector_pixels():
    """Box (70, 40, 90, 80): bottom-centre edge position (80, 80) -> pixel centre (79.5, 79.5)."""
    assert contact_pixel((70.0, 40.0, 90.0, 80.0)) == (79.5, 79.5)


@pytest.mark.parametrize(
    "point, expected",
    [
        ((0.0, 0.0), 0.0),  # car centre
        ((1.0, 2.0), 0.0),  # exactly on a corner
        ((1.0, 0.5), 0.0),  # exactly on the right edge, not a corner
        ((-0.5, 1.9), 0.0),  # inside
        ((0.0, 2.6), 0.6),  # in front of the bumper
        ((0.3, -3.0), 1.0),  # behind the rear bumper
        ((-2.5, 0.0), 1.5),  # left of the car
        ((4.0, 1.0), 3.0),  # right of the car
        ((4.0, 6.0), 5.0),  # diagonal from the front-right corner: 3-4-5 triangle
    ],
)
def test_distance_to_footprint(point, expected):
    """Distance is measured to the rectangle, not to the car centre."""
    assert distance_to_footprint_m(point, CORNERS) == pytest.approx(expected)


def test_shipped_config_has_max_ground_distance():
    """configs/detection.json sets the maximum to 20 m (decided for D2)."""
    assert load_max_ground_distance_m(CONFIG_PATH) == 20.0


@pytest.mark.parametrize("value", [None, "20", True, 0, -5.0])
def test_bad_max_ground_distance_is_refused(value):
    """Missing, text, true/false, zero or negative values fail with a clear message."""
    data = {} if value is None else {"max_ground_distance_m": value}
    with pytest.raises(ValueError, match="max_ground_distance_m"):
        max_ground_distance_from_dict(data)


def test_known_box_gives_known_ground_point():
    """Box (70, 40, 90, 80): contact pixel (79.5, 79.5) -> X = 0, Y = 3 - 2 * 20 / 100 = 2.6.

    The front bumper is at Y = 2, so the distance to the car is 0.6 m.
    """
    positioner = GroundPositioner(_looking_down_calibration(), PROFILE, 20.0)
    result = positioner.locate(_front_box((70.0, 40.0, 90.0, 80.0)))
    assert result.no_position_reason is None
    assert result.ground_xy_m == pytest.approx((0.0, 2.6))
    assert result.detection.ground_xy_m == pytest.approx((0.0, 2.6))
    assert result.distance_m == pytest.approx(0.6)
    assert result.cut_at_bottom is False
    # Label, confidence, camera and box are kept unchanged.
    assert result.detection.label == "car"
    assert result.detection.confidence == 0.8
    assert result.detection.camera == CameraId.FRONT
    assert result.detection.box_xyxy == (70.0, 40.0, 90.0, 80.0)


def test_off_centre_box_moves_sideways():
    """Box (110, 30, 130, 70): contact pixel (119.5, 69.5) -> X = 0.8, Y = 2.8, distance 0.8."""
    positioner = GroundPositioner(_looking_down_calibration(), PROFILE, 20.0)
    result = positioner.locate(_front_box((110.0, 30.0, 130.0, 70.0)))
    assert result.ground_xy_m == pytest.approx((0.8, 2.8))
    assert result.distance_m == pytest.approx(0.8)


def test_box_cut_at_bottom_keeps_position_and_is_flagged():
    """Box ending at the image bottom (120): contact pixel (79.5, 119.5) -> Y = 1.8.

    The point is inside the car rectangle (front bumper at Y = 2), so the distance is 0.0.
    The position is still given, with cut_at_bottom = True.
    """
    positioner = GroundPositioner(_looking_down_calibration(), PROFILE, 20.0)
    result = positioner.locate(_front_box((60.0, 90.0, 100.0, 120.0)))
    assert result.ground_xy_m == pytest.approx((0.0, 1.8))
    assert result.distance_m == 0.0
    assert result.cut_at_bottom is True
    assert result.no_position_reason is None


def test_box_one_pixel_above_the_bottom_is_not_cut():
    """Bottom at 118.5 is more than 1 pixel above the image bottom (120): not cut."""
    positioner = GroundPositioner(_looking_down_calibration(), PROFILE, 20.0)
    assert positioner.locate(_front_box((60.0, 90.0, 100.0, 118.5))).cut_at_bottom is False
    assert positioner.locate(_front_box((60.0, 90.0, 100.0, 119.0))).cut_at_bottom is True


def test_too_far_gives_no_position():
    """The 0.6 m point is kept at a 0.61 m maximum and refused at 0.59 m.

    Not exactly 0.6: the computed distance can differ from 0.6 in the last decimal place.
    """
    box = (70.0, 40.0, 90.0, 80.0)
    kept = GroundPositioner(_looking_down_calibration(), PROFILE, 0.61).locate(_front_box(box))
    assert kept.distance_m == pytest.approx(0.6)
    refused = GroundPositioner(_looking_down_calibration(), PROFILE, 0.59).locate(_front_box(box))
    assert refused.no_position_reason == REASON_TOO_FAR
    assert refused.ground_xy_m is None
    assert refused.distance_m is None


def test_detection_without_camera_gives_no_position():
    """A detection from a single frame (camera None) cannot be placed."""
    positioner = GroundPositioner(_looking_down_calibration(), PROFILE, 20.0)
    detection = Detection(label="car", confidence=0.8, box_xyxy=(70.0, 40.0, 90.0, 80.0))
    result = positioner.locate(detection)
    assert result.no_position_reason == REASON_NO_CAMERA
    assert result.ground_xy_m is None
    assert result.distance_m is None


def test_camera_without_calibration_gives_no_position():
    """A BACK detection with only a FRONT calibration is not placed (and does not crash)."""
    positioner = GroundPositioner(_looking_down_calibration(), PROFILE, 20.0)
    detection = Detection("car", 0.8, (70.0, 40.0, 90.0, 80.0), camera=CameraId.BACK)
    assert positioner.locate(detection).no_position_reason == REASON_NO_CALIBRATION


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan")])
def test_bad_max_distance_is_refused(bad):
    """The maximum distance must be above 0."""
    with pytest.raises(ValueError, match="max_ground_distance_m"):
        GroundPositioner(_looking_down_calibration(), PROFILE, bad)


# Box whose bottom-centre is the pixel (79.5, 79.5): below the image centre of the fake fisheye.
LOWER_MIDDLE_BOX = (70.0, 50.0, 90.0, 80.0)


def _fisheye_positioner() -> GroundPositioner:
    """The fake car with 4 fisheye cameras tilted 40 degrees down (tests/fake_calibration.py)."""
    return GroundPositioner(four_cameras("fisheye"), PROFILE, 20.0)


@pytest.mark.parametrize(
    "camera, side",
    [
        (CameraId.FRONT, lambda x, y: y > 2.0),  # in front of the front bumper
        (CameraId.BACK, lambda x, y: y < -2.0),  # behind the rear bumper
        (CameraId.LEFT, lambda x, y: x < -1.0),  # left of the car (negative X)
        (CameraId.RIGHT, lambda x, y: x > 1.0),  # right of the car (positive X)
    ],
)
def test_each_camera_gives_points_on_its_own_side(camera, side):
    """The same box in each camera lands on that camera's side of the car."""
    detection = Detection("person", 0.7, LOWER_MIDDLE_BOX, camera=camera)
    result = _fisheye_positioner().locate(detection)
    assert result.no_position_reason is None
    assert side(*result.ground_xy_m)
    assert result.distance_m > 0.0


@pytest.mark.parametrize(
    "box",
    [
        (0.0, 100.0, 1.0, 120.0),  # bottom-left corner: black area outside the lens circle
        (159.0, 100.0, 160.0, 120.0),  # bottom-right corner
        (0.0, 0.0, 1.0, 1.0),  # top-left corner
        (70.0, 0.0, 90.0, 1.0),  # top middle: above the horizon (camera tilted 40 degrees)
    ],
)
def test_fisheye_corner_or_sky_gives_no_position(box):
    """B4's lens limit and horizon check give "no position", never a wrong number."""
    detection = Detection("car", 0.5, box, camera=CameraId.FRONT)
    result = _fisheye_positioner().locate(detection)
    assert result.no_position_reason == REASON_NO_GROUND_HIT
    assert result.ground_xy_m is None
    assert result.distance_m is None


def test_locate_all_keeps_every_detection_and_camera():
    """Detections with and without a position are all kept, in order, per camera."""
    good = Detection("car", 0.9, LOWER_MIDDLE_BOX, camera=CameraId.LEFT)
    sky = Detection("car", 0.4, (70.0, 0.0, 90.0, 1.0), camera=CameraId.LEFT)
    results = _fisheye_positioner().locate_all({CameraId.LEFT: [good, sky], CameraId.RIGHT: []})
    assert list(results) == [CameraId.LEFT, CameraId.RIGHT]
    assert [r.detection.confidence for r in results[CameraId.LEFT]] == [0.9, 0.4]
    assert results[CameraId.LEFT][0].ground_xy_m is not None
    assert results[CameraId.LEFT][1].ground_xy_m is None
    assert results[CameraId.RIGHT] == []


@pytest.mark.parametrize(
    "ground, distance, reason",
    [
        ((0.0, 3.0), 1.0, REASON_TOO_FAR),  # position and a reason
        ((0.0, 3.0), None, None),  # position without a distance
        ((0.0, 3.0), -0.5, None),  # negative distance
        (None, 1.0, REASON_TOO_FAR),  # no position but a distance
        (None, None, None),  # no position and no reason
    ],
)
def test_ground_detection_fields_must_agree(ground, distance, reason):
    """A GroundDetection is either "placed" or "not placed, with a reason", never a mix."""
    detection = Detection("car", 0.8, (70.0, 40.0, 90.0, 80.0), CameraId.FRONT, ground)
    with pytest.raises(ValueError):
        GroundDetection(detection, distance, False, reason)


def test_ground_detection_valid_forms_are_accepted():
    """The two allowed forms can be built by hand (D3 tests will do this)."""
    placed = Detection("car", 0.8, (70.0, 40.0, 90.0, 80.0), CameraId.FRONT, (0.0, 3.0))
    assert GroundDetection(placed, 1.0, False, None).distance_m == 1.0
    not_placed = Detection("car", 0.8, (70.0, 40.0, 90.0, 80.0), CameraId.FRONT)
    assert GroundDetection(not_placed, None, True, REASON_TOO_FAR).ground_xy_m is None


def test_locate_all_refuses_a_detection_under_the_wrong_camera():
    """A LEFT box listed under RIGHT must not go through the RIGHT calibration."""
    left_box = Detection("car", 0.9, LOWER_MIDDLE_BOX, camera=CameraId.LEFT)
    with pytest.raises(ValueError, match="listed under"):
        _fisheye_positioner().locate_all({CameraId.RIGHT: [left_box]})


def _fisheye_ring_box(angle_deg: float):
    """Box whose bottom-centre is the fake fisheye pixel angle_deg from the lens axis.

    The ray goes down and to the right in the image (direction 0.8, 0.6), so a large angle
    still lands inside the 160 x 120 image. The box is 2 px wide around that pixel.
    """
    angle = np.radians(angle_deg)
    ray = np.array([[0.8 * np.sin(angle), 0.6 * np.sin(angle), np.cos(angle)]])
    u, v = project_fisheye(ray, FISHEYE_K, FISHEYE_D)[0]
    # contact_pixel subtracts 0.5 from the box edges (edge -> centre positions).
    return (u - 0.5, v - 10.0, u + 1.5, v + 0.5)


def test_dark_ring_point_has_a_position_without_the_circle_check():
    """Before D5 (no max_fisheye_angle_deg) a pixel at 100 degrees still gets a ground point."""
    detection = Detection("person", 0.6, _fisheye_ring_box(100.0), camera=CameraId.FRONT)
    result = GroundPositioner(four_cameras("fisheye"), PROFILE, 20.0).locate(detection)
    assert result.no_position_reason is None


def test_dark_ring_point_is_refused_with_the_circle_check():
    """With the lens circle at 95 degrees, a pixel at 100 degrees is in the dark ring."""
    detection = Detection("person", 0.6, _fisheye_ring_box(100.0), camera=CameraId.FRONT)
    positioner = GroundPositioner(
        four_cameras("fisheye"), PROFILE, 20.0, max_fisheye_angle_deg=95.0
    )
    result = positioner.locate(detection)
    assert result.no_position_reason == REASON_NO_GROUND_HIT
    assert result.ground_xy_m is None
    assert result.distance_m is None


def test_point_inside_the_circle_keeps_the_same_position():
    """A pixel at 90 degrees is inside a 95 degree circle: same answer as without the check."""
    detection = Detection("person", 0.6, _fisheye_ring_box(90.0), camera=CameraId.FRONT)
    without = GroundPositioner(four_cameras("fisheye"), PROFILE, 20.0).locate(detection)
    with_circle = GroundPositioner(
        four_cameras("fisheye"), PROFILE, 20.0, max_fisheye_angle_deg=95.0
    ).locate(detection)
    assert with_circle == without
    assert with_circle.no_position_reason is None


def test_dark_ring_keeps_the_cut_flag():
    """A refused box that reaches the image bottom stays cut, so D3 makes it RED."""
    box = _fisheye_ring_box(100.0)
    cut_box = (box[0], box[1], box[2], 120.0)
    detection = Detection("person", 0.6, cut_box, camera=CameraId.FRONT)
    positioner = GroundPositioner(
        four_cameras("fisheye"), PROFILE, 20.0, max_fisheye_angle_deg=95.0
    )
    result = positioner.locate(detection)
    # The bottom-centre moves to the image bottom; that pixel is outside the circle too.
    assert result.no_position_reason == REASON_NO_GROUND_HIT
    assert result.cut_at_bottom


def test_pinhole_camera_ignores_the_circle_limit():
    """A tiny limit changes nothing for a pinhole camera (it has no lens circle)."""
    box = (70.0, 50.0, 90.0, 80.0)
    without = GroundPositioner(_looking_down_calibration(), PROFILE, 20.0).locate(_front_box(box))
    with_limit = GroundPositioner(
        _looking_down_calibration(), PROFILE, 20.0, max_fisheye_angle_deg=1.0
    ).locate(_front_box(box))
    assert with_limit == without


@pytest.mark.parametrize("bad", [0.0, 180.0, -5.0, float("nan")])
def test_bad_circle_limit_is_refused(bad):
    with pytest.raises(ValueError, match="max_fisheye_angle_deg"):
        GroundPositioner(four_cameras("fisheye"), PROFILE, 20.0, max_fisheye_angle_deg=bad)
