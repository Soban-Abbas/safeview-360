"""Tests for the camera coverage and blind region (detection/coverage.py), with hand-worked cases.

Fake car: 2 m wide, 4 m long (x from -1 to 1, y from -2 to 2). No dataset needed.
"""

import numpy as np
import pytest
from fake_calibration import FISHEYE_D, FISHEYE_K, SMALL_SIZE, pose

from safeview360.calibration.model import CalibrationFile, CameraCalibration
from safeview360.core.types import CameraId
from safeview360.detection.coverage import (
    build_coverage_map,
    distances_to_rectangle_m,
)
from safeview360.detection.coverage_config import CoverageConfig
from safeview360.detection.detector import Detection
from safeview360.detection.ground_position import GroundDetection, distance_to_footprint_m
from safeview360.detection.zones import Zone, classify
from safeview360.vehicle.profile import VehicleProfile

PROFILE = VehicleProfile(
    name="test car",
    length_m=4.0,
    width_m=2.0,
    wheelbase_m=2.4,
    front_overhang_m=0.8,
    rear_overhang_m=0.8,
)

DOWN_K = np.array([[100.0, 0.0, 79.5], [0.0, 100.0, 59.5], [0.0, 0.0, 1.0]])
NO_DISTORTION = np.zeros(5)


def _front_pinhole_calibration() -> CalibrationFile:
    """One FRONT pinhole camera 2 m above (0, 3) looking straight down, 160 x 120 pixels.

    Pixel (u, v) sees X = 2 (u - 79.5) / 100, Y = 3 - 2 (v - 59.5) / 100. The image edges
    (u = -0.5 and 159.5, v = -0.5 and 119.5) give X from -1.6 to 1.6 and Y from 1.8 to 4.2.
    With a 10 px margin: X from -1.4 to 1.4 and Y from 2.0 to 4.0.
    Nothing behind or beside the car is seen.
    """
    T = pose((1, 0, 0), (0, -1, 0), (0, 0, -1), (0.0, 3.0, 2.0))
    camera = CameraCalibration("pinhole", DOWN_K, NO_DISTORTION, SMALL_SIZE, T)
    return CalibrationFile(cameras={CameraId.FRONT: camera})


def _config(margin_px=10, angle_deg=95.0, region_m=2.0, cell_m=0.05) -> CoverageConfig:
    return CoverageConfig(angle_deg, margin_px, region_m, cell_m)


@pytest.fixture(scope="module")
def pinhole_map():
    return build_coverage_map(_front_pinhole_calibration(), PROFILE, _config())


def test_point_the_camera_sees_is_not_blind(pinhole_map):
    assert pinhole_map.is_blind((0.03, 3.03)) is False
    assert pinhole_map.camera_count_at(np.array([0.03]), np.array([3.03]))[0] == 1


def test_point_no_camera_sees_is_blind(pinhole_map):
    # 1 m behind the rear bumper: the only camera looks at the front.
    assert pinhole_map.is_blind((0.03, -3.03)) is True
    assert pinhole_map.camera_count_at(np.array([0.03]), np.array([-3.03]))[0] == 0


def test_lens_edge_margin_decides(pinhole_map):
    # X = 1.52 is seen (image reaches 1.6) but within 10 px of the right edge (1.4 to 1.6).
    point = (1.52, 3.03)
    assert pinhole_map.is_blind(point) is True
    without_margin = build_coverage_map(_front_pinhole_calibration(), PROFILE, _config(0))
    assert without_margin.is_blind(point) is False


def test_under_the_car_is_never_blind(pinhole_map):
    # Not seen by any camera, but distance 0: D3 makes it RED, so it is not in the region.
    assert pinhole_map.is_blind((0.0, 0.0)) is False
    assert pinhole_map.is_blind((1.0, 2.0)) is False  # exactly on the car corner


def test_region_limit(pinhole_map):
    # Behind the car, unseen: exactly 2.0 m is still in the region, 2.01 m is not.
    assert pinhole_map.is_blind((0.03, -4.0)) is True
    assert pinhole_map.is_blind((0.03, -4.01)) is False
    assert pinhole_map.is_blind((0.03, -8.0)) is False  # far outside the grid too


def test_blind_mask_matches_is_blind(pinhole_map):
    xs = np.array([0.03, 0.03, 1.52, 0.0, 0.03])
    ys = np.array([3.03, -3.03, 3.03, 0.0, -4.01])
    one_by_one = [pinhole_map.is_blind((x, y)) for x, y in zip(xs, ys)]
    assert (
        pinhole_map.blind_mask(xs, ys).tolist()
        == one_by_one
        == [
            False,
            True,
            True,
            False,
            False,
        ]
    )


def test_grid_reaches_past_the_region(pinhole_map):
    grid = pinhole_map.grid
    assert grid.x_min_m == pytest.approx(-1.0 - 2.05)
    assert grid.y_max_m == pytest.approx(2.0 + 2.05)
    assert grid.pixels_per_meter == pytest.approx(20.0)


@pytest.mark.parametrize("point", [(0.0, 0.0), (1.5, 0.3), (-2.0, 3.5), (3.0, -4.0), (0.5, 2.0)])
def test_array_distance_matches_d2(point):
    corners = PROFILE.footprint_corners_m()
    array_distance = distances_to_rectangle_m(np.array([point[0]]), np.array([point[1]]), corners)
    assert array_distance[0] == pytest.approx(distance_to_footprint_m(point, corners))


def _down_fisheye_calibration() -> CalibrationFile:
    """One FRONT fake fisheye 1 m above (0, 4) looking straight down.

    A ground point r meters from the spot under the camera is seen atan(r / 1 m) from the lens
    axis: the point (0, 3) is 1 m away, so 45 degrees (radius about 33 px, inside the image).
    """
    T = pose((1, 0, 0), (0, -1, 0), (0, 0, -1), (0.0, 4.0, 1.0))
    camera = CameraCalibration("fisheye", FISHEYE_K, FISHEYE_D, SMALL_SIZE, T)
    return CalibrationFile(cameras={CameraId.FRONT: camera})


def test_fisheye_lens_circle_decides():
    point = (0.01, 3.01)  # about 45 degrees from the lens axis
    wide = build_coverage_map(_down_fisheye_calibration(), PROFILE, _config(0, angle_deg=50.0))
    narrow = build_coverage_map(_down_fisheye_calibration(), PROFILE, _config(0, angle_deg=40.0))
    assert wide.is_blind(point) is False
    assert narrow.is_blind(point) is True


def _item(point, distance) -> GroundDetection:
    detection = Detection("person", 0.8, (0, 0, 1, 1), camera=CameraId.FRONT, ground_xy_m=point)
    return GroundDetection(detection, distance, False, None)


def test_d3_hook_gives_blind_for_a_blind_point(pinhole_map):
    limits = PROFILE.zone_distances()  # defaults: red 0.5 m, yellow 1.5 m
    yellow_spot = _item((0.03, -3.03), 1.03)
    green_spot = _item((0.03, -3.9), 1.9)
    assert classify(yellow_spot, limits, pinhole_map.is_blind).zone == Zone.BLIND
    assert classify(green_spot, limits, pinhole_map.is_blind).zone == Zone.BLIND


def test_d3_hook_keeps_other_zones(pinhole_map):
    limits = PROFILE.zone_distances()
    cases = [
        _item((0.03, 2.3), 0.3),  # RED in front, seen
        _item((0.03, -2.3), 0.3),  # RED behind, unseen: RED is checked before BLIND
        _item((0.03, 3.03), 1.03),  # YELLOW, seen
        _item((0.03, 3.9), 1.9),  # GREEN, seen
        _item((0.03, -5.0), 3.0),  # GREEN, unseen but outside the 2 m region
        _item((0.0, 0.0), 0.0),  # under the car: RED
    ]
    for item in cases:
        with_region = classify(item, limits, pinhole_map.is_blind)
        without_region = classify(item, limits)
        assert with_region == without_region
