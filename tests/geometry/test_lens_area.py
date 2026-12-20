"""Tests for the usable lens area (geometry/lens_area.py): lens circle and border margin."""

import numpy as np

from fake_calibration import FISHEYE_D, FISHEYE_K, PINHOLE_D, PINHOLE_K, SMALL_SIZE
from safeview360.calibration.model import CameraCalibration
from safeview360.geometry.fisheye_model import project_fisheye
from safeview360.geometry.lens_area import (
    inside_border_margin,
    inside_lens_circle,
    off_axis_angles_deg,
)

FISHEYE = CameraCalibration("fisheye", FISHEYE_K, FISHEYE_D, SMALL_SIZE, np.eye(4))
PINHOLE = CameraCalibration("pinhole", PINHOLE_K, PINHOLE_D, SMALL_SIZE, np.eye(4))


def fisheye_pixel_at(angle_deg: float) -> np.ndarray:
    """Pixel of the fake fisheye whose ray is angle_deg from the axis (towards +x)."""
    angle = np.radians(angle_deg)
    ray = np.array([[np.sin(angle), 0.0, np.cos(angle)]])
    return project_fisheye(ray, FISHEYE_K, FISHEYE_D)


def test_principal_point_is_on_the_axis():
    angles = off_axis_angles_deg(FISHEYE, np.array([79.5, 59.5]))
    assert abs(angles[0]) < 1e-6


def test_angle_round_trip_on_fisheye():
    for angle_deg in (30.0, 60.0, 95.0):
        angles = off_axis_angles_deg(FISHEYE, fisheye_pixel_at(angle_deg))
        assert abs(angles[0] - angle_deg) < 1e-6


def test_fisheye_circle_limit():
    pixel_90 = fisheye_pixel_at(90.0)
    assert inside_lens_circle(FISHEYE, pixel_90, 91.0)[0]
    assert not inside_lens_circle(FISHEYE, pixel_90, 89.0)[0]


def test_fisheye_circle_refuses_nan_pixel():
    assert not inside_lens_circle(FISHEYE, np.array([np.nan, 10.0]), 95.0)[0]


def test_pinhole_has_no_circle():
    # Image corner of the pinhole: far from the axis but a normal pinhole pixel.
    assert inside_lens_circle(PINHOLE, np.array([0.0, 0.0]), 1.0)[0]
    assert not inside_lens_circle(PINHOLE, np.array([np.nan, 0.0]), 1.0)[0]


def test_border_margin_hand_worked():
    # Image 160 x 120. Margin 10 px: the centre of pixel u is u + 0.5 from the left edge.
    pixels = np.array(
        [
            [9.5, 60.0],  # exactly 10 px from the left edge: inside
            [9.4, 60.0],  # 9.9 px: outside
            [149.5, 60.0],  # 160 - 150 = 10 px from the right edge: inside
            [149.6, 60.0],  # 9.9 px: outside
            [80.0, 9.5],  # 10 px from the top: inside
            [80.0, 109.6],  # 9.9 px from the bottom: outside
            [np.nan, 60.0],  # unknown: outside
        ]
    )
    expected = [True, False, True, False, True, False, False]
    assert inside_border_margin(FISHEYE, pixels, 10.0).tolist() == expected


def test_zero_margin_keeps_whole_image():
    corners = np.array([[-0.5, -0.5], [159.5, 119.5]])
    assert inside_border_margin(PINHOLE, corners, 0.0).tolist() == [True, True]
