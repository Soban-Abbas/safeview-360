"""Tests for geometry/fisheye_model.py: our fisheye formula must match OpenCV and invert cleanly.

Uses small fake numbers only (no dataset). The distortion D is scaled from a real car lens.
"""

import cv2
import numpy as np
import pytest

from safeview360.geometry.fisheye_model import (
    max_valid_angle,
    project_fisheye,
    unproject_fisheye,
)

# Fake fisheye lens: focal 41 px, centre of a 160 x 120 image, real-looking distortion.
K = np.array([[41.0, 0.0, 79.5], [0.0, 41.0, 59.5], [0.0, 0.0, 1.0]])
D = np.array([0.12, -0.03, 0.007, -0.0013])


def test_matches_opencv_in_front_of_the_lens():
    """Inside 90 degrees our projection gives the same pixels as cv2.fisheye.projectPoints."""
    rays = np.array([[0.0, 0.0, 1.0], [0.3, -0.2, 1.0], [-1.5, 0.8, 1.0], [2.0, 2.0, 0.5]])
    ours = project_fisheye(rays, K, D)
    opencv, _ = cv2.fisheye.projectPoints(
        rays.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K, D.reshape(4, 1)
    )
    np.testing.assert_allclose(ours, opencv.reshape(-1, 2), atol=1e-6)


def test_ray_on_the_axis_hits_the_image_centre():
    """A ray straight along the optical axis lands on the principal point (cx, cy)."""
    np.testing.assert_allclose(project_fisheye([0.0, 0.0, 2.0], K, D), [[79.5, 59.5]])


def test_max_valid_angle_of_real_looking_lens():
    """This lens formula is usable up to about 116 degrees (it folds back at about 117)."""
    assert np.degrees(max_valid_angle(D)) == pytest.approx(116.0, abs=1.0)


def test_max_valid_angle_is_pi_without_distortion():
    """With D = 0 theta_d = theta always grows, so the limit is the full 180 degrees."""
    assert max_valid_angle(np.zeros(4)) == pytest.approx(np.pi)


def test_round_trip_ray_pixel_ray_also_past_90_degrees():
    """ray -> pixel -> ray gives the same unit ray, also for rays 100 degrees off-axis."""
    angle = np.radians(100.0)
    rays = np.array(
        [
            [0.0, 0.0, 1.0],
            [0.4, 0.1, 1.0],
            [np.sin(angle), 0.0, np.cos(angle)],  # 100 degrees, slightly behind the lens plane
            [0.0, -np.sin(angle), np.cos(angle)],
        ]
    )
    back = unproject_fisheye(project_fisheye(rays, K, D), K, D)
    expected = rays / np.linalg.norm(rays, axis=1, keepdims=True)
    np.testing.assert_allclose(back, expected, atol=1e-9)


def test_ray_past_90_degrees_without_distortion_checked_by_hand():
    """With D = 0, theta_d = theta: a ray 100 degrees off-axis (to the right) lands at
    radius fx * 1.7453 px (100 degrees in radians) right of the centre.

    u = 79.5 + 41 * 1.745329 = 151.0585, v = 59.5. Independent of the inverse formula.
    """
    angle = np.radians(100.0)
    pixel = project_fisheye([np.sin(angle), 0.0, np.cos(angle)], K, np.zeros(4))
    np.testing.assert_allclose(pixel, [[79.5 + 41.0 * angle, 59.5]], atol=1e-9)
    assert pixel[0, 0] == pytest.approx(151.0585, abs=1e-3)


def test_ray_beyond_the_lens_limit_is_nan():
    """A ray straight backwards (180 degrees) or at 130 degrees cannot be seen: NaN pixel."""
    angle = np.radians(130.0)
    pixels = project_fisheye([[0.0, 0.0, -1.0], [np.sin(angle), 0.0, np.cos(angle)]], K, D)
    assert np.all(np.isnan(pixels))


def test_pixel_beyond_the_lens_formula_limit_is_nan():
    """A pixel beyond the lens formula limit has no ray: NaN instead of a wrong direction."""
    rays = unproject_fisheye([[79.5 + 500.0, 59.5]], K, D)
    assert np.all(np.isnan(rays))
