"""Tests for geometry/lens.py: pixel <-> ray for both lens models, with NaN for invalid input.

Uses small fake cameras only (no dataset).
"""

import numpy as np
import pytest

from safeview360.calibration.model import CameraCalibration
from safeview360.geometry.lens import pixels_to_rays, project_rays

# Small fake image size (width, height) in pixels.
SMALL_SIZE = (160, 120)


def make_camera(lens_model: str) -> CameraCalibration:
    """A small fake camera: fisheye with real-looking distortion, or pinhole with barrel."""
    if lens_model == "fisheye":
        K = np.array([[41.0, 0.0, 79.5], [0.0, 41.0, 59.5], [0.0, 0.0, 1.0]])
        D = np.array([0.12, -0.03, 0.007, -0.0013])
    else:
        K = np.array([[90.0, 0.0, 80.0], [0.0, 90.0, 60.0], [0.0, 0.0, 1.0]])
        D = np.array([-0.2, 0.05, 0.001, -0.001, 0.0])
    return CameraCalibration(lens_model, K, D, SMALL_SIZE, np.eye(4))


@pytest.mark.parametrize("lens_model", ["fisheye", "pinhole"])
def test_round_trip_pixel_ray_pixel(lens_model):
    """pixel -> ray -> pixel returns the same pixel inside the image."""
    camera = make_camera(lens_model)
    pixels = np.array([[80.0, 60.0], [10.0, 15.0], [150.0, 100.0], [40.0, 90.0]])
    back = project_rays(camera, pixels_to_rays(camera, pixels))
    np.testing.assert_allclose(back, pixels, atol=1e-6)


@pytest.mark.parametrize("lens_model", ["fisheye", "pinhole"])
def test_rays_have_length_one(lens_model):
    """pixels_to_rays returns unit vectors, so callers can compare angles directly."""
    rays = pixels_to_rays(make_camera(lens_model), [[20.0, 20.0], [80.0, 60.0]])
    np.testing.assert_allclose(np.linalg.norm(rays, axis=1), 1.0)


@pytest.mark.parametrize("lens_model", ["fisheye", "pinhole"])
def test_one_point_input_gives_one_row(lens_model):
    """A single (x, y, z) or (u, v) works and gives a (1, 2) or (1, 3) array."""
    camera = make_camera(lens_model)
    assert project_rays(camera, (0.0, 0.0, 1.0)).shape == (1, 2)
    assert pixels_to_rays(camera, (80.0, 60.0)).shape == (1, 3)


def test_pinhole_point_behind_the_lens_is_nan():
    """A pinhole camera cannot see on or behind its lens plane: NaN, not a mirrored pixel."""
    pixels = project_rays(make_camera("pinhole"), [[0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])
    assert np.all(np.isnan(pixels))


def test_nan_pixel_gives_nan_ray():
    """A NaN pixel (for example from an earlier failed step) stays NaN, without an error."""
    for lens_model in ("fisheye", "pinhole"):
        rays = pixels_to_rays(make_camera(lens_model), [[np.nan, 3.0]])
        assert np.all(np.isnan(rays))


def test_unknown_lens_model_raises():
    """A lens model we do not support is an error, not a silent guess."""
    camera = make_camera("pinhole")
    camera.lens_model = "orthographic"
    with pytest.raises(ValueError, match="lens_model"):
        project_rays(camera, (0.0, 0.0, 1.0))
    with pytest.raises(ValueError, match="lens_model"):
        pixels_to_rays(camera, (1.0, 1.0))
