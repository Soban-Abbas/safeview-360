"""Tests for geometry/undistort.py, using small fake cameras and synthetic images only.

No dataset is needed. Image sizes are tiny (about 160 x 120) so the tests run fast.
"""

import numpy as np
import pytest

from safeview360.calibration.model import CameraCalibration
from safeview360.geometry.undistort import output_camera_matrix

# Small fake image size (width, height) in pixels.
SMALL_SIZE = (160, 120)


def make_fisheye_camera() -> CameraCalibration:
    """A small fake fisheye camera with real-looking distortion (scaled from the dataset)."""
    return CameraCalibration(
        lens_model="fisheye",
        K=np.array([[41.0, 0.0, 79.5], [0.0, 41.0, 59.5], [0.0, 0.0, 1.0]]),
        D=np.array([0.12, -0.03, 0.007, -0.0013]),
        image_size=SMALL_SIZE,
        T_vehicle_camera=np.eye(4),
    )


def make_pinhole_camera() -> CameraCalibration:
    """A small fake normal (pinhole) camera with barrel distortion."""
    return CameraCalibration(
        lens_model="pinhole",
        K=np.array([[90.0, 0.0, 80.0], [0.0, 90.0, 60.0], [0.0, 0.0, 1.0]]),
        D=np.array([-0.25, 0.06, 0.0, 0.0, 0.0]),
        image_size=SMALL_SIZE,
        T_vehicle_camera=np.eye(4),
    )


def test_output_camera_matrix_scales_focal_and_centres():
    """fx, fy are multiplied by focal_scale; the principal point is the image middle."""
    K_new = output_camera_matrix(make_fisheye_camera(), focal_scale=0.5)
    assert K_new[0, 0] == pytest.approx(20.5)
    assert K_new[1, 1] == pytest.approx(20.5)
    assert K_new[0, 2] == pytest.approx(79.5)
    assert K_new[1, 2] == pytest.approx(59.5)
    assert K_new[2].tolist() == [0.0, 0.0, 1.0]


def test_output_camera_matrix_uses_output_size():
    """A different output size moves the principal point to that image's middle."""
    K_new = output_camera_matrix(make_fisheye_camera(), output_size=(200, 100))
    assert K_new[0, 2] == pytest.approx(99.5)
    assert K_new[1, 2] == pytest.approx(49.5)


@pytest.mark.parametrize("scale", [0.0, -1.0])
def test_output_camera_matrix_rejects_bad_focal_scale(scale):
    """A zero or negative zoom makes no sense and must give a clear error."""
    with pytest.raises(ValueError, match="focal_scale"):
        output_camera_matrix(make_fisheye_camera(), focal_scale=scale)
