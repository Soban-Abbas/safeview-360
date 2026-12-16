"""Tests for geometry/ground_projection.py (GroundProjector), with fake calibrations only.

Cases: a hand-checked camera looking straight down, round trips for fisheye and pinhole,
and the "no answer" cases (above the horizon, behind the camera, outside the image).
"""

import numpy as np
import pytest

from safeview360.calibration.model import CalibrationFile, CameraCalibration
from safeview360.core.types import CameraId
from safeview360.geometry.ground_projection import GroundProjector

# Small fake image size (width, height) in pixels.
SMALL_SIZE = (160, 120)

# Fake lenses for the small image.
FISHEYE_K = np.array([[41.0, 0.0, 79.5], [0.0, 41.0, 59.5], [0.0, 0.0, 1.0]])
FISHEYE_D = np.array([0.12, -0.03, 0.007, -0.0013])
PINHOLE_K = np.array([[100.0, 0.0, 80.0], [0.0, 100.0, 60.0], [0.0, 0.0, 1.0]])
PINHOLE_D = np.array([-0.2, 0.05, 0.0, 0.0, 0.0])

# Round trip must match within this many meters (pure math, so it can be very small).
ROUND_TRIP_TOLERANCE_M = 1e-6


def pose(x_axis, y_axis, z_axis, position) -> np.ndarray:
    """T_vehicle_camera from the camera axes written in the vehicle frame and its position."""
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2] = x_axis, y_axis, z_axis
    T[:3, 3] = position
    return T


def tilted_pose(yaw_axes, pitch_down_rad: float, position) -> np.ndarray:
    """Camera looking out along `forward` and tilted down by pitch_down_rad.

    yaw_axes = (right, forward) unit vectors on the ground for this camera.
    """
    right, forward = np.asarray(yaw_axes[0], float), np.asarray(yaw_axes[1], float)
    up = np.array([0.0, 0.0, 1.0])
    c, s = np.cos(pitch_down_rad), np.sin(pitch_down_rad)
    z_axis = c * forward - s * up  # viewing direction, pointing down
    y_axis = -s * forward - c * up  # image "down"
    return pose(right, y_axis, z_axis, position)


def four_cameras(lens_model: str) -> CalibrationFile:
    """A fake car with 4 cameras tilted 40 degrees down (like real surround cameras)."""
    K, D = (FISHEYE_K, FISHEYE_D) if lens_model == "fisheye" else (PINHOLE_K, PINHOLE_D)
    pitch = np.radians(40.0)
    layout = {
        CameraId.FRONT: (((1, 0, 0), (0, 1, 0)), (0.0, 2.3, 0.6)),
        CameraId.BACK: (((-1, 0, 0), (0, -1, 0)), (0.0, -2.3, 0.9)),
        CameraId.LEFT: (((0, 1, 0), (-1, 0, 0)), (-0.95, 0.9, 1.0)),
        CameraId.RIGHT: (((0, -1, 0), (1, 0, 0)), (0.95, 0.9, 1.0)),
    }
    cameras = {
        camera_id: CameraCalibration(lens_model, K, D, SMALL_SIZE, tilted_pose(axes, pitch, pos))
        for camera_id, (axes, pos) in layout.items()
    }
    calibration = CalibrationFile(cameras=cameras)
    calibration.validate()
    return calibration


def straight_down_pinhole() -> GroundProjector:
    """Front camera 2 m above the car centre, looking straight down, no distortion.

    Camera x = vehicle right, camera y (image down) = vehicle backward, camera z = down.
    So the ground point (x, y) is seen at u = 80 + 100 * x / 2, v = 60 - 100 * y / 2.
    """
    T = pose((1, 0, 0), (0, -1, 0), (0, 0, -1), (0.0, 0.0, 2.0))
    camera = CameraCalibration("pinhole", PINHOLE_K, np.zeros(5), SMALL_SIZE, T)
    return GroundProjector(CalibrationFile(cameras={CameraId.FRONT: camera}))


def test_straight_down_values_checked_by_hand():
    """Both directions give the hand-computed numbers of the docstring above."""
    projector = straight_down_pinhole()
    assert projector.ground_to_pixel(CameraId.FRONT, (0.5, 0.0)) == pytest.approx((105.0, 60.0))
    assert projector.ground_to_pixel(CameraId.FRONT, (0.0, 1.0)) == pytest.approx((80.0, 10.0))
    assert projector.pixel_to_ground(CameraId.FRONT, (105.0, 60.0)) == pytest.approx((0.5, 0.0))
    assert projector.pixel_to_ground(CameraId.FRONT, (80.0, 10.0)) == pytest.approx((0.0, 1.0))


def test_level_right_camera_values_checked_by_hand():
    """Right camera at (0.95, 0.9, 1.0) looking level out to the right, no distortion.

    Axes in the vehicle frame: camera x = (0, -1, 0) (backward), camera y = (0, 0, -1)
    (down), camera z = (1, 0, 0) (right). R is not symmetric and the camera is off-centre,
    so mixing up R and R^T or forgetting the position offset fails this test.
    Ground point (X, Y): p_camera = R^T (p - t) = (0.9 - Y, 1.0, X - 0.95), so
    u = 80 + 100 (0.9 - Y) / (X - 0.95) and v = 60 + 100 / (X - 0.95).
    - (2.95, 0.9): u = 80, v = 110.
    - (3.45, 0.4): u = 80 + 100 * 0.5 / 2.5 = 100, v = 60 + 100 / 2.5 = 100.
    """
    T = pose((0, -1, 0), (0, 0, -1), (1, 0, 0), (0.95, 0.9, 1.0))
    camera = CameraCalibration("pinhole", PINHOLE_K, np.zeros(5), SMALL_SIZE, T)
    projector = GroundProjector(CalibrationFile(cameras={CameraId.RIGHT: camera}))
    right = CameraId.RIGHT
    assert projector.ground_to_pixel(right, (2.95, 0.9)) == pytest.approx((80.0, 110.0))
    assert projector.ground_to_pixel(right, (3.45, 0.4)) == pytest.approx((100.0, 100.0))
    assert projector.pixel_to_ground(right, (80.0, 110.0)) == pytest.approx((2.95, 0.9))
    assert projector.pixel_to_ground(right, (100.0, 100.0)) == pytest.approx((3.45, 0.4))


@pytest.mark.parametrize("lens_model", ["fisheye", "pinhole"])
@pytest.mark.parametrize("camera_id", list(CameraId))
def test_round_trip_ground_pixel_ground(lens_model, camera_id):
    """ground -> pixel -> ground gives the same point for every point the camera sees."""
    projector = GroundProjector(four_cameras(lens_model))
    grid = np.array([[x, y] for x in np.arange(-6, 6.1, 0.25) for y in np.arange(-8, 8.1, 0.25)])
    pixels = projector.ground_to_pixels(camera_id, grid)
    seen = ~np.isnan(pixels[:, 0])
    assert seen.sum() >= 20  # the fake camera sees a good part of the grid
    back = projector.pixels_to_ground(camera_id, pixels[seen])
    np.testing.assert_allclose(back, grid[seen], atol=ROUND_TRIP_TOLERANCE_M)


def test_fisheye_sees_ground_more_than_90_degrees_off_axis():
    """A fisheye sees past its lens plane; that ground point must still round-trip.

    Front camera tilted 60 degrees down: the ground point 1.5 m behind the lens is 98
    degrees off-axis (camera z < 0), still inside the lens limit (about 117 degrees).
    A larger image (320 x 240) is used so that the pixel is on the picture.
    """
    T = tilted_pose(((1, 0, 0), (0, 1, 0)), np.radians(60.0), (0.0, 2.3, 0.6))
    K = np.array([[41.0, 0.0, 159.5], [0.0, 41.0, 119.5], [0.0, 0.0, 1.0]])
    camera = CameraCalibration("fisheye", K, FISHEYE_D, (320, 240), T)
    projector = GroundProjector(CalibrationFile(cameras={CameraId.FRONT: camera}))
    point = (0.0, 0.8)
    point_camera = np.linalg.inv(T) @ np.array([0.0, 0.8, 0.0, 1.0])
    assert point_camera[2] < 0  # really behind the lens plane
    pixel = projector.ground_to_pixel(CameraId.FRONT, point)
    assert pixel is not None
    back = projector.pixel_to_ground(CameraId.FRONT, pixel)
    assert back == pytest.approx(point, abs=ROUND_TRIP_TOLERANCE_M)


def test_pinhole_ground_point_past_the_lens_fold_gives_none():
    """Strong barrel lens (k1 = -0.3), camera 1 m high looking straight down.

    The formula folds back at undistorted radius 1 (ground x = 1 m). Before the fold the
    pixel moves right as x grows; past it the formula would put x = 2 m LEFT of the centre,
    inside the image. That wrong pixel must be None instead.
    """
    T = pose((1, 0, 0), (0, -1, 0), (0, 0, -1), (0.0, 0.0, 1.0))
    D = np.array([-0.3, 0.0, 0.0, 0.0, 0.0])
    camera = CameraCalibration("pinhole", PINHOLE_K, D, SMALL_SIZE, T)
    projector = GroundProjector(CalibrationFile(cameras={CameraId.FRONT: camera}))
    u, _ = projector.ground_to_pixel(CameraId.FRONT, (0.8, 0.0))
    assert u == pytest.approx(80.0 + 100.0 * 0.8 * (1 - 0.3 * 0.64))  # 144.64, right of centre
    assert projector.ground_to_pixel(CameraId.FRONT, (2.0, 0.0)) is None
    assert projector.ground_to_pixel(CameraId.FRONT, (2.0, 0.0), allow_outside_image=True) is None


def test_pixel_above_the_horizon_gives_none():
    """A level front camera: rows above the image centre look at the sky, so no ground point."""
    T = pose((1, 0, 0), (0, 0, -1), (0, 1, 0), (0.0, 2.3, 0.6))  # level, from the B1 example
    camera = CameraCalibration("fisheye", FISHEYE_K, FISHEYE_D, SMALL_SIZE, T)
    projector = GroundProjector(CalibrationFile(cameras={CameraId.FRONT: camera}))
    assert projector.pixel_to_ground(CameraId.FRONT, (79.5, 20.0)) is None  # above horizon
    assert projector.pixel_to_ground(CameraId.FRONT, (79.5, 59.5)) is None  # on the horizon
    below = projector.pixel_to_ground(CameraId.FRONT, (79.5, 100.0))
    assert below is not None and below[1] > 2.3  # in front of the camera, on the ground


def test_ground_point_behind_the_camera_gives_none():
    """The car centre is behind the front camera: None, even when outside pixels are allowed."""
    projector = GroundProjector(four_cameras("pinhole"))
    assert projector.ground_to_pixel(CameraId.FRONT, (0.0, 0.0)) is None
    assert projector.ground_to_pixel(CameraId.FRONT, (0.0, 0.0), allow_outside_image=True) is None


def test_ground_point_outside_the_image():
    """A far-sideways point lands off the picture: None by default, a pixel if allowed."""
    projector = GroundProjector(four_cameras("pinhole"))
    point = (4.0, 3.0)  # far to the right of the front camera's narrow view
    assert projector.ground_to_pixel(CameraId.FRONT, point) is None
    u, _ = projector.ground_to_pixel(CameraId.FRONT, point, allow_outside_image=True)
    assert u > SMALL_SIZE[0]


def test_pixel_outside_the_image_gives_none():
    """A pixel that is not on the image is not a real observation: no ground point."""
    projector = straight_down_pinhole()
    assert projector.pixel_to_ground(CameraId.FRONT, (-5.0, 60.0)) is None
    assert projector.pixel_to_ground(CameraId.FRONT, (80.0, 500.0)) is None


def test_array_version_marks_only_bad_rows():
    """In a batch, good pixels get numbers and bad ones (above horizon, NaN) get NaN rows."""
    projector = GroundProjector(four_cameras("fisheye"))
    pixels = np.array([[79.5, 110.0], [79.5, 2.0], [np.nan, 50.0]])
    ground = projector.pixels_to_ground(CameraId.FRONT, pixels)
    assert ground.shape == (3, 2)
    assert np.all(np.isfinite(ground[0]))
    assert np.all(np.isnan(ground[1:]))


def test_camera_below_ground_is_an_error():
    """A camera at or under the ground cannot see it: clear error when building the projector."""
    T = pose((1, 0, 0), (0, -1, 0), (0, 0, -1), (0.0, 0.0, -0.1))
    camera = CameraCalibration("pinhole", PINHOLE_K, np.zeros(5), SMALL_SIZE, T)
    with pytest.raises(ValueError, match="not above the ground"):
        GroundProjector(CalibrationFile(cameras={CameraId.FRONT: camera}))


def test_unknown_camera_is_an_error():
    """Asking for a camera that is not in the calibration names the missing camera."""
    projector = straight_down_pinhole()
    with pytest.raises(KeyError, match="back"):
        projector.pixel_to_ground(CameraId.BACK, (80.0, 60.0))
