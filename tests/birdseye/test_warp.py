"""Tests for birdseye/warp.py (ground warp onto the bird's-eye canvas), fake calibrations only.

Cases: hand-checked map numbers for a camera looking straight down, every camera placing a
synthetic ground pattern at the right canvas place (fisheye and pinhole), empty pixels where
a camera cannot see, and input checks.
"""

import numpy as np
import pytest

from safeview360.birdseye import warp
from safeview360.birdseye.canvas import BirdseyeCanvas
from safeview360.birdseye.warp import build_ground_warp_maps, warp_to_canvas
from safeview360.calibration.model import CalibrationFile, CameraCalibration
from safeview360.core.types import CameraId
from safeview360.geometry.ground_projection import GroundProjector

from fake_calibration import PINHOLE_K, SMALL_SIZE, four_cameras, pose

# Canvas for the fake car (cameras at most 2.3 m from the centre): 20 px/m, 12 m x 16 m.
CAR_CANVAS = BirdseyeCanvas(20.0, -6.0, 6.0, -8.0, 8.0)

# Allowed mean colour difference (0..255) between the warped pattern and the true pattern.
# Interpolation separates them a little (more far away, where one raw pixel covers a lot of
# ground); a wrong place (flipped, shifted, wrong camera) gives a mean of 50 or more.
MEAN_COLOUR_TOLERANCE = 3.0

# Map round trip (raw pixel of a canvas pixel -> ground) must hit the canvas pixel's ground
# point within this many meters. The maps are float32, so not exact; 1 mm is far below a
# canvas pixel (5 cm here).
MAP_ROUND_TRIP_TOLERANCE_M = 1e-3


def straight_down_front_camera() -> CalibrationFile:
    """Front camera 2 m above the car centre, looking straight down, no distortion.

    Camera x = vehicle right, camera y (image down) = vehicle backward, camera z = down.
    Ground point (x, y) is seen at raw pixel u = 80 + 100 * x / 2, v = 60 - 100 * y / 2.
    """
    T = pose((1, 0, 0), (0, -1, 0), (0, 0, -1), (0.0, 0.0, 2.0))
    camera = CameraCalibration("pinhole", PINHOLE_K, np.zeros(5), SMALL_SIZE, T)
    return CalibrationFile(cameras={CameraId.FRONT: camera})


def ground_pattern(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """A smooth colour pattern painted on the ground, different along X and Y.

    Blue changes with X, green with Y, red is fixed. Not symmetric, so a left/right or
    front/back mix-up gives very different colours. Output: float array (..., 3) in 0..255.
    """
    blue = 128 + 100 * np.sin(1.3 * x + 0.2)
    green = 128 + 100 * np.sin(0.9 * y + 0.4)
    red = np.full_like(x, 60.0)
    return np.stack([blue, green, red], axis=-1)


def render_raw_image(calibration: CalibrationFile, camera_id: CameraId) -> np.ndarray:
    """Fake raw camera image of the painted ground: each pixel shows the ground it looks at.

    Pixels that do not see the ground (sky) are 0. Output: uint8 (height, width, 3).
    """
    width, height = calibration.cameras[camera_id].image_size
    u, v = np.meshgrid(np.arange(width, dtype=float), np.arange(height, dtype=float))
    pixels = np.stack([u.ravel(), v.ravel()], axis=1)
    ground = GroundProjector(calibration).pixels_to_ground(camera_id, pixels)
    colours = ground_pattern(ground[:, 0], ground[:, 1])
    colours[np.isnan(ground[:, 0])] = 0
    return np.round(colours).astype(np.uint8).reshape(height, width, 3)


def test_straight_down_maps_checked_by_hand():
    """Canvas 25 px/m over X -1.6..1.6, Y -1.2..1.2 (80 x 60 pixels).

    Canvas pixel (uc, vc) shows ground x = -1.6 + (uc + 0.5) / 25, y = 1.2 - (vc + 0.5) / 25.
    Raw u = 80 + 50 x = 2 uc + 1 and raw v = 60 - 50 y = 2 vc + 1. All of it is on the image.
    """
    canvas = BirdseyeCanvas(25.0, -1.6, 1.6, -1.2, 1.2)
    maps = build_ground_warp_maps(straight_down_front_camera(), canvas)[CameraId.FRONT]
    uc, vc = np.meshgrid(np.arange(80), np.arange(60))
    assert maps.canvas_size == (80, 60) and maps.input_size == SMALL_SIZE
    np.testing.assert_allclose(maps.map_x, 2 * uc + 1, atol=1e-4)
    np.testing.assert_allclose(maps.map_y, 2 * vc + 1, atol=1e-4)
    assert maps.valid.all()


def test_straight_down_image_is_scaled_not_flipped():
    """A bright raw pixel at the front-right of the camera lands front-right on the canvas.

    Raw pixel (121, 21) = ground x = (121 - 80) / 50 = 0.82, y = (60 - 21) / 50 = 0.78, which
    is canvas pixel uc = (121 - 1) / 2 = 60 (right half), vc = (21 - 1) / 2 = 10 (top half).
    """
    canvas = BirdseyeCanvas(25.0, -1.6, 1.6, -1.2, 1.2)
    maps = build_ground_warp_maps(straight_down_front_camera(), canvas)[CameraId.FRONT]
    raw = np.zeros((SMALL_SIZE[1], SMALL_SIZE[0]), dtype=np.uint8)
    raw[21, 121] = 255
    warped = warp_to_canvas(raw, maps)
    assert warped.shape == (60, 80)
    assert np.unravel_index(np.argmax(warped), warped.shape) == (10, 60)


@pytest.mark.parametrize("lens_model", ["fisheye", "pinhole"])
@pytest.mark.parametrize("camera_id", list(CameraId))
def test_every_camera_puts_the_ground_in_the_right_place(lens_model, camera_id):
    """Warped fake image of a painted ground = the painted pattern at each canvas pixel."""
    calibration = four_cameras(lens_model)
    maps = build_ground_warp_maps(calibration, CAR_CANVAS)[camera_id]
    warped = warp_to_canvas(render_raw_image(calibration, camera_id), maps).astype(float)
    X, Y = CAR_CANVAS.pixel_centres_to_ground()
    # Skip canvas pixels whose raw pixel is next to the sky (interpolation mixes in black).
    inner = _away_from_sky(calibration, camera_id, maps)
    assert inner.sum() >= 200  # the camera fills a good part of the canvas
    error = np.abs(warped - ground_pattern(X, Y))[inner]
    assert error.mean() < MEAN_COLOUR_TOLERANCE


@pytest.mark.parametrize("lens_model", ["fisheye", "pinhole"])
@pytest.mark.parametrize("camera_id", list(CameraId))
def test_maps_point_at_the_raw_pixel_that_sees_the_canvas_ground(lens_model, camera_id):
    """For every valid canvas pixel, its raw pixel looks back at the same ground point."""
    calibration = four_cameras(lens_model)
    maps = build_ground_warp_maps(calibration, CAR_CANVAS)[camera_id]
    X, Y = CAR_CANVAS.pixel_centres_to_ground()
    raw_pixels = np.stack([maps.map_x[maps.valid], maps.map_y[maps.valid]], axis=1)
    ground = GroundProjector(calibration).pixels_to_ground(camera_id, raw_pixels)
    expected = np.stack([X[maps.valid], Y[maps.valid]], axis=1)
    np.testing.assert_allclose(ground, expected, atol=MAP_ROUND_TRIP_TOLERANCE_M)


def test_each_camera_covers_its_own_side_only():
    """Front sees ahead, back behind, left left, right right; the front not behind the car."""
    maps = build_ground_warp_maps(four_cameras("fisheye"), CAR_CANVAS)
    checks = {
        CameraId.FRONT: (0.0, 4.0),
        CameraId.BACK: (0.0, -4.5),
        CameraId.LEFT: (-3.0, 0.9),
        CameraId.RIGHT: (3.0, 0.9),
    }
    for camera_id, point in checks.items():
        u, v = _canvas_pixel(point)
        assert maps[camera_id].valid[v, u], camera_id
    u, v = _canvas_pixel((0.0, -4.5))
    assert not maps[CameraId.FRONT].valid[v, u]


def test_unseen_canvas_pixels_stay_black():
    """Even from an all-white raw image, pixels the camera cannot see are 0."""
    maps = build_ground_warp_maps(four_cameras("pinhole"), CAR_CANVAS)[CameraId.FRONT]
    white = np.full((SMALL_SIZE[1], SMALL_SIZE[0], 3), 255, dtype=np.uint8)
    warped = warp_to_canvas(white, maps)
    assert not maps.valid.all()
    assert np.all(warped[~maps.valid] == 0)
    assert np.all(warped[maps.valid] == 255)


def test_batches_give_the_same_maps(monkeypatch):
    """Building the maps in small batches gives exactly the same result."""
    calibration = four_cameras("fisheye")
    whole = build_ground_warp_maps(calibration, CAR_CANVAS)[CameraId.LEFT]
    monkeypatch.setattr(warp, "POINTS_PER_BATCH", 1000)
    batched = build_ground_warp_maps(calibration, CAR_CANVAS)[CameraId.LEFT]
    np.testing.assert_array_equal(whole.map_x, batched.map_x)
    np.testing.assert_array_equal(whole.valid, batched.valid)


def test_wrong_image_size_is_an_error():
    """A frame that is not the calibrated size gives a clear error naming the camera."""
    maps = build_ground_warp_maps(four_cameras("pinhole"), CAR_CANVAS)[CameraId.BACK]
    with pytest.raises(ValueError, match="back"):
        warp_to_canvas(np.zeros((60, 80, 3), dtype=np.uint8), maps)


def _canvas_pixel(point) -> tuple:
    """Canvas pixel (u, v) whose centre is nearest to ground point (x, y) on CAR_CANVAS."""
    x, y = point
    scale = CAR_CANVAS.pixels_per_meter
    u = int(np.floor((x - CAR_CANVAS.x_min_m) * scale))
    v = int(np.floor((CAR_CANVAS.y_max_m - y) * scale))
    return u, v


def _away_from_sky(calibration, camera_id, maps) -> np.ndarray:
    """Valid canvas pixels whose raw pixel and its neighbours all see the ground.

    Why: bilinear interpolation next to a sky pixel (painted 0) mixes black into the colour,
    which is correct behaviour but not what this test is about.
    """
    raw = render_raw_image(calibration, camera_id)
    sky = np.all(raw == 0, axis=2)
    height, width = sky.shape
    u0 = np.clip(np.floor(maps.map_x).astype(int), 0, width - 1)
    v0 = np.clip(np.floor(maps.map_y).astype(int), 0, height - 1)
    u1, v1 = np.minimum(u0 + 1, width - 1), np.minimum(v0 + 1, height - 1)
    near_sky = sky[v0, u0] | sky[v0, u1] | sky[v1, u0] | sky[v1, u1]
    return maps.valid & ~near_sky
