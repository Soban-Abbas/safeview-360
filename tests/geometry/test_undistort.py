"""Tests for geometry/undistort.py, using small fake cameras and synthetic images only.

No dataset is needed. Image sizes are tiny (about 160 x 120) so the tests run fast.
"""

import cv2
import numpy as np
import pytest

from safeview360.calibration.model import CameraCalibration
from safeview360.geometry.undistort import (
    build_undistort_maps,
    output_camera_matrix,
    undistort_image,
)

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
        D=np.array([-0.35, 0.1, 0.0, 0.0, 0.0]),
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


# Row (pixels) of a straight horizontal line in the ideal, distortion-free picture.
# Far from the middle (row 59.5), so the lens bends it clearly in the raw image.
LINE_ROW = 20
# Columns (pixels) the line spans in the ideal picture.
LINE_FIRST_COL = 10
LINE_LAST_COL = 150
# Many points along the line, so the drawn curve in the raw image has no gaps.
LINE_SAMPLES = 3000
# A pixel brighter than this (0..255) after undistorting counts as part of the line.
LINE_THRESHOLD = 60


def draw_raw_line_image(camera: CameraCalibration, K_new: np.ndarray) -> np.ndarray:
    """Synthetic raw (distorted) image of one straight horizontal line.

    The line is defined in the ideal picture of K_new (row LINE_ROW). Each point is turned
    into a 3D ray, then projected with the real lens model, so the raw image shows the
    line as the camera would see it (curved).
    """
    width, height = camera.image_size
    u = np.linspace(LINE_FIRST_COL, LINE_LAST_COL, LINE_SAMPLES)
    x = (u - K_new[0, 2]) / K_new[0, 0]
    y = np.full_like(x, (LINE_ROW - K_new[1, 2]) / K_new[1, 1])
    rays = np.stack([x, y, np.ones_like(x)], axis=1).reshape(-1, 1, 3)
    zero = np.zeros(3)
    if camera.lens_model == "fisheye":
        pixels, _ = cv2.fisheye.projectPoints(rays, zero, zero, camera.K, camera.D)
    else:
        pixels, _ = cv2.projectPoints(rays, zero, zero, camera.K, camera.D)
    image = np.zeros((height, width), dtype=np.uint8)
    cols = np.round(pixels[:, 0, 0]).astype(int)
    rows = np.round(pixels[:, 0, 1]).astype(int)
    inside = (cols >= 0) & (cols < width) & (rows >= 0) & (rows < height)
    image[rows[inside], cols[inside]] = 255
    return image


def line_rows_per_column(image: np.ndarray) -> np.ndarray:
    """Mean row of the bright pixels in each column that has any (one value per column)."""
    rows = []
    for col in range(image.shape[1]):
        bright = np.nonzero(image[:, col] > LINE_THRESHOLD)[0]
        if bright.size:
            rows.append(bright.mean())
    return np.array(rows)


def test_build_undistort_maps_shapes_and_sizes():
    """Maps have the output size (height, width), float32, and remember both sizes."""
    maps = build_undistort_maps(make_fisheye_camera(), output_size=(100, 80))
    assert maps.map_x.shape == (80, 100)
    assert maps.map_y.shape == (80, 100)
    assert maps.map_x.dtype == np.float32
    assert maps.input_size == SMALL_SIZE
    assert maps.output_size == (100, 80)


def test_fisheye_map_matches_lens_model():
    """Each output pixel points to where the fisheye model projects that pixel's ray."""
    camera = make_fisheye_camera()
    maps = build_undistort_maps(camera, focal_scale=0.8)
    for u, v in [(10, 15), (79, 59), (150, 100)]:
        ray = np.linalg.inv(maps.K_new) @ np.array([u, v, 1.0])
        zero = np.zeros(3)
        expected, _ = cv2.fisheye.projectPoints(
            ray.reshape(1, 1, 3), zero, zero, camera.K, camera.D
        )
        assert maps.map_x[v, u] == pytest.approx(expected[0, 0, 0], abs=0.05)
        assert maps.map_y[v, u] == pytest.approx(expected[0, 0, 1], abs=0.05)


@pytest.mark.parametrize("make_camera", [make_fisheye_camera, make_pinhole_camera])
def test_undistort_makes_a_curved_line_straight(make_camera):
    """A straight line, curved by the lens in the raw image, is straight after undistort."""
    camera = make_camera()
    maps = build_undistort_maps(camera)
    raw = draw_raw_line_image(camera, maps.K_new)
    raw_rows = line_rows_per_column(raw)
    # The test means something only if the raw line is really curved (several pixels).
    assert raw_rows.max() - raw_rows.min() > 5
    straight_rows = line_rows_per_column(undistort_image(raw, maps))
    assert straight_rows.size > 100
    assert np.abs(straight_rows - LINE_ROW).max() < 1.0


def test_undistort_image_keeps_colour_and_output_size():
    """A colour image stays colour and gets the output size of the maps."""
    maps = build_undistort_maps(make_fisheye_camera(), output_size=(100, 80))
    image = np.full((SMALL_SIZE[1], SMALL_SIZE[0], 3), 200, dtype=np.uint8)
    result = undistort_image(image, maps)
    assert result.shape == (80, 100, 3)
    assert result[40, 50].tolist() == [200, 200, 200]


def test_undistort_image_rejects_wrong_size():
    """An image of a different size than the calibration gives a clear error."""
    maps = build_undistort_maps(make_fisheye_camera())
    with pytest.raises(ValueError, match="does not match"):
        undistort_image(np.zeros((60, 80), dtype=np.uint8), maps)


def test_build_undistort_maps_rejects_unknown_lens():
    """A lens model we do not know gives a clear error."""
    camera = make_fisheye_camera()
    camera.lens_model = "spherical"
    with pytest.raises(ValueError, match="lens_model"):
        build_undistort_maps(camera)
