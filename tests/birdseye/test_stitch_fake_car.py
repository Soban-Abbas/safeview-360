"""End-to-end stitch tests on the shared fake car: warp maps -> seam regions -> weights -> stitch.

Synthetic images only: each camera either shows one flat colour (to see which camera fills
which pixel) or the painted ground pattern (to see that the stitched picture is right).
"""

import numpy as np
import pytest

from safeview360.birdseye.blend import build_stitch_weights, stitch
from safeview360.birdseye.canvas import BirdseyeCanvas
from safeview360.birdseye.seam_fixed import camera_regions, seam_config_from_dict
from safeview360.birdseye.warp import build_ground_warp_maps, warp_to_canvas
from safeview360.core.types import CameraId

from fake_calibration import SMALL_SIZE, four_cameras
from painted_ground import away_from_sky, ground_pattern, render_raw_image

# Canvas for the fake car (cameras at most 2.3 m from the centre): 20 px/m, 12 m x 16 m.
CANVAS = BirdseyeCanvas(20.0, -6.0, 6.0, -8.0, 8.0)

# Seams for the fake car: corners at x = +-0.95 m, y = +-2.3 m (where its cameras sit),
# seams on the 45 degree diagonals, band 0.3 m.
SEAMS = seam_config_from_dict(
    {
        "blend_width_m": 0.3,
        "corners": {
            "front_right": {"origin_m": [0.95, 2.3], "angle_deg": 45},
            "front_left": {"origin_m": [-0.95, 2.3], "angle_deg": 135},
            "back_left": {"origin_m": [-0.95, -2.3], "angle_deg": 225},
            "back_right": {"origin_m": [0.95, -2.3], "angle_deg": 315},
        },
    }
)

# One flat, non-black colour per camera (blue, green, red order as in OpenCV).
FLAT_COLOURS = {
    CameraId.FRONT: (200, 40, 40),
    CameraId.BACK: (40, 200, 40),
    CameraId.LEFT: (40, 40, 200),
    CameraId.RIGHT: (200, 200, 40),
}

# Allowed mean colour difference (0..255) between the stitched painted ground and the true
# pattern. Same reason as in test_warp.py: interpolation, a little more far away. A camera
# in the wrong place gives a mean of 50 or more.
MEAN_COLOUR_TOLERANCE = 3.0


@pytest.fixture(scope="module")
def setup():
    """Calibration, warp maps and stitch weights of the fake fisheye car (built once)."""
    calibration = four_cameras("fisheye")
    maps = build_ground_warp_maps(calibration, CANVAS)
    regions = camera_regions(SEAMS, CANVAS)
    valid = {camera_id: camera_maps.valid for camera_id, camera_maps in maps.items()}
    weights = build_stitch_weights(regions, valid, SEAMS.blend_width_m, CANVAS.pixels_per_meter)
    return calibration, maps, weights


def _flat_stitch(maps, weights) -> np.ndarray:
    """Stitch of raw images that are each one flat colour (FLAT_COLOURS)."""
    width, height = SMALL_SIZE
    warped = {}
    for camera_id, colour in FLAT_COLOURS.items():
        raw = np.empty((height, width, 3), np.uint8)
        raw[:] = colour
        warped[camera_id] = warp_to_canvas(raw, maps[camera_id])
    return stitch(warped, weights)


def _pixel(x: float, y: float) -> tuple:
    """(row, column) of the canvas pixel that contains ground point (x, y)."""
    u = int((x - CANVAS.x_min_m) * CANVAS.pixels_per_meter)
    v = int((CANVAS.y_max_m - y) * CANVAS.pixels_per_meter)
    return v, u


@pytest.mark.parametrize(
    "point, camera_id",
    [
        ((0.0, 4.0), CameraId.FRONT),
        ((1.5, 3.5), CameraId.FRONT),  # front side of the front-right seam
        ((0.0, -4.5), CameraId.BACK),
        ((-3.0, 0.9), CameraId.LEFT),
        ((-2.5, 2.6), CameraId.LEFT),  # left side of the front-left seam
        ((3.0, 0.9), CameraId.RIGHT),
        ((2.5, -2.6), CameraId.RIGHT),  # right side of the back-right seam
    ],
)
def test_each_seam_region_comes_from_the_right_camera(setup, point, camera_id):
    """Outside the bands a pixel is exactly the colour of the camera that owns it."""
    _, maps, weights = setup
    result = _flat_stitch(maps, weights)
    assert maps[camera_id].valid[_pixel(*point)]
    assert tuple(result[_pixel(*point)]) == FLAT_COLOURS[camera_id]


def test_no_black_holes_where_a_camera_sees_the_ground(setup):
    """Every pixel some camera sees is filled; pixels no camera sees stay black."""
    _, maps, weights = setup
    result = _flat_stitch(maps, weights)
    seen = np.zeros(result.shape[:2], bool)
    for camera_maps in maps.values():
        seen |= camera_maps.valid
    assert seen.mean() > 0.5  # most of the canvas is seen
    assert (result[seen].max(axis=1) >= 40).all()
    assert (result[~seen] == 0).all()


def test_weights_add_up_to_one_where_seen_and_respect_valid(setup):
    """Weights sum to 1 where any camera sees, and are 0 where their camera does not."""
    _, maps, weights = setup
    total = sum(weights.values())
    seen = np.zeros(total.shape, bool)
    for camera_id, camera_maps in maps.items():
        assert (weights[camera_id][~camera_maps.valid] == 0).all()
        seen |= camera_maps.valid
    np.testing.assert_allclose(total[seen], 1.0, atol=1e-5)
    assert (total[~seen] == 0).all()


def test_blend_is_smooth_across_a_seam(setup):
    """Across the front-right seam the front weight falls from 1 to 0 within about the band.

    The walk from (0.4, 5.3) to (3.4, 2.3) is perpendicular to the seam y = x + 1.35 and
    crosses it once at (2.175, 3.525); no step between neighbouring samples is a jump.
    """
    _, _, weights = setup
    samples = np.linspace(0.0, 1.0, 400)
    start, end = np.array([0.4, 5.3]), np.array([3.4, 2.3])
    front = np.array(
        [weights[CameraId.FRONT][_pixel(*(start + s * (end - start)))] for s in samples]
    )
    assert front[0] == 1.0 and front[-1] == 0.0
    mixed = (front > 0) & (front < 1)
    # The walk is 4.2 m long over 400 samples; the band 0.3 m wide covers ~30 samples.
    assert 10 <= mixed.sum() <= 60
    assert np.abs(np.diff(front)).max() < 0.25


def test_stitched_painted_ground_matches_the_pattern(setup):
    """Stitching fake images of a painted ground gives the painted pattern back.

    Only canvas pixels where every camera with weight is away from its sky edge are checked
    (interpolation next to the sky mixes in black, which is not what this test is about).
    """
    calibration, maps, weights = setup
    warped = {
        camera_id: warp_to_canvas(render_raw_image(calibration, camera_id), maps[camera_id])
        for camera_id in maps
    }
    result = stitch(warped, weights).astype(float)
    clean = np.ones(result.shape[:2], bool)
    for camera_id, camera_maps in maps.items():
        clean &= (weights[camera_id] == 0) | away_from_sky(calibration, camera_id, camera_maps)
    clean &= sum(weights.values()) > 0
    assert clean.mean() > 0.4
    X, Y = CANVAS.pixel_centres_to_ground()
    error = np.abs(result - ground_pattern(X, Y))[clean]
    assert error.mean() < MEAN_COLOUR_TOLERANCE
