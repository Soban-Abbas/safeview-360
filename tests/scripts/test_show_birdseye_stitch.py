"""Tests for scripts/show_birdseye_stitch.py: helpers and a run on a tiny fake dataset.

The fake dataset (tests/fake_dataset.py) is 4 tiny grey images of frame "1000" plus the
shared fake calibration. The seam config is the repo default. No real dataset is needed.
"""

import importlib.util
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from safeview360.birdseye.canvas import BirdseyeCanvas
from safeview360.birdseye.seam_fixed import seam_config_from_dict
from safeview360.core.types import CameraId

from fake_dataset import make_fake_dataset

SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts"
SCRIPT_PATH = SCRIPTS_DIR / "show_birdseye_stitch.py"

# Small canvas for the fake car: 10 px/m, 12 m x 16 m = 120 x 160 pixels.
CANVAS_CONFIG = {"pixels_per_meter": 10, "x_range_m": [-6, 6], "y_range_m": [-8, 8]}
CANVAS = BirdseyeCanvas(10.0, -6.0, 6.0, -8.0, 8.0)

# Test car 2 m wide, 4 m long, seams on the diagonals.
SEAMS = seam_config_from_dict(
    {
        "blend_width_m": 0.3,
        "corners": {
            "front_right": {"origin_m": [1.0, 2.0], "angle_deg": 45},
            "front_left": {"origin_m": [-1.0, 2.0], "angle_deg": 135},
            "back_left": {"origin_m": [-1.0, -2.0], "angle_deg": 225},
            "back_right": {"origin_m": [1.0, -2.0], "angle_deg": 315},
        },
    }
)


@pytest.fixture
def script(monkeypatch):
    """Import the script as a module; scripts/ goes on the path for its helper imports."""
    monkeypatch.syspath_prepend(str(SCRIPTS_DIR))
    spec = importlib.util.spec_from_file_location("show_birdseye_stitch", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    yield module
    sys.modules.pop("show_ground_points", None)
    sys.modules.pop("show_birdseye_warp", None)


def _value_at(image: np.ndarray, x: float, y: float):
    """Value of the canvas pixel that contains ground point (x, y) on CANVAS."""
    u = int((x - CANVAS.x_min_m) * CANVAS.pixels_per_meter)
    v = int((CANVAS.y_max_m - y) * CANVAS.pixels_per_meter)
    return image[v, u]


def test_distance_to_car_is_zero_inside_and_measured_from_the_outline(script):
    """Inside the 2 x 4 m car 0; 3 m right of its side 3; beyond a corner the diagonal."""
    distance = script.distance_to_car_m(CANVAS, SEAMS)
    assert _value_at(distance, 0.0, 0.0) == 0.0
    assert _value_at(distance, 4.05, 0.05) == pytest.approx(3.05)
    assert _value_at(distance, 0.05, -5.05) == pytest.approx(3.05)
    assert _value_at(distance, 4.05, 6.05) == pytest.approx(np.hypot(3.05, 4.05))


def test_near_side_masks_keep_own_region_inside_the_ring(script):
    """Each mask = that camera's region AND 1.6..5 m from the car."""
    regions = {CameraId.FRONT: np.zeros((160, 120), bool), CameraId.BACK: np.ones((160, 120), bool)}
    distance = script.distance_to_car_m(CANVAS, SEAMS)
    masks = script.near_side_masks(regions, distance, (1.6, 5.0))
    assert not masks[CameraId.FRONT].any()
    ring = (distance >= 1.6) & (distance <= 5.0)
    np.testing.assert_array_equal(masks[CameraId.BACK], ring)


def test_correlation_of_same_inverted_and_flat_images(script):
    """Same image -> 1, inverted -> -1, flat or too few pixels -> NaN."""
    rng = np.random.default_rng(0)
    image = rng.integers(0, 255, (30, 30)).astype(np.uint8)
    mask = np.ones((30, 30), bool)
    assert script.correlation(image, image, mask) == pytest.approx(1.0)
    assert script.correlation(image, 255 - image, mask) == pytest.approx(-1.0)
    assert np.isnan(script.correlation(image, np.zeros_like(image), mask))
    small = np.zeros((30, 30), bool)
    small[:5, :5] = True
    assert np.isnan(script.correlation(image, image, small))


def test_best_shift_finds_a_known_shift(script):
    """Reference = ours moved 2 px right and 1 px down: the search undoes it."""
    rng = np.random.default_rng(1)
    ours = cv2.GaussianBlur(rng.integers(0, 255, (60, 60)).astype(np.uint8), (5, 5), 1.5)
    reference = np.roll(ours, (1, 2), axis=(0, 1))
    mask = np.zeros((60, 60), bool)
    mask[10:50, 10:50] = True
    at_zero, best, shift = script.best_shift_correlation(ours, reference, mask, 3)
    assert best == pytest.approx(1.0) and at_zero < 0.99
    assert shift == (-2, -1)


def test_draw_seams_draws_on_a_copy(script):
    """Seam lines change the copy only, starting at the car corners."""
    image = np.zeros((160, 120, 3), np.uint8)
    drawn = script.draw_seams(image, CANVAS, SEAMS)
    assert image.max() == 0 and drawn.max() > 0
    assert _value_at(drawn, 1.5, 2.5).max() > 0  # on the front-right seam


def test_find_reference_by_timestamp(script, tmp_path):
    """The file named <timestamp>.* is found; another timestamp gives None."""
    (tmp_path / "1000.jpg").write_bytes(b"x")
    assert script.find_reference(tmp_path, 1000) == tmp_path / "1000.jpg"
    assert script.find_reference(tmp_path, 2000) is None


def test_main_refuses_output_inside_repo(script):
    """Images must never be written inside the repo."""
    out = str(script.REPO_ROOT / "renders_test")
    args = ["--root", "r", "--config", "c", "--calibration", "a.json", "--out", out]
    assert script.main(args) == 1
    assert not Path(out).exists()


def test_main_saves_stitch_seams_and_reference(script, tmp_path, capsys):
    """On a tiny fake dataset: stitch, stitch with seams, comparison and one score per camera."""
    data, config_path, calibration_path, canvas_path = make_fake_dataset(tmp_path, CANVAS_CONFIG)
    references = tmp_path / "bev"
    references.mkdir()
    rng = np.random.default_rng(2)
    cv2.imwrite(str(references / "1000.png"), rng.integers(0, 255, (50, 40, 3)).astype(np.uint8))
    out = tmp_path / "out"
    args = ["--root", str(data), "--config", str(config_path), "--calibration"]
    args += [str(calibration_path), "--canvas", str(canvas_path), "--index", "0"]
    args += ["--reference-dir", str(references), "--out", str(out)]
    assert script.main(args) == 0
    assert cv2.imread(str(out / "stitch_0.jpg")).shape == (160, 120, 3)
    assert cv2.imread(str(out / "stitch_seams_0.jpg")).shape == (160, 120, 3)
    assert cv2.imread(str(out / "stitch_vs_reference_0.jpg")).shape == (160, 240, 3)
    printed = capsys.readouterr().out
    for camera_id in CameraId:
        assert f"{camera_id.value:<6} stitch" in printed


def test_draw_point_uses_the_pixel_centre(script):
    """The centre of pixel (0, 0) is ground (-5.95, 7.95) at 10 px/m: point (0, 0) after shift."""
    assert script._ground_to_draw_point(CANVAS, -5.95, 7.95) == (0, 0)
    one = 1 << script.DRAW_SHIFT
    assert script._ground_to_draw_point(CANVAS, -5.85, 7.75) == (one, 2 * one)
