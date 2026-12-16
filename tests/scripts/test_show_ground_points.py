"""Tests for scripts/show_ground_points.py: helpers, options and a run on a tiny fake dataset.

The fake dataset is 4 tiny grey images plus a fake calibration (4 cameras tilted down), made
in a temporary folder. No real dataset is needed.
"""

import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from safeview360.calibration.model import CalibrationFile, CameraCalibration
from safeview360.core.types import CameraId
from safeview360.geometry.ground_projection import GroundProjector

SCRIPT_PATH = Path(__file__).resolve().parents[2] / "scripts" / "show_ground_points.py"

# Tiny fake image size (width, height) in pixels.
FAKE_SIZE = (160, 120)


def _load_script():
    """Import scripts/show_ground_points.py as a module (scripts/ is not a package)."""
    spec = importlib.util.spec_from_file_location("show_ground_points", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _front_camera() -> CameraCalibration:
    """Fake fisheye front camera 2.3 m ahead, 0.6 m high, tilted 40 degrees down."""
    pitch = np.radians(40.0)
    c, s = np.cos(pitch), np.sin(pitch)
    T = np.eye(4)
    T[:3, 0] = (1.0, 0.0, 0.0)  # camera x = vehicle right
    T[:3, 1] = (0.0, -s, -c)  # camera y = image down
    T[:3, 2] = (0.0, c, -s)  # camera z = forward and down
    T[:3, 3] = (0.0, 2.3, 0.6)
    return CameraCalibration(
        lens_model="fisheye",
        K=np.array([[41.0, 0.0, 79.5], [0.0, 41.0, 59.5], [0.0, 0.0, 1.0]]),
        D=np.array([0.12, -0.03, 0.007, -0.0013]),
        image_size=FAKE_SIZE,
        T_vehicle_camera=T,
    )


def _make_fake_dataset(root: Path) -> tuple:
    """Write a 1-frame, 4-camera image folder, its config and a fake calibration.

    All four cameras use the same front pose; enough to test that the script runs.
    Returns (dataset_root, config_path, calibration_path).
    """
    data = root / "data"
    folders = {"CamA": "front", "CamB": "back", "CamC": "left", "CamD": "right"}
    for folder in folders:
        image_dir = data / folder / "img"
        image_dir.mkdir(parents=True)
        image = np.full((FAKE_SIZE[1], FAKE_SIZE[0], 3), 128, dtype=np.uint8)
        cv2.imwrite(str(image_dir / "1000.png"), image)
    config_path = root / "sequence.json"
    config = {"camera_folders": folders, "image_subfolder": "img", "image_extensions": [".png"]}
    config_path.write_text(json.dumps(config), encoding="utf-8")
    calibration_path = root / "calibration.json"
    cameras = {cam_id: _front_camera() for cam_id in CameraId}
    CalibrationFile(cameras=cameras).save(calibration_path)
    return data, config_path, calibration_path


def test_parse_points_reads_pairs_and_has_default():
    """ "x,y;x,y" becomes a list of (x, y); None gives the default corner points."""
    script = _load_script()
    assert script.parse_points("3,4; -2.5,1;") == [(3.0, 4.0), (-2.5, 1.0)]
    assert script.parse_points(None) == script.DEFAULT_POINTS_M


def test_parse_points_rejects_bad_point():
    """A point without exactly two numbers is a clear error."""
    script = _load_script()
    with pytest.raises(ValueError, match="x,y"):
        script.parse_points("1,2,3")


def test_grid_lines_mark_the_two_axes():
    """Exactly two grid lines (X = 0 and Y = 0) are marked as axes."""
    script = _load_script()
    lines = script.grid_lines()
    assert sum(1 for _, is_axis in lines if is_axis) == 2
    assert all(points.shape[1] == 2 for points, _ in lines)


def test_draw_ground_line_skips_nan_pieces():
    """Pieces touching a NaN point are not drawn; the others are."""
    script = _load_script()
    image = np.zeros((50, 50, 3), dtype=np.uint8)
    pixels = np.array([[5.0, 5.0], [5.0, 20.0], [np.nan, np.nan], [40.0, 40.0]])
    script.draw_ground_line(image, pixels, (255, 255, 255))
    assert image[12, 5].max() > 0  # first piece drawn
    assert image[40, 40].max() == 0  # the piece after NaN is not drawn


def test_draw_camera_marks_seen_points_only():
    """A point in front of the camera is drawn and reported; one behind it is not."""
    script = _load_script()
    projector = GroundProjector(CalibrationFile(cameras={CameraId.FRONT: _front_camera()}))
    image = np.zeros((FAKE_SIZE[1], FAKE_SIZE[0], 3), dtype=np.uint8)
    drawn, seen = script.draw_camera(image, projector, CameraId.FRONT, [(0.0, 4.0), (0.0, 0.0)])
    assert list(seen) == ["A"]
    assert drawn.max() > 0
    assert image.max() == 0  # input image unchanged


def test_main_refuses_output_inside_repo():
    """Images must never be written inside the repo."""
    script = _load_script()
    out = str(script.REPO_ROOT / "renders_test")
    args = ["--root", "r", "--config", "c", "--calibration", "a.json", "--out", out]
    assert script.main(args) == 1
    assert not Path(out).exists()


def test_main_saves_images_per_camera_and_overview(tmp_path):
    """On a tiny fake dataset, one JPEG per camera and a 2 x 2 overview are written."""
    script = _load_script()
    data, config_path, calibration_path = _make_fake_dataset(tmp_path)
    out = tmp_path / "out"
    args = ["--root", str(data), "--config", str(config_path)]
    args += ["--calibration", str(calibration_path), "--index", "0", "--out", str(out)]
    assert script.main(args) == 0
    for cam_id in CameraId:
        saved = cv2.imread(str(out / f"ground_{cam_id.value}_0.jpg"))
        assert saved.shape == (FAKE_SIZE[1], FAKE_SIZE[0], 3)
    overview = cv2.imread(str(out / "ground_overview_0.jpg"))
    assert overview.shape == (2 * FAKE_SIZE[1], 2 * FAKE_SIZE[0], 3)
