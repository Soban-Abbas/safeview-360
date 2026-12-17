"""Tests for scripts/show_birdseye_seam_angle.py on a tiny fake dataset (no real data)."""

import argparse
import importlib.util
import sys
from pathlib import Path

import cv2
import pytest

from fake_dataset import make_fake_dataset

SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts"
SCRIPT_PATH = SCRIPTS_DIR / "show_birdseye_seam_angle.py"

# Small canvas for the fake car: 10 px/m, 12 m x 16 m = 120 x 160 pixels.
CANVAS_CONFIG = {"pixels_per_meter": 10, "x_range_m": [-6, 6], "y_range_m": [-8, 8]}


@pytest.fixture
def script(monkeypatch):
    """Import the script as a module; scripts/ goes on the path for its helper imports."""
    monkeypatch.syspath_prepend(str(SCRIPTS_DIR))
    spec = importlib.util.spec_from_file_location("show_birdseye_seam_angle", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    yield module
    for name in ("show_birdseye_stitch", "show_birdseye_warp", "show_ground_points"):
        sys.modules.pop(name, None)


def _args(tmp_path: Path, out: Path, angle: str) -> list:
    """Command line for the fake dataset with one turned seam."""
    data, config_path, calibration_path, canvas_path = make_fake_dataset(tmp_path, CANVAS_CONFIG)
    args = ["--root", str(data), "--config", str(config_path)]
    args += ["--calibration", str(calibration_path), "--canvas", str(canvas_path)]
    return args + ["--index", "0", "--angles", angle, "--out", str(out)]


def test_parse_angle(script):
    """corner=degrees is read; a wrong corner or number is refused."""
    assert script.parse_angle("front_left=160") == ("front_left", 160.0)
    for text in ("left=10", "front_left", "front_left=abc"):
        with pytest.raises(argparse.ArgumentTypeError):
            script.parse_angle(text)


def test_main_saves_the_images(script, tmp_path, capsys):
    """The overlap image and both side-by-side images are written with the right size."""
    out = tmp_path / "out"
    assert script.main(_args(tmp_path, out, "front_left=160")) == 0
    assert cv2.imread(str(out / "seam_overlap.jpg")).shape == (160, 120, 3)
    assert cv2.imread(str(out / "seam_fixed_vs_moved_0.jpg")).shape == (160, 240, 3)
    assert cv2.imread(str(out / "seam_lines_0.jpg")).shape == (160, 240, 3)
    assert "front_left" in capsys.readouterr().out


def test_main_refuses_an_angle_outside_the_overlap(script, tmp_path, capsys):
    """An angle that is not allowed gives an error message and no images."""
    out = tmp_path / "out"
    assert script.main(_args(tmp_path, out, "front_left=179.9")) == 1
    assert "front_left" in capsys.readouterr().err
    assert not out.exists()


def test_main_refuses_output_inside_repo(script):
    """Images must never be written inside the repo."""
    out = script.REPO_ROOT / "renders_test"
    args = ["--root", "r", "--config", "c", "--calibration", "a.json"]
    args += ["--angles", "front_left=160", "--out", str(out)]
    assert script.main(args) == 1
    assert not out.exists()
