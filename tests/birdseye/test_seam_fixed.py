"""Tests for birdseye/seam_fixed.py: seam config loading and checks, and camera regions.

Synthetic configs only (no dataset). The repo config configs/seam_fixed.json must also load.
"""

import copy
import json
import math
from pathlib import Path

import numpy as np
import pytest

from safeview360.birdseye.canvas import BirdseyeCanvas
from safeview360.birdseye.seam_fixed import (
    CORNER_NAMES,
    camera_regions,
    load_seam_config,
    seam_config_from_dict,
)
from safeview360.core.types import CameraId

REPO_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "seam_fixed.json"

# A symmetric test car 2 m wide and 4 m long, seams on the diagonals.
GOOD_DICT = {
    "_note": "comment keys are ignored",
    "blend_width_m": 0.4,
    "corners": {
        "front_right": {"origin_m": [1.0, 2.0], "angle_deg": 45},
        "front_left": {"origin_m": [-1.0, 2.0], "angle_deg": 135},
        "back_left": {"origin_m": [-1.0, -2.0], "angle_deg": 225},
        "back_right": {"origin_m": [1.0, -2.0], "angle_deg": 315},
    },
}


def test_good_dict_loads_with_radians_and_centre():
    """Angles are stored in radians, the centre is the middle of the corners."""
    config = seam_config_from_dict(GOOD_DICT)
    assert config.blend_width_m == 0.4
    assert config.corners["front_left"].origin_m == (-1.0, 2.0)
    assert config.corners["front_left"].angle_rad == pytest.approx(math.radians(135))
    dx, dy = config.corners["front_right"].direction
    assert (dx, dy) == pytest.approx((math.sqrt(0.5), math.sqrt(0.5)))
    assert config.centre_m == (0.0, 0.0)


def test_repo_config_loads(tmp_path):
    """configs/seam_fixed.json loads, and a copy written to disk loads the same."""
    config = load_seam_config(REPO_CONFIG)
    assert set(config.corners) == set(CORNER_NAMES)
    path = tmp_path / "seam.json"
    path.write_text(json.dumps(GOOD_DICT), encoding="utf-8")
    assert load_seam_config(path) == seam_config_from_dict(GOOD_DICT)


def _changed(path: tuple, value) -> dict:
    """GOOD_DICT with one value replaced (path = keys down to it) or removed (value None)."""
    data = copy.deepcopy(GOOD_DICT)
    target = data
    for key in path[:-1]:
        target = target[key]
    if value is None:
        del target[path[-1]]
    else:
        target[path[-1]] = value
    return data


@pytest.mark.parametrize(
    "path, value, message",
    [
        (("blend_width_m",), None, "missing"),
        (("corners", "back_left"), None, "missing"),
        (("corners", "back_left", "angle_deg"), None, "missing"),
        (("extra",), 1, "unknown"),
        (("corners", "middle"), {}, "unknown"),
        (("blend_width_m",), -0.1, ">= 0"),
        (("blend_width_m",), "wide", "number"),
        (("blend_width_m",), True, "number"),
        (("blend_width_m",), float("inf"), "finite"),
        (("corners",), [], "object"),
        (("corners", "front_right"), 5, "object"),
        (("corners", "front_right", "origin_m"), [1.0], "list"),
        (("corners", "front_right", "angle_deg"), 90, "between"),
        (("corners", "front_right", "angle_deg"), 100, "between"),
        (("corners", "back_right", "angle_deg"), -45, "between"),
        (("corners", "front_right", "origin_m"), [-2.0, 2.0], "wrong side"),
    ],
)
def test_bad_config_gives_clear_error(path, value, message):
    """Missing, unknown, non-number, out-of-range values and inward seams are rejected."""
    with pytest.raises(ValueError, match=message):
        seam_config_from_dict(_changed(path, value))


# Canvas around the test car: 20 px/m, 12 m x 16 m (240 x 320 pixels).
CANVAS = BirdseyeCanvas(20.0, -6.0, 6.0, -8.0, 8.0)


def _pixel(canvas: BirdseyeCanvas, x: float, y: float) -> tuple:
    """(column, row) of the canvas pixel that contains ground point (x, y)."""
    u = int((x - canvas.x_min_m) * canvas.pixels_per_meter)
    v = int((canvas.y_max_m - y) * canvas.pixels_per_meter)
    return u, v


def _owner(regions: dict, canvas: BirdseyeCanvas, x: float, y: float) -> CameraId:
    """The camera whose region contains ground point (x, y)."""
    u, v = _pixel(canvas, x, y)
    owners = [camera_id for camera_id, region in regions.items() if region[v, u]]
    assert len(owners) == 1, (x, y, owners)
    return owners[0]


def test_every_pixel_belongs_to_exactly_one_camera():
    """No gap and no overlap, also for a canvas that is not centred on the car."""
    config = seam_config_from_dict(GOOD_DICT)
    for canvas in (CANVAS, BirdseyeCanvas(10.0, -3.0, 9.0, -1.0, 12.0)):
        regions = camera_regions(config, canvas)
        assert set(regions) == set(CameraId)
        count = sum(region.astype(int) for region in regions.values())
        assert count.shape == (canvas.size[1], canvas.size[0])
        assert (count == 1).all()


@pytest.mark.parametrize(
    "point, camera_id",
    [
        ((0.0, 5.0), CameraId.FRONT),
        ((0.0, -5.0), CameraId.BACK),
        ((-4.0, 0.0), CameraId.LEFT),
        ((4.0, 0.0), CameraId.RIGHT),
        ((2.0, 7.5), CameraId.FRONT),  # above the front-right diagonal (y - 2 > x - 1)
        ((4.0, 4.5), CameraId.RIGHT),  # below it
        ((-2.0, 7.5), CameraId.FRONT),
        ((-4.0, 4.5), CameraId.LEFT),
        ((-4.0, -4.5), CameraId.LEFT),
        ((-2.0, -7.5), CameraId.BACK),
        ((2.0, -7.5), CameraId.BACK),
        ((4.0, -4.5), CameraId.RIGHT),
        ((0.0, 1.5), CameraId.FRONT),  # under the car: split at the centre
        ((0.0, -1.5), CameraId.BACK),
        ((-0.8, 0.0), CameraId.LEFT),
        ((0.8, 0.0), CameraId.RIGHT),
    ],
)
def test_each_area_goes_to_the_right_camera(point, camera_id):
    """Points around the symmetric test car (seams on 45 degree diagonals from the corners)."""
    regions = camera_regions(seam_config_from_dict(GOOD_DICT), CANVAS)
    assert _owner(regions, CANVAS, *point) == camera_id


def test_seam_lies_on_the_configured_line():
    """Along the front-right seam, pixels 1.5 px to its left are front and to its right are right.

    The seam starts at (1, 2) and goes at 30 degrees; left of it (counter-clockwise) is front.
    """
    data = _changed(("corners", "front_right", "angle_deg"), 30)
    regions = camera_regions(seam_config_from_dict(data), CANVAS)
    direction = np.array([math.cos(math.radians(30)), math.sin(math.radians(30))])
    left_normal = np.array([-direction[1], direction[0]])
    offset = 1.5 / CANVAS.pixels_per_meter
    for distance in np.linspace(0.3, 5.0, 20):
        on_seam = np.array([1.0, 2.0]) + distance * direction
        assert _owner(regions, CANVAS, *(on_seam + offset * left_normal)) == CameraId.FRONT
        assert _owner(regions, CANVAS, *(on_seam - offset * left_normal)) == CameraId.RIGHT


def test_changing_the_angle_moves_the_seam():
    """Point (4, 4.5) is right of a 45 degree seam but front of a 30 degree seam."""
    steep = camera_regions(seam_config_from_dict(GOOD_DICT), CANVAS)
    data = _changed(("corners", "front_right", "angle_deg"), 30)
    flat = camera_regions(seam_config_from_dict(data), CANVAS)
    assert _owner(steep, CANVAS, 4.0, 4.5) == CameraId.RIGHT
    assert _owner(flat, CANVAS, 4.0, 4.5) == CameraId.FRONT
