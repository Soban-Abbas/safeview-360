"""Tests for birdseye/seam_fixed.py: seam config loading and checks, and camera regions.

Synthetic configs only (no dataset). The repo config configs/seam_fixed.json must also load.
"""

import copy
import json
import math
from pathlib import Path

import pytest

from safeview360.birdseye.seam_fixed import (
    CORNER_NAMES,
    load_seam_config,
    seam_config_from_dict,
)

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
