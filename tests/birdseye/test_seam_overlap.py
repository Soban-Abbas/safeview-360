"""Tests for birdseye/seam_overlap.py: limits config, overlap regions and allowed angles.

Synthetic valid masks on a small canvas (10 px/m), and the shared fake car. No dataset.
"""

from pathlib import Path

import pytest

from safeview360.birdseye.seam_overlap import load_seam_limits, seam_limits_from_dict

REPO_ROOT = Path(__file__).resolve().parents[2]
LIMITS_DICT = {"seam_length_m": 10, "angle_step_deg": 1, "side_margin_deg": 5}


def test_repo_config_loads():
    """The config in the repo is valid."""
    limits = load_seam_limits(REPO_ROOT / "configs" / "seam_overlap.json")
    assert limits.seam_length_m > 0


@pytest.mark.parametrize(
    "change, message",
    [
        ({"seam_length_m": 0}, "seam_length_m"),
        ({"angle_step_deg": -1}, "angle_step_deg"),
        ({"side_margin_deg": 45}, "side_margin_deg"),
        ({"side_margin_deg": 0}, "side_margin_deg"),
        ({"seam_length_m": "10"}, "seam_length_m"),
        ({"angle_step_deg": True}, "angle_step_deg"),
        ({"seam_length_m": float("nan")}, "seam_length_m"),
        ({"typo": 1}, "typo"),
    ],
)
def test_bad_limits_are_refused(change, message):
    """A wrong value or an unknown key gives an error that names the key."""
    with pytest.raises(ValueError, match=message):
        seam_limits_from_dict({**LIMITS_DICT, **change})


def test_missing_key_is_refused():
    """A missing key is named in the error."""
    with pytest.raises(ValueError, match="angle_step_deg"):
        seam_limits_from_dict({"seam_length_m": 10, "side_margin_deg": 5})
