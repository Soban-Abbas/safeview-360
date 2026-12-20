"""Tests for the coverage settings (detection/coverage_config.py, configs/coverage.json)."""

from pathlib import Path

import pytest

from safeview360.detection.coverage_config import (
    CoverageConfig,
    coverage_config_from_dict,
    load_coverage_config,
)

REPO_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "coverage.json"

GOOD = {
    "max_fisheye_angle_deg": 95.0,
    "image_border_margin_px": 10,
    "region_distance_m": 2.0,
    "cell_size_m": 0.05,
}


def test_repo_config_loads_with_agreed_values():
    config = load_coverage_config(REPO_CONFIG)
    assert config == CoverageConfig(95.0, 10, 2.0, 0.05)


def test_note_keys_are_ignored():
    assert coverage_config_from_dict({**GOOD, "_note": "text"}) == CoverageConfig(
        95.0, 10, 2.0, 0.05
    )


def test_missing_key_is_refused():
    data = dict(GOOD)
    del data["cell_size_m"]
    with pytest.raises(ValueError, match="missing"):
        coverage_config_from_dict(data)


def test_unknown_key_is_refused():
    with pytest.raises(ValueError, match="unknown"):
        coverage_config_from_dict({**GOOD, "cell_size": 0.1})


@pytest.mark.parametrize(
    "key, value",
    [
        ("max_fisheye_angle_deg", 0),
        ("max_fisheye_angle_deg", 180),
        ("max_fisheye_angle_deg", float("nan")),
        ("max_fisheye_angle_deg", "95"),
        ("image_border_margin_px", -1),
        ("image_border_margin_px", True),
        ("region_distance_m", 0),
        ("region_distance_m", 25.0),
        ("region_distance_m", float("inf")),
        ("cell_size_m", 0),
        ("cell_size_m", 3.0),  # bigger than the region
    ],
)
def test_bad_values_are_refused(key, value):
    with pytest.raises(ValueError, match=key):
        coverage_config_from_dict({**GOOD, key: value})


def test_zero_margin_is_allowed():
    assert (
        coverage_config_from_dict({**GOOD, "image_border_margin_px": 0}).image_border_margin_px == 0
    )
