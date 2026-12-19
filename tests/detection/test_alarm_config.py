"""Tests for detection/alarm_config.py: the alarm settings and their checks."""

import json
import math
from pathlib import Path

import pytest

from safeview360.detection.alarm_config import (
    AlarmConfig,
    alarm_config_from_dict,
    load_alarm_config,
)

REPO_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "alarm.json"
GOOD = {"confirm_frames": 2, "hold_s": 1.0, "max_gap_s": 1.0, "yellow_warning": True}


def test_repo_config_loads_with_the_agreed_values():
    """configs/alarm.json: 2 frames, 1.0 s hold, 1.0 s gap, YELLOW warning on."""
    assert load_alarm_config(REPO_CONFIG) == AlarmConfig(2, 1.0, 1.0, True)


def test_comment_keys_are_ignored_and_whole_numbers_accepted():
    """A "_note" key is a comment; hold_s 2 (an int) is a valid number."""
    config = alarm_config_from_dict({**GOOD, "_note": "hi", "hold_s": 2})
    assert config.hold_s == 2


def test_unknown_key_is_refused():
    """A typo must not be ignored silently."""
    with pytest.raises(ValueError, match="unknown"):
        alarm_config_from_dict({**GOOD, "hold_sec": 1.0})


@pytest.mark.parametrize("key", sorted(GOOD))
def test_missing_key_is_refused(key):
    """Every setting must be written in the file."""
    data = dict(GOOD)
    del data[key]
    with pytest.raises(ValueError, match="missing"):
        alarm_config_from_dict(data)


@pytest.mark.parametrize("value", [0, -1, 1.5, True, "2", None])
def test_bad_confirm_frames_is_refused(value):
    """confirm_frames must be a whole number >= 1 (True is not a number here)."""
    with pytest.raises(ValueError, match="confirm_frames"):
        alarm_config_from_dict({**GOOD, "confirm_frames": value})


@pytest.mark.parametrize("key", ["hold_s", "max_gap_s"])
@pytest.mark.parametrize("value", [0, -0.5, math.nan, math.inf, True, "1.0", None])
def test_bad_time_is_refused(key, value):
    """Times must be finite numbers > 0."""
    with pytest.raises(ValueError, match=key):
        alarm_config_from_dict({**GOOD, key: value})


@pytest.mark.parametrize("value", [1, "true", None])
def test_yellow_warning_must_be_a_bool(value):
    """yellow_warning is true or false only."""
    with pytest.raises(ValueError, match="yellow_warning"):
        alarm_config_from_dict({**GOOD, "yellow_warning": value})


def test_load_from_a_file(tmp_path):
    """The loader reads a JSON file from disk."""
    path = tmp_path / "alarm.json"
    path.write_text(json.dumps({**GOOD, "confirm_frames": 3}), encoding="utf-8")
    assert load_alarm_config(path).confirm_frames == 3


@pytest.mark.parametrize("key", ["hold_s", "max_gap_s"])
def test_time_above_one_hour_is_refused(key):
    """1e300 s (a typo) gives a clear ValueError, not an overflow later; 3600 s is allowed."""
    with pytest.raises(ValueError, match="at most"):
        alarm_config_from_dict({**GOOD, key: 1e300})
    assert getattr(alarm_config_from_dict({**GOOD, key: 3600}), key) == 3600
