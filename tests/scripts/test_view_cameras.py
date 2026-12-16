"""Tests for scripts/view_cameras.py: key mapping and option checks only (no window opens)."""

import importlib.util
from pathlib import Path

import pytest

SCRIPT_PATH = Path(__file__).resolve().parents[2] / "scripts" / "view_cameras.py"


def _load_script():
    """Import scripts/view_cameras.py as a module (scripts/ is not a package)."""
    spec = importlib.util.spec_from_file_location("view_cameras", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_key_to_action_maps_letters_and_arrows():
    """q/Esc quit, space pauses, a/Left back, d/Right forward, -1 (no key) does nothing."""
    view = _load_script()
    assert view.key_to_action(ord("q")) == view.ACTION_QUIT
    assert view.key_to_action(27) == view.ACTION_QUIT
    assert view.key_to_action(ord(" ")) == view.ACTION_PAUSE
    assert view.key_to_action(ord("a")) == view.ACTION_BACK
    assert view.key_to_action(2424832) == view.ACTION_BACK  # Windows left arrow
    assert view.key_to_action(ord("d")) == view.ACTION_FORWARD
    assert view.key_to_action(65363) == view.ACTION_FORWARD  # Linux right arrow
    assert view.key_to_action(-1) == view.ACTION_NONE


def test_parse_args_defaults_and_rejects_bad_values():
    """Defaults are small and safe; zero or negative values stop with an error."""
    view = _load_script()
    args = view.parse_args(["--root", "r", "--config", "c.json"])
    assert args.scale == view.DEFAULT_SCALE
    assert args.step == 1
    assert args.start == 0
    for bad in (["--scale", "0"], ["--fps", "0"], ["--step", "0"], ["--start", "-1"]):
        with pytest.raises(SystemExit):
            view.parse_args(["--root", "r", "--config", "c.json"] + bad)


def test_remaining_wait_subtracts_the_time_already_used():
    """100 ms per frame, 30 ms used -> wait 70 ms; never less than 1 ms."""
    view = _load_script()
    assert view.remaining_wait_ms(100, 0.030) == 70
    assert view.remaining_wait_ms(100, 0.5) == 1
