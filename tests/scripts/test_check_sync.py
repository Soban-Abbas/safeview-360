"""Tests for scripts/check_sync.py: exit code and --gaps check, on a tiny fake dataset.

The images are empty placeholder files: the script reads file names only.
"""

import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT_PATH = Path(__file__).resolve().parents[2] / "scripts" / "check_sync.py"


def _load_script():
    """Import scripts/check_sync.py as a module (scripts/ is not a package)."""
    spec = importlib.util.spec_from_file_location("check_sync", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _make_dataset(root: Path, names_per_folder: dict) -> Path:
    """Create empty image files per camera folder and a config; return the config path."""
    for folder, names in names_per_folder.items():
        image_folder = root / folder / "Data" / "Image"
        image_folder.mkdir(parents=True)
        for name in names:
            (image_folder / f"{name}.jpg").write_bytes(b"")
    config_path = root / "config.json"
    config = {"camera_folders": {"Cam0": "left", "Cam1": "front"}}
    config_path.write_text(json.dumps(config), encoding="utf-8")
    return config_path


def test_exit_code_0_when_in_sync(tmp_path, capsys):
    """Same names in both cameras: exit code 0 and the IN SYNC line is printed."""
    config = _make_dataset(tmp_path, {"Cam0": ["1", "2"], "Cam1": ["1", "2"]})
    code = _load_script().main(["--root", str(tmp_path), "--config", str(config)])
    assert code == 0
    assert "RESULT: IN SYNC" in capsys.readouterr().out


def test_exit_code_1_when_not_in_sync(tmp_path, capsys):
    """Cam1 lacks name "2": exit code 1 and the NOT IN SYNC line is printed."""
    config = _make_dataset(tmp_path, {"Cam0": ["1", "2"], "Cam1": ["1"]})
    code = _load_script().main(["--root", str(tmp_path), "--config", str(config)])
    assert code == 1
    assert "RESULT: NOT IN SYNC" in capsys.readouterr().out


@pytest.mark.parametrize("bad_value", ["0", "-1"])
def test_gaps_below_1_is_rejected(tmp_path, bad_value):
    """--gaps 0 or negative stops with an argparse error (exit code 2)."""
    config = _make_dataset(tmp_path, {"Cam0": ["1"], "Cam1": ["1"]})
    args = ["--root", str(tmp_path), "--config", str(config), "--gaps", bad_value]
    with pytest.raises(SystemExit) as exit_info:
        _load_script().main(args)
    assert exit_info.value.code == 2
