import json
from pathlib import Path

import pytest

from safeview360.core.config import load_json_config


def test_load_json_config_ok(tmp_path: Path):
    p = tmp_path / "cfg.json"
    p.write_text(json.dumps({"a": 1}), encoding="utf-8")
    data = load_json_config(p)
    assert data["a"] == 1


def test_load_json_config_missing_file(tmp_path: Path):
    p = tmp_path / "missing.json"
    with pytest.raises(FileNotFoundError):
        load_json_config(p)


def test_load_json_config_wrong_extension(tmp_path: Path):
    p = tmp_path / "cfg.txt"
    p.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError):
        load_json_config(p)


def test_load_json_config_invalid_json(tmp_path: Path):
    p = tmp_path / "cfg.json"
    p.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(ValueError):
        load_json_config(p)


def test_load_json_config_top_level_not_object(tmp_path: Path):
    p = tmp_path / "cfg.json"
    p.write_text(json.dumps([1, 2, 3]), encoding="utf-8")
    with pytest.raises(ValueError):
        load_json_config(p)
