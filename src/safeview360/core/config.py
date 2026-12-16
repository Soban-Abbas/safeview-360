"""Config loading helpers for SafeView-360.

Configs are simple JSON files for now (easy, no extra dependencies).
Later we can add YAML support if needed, but JSON is enough to start.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict


def load_json_config(path: str | Path) -> Dict[str, Any]:
    """Load a JSON config file and return it as a Python dictionary.

    Inputs:
    - path: path to a .json file

    Output:
    - dict with the parsed JSON content

    Why this exists:
    - We want one clear place to load configs, instead of every file calling json.load.
    - This gives a better error message when the file is missing or invalid.
    """

    config_path = Path(path)

    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    if config_path.suffix.lower() != ".json":
        raise ValueError(f"Only .json config files are supported, got: {config_path}")

    try:
        with config_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON in config file: {config_path}") from e

    if not isinstance(data, dict):
        raise ValueError("Config JSON must be an object (dictionary) at the top level")

    return data
