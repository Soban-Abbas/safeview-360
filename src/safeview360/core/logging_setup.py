"""Logging setup for SafeView-360.

We use Python's built-in logging module (not print) for normal logs.
This helper sets a simple, consistent format for the whole app.
"""

from __future__ import annotations

import logging


def setup_logging(level: int = logging.INFO) -> None:
    """Configure basic logging for the app.

    Inputs:
    - level: logging level (example: logging.INFO, logging.DEBUG)

    Why this exists:
    - Keeps logging consistent across modules.
    - Makes it easy to turn debug logs on/off.
    """

    # force=True replaces any earlier logging setup. Without it, basicConfig
    # silently does nothing on a second call, so the new level would be ignored.
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        force=True,
    )
