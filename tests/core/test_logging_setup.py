"""Tests for core/logging_setup.py: the app-wide logging helper."""

import logging

from safeview360.core.logging_setup import setup_logging


def test_setup_logging_sets_level():
    """setup_logging sets the root logger to the level we ask for."""
    setup_logging(level=logging.DEBUG)
    assert logging.getLogger().level == logging.DEBUG


def test_setup_logging_second_call_changes_level():
    """A second call applies its new level (it is not silently ignored)."""
    setup_logging(level=logging.DEBUG)
    setup_logging(level=logging.WARNING)
    assert logging.getLogger().level == logging.WARNING
