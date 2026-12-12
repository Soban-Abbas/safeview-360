import logging

from safeview360.core.logging_setup import setup_logging


def test_setup_logging_runs():
    setup_logging(level=logging.DEBUG)
    logger = logging.getLogger("safeview360.test")
    logger.debug("hello")
    assert True
