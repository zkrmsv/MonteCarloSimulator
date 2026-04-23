"""
Logging configuration for Monte Carlo Simulator.
"""

import logging
import sys
from typing import Optional

from .base import Simulator

DEFAULT_LEVEL = logging.INFO
DEFAULT_FORMAT = "%(asctime)s | %(levelname)-8s | %(message)s"
DATE_FORMAT = "%H:%M:%S"


def setup_logger(
    name: str = "montecarlo",
    level: int = DEFAULT_LEVEL,
    format_str: str = DEFAULT_FORMAT,
    date_format: str = DATE_FORMAT,
    file: Optional[str] = None
) -> logging.Logger:
    """Create and configure logger."""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.handlers.clear()

    formatter = logging.Formatter(format_str, datefmt=date_format)

    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(formatter)
    logger.addHandler(console)

    if file:
        file_handler = logging.FileHandler(file)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def get_logger(name: str = "montecarlo") -> logging.Logger:
    """Get existing logger or create default."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        return setup_logger(name)
    return logger