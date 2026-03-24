"""
Logging Configurestion for Qwen3-VL-2B Plugin.

Provides centralized logging configurestion with environment-based levels.

Usage:
    # Default (WARNING level)
    from inference_pio.models.qwen3_vl_2b.logging_config import setup_logging
    setup_logging()

    # Debug mode
    export QWEN3VL_LOG_LEVEL=DEBUG
    setup_logging()

    # Production (ERROR only)
    export QWEN3VL_LOG_LEVEL=ERROR
    setup_logging()

Environment Variables:
    QWEN3VL_LOG_LEVEL: Log level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
                       Defaults to WARNING if not set.
"""

import logging
import os
import sys
from typing import Optional

# Log levels mapping
LOG_LEVELS = {
    "DEBUG": logging.DEBUG,
    "INFO": logging.INFO,
    "WARNING": logging.WARNING,
    "WARN": logging.WARNING,
    "ERROR": logging.ERROR,
    "CRITICAL": logging.CRITICAL,
}

DEFAULT_LEVEL = "WARNING"
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def setup_logging(
    level: Optional[str] = None,
    log_format: str = LOG_FORMAT,
    date_format: str = LOG_DATE_FORMAT,
    output_stream=None,
) -> None:
    """
    Configure logging for Qwen3-VL-2B plugin.

    Args:
        level: Log level (DEBUG, INFO, WARNING, ERROR, CRITICAL).
               Defaults to QWEN3VL_LOG_LEVEL env var or WARNING.
        log_format: Log message format string.
        date_format: Timestamp format string.
        output_stream: Output stream (default: sys.stderr).
    """
    # Determine log level
    if level is None:
        level = os.getenv("QWEN3VL_LOG_LEVEL", DEFAULT_LEVEL).upper()

    numeric_level = LOG_LEVELS.get(level, logging.WARNING)

    # Configure root logger for qwen3_vl_2b
    base_logger = logging.getLogger("inference_pio.models.qwen3_vl_2b")
    base_logger.setLevel(numeric_level)

    # Removes existing handlers to avoid duplicates
    base_logger.handlers.clear()

    # Create console handler
    handler = logging.StreamHandler(output_stream or sys.stderr)
    handler.setLevel(numeric_level)

    # Create formatter
    formatter = logging.Formatter(log_format, datefmt=date_format)
    handler.setFormatter(formatter)

    # Add handler
    base_logger.addHandler(handler)

    # Prevent propagation to root logger
    base_logger.propagate = False


def get_logger(name: str) -> logging.Logger:
    """
    Get a logger instance for a specific module.

    Args:
        name: Module name (e.g., "architecture", "plugin")

    Returns:
        Configured logger instance
    """
    return logging.getLogger(f"inference_pio.models.qwen3_vl_2b.{name}")


__all__ = ["setup_logging", "get_logger", "LOG_LEVELS", "DEFAULT_LEVEL"]
