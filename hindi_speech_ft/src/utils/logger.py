"""
utils/logger.py
Industry-standard structured logging using loguru.
"""

import sys
from pathlib import Path
from loguru import logger


def setup_logger(log_dir: str = "logs", log_level: str = "INFO") -> None:
    """
    Configure loguru logger with file + console sinks.

    Args:
        log_dir: Directory to write log files into.
        log_level: Minimum log level (DEBUG | INFO | WARNING | ERROR).
    """
    Path(log_dir).mkdir(parents=True, exist_ok=True)

    # Remove default handler
    logger.remove()

    # Console sink — clean, coloured
    logger.add(
        sys.stdout,
        level=log_level,
        colorize=True,
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
               "<level>{level: <8}</level> | "
               "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - "
               "<level>{message}</level>",
    )

    # Rotating file sink — full detail
    logger.add(
        f"{log_dir}/pipeline_{{time:YYYY-MM-DD}}.log",
        level="DEBUG",
        rotation="1 day",
        retention="7 days",
        compression="zip",
        format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}",
    )

    logger.info(f"Logger initialised → logs/{log_dir}")


# Expose logger directly for import convenience
__all__ = ["logger", "setup_logger"]
