"""
app/core/logging.py
───────────────────
Loguru-based structured logging.
JSON format in production, colorful format in development.
"""
import sys
from loguru import logger


def setup_logging(level: str = "INFO", json_logs: bool = False) -> None:
    """Configure loguru for the application."""
    logger.remove()  # Remove default handler

    fmt = (
        '{"time":"{time:YYYY-MM-DD HH:mm:ss.SSS}", "level":"{level}", '
        '"file":"{file}:{line}", "msg":"{message}"}'
        if json_logs
        else (
            "<green>{time:HH:mm:ss}</green> | "
            "<level>{level: <8}</level> | "
            "<cyan>{file}:{line}</cyan> — <level>{message}</level>"
        )
    )

    logger.add(sys.stdout, format=fmt, level=level, colorize=not json_logs)
    logger.add(
        "logs/app.log",
        rotation="10 MB",
        retention="7 days",
        compression="zip",
        format=fmt,
        level="DEBUG",
        enqueue=True,         # Thread-safe async logging
    )

    logger.info("Logging initialised | level={} | json={}", level, json_logs)
