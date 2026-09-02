"""Logging helpers for QuantLab."""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any


def configure_logging(
    config: dict[str, Any] | None = None, project_root: Path | None = None
) -> None:
    """Configure a rotating-file logger for the application."""
    if config is None:
        config = {}

    root = project_root or Path(__file__).resolve().parents[1]
    logs_dir = root / config.get("paths", {}).get("logs_dir", "logs")
    logs_dir.mkdir(parents=True, exist_ok=True)

    level_name = str(config.get("logging", {}).get("level", "INFO")).upper()
    level = getattr(logging, level_name, logging.INFO)
    format_string = config.get("logging", {}).get(
        "format", "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    )
    max_bytes = int(config.get("logging", {}).get("max_bytes", 5_242_880))
    backup_count = int(config.get("logging", {}).get("backup_count", 3))

    logger = logging.getLogger()
    logger.setLevel(level)
    logger.handlers.clear()

    formatter = logging.Formatter(format_string)
    handler = RotatingFileHandler(
        logs_dir / "quantlab.log", maxBytes=max_bytes, backupCount=backup_count
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)
