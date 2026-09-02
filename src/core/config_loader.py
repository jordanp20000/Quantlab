"""Configuration loader for QuantLab.

This module centralizes runtime settings for the dashboard, analysis
engines, paths, and logging so the project can be configured without
hard-coded values.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load application configuration from JSON.

    The loader first checks for an explicit file path. If none is provided,
    it falls back to a bundled defaults file in the project root.
    """
    if config_path is None:
        config_path = _project_root() / "config.json"

    path = Path(config_path)
    if not path.is_file():
        return _default_config()

    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)

    merged = _default_config()
    merged.update(data)
    return merged


def _default_config() -> dict[str, Any]:
    return {
        "dashboard": {
            "title": "QuantLab Research Platform",
            "page_icon": "📈",
            "layout": "wide",
            "theme": "dark",
        },
        "paths": {
            "data_dir": "data",
            "raw_dir": "data/raw",
            "processed_dir": "data/processed",
            "reports_dir": "reports",
            "plots_dir": "plots",
            "logs_dir": "logs",
        },
        "analysis": {
            "default_window": 20,
            "risk_confidence": 0.95,
            "min_rows_for_time_series": 50,
        },
        "logging": {
            "level": "INFO",
            "max_bytes": 5_242_880,
            "backup_count": 3,
            "format": "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        },
        "thresholds": {
            "liquidity_score": 50.0,
            "risk_threshold": 0.05,
            "volatility_threshold": 0.02,
        },
    }
