"""Compatibility wrapper for the repository-ready QuantLab CLI.

The full pipeline lives in ``app.py``. This module simply ensures the
``src`` directory is importable and delegates to ``app.main``.
"""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from app import main

if __name__ == "__main__":
    raise SystemExit(main())
