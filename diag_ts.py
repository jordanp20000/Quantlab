"""Diagnostic: run every time-series module on the cleaned sample dataset.

Development helper that executes each time-series module in a bounded
worker thread and reports whether it completed, errored, or hung.
"""

import sys
import threading
import time
import traceback

sys.path.insert(0, "src")

import pandas as pd

from time_series.forecasting_tools import run as forecast_run
from time_series.regime_detection import run as regime_run
from time_series.stationarity import run as stat_run
from time_series.trend_analysis import run as trend_run

df = pd.read_csv("data/processed/BTC_1min_clean.csv").tail(5000)  # subset rows
# Pick a few clearly numeric columns.
numeric = list(df.select_dtypes(include="number").columns)[:6]
window = 20

modules = [
    ("trend_analysis", trend_run),
    ("stationarity", stat_run),
    ("forecasting_tools", forecast_run),
    ("regime_detection", regime_run),
]

results = {}
for name, fn in modules:
    start = time.time()
    outcome: dict[str, object] = {}

    def worker(fn=fn, outcome=outcome) -> None:
        try:
            outcome["value"] = fn(df, numeric, window)
            outcome["ok"] = True
        except Exception as exc:
            outcome["ok"] = False
            outcome["error"] = repr(exc)
            outcome["tb"] = traceback.format_exc()

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    thread.join(timeout=30)
    elapsed = time.time() - start
    if thread.is_alive():
        results[name] = f"HUNG after {elapsed:.1f}s (still running)"
    elif outcome.get("ok"):
        results[name] = f"OK in {elapsed:.1f}s"
    else:
        results[name] = f"ERROR in {elapsed:.1f}s: {outcome.get('error')}"
    print(f"{name}: {results[name]}", flush=True)

print("SUMMARY:", results, flush=True)
