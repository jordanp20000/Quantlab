"""Diagnostic: run the full time-series engine on the cleaned sample dataset."""

import logging
import sys
import time

sys.path.insert(0, "src")

import pandas as pd

from time_series import TimeSeriesEngine

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")

df = pd.read_csv("data/processed/BTC_1min_clean.csv")
print(f"cols={len(df.select_dtypes(include='number').columns)} rows={len(df)}", flush=True)
t0 = time.time()
engine = TimeSeriesEngine(df, window=20)
res = engine.run()
print(f"DONE in {time.time()-t0:.1f}s; executed={res.executed_analyses}", flush=True)

