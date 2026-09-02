"""Shared pandas type-narrowing helpers.

pandas 3.x types ``DataFrame.__getitem__`` and most aggregators
(rolling, ewm, resample, mean, ...) as returning ``Series | DataFrame``
unions, because they also accept DataFrame input.  At runtime a Series
input always yields a Series, and these helpers assert that for the
type checker so call sites stay honest and warning-free.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def as_series(result: object) -> pd.Series:
    """Narrow a pandas ``Series | DataFrame`` union result to a Series."""
    if isinstance(result, pd.Series):
        return result
    raise TypeError(
        "Expected a pandas Series result, got " + type(result).__name__
    )


def as_frame(result: object) -> pd.DataFrame:
    """Narrow a pandas ``Series | DataFrame`` union result to a DataFrame."""
    if isinstance(result, pd.DataFrame):
        return result
    raise TypeError(
        "Expected a pandas DataFrame result, got " + type(result).__name__
    )


def scalar_float(result: Any) -> float:
    """Extract a Python ``float`` from a scalar pandas/numpy result.

    pandas aggregators like ``Series.mean()`` return ``float | Series`` in
    the type stubs because they are overloaded for DataFrame input.  At
    runtime a Series input always yields a scalar, so this helper narrows
    the type for the type checker and returns ``NaN`` for empty/None input.
    """
    if result is None:
        return float("nan")
    if isinstance(result, (int, float, np.integer, np.floating)):
        return float(result)
    if isinstance(result, pd.Series):
        if result.empty:
            return float("nan")
        return float(result.iloc[0])
    if isinstance(result, np.ndarray):
        if result.size == 0:
            return float("nan")
        return float(result.flat[0])
    return float(result)
