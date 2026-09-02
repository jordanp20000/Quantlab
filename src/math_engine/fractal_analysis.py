"""Fractal analysis module for QuantLab.

This module provides reusable fractal analysis utilities, including
the Hurst exponent, rescaled range (R/S) analysis, detrended
fluctuation analysis (DFA), and fractal dimension estimation.

All functions return :class:`MathResult` objects.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from .result import MathResult

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Input validation helpers
# ---------------------------------------------------------------------------


def _validate_numeric(data: Any, name: str = "data") -> np.ndarray:
    """Validate and convert input to a 1-D numpy array of floats."""
    if data is None:
        raise ValueError(f"{name} must not be None.")
    if isinstance(data, pd.Series):
        arr = data.to_numpy(dtype=float)
    elif isinstance(data, pd.DataFrame):
        raise TypeError(f"{name} must be a Series, not a DataFrame.")
    else:
        arr = np.asarray(data, dtype=float)
    arr = np.ravel(arr)
    if arr.size == 0:
        raise ValueError(f"{name} must not be empty.")
    return arr


# ---------------------------------------------------------------------------
# Hurst Exponent
# ---------------------------------------------------------------------------


def hurst_exponent(
    data: Any,
    name: str = "hurst_exponent",
) -> MathResult:
    """Compute the Hurst exponent using rescaled range (R/S) analysis.

    The Hurst exponent measures the long-term memory of a time series:
    - H ≈ 0.5: random walk (no trend)
    - H > 0.5: trending (momentum)
    - H < 0.5: mean-reverting

    Parameters
    ----------
    data : array-like
        The input time series.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the Hurst exponent.
    """
    arr = _validate_numeric(data)
    n = arr.size

    if n < 10:
        raise ValueError("Hurst exponent requires at least 10 data points.")

    # Rescaled range analysis
    lags = range(2, min(n, 100))
    rs_values = []
    lag_values = []

    for lag in lags:
        # Split into chunks of size lag
        n_chunks = n // lag
        if n_chunks < 1:
            continue
        chunk_rs = []
        for i in range(n_chunks):
            chunk = arr[i * lag : (i + 1) * lag]
            mean_chunk = np.mean(chunk)
            cumdev = np.cumsum(chunk - mean_chunk)
            r = np.max(cumdev) - np.min(cumdev)
            s = np.std(chunk, ddof=1) if np.std(chunk, ddof=1) > 0 else 1e-10
            chunk_rs.append(r / s)
        if chunk_rs:
            rs_values.append(np.mean(chunk_rs))
            lag_values.append(lag)

    if len(rs_values) < 2:
        h = 0.5
    else:
        # Linear regression on log(R/S) vs log(lag)
        log_lags = np.log(lag_values)
        log_rs = np.log(rs_values)
        h = float(np.polyfit(log_lags, log_rs, 1)[0])

    if h > 0.55:
        interpretation = f"Hurst exponent: {h:.4f} — trending (momentum) behavior."
    elif h < 0.45:
        interpretation = f"Hurst exponent: {h:.4f} — mean-reverting behavior."
    else:
        interpretation = f"Hurst exponent: {h:.4f} — random walk (no trend)."

    return MathResult(
        analysis_name=name,
        description=(
            "The Hurst exponent measures the long-term memory of a "
            "time series.  H > 0.5 indicates trending, H < 0.5 "
            "indicates mean-reverting, and H ≈ 0.5 indicates a random walk."
        ),
        value=h,
        interpretation=interpretation,
        assumptions=[
            "Data is a time series.",
            "Sample size >= 10.",
        ],
        warnings=[],
        metadata={"n": n, "h": h},
        visualization_recommendations=["line_chart"],
    )


def rescaled_range_analysis(
    data: Any,
    name: str = "rescaled_range",
) -> MathResult:
    """Perform rescaled range (R/S) analysis.

    R/S analysis is a method for estimating the Hurst exponent by
    examining how the range of cumulative deviations scales with the
    sample size.

    Parameters
    ----------
    data : array-like
        The input time series.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the R/S values and lags.
    """
    arr = _validate_numeric(data)
    n = arr.size

    if n < 4:
        raise ValueError("R/S analysis requires at least 4 data points.")

    lags = range(2, min(n, 50))
    rs_values = []
    lag_values = []

    for lag in lags:
        n_chunks = n // lag
        if n_chunks < 1:
            continue
        chunk_rs = []
        for i in range(n_chunks):
            chunk = arr[i * lag : (i + 1) * lag]
            mean_chunk = np.mean(chunk)
            cumdev = np.cumsum(chunk - mean_chunk)
            r = float(np.max(cumdev) - np.min(cumdev))
            s = float(np.std(chunk, ddof=1)) if np.std(chunk, ddof=1) > 0 else 1e-10
            chunk_rs.append(r / s)
        if chunk_rs:
            rs_values.append(float(np.mean(chunk_rs)))
            lag_values.append(lag)

    return MathResult(
        analysis_name=name,
        description=(
            "Rescaled range (R/S) analysis examines how the range of "
            "cumulative deviations scales with the sample size."
        ),
        value={"lags": lag_values, "rs_values": rs_values},
        interpretation=(f"Computed R/S for {len(rs_values)} lag values."),
        assumptions=[
            "Data is a time series.",
            "Sample size >= 4.",
        ],
        warnings=[],
        metadata={"n": n},
        visualization_recommendations=["line_chart"],
    )


def detrended_fluctuation_analysis(
    data: Any,
    name: str = "dfa",
) -> MathResult:
    """Perform Detrended Fluctuation Analysis (DFA).

    DFA is a method for determining the scaling behavior of the
    long-range correlations in a time series.

    Parameters
    ----------
    data : array-like
        The input time series.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the DFA scaling exponent.
    """
    arr = _validate_numeric(data)
    n = arr.size

    if n < 10:
        raise ValueError("DFA requires at least 10 data points.")

    # Integrate the (mean-subtracted) signal
    integrated = np.cumsum(arr - np.mean(arr))

    # Box sizes
    box_sizes = [2**k for k in range(1, int(np.log2(n)) + 1)]
    box_sizes = [b for b in box_sizes if b < n]

    fluctuations = []
    for box_size in box_sizes:
        n_boxes = n // box_size
        if n_boxes < 1:
            continue
        f_values = []
        for i in range(n_boxes):
            start = i * box_size
            end = start + box_size
            box = integrated[start:end]
            # Linear fit
            x = np.arange(box_size)
            coeffs = np.polyfit(x, box, 1)
            trend = np.polyval(coeffs, x)
            f = np.sqrt(np.mean((box - trend) ** 2))
            f_values.append(f)
        if f_values:
            fluctuations.append(np.mean(f_values))

    if len(fluctuations) < 2:
        alpha = 0.5
    else:
        log_boxes = np.log(box_sizes[: len(fluctuations)])
        log_fluc = np.log(fluctuations)
        alpha = float(np.polyfit(log_boxes, log_fluc, 1)[0])

    if alpha > 1.5:
        interpretation = f"DFA alpha: {alpha:.4f} — strong long-range correlations."
    elif alpha > 0.5:
        interpretation = f"DFA alpha: {alpha:.4f} — persistent long-range correlations."
    elif alpha < 0.5:
        interpretation = f"DFA alpha: {alpha:.4f} — anti-persistent behavior."
    else:
        interpretation = f"DFA alpha: {alpha:.4f} — uncorrelated (white noise)."

    return MathResult(
        analysis_name=name,
        description=(
            "Detrended Fluctuation Analysis (DFA) determines the "
            "scaling behavior of long-range correlations in a time "
            "series."
        ),
        value={"alpha": alpha, "box_sizes": box_sizes, "fluctuations": fluctuations},
        interpretation=interpretation,
        assumptions=[
            "Data is a time series.",
            "Sample size >= 10.",
        ],
        warnings=[],
        metadata={"n": n, "alpha": alpha},
        visualization_recommendations=["line_chart"],
    )


def fractal_dimension(
    data: Any,
    name: str = "fractal_dimension",
) -> MathResult:
    """Estimate the fractal dimension using the box-counting method.

    The fractal dimension quantifies the complexity of a signal.

    Parameters
    ----------
    data : array-like
        The input signal.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the fractal dimension.
    """
    arr = _validate_numeric(data)
    n = arr.size

    if n < 4:
        raise ValueError("Fractal dimension requires at least 4 data points.")

    # Normalize data to [0, 1]
    min_val = float(np.min(arr))
    max_val = float(np.max(arr))
    if max_val - min_val == 0:
        fd = 1.0
    else:
        normalized = (arr - min_val) / (max_val - min_val)

        # Box-counting: count boxes of different sizes that contain the curve
        box_sizes = [2**k for k in range(1, int(np.log2(n)) + 1)]
        box_sizes = [b for b in box_sizes if b < n]

        counts = []
        for box_size in box_sizes:
            # Scale the normalized data to [0, box_size]
            scaled = normalized * box_size
            # Count unique boxes
            boxes = set()
            for i in range(n):
                x_box = int(i / n * box_size)
                y_box = int(scaled[i])
                boxes.add((x_box, y_box))
            counts.append(len(boxes))

        if len(counts) >= 2:
            log_sizes = np.log(1.0 / np.array(box_sizes[: len(counts)]))
            log_counts = np.log(counts)
            fd = float(np.polyfit(log_sizes, log_counts, 1)[0])
        else:
            fd = 1.0

    return MathResult(
        analysis_name=name,
        description=(
            "The fractal dimension quantifies the complexity of a "
            "signal using the box-counting method."
        ),
        value=fd,
        interpretation=(f"Fractal dimension: {fd:.4f} (1.0 = smooth, 2.0 = space-filling)."),
        assumptions=[
            "Data is a 1-D signal.",
            "Sample size >= 4.",
        ],
        warnings=[],
        metadata={"n": n},
        visualization_recommendations=["line_chart"],
    )


# ---------------------------------------------------------------------------
# Module-level run function for MathEngine integration
# ---------------------------------------------------------------------------


def run(
    df: pd.DataFrame,
    columns: list[str] | None = None,
    window: int = 20,
) -> list[MathResult]:
    """Run fractal analysis on the DataFrame.

    Parameters
    ----------
    df : pandas.DataFrame
        The input data.
    columns : list of str, optional
        Columns to analyze.  If ``None``, all numeric columns.
    window : int, optional
        Rolling window size (unused for fractal analysis).

    Returns
    -------
    list of MathResult
        A list of results for each analysis.
    """
    results: list[MathResult] = []

    if columns is None:
        columns = df.select_dtypes(include="number").columns.tolist()

    for col in columns:
        if col not in df.columns:
            continue

        series = df[col].dropna()
        if len(series) < 10:
            continue

        try:
            results.append(hurst_exponent(series, name=f"{col}_hurst"))
        except Exception as exc:
            logger.warning("hurst_exponent failed for %s: %s", col, exc)

        try:
            results.append(rescaled_range_analysis(series, name=f"{col}_rs_analysis"))
        except Exception as exc:
            logger.warning("rescaled_range_analysis failed for %s: %s", col, exc)

        try:
            results.append(detrended_fluctuation_analysis(series, name=f"{col}_dfa"))
        except Exception as exc:
            logger.warning("dfa failed for %s: %s", col, exc)

        try:
            results.append(fractal_dimension(series, name=f"{col}_fractal_dimension"))
        except Exception as exc:
            logger.warning("fractal_dimension failed for %s: %s", col, exc)

    return results
