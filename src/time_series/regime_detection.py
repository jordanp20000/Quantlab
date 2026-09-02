"""Regime detection module for QuantLab.

This module provides methods for detecting structural breaks, change
points, and regime shifts in time-series data.  Each function returns a
:class:`~math_engine.result.MathResult` object containing a regime label,
confidence, and a human-readable explanation.

Functions
---------
cusum
    CUSUM (Cumulative Sum) control chart for detecting mean shifts.
bayesian_change_point
    Bayesian change-point approximation using a likelihood-ratio approach.
volatility_regime_detection
    Detect high/low volatility regimes using rolling standard deviation.
trend_regime_classification
    Classify the trend regime as uptrend, downtrend, or sideways.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from pandas_utils import scalar_float

from math_engine.result import MathResult

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Input validation helpers
# ---------------------------------------------------------------------------


def _to_series(data: Any) -> pd.Series:
    """Convert *data* to a :class:`pandas.Series` if it is not already one."""
    if isinstance(data, pd.Series):
        return data
    return pd.Series(data)


def _validate_series(data: Any, name: str = "data", min_length: int = 5) -> pd.Series:
    """Validate and convert input to a 1-D pandas Series of floats."""
    if data is None:
        raise ValueError(f"{name} must not be None.")
    if isinstance(data, pd.DataFrame):
        raise TypeError(f"{name} must be a Series, not a DataFrame.")
    s = _to_series(data).astype(float).dropna()
    if s.empty:
        raise ValueError(f"{name} must not be empty after dropping NaN values.")
    if len(s) < min_length:
        raise ValueError(
            f"{name} must have at least {min_length} non-null observations, got {len(s)}."
        )
    return s


# ---------------------------------------------------------------------------
# CUSUM
# ---------------------------------------------------------------------------


def cusum(
    series: Any,
    threshold: float | None = None,
    drift: float = 0.0,
    name: str = "cusum",
) -> MathResult:
    """Detect mean shifts using the CUSUM (Cumulative Sum) control chart.

    The CUSUM algorithm accumulates deviations from the mean.  When the
    cumulative sum exceeds a threshold, a change point is flagged.

    Parameters
    ----------
    series : pandas.Series, numpy.ndarray, or list
        The input time series.
    threshold : float, optional
        The threshold for flagging a change.  If ``None``, defaults to
        ``5 * std(series)``.
    drift : float, optional
        The drift parameter (allowable slack), by default 0.0.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result containing the CUSUM values, detected change points,
        a regime label, confidence, and explanation.
    """
    s = _validate_series(series, min_length=5)
    n = len(s)
    values = s.to_numpy(dtype=float)

    mean_val = float(values.mean())
    std_val = float(values.std(ddof=1)) if n > 1 else 1.0

    if threshold is None:
        threshold = 5.0 * std_val if std_val > 0 else 1.0

    # CUSUM: cumulative sum of deviations from the mean
    cusum_pos = np.zeros(n)
    cusum_neg = np.zeros(n)

    for i in range(1, n):
        cusum_pos[i] = max(0.0, cusum_pos[i - 1] + (values[i] - mean_val - drift))
        cusum_neg[i] = max(0.0, cusum_neg[i - 1] - (values[i] - mean_val - drift))

    # Detect change points
    change_points = []
    for i in range(n):
        if cusum_pos[i] > threshold or cusum_neg[i] > threshold:
            change_points.append(i)

    # Remove consecutive duplicates (keep first of each run)
    filtered_cp: list[int] = []
    for cp in change_points:
        if not filtered_cp or cp - filtered_cp[-1] > 1:
            filtered_cp.append(cp)

    cusum_pos_series = pd.Series(cusum_pos, index=s.index)
    cusum_neg_series = pd.Series(cusum_neg, index=s.index)

    # Regime label and confidence
    if len(filtered_cp) == 0:
        regime_label = "stable"
        confidence = 0.85
        explanation = (
            f"CUSUM analysis: no significant mean shifts detected "
            f"(threshold={threshold:.4f}). The series appears stable "
            f"with no structural breaks."
        )
    else:
        regime_label = "regime_shift"
        confidence = min(0.95, 0.5 + len(filtered_cp) * 0.1)
        cp_str = ", ".join(str(s.index[cp]) for cp in filtered_cp[:5])
        explanation = (
            f"CUSUM analysis: {len(filtered_cp)} change point(s) detected "
            f"(threshold={threshold:.4f}). Change points at indices: "
            f"{cp_str}. The series exhibits structural breaks."
        )

    return MathResult(
        analysis_name=name,
        description=(
            "CUSUM (Cumulative Sum) control chart detects mean shifts "
            "by accumulating deviations from the mean.  When the "
            "cumulative sum exceeds a threshold, a change point is "
            "flagged."
        ),
        value={
            "cusum_positive": cusum_pos_series,
            "cusum_negative": cusum_neg_series,
            "change_points": filtered_cp,
            "threshold": float(threshold),
            "mean": mean_val,
            "std": std_val,
        },
        interpretation=explanation,
        assumptions=[
            "Data is a time series.",
            "Deviations from the mean are approximately normally distributed.",
        ],
        warnings=[] if std_val > 0 else ["Standard deviation is zero; threshold set to 1.0."],
        metadata={
            "n": n,
            "n_change_points": len(filtered_cp),
            "change_points": filtered_cp,
            "threshold": float(threshold),
            "regime_label": regime_label,
            "confidence": float(confidence),
        },
        visualization_recommendations=["line_chart"],
    )


# ---------------------------------------------------------------------------
# Bayesian Change Point
# ---------------------------------------------------------------------------


def bayesian_change_point(
    series: Any,
    name: str = "bayesian_change_point",
) -> MathResult:
    """Approximate Bayesian change-point detection.

    Uses a likelihood-ratio approach to identify the most probable
    change point in the series.  The series is split at each candidate
    point, and the likelihood of the two segments being drawn from
    different distributions is computed.

    Parameters
    ----------
    series : pandas.Series, numpy.ndarray, or list
        The input time series.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result containing the detected change point, posterior
        probability, regime label, confidence, and explanation.
    """
    s = _validate_series(series, min_length=10)
    n = len(s)
    values = s.to_numpy(dtype=float)

    # Compute the likelihood ratio for each potential change point
    # Using a normal model: the series is split at point k, and we
    # compute the likelihood of the two segments having different means
    log_likelihoods = np.zeros(n)

    for k in range(2, n - 1):
        left = values[:k]
        right = values[k:]

        if len(left) < 2 or len(right) < 2:
            continue

        # MLE for each segment
        mu_left = float(np.mean(left))
        mu_right = float(np.mean(right))
        var_left = float(np.var(left, ddof=1)) if len(left) > 1 else 1e-10
        var_right = float(np.var(right, ddof=1)) if len(right) > 1 else 1e-10

        if var_left <= 0 or var_right <= 0:
            continue

        # Log-likelihood under the two-segment model
        ll_left = (
            -0.5
            * len(left)
            * (np.log(2 * np.pi * var_left) + np.sum((left - mu_left) ** 2) / var_left)
        )
        ll_right = (
            -0.5
            * len(right)
            * (np.log(2 * np.pi * var_right) + np.sum((right - mu_right) ** 2) / var_right)
        )

        # Log-likelihood under the null (single segment)
        mu_all = float(np.mean(values))
        var_all = float(np.var(values, ddof=1)) if n > 1 else 1e-10
        if var_all <= 0:
            continue

        ll_null = (
            -0.5 * n * (np.log(2 * np.pi * var_all) + np.sum((values - mu_all) ** 2) / var_all)
        )

        # Log-likelihood ratio
        log_likelihoods[k] = ll_left + ll_right - ll_null

    # Find the most likely change point
    best_cp = int(np.argmax(log_likelihoods))
    best_llr = float(log_likelihoods[best_cp])

    # Convert to a probability using a softmax-like transformation
    # The posterior probability is approximated by:
    # P(change at k) ∝ exp(llr_k)
    # We normalize over all candidate points
    valid_llr = log_likelihoods[2 : n - 1]
    if len(valid_llr) > 0 and np.max(valid_llr) > 0:
        # Softmax
        exp_llr = np.exp(valid_llr - np.max(valid_llr))
        probs = exp_llr / np.sum(exp_llr)
        posterior_prob = float(probs[best_cp - 2]) if best_cp >= 2 else 0.0
    else:
        posterior_prob = 0.0

    # Regime label and confidence
    if posterior_prob > 0.5:
        regime_label = "change_point"
        confidence = min(0.95, posterior_prob)
        explanation = (
            f"Bayesian change-point analysis: change point detected at "
            f"index {best_cp} (timestamp: {s.index[best_cp]}). "
            f"Posterior probability: {posterior_prob:.4f}. "
            f"The series is split into two segments with different "
            f"statistical properties."
        )
    else:
        regime_label = "no_change"
        confidence = 0.70
        explanation = (
            f"Bayesian change-point analysis: no significant change "
            f"point detected. Best candidate at index {best_cp} with "
            f"posterior probability {posterior_prob:.4f} (below 0.5 "
            f"threshold). The series appears to be from a single "
            f"regime."
        )

    return MathResult(
        analysis_name=name,
        description=(
            "Bayesian change-point detection approximates the posterior "
            "probability of a structural break at each point in the "
            "series using a likelihood-ratio approach."
        ),
        value={
            "change_point": best_cp,
            "posterior_probability": posterior_prob,
            "log_likelihood_ratio": best_llr,
            "change_point_timestamp": s.index[best_cp],
        },
        interpretation=explanation,
        assumptions=[
            "Data is a time series.",
            "Segments are approximately normally distributed.",
        ],
        warnings=[] if best_llr > 0 else ["No significant change point detected."],
        metadata={
            "n": n,
            "change_point": best_cp,
            "posterior_probability": posterior_prob,
            "regime_label": regime_label,
            "confidence": float(confidence),
        },
        visualization_recommendations=["line_chart"],
    )


# ---------------------------------------------------------------------------
# Volatility Regime Detection
# ---------------------------------------------------------------------------


def volatility_regime_detection(
    series: Any,
    window: int = 20,
    name: str = "volatility_regime",
) -> MathResult:
    """Detect high/low volatility regimes using rolling standard deviation.

    Computes the rolling standard deviation and classifies each window
    as high, medium, or low volatility relative to the overall standard
    deviation.

    Parameters
    ----------
    series : pandas.Series, numpy.ndarray, or list
        The input time series.
    window : int, optional
        Rolling window size, by default 20.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result containing the rolling volatility series, regime
        labels, confidence, and explanation.
    """
    s = _validate_series(series, min_length=window)
    n = len(s)

    rolling_std = s.rolling(window=window, min_periods=1).std()
    overall_std = scalar_float(s.std(ddof=1))

    if overall_std == 0:
        overall_std = 1e-10

    # Classify each window
    vol_series = rolling_std / overall_std

    regime_labels = pd.Series(index=s.index, dtype=object)
    for idx in s.index:
        vol = vol_series.loc[idx]
        if pd.isna(vol):
            regime_labels.loc[idx] = "unknown"
        elif vol > 1.5:
            regime_labels.loc[idx] = "high_volatility"
        elif vol < 0.5:
            regime_labels.loc[idx] = "low_volatility"
        else:
            regime_labels.loc[idx] = "normal_volatility"

    # Summary
    valid_vol = vol_series.dropna()
    if len(valid_vol) > 0:
        latest_vol = float(valid_vol.iloc[-1])
        avg_vol = float(valid_vol.mean())
    else:
        latest_vol = 0.0
        avg_vol = 0.0

    # Determine the current regime
    if latest_vol > 1.5:
        current_regime = "high_volatility"
        confidence = min(0.95, 0.5 + (latest_vol - 1.5) / 2.0)
    elif latest_vol < 0.5:
        current_regime = "low_volatility"
        confidence = min(0.95, 0.5 + (0.5 - latest_vol) / 2.0)
    else:
        current_regime = "normal_volatility"
        confidence = 0.80

    explanation = (
        f"Volatility regime: {current_regime} "
        f"(latest rolling std / overall std = {latest_vol:.4f}, "
        f"average = {avg_vol:.4f}). "
        f"High volatility (>1.5x overall) indicates turbulent periods; "
        f"low volatility (<0.5x overall) indicates calm periods."
    )

    return MathResult(
        analysis_name=name,
        description=(
            "Volatility regime detection classifies each rolling window "
            "as high, normal, or low volatility relative to the overall "
            "standard deviation of the series."
        ),
        value={
            "rolling_volatility": rolling_std,
            "volatility_ratio": vol_series,
            "regime_labels": regime_labels,
            "current_regime": current_regime,
        },
        interpretation=explanation,
        assumptions=[
            "Data is a time series.",
            f"Window size: {window}.",
        ],
        warnings=[],
        metadata={
            "window": window,
            "n": n,
            "current_regime": current_regime,
            "confidence": float(confidence),
            "latest_volatility_ratio": latest_vol,
            "avg_volatility_ratio": avg_vol,
        },
        visualization_recommendations=["line_chart"],
    )


# ---------------------------------------------------------------------------
# Trend Regime Classification
# ---------------------------------------------------------------------------


def trend_regime_classification(
    series: Any,
    window: int = 20,
    name: str = "trend_regime",
) -> MathResult:
    """Classify the trend regime as uptrend, downtrend, or sideways.

    Uses a rolling linear regression to determine the slope of the
    trend in each window, then classifies the overall regime based on
    the average and latest slopes.

    Parameters
    ----------
    series : pandas.Series, numpy.ndarray, or list
        The input time series.
    window : int, optional
        Rolling window size, by default 20.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result containing the rolling slope series, regime label,
        confidence, and explanation.
    """
    s = _validate_series(series, min_length=window)
    n = len(s)
    values = s.to_numpy(dtype=float)

    # Compute rolling regression slopes
    slopes = np.full(n, np.nan)
    for i in range(n - window + 1):
        chunk = values[i : i + window]
        x = np.arange(window, dtype=float)
        x_mean = x.mean()
        y_mean = chunk.mean()
        ss_xx = np.sum((x - x_mean) ** 2)
        ss_xy = np.sum((x - x_mean) * (chunk - y_mean))
        if ss_xx > 0:
            slopes[i + window - 1] = ss_xy / ss_xx

    slope_series = pd.Series(slopes, index=s.index)

    # Classify regime
    valid_slopes = slope_series.dropna()
    if len(valid_slopes) == 0:
        regime_label = "unknown"
        confidence = 0.0
        explanation = "Insufficient data for trend regime classification."
    else:
        avg_slope = float(valid_slopes.mean())
        latest_slope = float(valid_slopes.iloc[-1])

        # Normalize slope by the series' overall range
        series_range = float(values.max() - values.min())
        if series_range == 0:
            series_range = 1e-10

        normalized_slope = avg_slope / series_range * n

        if normalized_slope > 0.01 and latest_slope > 0:
            regime_label = "uptrend"
            confidence = min(0.95, 0.5 + abs(normalized_slope) * 2)
            explanation = (
                f"Trend regime: **uptrend**. Average slope={avg_slope:.6f} "
                f"per period, latest slope={latest_slope:.6f}. "
                f"Normalized slope={normalized_slope:.4f}. "
                f"The series is in a sustained upward trend."
            )
        elif normalized_slope < -0.01 and latest_slope < 0:
            regime_label = "downtrend"
            confidence = min(0.95, 0.5 + abs(normalized_slope) * 2)
            explanation = (
                f"Trend regime: **downtrend**. Average slope={avg_slope:.6f} "
                f"per period, latest slope={latest_slope:.6f}. "
                f"Normalized slope={normalized_slope:.4f}. "
                f"The series is in a sustained downward trend."
            )
        else:
            regime_label = "sideways"
            confidence = 0.80
            explanation = (
                f"Trend regime: **sideways**. Average slope={avg_slope:.6f} "
                f"per period, latest slope={latest_slope:.6f}. "
                f"Normalized slope={normalized_slope:.4f}. "
                f"The series is range-bound with no clear trend."
            )

    return MathResult(
        analysis_name=name,
        description=(
            "Trend regime classification uses rolling linear regression "
            "to determine the slope of the trend and classifies the "
            "overall regime as uptrend, downtrend, or sideways."
        ),
        value={
            "rolling_slope": slope_series,
            "regime_label": regime_label,
            "confidence": float(confidence),
        },
        interpretation=explanation,
        assumptions=[
            "Data is a time series.",
            f"Window size: {window}.",
        ],
        warnings=[],
        metadata={
            "window": window,
            "n": n,
            "regime_label": regime_label,
            "confidence": float(confidence),
        },
        visualization_recommendations=["line_chart"],
    )


# ---------------------------------------------------------------------------
# Module-level run function for TimeSeriesEngine integration
# ---------------------------------------------------------------------------


def run(
    df: pd.DataFrame,
    columns: list[str] | None = None,
    window: int = 20,
) -> list[MathResult]:
    """Run regime detection on the DataFrame.

    Parameters
    ----------
    df : pandas.DataFrame
        The input data.
    columns : list of str, optional
        Columns to analyze.  If ``None``, all numeric columns.
    window : int, optional
        Rolling window size, by default 20.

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
        if len(series) < window:
            continue

        # CUSUM
        try:
            results.append(cusum(series, name=f"{col}_cusum"))
        except Exception as exc:
            logger.warning("cusum failed for %s: %s", col, exc)

        # Bayesian change point
        try:
            if len(series) >= 10:
                results.append(bayesian_change_point(series, name=f"{col}_bayesian_change_point"))
        except Exception as exc:
            logger.warning("bayesian_change_point failed for %s: %s", col, exc)

        # Volatility regime detection
        try:
            results.append(
                volatility_regime_detection(
                    series,
                    window=window,
                    name=f"{col}_volatility_regime",
                )
            )
        except Exception as exc:
            logger.warning("volatility_regime_detection failed for %s: %s", col, exc)

        # Trend regime classification
        try:
            results.append(
                trend_regime_classification(
                    series,
                    window=window,
                    name=f"{col}_trend_regime",
                )
            )
        except Exception as exc:
            logger.warning("trend_regime_classification failed for %s: %s", col, exc)

    return results
