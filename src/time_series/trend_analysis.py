"""Trend analysis module for QuantLab.

This module provides reusable methods for analyzing trends in time-series
data.  Each function operates on a pandas Series (or array-like) and
returns a :class:`~math_engine.result.MathResult` object containing the
computed value(s), a plain-English interpretation, assumptions, warnings,
and optional visualization recommendations.

Functions
---------
rolling_trend_strength
    Measure the strength of a trend within a rolling window using the
    R² of a rolling linear regression.
linear_trend_estimation
    Fit an ordinary-least-squares linear trend line and report slope,
    intercept, and goodness-of-fit.
polynomial_trend_estimation
    Fit a polynomial trend of arbitrary degree.
rolling_regression
    Compute the rolling slope (and optionally intercept) of a linear
    regression over a moving window.
moving_average_trend
    Compute a simple moving average trend line.
exponential_trend
    Compute an exponentially weighted moving average trend line.
cross_correlation
    Compute the cross-correlation between two series at multiple lags.
lag_correlation
    Compute the autocorrelation of a series at multiple lags.
"""

from __future__ import annotations

import logging
from typing import Any, cast

import numpy as np
import pandas as pd
from pandas_utils import as_series, scalar_float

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


def _validate_series(data: Any, name: str = "data", min_length: int = 2) -> pd.Series:
    """Validate and convert input to a 1-D pandas Series of floats.

    Parameters
    ----------
    data : pandas.Series, numpy.ndarray, or list
        The input data.
    name : str, optional
        Name used in error messages, by default "data".
    min_length : int, optional
        Minimum number of non-null observations required, by default 2.

    Returns
    -------
    pandas.Series
        A Series wrapping *data* with NaN values dropped.

    Raises
    ------
    ValueError
        If the data is None, empty, or has fewer than *min_length*
        non-null observations.
    TypeError
        If the data is a DataFrame.
    """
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
# Rolling Trend Strength
# ---------------------------------------------------------------------------


def rolling_trend_strength(
    series: Any,
    window: int = 20,
    min_periods: int | None = None,
    name: str = "rolling_trend_strength",
) -> MathResult:
    """Measure the strength of a trend within a rolling window.

    For each rolling window the function fits a linear regression of the
    series against time and records the R² (coefficient of determination).
    R² ranges from 0 (no linear trend) to 1 (perfect linear trend).

    Parameters
    ----------
    series : pandas.Series, numpy.ndarray, or list
        The input time series.
    window : int, optional
        Rolling window size, by default 20.
    min_periods : int, optional
        Minimum observations in the window.  Defaults to *window*.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result containing the rolling R² series and a summary
        interpretation.
    """
    s = _validate_series(series, min_length=window)
    if min_periods is None:
        min_periods = window

    n = len(s)
    r_squared_values = np.full(n, np.nan)

    for i in range(n - window + 1):
        chunk = s.iloc[i : i + window]
        x = np.arange(window, dtype=float)
        y = chunk.to_numpy(dtype=float)
        # OLS: y = a + b*x
        x_mean = x.mean()
        y_mean = y.mean()
        ss_xx = np.sum((x - x_mean) ** 2)
        ss_xy = np.sum((x - x_mean) * (y - y_mean))
        ss_yy = np.sum((y - y_mean) ** 2)
        if ss_xx == 0 or ss_yy == 0:
            r_squared_values[i + window - 1] = 0.0
        else:
            slope = ss_xy / ss_xx
            intercept = y_mean - slope * x_mean
            y_pred = intercept + slope * x
            ss_res = np.sum((y - y_pred) ** 2)
            r_squared_values[i + window - 1] = 1.0 - ss_res / ss_yy

    r_squared_series = pd.Series(r_squared_values, index=s.index)

    # Summary statistics
    valid = r_squared_series.dropna()
    if len(valid) > 0:
        avg_r2 = float(valid.mean())
        max_r2 = float(valid.max())
        min_r2 = float(valid.min())
    else:
        avg_r2 = max_r2 = min_r2 = 0.0

    if avg_r2 > 0.7:
        interpretation = (
            f"Strong trend detected (avg rolling R²={avg_r2:.4f}). "
            f"The series exhibits a consistent linear trend within "
            f"rolling windows."
        )
    elif avg_r2 > 0.3:
        interpretation = (
            f"Moderate trend detected (avg rolling R²={avg_r2:.4f}). "
            f"The series shows some linear structure within rolling windows."
        )
    else:
        interpretation = (
            f"Weak or no trend detected (avg rolling R²={avg_r2:.4f}). "
            f"The series does not exhibit a strong linear trend within "
            f"rolling windows."
        )

    return MathResult(
        analysis_name=name,
        description=(
            "Rolling trend strength measures the R² of a linear "
            "regression fit within each rolling window, indicating how "
            "well a linear trend explains the variation in that window."
        ),
        value=r_squared_series,
        interpretation=interpretation,
        assumptions=[
            "Data is a time series.",
            f"Window size: {window}.",
        ],
        warnings=[] if len(valid) > 0 else ["No valid windows found."],
        metadata={
            "window": window,
            "n": n,
            "avg_r_squared": avg_r2,
            "max_r_squared": max_r2,
            "min_r_squared": min_r2,
        },
        visualization_recommendations=["line_chart"],
    )


# ---------------------------------------------------------------------------
# Linear Trend Estimation
# ---------------------------------------------------------------------------


def linear_trend_estimation(
    series: Any,
    name: str = "linear_trend",
) -> MathResult:
    """Fit an ordinary-least-squares linear trend line.

    Fits ``y = a + b * t`` where *t* is the time index (0, 1, 2, …).

    Parameters
    ----------
    series : pandas.Series, numpy.ndarray, or list
        The input time series.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result containing the slope, intercept, R², and the fitted
        trend line.
    """
    s = _validate_series(series, min_length=2)
    n = len(s)
    x = np.arange(n, dtype=float)
    y = s.to_numpy(dtype=float)

    x_mean = x.mean()
    y_mean = y.mean()
    ss_xx = np.sum((x - x_mean) ** 2)
    ss_xy = np.sum((x - x_mean) * (y - y_mean))
    ss_yy = np.sum((y - y_mean) ** 2)

    if ss_xx == 0:
        slope = 0.0
        intercept = y_mean
        r_squared = 0.0
    else:
        slope = ss_xy / ss_xx
        intercept = y_mean - slope * x_mean
        y_pred = intercept + slope * x
        ss_res = np.sum((y - y_pred) ** 2)
        r_squared = 1.0 - ss_res / ss_yy if ss_yy > 0 else 0.0

    trend_line = pd.Series(intercept + slope * x, index=s.index)

    # Annualized / per-period slope interpretation
    if slope > 0:
        direction = "upward"
    elif slope < 0:
        direction = "downward"
    else:
        direction = "flat"

    if r_squared > 0.7:
        fit_quality = "strong"
    elif r_squared > 0.3:
        fit_quality = "moderate"
    else:
        fit_quality = "weak"

    interpretation = (
        f"Linear trend: {direction} slope of {slope:.6f} per period "
        f"(intercept={intercept:.6f}), R²={r_squared:.4f} "
        f"({fit_quality} fit). Over {n} observations the trend line "
        f"changes by {slope * (n - 1):.6f}."
    )

    return MathResult(
        analysis_name=name,
        description=(
            "Ordinary-least-squares linear trend estimation fits a "
            "straight line to the time series and reports the slope, "
            "intercept, and coefficient of determination (R²)."
        ),
        value={
            "slope": float(slope),
            "intercept": float(intercept),
            "r_squared": float(r_squared),
            "trend_line": trend_line,
        },
        interpretation=interpretation,
        assumptions=[
            "Linear relationship between time and the series.",
            "Residuals are approximately homoscedastic.",
        ],
        warnings=[],
        metadata={
            "n": n,
            "slope": float(slope),
            "intercept": float(intercept),
            "r_squared": float(r_squared),
        },
        visualization_recommendations=["line_chart"],
    )


# ---------------------------------------------------------------------------
# Polynomial Trend Estimation
# ---------------------------------------------------------------------------


def polynomial_trend_estimation(
    series: Any,
    degree: int = 2,
    name: str = "polynomial_trend",
) -> MathResult:
    """Fit a polynomial trend of arbitrary degree.

    Fits ``y = a₀ + a₁*t + a₂*t² + … + aₚ*tᵖ`` using least squares.

    Parameters
    ----------
    series : pandas.Series, numpy.ndarray, or list
        The input time series.
    degree : int, optional
        The polynomial degree, by default 2.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result containing the polynomial coefficients, R², and the
        fitted trend line.
    """
    s = _validate_series(series, min_length=degree + 1)
    n = len(s)
    x = np.arange(n, dtype=float)
    y = s.to_numpy(dtype=float)

    # Design matrix
    X = np.vander(x, N=degree + 1, increasing=True)
    coeffs, _, rank, _ = np.linalg.lstsq(X, y, rcond=None)

    y_pred = X @ coeffs
    ss_res = np.sum((y - y_pred) ** 2)
    ss_tot = np.sum((y - y_mean) ** 2) if (y_mean := y.mean()) else 0.0
    r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

    trend_line = pd.Series(y_pred, index=s.index)

    # Interpret the leading coefficient (highest degree)
    leading_coeff = float(coeffs[-1])
    if degree == 1:
        curvature_desc = "linear"
    elif leading_coeff > 0:
        curvature_desc = "convex (upward-curving)"
    elif leading_coeff < 0:
        curvature_desc = "concave (downward-curving)"
    else:
        curvature_desc = "flat"

    if r_squared > 0.7:
        fit_quality = "strong"
    elif r_squared > 0.3:
        fit_quality = "moderate"
    else:
        fit_quality = "weak"

    interpretation = (
        f"Polynomial trend (degree {degree}): {curvature_desc}, "
        f"R²={r_squared:.4f} ({fit_quality} fit). "
        f"Coefficients (lowest to highest degree): "
        f"{[f'{c:.6f}' for c in coeffs]}."
    )

    return MathResult(
        analysis_name=name,
        description=(
            f"Polynomial trend estimation fits a degree-{degree} "
            f"polynomial to the time series using least squares."
        ),
        value={
            "coefficients": coeffs.tolist(),
            "r_squared": float(r_squared),
            "trend_line": trend_line,
        },
        interpretation=interpretation,
        assumptions=[
            f"Polynomial of degree {degree} is appropriate for the data.",
            "Residuals are approximately homoscedastic.",
        ],
        warnings=(
            []
            if rank == degree + 1
            else [
                (
                    f"Design matrix rank ({rank}) < degree+1 ({degree + 1}); "
                    f"polynomial may be over-parameterized."
                )
            ]
        ),
        metadata={
            "n": n,
            "degree": degree,
            "r_squared": float(r_squared),
            "coefficients": coeffs.tolist(),
        },
        visualization_recommendations=["line_chart"],
    )


# ---------------------------------------------------------------------------
# Rolling Regression
# ---------------------------------------------------------------------------


def rolling_regression(
    series: Any,
    window: int = 20,
    min_periods: int | None = None,
    name: str = "rolling_regression",
) -> MathResult:
    """Compute the rolling slope of a linear regression.

    For each rolling window, fits ``y = a + b * t`` and records the slope
    *b*.  A positive slope indicates an upward trend in that window;
    a negative slope indicates a downward trend.

    Parameters
    ----------
    series : pandas.Series, numpy.ndarray, or list
        The input time series.
    window : int, optional
        Rolling window size, by default 20.
    min_periods : int, optional
        Minimum observations in the window.  Defaults to *window*.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result containing the rolling slope series and a summary
        interpretation.
    """
    s = _validate_series(series, min_length=window)
    if min_periods is None:
        min_periods = window

    n = len(s)
    slopes = np.full(n, np.nan)
    intercepts = np.full(n, np.nan)
    r_squared_values = np.full(n, np.nan)

    for i in range(n - window + 1):
        chunk = s.iloc[i : i + window]
        x = np.arange(window, dtype=float)
        y = chunk.to_numpy(dtype=float)
        x_mean = x.mean()
        y_mean = y.mean()
        ss_xx = np.sum((x - x_mean) ** 2)
        ss_xy = np.sum((x - x_mean) * (y - y_mean))
        ss_yy = np.sum((y - y_mean) ** 2)
        if ss_xx == 0:
            slopes[i + window - 1] = 0.0
            intercepts[i + window - 1] = y_mean
            r_squared_values[i + window - 1] = 0.0
        else:
            slope = ss_xy / ss_xx
            intercept = y_mean - slope * x_mean
            y_pred = intercept + slope * x
            ss_res = np.sum((y - y_pred) ** 2)
            r2 = 1.0 - ss_res / ss_yy if ss_yy > 0 else 0.0
            slopes[i + window - 1] = slope
            intercepts[i + window - 1] = intercept
            r_squared_values[i + window - 1] = r2

    slope_series = pd.Series(slopes, index=s.index)
    intercept_series = pd.Series(intercepts, index=s.index)
    r2_series = pd.Series(r_squared_values, index=s.index)

    valid_slopes = slope_series.dropna()
    if len(valid_slopes) > 0:
        avg_slope = float(valid_slopes.mean())
        latest_slope = float(valid_slopes.iloc[-1])
    else:
        avg_slope = latest_slope = 0.0

    if latest_slope > 0:
        direction = "upward"
    elif latest_slope < 0:
        direction = "downward"
    else:
        direction = "flat"

    interpretation = (
        f"Rolling regression (window={window}): latest slope={latest_slope:.6f} "
        f"({direction}), average slope={avg_slope:.6f} over {len(valid_slopes)} "
        f"valid windows."
    )

    return MathResult(
        analysis_name=name,
        description=(
            "Rolling regression fits a linear model within each rolling "
            "window and records the slope, intercept, and R²."
        ),
        value={
            "slope": slope_series,
            "intercept": intercept_series,
            "r_squared": r2_series,
        },
        interpretation=interpretation,
        assumptions=[
            "Linear relationship within each window.",
            f"Window size: {window}.",
        ],
        warnings=[],
        metadata={
            "window": window,
            "n": n,
            "avg_slope": avg_slope,
            "latest_slope": latest_slope,
        },
        visualization_recommendations=["line_chart"],
    )


# ---------------------------------------------------------------------------
# Moving Average Trend
# ---------------------------------------------------------------------------


def moving_average_trend(
    series: Any,
    window: int = 20,
    min_periods: int | None = None,
    name: str = "moving_average_trend",
) -> MathResult:
    """Compute a simple moving average trend line.

    Parameters
    ----------
    series : pandas.Series, numpy.ndarray, or list
        The input time series.
    window : int, optional
        Rolling window size, by default 20.
    min_periods : int, optional
        Minimum observations in the window.  Defaults to *window*.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result containing the moving average series and a summary
        interpretation.
    """
    s = _validate_series(series, min_length=window)
    if min_periods is None:
        min_periods = window

    ma = as_series(s.rolling(window=window, min_periods=min_periods).mean())

    valid = ma.dropna()
    if len(valid) > 0:
        latest_ma = scalar_float(valid.iloc[-1])
        overall_mean = scalar_float(s.mean())
        if latest_ma > overall_mean * 1.05:
            trend_desc = "above the overall mean (uptrend)"
        elif latest_ma < overall_mean * 0.95:
            trend_desc = "below the overall mean (downtrend)"
        else:
            trend_desc = "near the overall mean (sideways)"
    else:
        latest_ma = 0.0
        overall_mean = 0.0
        trend_desc = "insufficient data"

    interpretation = (
        f"Moving average (window={window}): latest value={latest_ma:.6f}, "
        f"overall mean={overall_mean:.6f} — {trend_desc}."
    )

    return MathResult(
        analysis_name=name,
        description=(
            "A simple moving average smooths the time series by averaging "
            "over a rolling window, revealing the underlying trend."
        ),
        value=ma,
        interpretation=interpretation,
        assumptions=[
            "Data is a time series.",
            f"Window size: {window}.",
        ],
        warnings=[],
        metadata={
            "window": window,
            "n": len(s),
            "latest_ma": latest_ma,
            "overall_mean": overall_mean,
        },
        visualization_recommendations=["line_chart"],
    )


# ---------------------------------------------------------------------------
# Exponential Trend
# ---------------------------------------------------------------------------


def exponential_trend(
    series: Any,
    span: int = 20,
    adjust: bool = False,
    name: str = "exponential_trend",
) -> MathResult:
    """Compute an exponentially weighted moving average (EMA) trend.

    The EMA applies exponentially decreasing weights to past observations,
    giving more importance to recent values.  The smoothing factor is
    ``alpha = 2 / (span + 1)``.

    Parameters
    ----------
    series : pandas.Series, numpy.ndarray, or list
        The input time series.
    span : int, optional
        The span for the EMA, by default 20.
    adjust : bool, optional
        Whether to use the adjusted (bias-corrected) formula, by default
        ``False``.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result containing the EMA series and a summary interpretation.
    """
    s = _validate_series(series, min_length=2)
    ema = s.ewm(span=span, adjust=adjust).mean()

    valid = ema.dropna()
    if len(valid) > 0:
        latest_ema = float(valid.iloc[-1])
        overall_mean = float(s.mean())
        if latest_ema > overall_mean * 1.05:
            trend_desc = "above the overall mean (uptrend)"
        elif latest_ema < overall_mean * 0.95:
            trend_desc = "below the overall mean (downtrend)"
        else:
            trend_desc = "near the overall mean (sideways)"
    else:
        latest_ema = 0.0
        overall_mean = 0.0
        trend_desc = "insufficient data"

    alpha = 2.0 / (span + 1)
    interpretation = (
        f"Exponential trend (span={span}, alpha={alpha:.4f}): "
        f"latest EMA={latest_ema:.6f}, overall mean={overall_mean:.6f} "
        f"— {trend_desc}."
    )

    return MathResult(
        analysis_name=name,
        description=(
            "An exponentially weighted moving average (EMA) applies "
            "exponentially decreasing weights to past observations, "
            "giving more importance to recent values."
        ),
        value=ema,
        interpretation=interpretation,
        assumptions=[
            "Data is a time series.",
            f"Span: {span}, alpha: {alpha:.4f}.",
        ],
        warnings=[],
        metadata={
            "span": span,
            "alpha": alpha,
            "n": len(s),
            "latest_ema": latest_ema,
            "overall_mean": overall_mean,
        },
        visualization_recommendations=["line_chart"],
    )


# ---------------------------------------------------------------------------
# Cross-Correlation
# ---------------------------------------------------------------------------


def cross_correlation(
    series1: Any,
    series2: Any,
    max_lag: int = 10,
    name: str = "cross_correlation",
) -> MathResult:
    """Compute the cross-correlation between two series at multiple lags.

    For each lag *k* in ``[-max_lag, +max_lag]``, computes the Pearson
    correlation between ``series1[t]`` and ``series2[t+k]``.

    Parameters
    ----------
    series1 : pandas.Series, numpy.ndarray, or list
        The first input series.
    series2 : pandas.Series, numpy.ndarray, or list
        The second input series.
    max_lag : int, optional
        Maximum lag to compute, by default 10.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result containing the cross-correlation values at each lag and
        a summary interpretation.
    """
    s1 = _validate_series(series1, name="series1", min_length=max_lag + 2)
    s2 = _validate_series(series2, name="series2", min_length=max_lag + 2)

    if len(s1) != len(s2):
        min_len = min(len(s1), len(s2))
        s1 = s1.iloc[:min_len]
        s2 = s2.iloc[:min_len]

    lags = list(range(-max_lag, max_lag + 1))
    cc_values = []

    for lag in lags:
        if lag < 0:
            a = s1.iloc[:lag]
            b = s2.iloc[-lag:]
        elif lag > 0:
            a = s1.iloc[lag:]
            b = s2.iloc[:-lag]
        else:
            a = s1
            b = s2

        if len(a) < 2:
            cc_values.append(float("nan"))
            continue

        a_mean = a.mean()
        b_mean = b.mean()
        a_std = a.std()
        b_std = b.std()

        if a_std == 0 or b_std == 0:
            cc_values.append(0.0)
        else:
            cc = float(np.mean((a - a_mean) * (b - b_mean)) / (a_std * b_std))
            cc_values.append(cc)

    cc_series = pd.Series(cc_values, index=lags)

    # Find the lag with the strongest correlation
    valid_cc = cc_series.dropna()
    if len(valid_cc) > 0:
        best_lag = int(cast("Any", valid_cc.abs().idxmax()))
        best_cc = scalar_float(valid_cc.loc[best_lag])
    else:
        best_lag = 0
        best_cc = 0.0

    if abs(best_cc) > 0.7:
        strength = "strong"
    elif abs(best_cc) > 0.3:
        strength = "moderate"
    else:
        strength = "weak"

    interpretation = (
        f"Cross-correlation: strongest correlation at lag {best_lag} "
        f"(r={best_cc:.4f}, {strength}). "
        f"Positive lag means series2 leads series1; negative lag means "
        f"series1 leads series2."
    )

    return MathResult(
        analysis_name=name,
        description=(
            "Cross-correlation measures the correlation between two "
            "series at various time lags, helping identify lead-lag "
            "relationships."
        ),
        value=cc_series,
        interpretation=interpretation,
        assumptions=[
            "Both series are numeric and of equal length.",
            f"Max lag: {max_lag}.",
        ],
        warnings=[],
        metadata={
            "max_lag": max_lag,
            "best_lag": best_lag,
            "best_correlation": best_cc,
            "n": len(s1),
        },
        visualization_recommendations=["line_chart"],
    )


# ---------------------------------------------------------------------------
# Lag Correlation
# ---------------------------------------------------------------------------


def lag_correlation(
    series: Any,
    max_lag: int = 10,
    name: str = "lag_correlation",
) -> MathResult:
    """Compute the autocorrelation of a series at multiple lags.

    For each lag *k* in ``[0, max_lag]``, computes the Pearson
    autocorrelation of the series with itself shifted by *k* periods.

    Parameters
    ----------
    series : pandas.Series, numpy.ndarray, or list
        The input time series.
    max_lag : int, optional
        Maximum lag to compute, by default 10.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result containing the autocorrelation values at each lag and
        a summary interpretation.
    """
    s = _validate_series(series, min_length=max_lag + 2)
    n = len(s)

    lags = list(range(max_lag + 1))
    acf_values = []

    for lag in lags:
        if lag == 0:
            acf_values.append(1.0)
        else:
            a = s.iloc[: n - lag]
            b = s.iloc[lag:]
            if len(a) < 2:
                acf_values.append(float("nan"))
                continue
            a_mean = a.mean()
            b_mean = b.mean()
            a_std = a.std()
            b_std = b.std()
            if a_std == 0 or b_std == 0:
                acf_values.append(0.0)
            else:
                ac = float(np.mean((a - a_mean) * (b - b_mean)) / (a_std * b_std))
                acf_values.append(ac)

    acf_series = pd.Series(acf_values, index=lags)

    # Confidence interval (Bartlett's approximation)
    ci = 1.96 / np.sqrt(n)

    # Determine if there is significant autocorrelation
    significant_lags = [lag for lag in lags if lag > 0 and abs(acf_series.loc[lag]) > ci]

    if len(significant_lags) > 0:
        interpretation = (
            f"Lag correlation: {len(significant_lags)} lag(s) show "
            f"significant autocorrelation (95% CI: ±{ci:.4f}). "
            f"Significant lags: {significant_lags}. "
            f"Lag-1 autocorrelation: {acf_series.loc[1]:.4f}."
        )
    else:
        interpretation = (
            f"Lag correlation: no significant autocorrelation detected "
            f"(95% CI: ±{ci:.4f}). Lag-1 autocorrelation: "
            f"{acf_series.loc[1]:.4f}."
        )

    return MathResult(
        analysis_name=name,
        description=(
            "Lag correlation (autocorrelation function) measures the "
            "linear correlation of a series with lagged versions of "
            "itself, helping identify serial dependence."
        ),
        value=acf_series,
        interpretation=interpretation,
        assumptions=[
            "Data is a time series.",
            f"Max lag: {max_lag}.",
        ],
        warnings=[],
        metadata={
            "max_lag": max_lag,
            "n": n,
            "ci_95": float(ci),
            "significant_lags": significant_lags,
            "lag_1_autocorrelation": float(acf_series.loc[1]),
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
    """Run trend analysis on the DataFrame.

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
        if len(series) < 3:
            continue

        # Rolling trend strength
        try:
            if len(series) >= window:
                results.append(
                    rolling_trend_strength(
                        series,
                        window=window,
                        name=f"{col}_rolling_trend_strength",
                    )
                )
        except Exception as exc:
            logger.warning("rolling_trend_strength failed for %s: %s", col, exc)

        # Linear trend estimation
        try:
            results.append(linear_trend_estimation(series, name=f"{col}_linear_trend"))
        except Exception as exc:
            logger.warning("linear_trend_estimation failed for %s: %s", col, exc)

        # Polynomial trend estimation
        try:
            if len(series) >= 3:
                results.append(
                    polynomial_trend_estimation(
                        series,
                        degree=2,
                        name=f"{col}_polynomial_trend",
                    )
                )
        except Exception as exc:
            logger.warning("polynomial_trend_estimation failed for %s: %s", col, exc)

        # Rolling regression
        try:
            if len(series) >= window:
                results.append(
                    rolling_regression(
                        series,
                        window=window,
                        name=f"{col}_rolling_regression",
                    )
                )
        except Exception as exc:
            logger.warning("rolling_regression failed for %s: %s", col, exc)

        # Moving average trend
        try:
            if len(series) >= window:
                results.append(
                    moving_average_trend(
                        series,
                        window=window,
                        name=f"{col}_moving_average_trend",
                    )
                )
        except Exception as exc:
            logger.warning("moving_average_trend failed for %s: %s", col, exc)

        # Exponential trend
        try:
            results.append(
                exponential_trend(
                    series,
                    span=window,
                    name=f"{col}_exponential_trend",
                )
            )
        except Exception as exc:
            logger.warning("exponential_trend failed for %s: %s", col, exc)

        # Lag correlation
        try:
            if len(series) >= 12:
                results.append(
                    lag_correlation(
                        series,
                        max_lag=min(10, len(series) // 2),
                        name=f"{col}_lag_correlation",
                    )
                )
        except Exception as exc:
            logger.warning("lag_correlation failed for %s: %s", col, exc)

    # Cross-correlation between first two columns
    if len(columns) >= 2:
        col1, col2 = columns[0], columns[1]
        s1 = df[col1].dropna()
        s2 = df[col2].dropna()
        if len(s1) >= 12 and len(s2) >= 12:
            try:
                results.append(
                    cross_correlation(
                        s1,
                        s2,
                        max_lag=min(10, len(s1) // 2),
                        name=f"{col1}_{col2}_cross_correlation",
                    )
                )
            except Exception as exc:
                logger.warning("cross_correlation failed: %s", exc)

    return results
