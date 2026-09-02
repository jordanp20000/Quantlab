"""Forecasting tools module for QuantLab.

This module provides analytical forecasting helpers that produce point
forecasts together with confidence intervals.  Each function returns a
:class:`~math_engine.result.MathResult` object.

Functions
---------
exponential_smoothing
    Simple exponential smoothing with confidence intervals.
holt_trend
    Holt's linear trend method (double exponential smoothing).
holt_winters
    Holt-Winters triple exponential smoothing with seasonality.
moving_average_forecast
    Forecast using the trailing moving average.
rolling_window_forecast
    Forecast using a rolling-window regression approach.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from pandas_utils import as_series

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


def _validate_series(data: Any, name: str = "data", min_length: int = 3) -> pd.Series:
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


def _confidence_interval(
    forecast: np.ndarray,
    residuals: np.ndarray,
    horizon: int,
    confidence: float = 0.95,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute confidence intervals for a forecast.

    Uses the standard error of the residuals and the normal
    approximation to construct prediction intervals.

    Parameters
    ----------
    forecast : numpy.ndarray
        The point forecast values.
    residuals : numpy.ndarray
        The in-sample residuals used to estimate the forecast error.
    horizon : int
        The forecast horizon.
    confidence : float, optional
        The confidence level, by default 0.95.

    Returns
    -------
    tuple of numpy.ndarray
        (lower_bound, upper_bound) arrays.
    """
    std_err = 1.0 if len(residuals) < 2 else float(np.std(residuals, ddof=1))

    # z-score for the confidence level
    try:
        from scipy import stats as sp_stats

        z = float(sp_stats.norm.ppf((1 + confidence) / 2))
    except ImportError:
        # Fallback z-scores
        z_table = {0.90: 1.645, 0.95: 1.96, 0.99: 2.576}
        z = z_table.get(confidence, 1.96)

    # Prediction interval widens with the square root of the horizon
    # For multi-step forecasts, the interval grows as sqrt(h)
    steps = np.arange(1, horizon + 1)
    margin = z * std_err * np.sqrt(steps)

    lower = forecast - margin
    upper = forecast + margin
    return lower, upper


# ---------------------------------------------------------------------------
# Exponential Smoothing
# ---------------------------------------------------------------------------


def exponential_smoothing(
    series: Any,
    alpha: float = 0.3,
    horizon: int = 5,
    confidence: float = 0.95,
    name: str = "exponential_smoothing",
) -> MathResult:
    """Simple exponential smoothing with confidence intervals.

    The forecast for all future periods is the last smoothed value.

    Parameters
    ----------
    series : pandas.Series, numpy.ndarray, or list
        The input time series.
    alpha : float, optional
        Smoothing factor (0 < alpha <= 1), by default 0.3.
    horizon : int, optional
        Number of periods to forecast, by default 5.
    confidence : float, optional
        Confidence level for the interval, by default 0.95.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result containing the forecast, confidence intervals, and
        the smoothed series.
    """
    s = _validate_series(series, min_length=3)
    n = len(s)
    values = s.to_numpy(dtype=float)

    if not (0 < alpha <= 1):
        raise ValueError(f"alpha must be in (0, 1], got {alpha}.")

    # Compute EMA
    ema = np.zeros(n)
    ema[0] = values[0]
    for i in range(1, n):
        ema[i] = alpha * values[i] + (1 - alpha) * ema[i - 1]

    ema_series = pd.Series(ema, index=s.index)

    # Forecast: all future values = last EMA
    last_ema = float(ema[-1])
    forecast_values = np.full(horizon, last_ema)

    # Residuals for confidence interval
    residuals = values - ema

    lower, upper = _confidence_interval(forecast_values, residuals, horizon, confidence)

    forecast_index = pd.RangeIndex(start=n, stop=n + horizon, name=s.index.name)
    forecast_series = pd.Series(forecast_values, index=forecast_index)
    lower_series = pd.Series(lower, index=forecast_index)
    upper_series = pd.Series(upper, index=forecast_index)

    interpretation = (
        f"Exponential smoothing (alpha={alpha}): forecast for next "
        f"{horizon} period(s) = {last_ema:.6f} (constant). "
        f"{confidence:.0%} confidence interval: "
        f"[{lower[-1]:.6f}, {upper[-1]:.6f}] for the last forecast "
        f"period."
    )

    return MathResult(
        analysis_name=name,
        description=(
            "Simple exponential smoothing forecasts future values as a "
            "weighted average of past observations, with weights "
            "decreasing exponentially.  The forecast for all future "
            "periods is the last smoothed value."
        ),
        value={
            "forecast": forecast_series,
            "lower_bound": lower_series,
            "upper_bound": upper_series,
            "smoothed": ema_series,
            "alpha": alpha,
            "horizon": horizon,
        },
        interpretation=interpretation,
        assumptions=[
            "The series has no trend or seasonality.",
            f"Smoothing factor alpha: {alpha}.",
        ],
        warnings=[] if alpha > 0.01 else ["Very small alpha may cause slow adaptation to changes."],
        metadata={
            "alpha": alpha,
            "horizon": horizon,
            "n": n,
            "last_smoothed": last_ema,
            "confidence_level": confidence,
        },
        visualization_recommendations=["line_chart"],
    )


# ---------------------------------------------------------------------------
# Holt Trend (Double Exponential Smoothing)
# ---------------------------------------------------------------------------


def holt_trend(
    series: Any,
    alpha: float = 0.3,
    beta: float = 0.1,
    horizon: int = 5,
    confidence: float = 0.95,
    name: str = "holt_trend",
) -> MathResult:
    """Holt's linear trend method (double exponential smoothing).

    Extends simple exponential smoothing to capture trends by
    maintaining both a level and a trend component.

    Parameters
    ----------
    series : pandas.Series, numpy.ndarray, or list
        The input time series.
    alpha : float, optional
        Level smoothing factor, by default 0.3.
    beta : float, optional
        Trend smoothing factor, by default 0.1.
    horizon : int, optional
        Number of periods to forecast, by default 5.
    confidence : float, optional
        Confidence level for the interval, by default 0.95.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result containing the forecast, confidence intervals, and
        the level/trend components.
    """
    s = _validate_series(series, min_length=3)
    n = len(s)
    values = s.to_numpy(dtype=float)

    if not (0 < alpha <= 1):
        raise ValueError(f"alpha must be in (0, 1], got {alpha}.")
    if not (0 < beta <= 1):
        raise ValueError(f"beta must be in (0, 1], got {beta}.")

    # Holt's linear trend method
    level = np.zeros(n)
    trend = np.zeros(n)
    level[0] = values[0]
    trend[0] = values[1] - values[0] if n > 1 else 0.0

    for i in range(1, n):
        new_level = alpha * values[i] + (1 - alpha) * (level[i - 1] + trend[i - 1])
        new_trend = beta * (new_level - level[i - 1]) + (1 - beta) * trend[i - 1]
        level[i] = new_level
        trend[i] = new_trend

    # Forecast: level + h * trend
    last_level = float(level[-1])
    last_trend = float(trend[-1])
    forecast_values = np.array([last_level + (h + 1) * last_trend for h in range(horizon)])

    # Fitted values for residuals
    fitted = level[:-1] + trend[:-1]
    residuals = values[1:] - fitted

    lower, upper = _confidence_interval(forecast_values, residuals, horizon, confidence)

    forecast_index = pd.RangeIndex(start=n, stop=n + horizon, name=s.index.name)
    forecast_series = pd.Series(forecast_values, index=forecast_index)
    lower_series = pd.Series(lower, index=forecast_index)
    upper_series = pd.Series(upper, index=forecast_index)

    level_series = pd.Series(level, index=s.index)
    trend_series = pd.Series(trend, index=s.index)

    interpretation = (
        f"Holt's trend method (alpha={alpha}, beta={beta}): "
        f"forecast for next {horizon} period(s) starts at "
        f"{forecast_values[0]:.6f} with trend {last_trend:.6f} per period. "
        f"{confidence:.0%} confidence interval for last period: "
        f"[{lower[-1]:.6f}, {upper[-1]:.6f}]."
    )

    return MathResult(
        analysis_name=name,
        description=(
            "Holt's linear trend method (double exponential smoothing) "
            "extends simple exponential smoothing to capture trends by "
            "maintaining both a level and a trend component."
        ),
        value={
            "forecast": forecast_series,
            "lower_bound": lower_series,
            "upper_bound": upper_series,
            "level": level_series,
            "trend": trend_series,
            "alpha": alpha,
            "beta": beta,
            "horizon": horizon,
        },
        interpretation=interpretation,
        assumptions=[
            "The series has a trend but no seasonality.",
            f"Level alpha: {alpha}, Trend beta: {beta}.",
        ],
        warnings=[],
        metadata={
            "alpha": alpha,
            "beta": beta,
            "horizon": horizon,
            "n": n,
            "last_level": last_level,
            "last_trend": last_trend,
            "confidence_level": confidence,
        },
        visualization_recommendations=["line_chart"],
    )


# ---------------------------------------------------------------------------
# Holt-Winters (Triple Exponential Smoothing)
# ---------------------------------------------------------------------------


def holt_winters(
    series: Any,
    seasonal_periods: int = 12,
    alpha: float = 0.3,
    beta: float = 0.1,
    gamma: float = 0.1,
    horizon: int = 5,
    confidence: float = 0.95,
    name: str = "holt_winters",
) -> MathResult:
    """Holt-Winters triple exponential smoothing with seasonality.

    Extends Holt's method to capture level, trend, and seasonal
    components.  Uses the additive seasonal model.

    Parameters
    ----------
    series : pandas.Series, numpy.ndarray, or list
        The input time series.
    seasonal_periods : int, optional
        Number of periods in a season, by default 12.
    alpha : float, optional
        Level smoothing factor, by default 0.3.
    beta : float, optional
        Trend smoothing factor, by default 0.1.
    gamma : float, optional
        Seasonal smoothing factor, by default 0.1.
    horizon : int, optional
        Number of periods to forecast, by default 5.
    confidence : float, optional
        Confidence level for the interval, by default 0.95.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result containing the forecast, confidence intervals, and
        the level/trend/seasonal components.
    """
    s = _validate_series(series, min_length=seasonal_periods * 2)
    n = len(s)
    values = s.to_numpy(dtype=float)

    if not (0 < alpha <= 1):
        raise ValueError(f"alpha must be in (0, 1], got {alpha}.")
    if not (0 < beta <= 1):
        raise ValueError(f"beta must be in (0, 1], got {beta}.")
    if not (0 < gamma <= 1):
        raise ValueError(f"gamma must be in (0, 1], got {gamma}.")

    # Initialise seasonal indices
    # Use the average of each seasonal period
    n_seasons = n // seasonal_periods
    if n_seasons < 1:
        n_seasons = 1
    seasonals = np.zeros(seasonal_periods)
    for i in range(seasonal_periods):
        indices = [
            i + j * seasonal_periods for j in range(n_seasons) if i + j * seasonal_periods < n
        ]
        if indices:
            seasonals[i] = np.mean(values[indices]) - np.mean(
                values[: n_seasons * seasonal_periods]
            )

    # Initialise level and trend
    level = np.zeros(n)
    trend = np.zeros(n)
    level[0] = values[0] - seasonals[0]
    trend[0] = (values[1] - values[0]) if n > 1 else 0.0

    # Holt-Winters additive method
    for i in range(1, n):
        season_idx = i % seasonal_periods
        prev_seasonal = seasonals[season_idx]
        new_level = alpha * (values[i] - prev_seasonal) + (1 - alpha) * (
            level[i - 1] + trend[i - 1]
        )
        new_trend = beta * (new_level - level[i - 1]) + (1 - beta) * trend[i - 1]
        new_seasonal = gamma * (values[i] - new_level) + (1 - gamma) * prev_seasonal
        level[i] = new_level
        trend[i] = new_trend
        seasonals[season_idx] = new_seasonal

    # Forecast
    last_level = float(level[-1])
    last_trend = float(trend[-1])
    forecast_values = np.array(
        [
            last_level + (h + 1) * last_trend + seasonals[(n + h) % seasonal_periods]
            for h in range(horizon)
        ]
    )

    # Fitted values for residuals
    fitted = np.array([level[i] + trend[i] + seasonals[i % seasonal_periods] for i in range(n)])
    residuals = values - fitted

    lower, upper = _confidence_interval(forecast_values, residuals, horizon, confidence)

    forecast_index = pd.RangeIndex(start=n, stop=n + horizon, name=s.index.name)
    forecast_series = pd.Series(forecast_values, index=forecast_index)
    lower_series = pd.Series(lower, index=forecast_index)
    upper_series = pd.Series(upper, index=forecast_index)

    level_series = pd.Series(level, index=s.index)
    trend_series = pd.Series(trend, index=s.index)

    interpretation = (
        f"Holt-Winters (additive, seasonal_periods={seasonal_periods}, "
        f"alpha={alpha}, beta={beta}, gamma={gamma}): forecast for next "
        f"{horizon} period(s) starts at {forecast_values[0]:.6f} with "
        f"trend {last_trend:.6f} per period. "
        f"{confidence:.0%} confidence interval for last period: "
        f"[{lower[-1]:.6f}, {upper[-1]:.6f}]."
    )

    return MathResult(
        analysis_name=name,
        description=(
            "Holt-Winters triple exponential smoothing extends Holt's "
            "method to capture level, trend, and seasonal components "
            "using an additive seasonal model."
        ),
        value={
            "forecast": forecast_series,
            "lower_bound": lower_series,
            "upper_bound": upper_series,
            "level": level_series,
            "trend": trend_series,
            "seasonals": seasonals.tolist(),
            "alpha": alpha,
            "beta": beta,
            "gamma": gamma,
            "horizon": horizon,
        },
        interpretation=interpretation,
        assumptions=[
            "The series has trend and seasonality.",
            f"Seasonal periods: {seasonal_periods}.",
        ],
        warnings=(
            []
            if n >= seasonal_periods * 2
            else [
                (
                    f"Only {n} observations for {seasonal_periods} seasonal periods; "
                    f"seasonal estimates may be unreliable."
                )
            ]
        ),
        metadata={
            "alpha": alpha,
            "beta": beta,
            "gamma": gamma,
            "seasonal_periods": seasonal_periods,
            "horizon": horizon,
            "n": n,
            "last_level": last_level,
            "last_trend": last_trend,
            "confidence_level": confidence,
        },
        visualization_recommendations=["line_chart"],
    )


# ---------------------------------------------------------------------------
# Moving Average Forecast
# ---------------------------------------------------------------------------


def moving_average_forecast(
    series: Any,
    window: int = 20,
    horizon: int = 5,
    confidence: float = 0.95,
    name: str = "moving_average_forecast",
) -> MathResult:
    """Forecast using the trailing moving average.

    The forecast for all future periods is the last moving average value.

    Parameters
    ----------
    series : pandas.Series, numpy.ndarray, or list
        The input time series.
    window : int, optional
        Rolling window size, by default 20.
    horizon : int, optional
        Number of periods to forecast, by default 5.
    confidence : float, optional
        Confidence level for the interval, by default 0.95.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result containing the forecast, confidence intervals, and
        the moving average series.
    """
    s = _validate_series(series, min_length=window)
    n = len(s)
    values = s.to_numpy(dtype=float)

    ma = as_series(s.rolling(window=window, min_periods=1).mean())
    last_ma = float(ma.iloc[-1])

    forecast_values = np.full(horizon, last_ma)

    # Residuals: actual - MA
    residuals = values - as_series(ma).to_numpy(dtype=float)
    residuals = residuals[~np.isnan(residuals)]

    lower, upper = _confidence_interval(forecast_values, residuals, horizon, confidence)

    forecast_index = pd.RangeIndex(start=n, stop=n + horizon, name=s.index.name)
    forecast_series = pd.Series(forecast_values, index=forecast_index)
    lower_series = pd.Series(lower, index=forecast_index)
    upper_series = pd.Series(upper, index=forecast_index)

    interpretation = (
        f"Moving average forecast (window={window}): forecast for next "
        f"{horizon} period(s) = {last_ma:.6f} (constant). "
        f"{confidence:.0%} confidence interval for last period: "
        f"[{lower[-1]:.6f}, {upper[-1]:.6f}]."
    )

    return MathResult(
        analysis_name=name,
        description=(
            "A moving average forecast uses the trailing moving average "
            "as the forecast for all future periods."
        ),
        value={
            "forecast": forecast_series,
            "lower_bound": lower_series,
            "upper_bound": upper_series,
            "moving_average": ma,
            "window": window,
            "horizon": horizon,
        },
        interpretation=interpretation,
        assumptions=[
            "The series has no trend or seasonality.",
            f"Window size: {window}.",
        ],
        warnings=[],
        metadata={
            "window": window,
            "horizon": horizon,
            "n": n,
            "last_ma": last_ma,
            "confidence_level": confidence,
        },
        visualization_recommendations=["line_chart"],
    )


# ---------------------------------------------------------------------------
# Rolling Window Forecast
# ---------------------------------------------------------------------------


def rolling_window_forecast(
    series: Any,
    window: int = 20,
    horizon: int = 5,
    confidence: float = 0.95,
    name: str = "rolling_window_forecast",
) -> MathResult:
    """Forecast using a rolling-window regression approach.

    For each rolling window, fits a linear trend and extrapolates it
    forward.  The final forecast uses the most recent window's trend.

    Parameters
    ----------
    series : pandas.Series, numpy.ndarray, or list
        The input time series.
    window : int, optional
        Rolling window size, by default 20.
    horizon : int, optional
        Number of periods to forecast, by default 5.
    confidence : float, optional
        Confidence level for the interval, by default 0.95.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result containing the forecast, confidence intervals, and
        the rolling slope series.
    """
    s = _validate_series(series, min_length=window + 1)
    n = len(s)
    values = s.to_numpy(dtype=float)

    # Compute rolling regression slopes
    slopes = np.full(n, np.nan)
    intercepts = np.full(n, np.nan)

    for i in range(n - window + 1):
        chunk = values[i : i + window]
        x = np.arange(window, dtype=float)
        x_mean = x.mean()
        y_mean = chunk.mean()
        ss_xx = np.sum((x - x_mean) ** 2)
        ss_xy = np.sum((x - x_mean) * (chunk - y_mean))
        if ss_xx > 0:
            slope = ss_xy / ss_xx
            intercept = y_mean - slope * x_mean
            slopes[i + window - 1] = slope
            intercepts[i + window - 1] = intercept

    slope_series = pd.Series(slopes, index=s.index)
    intercept_series = pd.Series(intercepts, index=s.index)

    # Use the last valid slope and intercept for forecasting
    valid_mask = ~np.isnan(slopes)
    if not np.any(valid_mask):
        raise ValueError("No valid rolling regression windows found.")

    last_idx = np.where(valid_mask)[0][-1]
    last_slope = float(slopes[last_idx])
    last_intercept = float(intercepts[last_idx])

    # Forecast: y = intercept + slope * (window + h)
    forecast_values = np.array([last_intercept + last_slope * (window + h) for h in range(horizon)])

    # Residuals from the last window
    last_window_start = last_idx - window + 1
    last_window = values[last_window_start : last_idx + 1]
    x_last = np.arange(window, dtype=float)
    fitted_last = last_intercept + last_slope * x_last
    residuals = last_window - fitted_last

    lower, upper = _confidence_interval(forecast_values, residuals, horizon, confidence)

    forecast_index = pd.RangeIndex(start=n, stop=n + horizon, name=s.index.name)
    forecast_series = pd.Series(forecast_values, index=forecast_index)
    lower_series = pd.Series(lower, index=forecast_index)
    upper_series = pd.Series(upper, index=forecast_index)

    interpretation = (
        f"Rolling window forecast (window={window}): latest slope="
        f"{last_slope:.6f}, forecast for next {horizon} period(s) "
        f"starts at {forecast_values[0]:.6f}. "
        f"{confidence:.0%} confidence interval for last period: "
        f"[{lower[-1]:.6f}, {upper[-1]:.6f}]."
    )

    return MathResult(
        analysis_name=name,
        description=(
            "A rolling window forecast fits a linear trend within each "
            "rolling window and extrapolates it forward.  The final "
            "forecast uses the most recent window's trend."
        ),
        value={
            "forecast": forecast_series,
            "lower_bound": lower_series,
            "upper_bound": upper_series,
            "slope": slope_series,
            "intercept": intercept_series,
            "window": window,
            "horizon": horizon,
        },
        interpretation=interpretation,
        assumptions=[
            "The trend is approximately linear within each window.",
            f"Window size: {window}.",
        ],
        warnings=[],
        metadata={
            "window": window,
            "horizon": horizon,
            "n": n,
            "last_slope": last_slope,
            "last_intercept": last_intercept,
            "confidence_level": confidence,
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
    """Run forecasting analysis on the DataFrame.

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
        if len(series) < window + 1:
            continue

        horizon = min(5, max(1, len(series) // 10))

        # Exponential smoothing
        try:
            results.append(
                exponential_smoothing(
                    series,
                    alpha=0.3,
                    horizon=horizon,
                    name=f"{col}_exponential_smoothing",
                )
            )
        except Exception as exc:
            logger.warning("exponential_smoothing failed for %s: %s", col, exc)

        # Holt trend
        try:
            results.append(
                holt_trend(
                    series,
                    alpha=0.3,
                    beta=0.1,
                    horizon=horizon,
                    name=f"{col}_holt_trend",
                )
            )
        except Exception as exc:
            logger.warning("holt_trend failed for %s: %s", col, exc)

        # Holt-Winters
        try:
            seasonal_periods = min(12, len(series) // 2)
            if seasonal_periods >= 2:
                results.append(
                    holt_winters(
                        series,
                        seasonal_periods=seasonal_periods,
                        horizon=horizon,
                        name=f"{col}_holt_winters",
                    )
                )
        except Exception as exc:
            logger.warning("holt_winters failed for %s: %s", col, exc)

        # Moving average forecast
        try:
            results.append(
                moving_average_forecast(
                    series,
                    window=window,
                    horizon=horizon,
                    name=f"{col}_moving_average_forecast",
                )
            )
        except Exception as exc:
            logger.warning("moving_average_forecast failed for %s: %s", col, exc)

        # Rolling window forecast
        try:
            results.append(
                rolling_window_forecast(
                    series,
                    window=window,
                    horizon=horizon,
                    name=f"{col}_rolling_window_forecast",
                )
            )
        except Exception as exc:
            logger.warning("rolling_window_forecast failed for %s: %s", col, exc)

    return results
