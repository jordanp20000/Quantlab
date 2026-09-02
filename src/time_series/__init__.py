"""Time-series analysis package for QuantLab.

This package provides a comprehensive framework for time-series analysis,
including trend analysis, stationarity testing, forecasting, and regime
detection.  All functions return standardized :class:`MathResult` objects
that include the computed value(s), interpretation, assumptions, warnings,
and optional visualization recommendations.

Submodules
----------
trend_analysis
    Reusable methods for rolling trend strength, linear/polynomial trend
    estimation, rolling regression, moving average and exponential trends,
    cross-correlation, and lag correlation.
stationarity
    Augmented Dickey-Fuller test, KPSS test, Hurst exponent, and variance
    ratio test, with automatic classification into Stationary,
    Mean-Reverting, Random Walk, or Trending regimes.
forecasting_tools
    Analytical forecasting helpers: exponential smoothing, Holt trend,
    Holt-Winters, moving average forecast, and rolling window forecast,
    all returning forecasts with confidence intervals.
regime_detection
    CUSUM, Bayesian change-point approximation, volatility regime
    detection, and trend regime classification, each producing a regime
    label, confidence, and explanation.
time_series_engine
    Central :class:`TimeSeriesEngine` that coordinates all time-series
    analyses, automatically detecting which analyses are appropriate for
    the supplied dataset and gracefully skipping unsupported analyses.

Typical usage::

    from time_series import TimeSeriesEngine

    engine = TimeSeriesEngine(df, columns=["price"], window=20)
    result = engine.run()
    print(engine.summary())
"""

from .time_series_engine import TimeSeriesEngine, TimeSeriesResult

__all__ = [
    "TimeSeriesEngine",
    "TimeSeriesResult",
]
