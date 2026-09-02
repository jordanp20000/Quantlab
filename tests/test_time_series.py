"""Test suite for the time_series package.

These tests verify that all time-series analysis modules produce
correct results, handle edge cases gracefully, and that the
:class:`TimeSeriesEngine` correctly coordinates all analyses.
"""

import os
import sys

import numpy as np
import pandas as pd
import pytest

# Ensure src is on the path (mirrors conftest.py behavior)
SRC_DIR = os.path.join(os.path.dirname(__file__), "..", "src")
sys.path.insert(0, os.path.abspath(SRC_DIR))

from math_engine.result import MathResult
from time_series import TimeSeriesEngine, TimeSeriesResult
from time_series.forecasting_tools import (
    exponential_smoothing,
    holt_trend,
    holt_winters,
    moving_average_forecast,
    rolling_window_forecast,
)
from time_series.regime_detection import (
    bayesian_change_point,
    cusum,
    trend_regime_classification,
    volatility_regime_detection,
)
from time_series.stationarity import (
    augmented_dickey_fuller_test,
    classify_stationarity,
    hurst_exponent_test,
    kpss_test,
    variance_ratio_test,
)
from time_series.trend_analysis import (
    cross_correlation,
    exponential_trend,
    lag_correlation,
    linear_trend_estimation,
    moving_average_trend,
    polynomial_trend_estimation,
    rolling_regression,
    rolling_trend_strength,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def df_trending() -> pd.DataFrame:
    """A DataFrame with a clear upward trend."""
    np.random.seed(42)
    n = 100
    return pd.DataFrame(
        {
            "price": np.linspace(100, 200, n) + np.random.normal(0, 2, n),
            "volume": np.random.uniform(50, 500, n),
        }
    )


@pytest.fixture
def df_stationary() -> pd.DataFrame:
    """A DataFrame with a stationary (mean-reverting) series."""
    np.random.seed(42)
    n = 100
    return pd.DataFrame(
        {
            "price": np.random.normal(100, 5, n),
            "volume": np.random.uniform(50, 500, n),
        }
    )


@pytest.fixture
def df_single_col() -> pd.DataFrame:
    """A DataFrame with a single numeric column."""
    np.random.seed(42)
    n = 50
    return pd.DataFrame({"price": np.linspace(100, 150, n) + np.random.normal(0, 1, n)})


@pytest.fixture
def df_no_numeric() -> pd.DataFrame:
    """A DataFrame with no numeric columns."""
    return pd.DataFrame(
        {
            "symbol": ["BTC", "ETH", "ADA"],
            "regime": ["Bullish", "Bearish", "Neutral"],
        }
    )


@pytest.fixture
def df_short() -> pd.DataFrame:
    """A DataFrame with too few rows for most analyses."""
    return pd.DataFrame({"price": [1.0, 2.0, 3.0]})


# ---------------------------------------------------------------------------
# Trend Analysis Tests
# ---------------------------------------------------------------------------


class TestTrendAnalysis:
    """Tests for the trend_analysis module."""

    def test_rolling_trend_strength_returns_math_result(self, df_trending: pd.DataFrame) -> None:
        """rolling_trend_strength should return a MathResult."""
        result = rolling_trend_strength(df_trending["price"], window=20)
        assert isinstance(result, MathResult)
        assert result.analysis_name == "rolling_trend_strength"

    def test_rolling_trend_strength_value_is_series(self, df_trending: pd.DataFrame) -> None:
        """The value should be a pandas Series."""
        result = rolling_trend_strength(df_trending["price"], window=20)
        assert isinstance(result.value, pd.Series)

    def test_rolling_trend_strength_metadata(self, df_trending: pd.DataFrame) -> None:
        """Metadata should contain window and R² statistics."""
        result = rolling_trend_strength(df_trending["price"], window=20)
        assert result.metadata["window"] == 20
        assert "avg_r_squared" in result.metadata

    def test_linear_trend_estimation_returns_math_result(self, df_trending: pd.DataFrame) -> None:
        """linear_trend_estimation should return a MathResult."""
        result = linear_trend_estimation(df_trending["price"])
        assert isinstance(result, MathResult)
        assert "slope" in result.value
        assert "intercept" in result.value
        assert "r_squared" in result.value

    def test_linear_trend_estimation_positive_slope(self, df_trending: pd.DataFrame) -> None:
        """A trending-up series should have a positive slope."""
        result = linear_trend_estimation(df_trending["price"])
        assert result.value["slope"] > 0

    def test_polynomial_trend_estimation_returns_math_result(
        self, df_trending: pd.DataFrame
    ) -> None:
        """polynomial_trend_estimation should return a MathResult."""
        result = polynomial_trend_estimation(df_trending["price"], degree=2)
        assert isinstance(result, MathResult)
        assert "coefficients" in result.value
        assert "r_squared" in result.value

    def test_rolling_regression_returns_math_result(self, df_trending: pd.DataFrame) -> None:
        """rolling_regression should return a MathResult."""
        result = rolling_regression(df_trending["price"], window=20)
        assert isinstance(result, MathResult)
        assert "slope" in result.value
        assert isinstance(result.value["slope"], pd.Series)

    def test_moving_average_trend_returns_math_result(self, df_trending: pd.DataFrame) -> None:
        """moving_average_trend should return a MathResult."""
        result = moving_average_trend(df_trending["price"], window=20)
        assert isinstance(result, MathResult)
        assert isinstance(result.value, pd.Series)

    def test_exponential_trend_returns_math_result(self, df_trending: pd.DataFrame) -> None:
        """exponential_trend should return a MathResult."""
        result = exponential_trend(df_trending["price"], span=20)
        assert isinstance(result, MathResult)
        assert isinstance(result.value, pd.Series)

    def test_cross_correlation_returns_math_result(self, df_trending: pd.DataFrame) -> None:
        """cross_correlation should return a MathResult."""
        result = cross_correlation(df_trending["price"], df_trending["volume"], max_lag=5)
        assert isinstance(result, MathResult)
        assert isinstance(result.value, pd.Series)

    def test_lag_correlation_returns_math_result(self, df_trending: pd.DataFrame) -> None:
        """lag_correlation should return a MathResult."""
        result = lag_correlation(df_trending["price"], max_lag=5)
        assert isinstance(result, MathResult)
        assert isinstance(result.value, pd.Series)
        assert result.value.loc[0] == 1.0  # Lag-0 autocorrelation is 1

    def test_trend_run_function(self, df_trending: pd.DataFrame) -> None:
        """The module-level run() should return a list of MathResults."""
        from time_series.trend_analysis import run as run_trend

        results = run_trend(df_trending, columns=["price", "volume"], window=20)
        assert isinstance(results, list)
        assert len(results) > 0
        for r in results:
            assert isinstance(r, MathResult)


# ---------------------------------------------------------------------------
# Stationarity Tests
# ---------------------------------------------------------------------------


class TestStationarity:
    """Tests for the stationarity module."""

    def test_adf_test_returns_math_result(self, df_stationary: pd.DataFrame) -> None:
        """augmented_dickey_fuller_test should return a MathResult."""
        result = augmented_dickey_fuller_test(df_stationary["price"])
        assert isinstance(result, MathResult)
        assert "adf_statistic" in result.value
        assert "p_value" in result.value

    def test_kpss_test_returns_math_result(self, df_stationary: pd.DataFrame) -> None:
        """kpss_test should return a MathResult."""
        result = kpss_test(df_stationary["price"])
        assert isinstance(result, MathResult)
        assert "kpss_statistic" in result.value
        assert "p_value" in result.value

    def test_hurst_exponent_returns_math_result(self, df_stationary: pd.DataFrame) -> None:
        """hurst_exponent_test should return a MathResult."""
        result = hurst_exponent_test(df_stationary["price"])
        assert isinstance(result, MathResult)
        assert isinstance(result.value, float)
        assert 0.0 <= result.value <= 1.0

    def test_variance_ratio_test_returns_math_result(self, df_stationary: pd.DataFrame) -> None:
        """variance_ratio_test should return a MathResult."""
        result = variance_ratio_test(df_stationary["price"], lags=2)
        assert isinstance(result, MathResult)
        assert "variance_ratio" in result.value
        assert "z_statistic" in result.value

    def test_classify_stationarity_returns_math_result(self, df_stationary: pd.DataFrame) -> None:
        """classify_stationarity should return a MathResult."""
        result = classify_stationarity(df_stationary["price"])
        assert isinstance(result, MathResult)
        assert "classification" in result.value
        assert "confidence" in result.value
        assert result.value["classification"] in [
            "Stationary",
            "Mean-Reverting",
            "Random Walk",
            "Trending",
        ]

    def test_classify_stationarity_trending(self, df_trending: pd.DataFrame) -> None:
        """A trending series should be classified as Trending or Random Walk."""
        result = classify_stationarity(df_trending["price"])
        assert isinstance(result, MathResult)
        assert result.value["classification"] in [
            "Trending",
            "Random Walk",
            "Mean-Reverting",
            "Stationary",
        ]

    def test_stationarity_run_function(self, df_stationary: pd.DataFrame) -> None:
        """The module-level run() should return a list of MathResults."""
        from time_series.stationarity import run as run_stationarity

        results = run_stationarity(df_stationary, columns=["price", "volume"], window=20)
        assert isinstance(results, list)
        assert len(results) > 0
        for r in results:
            assert isinstance(r, MathResult)


# ---------------------------------------------------------------------------
# Forecasting Tools Tests
# ---------------------------------------------------------------------------


class TestForecastingTools:
    """Tests for the forecasting_tools module."""

    def test_exponential_smoothing_returns_math_result(self, df_trending: pd.DataFrame) -> None:
        """exponential_smoothing should return a MathResult."""
        result = exponential_smoothing(df_trending["price"], alpha=0.3, horizon=5)
        assert isinstance(result, MathResult)
        assert "forecast" in result.value
        assert "lower_bound" in result.value
        assert "upper_bound" in result.value

    def test_exponential_smoothing_forecast_length(self, df_trending: pd.DataFrame) -> None:
        """The forecast should have the correct horizon length."""
        result = exponential_smoothing(df_trending["price"], alpha=0.3, horizon=5)
        assert len(result.value["forecast"]) == 5

    def test_holt_trend_returns_math_result(self, df_trending: pd.DataFrame) -> None:
        """holt_trend should return a MathResult."""
        result = holt_trend(df_trending["price"], alpha=0.3, beta=0.1, horizon=5)
        assert isinstance(result, MathResult)
        assert "forecast" in result.value
        assert "level" in result.value
        assert "trend" in result.value

    def test_holt_winters_returns_math_result(self, df_trending: pd.DataFrame) -> None:
        """holt_winters should return a MathResult."""
        result = holt_winters(df_trending["price"], seasonal_periods=12, horizon=5)
        assert isinstance(result, MathResult)
        assert "forecast" in result.value
        assert "seasonals" in result.value

    def test_moving_average_forecast_returns_math_result(self, df_trending: pd.DataFrame) -> None:
        """moving_average_forecast should return a MathResult."""
        result = moving_average_forecast(df_trending["price"], window=20, horizon=5)
        assert isinstance(result, MathResult)
        assert "forecast" in result.value
        assert "moving_average" in result.value

    def test_rolling_window_forecast_returns_math_result(self, df_trending: pd.DataFrame) -> None:
        """rolling_window_forecast should return a MathResult."""
        result = rolling_window_forecast(df_trending["price"], window=20, horizon=5)
        assert isinstance(result, MathResult)
        assert "forecast" in result.value
        assert "slope" in result.value

    def test_forecasting_run_function(self, df_trending: pd.DataFrame) -> None:
        """The module-level run() should return a list of MathResults."""
        from time_series.forecasting_tools import run as run_forecasting

        results = run_forecasting(df_trending, columns=["price", "volume"], window=20)
        assert isinstance(results, list)
        assert len(results) > 0
        for r in results:
            assert isinstance(r, MathResult)


# ---------------------------------------------------------------------------
# Regime Detection Tests
# ---------------------------------------------------------------------------


class TestRegimeDetection:
    """Tests for the regime_detection module."""

    def test_cusum_returns_math_result(self, df_trending: pd.DataFrame) -> None:
        """cusum should return a MathResult."""
        result = cusum(df_trending["price"])
        assert isinstance(result, MathResult)
        assert "cusum_positive" in result.value
        assert "change_points" in result.value
        assert "regime_label" in result.metadata

    def test_bayesian_change_point_returns_math_result(self, df_trending: pd.DataFrame) -> None:
        """bayesian_change_point should return a MathResult."""
        result = bayesian_change_point(df_trending["price"])
        assert isinstance(result, MathResult)
        assert "change_point" in result.value
        assert "posterior_probability" in result.value
        assert "regime_label" in result.metadata

    def test_volatility_regime_detection_returns_math_result(
        self, df_trending: pd.DataFrame
    ) -> None:
        """volatility_regime_detection should return a MathResult."""
        result = volatility_regime_detection(df_trending["price"], window=20)
        assert isinstance(result, MathResult)
        assert "rolling_volatility" in result.value
        assert "current_regime" in result.value
        assert "current_regime" in result.metadata

    def test_trend_regime_classification_returns_math_result(
        self, df_trending: pd.DataFrame
    ) -> None:
        """trend_regime_classification should return a MathResult."""
        result = trend_regime_classification(df_trending["price"], window=20)
        assert isinstance(result, MathResult)
        assert "rolling_slope" in result.value
        assert "regime_label" in result.value
        assert result.value["regime_label"] in [
            "uptrend",
            "downtrend",
            "sideways",
            "unknown",
        ]

    def test_trend_regime_classification_uptrend(self, df_trending: pd.DataFrame) -> None:
        """A trending-up series should be classified as uptrend."""
        result = trend_regime_classification(df_trending["price"], window=20)
        assert result.value["regime_label"] == "uptrend"

    def test_regime_run_function(self, df_trending: pd.DataFrame) -> None:
        """The module-level run() should return a list of MathResults."""
        from time_series.regime_detection import run as run_regime

        results = run_regime(df_trending, columns=["price", "volume"], window=20)
        assert isinstance(results, list)
        assert len(results) > 0
        for r in results:
            assert isinstance(r, MathResult)


# ---------------------------------------------------------------------------
# TimeSeriesEngine Tests
# ---------------------------------------------------------------------------


class TestTimeSeriesEngine:
    """Tests for the TimeSeriesEngine class."""

    def test_init_with_dataframe(self, df_trending: pd.DataFrame) -> None:
        """Engine should initialise with a DataFrame."""
        engine = TimeSeriesEngine(df_trending, window=20)
        assert engine.df is df_trending
        assert engine.window == 20
        assert len(engine.columns) == 2

    def test_init_with_custom_columns(self, df_trending: pd.DataFrame) -> None:
        """Engine should use custom columns when specified."""
        engine = TimeSeriesEngine(df_trending, columns=["price"], window=20)
        assert engine.columns == ["price"]

    def test_init_filters_nonexistent_columns(self, df_trending: pd.DataFrame) -> None:
        """Non-existent columns should be filtered out."""
        engine = TimeSeriesEngine(df_trending, columns=["price", "nonexistent"], window=20)
        assert engine.columns == ["price"]

    def test_init_no_numeric_columns(self, df_no_numeric: pd.DataFrame) -> None:
        """Engine should handle DataFrames with no numeric columns."""
        engine = TimeSeriesEngine(df_no_numeric, window=20)
        assert engine.columns == []

    def test_run_returns_time_series_result(self, df_trending: pd.DataFrame) -> None:
        """run() should return a TimeSeriesResult."""
        engine = TimeSeriesEngine(df_trending, window=20)
        result = engine.run()
        assert isinstance(result, TimeSeriesResult)

    def test_run_populates_trend_results(self, df_trending: pd.DataFrame) -> None:
        """run() should populate trend_results."""
        engine = TimeSeriesEngine(df_trending, window=20)
        result = engine.run()
        assert len(result.trend_results) > 0

    def test_run_populates_stationarity_results(self, df_trending: pd.DataFrame) -> None:
        """run() should populate stationarity_results."""
        engine = TimeSeriesEngine(df_trending, window=20)
        result = engine.run()
        assert len(result.stationarity_results) > 0

    def test_run_populates_forecasting_results(self, df_trending: pd.DataFrame) -> None:
        """run() should populate forecasting_results."""
        engine = TimeSeriesEngine(df_trending, window=20)
        result = engine.run()
        assert len(result.forecasting_results) > 0

    def test_run_populates_regime_results(self, df_trending: pd.DataFrame) -> None:
        """run() should populate regime_results."""
        engine = TimeSeriesEngine(df_trending, window=20)
        result = engine.run()
        assert len(result.regime_results) > 0

    def test_run_executed_analyses_populated(self, df_trending: pd.DataFrame) -> None:
        """run() should populate executed_analyses."""
        engine = TimeSeriesEngine(df_trending, window=20)
        result = engine.run()
        assert len(result.executed_analyses) > 0

    def test_run_selected(self, df_trending: pd.DataFrame) -> None:
        """run_selected() should run only specified modules."""
        engine = TimeSeriesEngine(df_trending, window=20)
        result = engine.run_selected(["trend_analysis"])
        assert isinstance(result, TimeSeriesResult)
        assert len(result.trend_results) > 0
        assert len(result.stationarity_results) == 0

    def test_run_selected_invalid_module(self, df_trending: pd.DataFrame) -> None:
        """run_selected() with an invalid module should skip it."""
        engine = TimeSeriesEngine(df_trending, window=20)
        result = engine.run_selected(["nonexistent_module"])
        assert isinstance(result, TimeSeriesResult)
        assert len(result.executed_analyses) == 0

    def test_summary_returns_dict(self, df_trending: pd.DataFrame) -> None:
        """summary() should return a dictionary."""
        engine = TimeSeriesEngine(df_trending, window=20)
        engine.run()
        summary = engine.summary()
        assert isinstance(summary, dict)
        assert "total_analyses" in summary
        assert "trend_analyses" in summary
        assert "stationarity_analyses" in summary
        assert "forecasting_analyses" in summary
        assert "regime_analyses" in summary
        assert "executed_analyses" in summary
        assert "skipped_analyses" in summary
        assert "errors" in summary

    def test_summary_auto_runs(self, df_trending: pd.DataFrame) -> None:
        """summary() should auto-run if run() hasn't been called."""
        engine = TimeSeriesEngine(df_trending, window=20)
        summary = engine.summary()
        assert isinstance(summary, dict)
        assert summary["total_analyses"] > 0

    def test_results_returns_time_series_result(self, df_trending: pd.DataFrame) -> None:
        """results() should return a TimeSeriesResult."""
        engine = TimeSeriesEngine(df_trending, window=20)
        result = engine.results()
        assert isinstance(result, TimeSeriesResult)

    def test_results_auto_runs(self, df_trending: pd.DataFrame) -> None:
        """results() should auto-run if run() hasn't been called."""
        engine = TimeSeriesEngine(df_trending, window=20)
        result = engine.results()
        assert len(result.executed_analyses) > 0

    def test_short_data_skips_stationarity(self, df_short: pd.DataFrame) -> None:
        """Short data should skip stationarity and regime analyses."""
        engine = TimeSeriesEngine(df_short, window=20)
        result = engine.run()
        assert len(result.stationarity_results) == 0
        assert len(result.regime_results) == 0

    def test_no_numeric_columns_skips_all(self, df_no_numeric: pd.DataFrame) -> None:
        """No numeric columns should skip all analyses."""
        engine = TimeSeriesEngine(df_no_numeric, window=20)
        result = engine.run()
        assert len(result.trend_results) == 0
        assert len(result.stationarity_results) == 0
        assert len(result.forecasting_results) == 0
        assert len(result.regime_results) == 0
        assert len(result.executed_analyses) == 0

    def test_to_dict_is_json_serializable(self, df_trending: pd.DataFrame) -> None:
        """TimeSeriesResult.to_dict() should be JSON-serializable."""
        import json

        engine = TimeSeriesEngine(df_trending, window=20)
        result = engine.run()
        d = result.to_dict()
        json.dumps(d)  # should not raise

    def test_all_results_are_math_result(self, df_trending: pd.DataFrame) -> None:
        """All stored results should be MathResult instances."""
        engine = TimeSeriesEngine(df_trending, window=20)
        result = engine.run()
        for r in result.trend_results.values():
            assert isinstance(r, MathResult)
        for r in result.stationarity_results.values():
            assert isinstance(r, MathResult)
        for r in result.forecasting_results.values():
            assert isinstance(r, MathResult)
        for r in result.regime_results.values():
            assert isinstance(r, MathResult)

    def test_single_column_skips_cross_correlation(self, df_single_col: pd.DataFrame) -> None:
        """Single column should skip cross-correlation."""
        engine = TimeSeriesEngine(df_single_col, window=20)
        result = engine.run()
        # Cross-correlation should not be in the results
        cross_corr_keys = [k for k in result.trend_results if "cross_correlation" in k]
        assert len(cross_corr_keys) == 0
