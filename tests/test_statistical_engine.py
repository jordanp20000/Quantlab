"""Test suite for the math_engine.statistical_engine module.

These tests verify that :class:`StatisticalEngine` correctly computes
all statistical measures, handles edge cases (no numeric columns,
custom columns), and returns a well-formed :class:`StatisticalResult`.
"""

import os
import sys

import numpy as np
import pandas as pd

from pandas_utils import as_series
import pytest

# Ensure src is on the path (mirrors conftest.py behavior)
SRC_DIR = os.path.join(os.path.dirname(__file__), "..", "src")
sys.path.insert(0, os.path.abspath(SRC_DIR))

from core.analysis_planner import AnalysisPlanner
from math_engine.statistical_engine import (
    StatisticalEngine,
    StatisticalResult,
    run_pipeline,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def df_numeric() -> pd.DataFrame:
    """A DataFrame with multiple numeric columns."""
    np.random.seed(42)
    n = 100
    return pd.DataFrame(
        {
            "price": np.linspace(100, 200, n),
            "volume": np.random.uniform(50, 500, n),
            "spread": np.random.uniform(0.1, 2.0, n),
        }
    )


@pytest.fixture
def df_mixed() -> pd.DataFrame:
    """A DataFrame with numeric and non-numeric columns."""
    np.random.seed(42)
    n = 50
    return pd.DataFrame(
        {
            "price": np.linspace(100, 200, n),
            "volume": np.random.uniform(50, 500, n),
            "symbol": ["BTC"] * n,
            "timestamp": pd.date_range("2024-01-01", periods=n, freq="1min"),
        }
    )


@pytest.fixture
def df_no_numeric() -> pd.DataFrame:
    """A DataFrame with no numeric columns."""
    return pd.DataFrame(
        {
            "symbol": ["BTC", "ETH", "ADA"],
            "regime": ["Bullish", "Bearish", "Neutral"],
        }
    )


# ---------------------------------------------------------------------------
# StatisticalEngine
# ---------------------------------------------------------------------------


class TestStatisticalEngine:
    """Tests for the StatisticalEngine class."""

    def test_run_returns_statistical_result(self, df_numeric: pd.DataFrame) -> None:
        """run() should return a StatisticalResult instance."""
        engine = StatisticalEngine(df_numeric, window=10)
        result = engine.run()
        assert isinstance(result, StatisticalResult)

    def test_default_columns_are_numeric(self, df_mixed: pd.DataFrame) -> None:
        """By default, only numeric columns should be selected."""
        engine = StatisticalEngine(df_mixed, window=10)
        assert set(engine.columns) == {"price", "volume"}

    def test_custom_columns(self, df_mixed: pd.DataFrame) -> None:
        """Custom columns should be used when specified."""
        engine = StatisticalEngine(df_mixed, window=10, columns=["price"])
        assert engine.columns == ["price"]

    def test_custom_columns_filter_nonexistent(self, df_mixed: pd.DataFrame) -> None:
        """Non-existent columns in the custom list should be filtered out."""
        engine = StatisticalEngine(df_mixed, window=10, columns=["price", "nonexistent"])
        assert engine.columns == ["price"]

    def test_no_numeric_columns(self, df_no_numeric: pd.DataFrame) -> None:
        """When there are no numeric columns, run() should return a result
        with a note."""
        engine = StatisticalEngine(df_no_numeric, window=10)
        result = engine.run()
        assert isinstance(result, StatisticalResult)
        assert "No numeric columns found for analysis." in result.notes

    def test_summary_has_all_columns(self, df_numeric: pd.DataFrame) -> None:
        """The summary should include all numeric columns."""
        engine = StatisticalEngine(df_numeric, window=10)
        result = engine.run()
        for col in df_numeric.columns:
            assert col in result.summary.index

    def test_summary_has_standard_stats(self, df_numeric: pd.DataFrame) -> None:
        """The summary should have standard describe statistics."""
        engine = StatisticalEngine(df_numeric, window=10)
        result = engine.run()
        for stat in ["count", "mean", "std", "min", "25%", "50%", "75%", "max"]:
            assert stat in result.summary.columns

    def test_rolling_zscore_has_all_columns(self, df_numeric: pd.DataFrame) -> None:
        """rolling_zscore should have all numeric columns."""
        engine = StatisticalEngine(df_numeric, window=10)
        result = engine.run()
        for col in df_numeric.columns:
            assert col in result.rolling_zscore.columns

    def test_ewma_has_all_columns(self, df_numeric: pd.DataFrame) -> None:
        """ewma should have all numeric columns."""
        engine = StatisticalEngine(df_numeric, window=10)
        result = engine.run()
        for col in df_numeric.columns:
            assert col in result.ewma.columns

    def test_rolling_variance_has_all_columns(self, df_numeric: pd.DataFrame) -> None:
        """rolling_variance should have all numeric columns."""
        engine = StatisticalEngine(df_numeric, window=10)
        result = engine.run()
        for col in df_numeric.columns:
            assert col in result.rolling_variance.columns

    def test_rolling_quantile_has_all_columns(self, df_numeric: pd.DataFrame) -> None:
        """rolling_quantile should have all numeric columns."""
        engine = StatisticalEngine(df_numeric, window=10)
        result = engine.run()
        for col in df_numeric.columns:
            assert col in result.rolling_quantile.columns

    def test_skewness_dict_has_all_columns(self, df_numeric: pd.DataFrame) -> None:
        """skewness dict should have all numeric columns."""
        engine = StatisticalEngine(df_numeric, window=10)
        result = engine.run()
        for col in df_numeric.columns:
            assert col in result.skewness

    def test_kurtosis_dict_has_all_columns(self, df_numeric: pd.DataFrame) -> None:
        """kurtosis dict should have all numeric columns."""
        engine = StatisticalEngine(df_numeric, window=10)
        result = engine.run()
        for col in df_numeric.columns:
            assert col in result.kurtosis

    def test_mad_dict_has_all_columns(self, df_numeric: pd.DataFrame) -> None:
        """mad dict should have all numeric columns."""
        engine = StatisticalEngine(df_numeric, window=10)
        result = engine.run()
        for col in df_numeric.columns:
            assert col in result.mad

    def test_entropy_dict_has_all_columns(self, df_numeric: pd.DataFrame) -> None:
        """entropy dict should have all numeric columns."""
        engine = StatisticalEngine(df_numeric, window=10)
        result = engine.run()
        for col in df_numeric.columns:
            assert col in result.entropy

    def test_autocorrelation_dict_has_all_columns(self, df_numeric: pd.DataFrame) -> None:
        """autocorrelation dict should have all numeric columns."""
        engine = StatisticalEngine(df_numeric, window=10)
        result = engine.run()
        for col in df_numeric.columns:
            assert col in result.autocorrelation

    def test_correlation_matrix_shape(self, df_numeric: pd.DataFrame) -> None:
        """Correlation matrix should be square with numeric columns."""
        engine = StatisticalEngine(df_numeric, window=10)
        result = engine.run()
        n = len(df_numeric.columns)
        assert result.correlation_matrix.shape == (n, n)

    def test_covariance_matrix_shape(self, df_numeric: pd.DataFrame) -> None:
        """Covariance matrix should be square with numeric columns."""
        engine = StatisticalEngine(df_numeric, window=10)
        result = engine.run()
        n = len(df_numeric.columns)
        assert result.covariance_matrix.shape == (n, n)

    def test_correlation_matrix_diagonal_is_one(self, df_numeric: pd.DataFrame) -> None:
        """The diagonal of the correlation matrix should be 1.0."""
        engine = StatisticalEngine(df_numeric, window=10)
        result = engine.run()
        for col in df_numeric.columns:
            assert result.correlation_matrix.loc[col, col] == pytest.approx(1.0)

    def test_skewness_values_are_floats(self, df_numeric: pd.DataFrame) -> None:
        """All skewness values should be floats."""
        engine = StatisticalEngine(df_numeric, window=10)
        result = engine.run()
        for val in result.skewness.values():
            assert isinstance(val, float)

    def test_entropy_values_are_floats(self, df_numeric: pd.DataFrame) -> None:
        """All entropy values should be floats."""
        engine = StatisticalEngine(df_numeric, window=10)
        result = engine.run()
        for val in result.entropy.values():
            assert isinstance(val, float)


# ---------------------------------------------------------------------------
# StatisticalResult
# ---------------------------------------------------------------------------


class TestStatisticalResult:
    """Tests for the StatisticalResult dataclass."""

    def test_default_values(self) -> None:
        """A default StatisticalResult should have sensible defaults."""
        result = StatisticalResult()
        assert result.summary.empty
        assert result.rolling_zscore.empty
        assert result.ewma.empty
        assert result.rolling_variance.empty
        assert result.rolling_quantile.empty
        assert result.skewness == {}
        assert result.kurtosis == {}
        assert result.mad == {}
        assert result.entropy == {}
        assert result.autocorrelation == {}
        assert result.correlation_matrix.empty
        assert result.covariance_matrix.empty
        assert result.notes == []

    def test_to_dict_returns_all_keys(self, df_numeric: pd.DataFrame) -> None:
        """to_dict() should return all expected keys."""
        engine = StatisticalEngine(df_numeric, window=10)
        result = engine.run()
        d = result.to_dict()
        expected_keys = {
            "summary",
            "rolling_zscore",
            "ewma",
            "rolling_variance",
            "rolling_quantile",
            "skewness",
            "kurtosis",
            "mad",
            "entropy",
            "autocorrelation",
            "correlation_matrix",
            "covariance_matrix",
            "executed_engines",
            "skipped_engines",
            "notes",
        }
        assert set(d.keys()) == expected_keys

    def test_to_dict_is_json_serializable(self, df_numeric: pd.DataFrame) -> None:
        """to_dict() output should be JSON-serializable."""
        import json

        engine = StatisticalEngine(df_numeric, window=10)
        result = engine.run()
        d = result.to_dict()
        json.dumps(d)  # should not raise


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    """Tests for edge cases."""

    def test_small_window(self, df_numeric: pd.DataFrame) -> None:
        """A small window should still produce results."""
        engine = StatisticalEngine(df_numeric, window=3)
        result = engine.run()
        assert isinstance(result, StatisticalResult)
        assert len(result.skewness) == 3

    def test_window_larger_than_data(self) -> None:
        """A window larger than the data should produce NaN-filled results."""
        df = pd.DataFrame({"a": [1.0, 2.0, 3.0]})
        engine = StatisticalEngine(df, window=100)
        result = engine.run()
        assert isinstance(result, StatisticalResult)
        # Rolling stats should be all NaN
        assert as_series(result.rolling_zscore["a"]).isna().all()

    def test_single_column(self) -> None:
        """A single numeric column should work correctly."""
        df = pd.DataFrame({"a": np.linspace(1, 100, 50)})
        engine = StatisticalEngine(df, window=10)
        result = engine.run()
        assert isinstance(result, StatisticalResult)
        assert result.correlation_matrix.shape == (1, 1)

    def test_constant_column(self) -> None:
        """A constant column should produce NaN z-scores (zero std)."""
        df = pd.DataFrame({"a": [5.0] * 50, "b": np.linspace(1, 100, 50)})
        engine = StatisticalEngine(df, window=10)
        result = engine.run()
        assert isinstance(result, StatisticalResult)
        # z-score of constant column should be NaN (std = 0)
        assert as_series(result.rolling_zscore["a"]).isna().all()


# ---------------------------------------------------------------------------
# Plan-driven execution (run_from_plan)
# ---------------------------------------------------------------------------


@pytest.fixture
def df_order_book() -> pd.DataFrame:
    """A DataFrame representing order book data."""
    return pd.DataFrame(
        {
            "system_time": pd.date_range("2024-01-01", periods=100, freq="1min"),
            "midpoint": np.linspace(40000, 41000, 100),
            "spread": np.linspace(0.5, 5.0, 100),
            "buys": np.arange(100, dtype=float),
            "sells": np.arange(100, dtype=float),
            "bids_notional_0": np.linspace(100, 200, 100),
            "bids_notional_1": np.linspace(100, 200, 100),
            "bids_distance_0": np.linspace(0.1, 0.5, 100),
            "asks_notional_0": np.linspace(100, 200, 100),
            "asks_notional_1": np.linspace(100, 200, 100),
            "asks_distance_0": np.linspace(0.1, 0.5, 100),
        }
    )


@pytest.fixture
def df_ohlcv() -> pd.DataFrame:
    """A DataFrame representing OHLCV market data."""
    return pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=100, freq="1min"),
            "open": np.linspace(100, 110, 100),
            "high": np.linspace(101, 111, 100),
            "low": np.linspace(99, 109, 100),
            "close": np.linspace(100, 110, 100),
            "volume": np.arange(100, 200, dtype=float),
        }
    )


@pytest.fixture
def df_macro() -> pd.DataFrame:
    """A DataFrame representing macroeconomic time series data."""
    return pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=100, freq="ME"),
            "gdp": np.linspace(1e12, 1.1e12, 100),
            "inflation": np.linspace(2.0, 3.0, 100),
            "unemployment": np.linspace(5.0, 4.0, 100),
            "cpi": np.linspace(250, 260, 100),
        }
    )


class TestRunFromPlan:
    """Tests for the run_from_plan method."""

    def test_order_book_plan_executes_statistics_and_risk(
        self, df_order_book: pd.DataFrame
    ) -> None:
        """Order Book plan should execute Statistics and Risk engines."""
        plan = AnalysisPlanner(df_order_book).plan()
        engine = StatisticalEngine(df_order_book, window=10)
        result = engine.run_from_plan(plan)
        assert "Statistics" in result.executed_engines
        assert "Risk" in result.executed_engines

    def test_order_book_plan_skips_non_statistical(self, df_order_book: pd.DataFrame) -> None:
        """Order Book plan should skip Liquidity, Execution, Microstructure."""
        plan = AnalysisPlanner(df_order_book).plan()
        engine = StatisticalEngine(df_order_book, window=10)
        result = engine.run_from_plan(plan)
        assert "Liquidity" in result.skipped_engines
        assert "Execution" in result.skipped_engines
        assert "Microstructure" in result.skipped_engines

    def test_order_book_plan_computes_summary(self, df_order_book: pd.DataFrame) -> None:
        """Order Book plan should compute summary statistics."""
        plan = AnalysisPlanner(df_order_book).plan()
        engine = StatisticalEngine(df_order_book, window=10)
        result = engine.run_from_plan(plan)
        assert not result.summary.empty

    def test_order_book_plan_computes_skewness(self, df_order_book: pd.DataFrame) -> None:
        """Order Book plan should compute skewness."""
        plan = AnalysisPlanner(df_order_book).plan()
        engine = StatisticalEngine(df_order_book, window=10)
        result = engine.run_from_plan(plan)
        assert len(result.skewness) > 0

    def test_order_book_plan_computes_rolling_zscore(self, df_order_book: pd.DataFrame) -> None:
        """Order Book plan should compute rolling z-scores (from Statistics
        and Risk)."""
        plan = AnalysisPlanner(df_order_book).plan()
        engine = StatisticalEngine(df_order_book, window=10)
        result = engine.run_from_plan(plan)
        assert not result.rolling_zscore.empty

    def test_ohlcv_plan_skips_returns(self, df_ohlcv: pd.DataFrame) -> None:
        """OHLCV plan should skip the Returns engine (handled by metrics)."""
        plan = AnalysisPlanner(df_ohlcv).plan()
        engine = StatisticalEngine(df_ohlcv, window=10)
        result = engine.run_from_plan(plan)
        assert "Returns" in result.skipped_engines

    def test_ohlcv_plan_executes_prediction(self, df_ohlcv: pd.DataFrame) -> None:
        """OHLCV plan should execute the Prediction engine."""
        plan = AnalysisPlanner(df_ohlcv).plan()
        engine = StatisticalEngine(df_ohlcv, window=10)
        result = engine.run_from_plan(plan)
        assert "Prediction" in result.executed_engines
        assert not result.rolling_quantile.empty
        assert len(result.autocorrelation) > 0

    def test_macro_plan_executes_correlation(self, df_macro: pd.DataFrame) -> None:
        """Macro plan should execute the Correlation engine."""
        plan = AnalysisPlanner(df_macro).plan()
        engine = StatisticalEngine(df_macro, window=10)
        result = engine.run_from_plan(plan)
        assert "Correlation" in result.executed_engines
        assert not result.correlation_matrix.empty

    def test_macro_plan_executes_trend(self, df_macro: pd.DataFrame) -> None:
        """Macro plan should execute the Trend engine."""
        plan = AnalysisPlanner(df_macro).plan()
        engine = StatisticalEngine(df_macro, window=10)
        result = engine.run_from_plan(plan)
        assert "Trend" in result.executed_engines
        assert not result.ewma.empty

    def test_macro_plan_executes_stationarity(self, df_macro: pd.DataFrame) -> None:
        """Macro plan should execute the Stationarity engine."""
        plan = AnalysisPlanner(df_macro).plan()
        engine = StatisticalEngine(df_macro, window=10)
        result = engine.run_from_plan(plan)
        assert "Stationarity" in result.executed_engines
        assert len(result.autocorrelation) > 0

    def test_macro_plan_executes_forecasting(self, df_macro: pd.DataFrame) -> None:
        """Macro plan should execute the Forecasting engine."""
        plan = AnalysisPlanner(df_macro).plan()
        engine = StatisticalEngine(df_macro, window=10)
        result = engine.run_from_plan(plan)
        assert "Forecasting" in result.executed_engines
        assert not result.rolling_quantile.empty

    def test_selective_execution_skips_unneeded(self, df_order_book: pd.DataFrame) -> None:
        """When only Statistics is needed, correlation_matrix should be
        empty (not computed)."""
        # Create a plan with only Statistics engine
        plan = AnalysisPlanner(df_order_book).plan()
        # Manually create a plan with only Statistics
        from core.analysis_planner import ExecutionPlan as EP

        custom_plan = EP(
            dataset_type=plan.dataset_type,
            confidence=plan.confidence,
            engines=["Statistics"],
            explanation=plan.explanation,
            pre_processing=[],
            inspection=plan.inspection,
            classification=plan.classification,
        )
        engine = StatisticalEngine(df_order_book, window=10)
        result = engine.run_from_plan(custom_plan)
        assert "Statistics" in result.executed_engines
        assert not result.summary.empty
        # Correlation matrix should NOT be computed (not needed by Statistics)
        assert result.correlation_matrix.empty

    def test_no_numeric_columns_with_plan(self, df_no_numeric: pd.DataFrame) -> None:
        """run_from_plan with no numeric columns should return a note."""
        plan = AnalysisPlanner(df_no_numeric).plan()
        engine = StatisticalEngine(df_no_numeric, window=10)
        result = engine.run_from_plan(plan)
        assert "No numeric columns found for analysis." in result.notes


# ---------------------------------------------------------------------------
# Pipeline integration (run_pipeline)
# ---------------------------------------------------------------------------


class TestRunPipeline:
    """Tests for the run_pipeline convenience function."""

    def test_returns_statistical_result(self, df_numeric: pd.DataFrame) -> None:
        """run_pipeline should return a StatisticalResult."""
        result = run_pipeline(df_numeric, window=10)
        assert isinstance(result, StatisticalResult)

    def test_sets_executed_engines(self, df_numeric: pd.DataFrame) -> None:
        """run_pipeline should set executed_engines."""
        result = run_pipeline(df_numeric, window=10)
        assert len(result.executed_engines) > 0

    def test_sets_skipped_engines(self, df_numeric: pd.DataFrame) -> None:
        """run_pipeline should set skipped_engines."""
        result = run_pipeline(df_numeric, window=10)
        # Generic Time Series has no non-statistical engines, so
        # skipped_engines may be empty. Just check the field exists.
        assert isinstance(result.skipped_engines, list)

    def test_order_book_pipeline(self, df_order_book: pd.DataFrame) -> None:
        """run_pipeline on order book data should execute Statistics and
        Risk, skip Liquidity/Execution/Microstructure."""
        result = run_pipeline(df_order_book, window=10)
        assert "Statistics" in result.executed_engines
        assert "Risk" in result.executed_engines
        assert "Liquidity" in result.skipped_engines
        assert "Execution" in result.skipped_engines
        assert "Microstructure" in result.skipped_engines

    def test_ohlcv_pipeline(self, df_ohlcv: pd.DataFrame) -> None:
        """run_pipeline on OHLCV data should skip Returns."""
        result = run_pipeline(df_ohlcv, window=10)
        assert "Returns" in result.skipped_engines
        assert "Statistics" in result.executed_engines

    def test_macro_pipeline(self, df_macro: pd.DataFrame) -> None:
        """run_pipeline on macro data should execute Correlation, Trend,
        Stationarity, Forecasting."""
        result = run_pipeline(df_macro, window=10)
        assert "Correlation" in result.executed_engines
        assert "Trend" in result.executed_engines
        assert "Stationarity" in result.executed_engines
        assert "Forecasting" in result.executed_engines

    def test_pipeline_has_notes(self, df_numeric: pd.DataFrame) -> None:
        """run_pipeline should add explanatory notes."""
        result = run_pipeline(df_numeric, window=10)
        assert len(result.notes) > 0
        assert any("Dataset classified" in note for note in result.notes)

    def test_pipeline_to_dict_json_serializable(self, df_numeric: pd.DataFrame) -> None:
        """run_pipeline result should be JSON-serializable."""
        import json

        result = run_pipeline(df_numeric, window=10)
        json.dumps(result.to_dict())  # should not raise
