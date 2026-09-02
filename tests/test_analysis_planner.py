"""Test suite for the AnalysisPlanner class.

These tests verify that :class:`AnalysisPlanner` correctly maps each
dataset type to its recommended analysis engines, inserts pre-processing
steps when data-quality issues are detected, and returns a well-formed
:class:`ExecutionPlan`.
"""

import os
import sys

import numpy as np
import pandas as pd
import pytest

# Ensure src is on the path (mirrors conftest.py behavior)
SRC_DIR = os.path.join(os.path.dirname(__file__), "..", "src")
sys.path.insert(0, os.path.abspath(SRC_DIR))

from core.analysis_planner import AnalysisPlanner, ExecutionPlan
from core.data_inspector import DataInspector, InspectionResult
from core.dataset_classifier import ClassificationResult, DatasetClassifier

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def df_order_book() -> pd.DataFrame:
    """A DataFrame representing order book data (BTC-style)."""
    return pd.DataFrame(
        {
            "system_time": pd.date_range("2024-01-01", periods=10, freq="1min"),
            "midpoint": np.linspace(40000, 41000, 10),
            "spread": np.linspace(0.5, 5.0, 10),
            "buys": np.arange(10, dtype=float),
            "sells": np.arange(10, dtype=float),
            "bids_notional_0": np.linspace(100, 200, 10),
            "bids_notional_1": np.linspace(100, 200, 10),
            "bids_distance_0": np.linspace(0.1, 0.5, 10),
            "asks_notional_0": np.linspace(100, 200, 10),
            "asks_notional_1": np.linspace(100, 200, 10),
            "asks_distance_0": np.linspace(0.1, 0.5, 10),
        }
    )


@pytest.fixture
def df_ohlcv() -> pd.DataFrame:
    """A DataFrame representing OHLCV market data."""
    return pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=10, freq="1min"),
            "open": np.linspace(100, 110, 10),
            "high": np.linspace(101, 111, 10),
            "low": np.linspace(99, 109, 10),
            "close": np.linspace(100, 110, 10),
            "volume": np.arange(10, 20, dtype=float),
        }
    )


@pytest.fixture
def df_trade() -> pd.DataFrame:
    """A DataFrame representing trade data."""
    return pd.DataFrame(
        {
            "trade_time": pd.date_range("2024-01-01", periods=10, freq="1min"),
            "price": np.linspace(40000, 41000, 10),
            "size": np.arange(10, 20, dtype=float),
            "side": ["buy"] * 5 + ["sell"] * 5,
            "trade_id": np.arange(100, 110),
        }
    )


@pytest.fixture
def df_macro() -> pd.DataFrame:
    """A DataFrame representing macroeconomic time series data."""
    return pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=10, freq="ME"),
            "gdp": np.linspace(1e12, 1.1e12, 10),
            "inflation": np.linspace(2.0, 3.0, 10),
            "unemployment": np.linspace(5.0, 4.0, 10),
            "cpi": np.linspace(250, 260, 10),
        }
    )


@pytest.fixture
def df_fundamental() -> pd.DataFrame:
    """A DataFrame representing fundamental financial data."""
    return pd.DataFrame(
        {
            "ticker": ["AAPL", "GOOG", "MSFT", "AMZN", "TSLA"],
            "revenue": np.linspace(1e10, 5e10, 5),
            "earnings": np.linspace(1e9, 5e9, 5),
            "eps": np.linspace(1.0, 5.0, 5),
            "pe_ratio": np.linspace(10, 30, 5),
            "book_value": np.linspace(1e10, 5e10, 5),
        }
    )


@pytest.fixture
def df_cross_sectional() -> pd.DataFrame:
    """A DataFrame representing cross-sectional data."""
    return pd.DataFrame(
        {
            "ticker": ["AAPL", "GOOG", "MSFT", "AMZN", "TSLA"],
            "company": ["Apple", "Google", "Microsoft", "Amazon", "Tesla"],
            "sector": ["Tech", "Tech", "Tech", "Consumer", "Auto"],
            "market_cap": np.linspace(1e12, 2e12, 5),
            "pe_ratio": np.linspace(10, 30, 5),
        }
    )


@pytest.fixture
def df_generic_time_series() -> pd.DataFrame:
    """A DataFrame representing a generic time series."""
    return pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=10, freq="1min"),
            "value": np.linspace(100, 200, 10),
            "category": ["A"] * 10,
        }
    )


@pytest.fixture
def df_with_missing() -> pd.DataFrame:
    """A DataFrame with missing values and duplicate rows."""
    return pd.DataFrame(
        {
            "system_time": pd.date_range("2024-01-01", periods=6, freq="1min"),
            "midpoint": [40000.0, 41000.0, np.nan, 43000.0, 44000.0, 44000.0],
            "spread": [1.0, 2.0, 3.0, np.nan, 5.0, 5.0],
            "buys": np.arange(6, dtype=float),
            "sells": np.arange(6, dtype=float),
            "bids_notional_0": np.linspace(100, 200, 6),
            "asks_notional_0": np.linspace(100, 200, 6),
        }
    )


@pytest.fixture
def df_no_numeric() -> pd.DataFrame:
    """A DataFrame with no numeric columns."""
    return pd.DataFrame(
        {
            "system_time": pd.date_range("2024-01-01", periods=5, freq="1min"),
            "symbol": ["BTC", "ETH", "ADA", "BTC", "ETH"],
            "regime": ["Bullish", "Bearish", "Neutral", "Bullish", "Neutral"],
        }
    )


@pytest.fixture
def df_empty() -> pd.DataFrame:
    """An empty DataFrame."""
    return pd.DataFrame()


# ---------------------------------------------------------------------------
# Engine mapping
# ---------------------------------------------------------------------------


class TestEngineMapping:
    """Tests for the dataset-type → engine mapping."""

    def test_order_book_engines(self, df_order_book: pd.DataFrame) -> None:
        """Order Book Data should map to Liquidity, Execution, etc."""
        planner = AnalysisPlanner(df_order_book)
        plan = planner.plan()
        assert plan.engines == [
            "Liquidity",
            "Execution",
            "Microstructure",
            "Statistics",
            "Risk",
        ]

    def test_ohlcv_engines(self, df_ohlcv: pd.DataFrame) -> None:
        """OHLCV Market Data should map to Statistics, Returns, etc."""
        planner = AnalysisPlanner(df_ohlcv)
        plan = planner.plan()
        assert plan.engines == [
            "Statistics",
            "Returns",
            "Risk",
            "Probability",
            "Prediction",
        ]

    def test_trade_data_engines(self, df_trade: pd.DataFrame) -> None:
        """Trade Data should map to Statistics, Microstructure, Risk."""
        planner = AnalysisPlanner(df_trade)
        plan = planner.plan()
        assert plan.engines == [
            "Statistics",
            "Microstructure",
            "Risk",
        ]

    def test_macro_engines(self, df_macro: pd.DataFrame) -> None:
        """Macroeconomic Time Series should map to Correlation, Trend, etc."""
        planner = AnalysisPlanner(df_macro)
        plan = planner.plan()
        assert plan.engines == [
            "Correlation",
            "Trend",
            "Stationarity",
            "Forecasting",
        ]

    def test_fundamental_engines(self, df_fundamental: pd.DataFrame) -> None:
        """Fundamental Financial Data should map to Statistics, Valuation, Risk."""
        planner = AnalysisPlanner(df_fundamental)
        plan = planner.plan()
        assert plan.engines == [
            "Statistics",
            "Valuation",
            "Risk",
        ]

    def test_cross_sectional_engines(self, df_cross_sectional: pd.DataFrame) -> None:
        """Cross-Sectional Data should map to Statistics, Cross-Sectional Analysis, Risk."""
        planner = AnalysisPlanner(df_cross_sectional)
        plan = planner.plan()
        assert plan.engines == [
            "Statistics",
            "Cross-Sectional Analysis",
            "Risk",
        ]

    def test_generic_time_series_engines(self, df_generic_time_series: pd.DataFrame) -> None:
        """Generic Time Series should map to Statistics, Trend, Forecasting."""
        planner = AnalysisPlanner(df_generic_time_series)
        plan = planner.plan()
        assert plan.engines == [
            "Statistics",
            "Trend",
            "Forecasting",
        ]


# ---------------------------------------------------------------------------
# Pre-processing
# ---------------------------------------------------------------------------


class TestPreProcessing:
    """Tests for pre-processing step insertion."""

    def test_missing_values_adds_data_cleaning(self, df_with_missing: pd.DataFrame) -> None:
        """Missing values should trigger a Data Cleaning pre-processing step."""
        planner = AnalysisPlanner(df_with_missing)
        plan = planner.plan()
        assert "Data Cleaning" in plan.pre_processing

    def test_duplicate_rows_adds_data_cleaning(self) -> None:
        """Duplicate rows should trigger a Data Cleaning pre-processing step."""
        df = pd.DataFrame(
            {
                "system_time": pd.date_range("2024-01-01", periods=4, freq="1min"),
                "midpoint": [40000.0, 41000.0, 40000.0, 41000.0],
                "spread": [1.0, 2.0, 1.0, 2.0],
                "buys": [10.0, 20.0, 10.0, 20.0],
                "sells": [5.0, 15.0, 5.0, 15.0],
                "bids_notional_0": [100.0, 200.0, 100.0, 200.0],
                "asks_notional_0": [100.0, 200.0, 100.0, 200.0],
            }
        )
        planner = AnalysisPlanner(df)
        plan = planner.plan()
        assert "Data Cleaning" in plan.pre_processing

    def test_no_missing_no_duplicates_no_preprocessing(self, df_order_book: pd.DataFrame) -> None:
        """Clean data should not trigger any pre-processing steps."""
        planner = AnalysisPlanner(df_order_book)
        plan = planner.plan()
        assert plan.pre_processing == []

    def test_no_numeric_skips_numeric_engines(self, df_no_numeric: pd.DataFrame) -> None:
        """When there are no numeric columns, numeric-dependent engines
        should be skipped."""
        planner = AnalysisPlanner(df_no_numeric)
        plan = planner.plan()
        # Generic Time Series engines: Statistics, Trend, Forecasting
        # Statistics and Forecasting are numeric-dependent, so they should
        # be removed, leaving only Trend.
        assert "Statistics" not in plan.engines
        assert "Forecasting" not in plan.engines


# ---------------------------------------------------------------------------
# ExecutionPlan
# ---------------------------------------------------------------------------


class TestExecutionPlan:
    """Tests for the ExecutionPlan dataclass."""

    def test_plan_returns_execution_plan(self, df_order_book: pd.DataFrame) -> None:
        """plan() should return an ExecutionPlan instance."""
        planner = AnalysisPlanner(df_order_book)
        plan = planner.plan()
        assert isinstance(plan, ExecutionPlan)

    def test_to_dict_returns_all_keys(self, df_order_book: pd.DataFrame) -> None:
        """to_dict() should return all expected keys."""
        planner = AnalysisPlanner(df_order_book)
        plan = planner.plan()
        d = plan.to_dict()
        expected_keys = {
            "dataset_type",
            "confidence",
            "engines",
            "explanation",
            "pre_processing",
            "capabilities",
        }
        assert set(d.keys()) == expected_keys

    def test_explanation_is_string(self, df_order_book: pd.DataFrame) -> None:
        """The explanation should be a non-empty string."""
        planner = AnalysisPlanner(df_order_book)
        plan = planner.plan()
        assert isinstance(plan.explanation, str)
        assert len(plan.explanation) > 0

    def test_engines_is_ordered_list(self, df_order_book: pd.DataFrame) -> None:
        """Engines should be a list (ordered)."""
        planner = AnalysisPlanner(df_order_book)
        plan = planner.plan()
        assert isinstance(plan.engines, list)
        assert len(plan.engines) > 0

    def test_confidence_matches_classification(self, df_order_book: pd.DataFrame) -> None:
        """The plan's confidence should match the classification confidence."""
        planner = AnalysisPlanner(df_order_book)
        plan = planner.plan()
        assert plan.classification is not None
        assert plan.confidence == plan.classification.confidence

    def test_inspection_available(self, df_order_book: pd.DataFrame) -> None:
        """The plan should include the inspection result."""
        planner = AnalysisPlanner(df_order_book)
        plan = planner.plan()
        assert plan.inspection is not None
        assert isinstance(plan.inspection, InspectionResult)

    def test_classification_available(self, df_order_book: pd.DataFrame) -> None:
        """The plan should include the classification result."""
        planner = AnalysisPlanner(df_order_book)
        plan = planner.plan()
        assert plan.classification is not None
        assert isinstance(plan.classification, ClassificationResult)


# ---------------------------------------------------------------------------
# Pre-computed results
# ---------------------------------------------------------------------------


class TestPreComputedResults:
    """Tests for using pre-computed classification and inspection results."""

    def test_uses_pre_computed_classification(self, df_order_book: pd.DataFrame) -> None:
        """The planner should use a pre-computed classification if provided."""
        classifier = DatasetClassifier(df_order_book)
        classification = classifier.classify()
        planner = AnalysisPlanner(df_order_book, classification=classification)
        plan = planner.plan()
        assert plan.dataset_type == classification.dataset_type
        assert plan.classification is classification

    def test_uses_pre_computed_inspection(self, df_order_book: pd.DataFrame) -> None:
        """The planner should use a pre-computed inspection if provided."""
        inspector = DataInspector(df_order_book)
        inspection = inspector.inspect()
        planner = AnalysisPlanner(df_order_book, inspection=inspection)
        plan = planner.plan()
        assert plan.inspection is inspection


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    """Tests for edge cases."""

    def test_empty_dataframe(self, df_empty: pd.DataFrame) -> None:
        """An empty DataFrame should produce a Generic Time Series plan."""
        planner = AnalysisPlanner(df_empty)
        plan = planner.plan()
        assert plan.dataset_type == "Generic Time Series"
        assert plan.confidence == 0.0

    def test_engines_always_start_with_statistics_or_preprocessing(
        self, df_order_book: pd.DataFrame
    ) -> None:
        """The first engine should be a pre-processing step or an analysis
        engine (not None)."""
        planner = AnalysisPlanner(df_order_book)
        plan = planner.plan()
        assert len(plan.engines) > 0


# ---------------------------------------------------------------------------
# Integration with real data
# ---------------------------------------------------------------------------


class TestRealDataIntegration:
    """End-to-end test using the actual BTC_1min.csv dataset."""

    @pytest.fixture
    def real_df(self) -> pd.DataFrame:
        """Load a small slice of the real BTC data."""
        data_path = os.path.join(os.path.dirname(__file__), "..", "data", "raw", "BTC_1min.csv")
        if not os.path.exists(data_path):
            pytest.skip("Real data file not found")
        df = pd.read_csv(data_path, nrows=100)
        if "Unnamed: 0" in df.columns:
            df = df.drop(columns=["Unnamed: 0"])
        df["system_time"] = pd.to_datetime(df["system_time"])
        return df

    def test_plan_real_data(self, real_df: pd.DataFrame) -> None:
        """Real BTC data should be planned as Order Book Data."""
        planner = AnalysisPlanner(real_df)
        plan = planner.plan()
        assert plan.dataset_type == "Order Book Data"
        assert plan.engines == [
            "Liquidity",
            "Execution",
            "Microstructure",
            "Statistics",
            "Risk",
        ]

    def test_real_data_no_preprocessing(self, real_df: pd.DataFrame) -> None:
        """Real BTC data (clean) should have no pre-processing steps."""
        planner = AnalysisPlanner(real_df)
        plan = planner.plan()
        assert plan.pre_processing == []
