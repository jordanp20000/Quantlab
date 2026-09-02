"""Test suite for the DatasetClassifier class.

These tests verify that :class:`DatasetClassifier` correctly identifies
each of the seven supported dataset types, assigns appropriate confidence
scores, and provides meaningful explanations.
"""

import os
import sys

import numpy as np
import pandas as pd
import pytest

# Ensure src is on the path (mirrors conftest.py behavior)
SRC_DIR = os.path.join(os.path.dirname(__file__), "..", "src")
sys.path.insert(0, os.path.abspath(SRC_DIR))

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
def df_empty() -> pd.DataFrame:
    """An empty DataFrame."""
    return pd.DataFrame()


# ---------------------------------------------------------------------------
# Order Book Data
# ---------------------------------------------------------------------------


class TestOrderBookData:
    """Tests for Order Book Data classification."""

    def test_classifies_as_order_book(self, df_order_book: pd.DataFrame) -> None:
        """Order book columns should be classified as Order Book Data."""
        classifier = DatasetClassifier(df_order_book)
        result = classifier.classify()
        assert result.dataset_type == "Order Book Data"

    def test_high_confidence(self, df_order_book: pd.DataFrame) -> None:
        """Order book classification should have high confidence."""
        classifier = DatasetClassifier(df_order_book)
        result = classifier.classify()
        assert result.confidence >= 0.5

    def test_matched_columns_include_bids(self, df_order_book: pd.DataFrame) -> None:
        """Matched columns should include bid/ask notional columns."""
        classifier = DatasetClassifier(df_order_book)
        result = classifier.classify()
        assert "bids_notional_0" in result.matched_columns
        assert "asks_notional_0" in result.matched_columns

    def test_scores_contain_order_book(self, df_order_book: pd.DataFrame) -> None:
        """The scores dict should include Order Book Data."""
        classifier = DatasetClassifier(df_order_book)
        result = classifier.classify()
        assert "Order Book Data" in result.scores


# ---------------------------------------------------------------------------
# OHLCV Market Data
# ---------------------------------------------------------------------------


class TestOHLCVMarketData:
    """Tests for OHLCV Market Data classification."""

    def test_classifies_as_ohlcv(self, df_ohlcv: pd.DataFrame) -> None:
        """OHLCV columns should be classified as OHLCV Market Data."""
        classifier = DatasetClassifier(df_ohlcv)
        result = classifier.classify()
        assert result.dataset_type == "OHLCV Market Data"

    def test_high_confidence(self, df_ohlcv: pd.DataFrame) -> None:
        """OHLCV classification should have high confidence."""
        classifier = DatasetClassifier(df_ohlcv)
        result = classifier.classify()
        assert result.confidence >= 0.5

    def test_matched_columns_include_ohlcv(self, df_ohlcv: pd.DataFrame) -> None:
        """Matched columns should include open, high, low, close, volume."""
        classifier = DatasetClassifier(df_ohlcv)
        result = classifier.classify()
        for col in ["open", "high", "low", "close", "volume"]:
            assert col in result.matched_columns


# ---------------------------------------------------------------------------
# Trade Data
# ---------------------------------------------------------------------------


class TestTradeData:
    """Tests for Trade Data classification."""

    def test_classifies_as_trade(self, df_trade: pd.DataFrame) -> None:
        """Trade columns should be classified as Trade Data."""
        classifier = DatasetClassifier(df_trade)
        result = classifier.classify()
        assert result.dataset_type == "Trade Data"

    def test_matched_columns_include_trade_id(self, df_trade: pd.DataFrame) -> None:
        """Matched columns should include trade_id."""
        classifier = DatasetClassifier(df_trade)
        result = classifier.classify()
        assert "trade_id" in result.matched_columns


# ---------------------------------------------------------------------------
# Macroeconomic Time Series
# ---------------------------------------------------------------------------


class TestMacroeconomicTimeSeries:
    """Tests for Macroeconomic Time Series classification."""

    def test_classifies_as_macro(self, df_macro: pd.DataFrame) -> None:
        """Macro columns should be classified as Macroeconomic Time Series."""
        classifier = DatasetClassifier(df_macro)
        result = classifier.classify()
        assert result.dataset_type == "Macroeconomic Time Series"

    def test_matched_columns_include_gdp(self, df_macro: pd.DataFrame) -> None:
        """Matched columns should include gdp."""
        classifier = DatasetClassifier(df_macro)
        result = classifier.classify()
        assert "gdp" in result.matched_columns


# ---------------------------------------------------------------------------
# Fundamental Financial Data
# ---------------------------------------------------------------------------


class TestFundamentalFinancialData:
    """Tests for Fundamental Financial Data classification."""

    def test_classifies_as_fundamental(self, df_fundamental: pd.DataFrame) -> None:
        """Fundamental columns should be classified as Fundamental Financial Data."""
        classifier = DatasetClassifier(df_fundamental)
        result = classifier.classify()
        assert result.dataset_type == "Fundamental Financial Data"

    def test_matched_columns_include_revenue(self, df_fundamental: pd.DataFrame) -> None:
        """Matched columns should include revenue."""
        classifier = DatasetClassifier(df_fundamental)
        result = classifier.classify()
        assert "revenue" in result.matched_columns


# ---------------------------------------------------------------------------
# Cross-Sectional Data
# ---------------------------------------------------------------------------


class TestCrossSectionalData:
    """Tests for Cross-Sectional Data classification."""

    def test_classifies_as_cross_sectional(self, df_cross_sectional: pd.DataFrame) -> None:
        """Cross-sectional columns should be classified as Cross-Sectional Data."""
        classifier = DatasetClassifier(df_cross_sectional)
        result = classifier.classify()
        assert result.dataset_type == "Cross-Sectional Data"

    def test_matched_columns_include_ticker(self, df_cross_sectional: pd.DataFrame) -> None:
        """Matched columns should include ticker."""
        classifier = DatasetClassifier(df_cross_sectional)
        result = classifier.classify()
        assert "ticker" in result.matched_columns


# ---------------------------------------------------------------------------
# Generic Time Series
# ---------------------------------------------------------------------------


class TestGenericTimeSeries:
    """Tests for Generic Time Series classification."""

    def test_classifies_as_generic(self, df_generic_time_series: pd.DataFrame) -> None:
        """A DataFrame with a datetime column and no specific indicators
        should be classified as Generic Time Series."""
        classifier = DatasetClassifier(df_generic_time_series)
        result = classifier.classify()
        assert result.dataset_type == "Generic Time Series"

    def test_low_confidence(self, df_generic_time_series: pd.DataFrame) -> None:
        """Generic classification should have low confidence."""
        classifier = DatasetClassifier(df_generic_time_series)
        result = classifier.classify()
        assert result.confidence <= 0.5


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    """Tests for edge cases."""

    def test_empty_dataframe(self, df_empty: pd.DataFrame) -> None:
        """An empty DataFrame should be classified as Generic Time Series."""
        classifier = DatasetClassifier(df_empty)
        result = classifier.classify()
        assert result.dataset_type == "Generic Time Series"
        assert result.confidence == 0.0

    def test_case_insensitive_matching(self) -> None:
        """Column names should be matched case-insensitively."""
        df = pd.DataFrame(
            {
                "Open": [1.0, 2.0],
                "High": [1.5, 2.5],
                "Low": [0.5, 1.5],
                "Close": [1.2, 2.2],
                "Volume": [100, 200],
            }
        )
        classifier = DatasetClassifier(df)
        result = classifier.classify()
        assert result.dataset_type == "OHLCV Market Data"

    def test_no_datetime_no_indicators(self) -> None:
        """A DataFrame with no datetime and no indicators should be
        classified as Generic Time Series with low confidence."""
        df = pd.DataFrame(
            {
                "col_a": [1, 2, 3],
                "col_b": [4, 5, 6],
            }
        )
        classifier = DatasetClassifier(df)
        result = classifier.classify()
        assert result.dataset_type == "Generic Time Series"
        assert result.confidence <= 0.5

    def test_confidence_in_range(self, df_order_book: pd.DataFrame) -> None:
        """Confidence should always be between 0 and 1."""
        classifier = DatasetClassifier(df_order_book)
        result = classifier.classify()
        assert 0.0 <= result.confidence <= 1.0


# ---------------------------------------------------------------------------
# ClassificationResult
# ---------------------------------------------------------------------------


class TestClassificationResult:
    """Tests for the ClassificationResult dataclass."""

    def test_classify_returns_classification_result(self, df_order_book: pd.DataFrame) -> None:
        """classify() should return a ClassificationResult instance."""
        classifier = DatasetClassifier(df_order_book)
        result = classifier.classify()
        assert isinstance(result, ClassificationResult)

    def test_to_dict_returns_all_keys(self, df_order_book: pd.DataFrame) -> None:
        """to_dict() should return all expected keys."""
        classifier = DatasetClassifier(df_order_book)
        result = classifier.classify()
        d = result.to_dict()
        expected_keys = {
            "dataset_type",
            "confidence",
            "explanation",
            "matched_columns",
            "scores",
        }
        assert set(d.keys()) == expected_keys

    def test_explanation_is_string(self, df_order_book: pd.DataFrame) -> None:
        """The explanation should be a non-empty string."""
        classifier = DatasetClassifier(df_order_book)
        result = classifier.classify()
        assert isinstance(result.explanation, str)
        assert len(result.explanation) > 0

    def test_scores_contains_all_types(self, df_order_book: pd.DataFrame) -> None:
        """The scores dict should contain all specific types."""
        classifier = DatasetClassifier(df_order_book)
        result = classifier.classify()
        for type_name in DatasetClassifier._INDICATORS:
            assert type_name in result.scores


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

    def test_classify_real_data(self, real_df: pd.DataFrame) -> None:
        """Real BTC data should be classified as Order Book Data."""
        classifier = DatasetClassifier(real_df)
        result = classifier.classify()
        assert result.dataset_type == "Order Book Data"
        assert result.confidence >= 0.5

    def test_real_data_matched_columns(self, real_df: pd.DataFrame) -> None:
        """Real BTC data should match order book indicator columns."""
        classifier = DatasetClassifier(real_df)
        result = classifier.classify()
        assert "bids_notional_0" in result.matched_columns
        assert "asks_notional_0" in result.matched_columns
        assert "midpoint" in result.matched_columns
