"""Test suite for the DataInspector class.

These tests verify that :class:`DataInspector` correctly classifies
columns, counts missing values and duplicates, infers timestamp
frequencies, computes summary statistics, and measures memory usage.
"""

import os
import sys

import numpy as np
import pandas as pd

from pandas_utils import as_series, scalar_float
import pytest

# Ensure src is on the path (mirrors conftest.py behavior)
SRC_DIR = os.path.join(os.path.dirname(__file__), "..", "src")
sys.path.insert(0, os.path.abspath(SRC_DIR))

from core.data_inspector import DataInspector, InspectionResult

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def df_mixed() -> pd.DataFrame:
    """A DataFrame with numeric, categorical, and datetime columns."""
    return pd.DataFrame(
        {
            "system_time": pd.date_range("2024-01-01", periods=10, freq="1min"),
            "midpoint": np.linspace(40000, 41000, 10),
            "spread": np.linspace(0.5, 5.0, 10),
            "buys": np.arange(10, dtype=float),
            "sells": np.arange(10, dtype=float),
            "symbol": ["BTC"] * 10,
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
            "symbol": ["BTC", "BTC", "ETH", "BTC", "ETH", "BTC"],
        }
    )


@pytest.fixture
def df_no_numeric() -> pd.DataFrame:
    """A DataFrame with only categorical and datetime columns."""
    return pd.DataFrame(
        {
            "system_time": pd.date_range("2024-01-01", periods=5, freq="1min"),
            "symbol": ["BTC", "ETH", "ADA", "BTC", "ETH"],
            "regime": ["Bullish", "Bearish", "Neutral", "Bullish", "Neutral"],
        }
    )


@pytest.fixture
def df_irregular_time() -> pd.DataFrame:
    """A DataFrame with irregular timestamps (frequency cannot be inferred)."""
    return pd.DataFrame(
        {
            "system_time": pd.to_datetime(
                ["2024-01-01 00:00", "2024-01-01 00:01", "2024-01-01 00:05"]
            ),
            "midpoint": [40000.0, 41000.0, 42000.0],
        }
    )


# ---------------------------------------------------------------------------
# Column classification
# ---------------------------------------------------------------------------


class TestColumnClassification:
    """Tests for numeric, categorical, and datetime column detection."""

    def test_numeric_columns(self, df_mixed: pd.DataFrame) -> None:
        """Numeric columns should be correctly identified."""
        inspector = DataInspector(df_mixed)
        result = inspector.inspect()
        assert "midpoint" in result.numeric_columns
        assert "spread" in result.numeric_columns
        assert "buys" in result.numeric_columns
        assert "sells" in result.numeric_columns
        assert "system_time" not in result.numeric_columns
        assert "symbol" not in result.numeric_columns

    def test_categorical_columns(self, df_mixed: pd.DataFrame) -> None:
        """Categorical/object columns should be correctly identified."""
        inspector = DataInspector(df_mixed)
        result = inspector.inspect()
        assert "symbol" in result.categorical_columns
        assert "system_time" not in result.categorical_columns
        assert "midpoint" not in result.categorical_columns

    def test_datetime_columns(self, df_mixed: pd.DataFrame) -> None:
        """Datetime columns should be correctly identified."""
        inspector = DataInspector(df_mixed)
        result = inspector.inspect()
        assert "system_time" in result.datetime_columns
        assert "midpoint" not in result.datetime_columns

    def test_no_numeric_columns(self, df_no_numeric: pd.DataFrame) -> None:
        """When there are no numeric columns, the list should be empty."""
        inspector = DataInspector(df_no_numeric)
        result = inspector.inspect()
        assert result.numeric_columns == []

    def test_column_statistics_empty_when_no_numeric(self, df_no_numeric: pd.DataFrame) -> None:
        """column_statistics should be an empty DataFrame when no numeric cols."""
        inspector = DataInspector(df_no_numeric)
        result = inspector.inspect()
        assert result.column_statistics.empty


# ---------------------------------------------------------------------------
# Missing values
# ---------------------------------------------------------------------------


class TestMissingValues:
    """Tests for missing-value detection."""

    def test_missing_values_count(self, df_with_missing: pd.DataFrame) -> None:
        """Missing values should be counted per column."""
        inspector = DataInspector(df_with_missing)
        result = inspector.inspect()
        assert result.missing_values["midpoint"] == 1
        assert result.missing_values["spread"] == 1

    def test_no_missing_values(self, df_mixed: pd.DataFrame) -> None:
        """When there are no missing values, the dict should be empty."""
        inspector = DataInspector(df_mixed)
        result = inspector.inspect()
        assert result.missing_values == {}

    def test_missing_values_only_nonzero(self, df_with_missing: pd.DataFrame) -> None:
        """Only columns with missing values should appear in the dict."""
        inspector = DataInspector(df_with_missing)
        result = inspector.inspect()
        assert "system_time" not in result.missing_values
        assert "symbol" not in result.missing_values


# ---------------------------------------------------------------------------
# Duplicate rows
# ---------------------------------------------------------------------------


class TestDuplicateRows:
    """Tests for duplicate-row detection."""

    def test_duplicate_count(self, df_with_missing: pd.DataFrame) -> None:
        """Duplicate rows should be counted correctly.

        The fixture's last two rows share the same midpoint and spread
        but differ in the ``symbol`` column, so they are **not**
        duplicates — the count should be 0.
        """
        inspector = DataInspector(df_with_missing)
        result = inspector.inspect()
        assert result.duplicate_rows == 0

    def test_duplicate_count_with_actual_duplicates(self) -> None:
        """Duplicate rows should be counted when they exist."""
        df = pd.DataFrame(
            {
                "a": [1, 2, 2, 3, 3],
                "b": [10, 20, 20, 30, 30],
            }
        )
        inspector = DataInspector(df)
        result = inspector.inspect()
        assert result.duplicate_rows == 2

    def test_no_duplicates(self, df_mixed: pd.DataFrame) -> None:
        """When there are no duplicates, the count should be 0."""
        inspector = DataInspector(df_mixed)
        result = inspector.inspect()
        assert result.duplicate_rows == 0


# ---------------------------------------------------------------------------
# Timestamp frequency
# ---------------------------------------------------------------------------


class TestTimestampFrequency:
    """Tests for timestamp frequency inference."""

    def test_regular_frequency(self, df_mixed: pd.DataFrame) -> None:
        """Regular 1-minute timestamps should infer a minute frequency."""
        inspector = DataInspector(df_mixed)
        result = inspector.inspect()
        assert result.timestamp_frequency["system_time"] == "min"

    def test_irregular_frequency(self, df_irregular_time: pd.DataFrame) -> None:
        """Irregular timestamps should return None for frequency."""
        inspector = DataInspector(df_irregular_time)
        result = inspector.inspect()
        assert result.timestamp_frequency["system_time"] is None

    def test_no_datetime_columns(self, df_no_numeric: pd.DataFrame) -> None:
        """When there are datetime columns, frequency should be inferred."""
        inspector = DataInspector(df_no_numeric)
        result = inspector.inspect()
        assert "system_time" in result.timestamp_frequency
        assert result.timestamp_frequency["system_time"] == "min"

    def test_frequency_with_few_rows(self) -> None:
        """Fewer than 3 rows should return None for frequency."""
        df = pd.DataFrame(
            {
                "system_time": pd.date_range("2024-01-01", periods=2, freq="1min"),
                "midpoint": [40000.0, 41000.0],
            }
        )
        inspector = DataInspector(df)
        result = inspector.inspect()
        assert result.timestamp_frequency["system_time"] is None


# ---------------------------------------------------------------------------
# Column statistics
# ---------------------------------------------------------------------------


class TestColumnStatistics:
    """Tests for column statistics (describe)."""

    def test_statistics_has_expected_rows(self, df_mixed: pd.DataFrame) -> None:
        """The statistics DataFrame should have standard describe rows."""
        inspector = DataInspector(df_mixed)
        result = inspector.inspect()
        stats = result.column_statistics
        assert "midpoint" in stats.index
        assert "spread" in stats.index
        assert "buys" in stats.index
        # Standard describe statistics
        for stat in ["count", "mean", "std", "min", "25%", "50%", "75%", "max"]:
            assert stat in stats.columns

    def test_statistics_values_correct(self, df_mixed: pd.DataFrame) -> None:
        """Statistics values should match pandas describe output."""
        inspector = DataInspector(df_mixed)
        result = inspector.inspect()
        expected = df_mixed[["midpoint", "spread", "buys", "sells"]].describe().T
        pd.testing.assert_frame_equal(result.column_statistics, expected)


# ---------------------------------------------------------------------------
# Memory usage
# ---------------------------------------------------------------------------


class TestMemoryUsage:
    """Tests for memory usage reporting."""

    def test_memory_usage_keys(self, df_mixed: pd.DataFrame) -> None:
        """Memory usage should include all columns."""
        inspector = DataInspector(df_mixed)
        result = inspector.inspect()
        for col in df_mixed.columns:
            assert col in result.memory_usage

    def test_memory_usage_positive(self, df_mixed: pd.DataFrame) -> None:
        """Memory usage values should be positive integers."""
        inspector = DataInspector(df_mixed)
        result = inspector.inspect()
        for _col, mem in result.memory_usage.items():
            assert isinstance(mem, int)
            assert mem >= 0

    def test_memory_usage_matches_pandas(self, df_mixed: pd.DataFrame) -> None:
        """Memory usage should match pandas' own calculation."""
        inspector = DataInspector(df_mixed)
        result = inspector.inspect()
        expected = df_mixed.memory_usage(index=False, deep=True)
        for col in df_mixed.columns:
            assert result.memory_usage[col] == int(scalar_float(as_series(expected)[col]))


# ---------------------------------------------------------------------------
# Dataset size
# ---------------------------------------------------------------------------


class TestDatasetSize:
    """Tests for dataset size reporting."""

    def test_dataset_size(self, df_mixed: pd.DataFrame) -> None:
        """Dataset size should match the DataFrame shape."""
        inspector = DataInspector(df_mixed)
        result = inspector.inspect()
        assert result.dataset_size == df_mixed.shape

    def test_dataset_size_empty(self) -> None:
        """An empty DataFrame should report (0, 0)."""
        df = pd.DataFrame()
        inspector = DataInspector(df)
        result = inspector.inspect()
        assert result.dataset_size == (0, 0)


# ---------------------------------------------------------------------------
# InspectionResult
# ---------------------------------------------------------------------------


class TestInspectionResult:
    """Tests for the InspectionResult dataclass."""

    def test_inspect_returns_inspection_result(self, df_mixed: pd.DataFrame) -> None:
        """inspect() should return an InspectionResult instance."""
        inspector = DataInspector(df_mixed)
        result = inspector.inspect()
        assert isinstance(result, InspectionResult)

    def test_to_dict_returns_all_keys(self, df_mixed: pd.DataFrame) -> None:
        """to_dict() should return all expected keys."""
        inspector = DataInspector(df_mixed)
        result = inspector.inspect()
        d = result.to_dict()
        expected_keys = {
            "numeric_columns",
            "categorical_columns",
            "datetime_columns",
            "missing_values",
            "duplicate_rows",
            "timestamp_frequency",
            "column_statistics",
            "memory_usage",
            "dataset_size",
            "possible_asset_identifier",
            "possible_timeframe",
            "possible_datetime_column",
        }
        assert set(d.keys()) == expected_keys

    def test_to_dict_column_statistics_is_dict(self, df_mixed: pd.DataFrame) -> None:
        """to_dict() should convert column_statistics to a dict."""
        inspector = DataInspector(df_mixed)
        result = inspector.inspect()
        d = result.to_dict()
        assert isinstance(d["column_statistics"], dict)

    def test_default_values(self) -> None:
        """A default InspectionResult should have sensible defaults."""
        result = InspectionResult()
        assert result.numeric_columns == []
        assert result.categorical_columns == []
        assert result.datetime_columns == []
        assert result.missing_values == {}
        assert result.duplicate_rows == 0
        assert result.timestamp_frequency == {}
        assert result.column_statistics.empty
        assert result.memory_usage == {}
        assert result.dataset_size == (0, 0)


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

    def test_inspect_real_data(self, real_df: pd.DataFrame) -> None:
        """Inspection should run without error on real BTC data."""
        inspector = DataInspector(real_df)
        result = inspector.inspect()
        assert isinstance(result, InspectionResult)
        assert result.dataset_size == real_df.shape
        assert len(result.numeric_columns) > 0
        assert "system_time" in result.datetime_columns

    def test_real_data_timestamp_frequency(self, real_df: pd.DataFrame) -> None:
        """The real BTC 1-minute data should have a minute frequency."""
        inspector = DataInspector(real_df)
        result = inspector.inspect()
        assert result.timestamp_frequency["system_time"] == "min"
