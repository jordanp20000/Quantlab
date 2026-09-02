"""Test suite for the research.anomaly_detection module."""

import os
import sys

import numpy as np
import pandas as pd
import pytest

SRC_DIR = os.path.join(os.path.dirname(__file__), "..", "src")
sys.path.insert(0, os.path.abspath(SRC_DIR))

from research.anomaly_detection import AnomalyDetectionEngine, AnomalyResult

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def normal_df() -> pd.DataFrame:
    """A DataFrame with normally distributed data."""
    np.random.seed(42)
    return pd.DataFrame(
        {
            "price": np.random.normal(100, 5, 200),
            "volume": np.random.normal(1000, 200, 200),
        }
    )


@pytest.fixture
def df_with_anomalies() -> pd.DataFrame:
    """A DataFrame with injected anomalies."""
    np.random.seed(42)
    n = 200
    price = np.random.normal(100, 5, n)
    volume = np.random.normal(1000, 200, n)
    # Inject anomalies
    price[50] = 500  # extreme outlier
    price[100] = 10  # extreme outlier
    volume[75] = 5000  # extreme outlier
    return pd.DataFrame({"price": price, "volume": volume})


@pytest.fixture
def empty_df() -> pd.DataFrame:
    """An empty DataFrame."""
    return pd.DataFrame()


# ---------------------------------------------------------------------------
# AnomalyResult
# ---------------------------------------------------------------------------


class TestAnomalyResult:
    """Tests for the AnomalyResult dataclass."""

    def test_default_values(self) -> None:
        """Default values should be set correctly."""
        result = AnomalyResult()
        assert result.anomalies.empty
        assert result.rolling_zscore_anomalies.empty
        assert result.isolation_forest_anomalies.empty
        assert result.lof_anomalies.empty
        assert result.mahalanobis_anomalies.empty
        assert result.notes == []

    def test_to_dict(self) -> None:
        """to_dict should return all expected keys."""
        result = AnomalyResult(notes=["test note"])
        d = result.to_dict()
        assert "anomalies" in d
        assert "rolling_zscore_anomalies" in d
        assert "isolation_forest_anomalies" in d
        assert "lof_anomalies" in d
        assert "mahalanobis_anomalies" in d
        assert "notes" in d


# ---------------------------------------------------------------------------
# AnomalyDetectionEngine
# ---------------------------------------------------------------------------


class TestAnomalyDetectionEngine:
    """Tests for the AnomalyDetectionEngine class."""

    def test_init_default_columns(self, normal_df: pd.DataFrame) -> None:
        """Default columns should be all numeric columns."""
        engine = AnomalyDetectionEngine(normal_df)
        assert set(engine.columns) == {"price", "volume"}

    def test_init_custom_columns(self, normal_df: pd.DataFrame) -> None:
        """Custom columns should be filtered to existing columns."""
        engine = AnomalyDetectionEngine(normal_df, columns=["price", "nonexistent"])
        assert engine.columns == ["price"]

    def test_run_all_returns_anomaly_result(self, normal_df: pd.DataFrame) -> None:
        """run_all should return an AnomalyResult."""
        engine = AnomalyDetectionEngine(normal_df)
        result = engine.run_all()
        assert isinstance(result, AnomalyResult)

    def test_run_all_detects_anomalies(self, df_with_anomalies: pd.DataFrame) -> None:
        """run_all should detect injected anomalies."""
        engine = AnomalyDetectionEngine(df_with_anomalies, zscore_threshold=2.0)
        result = engine.run_all()
        assert len(result.anomalies) > 0

    def test_rolling_zscore_detects_anomalies(self, df_with_anomalies: pd.DataFrame) -> None:
        """Rolling z-score should detect injected anomalies."""
        engine = AnomalyDetectionEngine(df_with_anomalies, zscore_threshold=2.0)
        result = engine.run_all()
        assert len(result.rolling_zscore_anomalies) > 0

    def test_isolation_forest_detects_anomalies(self, df_with_anomalies: pd.DataFrame) -> None:
        """Isolation Forest should detect injected anomalies."""
        pytest.importorskip("sklearn")
        engine = AnomalyDetectionEngine(df_with_anomalies)
        result = engine.run_all()
        assert len(result.isolation_forest_anomalies) > 0

    def test_lof_detects_anomalies(self, df_with_anomalies: pd.DataFrame) -> None:
        """LOF should detect injected anomalies."""
        pytest.importorskip("sklearn")
        engine = AnomalyDetectionEngine(df_with_anomalies)
        result = engine.run_all()
        assert len(result.lof_anomalies) > 0

    def test_mahalanobis_detects_anomalies(self, df_with_anomalies: pd.DataFrame) -> None:
        """Mahalanobis Distance should detect injected anomalies."""
        engine = AnomalyDetectionEngine(df_with_anomalies)
        result = engine.run_all()
        assert len(result.mahalanobis_anomalies) > 0

    def test_no_anomalies_in_normal_data(self, normal_df: pd.DataFrame) -> None:
        """Normal data should have few or no anomalies."""
        engine = AnomalyDetectionEngine(normal_df, zscore_threshold=5.0)
        result = engine.run_all()
        # With a high threshold, there should be no z-score anomalies
        assert len(result.rolling_zscore_anomalies) == 0

    def test_anomalies_ranked_by_score(self, df_with_anomalies: pd.DataFrame) -> None:
        """Anomalies should be ranked by score (descending)."""
        engine = AnomalyDetectionEngine(df_with_anomalies, zscore_threshold=2.0)
        result = engine.run_all()
        if len(result.anomalies) > 1:
            scores = np.array(result.anomalies["score"].tolist(), dtype=float)
            assert all(scores[i] >= scores[i + 1] for i in range(len(scores) - 1))

    def test_anomalies_have_explanations(self, df_with_anomalies: pd.DataFrame) -> None:
        """Each anomaly should have an explanation."""
        engine = AnomalyDetectionEngine(df_with_anomalies, zscore_threshold=2.0)
        result = engine.run_all()
        for _, row in result.anomalies.iterrows():
            assert "explanation" in row
            assert len(row["explanation"]) > 0

    def test_summary_returns_dict(self, normal_df: pd.DataFrame) -> None:
        """summary should return a dictionary."""
        engine = AnomalyDetectionEngine(normal_df)
        engine.run_all()
        s = engine.summary()
        assert isinstance(s, dict)
        assert "total_anomalies" in s
        assert "rolling_zscore_count" in s
        assert "isolation_forest_count" in s
        assert "lof_count" in s
        assert "mahalanobis_count" in s

    def test_summary_auto_runs(self, normal_df: pd.DataFrame) -> None:
        """summary should auto-run if run_all hasn't been called."""
        engine = AnomalyDetectionEngine(normal_df)
        s = engine.summary()
        assert "total_anomalies" in s

    def test_results_returns_anomaly_result(self, normal_df: pd.DataFrame) -> None:
        """results should return an AnomalyResult."""
        engine = AnomalyDetectionEngine(normal_df)
        engine.run_all()
        r = engine.results()
        assert isinstance(r, AnomalyResult)

    def test_results_auto_runs(self, normal_df: pd.DataFrame) -> None:
        """results should auto-run if run_all hasn't been called."""
        engine = AnomalyDetectionEngine(normal_df)
        r = engine.results()
        assert isinstance(r, AnomalyResult)


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    """Tests for edge cases."""

    def test_empty_dataframe(self, empty_df: pd.DataFrame) -> None:
        """An empty DataFrame should return a note."""
        engine = AnomalyDetectionEngine(empty_df)
        result = engine.run_all()
        assert "No numeric columns" in result.notes[0]

    def test_no_numeric_columns(self) -> None:
        """A DataFrame with no numeric columns should return a note."""
        df = pd.DataFrame({"a": ["x", "y", "z"], "b": ["p", "q", "r"]})
        engine = AnomalyDetectionEngine(df)
        result = engine.run_all()
        assert "No numeric columns" in result.notes[0]

    def test_single_row(self) -> None:
        """A single-row DataFrame should not crash."""
        df = pd.DataFrame({"price": [100.0], "volume": [1000.0]})
        engine = AnomalyDetectionEngine(df)
        result = engine.run_all()
        assert isinstance(result, AnomalyResult)

    def test_constant_data(self) -> None:
        """Constant data should not crash."""
        df = pd.DataFrame({"price": [100.0] * 50, "volume": [1000.0] * 50})
        engine = AnomalyDetectionEngine(df, zscore_threshold=2.0)
        result = engine.run_all()
        assert isinstance(result, AnomalyResult)
