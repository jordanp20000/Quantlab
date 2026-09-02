"""Test suite for the research.factor_engine module."""

import os
import sys

import numpy as np
import pandas as pd

from pandas_utils import as_series
import pytest

SRC_DIR = os.path.join(os.path.dirname(__file__), "..", "src")
sys.path.insert(0, os.path.abspath(SRC_DIR))

from research.factor_engine import Factor, FactorFramework, FactorResult

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def sample_df() -> pd.DataFrame:
    """A sample DataFrame for testing."""
    np.random.seed(42)
    return pd.DataFrame(
        {
            "price": np.random.normal(100, 5, 100),
            "volume": np.random.normal(1000, 200, 100),
            "spread": np.random.normal(0.5, 0.1, 100),
        }
    )


@pytest.fixture
def simple_factor() -> Factor:
    """A simple factor that returns the price column."""

    class PriceFactor(Factor):
        name = "price_factor"
        description = "Returns the price column."

        def compute(self, df: pd.DataFrame) -> pd.Series:
            return as_series(df["price"])

    return PriceFactor()


@pytest.fixture
def volume_factor() -> Factor:
    """A simple factor that returns the volume column."""

    class VolumeFactor(Factor):
        name = "volume_factor"
        description = "Returns the volume column."

        def compute(self, df: pd.DataFrame) -> pd.Series:
            return as_series(df["volume"])

    return VolumeFactor()


# ---------------------------------------------------------------------------
# Factor base class
# ---------------------------------------------------------------------------


class TestFactor:
    """Tests for the Factor base class."""

    def test_compute_not_implemented(self, sample_df: pd.DataFrame) -> None:
        """Base Factor.compute should raise NotImplementedError."""
        factor = Factor()
        with pytest.raises(NotImplementedError):
            factor.compute(sample_df)

    def test_repr(self) -> None:
        """__repr__ should include the factor name."""
        factor = Factor()
        assert "base_factor" in repr(factor)


# ---------------------------------------------------------------------------
# FactorFramework
# ---------------------------------------------------------------------------


class TestFactorFramework:
    """Tests for the FactorFramework class."""

    def test_register_factor(self, sample_df: pd.DataFrame, simple_factor: Factor) -> None:
        """register should add a factor to the framework."""
        framework = FactorFramework()
        framework.register(simple_factor)
        assert len(framework._factors) == 1

    def test_register_callable(self, sample_df: pd.DataFrame) -> None:
        """register should accept a plain callable."""
        framework = FactorFramework()

        def my_factor(df: pd.DataFrame) -> pd.Series:
            return as_series(df["price"])

        framework.register(my_factor)
        assert len(framework._factors) == 1

    def test_register_many(
        self,
        sample_df: pd.DataFrame,
        simple_factor: Factor,
        volume_factor: Factor,
    ) -> None:
        """register_many should add multiple factors."""
        framework = FactorFramework()
        framework.register_many([simple_factor, volume_factor])
        assert len(framework._factors) == 2

    def test_register_many_with_weights(
        self,
        sample_df: pd.DataFrame,
        simple_factor: Factor,
        volume_factor: Factor,
    ) -> None:
        """register_many should accept weights."""
        framework = FactorFramework()
        framework.register_many(
            [simple_factor, volume_factor],
            weights={"price_factor": 2.0, "volume_factor": 1.0},
        )
        assert framework._weights["price_factor"] == 2.0
        assert framework._weights["volume_factor"] == 1.0

    def test_register_invalid_type(self) -> None:
        """register should raise TypeError for invalid types."""
        framework = FactorFramework()
        with pytest.raises(TypeError):
            framework.register(42)  # type: ignore[arg-type]

    def test_run_all_returns_factor_result(
        self, sample_df: pd.DataFrame, simple_factor: Factor
    ) -> None:
        """run_all should return a FactorResult."""
        framework = FactorFramework()
        framework.register(simple_factor)
        result = framework.run_all(sample_df)
        assert isinstance(result, FactorResult)

    def test_run_all_computes_raw_values(
        self, sample_df: pd.DataFrame, simple_factor: Factor
    ) -> None:
        """run_all should compute raw values for each factor."""
        framework = FactorFramework()
        framework.register(simple_factor)
        result = framework.run_all(sample_df)
        assert "price_factor" in result.raw_values
        assert len(result.raw_values["price_factor"]) == len(sample_df)

    def test_run_all_computes_normalized_values(
        self, sample_df: pd.DataFrame, simple_factor: Factor
    ) -> None:
        """run_all should compute normalized values."""
        framework = FactorFramework()
        framework.register(simple_factor)
        result = framework.run_all(sample_df)
        assert "price_factor" in result.normalized_values
        # Normalized values should have mean ~0
        assert result.normalized_values["price_factor"].mean() == pytest.approx(0, abs=1e-10)

    def test_run_all_computes_composite_score(
        self,
        sample_df: pd.DataFrame,
        simple_factor: Factor,
        volume_factor: Factor,
    ) -> None:
        """run_all should compute a composite score."""
        framework = FactorFramework()
        framework.register(simple_factor)
        framework.register(volume_factor)
        result = framework.run_all(sample_df)
        assert len(result.composite_score) == len(sample_df)

    def test_run_all_no_factors(self, sample_df: pd.DataFrame) -> None:
        """run_all with no factors should return a note."""
        framework = FactorFramework()
        result = framework.run_all(sample_df)
        assert "No factors registered" in result.notes[0]

    def test_run_all_weights_normalized(
        self,
        sample_df: pd.DataFrame,
        simple_factor: Factor,
        volume_factor: Factor,
    ) -> None:
        """Weights should be normalized to sum to 1."""
        framework = FactorFramework()
        framework.register(simple_factor, weight=3.0)
        framework.register(volume_factor, weight=1.0)
        result = framework.run_all(sample_df)
        total = sum(result.weights.values())
        assert total == pytest.approx(1.0)

    def test_summary_returns_dict(self, sample_df: pd.DataFrame, simple_factor: Factor) -> None:
        """summary should return a dictionary."""
        framework = FactorFramework()
        framework.register(simple_factor)
        framework.run_all(sample_df)
        s = framework.summary()
        assert isinstance(s, dict)
        assert "factors" in s
        assert "weights" in s

    def test_summary_auto_runs(self, sample_df: pd.DataFrame, simple_factor: Factor) -> None:
        """summary should auto-run if run_all hasn't been called."""
        framework = FactorFramework()
        framework.register(simple_factor)
        s = framework.summary()
        assert "factors" in s

    def test_results_raises_without_run_all(self, simple_factor: Factor) -> None:
        """results should raise RuntimeError if run_all hasn't been called."""
        framework = FactorFramework()
        framework.register(simple_factor)
        with pytest.raises(RuntimeError):
            framework.results()

    def test_results_returns_factor_result(
        self, sample_df: pd.DataFrame, simple_factor: Factor
    ) -> None:
        """results should return a FactorResult."""
        framework = FactorFramework()
        framework.register(simple_factor)
        framework.run_all(sample_df)
        r = framework.results()
        assert isinstance(r, FactorResult)

    def test_to_dict_json_serializable(
        self, sample_df: pd.DataFrame, simple_factor: Factor
    ) -> None:
        """to_dict should be JSON-serializable."""
        import json

        framework = FactorFramework()
        framework.register(simple_factor)
        result = framework.run_all(sample_df)
        d = result.to_dict()
        json.dumps(d)


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    """Tests for edge cases."""

    def test_factor_failure_handled(self, sample_df: pd.DataFrame) -> None:
        """A failing factor should not crash run_all."""

        class BadFactor(Factor):
            name = "bad_factor"

            def compute(self, df: pd.DataFrame) -> pd.Series:
                raise ValueError("Intentional error")

        framework = FactorFramework()
        framework.register(BadFactor())
        result = framework.run_all(sample_df)
        assert "bad_factor" in result.raw_values

    def test_empty_dataframe(self) -> None:
        """An empty DataFrame should not crash."""
        framework = FactorFramework()

        def my_factor(df: pd.DataFrame) -> pd.Series:
            return pd.Series(dtype=float)

        framework.register(my_factor)
        result = framework.run_all(pd.DataFrame())
        assert isinstance(result, FactorResult)
