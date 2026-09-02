"""Test suite for the math_engine.risk_engine module.

These tests verify that :class:`RiskEngine` correctly computes
Drawdown, Sortino, Calmar, Beta, Historical Volatility, and Tracking
Error for known inputs, handles edge cases gracefully, and that
``run_all()``, ``summary()``, and ``results()`` work as expected.
"""

import os
import sys

import numpy as np
import pandas as pd
import pytest

# Ensure src is on the path (mirrors conftest.py behavior)
SRC_DIR = os.path.join(os.path.dirname(__file__), "..", "src")
sys.path.insert(0, os.path.abspath(SRC_DIR))

from math_engine.risk_engine import RiskEngine, RiskResult

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def normal_returns() -> pd.Series:
    """A series of normally distributed returns."""
    np.random.seed(42)
    return pd.Series(np.random.normal(0.001, 0.02, 1000))


@pytest.fixture
def benchmark_returns() -> pd.Series:
    """A series of benchmark returns (correlated with normal_returns)."""
    np.random.seed(42)
    base = np.random.normal(0.001, 0.02, 1000)
    noise = np.random.normal(0, 0.01, 1000)
    return pd.Series(base + noise)


@pytest.fixture
def constant_returns() -> pd.Series:
    """A series of constant returns (no variation)."""
    return pd.Series([0.001] * 100)


@pytest.fixture
def empty_returns() -> pd.Series:
    """An empty returns series."""
    return pd.Series([], dtype=float)


@pytest.fixture
def returns_with_nan() -> pd.Series:
    """A returns series with NaN values."""
    np.random.seed(42)
    data = np.random.normal(0.001, 0.02, 100)
    data[::10] = np.nan
    return pd.Series(data)


@pytest.fixture
def declining_returns() -> pd.Series:
    """A series of returns that decline over time (negative trend)."""
    np.random.seed(42)
    base = np.linspace(0.002, -0.002, 100)
    noise = np.random.normal(0, 0.01, 100)
    return pd.Series(base + noise)


# ---------------------------------------------------------------------------
# run_all
# ---------------------------------------------------------------------------


class TestRunAll:
    """Tests for the run_all method."""

    def test_returns_risk_result(self, normal_returns: pd.Series) -> None:
        """run_all should return a RiskResult."""
        engine = RiskEngine(normal_returns)
        result = engine.run_all()
        assert isinstance(result, RiskResult)

    def test_max_drawdown_is_negative_or_zero(self, normal_returns: pd.Series) -> None:
        """Max drawdown should be negative or zero."""
        engine = RiskEngine(normal_returns)
        result = engine.run_all()
        assert result.max_drawdown <= 0

    def test_max_drawdown_matches_manual(self, normal_returns: pd.Series) -> None:
        """Max drawdown should match manual calculation."""
        engine = RiskEngine(normal_returns)
        result = engine.run_all()
        cumulative = (1 + normal_returns).cumprod()
        running_max = cumulative.cummax()
        drawdown = (cumulative - running_max) / running_max
        expected = drawdown.min()
        assert result.max_drawdown == pytest.approx(expected)

    def test_drawdown_series_length(self, normal_returns: pd.Series) -> None:
        """Drawdown series should have the same length as returns."""
        engine = RiskEngine(normal_returns)
        result = engine.run_all()
        assert len(result.drawdown_series) == len(normal_returns)

    def test_historical_volatility_positive(self, normal_returns: pd.Series) -> None:
        """Historical volatility should be positive."""
        engine = RiskEngine(normal_returns, periods_per_year=252)
        result = engine.run_all()
        assert result.historical_volatility > 0

    def test_historical_volatility_matches_manual(self, normal_returns: pd.Series) -> None:
        """Historical volatility should match manual calculation."""
        engine = RiskEngine(normal_returns, periods_per_year=252)
        result = engine.run_all()
        expected = normal_returns.std() * np.sqrt(252)
        assert result.historical_volatility == pytest.approx(expected)

    def test_beta_with_benchmark(
        self,
        normal_returns: pd.Series,
        benchmark_returns: pd.Series,
    ) -> None:
        """Beta should be computed when a benchmark is provided."""
        engine = RiskEngine(normal_returns, benchmark=benchmark_returns)
        result = engine.run_all()
        assert not np.isnan(result.beta)

    def test_beta_without_benchmark(self, normal_returns: pd.Series) -> None:
        """Beta should be NaN when no benchmark is provided."""
        engine = RiskEngine(normal_returns)
        result = engine.run_all()
        assert np.isnan(result.beta)

    def test_tracking_error_with_benchmark(
        self,
        normal_returns: pd.Series,
        benchmark_returns: pd.Series,
    ) -> None:
        """Tracking error should be computed when a benchmark is provided."""
        engine = RiskEngine(normal_returns, benchmark=benchmark_returns)
        result = engine.run_all()
        assert not np.isnan(result.tracking_error)

    def test_tracking_error_without_benchmark(self, normal_returns: pd.Series) -> None:
        """Tracking error should be NaN when no benchmark is provided."""
        engine = RiskEngine(normal_returns)
        result = engine.run_all()
        assert np.isnan(result.tracking_error)

    def test_sortino_ratio_is_float(self, normal_returns: pd.Series) -> None:
        """Sortino ratio should be a float."""
        engine = RiskEngine(normal_returns)
        result = engine.run_all()
        assert isinstance(result.sortino_ratio, float)

    def test_calmar_ratio_is_float(self, normal_returns: pd.Series) -> None:
        """Calmar ratio should be a float."""
        engine = RiskEngine(normal_returns)
        result = engine.run_all()
        assert isinstance(result.calmar_ratio, float)

    def test_empty_returns_returns_note(self, empty_returns: pd.Series) -> None:
        """Empty returns should return a result with a note."""
        engine = RiskEngine(empty_returns)
        result = engine.run_all()
        assert "No returns data available" in result.notes[0]

    def test_nan_returns_dropped(self, returns_with_nan: pd.Series) -> None:
        """NaN values should be dropped before analysis."""
        engine = RiskEngine(returns_with_nan)
        engine.run_all()
        assert len(engine.returns) == 90  # 100 - 10 NaN

    def test_declining_returns_negative_drawdown(self, declining_returns: pd.Series) -> None:
        """Declining returns should produce a negative max drawdown."""
        engine = RiskEngine(declining_returns)
        result = engine.run_all()
        assert result.max_drawdown < 0

    def test_constant_returns_zero_drawdown(self, constant_returns: pd.Series) -> None:
        """Constant returns should produce zero max drawdown."""
        engine = RiskEngine(constant_returns)
        result = engine.run_all()
        assert result.max_drawdown == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# summary
# ---------------------------------------------------------------------------


class TestSummary:
    """Tests for the summary method."""

    def test_summary_returns_dict(self, normal_returns: pd.Series) -> None:
        """summary() should return a dictionary."""
        engine = RiskEngine(normal_returns)
        engine.run_all()
        s = engine.summary()
        assert isinstance(s, dict)

    def test_summary_has_all_keys(self, normal_returns: pd.Series) -> None:
        """summary() should have all expected keys."""
        engine = RiskEngine(normal_returns)
        engine.run_all()
        s = engine.summary()
        expected_keys = {
            "Max Drawdown",
            "Sortino Ratio",
            "Calmar Ratio",
            "Beta",
            "Historical Volatility",
            "Tracking Error",
        }
        assert set(s.keys()) == expected_keys

    def test_summary_auto_runs(self, normal_returns: pd.Series) -> None:
        """summary() should auto-run if run_all() hasn't been called."""
        engine = RiskEngine(normal_returns)
        s = engine.summary()
        assert "Max Drawdown" in s

    def test_summary_values_match_results(self, normal_returns: pd.Series) -> None:
        """summary() values should match the results object."""
        engine = RiskEngine(normal_returns)
        result = engine.run_all()
        s = engine.summary()
        assert s["Max Drawdown"] == pytest.approx(result.max_drawdown)
        assert s["Sortino Ratio"] == pytest.approx(result.sortino_ratio)
        assert s["Calmar Ratio"] == pytest.approx(result.calmar_ratio)
        # Beta and Tracking Error are NaN when no benchmark is provided
        assert np.isnan(s["Beta"])
        assert np.isnan(result.beta)
        assert s["Historical Volatility"] == pytest.approx(result.historical_volatility)
        assert np.isnan(s["Tracking Error"])
        assert np.isnan(result.tracking_error)


# ---------------------------------------------------------------------------
# results
# ---------------------------------------------------------------------------


class TestResults:
    """Tests for the results method."""

    def test_results_returns_risk_result(self, normal_returns: pd.Series) -> None:
        """results() should return a RiskResult."""
        engine = RiskEngine(normal_returns)
        r = engine.results()
        assert isinstance(r, RiskResult)

    def test_results_auto_runs(self, normal_returns: pd.Series) -> None:
        """results() should auto-run if run_all() hasn't been called."""
        engine = RiskEngine(normal_returns)
        r = engine.results()
        assert r.max_drawdown <= 0

    def test_results_same_as_run_all(self, normal_returns: pd.Series) -> None:
        """results() should return the same result as run_all()."""
        engine = RiskEngine(normal_returns)
        result1 = engine.run_all()
        result2 = engine.results()
        assert result1.max_drawdown == pytest.approx(result2.max_drawdown)
        assert result1.sortino_ratio == pytest.approx(result2.sortino_ratio)


# ---------------------------------------------------------------------------
# to_dict
# ---------------------------------------------------------------------------


class TestToDict:
    """Tests for the to_dict method."""

    def test_to_dict_returns_all_keys(self, normal_returns: pd.Series) -> None:
        """to_dict() should return all expected keys."""
        engine = RiskEngine(normal_returns)
        result = engine.run_all()
        d = result.to_dict()
        expected_keys = {
            "max_drawdown",
            "sortino_ratio",
            "calmar_ratio",
            "beta",
            "historical_volatility",
            "tracking_error",
            "drawdown_series",
            "notes",
        }
        assert set(d.keys()) == expected_keys

    def test_to_dict_is_json_serializable(self, normal_returns: pd.Series) -> None:
        """to_dict() output should be JSON-serializable."""
        import json

        engine = RiskEngine(normal_returns)
        result = engine.run_all()
        d = result.to_dict()
        json.dumps(d)  # should not raise


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    """Tests for edge cases."""

    def test_beta_perfect_correlation(self, normal_returns: pd.Series) -> None:
        """Beta should be ~1 when returns perfectly match benchmark."""
        engine = RiskEngine(normal_returns, benchmark=normal_returns)
        result = engine.run_all()
        assert result.beta == pytest.approx(1.0, abs=0.01)

    def test_tracking_error_zero_for_identical(self, normal_returns: pd.Series) -> None:
        """Tracking error should be ~0 when returns match benchmark."""
        engine = RiskEngine(normal_returns, benchmark=normal_returns)
        result = engine.run_all()
        assert result.tracking_error == pytest.approx(0.0, abs=1e-10)

    def test_sortino_finite(self, normal_returns: pd.Series) -> None:
        """Sortino ratio should be finite for normal returns."""
        engine = RiskEngine(normal_returns)
        result = engine.run_all()
        assert np.isfinite(result.sortino_ratio)

    def test_calmar_finite(self, normal_returns: pd.Series) -> None:
        """Calmar ratio should be finite for normal returns."""
        engine = RiskEngine(normal_returns)
        result = engine.run_all()
        assert np.isfinite(result.calmar_ratio)

    def test_single_return(self) -> None:
        """A single return should not crash."""
        engine = RiskEngine(pd.Series([0.01]))
        result = engine.run_all()
        assert isinstance(result, RiskResult)

    def test_all_positive_returns(self, normal_returns: pd.Series) -> None:
        """All positive returns should produce a positive Sortino ratio."""
        positive = normal_returns - normal_returns.min() + 0.001
        engine = RiskEngine(positive)
        result = engine.run_all()
        assert result.sortino_ratio > 0
