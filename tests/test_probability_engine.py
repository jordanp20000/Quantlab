"""Test suite for the math_engine.probability_engine module.

These tests verify that :class:`ProbabilityEngine` correctly computes
VaR, CVaR, KDE, Bootstrap, and Confidence Intervals for known inputs,
handles edge cases gracefully, and that ``run_all()``, ``summary()``,
and ``results()`` work as expected.
"""

import os
import sys

import numpy as np
import pandas as pd
import pytest

# Ensure src is on the path (mirrors conftest.py behavior)
SRC_DIR = os.path.join(os.path.dirname(__file__), "..", "src")
sys.path.insert(0, os.path.abspath(SRC_DIR))

from math_engine.probability_engine import ProbabilityEngine, ProbabilityResult

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def normal_returns() -> pd.Series:
    """A series of normally distributed returns."""
    np.random.seed(42)
    return pd.Series(np.random.normal(0.001, 0.02, 1000))


@pytest.fixture
def skewed_returns() -> pd.Series:
    """A series of negatively skewed returns (more large losses)."""
    np.random.seed(42)
    # Mix of normal and extreme negative returns
    normal = np.random.normal(0.001, 0.02, 900)
    extreme = np.random.normal(-0.05, 0.03, 100)
    return pd.Series(np.concatenate([normal, extreme]))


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


# ---------------------------------------------------------------------------
# run_all
# ---------------------------------------------------------------------------


class TestRunAll:
    """Tests for the run_all method."""

    def test_returns_probability_result(self, normal_returns: pd.Series) -> None:
        """run_all should return a ProbabilityResult."""
        engine = ProbabilityEngine(normal_returns)
        result = engine.run_all()
        assert isinstance(result, ProbabilityResult)

    def test_var_is_negative(self, normal_returns: pd.Series) -> None:
        """VaR at 95% confidence should be negative (a loss)."""
        engine = ProbabilityEngine(normal_returns, confidence_level=0.95)
        result = engine.run_all()
        assert result.var < 0

    def test_var_matches_quantile(self, normal_returns: pd.Series) -> None:
        """VaR should match the (1 - confidence_level) quantile."""
        engine = ProbabilityEngine(normal_returns, confidence_level=0.95)
        result = engine.run_all()
        expected = normal_returns.quantile(0.05)
        assert result.var == pytest.approx(expected)

    def test_cvar_is_more_negative_than_var(self, normal_returns: pd.Series) -> None:
        """CVaR should be more negative than or equal to VaR."""
        engine = ProbabilityEngine(normal_returns, confidence_level=0.95)
        result = engine.run_all()
        assert result.cvar <= result.var

    def test_cvar_matches_tail_mean(self, normal_returns: pd.Series) -> None:
        """CVaR should match the mean of returns at or below VaR."""
        engine = ProbabilityEngine(normal_returns, confidence_level=0.95)
        result = engine.run_all()
        tail = normal_returns[normal_returns <= result.var]
        expected = tail.mean()
        assert result.cvar == pytest.approx(expected)

    def test_bootstrap_means_length(self, normal_returns: pd.Series) -> None:
        """Bootstrap means should have n_bootstrap elements."""
        engine = ProbabilityEngine(normal_returns, n_bootstrap=500)
        result = engine.run_all()
        assert len(result.bootstrap_means) == 500

    def test_ci_contains_mean(self, normal_returns: pd.Series) -> None:
        """The confidence interval should contain the sample mean."""
        engine = ProbabilityEngine(normal_returns, confidence_level=0.95)
        result = engine.run_all()
        sample_mean = normal_returns.mean()
        assert result.ci_lower <= sample_mean <= result.ci_upper

    def test_ci_lower_less_than_upper(self, normal_returns: pd.Series) -> None:
        """CI lower bound should be less than upper bound."""
        engine = ProbabilityEngine(normal_returns, confidence_level=0.95)
        result = engine.run_all()
        assert result.ci_lower < result.ci_upper

    def test_kde_is_not_none(self, normal_returns: pd.Series) -> None:
        """KDE should be fitted when scipy is available."""
        try:
            import scipy  # noqa: F401
        except ImportError:
            pytest.skip("scipy not available")
        engine = ProbabilityEngine(normal_returns)
        result = engine.run_all()
        assert result.kde is not None

    def test_confidence_level_stored(self, normal_returns: pd.Series) -> None:
        """The confidence level should be stored in the result."""
        engine = ProbabilityEngine(normal_returns, confidence_level=0.99)
        result = engine.run_all()
        assert result.confidence_level == 0.99

    def test_empty_returns_returns_note(self, empty_returns: pd.Series) -> None:
        """Empty returns should return a result with a note."""
        engine = ProbabilityEngine(empty_returns)
        result = engine.run_all()
        assert "No returns data available" in result.notes[0]

    def test_constant_returns_var(self, constant_returns: pd.Series) -> None:
        """Constant returns should have VaR equal to the constant value."""
        engine = ProbabilityEngine(constant_returns, confidence_level=0.95)
        result = engine.run_all()
        assert result.var == pytest.approx(0.001)

    def test_nan_returns_dropped(self, returns_with_nan: pd.Series) -> None:
        """NaN values should be dropped before analysis."""
        engine = ProbabilityEngine(returns_with_nan)
        engine.run_all()
        assert len(engine.returns) == 90  # 100 - 10 NaN


# ---------------------------------------------------------------------------
# summary
# ---------------------------------------------------------------------------


class TestSummary:
    """Tests for the summary method."""

    def test_summary_returns_dict(self, normal_returns: pd.Series) -> None:
        """summary() should return a dictionary."""
        engine = ProbabilityEngine(normal_returns)
        engine.run_all()
        s = engine.summary()
        assert isinstance(s, dict)

    def test_summary_has_all_keys(self, normal_returns: pd.Series) -> None:
        """summary() should have all expected keys."""
        engine = ProbabilityEngine(normal_returns)
        engine.run_all()
        s = engine.summary()
        expected_keys = {
            "VaR",
            "CVaR",
            "CI Lower",
            "CI Upper",
            "Confidence Level",
        }
        assert set(s.keys()) == expected_keys

    def test_summary_auto_runs(self, normal_returns: pd.Series) -> None:
        """summary() should auto-run if run_all() hasn't been called."""
        engine = ProbabilityEngine(normal_returns)
        s = engine.summary()
        assert "VaR" in s

    def test_summary_values_match_results(self, normal_returns: pd.Series) -> None:
        """summary() values should match the results object."""
        engine = ProbabilityEngine(normal_returns)
        result = engine.run_all()
        s = engine.summary()
        assert s["VaR"] == pytest.approx(result.var)
        assert s["CVaR"] == pytest.approx(result.cvar)
        assert s["CI Lower"] == pytest.approx(result.ci_lower)
        assert s["CI Upper"] == pytest.approx(result.ci_upper)


# ---------------------------------------------------------------------------
# results
# ---------------------------------------------------------------------------


class TestResults:
    """Tests for the results method."""

    def test_results_returns_probability_result(self, normal_returns: pd.Series) -> None:
        """results() should return a ProbabilityResult."""
        engine = ProbabilityEngine(normal_returns)
        r = engine.results()
        assert isinstance(r, ProbabilityResult)

    def test_results_auto_runs(self, normal_returns: pd.Series) -> None:
        """results() should auto-run if run_all() hasn't been called."""
        engine = ProbabilityEngine(normal_returns)
        r = engine.results()
        assert r.var < 0  # VaR should be negative

    def test_results_same_as_run_all(self, normal_returns: pd.Series) -> None:
        """results() should return the same result as run_all()."""
        engine = ProbabilityEngine(normal_returns)
        result1 = engine.run_all()
        result2 = engine.results()
        assert result1.var == pytest.approx(result2.var)
        assert result1.cvar == pytest.approx(result2.cvar)


# ---------------------------------------------------------------------------
# to_dict
# ---------------------------------------------------------------------------


class TestToDict:
    """Tests for the to_dict method."""

    def test_to_dict_returns_all_keys(self, normal_returns: pd.Series) -> None:
        """to_dict() should return all expected keys."""
        engine = ProbabilityEngine(normal_returns)
        result = engine.run_all()
        d = result.to_dict()
        expected_keys = {
            "var",
            "cvar",
            "ci_lower",
            "ci_upper",
            "confidence_level",
            "bootstrap_means",
            "notes",
        }
        assert set(d.keys()) == expected_keys

    def test_to_dict_is_json_serializable(self, normal_returns: pd.Series) -> None:
        """to_dict() output should be JSON-serializable."""
        import json

        engine = ProbabilityEngine(normal_returns)
        result = engine.run_all()
        d = result.to_dict()
        json.dumps(d)  # should not raise


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    """Tests for edge cases."""

    def test_high_confidence_var_more_negative(self, normal_returns: pd.Series) -> None:
        """Higher confidence level should give more negative VaR."""
        engine_95 = ProbabilityEngine(normal_returns, confidence_level=0.95)
        engine_99 = ProbabilityEngine(normal_returns, confidence_level=0.99)
        result_95 = engine_95.run_all()
        result_99 = engine_99.run_all()
        assert result_99.var < result_95.var

    def test_skewed_returns_cvar(self, skewed_returns: pd.Series) -> None:
        """Skewed returns should have a CVaR more negative than VaR."""
        engine = ProbabilityEngine(skewed_returns, confidence_level=0.95)
        result = engine.run_all()
        assert result.cvar < result.var

    def test_single_return(self) -> None:
        """A single return should not crash."""
        engine = ProbabilityEngine(pd.Series([0.01]))
        result = engine.run_all()
        assert isinstance(result, ProbabilityResult)

    def test_all_negative_returns(self) -> None:
        """All negative returns should produce negative VaR and CVaR."""
        returns = pd.Series(np.linspace(-0.05, -0.01, 100))
        engine = ProbabilityEngine(returns, confidence_level=0.95)
        result = engine.run_all()
        assert result.var < 0
        assert result.cvar < 0
