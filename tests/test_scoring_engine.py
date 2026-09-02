"""Test suite for the research.scoring_engine module."""

import os
import sys
from typing import Any

import numpy as np
import pandas as pd
import pytest

SRC_DIR = os.path.join(os.path.dirname(__file__), "..", "src")
sys.path.insert(0, os.path.abspath(SRC_DIR))

from research.scoring_engine import QuantLabScore, ScoringEngine

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def sample_df() -> pd.DataFrame:
    """A sample DataFrame with microstructure metrics."""
    np.random.seed(42)
    n = 100
    return pd.DataFrame(
        {
            "liquidity_score": np.random.uniform(40, 80, n),
            "spread": np.random.uniform(0.1, 2.0, n),
            "order_book_imbalance": np.random.uniform(-0.05, 0.05, n),
            "net_order_flow": np.random.normal(0, 100, n),
            "buy_sell_ratio": np.random.uniform(0.8, 1.2, n),
            "rolling_volatility": np.random.uniform(0.001, 0.02, n),
        }
    )


@pytest.fixture
def mock_stat_result() -> Any:
    """A mock statistical result object."""

    class MockStatResult:
        def __init__(self):
            self.skewness = {"col1": 0.5}
            self.kurtosis = {"col1": 2.0}
            self.entropy = {"col1": 3.5}
            self.autocorrelation = {"col1": 0.1}
            self.correlation_matrix = pd.DataFrame({"col1": [1.0]}, index=["col1"])
            self.covariance_matrix = pd.DataFrame({"col1": [0.001]}, index=["col1"])
            self.executed_engines = ["Statistics"]
            self.skipped_engines = ["Liquidity"]
            self.notes = []

    return MockStatResult()


@pytest.fixture
def mock_risk_result() -> Any:
    """A mock risk result object."""

    class MockRiskResult:
        def __init__(self):
            self.max_drawdown = -0.05
            self.sortino_ratio = 1.5
            self.calmar_ratio = 2.0
            self.beta = 1.2
            self.historical_volatility = 0.15
            self.tracking_error = 0.05
            self.drawdown_series = pd.Series(np.random.uniform(-0.05, 0, 100))
            self.notes = []

    return MockRiskResult()


# ---------------------------------------------------------------------------
# QuantLabScore
# ---------------------------------------------------------------------------


class TestQuantLabScore:
    """Tests for the QuantLabScore dataclass."""

    def test_default_values(self) -> None:
        """Default values should be set correctly."""
        score = QuantLabScore()
        assert score.liquidity_score == 0.0
        assert score.volatility_score == 0.0
        assert score.risk_score == 0.0
        assert score.market_quality_score == 0.0
        assert score.execution_quality_score == 0.0
        assert score.statistical_stability_score == 0.0
        assert score.overall_score == 0.0
        assert score.notes == []

    def test_to_dict(self) -> None:
        """to_dict should return all expected keys."""
        score = QuantLabScore(
            liquidity_score=75.0,
            volatility_score=60.0,
            risk_score=70.0,
            market_quality_score=65.0,
            execution_quality_score=80.0,
            statistical_stability_score=70.0,
            overall_score=71.0,
        )
        d = score.to_dict()
        assert d["liquidity_score"] == 75.0
        assert d["volatility_score"] == 60.0
        assert d["risk_score"] == 70.0
        assert d["market_quality_score"] == 65.0
        assert d["execution_quality_score"] == 80.0
        assert d["statistical_stability_score"] == 70.0
        assert d["overall_score"] == 71.0


# ---------------------------------------------------------------------------
# ScoringEngine
# ---------------------------------------------------------------------------


class TestScoringEngine:
    """Tests for the ScoringEngine class."""

    def test_run_all_returns_quantlab_score(
        self,
        sample_df: pd.DataFrame,
        mock_stat_result: Any,
        mock_risk_result: Any,
    ) -> None:
        """run_all should return a QuantLabScore."""
        engine = ScoringEngine(
            df=sample_df,
            statistical_result=mock_stat_result,
            risk_result=mock_risk_result,
        )
        score = engine.run_all()
        assert isinstance(score, QuantLabScore)

    def test_scores_in_range(
        self,
        sample_df: pd.DataFrame,
        mock_stat_result: Any,
        mock_risk_result: Any,
    ) -> None:
        """All scores should be in [0, 100]."""
        engine = ScoringEngine(
            df=sample_df,
            statistical_result=mock_stat_result,
            risk_result=mock_risk_result,
        )
        score = engine.run_all()
        assert 0 <= score.liquidity_score <= 100
        assert 0 <= score.volatility_score <= 100
        assert 0 <= score.risk_score <= 100
        assert 0 <= score.market_quality_score <= 100
        assert 0 <= score.execution_quality_score <= 100
        assert 0 <= score.statistical_stability_score <= 100
        assert 0 <= score.overall_score <= 100

    def test_liquidity_score_from_df(self, sample_df: pd.DataFrame) -> None:
        """Liquidity score should be based on the liquidity_score column."""
        engine = ScoringEngine(df=sample_df)
        score = engine.run_all()
        expected = float(np.clip(sample_df["liquidity_score"].mean(), 0, 100))
        assert score.liquidity_score == pytest.approx(expected)

    def test_overall_score_is_weighted_average(
        self,
        sample_df: pd.DataFrame,
        mock_stat_result: Any,
        mock_risk_result: Any,
    ) -> None:
        """Overall score should be a weighted average of dimension scores."""
        engine = ScoringEngine(
            df=sample_df,
            statistical_result=mock_stat_result,
            risk_result=mock_risk_result,
        )
        score = engine.run_all()
        expected = (
            score.liquidity_score * 0.15
            + score.volatility_score * 0.15
            + score.risk_score * 0.20
            + score.market_quality_score * 0.15
            + score.execution_quality_score * 0.15
            + score.statistical_stability_score * 0.20
        )
        assert score.overall_score == pytest.approx(expected)

    def test_summary_returns_dict(
        self,
        sample_df: pd.DataFrame,
        mock_stat_result: Any,
        mock_risk_result: Any,
    ) -> None:
        """summary should return a dictionary."""
        engine = ScoringEngine(
            df=sample_df,
            statistical_result=mock_stat_result,
            risk_result=mock_risk_result,
        )
        engine.run_all()
        s = engine.summary()
        assert isinstance(s, dict)
        assert "Liquidity" in s
        assert "Volatility" in s
        assert "Risk" in s
        assert "Market Quality" in s
        assert "Execution Quality" in s
        assert "Statistical Stability" in s
        assert "Overall Score" in s

    def test_summary_auto_runs(
        self,
        sample_df: pd.DataFrame,
        mock_stat_result: Any,
        mock_risk_result: Any,
    ) -> None:
        """summary should auto-run if run_all hasn't been called."""
        engine = ScoringEngine(
            df=sample_df,
            statistical_result=mock_stat_result,
            risk_result=mock_risk_result,
        )
        s = engine.summary()
        assert "Overall Score" in s

    def test_results_returns_quantlab_score(
        self,
        sample_df: pd.DataFrame,
        mock_stat_result: Any,
        mock_risk_result: Any,
    ) -> None:
        """results should return a QuantLabScore."""
        engine = ScoringEngine(
            df=sample_df,
            statistical_result=mock_stat_result,
            risk_result=mock_risk_result,
        )
        engine.run_all()
        r = engine.results()
        assert isinstance(r, QuantLabScore)

    def test_results_auto_runs(
        self,
        sample_df: pd.DataFrame,
        mock_stat_result: Any,
        mock_risk_result: Any,
    ) -> None:
        """results should auto-run if run_all hasn't been called."""
        engine = ScoringEngine(
            df=sample_df,
            statistical_result=mock_stat_result,
            risk_result=mock_risk_result,
        )
        r = engine.results()
        assert isinstance(r, QuantLabScore)


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    """Tests for edge cases."""

    def test_no_data(self) -> None:
        """An engine with no data should return default scores."""
        engine = ScoringEngine()
        score = engine.run_all()
        assert isinstance(score, QuantLabScore)
        # All dimensions default to 50.0 when no data is available
        assert score.overall_score == 50.0

    def test_no_risk_result(self, sample_df: pd.DataFrame) -> None:
        """Without a risk result, risk score should be 50."""
        engine = ScoringEngine(df=sample_df)
        score = engine.run_all()
        assert score.risk_score == 50.0

    def test_no_stat_result(self, sample_df: pd.DataFrame) -> None:
        """Without a stat result, stability score should be 50."""
        engine = ScoringEngine(df=sample_df)
        score = engine.run_all()
        assert score.statistical_stability_score == 50.0

    def test_empty_dataframe(self) -> None:
        """An empty DataFrame should not crash."""
        engine = ScoringEngine(df=pd.DataFrame())
        score = engine.run_all()
        assert isinstance(score, QuantLabScore)
