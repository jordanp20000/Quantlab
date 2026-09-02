"""Test suite for the research.recommendation_engine module."""

import os
import sys
from typing import Any

import numpy as np
import pandas as pd
import pytest

SRC_DIR = os.path.join(os.path.dirname(__file__), "..", "src")
sys.path.insert(0, os.path.abspath(SRC_DIR))

from research.recommendation_engine import Recommendation, RecommendationEngine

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
def mock_prob_result() -> Any:
    """A mock probability result object."""

    class MockProbResult:
        def __init__(self):
            self.var = -0.03
            self.cvar = -0.05
            self.kde = None
            self.bootstrap_means = np.random.normal(0.001, 0.005, 1000)
            self.ci_lower = 0.0005
            self.ci_upper = 0.0015
            self.confidence_level = 0.95
            self.notes = []

    return MockProbResult()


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


@pytest.fixture
def mock_score() -> Any:
    """A mock QuantLabScore object."""

    class MockScore:
        def __init__(self):
            self.liquidity_score = 75.0
            self.volatility_score = 60.0
            self.risk_score = 70.0
            self.market_quality_score = 65.0
            self.execution_quality_score = 80.0
            self.statistical_stability_score = 70.0
            self.overall_score = 71.0
            self.notes = []

    return MockScore()


# ---------------------------------------------------------------------------
# Recommendation
# ---------------------------------------------------------------------------


class TestRecommendation:
    """Tests for the Recommendation dataclass."""

    def test_default_values(self) -> None:
        """Default values should be set correctly."""
        rec = Recommendation()
        assert rec.category == ""
        assert rec.text == ""
        assert rec.priority == 3
        assert rec.contributing_metrics == {}

    def test_to_dict(self) -> None:
        """to_dict should return all expected keys."""
        rec = Recommendation(
            category="liquidity",
            text="Liquidity is high.",
            priority=2,
            contributing_metrics={"score": 75.0},
        )
        d = rec.to_dict()
        assert d["category"] == "liquidity"
        assert d["text"] == "Liquidity is high."
        assert d["priority"] == 2
        assert d["contributing_metrics"] == {"score": 75.0}


# ---------------------------------------------------------------------------
# RecommendationEngine
# ---------------------------------------------------------------------------


class TestRecommendationEngine:
    """Tests for the RecommendationEngine class."""

    def test_run_all_returns_list(
        self,
        sample_df: pd.DataFrame,
        mock_stat_result: Any,
        mock_prob_result: Any,
        mock_risk_result: Any,
        mock_score: Any,
    ) -> None:
        """run_all should return a list of Recommendation objects."""
        engine = RecommendationEngine(
            df=sample_df,
            statistical_result=mock_stat_result,
            probability_result=mock_prob_result,
            risk_result=mock_risk_result,
            score=mock_score,
        )
        recs = engine.run_all()
        assert isinstance(recs, list)
        assert all(isinstance(r, Recommendation) for r in recs)

    def test_run_all_generates_recommendations(
        self,
        sample_df: pd.DataFrame,
        mock_stat_result: Any,
        mock_prob_result: Any,
        mock_risk_result: Any,
        mock_score: Any,
    ) -> None:
        """run_all should generate multiple recommendations."""
        engine = RecommendationEngine(
            df=sample_df,
            statistical_result=mock_stat_result,
            probability_result=mock_prob_result,
            risk_result=mock_risk_result,
            score=mock_score,
        )
        recs = engine.run_all()
        assert len(recs) > 0

    def test_recommendations_sorted_by_priority(
        self,
        sample_df: pd.DataFrame,
        mock_stat_result: Any,
        mock_prob_result: Any,
        mock_risk_result: Any,
        mock_score: Any,
    ) -> None:
        """Recommendations should be sorted by priority (ascending)."""
        engine = RecommendationEngine(
            df=sample_df,
            statistical_result=mock_stat_result,
            probability_result=mock_prob_result,
            risk_result=mock_risk_result,
            score=mock_score,
        )
        recs = engine.run_all()
        priorities = [r.priority for r in recs]
        assert priorities == sorted(priorities)

    def test_recommendations_have_text(
        self,
        sample_df: pd.DataFrame,
        mock_stat_result: Any,
        mock_prob_result: Any,
        mock_risk_result: Any,
        mock_score: Any,
    ) -> None:
        """Each recommendation should have non-empty text."""
        engine = RecommendationEngine(
            df=sample_df,
            statistical_result=mock_stat_result,
            probability_result=mock_prob_result,
            risk_result=mock_risk_result,
            score=mock_score,
        )
        recs = engine.run_all()
        for rec in recs:
            assert len(rec.text) > 0

    def test_recommendations_have_categories(
        self,
        sample_df: pd.DataFrame,
        mock_stat_result: Any,
        mock_prob_result: Any,
        mock_risk_result: Any,
        mock_score: Any,
    ) -> None:
        """Each recommendation should have a category."""
        engine = RecommendationEngine(
            df=sample_df,
            statistical_result=mock_stat_result,
            probability_result=mock_prob_result,
            risk_result=mock_risk_result,
            score=mock_score,
        )
        recs = engine.run_all()
        for rec in recs:
            assert len(rec.category) > 0

    def test_summary_returns_dict(
        self,
        sample_df: pd.DataFrame,
        mock_stat_result: Any,
        mock_prob_result: Any,
        mock_risk_result: Any,
        mock_score: Any,
    ) -> None:
        """summary should return a dictionary."""
        engine = RecommendationEngine(
            df=sample_df,
            statistical_result=mock_stat_result,
            probability_result=mock_prob_result,
            risk_result=mock_risk_result,
            score=mock_score,
        )
        engine.run_all()
        s = engine.summary()
        assert isinstance(s, dict)
        assert "count" in s
        assert "recommendations" in s

    def test_summary_auto_runs(
        self,
        sample_df: pd.DataFrame,
        mock_stat_result: Any,
        mock_prob_result: Any,
        mock_risk_result: Any,
        mock_score: Any,
    ) -> None:
        """summary should auto-run if run_all hasn't been called."""
        engine = RecommendationEngine(
            df=sample_df,
            statistical_result=mock_stat_result,
            probability_result=mock_prob_result,
            risk_result=mock_risk_result,
            score=mock_score,
        )
        s = engine.summary()
        assert "count" in s

    def test_results_returns_list(
        self,
        sample_df: pd.DataFrame,
        mock_stat_result: Any,
        mock_prob_result: Any,
        mock_risk_result: Any,
        mock_score: Any,
    ) -> None:
        """results should return a list of Recommendation objects."""
        engine = RecommendationEngine(
            df=sample_df,
            statistical_result=mock_stat_result,
            probability_result=mock_prob_result,
            risk_result=mock_risk_result,
            score=mock_score,
        )
        engine.run_all()
        r = engine.results()
        assert isinstance(r, list)
        assert all(isinstance(rec, Recommendation) for rec in r)

    def test_results_auto_runs(
        self,
        sample_df: pd.DataFrame,
        mock_stat_result: Any,
        mock_prob_result: Any,
        mock_risk_result: Any,
        mock_score: Any,
    ) -> None:
        """results should auto-run if run_all hasn't been called."""
        engine = RecommendationEngine(
            df=sample_df,
            statistical_result=mock_stat_result,
            probability_result=mock_prob_result,
            risk_result=mock_risk_result,
            score=mock_score,
        )
        r = engine.results()
        assert len(r) > 0


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    """Tests for edge cases."""

    def test_no_data(self) -> None:
        """An engine with no data should return an empty list."""
        engine = RecommendationEngine()
        recs = engine.run_all()
        assert isinstance(recs, list)

    def test_no_buy_recommendations(self) -> None:
        """Recommendations should not contain buy/sell advice."""
        engine = RecommendationEngine()
        recs = engine.run_all()
        for rec in recs:
            text_lower = rec.text.lower()
            assert "buy" not in text_lower
            assert "sell" not in text_lower
            assert "purchase" not in text_lower
            assert "short" not in text_lower

    def test_high_liquidity_recommendation(self, sample_df: pd.DataFrame) -> None:
        """High liquidity should produce a positive recommendation."""
        df = sample_df.copy()
        df["liquidity_score"] = 80.0
        df["spread"] = 0.5
        engine = RecommendationEngine(df=df)
        recs = engine.run_all()
        liq_recs = [r for r in recs if r.category == "liquidity"]
        assert len(liq_recs) > 0
        assert "high" in liq_recs[0].text.lower()

    def test_low_liquidity_recommendation(self, sample_df: pd.DataFrame) -> None:
        """Low liquidity should produce a warning recommendation."""
        df = sample_df.copy()
        df["liquidity_score"] = 20.0
        df["spread"] = 8.0
        engine = RecommendationEngine(df=df)
        recs = engine.run_all()
        liq_recs = [r for r in recs if r.category == "liquidity"]
        assert len(liq_recs) > 0
        assert "low" in liq_recs[0].text.lower()
