"""Test suite for the research.signal_engine module."""

import os
import sys
from typing import Any

import numpy as np
import pandas as pd
import pytest

SRC_DIR = os.path.join(os.path.dirname(__file__), "..", "src")
sys.path.insert(0, os.path.abspath(SRC_DIR))

from research.signal_engine import ResearchSignal, SignalEngine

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
        }
    )


@pytest.fixture
def mock_stat_result() -> Any:
    """A mock statistical result object."""

    class MockStatResult:
        def __init__(self):
            self.rolling_variance = pd.DataFrame({"col1": np.random.uniform(0.0001, 0.001, 100)})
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
# ResearchSignal
# ---------------------------------------------------------------------------


class TestResearchSignal:
    """Tests for the ResearchSignal dataclass."""

    def test_default_values(self) -> None:
        """Default values should be set correctly."""
        signal = ResearchSignal()
        assert signal.name == ""
        assert signal.direction == "neutral"
        assert signal.strength == 0.0
        assert signal.confidence == 0.0

    def test_to_dict(self) -> None:
        """to_dict should return all expected keys."""
        signal = ResearchSignal(
            name="test",
            direction="positive",
            strength=0.5,
            confidence=0.8,
            explanation="Test signal",
            contributing_metrics={"metric": 1.0},
        )
        d = signal.to_dict()
        assert d["name"] == "test"
        assert d["direction"] == "positive"
        assert d["strength"] == 0.5
        assert d["confidence"] == 0.8
        assert d["explanation"] == "Test signal"
        assert d["contributing_metrics"] == {"metric": 1.0}


# ---------------------------------------------------------------------------
# SignalEngine
# ---------------------------------------------------------------------------


class TestSignalEngine:
    """Tests for the SignalEngine class."""

    def test_run_all_returns_list(
        self,
        sample_df: pd.DataFrame,
        mock_stat_result: Any,
        mock_prob_result: Any,
        mock_risk_result: Any,
    ) -> None:
        """run_all should return a list of ResearchSignal objects."""
        engine = SignalEngine(
            df=sample_df,
            statistical_result=mock_stat_result,
            probability_result=mock_prob_result,
            risk_result=mock_risk_result,
        )
        signals = engine.run_all()
        assert isinstance(signals, list)
        assert all(isinstance(s, ResearchSignal) for s in signals)

    def test_run_all_generates_signals(
        self,
        sample_df: pd.DataFrame,
        mock_stat_result: Any,
        mock_prob_result: Any,
        mock_risk_result: Any,
    ) -> None:
        """run_all should generate 6 signals."""
        engine = SignalEngine(
            df=sample_df,
            statistical_result=mock_stat_result,
            probability_result=mock_prob_result,
            risk_result=mock_risk_result,
        )
        signals = engine.run_all()
        assert len(signals) == 6

    def test_signal_names(
        self,
        sample_df: pd.DataFrame,
        mock_stat_result: Any,
        mock_prob_result: Any,
        mock_risk_result: Any,
    ) -> None:
        """Signals should have expected names."""
        engine = SignalEngine(
            df=sample_df,
            statistical_result=mock_stat_result,
            probability_result=mock_prob_result,
            risk_result=mock_risk_result,
        )
        signals = engine.run_all()
        names = [s.name for s in signals]
        assert "volatility_regime" in names
        assert "risk_level" in names
        assert "tail_risk" in names
        assert "market_microstructure" in names
        assert "distribution_shape" in names
        assert "autocorrelation" in names

    def test_signal_directions_valid(
        self,
        sample_df: pd.DataFrame,
        mock_stat_result: Any,
        mock_prob_result: Any,
        mock_risk_result: Any,
    ) -> None:
        """All signal directions should be valid."""
        engine = SignalEngine(
            df=sample_df,
            statistical_result=mock_stat_result,
            probability_result=mock_prob_result,
            risk_result=mock_risk_result,
        )
        signals = engine.run_all()
        for s in signals:
            assert s.direction in ("positive", "negative", "neutral")

    def test_signal_strength_in_range(
        self,
        sample_df: pd.DataFrame,
        mock_stat_result: Any,
        mock_prob_result: Any,
        mock_risk_result: Any,
    ) -> None:
        """Signal strength should be in [0, 1]."""
        engine = SignalEngine(
            df=sample_df,
            statistical_result=mock_stat_result,
            probability_result=mock_prob_result,
            risk_result=mock_risk_result,
        )
        signals = engine.run_all()
        for s in signals:
            assert 0.0 <= s.strength <= 1.0

    def test_signal_confidence_in_range(
        self,
        sample_df: pd.DataFrame,
        mock_stat_result: Any,
        mock_prob_result: Any,
        mock_risk_result: Any,
    ) -> None:
        """Signal confidence should be in [0, 1]."""
        engine = SignalEngine(
            df=sample_df,
            statistical_result=mock_stat_result,
            probability_result=mock_prob_result,
            risk_result=mock_risk_result,
        )
        signals = engine.run_all()
        for s in signals:
            assert 0.0 <= s.confidence <= 1.0

    def test_summary_returns_dict(
        self,
        sample_df: pd.DataFrame,
        mock_stat_result: Any,
        mock_prob_result: Any,
        mock_risk_result: Any,
    ) -> None:
        """summary should return a dictionary."""
        engine = SignalEngine(
            df=sample_df,
            statistical_result=mock_stat_result,
            probability_result=mock_prob_result,
            risk_result=mock_risk_result,
        )
        engine.run_all()
        s = engine.summary()
        assert isinstance(s, dict)
        assert "count" in s
        assert "signals" in s

    def test_summary_auto_runs(
        self,
        sample_df: pd.DataFrame,
        mock_stat_result: Any,
        mock_prob_result: Any,
        mock_risk_result: Any,
    ) -> None:
        """summary should auto-run if run_all hasn't been called."""
        engine = SignalEngine(
            df=sample_df,
            statistical_result=mock_stat_result,
            probability_result=mock_prob_result,
            risk_result=mock_risk_result,
        )
        s = engine.summary()
        assert "count" in s

    def test_results_returns_list(
        self,
        sample_df: pd.DataFrame,
        mock_stat_result: Any,
        mock_prob_result: Any,
        mock_risk_result: Any,
    ) -> None:
        """results should return a list of ResearchSignal objects."""
        engine = SignalEngine(
            df=sample_df,
            statistical_result=mock_stat_result,
            probability_result=mock_prob_result,
            risk_result=mock_risk_result,
        )
        engine.run_all()
        r = engine.results()
        assert isinstance(r, list)
        assert all(isinstance(s, ResearchSignal) for s in r)

    def test_results_auto_runs(
        self,
        sample_df: pd.DataFrame,
        mock_stat_result: Any,
        mock_prob_result: Any,
        mock_risk_result: Any,
    ) -> None:
        """results should auto-run if run_all hasn't been called."""
        engine = SignalEngine(
            df=sample_df,
            statistical_result=mock_stat_result,
            probability_result=mock_prob_result,
            risk_result=mock_risk_result,
        )
        r = engine.results()
        assert len(r) > 0


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    """Tests for edge cases."""

    def test_no_results(self) -> None:
        """An engine with no results should still produce signals."""
        engine = SignalEngine()
        signals = engine.run_all()
        assert len(signals) == 6
        for s in signals:
            assert s.direction == "neutral"
            assert s.confidence == 0.0

    def test_empty_dataframe(self) -> None:
        """An empty DataFrame should not crash."""
        engine = SignalEngine(df=pd.DataFrame())
        signals = engine.run_all()
        assert len(signals) == 6

    def test_market_microstructure_signal(self, sample_df: pd.DataFrame) -> None:
        """Market microstructure signal should use df columns."""
        engine = SignalEngine(df=sample_df)
        signals = engine.run_all()
        mm_signal = next(s for s in signals if s.name == "market_microstructure")
        assert "avg_liquidity_score" in mm_signal.contributing_metrics
