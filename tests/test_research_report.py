"""Test suite for the research.research_report module."""

import os
import sys
from typing import Any

import numpy as np
import pandas as pd
import pytest

SRC_DIR = os.path.join(os.path.dirname(__file__), "..", "src")
sys.path.insert(0, os.path.abspath(SRC_DIR))

from math_engine.statistical_engine import StatisticalResult
from research.research_report import ResearchReportGenerator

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
            self.summary = {
                "col1": {
                    "mean": 0.001,
                    "std": 0.02,
                    "min": -0.05,
                    "max": 0.05,
                }
            }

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


@pytest.fixture
def mock_signals() -> list:
    """A list of mock research signals."""

    class MockSignal:
        def __init__(self, name, direction, strength, confidence, explanation):
            self.name = name
            self.direction = direction
            self.strength = strength
            self.confidence = confidence
            self.explanation = explanation
            self.contributing_metrics = {}

    return [
        MockSignal("volatility_regime", "positive", 0.5, 0.8, "Test signal 1"),
        MockSignal("risk_level", "negative", 0.3, 0.85, "Test signal 2"),
    ]


@pytest.fixture
def mock_recommendations() -> list:
    """A list of mock recommendations."""

    class MockRecommendation:
        def __init__(self, category, text, priority):
            self.category = category
            self.text = text
            self.priority = priority
            self.contributing_metrics = {}

    return [
        MockRecommendation("liquidity", "Liquidity is high.", 2),
        MockRecommendation("execution", "Execution costs are low.", 2),
    ]


# ---------------------------------------------------------------------------
# ResearchReportGenerator
# ---------------------------------------------------------------------------


class TestResearchReportGenerator:
    """Tests for the ResearchReportGenerator class."""

    def test_init_defaults(self) -> None:
        """Default initialization should set all attributes."""
        generator = ResearchReportGenerator()
        assert generator.df is None
        assert generator.statistical_result is None
        assert generator.probability_result is None
        assert generator.risk_result is None
        assert generator.score is None
        assert generator.signals == []
        assert generator.recommendations == []
        assert generator.dataset_metadata is None
        assert generator.title == "QuantLab Research Report"

    def test_init_with_all_params(
        self,
        sample_df: pd.DataFrame,
        mock_stat_result: Any,
        mock_prob_result: Any,
        mock_risk_result: Any,
        mock_score: Any,
        mock_signals: list,
        mock_recommendations: list,
    ) -> None:
        """Initialization with all parameters should set them correctly."""
        generator = ResearchReportGenerator(
            df=sample_df,
            statistical_result=mock_stat_result,
            probability_result=mock_prob_result,
            risk_result=mock_risk_result,
            score=mock_score,
            signals=mock_signals,
            recommendations=mock_recommendations,
            dataset_metadata={"rows": 100},
            title="Custom Report",
        )
        assert generator.df is not None
        assert generator.statistical_result is not None
        assert generator.probability_result is not None
        assert generator.risk_result is not None
        assert generator.score is not None
        assert len(generator.signals) == 2
        assert len(generator.recommendations) == 2
        assert generator.dataset_metadata == {"rows": 100}
        assert generator.title == "Custom Report"

    def test_generate_returns_html(
        self,
        sample_df: pd.DataFrame,
        mock_stat_result: Any,
        mock_prob_result: Any,
        mock_risk_result: Any,
        mock_score: Any,
        mock_signals: list,
        mock_recommendations: list,
    ) -> None:
        """generate should return an HTML string."""
        generator = ResearchReportGenerator(
            df=sample_df,
            statistical_result=mock_stat_result,
            probability_result=mock_prob_result,
            risk_result=mock_risk_result,
            score=mock_score,
            signals=mock_signals,
            recommendations=mock_recommendations,
        )
        html = generator.generate()
        assert isinstance(html, str)
        assert "<!DOCTYPE html>" in html
        assert "</html>" in html

    def test_generate_handles_dataframe_summary(
        self,
        sample_df: pd.DataFrame,
        mock_prob_result: Any,
        mock_risk_result: Any,
        mock_score: Any,
        mock_signals: list,
        mock_recommendations: list,
    ) -> None:
        """generate should tolerate DataFrame-backed statistical summaries."""
        stat_result = StatisticalResult(
            summary=pd.DataFrame({"col1": [0.001, 0.002]}, index=["mean", "std"]),
            skewness={"col1": 0.5},
            kurtosis={"col1": 2.0},
            entropy={"col1": 3.5},
            autocorrelation={"col1": 0.1},
            correlation_matrix=pd.DataFrame({"col1": [1.0]}, index=["col1"]),
            covariance_matrix=pd.DataFrame({"col1": [0.001]}, index=["col1"]),
        )
        generator = ResearchReportGenerator(
            df=sample_df,
            statistical_result=stat_result,
            probability_result=mock_prob_result,
            risk_result=mock_risk_result,
            score=mock_score,
            signals=mock_signals,
            recommendations=mock_recommendations,
        )
        html = generator.generate()
        assert isinstance(html, str)
        assert "Statistical Analysis" in html

    def test_generate_has_title(
        self,
        sample_df: pd.DataFrame,
        mock_stat_result: Any,
        mock_prob_result: Any,
        mock_risk_result: Any,
        mock_score: Any,
        mock_signals: list,
        mock_recommendations: list,
    ) -> None:
        """Generated HTML should contain the report title."""
        generator = ResearchReportGenerator(
            df=sample_df,
            statistical_result=mock_stat_result,
            probability_result=mock_prob_result,
            risk_result=mock_risk_result,
            score=mock_score,
            signals=mock_signals,
            recommendations=mock_recommendations,
            title="My Custom Report",
        )
        html = generator.generate()
        assert "My Custom Report" in html

    def test_generate_has_all_sections(
        self,
        sample_df: pd.DataFrame,
        mock_stat_result: Any,
        mock_prob_result: Any,
        mock_risk_result: Any,
        mock_score: Any,
        mock_signals: list,
        mock_recommendations: list,
    ) -> None:
        """Generated HTML should contain all section headers."""
        generator = ResearchReportGenerator(
            df=sample_df,
            statistical_result=mock_stat_result,
            probability_result=mock_prob_result,
            risk_result=mock_risk_result,
            score=mock_score,
            signals=mock_signals,
            recommendations=mock_recommendations,
        )
        html = generator.generate()
        assert "Executive Summary" in html
        assert "Dataset Metadata" in html
        assert "Statistical Analysis" in html
        assert "Risk Analysis" in html
        assert "Probability Analysis" in html
        assert "Market Microstructure Analysis" in html
        assert "Research Signals" in html
        assert "QuantLab Score" in html
        assert "Recommendations" in html
        assert "Charts" in html

    def test_generate_has_css(
        self,
        sample_df: pd.DataFrame,
        mock_stat_result: Any,
        mock_prob_result: Any,
        mock_risk_result: Any,
        mock_score: Any,
        mock_signals: list,
        mock_recommendations: list,
    ) -> None:
        """Generated HTML should link to an external stylesheet."""
        generator = ResearchReportGenerator(
            df=sample_df,
            statistical_result=mock_stat_result,
            probability_result=mock_prob_result,
            risk_result=mock_risk_result,
            score=mock_score,
            signals=mock_signals,
            recommendations=mock_recommendations,
        )
        html = generator.generate()
        assert '<link rel="stylesheet" href="report.css">' in html
        assert "<style>" not in html

    def test_generate_has_timestamp(
        self,
        sample_df: pd.DataFrame,
        mock_stat_result: Any,
        mock_prob_result: Any,
        mock_risk_result: Any,
        mock_score: Any,
        mock_signals: list,
        mock_recommendations: list,
    ) -> None:
        """Generated HTML should contain a timestamp."""
        generator = ResearchReportGenerator(
            df=sample_df,
            statistical_result=mock_stat_result,
            probability_result=mock_prob_result,
            risk_result=mock_risk_result,
            score=mock_score,
            signals=mock_signals,
            recommendations=mock_recommendations,
        )
        html = generator.generate()
        assert "Generated on" in html

    def test_generate_with_no_data(self) -> None:
        """generate with no data should still produce valid HTML."""
        generator = ResearchReportGenerator()
        html = generator.generate()
        assert "<!DOCTYPE html>" in html
        assert "</html>" in html

    def test_generate_with_dataset_metadata(self, sample_df: pd.DataFrame) -> None:
        """generate should include dataset metadata."""
        generator = ResearchReportGenerator(
            df=sample_df,
            dataset_metadata={"asset": "BTC", "timeframe": "1min"},
        )
        html = generator.generate()
        assert "BTC" in html
        assert "1min" in html

    def test_generate_dataset_metadata_renders_as_html_table_rows(
        self, sample_df: pd.DataFrame
    ) -> None:
        """Dataset metadata should render as real HTML table rows, not Python list text."""
        generator = ResearchReportGenerator(
            df=sample_df,
            dataset_metadata={
                "dataset_name": "sample",
                "rows": 300,
                "columns": 6,
                "engines": ["Statistics", "Risk", "Probability"],
            },
        )
        html = generator.generate()
        assert "<tr><td>dataset_name</td><td>sample</td></tr>" in html
        assert "<tr><td>rows</td><td>300</td></tr>" in html
        assert "<tr><td>engines</td><td>Statistics, Risk, Probability</td></tr>" in html
        assert "['Statistics'" not in html

    def test_save_to_file(
        self,
        sample_df: pd.DataFrame,
        mock_stat_result: Any,
        mock_prob_result: Any,
        mock_risk_result: Any,
        mock_score: Any,
        mock_signals: list,
        mock_recommendations: list,
        tmp_path: Any,
    ) -> None:
        """save should write the HTML report to a file."""
        generator = ResearchReportGenerator(
            df=sample_df,
            statistical_result=mock_stat_result,
            probability_result=mock_prob_result,
            risk_result=mock_risk_result,
            score=mock_score,
            signals=mock_signals,
            recommendations=mock_recommendations,
        )
        filepath = str(tmp_path / "test_report.html")
        result_path = generator.save(filepath)
        assert result_path == filepath
        assert os.path.exists(filepath)
        with open(filepath) as f:
            content = f.read()
        assert "<!DOCTYPE html>" in content

    def test_df_to_html_table_empty(self) -> None:
        """_df_to_html_table should handle empty DataFrames."""
        html = ResearchReportGenerator._df_to_html_table(pd.DataFrame())
        assert "No data available" in html

    def test_df_to_html_table_with_data(self) -> None:
        """_df_to_html_table should produce an HTML table."""
        df = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
        html = ResearchReportGenerator._df_to_html_table(df)
        assert "<table" in html
        assert "1" in html

    def test_df_to_html_table_truncates(
        self,
    ) -> None:
        """_df_to_html_table should truncate long DataFrames."""
        df = pd.DataFrame({"a": range(50)})
        html = ResearchReportGenerator._df_to_html_table(df, max_rows=10)
        assert "Showing 10 of 50 rows" in html

    def test_generate_has_external_css_and_missing_alt_text(
        self,
        sample_df: pd.DataFrame,
        mock_stat_result: Any,
        mock_prob_result: Any,
        mock_risk_result: Any,
        mock_score: Any,
        mock_signals: list,
        mock_recommendations: list,
    ) -> None:
        """Generated HTML should use an external stylesheet and include alt text for chart images."""
        generator = ResearchReportGenerator(
            df=sample_df,
            statistical_result=mock_stat_result,
            probability_result=mock_prob_result,
            risk_result=mock_risk_result,
            score=mock_score,
            signals=mock_signals,
            recommendations=mock_recommendations,
        )
        html = generator.generate()
        assert "<style>" not in html
        assert 'rel="stylesheet"' in html
        assert "report.css" in html
        assert "alt=" in html

    def test_save_creates_external_css_file(
        self,
        sample_df: pd.DataFrame,
        mock_stat_result: Any,
        mock_prob_result: Any,
        mock_risk_result: Any,
        mock_score: Any,
        mock_signals: list,
        mock_recommendations: list,
        tmp_path: Any,
    ) -> None:
        """Saving a report should also write a sibling CSS file for the external stylesheet."""
        generator = ResearchReportGenerator(
            df=sample_df,
            statistical_result=mock_stat_result,
            probability_result=mock_prob_result,
            risk_result=mock_risk_result,
            score=mock_score,
            signals=mock_signals,
            recommendations=mock_recommendations,
        )
        filepath = str(tmp_path / "test_report.html")
        result_path = generator.save(filepath)
        css_path = tmp_path / "report.css"
        assert result_path == filepath
        assert css_path.exists()
        css_text = css_path.read_text(encoding="utf-8")
        assert ".container" in css_text
        assert "body" in css_text
