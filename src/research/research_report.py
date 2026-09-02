"""Research report generator for QuantLab.

This module provides the :class:`ResearchReportGenerator` class, which
generates professional HTML reports including:

    - Executive Summary
    - Dataset Metadata
    - Mathematical Summary
    - Statistical Analysis
    - Risk Analysis
    - Probability Analysis
    - Market Microstructure Analysis
    - Research Signals
    - QuantLab Score
    - Recommendations
    - Charts
    - Tables

Typical usage::

    from research.research_report import ResearchReportGenerator

    generator = ResearchReportGenerator(
        df=df_metrics,
        statistical_result=stat_result,
        probability_result=prob_result,
        risk_result=risk_result,
        score=quantlab_score,
        signals=signals,
        recommendations=recommendations,
    )
    html = generator.generate()
    with open("report.html", "w") as f:
        f.write(html)
"""

from __future__ import annotations

import base64
from datetime import datetime, timezone
import io
import logging
import math
from pathlib import Path
import re
from typing import Any

import pandas as pd

from math_engine.result import MathResult

logger = logging.getLogger(__name__)


class ResearchReportGenerator:
    """Generate professional HTML research reports.

    Parameters
    ----------
    df : pandas.DataFrame, optional
        The enriched DataFrame (output of
        :func:`metrics.calculate_all_metrics`).
    statistical_result : object, optional
        The result from :meth:`StatisticalEngine.run` or
        :meth:`StatisticalEngine.run_from_plan`.
    probability_result : object, optional
        The result from :meth:`ProbabilityEngine.run_all`.
    risk_result : object, optional
        The result from :meth:`RiskEngine.run_all`.
    score : object, optional
        The result from :meth:`ScoringEngine.run_all`.
    signals : list, optional
        A list of :class:`ResearchSignal` objects.
    recommendations : list, optional
        A list of :class:`Recommendation` objects.
    dataset_metadata : dict, optional
        Metadata about the dataset (e.g. from
        :class:`DatasetManager` or :class:`DataInspector`).
    time_series_result : object, optional
        The result from :meth:`TimeSeriesEngine.run`.
    math_engine_result : dict, optional
        The results from :meth:`MathEngine.run` — a mapping from
        analysis name to :class:`~math_engine.result.MathResult`.
    title : str, optional
        The title of the report, by default "QuantLab Research Report".

    Attributes
    ----------
    df : pandas.DataFrame or None
        The enriched DataFrame.
    statistical_result : object or None
        The statistical analysis result.
    probability_result : object or None
        The probability analysis result.
    risk_result : object or None
        The risk analysis result.
    score : object or None
        The QuantLab score result.
    signals : list
        The research signals.
    recommendations : list
        The recommendations.
    dataset_metadata : dict or None
        The dataset metadata.
    time_series_result : object or None
        The time-series analysis result.
    math_engine_result : dict or None
        The math engine results.
    title : str
        The report title.
    """

    def __init__(
        self,
        df: pd.DataFrame | None = None,
        statistical_result: Any = None,
        probability_result: Any = None,
        risk_result: Any = None,
        score: Any = None,
        signals: list[Any] | None = None,
        recommendations: list[Any] | None = None,
        dataset_metadata: dict[str, Any] | None = None,
        time_series_result: Any = None,
        math_engine_result: Any = None,
        backtest_result: Any = None,
        title: str = "QuantLab Research Report",
    ) -> None:
        self.df = df
        self.statistical_result = statistical_result
        self.probability_result = probability_result
        self.risk_result = risk_result
        self.score = score
        self.signals = signals or []
        self.recommendations = recommendations or []
        self.dataset_metadata = dataset_metadata
        self.time_series_result = time_series_result
        self.math_engine_result = math_engine_result
        self.backtest_result = backtest_result
        self.title = title

    # ------------------------------------------------------------------
    # HTML helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _style_css() -> str:
        """Return the CSS content used by the report stylesheet."""
        return """body {
    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    margin: 0;
    padding: 20px;
    background-color: #f5f5f5;
    color: #333;
    line-height: 1.6;
}
.container {
    max-width: 1000px;
    margin: 0 auto;
    background: white;
    padding: 30px;
    border-radius: 8px;
    box-shadow: 0 2px 4px rgba(0,0,0,0.1);
}
h1 {
    color: #1a5276;
    border-bottom: 3px solid #3498db;
    padding-bottom: 10px;
}
h2 {
    color: #2c3e50;
    border-bottom: 1px solid #ecf0f1;
    padding-bottom: 8px;
    margin-top: 30px;
}
h3 {
    color: #34495e;
    margin-top: 20px;
}
table {
    border-collapse: collapse;
    width: 100%;
    margin: 15px 0;
}
th, td {
    border: 1px solid #ddd;
    padding: 8px 12px;
    text-align: left;
}
th {
    background-color: #3498db;
    color: white;
}
tr:nth-child(even) {
    background-color: #f9f9f9;
}
.score-card {
    display: flex;
    flex-wrap: wrap;
    gap: 15px;
    margin: 20px 0;
}
.score-item {
    flex: 1;
    min-width: 150px;
    background: #ecf0f1;
    padding: 15px;
    border-radius: 6px;
    text-align: center;
}
.score-value {
    font-size: 28px;
    font-weight: bold;
    color: #2c3e50;
}
.score-label {
    font-size: 12px;
    color: #7f8c8d;
    text-transform: uppercase;
}
.signal-item {
    padding: 10px;
    margin: 8px 0;
    border-radius: 4px;
    border-left: 4px solid;
}
.signal-positive {
    background: #d4edda;
    border-color: #28a745;
}
.signal-negative {
    background: #f8d7da;
    border-color: #dc3545;
}
.signal-neutral {
    background: #e2e3e5;
    border-color: #6c757d;
}
.recommendation-item {
    padding: 12px;
    margin: 8px 0;
    border-radius: 4px;
    border-left: 4px solid;
}
.rec-priority-1 {
    background: #fff3cd;
    border-color: #ffc107;
}
.rec-priority-2 {
    background: #d1ecf1;
    border-color: #17a2b8;
}
.rec-priority-3 {
    background: #e2e3e5;
    border-color: #6c757d;
}
.chart-container {
    margin: 20px 0;
    text-align: center;
}
.chart-container img {
    max-width: 100%;
    border-radius: 4px;
}
.metadata-table td:first-child {
    font-weight: bold;
    width: 40%;
}
.footer {
    margin-top: 40px;
    padding-top: 15px;
    border-top: 1px solid #ecf0f1;
    color: #7f8c8d;
    font-size: 12px;
    text-align: center;
}
"""

    @staticmethod
    def _is_missing_report_value(value: Any) -> bool:
        """Return True when a value should be displayed as 'Not Available'."""
        if value is None:
            return True
        if isinstance(value, str):
            cleaned = value.strip()
            if not cleaned:
                return True
            return cleaned.lower() in {"nan", "none", "nat", "not available"}
        if isinstance(value, (list, tuple, set, dict)):
            return len(value) == 0
        try:
            return bool(pd.isna(value))
        except Exception:
            return False

    @classmethod
    def _format_report_value(cls, value: Any) -> Any:
        """Normalize report-facing values for safe, readable display."""
        if cls._is_missing_report_value(value):
            return "Not Available"

        if isinstance(value, (list, tuple, set)):
            cleaned = [cls._format_report_value(v) for v in value if not cls._is_missing_report_value(v)]
            return ", ".join(str(v) for v in cleaned) if cleaned else "Not Available"

        if isinstance(value, dict):
            cleaned_items = [
                f"{key}: {cls._format_report_value(val)}"
                for key, val in value.items()
                if not cls._is_missing_report_value(val)
            ]
            return ", ".join(cleaned_items) if cleaned_items else "Not Available"

        if isinstance(value, str):
            return value.strip() or "Not Available"

        if isinstance(value, float):
            if math.isnan(value) or math.isinf(value):
                return "Not Available"
            if abs(value) >= 1_000_000:
                return f"{value:.3e}"
            if abs(value) >= 100:
                return f"{value:.4f}"
            if abs(value) >= 1:
                return f"{value:.4f}"
            if abs(value) >= 0.01:
                return f"{value:.6f}"
            return f"{value:.8f}"

        if isinstance(value, int):
            return str(value)

        return str(value)

    @staticmethod
    def _flatten_columns(columns: Any) -> list[str]:
        """Flatten pandas column indexes and normalize headings for HTML tables."""
        flattened: list[str] = []
        for column in columns:
            if isinstance(column, tuple):
                parts = [str(part).strip() for part in column if str(part).strip()]
                flattened.append(" ".join(parts) if parts else "Column")
            else:
                text = str(column).strip()
                flattened.append(text if text else "Column")
        return flattened

    @classmethod
    def _df_to_html_table(cls, df: pd.DataFrame, max_rows: int = 20) -> str:
        """Convert a DataFrame to a cleaned HTML table."""
        if df.empty:
            return "<p><em>No data available.</em></p>"

        display_df = df.head(max_rows).copy()
        display_df.columns = cls._flatten_columns(display_df.columns)

        for col in display_df.columns:
            display_df[col] = display_df[col].map(cls._format_report_value)

        html = display_df.to_html(
            classes="data-table",
            border=0,
            escape=False,
            index=False,
        )
        html = re.sub(r'\s*style="[^"]*"', "", html)
        html = re.sub(r'(?i)\b(?:nan|none|nat)\b', "Not Available", html)
        html = html.replace("\n", "")
        if len(df) > max_rows:
            html += f"<p><em>Showing {max_rows} of {len(df)} rows.</em></p>"
        return html

    @staticmethod
    def _fig_to_base64(fig) -> str:
        """Convert a matplotlib figure to a base64-encoded PNG string.

        Parameters
        ----------
        fig : matplotlib.figure.Figure
            The figure to convert.

        Returns
        -------
        str
            A base64-encoded PNG string.
        """
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=100, bbox_inches="tight")
        buf.seek(0)
        img_str = base64.b64encode(buf.read()).decode("utf-8")
        buf.close()
        return img_str

    # ------------------------------------------------------------------
    # Section generators
    # ------------------------------------------------------------------

    def _section_executive_summary(self) -> str:
        """Generate a concise executive summary based on the actual computed results."""
        parts = ["<h2>Executive Summary</h2>"]
        summary_lines: list[str] = []

        if self.df is not None:
            summary_lines.append(
                f"Dataset size: {len(self.df)} rows × {len(self.df.columns)} columns.",  # noqa: RUF001
            )

        if self.dataset_metadata and isinstance(self.dataset_metadata, dict):
            dataset_type = self.dataset_metadata.get("dataset_type")
            if dataset_type:
                summary_lines.append(f"Dataset type: {dataset_type}.")

        if self.statistical_result is not None:
            summary = getattr(self.statistical_result, "summary", None)
            if isinstance(summary, pd.DataFrame) and not summary.empty:
                numeric_cols = [col for col in summary.columns if col not in {"count"}]
                if numeric_cols:
                    first_col = summary.index[0] if not summary.empty else None
                    if first_col is not None:
                        summary_lines.append(
                            f"Statistical observation: {first_col} has mean {summary.loc[first_col, 'mean'] if 'mean' in summary.columns else 'available'} and std {summary.loc[first_col, 'std'] if 'std' in summary.columns else 'available'}."
                        )

        if self.risk_result is not None:
            risk_bits = []
            if hasattr(self.risk_result, "max_drawdown"):
                risk_bits.append(f"max drawdown {self.risk_result.max_drawdown:.4f}")
            if hasattr(self.risk_result, "historical_volatility"):
                risk_bits.append(f"historical volatility {self.risk_result.historical_volatility:.4f}")
            if risk_bits:
                summary_lines.append(f"Risk observation: {', '.join(risk_bits)}.")

        if self.probability_result is not None:
            prob_bits = []
            if hasattr(self.probability_result, "var"):
                prob_bits.append(f"VaR {self.probability_result.var:.6f}")
            if hasattr(self.probability_result, "cvar"):
                prob_bits.append(f"CVaR {self.probability_result.cvar:.6f}")
            if prob_bits:
                summary_lines.append(f"Probability observation: {', '.join(prob_bits)}.")

        if self.signals:
            pos = sum(1 for s in self.signals if getattr(s, "direction", None) == "positive")
            neg = sum(1 for s in self.signals if getattr(s, "direction", None) == "negative")
            summary_lines.append(
                f"Signal overview: {pos} positive, {neg} negative, and {len(self.signals) - pos - neg} neutral signals."
            )

        if self.recommendations:
            summary_lines.append(
                f"Recommendation count: {len(self.recommendations)} actionable items were generated."
            )

        if not summary_lines:
            parts.append(
                "<p><em>Executive summary unavailable because no analysis results were generated for this dataset configuration.</em></p>"
            )
            return "\n".join(parts)

        parts.append("<p>" + " ".join(summary_lines) + "</p>")
        return "\n".join(parts)

    @classmethod
    def _format_metadata_value(cls, value: Any) -> Any:
        """Render metadata values in a human-readable, report-safe form."""
        formatted = cls._format_report_value(value)
        return formatted if formatted != "Not Available" else "Not Available"

    def _section_dataset_metadata(self) -> str:
        """Generate the dataset metadata section."""
        parts = ["<h2>Dataset Metadata</h2>"]

        if self.dataset_metadata:
            rows = []
            for key, value in self.dataset_metadata.items():
                if value is None:
                    continue
                if key == "confidence" and isinstance(value, (int, float)):
                    formatted_value = f"{float(value) * 100:.1f}%"
                else:
                    formatted_value = self._format_metadata_value(value)
                rows.append(f"<tr><td>{key}</td><td>{formatted_value}</td></tr>")
            if rows:
                parts.append(f"<table class='metadata-table'>{''.join(rows)}</table>")
            else:
                parts.append("<p><em>No dataset metadata available.</em></p>")
        elif self.df is not None:
            rows = [
                f"<tr><td>Rows</td><td>{len(self.df)}</td></tr>",
                f"<tr><td>Columns</td><td>{len(self.df.columns)}</td></tr>",
                f"<tr><td>Column Names</td><td>{', '.join(self.df.columns.tolist())}</td></tr>",
            ]
            if "system_time" in self.df.columns:
                rows.append(
                    f"<tr><td>Date Range</td><td>"
                    f"{self.df['system_time'].min()} to "
                    f"{self.df['system_time'].max()}</td></tr>"
                )
            parts.append(f"<table class='metadata-table'>{''.join(rows)}</table>")
        else:
            parts.append("<p><em>No dataset metadata available.</em></p>")

        return "\n".join(parts)

    def _section_mathematical_summary(self) -> str:
        """Generate the mathematical summary section.

        This section displays results from the :class:`~math_engine.math_engine.MathEngine`,
        which runs a wide range of mathematical analyses (descriptive
        statistics, linear algebra, optimization, probability models,
        stochastic processes, information theory, spectral analysis,
        hypothesis tests, fractal analysis, and math utilities).
        """
        parts = ["<h2>Mathematical Summary</h2>"]

        if self.math_engine_result is None:
            parts.append("<p><em>No mathematical analysis available.</em></p>")
            return "\n".join(parts)

        if not isinstance(self.math_engine_result, dict):
            parts.append("<p><em>Mathematical results are not in the expected format.</em></p>")
            return "\n".join(parts)

        if not self.math_engine_result:
            parts.append("<p><em>No mathematical analyses were executed.</em></p>")
            return "\n".join(parts)

        # Build a summary table of all math results
        math_data = []
        for name, result in self.math_engine_result.items():
            if isinstance(result, MathResult):
                value_str = str(result.value)
                if len(value_str) > 80:
                    value_str = value_str[:77] + "..."
                math_data.append(
                    {
                        "Analysis": name,
                        "Description": result.description,
                        "Value": value_str,
                        "Interpretation": result.interpretation,
                    }
                )
            else:
                math_data.append(
                    {
                        "Analysis": name,
                        "Description": "",
                        "Value": str(result),
                        "Interpretation": "",
                    }
                )

        if math_data:
            parts.append(self._df_to_html_table(pd.DataFrame(math_data)))

        # Display warnings if any
        warnings = []
        for name, result in self.math_engine_result.items():
            if isinstance(result, MathResult) and result.warnings:
                for w in result.warnings:
                    warnings.append(f"<li><strong>{name}</strong>: {w}</li>")
        if warnings:
            parts.append("<h3>Warnings</h3><ul>")
            parts.extend(warnings)
            parts.append("</ul>")

        return "\n".join(parts)

    def _section_statistical_analysis(self) -> str:
        """Generate the statistical analysis section."""
        parts = ["<h2>Statistical Analysis</h2>"]

        if self.statistical_result is None:
            parts.append("<p><em>No statistical analysis available.</em></p>")
            return "\n".join(parts)

        # Summary statistics
        summary = getattr(self.statistical_result, "summary", None)
        if summary is not None:
            summary_df = None
            if isinstance(summary, pd.DataFrame):
                summary_df = summary.copy()
            elif isinstance(summary, dict):
                summary_df = pd.DataFrame(summary).T
            elif hasattr(summary, "to_frame"):
                summary_df = summary.to_frame().T
            if summary_df is not None and not summary_df.empty:
                parts.append("<h3>Summary Statistics</h3>")
                parts.append(self._df_to_html_table(summary_df))

        # Skewness and Kurtosis
        skewness = getattr(self.statistical_result, "skewness", None)
        kurtosis = getattr(self.statistical_result, "kurtosis", None)
        if skewness:
            parts.append("<h3>Distribution Shape</h3>")
            shape_data = []
            for col in skewness:
                shape_data.append(
                    {
                        "Column": col,
                        "Skewness": skewness[col],
                        "Kurtosis": (
                            kurtosis.get(col, float("nan"))
                            if isinstance(kurtosis, dict)
                            else float("nan")
                        ),
                    }
                )
            parts.append(self._df_to_html_table(pd.DataFrame(shape_data)))

        # Entropy
        entropy = getattr(self.statistical_result, "entropy", None)
        if entropy:
            parts.append("<h3>Shannon Entropy</h3>")
            entropy_data = [{"Column": k, "Entropy": v} for k, v in entropy.items()]
            parts.append(self._df_to_html_table(pd.DataFrame(entropy_data)))

        # Autocorrelation
        autocorrelation = getattr(self.statistical_result, "autocorrelation", None)
        if autocorrelation:
            parts.append("<h3>Autocorrelation (Lag-1)</h3>")
            autocorr_data = [
                {"Column": k, "Autocorrelation": v} for k, v in autocorrelation.items()
            ]
            parts.append(self._df_to_html_table(pd.DataFrame(autocorr_data)))

        # Correlation matrix
        if not self.statistical_result.correlation_matrix.empty:
            parts.append("<h3>Correlation Matrix</h3>")
            parts.append(
                self._df_to_html_table(self.statistical_result.correlation_matrix.round(4))
            )

        return "\n".join(parts)

    def _section_risk_analysis(self) -> str:
        """Generate the risk analysis section."""
        parts = ["<h2>Risk Analysis</h2>"]

        if self.risk_result is None:
            parts.append("<p><em>No risk analysis available.</em></p>")
            return "\n".join(parts)

        risk_data = [
            {"Metric": "Max Drawdown", "Value": f"{self.risk_result.max_drawdown:.4f}"},
            {"Metric": "Sortino Ratio", "Value": f"{self.risk_result.sortino_ratio:.4f}"},
            {"Metric": "Calmar Ratio", "Value": f"{self.risk_result.calmar_ratio:.4f}"},
            {"Metric": "Beta", "Value": f"{self.risk_result.beta:.4f}"},
            {
                "Metric": "Historical Volatility",
                "Value": f"{self.risk_result.historical_volatility:.4f}",
            },
            {"Metric": "Tracking Error", "Value": f"{self.risk_result.tracking_error:.4f}"},
        ]
        parts.append(self._df_to_html_table(pd.DataFrame(risk_data)))

        return "\n".join(parts)

    def _section_probability_analysis(self) -> str:
        """Generate the probability analysis section."""
        parts = ["<h2>Probability Analysis</h2>"]

        if self.probability_result is None:
            parts.append("<p><em>No probability analysis available.</em></p>")
            return "\n".join(parts)

        prob_data = [
            {"Metric": "Value at Risk (VaR)", "Value": f"{self.probability_result.var:.6f}"},
            {"Metric": "Conditional VaR (CVaR)", "Value": f"{self.probability_result.cvar:.6f}"},
            {"Metric": "CI Lower", "Value": f"{self.probability_result.ci_lower:.6f}"},
            {"Metric": "CI Upper", "Value": f"{self.probability_result.ci_upper:.6f}"},
            {
                "Metric": "Confidence Level",
                "Value": f"{self.probability_result.confidence_level:.0%}",
            },
            {"Metric": "Bootstrap Samples", "Value": len(self.probability_result.bootstrap_means)},
        ]
        parts.append(self._df_to_html_table(pd.DataFrame(prob_data)))

        return "\n".join(parts)

    def _section_market_microstructure(self) -> str:
        """Generate the market microstructure analysis section."""
        parts = ["<h2>Market Microstructure Analysis</h2>"]

        if self.df is None:
            parts.append(
                "<p><em>Market microstructure analysis is unavailable because no dataset was supplied.</em></p>"
            )
            return "\n".join(parts)

        relevant_columns = {
            "liquidity_score",
            "spread",
            "order_book_imbalance",
            "net_order_flow",
            "buy_sell_ratio",
            "rolling_volatility",
            "bids_notional_0",
            "asks_notional_0",
        }
        available_columns = set(self.df.columns)
        if not relevant_columns.intersection(available_columns):
            parts.append(
                "<p><em>Market microstructure analysis is unavailable because the dataset does not contain order-book or bid/ask data.</em></p>"
            )
            return "\n".join(parts)

        metrics = []
        for col in [
            "liquidity_score",
            "spread",
            "order_book_imbalance",
            "net_order_flow",
            "buy_sell_ratio",
            "rolling_volatility",
        ]:
            if col in self.df.columns:
                series = pd.to_numeric(self.df[col], errors="coerce")
                metrics.append(
                    {
                        "Metric": col,
                        "Mean": self._format_report_value(series.mean()),
                        "Std": self._format_report_value(series.std()),
                        "Min": self._format_report_value(series.min()),
                        "Max": self._format_report_value(series.max()),
                    }
                )

        if metrics:
            parts.append(self._df_to_html_table(pd.DataFrame(metrics)))
        else:
            parts.append(
                "<p><em>Market microstructure analysis is unavailable because the dataset does not contain order-book or bid/ask data.</em></p>"
            )

        return "\n".join(parts)

    def _section_research_signals(self) -> str:
        """Generate the research signals section."""
        parts = ["<h2>Research Signals</h2>"]

        if not self.signals:
            parts.append(
                "<p><em>Research signals were not generated because the required analysis inputs were unavailable for this dataset configuration.</em></p>"
            )
            return "\n".join(parts)

        for signal in self.signals:
            css_class = f"signal-{signal.direction}"
            parts.append(
                f"<div class='signal-item {css_class}'>"
                f"<strong>{signal.name}</strong> "
                f"(direction: {signal.direction}, "
                f"strength: {signal.strength:.2f}, "
                f"confidence: {signal.confidence:.2f})<br>"
                f"<em>{signal.explanation}</em>"
                f"</div>"
            )

        return "\n".join(parts)

    def _section_quantlab_score(self) -> str:
        """Generate the QuantLab score section."""
        parts = ["<h2>QuantLab Score</h2>"]

        if self.score is None:
            parts.append(
                "<p><em>QuantLab score was not generated because the required analysis inputs were unavailable for this dataset configuration.</em></p>"
            )
            return "\n".join(parts)

        score_data = [
            {"Dimension": "Liquidity", "Score": f"{self.score.liquidity_score:.1f}"},
            {"Dimension": "Volatility", "Score": f"{self.score.volatility_score:.1f}"},
            {"Dimension": "Risk", "Score": f"{self.score.risk_score:.1f}"},
            {"Dimension": "Market Quality", "Score": f"{self.score.market_quality_score:.1f}"},
            {
                "Dimension": "Execution Quality",
                "Score": f"{self.score.execution_quality_score:.1f}",
            },
            {
                "Dimension": "Statistical Stability",
                "Score": f"{self.score.statistical_stability_score:.1f}",
            },
            {"Dimension": "Overall", "Score": f"{self.score.overall_score:.1f}"},
        ]
        parts.append(self._df_to_html_table(pd.DataFrame(score_data)))

        return "\n".join(parts)

    def _section_recommendations(self) -> str:
        """Generate the recommendations section."""
        parts = ["<h2>Recommendations</h2>"]

        if not self.recommendations:
            parts.append(
                "<p><em>Recommendations were not generated because the required analysis inputs were unavailable for this dataset configuration.</em></p>"
            )
            return "\n".join(parts)

        for rec in self.recommendations:
            css_class = f"rec-priority-{rec.priority}"
            parts.append(
                f"<div class='recommendation-item {css_class}'>"
                f"<strong>[{rec.category}]</strong> {rec.text}"
                f"</div>"
            )

        return "\n".join(parts)

    def _section_charts(self) -> str:
        """Generate the charts section."""
        parts = ["<h2>Charts</h2>"]

        if self.df is None:
            parts.append("<p><em>No chart data available.</em></p>")
            return "\n".join(parts)

        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            parts.append("<p><em>matplotlib not available.</em></p>")
            return "\n".join(parts)

        # Chart 1: Rolling Volatility
        if "rolling_volatility" in self.df.columns:
            fig, ax = plt.subplots(figsize=(10, 4))
            ax.plot(self.df.index, self.df["rolling_volatility"])
            ax.set_title("Rolling Volatility")
            ax.set_ylabel("Volatility")
            ax.grid(True, alpha=0.3)
            img_str = self._fig_to_base64(fig)
            plt.close(fig)
            parts.append(
                f"<div class='chart-container'>"
                f"<h3>Rolling Volatility</h3>"
                f"<img src='data:image/png;base64,{img_str}' alt='Rolling Volatility chart' />"
                f"</div>"
            )

        # Chart 2: Liquidity Score
        if "liquidity_score" in self.df.columns:
            fig, ax = plt.subplots(figsize=(10, 4))
            ax.plot(self.df.index, self.df["liquidity_score"])
            ax.set_title("Liquidity Score")
            ax.set_ylabel("Score (0-100)")
            ax.grid(True, alpha=0.3)
            img_str = self._fig_to_base64(fig)
            plt.close(fig)
            parts.append(
                f"<div class='chart-container'>"
                f"<h3>Liquidity Score</h3>"
                f"<img src='data:image/png;base64,{img_str}' alt='Liquidity Score chart' />"
                f"</div>"
            )

        # Chart 3: Spread
        if "spread" in self.df.columns:
            fig, ax = plt.subplots(figsize=(10, 4))
            ax.plot(self.df.index, self.df["spread"])
            ax.set_title("Spread")
            ax.set_ylabel("Spread")
            ax.grid(True, alpha=0.3)
            img_str = self._fig_to_base64(fig)
            plt.close(fig)
            parts.append(
                f"<div class='chart-container'>"
                f"<h3>Spread</h3>"
                f"<img src='data:image/png;base64,{img_str}' alt='Spread chart' />"
                f"</div>"
            )

        return "\n".join(parts)

    def _section_time_series_analysis(self) -> str:
        """Generate the time-series analysis section.

        This section includes trend analysis, stationarity testing,
        forecasting, and regime detection results from the
        :class:`~time_series.time_series_engine.TimeSeriesEngine`.
        """
        parts = ["<h2>Time-Series Analysis</h2>"]

        if self.time_series_result is None:
            parts.append(
                "<p><em>Time-series analysis was not generated because the required time-series inputs were unavailable for this dataset configuration.</em></p>"
            )
            return "\n".join(parts)

        ts = self.time_series_result

        # --- Trend Analysis ---
        if ts.trend_results:
            parts.append("<h3>Trend Analysis</h3>")
            trend_data = []
            for name, result in ts.trend_results.items():
                if isinstance(result, MathResult):
                    trend_data.append(
                        {
                            "Analysis": name,
                            "Interpretation": result.interpretation,
                        }
                    )
            if trend_data:
                parts.append(self._df_to_html_table(pd.DataFrame(trend_data)))

        # --- Stationarity Analysis ---
        if ts.stationarity_results:
            parts.append("<h3>Stationarity Analysis</h3>")
            stationarity_data = []
            for name, result in ts.stationarity_results.items():
                if isinstance(result, MathResult):
                    stationarity_data.append(
                        {
                            "Analysis": name,
                            "Interpretation": result.interpretation,
                        }
                    )
            if stationarity_data:
                parts.append(self._df_to_html_table(pd.DataFrame(stationarity_data)))

        # --- Forecasting ---
        if ts.forecasting_results:
            parts.append("<h3>Forecasting</h3>")
            forecast_data = []
            for name, result in ts.forecasting_results.items():
                if isinstance(result, MathResult):
                    forecast_data.append(
                        {
                            "Analysis": name,
                            "Interpretation": result.interpretation,
                        }
                    )
            if forecast_data:
                parts.append(self._df_to_html_table(pd.DataFrame(forecast_data)))

        # --- Regime Detection ---
        if ts.regime_results:
            parts.append("<h3>Regime Detection</h3>")
            regime_data = []
            for name, result in ts.regime_results.items():
                if isinstance(result, MathResult):
                    regime_data.append(
                        {
                            "Analysis": name,
                            "Interpretation": result.interpretation,
                        }
                    )
            if regime_data:
                parts.append(self._df_to_html_table(pd.DataFrame(regime_data)))

        # --- Execution Summary ---
        if ts.executed_analyses or ts.skipped_analyses:
            parts.append("<h3>Execution Summary</h3>")
            exec_data = [
                {
                    "Category": "Executed Analyses",
                    "Count": len(ts.executed_analyses),
                    "Details": ", ".join(ts.executed_analyses[:10]),
                },
                {
                    "Category": "Skipped Analyses",
                    "Count": len(ts.skipped_analyses),
                    "Details": ", ".join(ts.skipped_analyses[:10]),
                },
            ]
            parts.append(self._df_to_html_table(pd.DataFrame(exec_data)))

        if ts.notes:
            parts.append("<h3>Notes</h3><ul>")
            for note in ts.notes:
                parts.append(f"<li>{note}</li>")
            parts.append("</ul>")

        return "\n".join(parts)

    def _section_backtest(self) -> str:
        """Render a summary of the vectorized strategy backtest."""
        parts = ["<h2>Backtest</h2>"]

        if self.backtest_result is None:
            parts.append(
                "<p><em>Backtest data was not generated because the dataset did not provide valid price data or the strategy inputs were unavailable.</em></p>"
            )
            return "\n".join(parts)

        result = self.backtest_result
        summary_rows = [
            {"Metric": "Initial Cash", "Value": f"{result.initial_cash:,.2f}"},
            {"Metric": "Final Value", "Value": f"{result.final_value:,.2f}"},
            {"Metric": "Total Return", "Value": f"{result.total_return:.2%}"},
            {"Metric": "Trades", "Value": str(result.num_trades)},
            {"Metric": "Win Rate", "Value": f"{result.win_rate:.2%}"},
            {"Metric": "Average Trade PnL", "Value": f"{result.average_trade_pnl:,.2f}"},
        ]
        parts.append(self._df_to_html_table(pd.DataFrame(summary_rows)))

        if result.equity_curve is not None and not result.equity_curve.empty:
            equity_snapshot = pd.DataFrame(
                {
                    "Index": result.equity_curve.index[:10],
                    "Equity": result.equity_curve.iloc[:10].tolist(),
                }
            )
            parts.append("<h3>Equity Curve Snapshot</h3>")
            parts.append(self._df_to_html_table(equity_snapshot))

        if result.trades:
            trade_rows = [
                {
                    "Entry": trade.entry_index,
                    "Exit": trade.exit_index,
                    "Side": trade.side,
                    "PnL": f"{trade.pnl:,.2f}",
                }
                for trade in result.trades[:10]
            ]
            parts.append("<h3>Recent Trades</h3>")
            parts.append(self._df_to_html_table(pd.DataFrame(trade_rows)))

        return "\n".join(parts)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate(self) -> str:
        """Generate the full HTML report.

        Returns
        -------
        str
            The complete HTML report as a string.
        """
        logger.info("Generating research report...")

        sections = [
            self._section_executive_summary(),
            self._section_dataset_metadata(),
            self._section_mathematical_summary(),
            self._section_statistical_analysis(),
            self._section_risk_analysis(),
            self._section_probability_analysis(),
            self._section_market_microstructure(),
        ]

        has_deep_research = bool(
            self.signals
            or self.recommendations
            or self.score is not None
            or self.time_series_result is not None
            or self.backtest_result is not None
        )
        if has_deep_research:
            sections.extend(
                [
                    self._section_research_signals(),
                    self._section_quantlab_score(),
                    self._section_recommendations(),
                    self._section_time_series_analysis(),
                    self._section_backtest(),
                ]
            )

        sections.append(self._section_charts())

        timestamp = datetime.now(tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")

        html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{self.title}</title>
    <link rel="stylesheet" href="report.css">
</head>
<body>
    <div class="container">
        <h1>{self.title}</h1>
        <p><em>Generated on {timestamp}</em></p>
        {"".join(sections)}
        <div class="footer">
            <p>QuantLab Research Report — Generated by ResearchReportGenerator</p>
        </div>
    </div>
</body>
</html>"""

        return html

    def save(self, filepath: str) -> str:
        """Generate the report and save it to a file.

        Parameters
        ----------
        filepath : str
            The path to save the HTML report.

        Returns
        -------
        str
            The path to the saved file.
        """
        html = self.generate()
        output_path = Path(filepath)
        with output_path.open("w", encoding="utf-8") as f:
            f.write(html)

        css_path = output_path.with_name("report.css")
        css_path.write_text(self._style_css(), encoding="utf-8")
        logger.info("Report saved to: %s", filepath)
        return filepath
