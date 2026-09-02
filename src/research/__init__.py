"""Research package for QuantLab.

This package provides a modular research framework that combines
outputs from the math_engine analysis engines (Statistical, Probability,
Risk, and Market Microstructure) into research signals, anomaly
detection, standardized scores, and human-readable recommendations.

Submodules
----------
factor_engine
    A modular factor framework where quantitative factors can be
    registered independently, normalized, weighted, and combined into
    composite research scores.
signal_engine
    Combines outputs from all analysis engines into research signals,
    each with a confidence score, explanation, contributing metrics,
    signal direction, and signal strength.
anomaly_detection
    Anomaly detection using Rolling Z-score, Isolation Forest, Local
    Outlier Factor, and Mahalanobis Distance.
scoring_engine
    Aggregates every analysis into standardized 0-100 scores for
    Liquidity, Volatility, Risk, Market Quality, Execution Quality,
    and Statistical Stability, plus an overall QuantLab Research Score.
recommendation_engine
    Generates human-readable recommendations based on research results.
research_report
    Generates professional HTML reports with all analysis sections.
"""

from .anomaly_detection import AnomalyDetectionEngine, AnomalyResult
from .backtest_engine import BacktestEngine, BacktestResult, Trade
from .factor_engine import Factor, FactorFramework, FactorResult
from .recommendation_engine import Recommendation, RecommendationEngine
from .research_report import ResearchReportGenerator
from .scoring_engine import QuantLabScore, ScoringEngine
from .signal_engine import ResearchSignal, SignalEngine

__all__ = [
    "AnomalyDetectionEngine",
    "AnomalyResult",
    "BacktestEngine",
    "BacktestResult",
    "Factor",
    "FactorFramework",
    "FactorResult",
    "QuantLabScore",
    "Recommendation",
    "RecommendationEngine",
    "ResearchReportGenerator",
    "ResearchSignal",
    "ScoringEngine",
    "SignalEngine",
    "Trade",
]
