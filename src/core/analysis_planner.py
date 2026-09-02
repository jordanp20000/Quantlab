"""Analysis planning for QuantLab.

This module provides the :class:`AnalysisPlanner` class, which combines
the results of :class:`~core.data_inspector.DataInspector`,
:class:`~core.dataset_classifier.DatasetClassifier`, and
:class:`~core.capability_detection.CapabilityDetector` to produce an
ordered execution plan of analysis engines.

The planner maps each detected dataset type to a curated list of
analysis engines that are most relevant for that data:

============================ ================================================
Dataset Type                 Recommended Engines (in order)
============================ ================================================
Order Book Data              Liquidity → Execution → Microstructure →
                             Statistics → Risk
OHLCV Market Data            Statistics → Returns → Risk → Probability →
                             Prediction
Trade Data                   Statistics → Microstructure → Risk
Macroeconomic Time Series    Correlation → Trend → Stationarity →
                             Forecasting
Fundamental Financial Data   Statistics → Valuation → Risk
Cross-Sectional Data         Statistics → Cross-Sectional Analysis → Risk
Generic Time Series          Statistics → Trend → Forecasting
============================ ================================================

In addition to the analysis engines, the planner inspects the DataFrame
for data-quality issues (missing values, duplicate rows, lack of numeric
columns) and inserts appropriate pre-processing steps at the beginning
of the plan.

Typical usage::

    from core.analysis_planner import AnalysisPlanner

    planner = AnalysisPlanner(df)
    plan = planner.plan()
    print(plan.dataset_type)   # 'Order Book Data'
    print(plan.engines)        # ['Liquidity', 'Execution', ...]
    print(plan.pre_processing) # ['Data Cleaning']
"""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
from typing import Any, ClassVar

import pandas as pd

from .data_inspector import DataInspector, InspectionResult
from .capability_detection import CapabilityDetector, CapabilityResult
from .dataset_classifier import ClassificationResult, DatasetClassifier

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------


@dataclass
class ExecutionPlan:
    """Structured execution plan produced by :meth:`AnalysisPlanner.plan`.

    Attributes
    ----------
    dataset_type : str
        The detected dataset type (e.g. ``"Order Book Data"``).
    confidence : float
        The classification confidence score (0.0-1.0).
    engines : list of str
        The ordered list of analysis engine names to execute.
    explanation : str
        A human-readable explanation of the plan.
    pre_processing : list of str
        Pre-processing steps to run before the analysis engines
        (e.g. ``"Data Cleaning"``).
    inspection : InspectionResult, optional
        The full inspection result, if available.
    classification : ClassificationResult, optional
        The full classification result, if available.
    capabilities : CapabilityResult, optional
        The capability detection result, if available.
    """

    dataset_type: str
    confidence: float
    engines: list[str]
    explanation: str
    pre_processing: list[str] = field(default_factory=list)
    inspection: InspectionResult | None = None
    classification: ClassificationResult | None = None
    capabilities: CapabilityResult | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert the plan to a plain dictionary.

        Returns
        -------
        dict
            A dictionary representation of the execution plan.
        """
        return {
            "dataset_type": self.dataset_type,
            "confidence": self.confidence,
            "engines": self.engines,
            "explanation": self.explanation,
            "pre_processing": self.pre_processing,
            "capabilities": self.capabilities.to_dict() if self.capabilities else None,
        }


# ---------------------------------------------------------------------------
# Planner
# ---------------------------------------------------------------------------


class AnalysisPlanner:
    """Determine which analysis engines to run for a given DataFrame.

    The planner first inspects the DataFrame (column types, missing
    values, duplicates, memory usage, etc.) and then classifies it into
    one of seven dataset types.  Based on the type, it selects an
    ordered list of analysis engines and inserts any necessary
    pre-processing steps.

    Parameters
    ----------
    df : pandas.DataFrame
        The DataFrame to plan analysis for.
    classification : ClassificationResult, optional
        A pre-computed classification result.  If *None* (the default),
        the planner creates a :class:`DatasetClassifier` internally.
    inspection : InspectionResult, optional
        A pre-computed inspection result.  If *None* (the default), the
        planner creates a :class:`DataInspector` internally.

    Attributes
    ----------
    df : pandas.DataFrame
        The DataFrame being planned for.

    Examples
    --------
    >>> from core.analysis_planner import AnalysisPlanner
    >>> planner = AnalysisPlanner(df)
    >>> plan = planner.plan()
    >>> plan.dataset_type
    'Order Book Data'
    >>> plan.engines
    ['Liquidity', 'Execution', 'Microstructure', 'Statistics', 'Risk']
    """

    # Ordered mapping from dataset type to analysis engines.
    # The order matters: earlier engines may produce columns or insights
    # that later engines depend on.
    _ENGINE_MAP: ClassVar[dict[str, list[str]]] = {
        "Order Book Data": [
            "Liquidity",
            "Execution",
            "Microstructure",
            "Statistics",
            "Risk",
        ],
        "OHLCV Market Data": [
            "Statistics",
            "Returns",
            "Risk",
            "Probability",
            "Prediction",
        ],
        "Trade Data": [
            "Statistics",
            "Microstructure",
            "Risk",
        ],
        "Macroeconomic Time Series": [
            "Correlation",
            "Trend",
            "Stationarity",
            "Forecasting",
        ],
        "Fundamental Financial Data": [
            "Statistics",
            "Valuation",
            "Risk",
        ],
        "Cross-Sectional Data": [
            "Statistics",
            "Cross-Sectional Analysis",
            "Risk",
        ],
        "Generic Time Series": [
            "Statistics",
            "Trend",
            "Forecasting",
        ],
    }

    # Engines that require numeric columns to function.
    _NUMERIC_DEPENDENT_ENGINES: frozenset[str] = frozenset(
        {
            "Statistics",
            "Returns",
            "Risk",
            "Probability",
            "Prediction",
            "Valuation",
            "Cross-Sectional Analysis",
            "Forecasting",
        }
    )

    def __init__(
        self,
        df: pd.DataFrame,
        classification: ClassificationResult | None = None,
        inspection: InspectionResult | None = None,
    ) -> None:
        self.df: pd.DataFrame = df
        self._classification = classification
        self._inspection = inspection

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def plan(self) -> ExecutionPlan:
        """Produce an ordered execution plan for the DataFrame.

        Returns
        -------
        ExecutionPlan
            A structured plan containing the dataset type, confidence,
            ordered analysis engines, pre-processing steps, and an
            explanation.
        """
        # --- Inspect the DataFrame ---------------------------------------
        if self._inspection is None:
            inspector = DataInspector(self.df)
            inspection = inspector.inspect()
        else:
            inspection = self._inspection

        # --- Classify the dataset ----------------------------------------
        if self._classification is None:
            classifier = DatasetClassifier(self.df)
            classification = classifier.classify()
        else:
            classification = self._classification

        logger.info(
            "Planning analysis for dataset type '%s' (confidence: %.1f%%)",
            classification.dataset_type,
            classification.confidence * 100,
        )

        # --- Determine pre-processing steps ------------------------------
        pre_processing: list[str] = []
        notes: list[str] = []

        if inspection.missing_values:
            pre_processing.append("Data Cleaning")
            notes.append(f"Missing values detected in {len(inspection.missing_values)} column(s)")

        # Check for duplicate rows.  When datetime columns are present they
        # typically carry unique timestamps, so we also check for duplicates
        # among the non-datetime columns.
        duplicate_count = inspection.duplicate_rows
        if duplicate_count == 0 and inspection.datetime_columns:
            non_dt_cols = [c for c in self.df.columns if c not in inspection.datetime_columns]
            if non_dt_cols:
                duplicate_count = int(self.df[non_dt_cols].duplicated().sum())

        if duplicate_count > 0:
            if "Data Cleaning" not in pre_processing:
                pre_processing.append("Data Cleaning")
            notes.append(f"{duplicate_count} duplicate row(s) detected")

        # --- Capability detection + engine selection --------------------
        capability_detector = CapabilityDetector(
            self.df, inspection=inspection, classification=classification
        )
        capabilities = capability_detector.detect()

        candidate_engines = list(
            self._ENGINE_MAP.get(classification.dataset_type, ["Statistics"])
        )

        engines = [
            e for e in candidate_engines
            if e in capabilities.supported_analyses
        ]

        if not inspection.numeric_columns:
            engines = [e for e in engines if e not in self._NUMERIC_DEPENDENT_ENGINES]
            notes.append("No numeric columns found; numeric-dependent engines skipped")

        if capabilities.unsupported_analyses:
            notes.append(
                f"Engines skipped (missing columns): "
                f"{capabilities.unsupported_analyses}"
            )

        # --- Build explanation -------------------------------------------
        explanation = (
            f"Dataset classified as '{classification.dataset_type}' "
            f"with {classification.confidence:.1%} confidence. "
            f"Recommended analysis engines (in order): {engines}."
        )
        if pre_processing:
            explanation += f" Pre-processing steps: {pre_processing}."
        if notes:
            explanation += f" Notes: {'; '.join(notes)}."

        return ExecutionPlan(
            dataset_type=classification.dataset_type,
            confidence=classification.confidence,
            engines=engines,
            explanation=explanation,
            pre_processing=pre_processing,
            inspection=inspection,
            classification=classification,
            capabilities=capabilities,
        )
