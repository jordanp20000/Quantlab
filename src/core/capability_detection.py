"""Capability detection for QuantLab datasets.

This module provides the :class:`CapabilityDetector`, which examines a
DataFrame's column structure to determine which analysis engines are
*actually* compatible with the data.

Capability detection sits in the pipeline between the *Dataset Classifier*
and the *Analysis Planner*:

    User CSV -> DatasetManager -> Data Inspector -> Dataset Classifier
        -> **Capability Detection** -> Analysis Planner -> Engines
        -> Research Engine -> Results / Reports

The detector answers the question *"What analyses can this dataset
support?"* by checking each engine's required columns against the
columns actually present in the DataFrame.  This makes the planner
**capability-based** rather than dataset-name-based.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
from typing import Any, ClassVar

import pandas as pd

from .data_inspector import InspectionResult
from .dataset_classifier import ClassificationResult

logger = logging.getLogger(__name__)

_PRICE_COLUMN_CANDIDATES: tuple[str, ...] = (
    "close", "midpoint", "price", "adj_close", "closing_price", "settle",
    "settlement",
)
_ORDER_BOOK_COLUMNS: tuple[str, ...] = (
    "midpoint", "spread", "buys", "sells", "bid_price", "ask_price",
    "bidask_spread",
)
_OHLCV_COLUMNS: tuple[str, ...] = ("open", "high", "low", "close", "volume")
_TRADE_COLUMNS: tuple[str, ...] = ("price", "size", "side", "trade_id")
_FUNDAMENTAL_COLUMNS: tuple[str, ...] = (
    "revenue", "earnings", "eps", "pe_ratio", "book_value", "dividend",
    "market_cap", "ebitda",
)
_CROSS_SECTIONAL_COLUMNS: tuple[str, ...] = (
    "ticker", "company", "entity", "country", "sector", "industry",
    "symbol", "region",
)
_MACRO_COLUMNS: tuple[str, ...] = (
    "gdp", "inflation", "unemployment", "cpi", "ppi", "interest_rate",
    "federal_funds",
)
_ORDER_BOOK_PREFIXES: tuple[str, ...] = ("bids_", "asks_")


@dataclass
class CapabilityResult:
    """Structured result of a capability detection pass.

    Attributes
    ----------
    has_numeric : bool
        Whether the DataFrame contains at least one numeric column.
    has_datetime : bool
        Whether the DataFrame contains at least one datetime column.
    has_time_series : bool
        Whether the DataFrame has a datetime column *and* at least one
        numeric column.
    has_order_book : bool
        Whether order-book / microstructure columns are present.
    has_ohlcv : bool
        Whether OHLCV columns are present.
    has_trade_data : bool
        Whether individual-trade columns are present.
    has_fundamental : bool
        Whether fundamental-financial columns are present.
    has_cross_sectional : bool
        Whether cross-sectional entity columns are present.
    has_macroeconomic : bool
        Whether macroeconomic indicator columns are present.
    supported_analyses : list of str
        Ordered list of analysis engine names that can be run.
    unsupported_analyses : list of str
        Engines recommended for the detected type but that cannot run.
    confidence : dict
        Mapping from engine name to a 0-1 compatibility score.
    explanation : str
        Human-readable explanation of the results.
    """

    has_numeric: bool = False
    has_datetime: bool = False
    has_time_series: bool = False
    has_order_book: bool = False
    has_ohlcv: bool = False
    has_trade_data: bool = False
    has_fundamental: bool = False
    has_cross_sectional: bool = False
    has_macroeconomic: bool = False
    supported_analyses: list[str] = field(default_factory=list)
    unsupported_analyses: list[str] = field(default_factory=list)
    confidence: dict[str, float] = field(default_factory=dict)
    explanation: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation."""
        return {
            "has_numeric": self.has_numeric,
            "has_datetime": self.has_datetime,
            "has_time_series": self.has_time_series,
            "has_order_book": self.has_order_book,
            "has_ohlcv": self.has_ohlcv,
            "has_trade_data": self.has_trade_data,
            "has_fundamental": self.has_fundamental,
            "has_cross_sectional": self.has_cross_sectional,
            "has_macroeconomic": self.has_macroeconomic,
            "supported_analyses": self.supported_analyses,
            "unsupported_analyses": self.unsupported_analyses,
            "confidence": self.confidence,
            "explanation": self.explanation,
        }

    @property
    def is_supported(self) -> bool:
        """Return ``True`` if at least one analysis engine can run."""
        return bool(self.supported_analyses)


# ---------------------------------------------------------------------------
# Detector
# ---------------------------------------------------------------------------


class CapabilityDetector:
    """Determine which analysis engines are compatible with a DataFrame.

    Parameters
    ----------
    df : pandas.DataFrame
        The DataFrame to analyse.
    inspection : InspectionResult, optional
        Pre-computed inspection result.  If *None* one is created lazily.
    classification : ClassificationResult, optional
        Pre-computed classification result.  If *None* one is created
        lazily.
    """

    _ENGINE_REQUIREMENTS: ClassVar[dict[str, dict[str, Any]]] = {
        "Statistics": {"columns": (), "needs_numeric": True},
        "Risk": {"columns": (), "needs_numeric": True},
        "Probability": {"columns": (), "needs_numeric": True},
        "Returns": {"any_columns": _PRICE_COLUMN_CANDIDATES, "needs_numeric": False},
        "Prediction": {"columns": (), "needs_numeric": True, "needs_datetime": True},
        "Liquidity": {
            "columns": _ORDER_BOOK_COLUMNS,
            "prefixes": _ORDER_BOOK_PREFIXES,
            "needs_numeric": True,
        },
        "Execution": {
            "columns": (),
            "prefixes": ("asks_notional_", "asks_distance_"),
            "needs_numeric": True,
        },
        "Microstructure": {
            "any_columns": _ORDER_BOOK_COLUMNS + _TRADE_COLUMNS,
            "prefixes": _ORDER_BOOK_PREFIXES,
            "needs_numeric": True,
        },
        "Correlation": {"columns": (), "needs_numeric": True, "min_numeric": 2},
        "Trend": {"columns": (), "needs_numeric": True, "needs_datetime": True},
        "Stationarity": {
            "columns": (),
            "needs_numeric": True,
            "needs_datetime": True,
        },
        "Forecasting": {"columns": (), "needs_numeric": True, "needs_datetime": True},
        "Valuation": {"columns": _FUNDAMENTAL_COLUMNS, "needs_numeric": True},
        "Cross-Sectional Analysis": {
            "any_columns": _CROSS_SECTIONAL_COLUMNS,
            "needs_numeric": True,
        },
    }

    def __init__(
        self,
        df: pd.DataFrame,
        inspection: InspectionResult | None = None,
        classification: ClassificationResult | None = None,
    ) -> None:
        self.df: pd.DataFrame = df
        self._inspection = inspection
        self._classification = classification

    def detect(self) -> CapabilityResult:
        """Run capability detection and return a structured result."""
        inspection = self._get_inspection()
        classification = self._get_classification()

        columns_lower = {str(c).lower() for c in self.df.columns}

        has_numeric = bool(inspection.numeric_columns)
        has_datetime = bool(inspection.datetime_columns)
        has_time_series = has_numeric and has_datetime

        has_order_book = self._check_columns(
            columns_lower, _ORDER_BOOK_COLUMNS
        ) or self._has_prefix(columns_lower, _ORDER_BOOK_PREFIXES)
        has_ohlcv = self._check_columns(columns_lower, _OHLCV_COLUMNS)
        has_trade_data = self._check_columns(columns_lower, _TRADE_COLUMNS)
        has_fundamental = self._check_columns(columns_lower, _FUNDAMENTAL_COLUMNS)
        has_cross_sectional = self._check_columns(
            columns_lower, _CROSS_SECTIONAL_COLUMNS
        )
        has_macroeconomic = self._check_columns(columns_lower, _MACRO_COLUMNS)

        supported: list[str] = []
        unsupported: list[str] = []
        confidence: dict[str, float] = {}

        candidate_engines = self._candidate_engines(classification.dataset_type)

        for engine in candidate_engines:
            score = self._engine_compatibility_score(
                engine, columns_lower, inspection
            )
            confidence[engine] = score
            if score >= 0.5:
                supported.append(engine)
            else:
                unsupported.append(engine)

        explanation = self._build_explanation(
            has_numeric, has_datetime, has_order_book, has_ohlcv,
            has_trade_data, has_fundamental, has_cross_sectional,
            has_macroeconomic, supported, unsupported,
        )

        result = CapabilityResult(
            has_numeric=has_numeric,
            has_datetime=has_datetime,
            has_time_series=has_time_series,
            has_order_book=has_order_book,
            has_ohlcv=has_ohlcv,
            has_trade_data=has_trade_data,
            has_fundamental=has_fundamental,
            has_cross_sectional=has_cross_sectional,
            has_macroeconomic=has_macroeconomic,
            supported_analyses=supported,
            unsupported_analyses=unsupported,
            confidence=confidence,
            explanation=explanation,
        )

        logger.info(
            "Capability detection: %d supported, %d unsupported engines",
            len(supported),
            len(unsupported),
        )
        return result

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _get_inspection(self) -> InspectionResult:
        """Return cached inspection or create one lazily."""
        if self._inspection is not None:
            return self._inspection
        from .data_inspector import DataInspector

        self._inspection = DataInspector(self.df).inspect()
        return self._inspection

    def _get_classification(self) -> ClassificationResult:
        """Return cached classification or create one lazily."""
        if self._classification is not None:
            return self._classification
        from .dataset_classifier import DatasetClassifier

        self._classification = DatasetClassifier(self.df).classify()
        return self._classification

    @staticmethod
    def _check_columns(
        columns_lower: set[str], required: tuple[str, ...]
    ) -> bool:
        """Return True if any of *required* appears in *columns_lower*."""
        return any(col in columns_lower for col in required)

    @staticmethod
    def _has_prefix(columns_lower: set[str], prefixes: tuple[str, ...]) -> bool:
        """Return True if any column starts with one of *prefixes*."""
        return any(
            col.startswith(prefix) for col in columns_lower for prefix in prefixes
        )

    @staticmethod
    def _candidate_engines(dataset_type: str) -> list[str]:
        """Return the engines recommended for a given dataset type."""
        engine_map: dict[str, list[str]] = {
            "Order Book Data": [
                "Liquidity", "Execution", "Microstructure", "Statistics", "Risk",
            ],
            "OHLCV Market Data": [
                "Statistics", "Returns", "Risk", "Probability", "Prediction",
            ],
            "Trade Data": ["Statistics", "Microstructure", "Risk"],
            "Macroeconomic Time Series": [
                "Correlation", "Trend", "Stationarity", "Forecasting",
            ],
            "Fundamental Financial Data": [
                "Statistics", "Valuation", "Risk",
            ],
            "Cross-Sectional Data": [
                "Statistics", "Cross-Sectional Analysis", "Risk",
            ],
            "Generic Time Series": ["Statistics", "Trend", "Forecasting"],
        }
        return list(engine_map.get(dataset_type, ["Statistics"]))

    def _engine_compatibility_score(
        self,
        engine: str,
        columns_lower: set[str],
        inspection: InspectionResult,
    ) -> float:
        """Return a 0-1 score indicating how well columns support *engine*."""
        req = self._ENGINE_REQUIREMENTS.get(engine)
        if req is None:
            return 1.0

        if req.get("needs_numeric") and not inspection.numeric_columns:
            return 0.0
        if req.get("needs_datetime") and not inspection.datetime_columns:
            return 0.0

        required_cols = req.get("columns", ())
        any_cols = req.get("any_columns", ())
        required_prefixes = req.get("prefixes", ())
        min_numeric = req.get("min_numeric", 0)

        if min_numeric and len(inspection.numeric_columns) < min_numeric:
            return 0.0

        # "any_columns" engines are compatible if ANY candidate column
        # or prefix is present (e.g. Returns just needs one price
        # column; Microstructure accepts order-book or trade columns).
        if any_cols or required_prefixes:
            ok = self._check_columns(
                columns_lower, any_cols
            ) or self._has_prefix(columns_lower, required_prefixes)
            return 1.0 if ok else 0.0

        if not required_cols and not required_prefixes:
            return 1.0

        score = 0.0
        total = 0.0

        for col in required_cols:
            total += 1
            if col in columns_lower:
                score += 1

        for prefix in required_prefixes:
            total += 1
            if self._has_prefix(columns_lower, (prefix,)):
                score += 1

        return score / total if total > 0 else 0.0

    @staticmethod
    def _build_explanation(
        has_numeric: bool,
        has_datetime: bool,
        has_order_book: bool,
        has_ohlcv: bool,
        has_trade_data: bool,
        has_fundamental: bool,
        has_cross_sectional: bool,
        has_macroeconomic: bool,
        supported: list[str],
        unsupported: list[str],
    ) -> str:
        """Build a human-readable explanation of the capability results."""
        caps: list[str] = []
        if has_numeric:
            caps.append("numeric data")
        if has_datetime:
            caps.append("datetime/time-series data")
        if has_order_book:
            caps.append("order-book liquidity data")
        if has_ohlcv:
            caps.append("OHLCV bar data")
        if has_trade_data:
            caps.append("trade-level data")
        if has_fundamental:
            caps.append("fundamental financial data")
        if has_cross_sectional:
            caps.append("cross-sectional entity data")
        if has_macroeconomic:
            caps.append("macroeconomic indicator data")

        parts: list[str] = []
        if caps:
            parts.append("Detected capabilities: " + ", ".join(caps) + ".")
        else:
            parts.append("No recognizable data capabilities were detected.")

        parts.append(
            f"Supported analyses ({len(supported)}): "
            + (", ".join(supported) if supported else "none")
            + "."
        )
        if unsupported:
            parts.append(
                f"Engines skipped due to missing columns ({len(unsupported)}): "
                + ", ".join(unsupported)
                + "."
            )
        return " ".join(parts)
