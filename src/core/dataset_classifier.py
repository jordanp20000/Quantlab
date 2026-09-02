"""Automatic dataset type classification for QuantLab.

This module provides the :class:`DatasetClassifier` class, which inspects
a pandas DataFrame's column names and dtypes to automatically determine
what kind of financial or time-series data it represents.

The classifier supports seven dataset types:

* **Order Book Data** — limit-order-book snapshots with bid/ask depth
  levels (``bids_notional_*``, ``asks_notional_*``, ``bids_distance_*``,
  ``asks_distance_*``, ``midpoint``, ``spread``, ``buys``, ``sells``).
* **OHLCV Market Data** — open/high/low/close/volume bars.
* **Trade Data** — individual trade records (``price``, ``size``,
  ``side``, ``trade_id``).
* **Macroeconomic Time Series** — economic indicators (``gdp``,
  ``inflation``, ``unemployment``, ``cpi``, ``ppi``).
* **Fundamental Financial Data** — company financials (``revenue``,
  ``earnings``, ``eps``, ``pe_ratio``, ``book_value``).
* **Cross-Sectional Data** — multiple entities observed at a single
  point in time (``ticker``, ``company``, ``country``).
* **Generic Time Series** — a datetime-indexed series that does not match
  any of the above patterns.

Each classification returns a :class:`ClassificationResult` containing
the detected type, a confidence score (0-1), a human-readable
explanation, the matched columns, and per-type scores.

Typical usage::

    from core.dataset_classifier import DatasetClassifier

    classifier = DatasetClassifier(df)
    result = classifier.classify()
    print(result.dataset_type)     # 'Order Book Data'
    print(result.confidence)       # 0.93
    print(result.explanation)
"""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
from typing import Any, ClassVar

import pandas as pd

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------


@dataclass
class ClassificationResult:
    """Structured result of a dataset classification.

    Attributes
    ----------
    dataset_type : str
        The detected dataset type (one of the seven supported types).
    confidence : float
        A score between 0.0 and 1.0 indicating how confident the
        classifier is in the result.
    explanation : str
        A human-readable explanation of why this type was chosen.
    matched_columns : list of str
        The column names that contributed to the classification.
    scores : dict
        Mapping from each candidate type to its raw confidence score.
    """

    dataset_type: str
    confidence: float
    explanation: str
    matched_columns: list[str] = field(default_factory=list)
    scores: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert the result to a plain dictionary.

        Returns
        -------
        dict
            A dictionary representation of the classification result.
        """
        return {
            "dataset_type": self.dataset_type,
            "confidence": self.confidence,
            "explanation": self.explanation,
            "matched_columns": self.matched_columns,
            "scores": self.scores,
        }


# ---------------------------------------------------------------------------
# Classifier
# ---------------------------------------------------------------------------


class DatasetClassifier:
    """Automatically classify a DataFrame into a dataset type.

    The classifier examines column names (case-insensitive) and dtypes
    to score the DataFrame against seven candidate types.  Each type has
    a set of *indicator patterns* — exact column names or prefixes —
    each carrying a weight.  The confidence for a type is the ratio of
    matched weight to total possible weight.

    Parameters
    ----------
    df : pandas.DataFrame
        The DataFrame to classify.  A reference is stored internally;
        the DataFrame is **not** copied.

    Attributes
    ----------
    df : pandas.DataFrame
        The DataFrame being classified.

    Examples
    --------
    >>> from core.dataset_classifier import DatasetClassifier
    >>> classifier = DatasetClassifier(df)
    >>> result = classifier.classify()
    >>> result.dataset_type
    'Order Book Data'
    >>> result.confidence
    0.93
    """

    # Minimum confidence required to accept a specific type match.
    # Below this threshold the classifier falls back to a generic type.
    _CONFIDENCE_THRESHOLD: float = 0.2

    # Column-name patterns that indicate cross-sectional data.
    _CROSS_SECTIONAL_INDICATORS: ClassVar[list[str]] = [
        "ticker",
        "company",
        "entity",
        "country",
        "sector",
        "industry",
        "symbol",
        "region",
        "exchange",
    ]

    # Indicator patterns for each specific dataset type.
    # Each entry is (pattern, weight).  A pattern ending with ``*`` is
    # treated as a prefix match; otherwise it is an exact (case-insensitive)
    # match.
    _INDICATORS: ClassVar[dict[str, list[tuple[str, float]]]] = {
        "Order Book Data": [
            ("bids_notional_*", 3.0),
            ("asks_notional_*", 3.0),
            ("bids_distance_*", 2.0),
            ("asks_distance_*", 2.0),
            ("midpoint", 2.0),
            ("spread", 1.0),
            ("buys", 1.0),
            ("sells", 1.0),
            ("bids_cancel_notional_*", 1.0),
            ("asks_cancel_notional_*", 1.0),
            ("bids_limit_notional_*", 1.0),
            ("asks_limit_notional_*", 1.0),
            ("bids_market_notional_*", 1.0),
            ("asks_market_notional_*", 1.0),
        ],
        "OHLCV Market Data": [
            ("open", 3.0),
            ("high", 3.0),
            ("low", 3.0),
            ("close", 3.0),
            ("volume", 2.0),
            ("adj_close", 1.0),
            ("adj_open", 1.0),
            ("adj_high", 1.0),
            ("adj_low", 1.0),
        ],
        "Trade Data": [
            ("price", 2.0),
            ("size", 2.0),
            ("side", 2.0),
            ("trade_id", 3.0),
            ("trade_date", 2.0),
            ("trade_time", 2.0),
            ("buyer", 1.0),
            ("seller", 1.0),
        ],
        "Macroeconomic Time Series": [
            ("gdp", 3.0),
            ("inflation", 3.0),
            ("unemployment", 3.0),
            ("cpi", 2.0),
            ("ppi", 2.0),
            ("interest_rate", 3.0),
            ("federal_funds", 2.0),
            ("yield_curve", 2.0),
            ("consumer_confidence", 2.0),
            ("pmi", 2.0),
            ("retail_sales", 2.0),
            ("gdp_deflator", 2.0),
        ],
        "Fundamental Financial Data": [
            ("revenue", 3.0),
            ("earnings", 3.0),
            ("eps", 3.0),
            ("pe_ratio", 3.0),
            ("book_value", 2.0),
            ("total_assets", 2.0),
            ("total_liabilities", 2.0),
            ("total_equity", 2.0),
            ("debt", 2.0),
            ("dividend", 2.0),
            ("market_cap", 2.0),
            ("ebitda", 2.0),
            ("net_income", 2.0),
        ],
    }

    def __init__(self, df: pd.DataFrame) -> None:
        self.df: pd.DataFrame = df

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def classify(self) -> ClassificationResult:
        """Classify the DataFrame and return a structured result.

        Returns
        -------
        ClassificationResult
            An object containing the detected dataset type, a confidence
            score, an explanation, the matched columns, and per-type
            scores.
        """
        if self.df.shape[1] == 0:
            return self._fallback_result(
                "Generic Time Series",
                0.0,
                "The DataFrame has no columns to classify.",
            )

        columns_lower = [str(c).lower() for c in self.df.columns]
        column_set = set(columns_lower)

        # Score each specific type.
        scores: dict[str, float] = {}
        matched_per_type: dict[str, list[str]] = {}

        for dataset_type, indicators in self._INDICATORS.items():
            score, matched = self._score_type(columns_lower, indicators)
            scores[dataset_type] = score
            matched_per_type[dataset_type] = matched

        # Boost very small order-book-like datasets that contain core
        # microstructure columns such as midpoint/spread/buys/sells.
        if {"midpoint", "spread", "buys", "sells"}.issubset(column_set):
            scores["Order Book Data"] = max(scores.get("Order Book Data", 0.0), 0.55)

        # Identify the best-scoring specific type.
        best_type = max(scores, key=lambda k: scores[k])
        best_score = scores[best_type]
        best_matched = matched_per_type[best_type]

        has_datetime = self._has_datetime_column()
        cross_sectional_matches = self._get_cross_sectional_matches(column_set)

        # --- Decide the final classification -------------------------------
        if best_score >= self._CONFIDENCE_THRESHOLD:
            confidence = best_score
            explanation = (
                f"Detected as **{best_type}** based on "
                f"{len(best_matched)} indicator column(s): "
                f"{best_matched}. "
                f"Confidence: {confidence:.1%} "
                f"(matched {best_score:.1%} of type-specific indicators)."
            )
            return ClassificationResult(
                dataset_type=best_type,
                confidence=confidence,
                explanation=explanation,
                matched_columns=best_matched,
                scores=scores,
            )

        # No specific type matched strongly enough — fall back.
        if cross_sectional_matches and not has_datetime:
            return self._fallback_result(
                "Cross-Sectional Data",
                0.6,
                f"No specific dataset-type indicators found, but "
                f"cross-sectional entity column(s) were detected: "
                f"{cross_sectional_matches}. No datetime column found.",
                matched_columns=cross_sectional_matches,
                scores=scores,
            )

        if has_datetime:
            return self._fallback_result(
                "Generic Time Series",
                0.5,
                f"No specific dataset-type indicators found, but a "
                f"datetime column was detected. Best specific match was "
                f"{best_type} at {best_score:.1%}.",
                matched_columns=[],
                scores=scores,
            )

        return self._fallback_result(
            "Generic Time Series",
            0.3,
            f"Could not confidently classify the dataset. Best specific "
            f"match was {best_type} at {best_score:.1%}.",
            matched_columns=[],
            scores=scores,
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _score_type(
        self,
        columns_lower: list[str],
        indicators: list[tuple[str, float]],
    ) -> tuple[float, list[str]]:
        """Score a single dataset type against the DataFrame's columns.

        Parameters
        ----------
        columns_lower : list of str
            The DataFrame's column names, lower-cased.
        indicators : list of tuple[str, float]
            The indicator patterns and weights for this type.

        Returns
        -------
        tuple[float, list[str]]
            A ``(confidence, matched_columns)`` pair where *confidence*
            is the ratio of matched weight to total weight, and
            *matched_columns* is the list of actual column names that
            matched.
        """
        column_set = set(columns_lower)
        matched: list[str] = []
        score = 0.0
        max_score = sum(w for _, w in indicators)

        for pattern, weight in indicators:
            if pattern.endswith("*"):
                prefix = pattern[:-1]
                for col in columns_lower:
                    if col.startswith(prefix):
                        matched.append(col)
                        score += weight
                        break  # count each pattern once
            else:
                if pattern in column_set:
                    matched.append(pattern)
                    score += weight

        confidence = score / max_score if max_score > 0 else 0.0
        return confidence, matched

    def _has_datetime_column(self) -> bool:
        """Return ``True`` if the DataFrame has at least one datetime column."""
        return any(pd.api.types.is_datetime64_any_dtype(self.df[col]) for col in self.df.columns)

    def _get_cross_sectional_matches(self, column_set: set[str]) -> list[str]:
        """Return cross-sectional indicator columns found in the DataFrame."""
        return [col for col in self._CROSS_SECTIONAL_INDICATORS if col in column_set]

    def _fallback_result(
        self,
        dataset_type: str,
        confidence: float,
        explanation: str,
        matched_columns: list[str] | None = None,
        scores: dict[str, float] | None = None,
    ) -> ClassificationResult:
        """Build a :class:`ClassificationResult` for fallback classifications."""
        return ClassificationResult(
            dataset_type=dataset_type,
            confidence=confidence,
            explanation=explanation,
            matched_columns=matched_columns or [],
            scores=scores or {},
        )
