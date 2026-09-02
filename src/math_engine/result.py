"""Standardized result dataclass for QuantLab math engine.

This module provides the :class:`MathResult` dataclass, which
standardizes the output of every mathematical analysis in QuantLab.
Every mathematical module should return :class:`MathResult` objects
instead of raw values whenever practical.

Typical usage::

    from math_engine.result import MathResult

    result = MathResult(
        analysis_name="arithmetic_mean",
        description="The arithmetic mean of the input series.",
        value=42.5,
        interpretation="The average value is 42.5.",
        assumptions=["Data is numeric.", "No missing values."],
        warnings=[],
        metadata={"n": 100},
        visualization_recommendations=["histogram"],
    )
"""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class MathResult:
    """Standardized result of a mathematical analysis.

    Every mathematical module in QuantLab should return
    :class:`MathResult` objects instead of raw values whenever
    practical.  This ensures consistent output across all analysis
    engines and enables uniform reporting, logging, and visualization.

    Attributes
    ----------
    analysis_name : str
        The name of the analysis (e.g. ``"arithmetic_mean"``).
    description : str
        A human-readable description of what the analysis measures.
    value : float or numpy.ndarray or pandas.Series or dict or None
        The computed value(s) of the analysis.
    interpretation : str
        A plain-English interpretation of the result.
    assumptions : list of str
        The assumptions made by the analysis.
    warnings : list of str
        Any warnings about the analysis (e.g. insufficient data,
        numerical instability).
    metadata : dict
        Additional metadata about the analysis (e.g. sample size,
        parameters used).
    visualization_recommendations : list of str
        Recommended visualization types for this result
        (e.g. ``"histogram"``, ``"line_chart"``, ``"heatmap"``).
    """

    analysis_name: str = ""
    description: str = ""
    value: Any = None
    interpretation: str = ""
    assumptions: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    visualization_recommendations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Convert the result to a plain dictionary.

        Returns
        -------
        dict
            A dictionary representation of the math result.
        """
        return {
            "analysis_name": self.analysis_name,
            "description": self.description,
            "value": self._serialize_value(self.value),
            "interpretation": self.interpretation,
            "assumptions": self.assumptions,
            "warnings": self.warnings,
            "metadata": self.metadata,
            "visualization_recommendations": self.visualization_recommendations,
        }

    @staticmethod
    def _serialize_value(value: Any) -> Any:
        """Serialize a value for dictionary/JSON output.

        Parameters
        ----------
        value : Any
            The value to serialize.

        Returns
        -------
        Any
            A JSON-serializable representation of the value.
        """
        if value is None:
            return None
        if isinstance(value, (int, float, str, bool)):
            return value
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, (list, tuple)):
            return [MathResult._serialize_value(v) for v in value]
        if isinstance(value, dict):
            return {k: MathResult._serialize_value(v) for k, v in value.items()}
        # Fallback: convert to string
        return str(value)

    def __repr__(self) -> str:
        """Return a string representation of the result."""
        return f"MathResult(analysis_name='{self.analysis_name}', value={self.value!r})"
