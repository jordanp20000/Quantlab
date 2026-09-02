"""Modular factor framework for QuantLab.

This module provides a plugin-style factor framework where quantitative
factors can be registered independently, normalized, weighted, and
combined into composite research scores.  New factors can be added
without modifying existing code — simply register a new :class:`Factor`
subclass or callable with the :class:`FactorFramework`.

Typical usage::

    from research.factor_engine import FactorFramework, Factor

    class MyFactor(Factor):
        name = "my_factor"
        def compute(self, df):
            return df["close"].pct_change()

    framework = FactorFramework()
    framework.register(MyFactor())
    result = framework.run_all(df)
    print(framework.summary())
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
import logging
from typing import Any

import numpy as np
import pandas as pd
from pandas_utils import scalar_float

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Factor base class
# ---------------------------------------------------------------------------


class Factor:
    """Base class for all quantitative factors.

    Subclasses should override :meth:`compute` to return a
    :class:`pandas.Series` of factor values aligned with the input
    DataFrame's index.

    Attributes
    ----------
    name : str
        The unique name of the factor.
    description : str
        A human-readable description of what the factor measures.
    """

    name: str = "base_factor"
    description: str = "Base factor — override in subclass."

    def compute(self, df: pd.DataFrame) -> pd.Series:
        """Compute the factor values for the given DataFrame.

        Parameters
        ----------
        df : pandas.DataFrame
            The input data.

        Returns
        -------
        pandas.Series
            A series of factor values aligned with *df*'s index.
        """
        raise NotImplementedError(f"Factor '{self.name}' must implement compute().")

    def __repr__(self) -> str:
        return f"Factor(name='{self.name}')"


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------


@dataclass
class FactorResult:
    """Structured result of a :meth:`FactorFramework.run_all` call.

    Attributes
    ----------
    raw_values : dict
        Mapping from factor name to the raw (unnormalized) factor values.
    normalized_values : dict
        Mapping from factor name to the z-score-normalized factor values.
    composite_score : pandas.Series
        The weighted composite score across all factors.
    weights : dict
        Mapping from factor name to its weight.
    notes : list of str
        Human-readable notes about the analysis.
    """

    raw_values: dict[str, pd.Series] = field(default_factory=dict)
    normalized_values: dict[str, pd.Series] = field(default_factory=dict)
    composite_score: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    weights: dict[str, float] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Convert the result to a plain dictionary.

        Returns
        -------
        dict
            A dictionary representation of the factor result.
        """
        return {
            "raw_values": {k: v.to_dict() for k, v in self.raw_values.items()},
            "normalized_values": {k: v.to_dict() for k, v in self.normalized_values.items()},
            "composite_score": self.composite_score.to_dict(),
            "weights": self.weights,
            "notes": self.notes,
        }


# ---------------------------------------------------------------------------
# Framework
# ---------------------------------------------------------------------------


class FactorFramework:
    """A modular framework for registering and combining quantitative factors.

    Factors can be registered as :class:`Factor` instances or as plain
    callables that accept a DataFrame and return a Series.  Each factor
    is normalized (z-score) and then combined into a composite score
    using configurable weights.

    Parameters
    ----------
    default_weight : float, optional
        The default weight assigned to each factor if no explicit weight
        is provided, by default 1.0.

    Attributes
    ----------
    factors : list of Factor
        The registered factors.
    weights : dict
        Mapping from factor name to weight.
    """

    def __init__(self, default_weight: float = 1.0) -> None:
        self._factors: list[Factor] = []
        self._weights: dict[str, float] = {}
        self._default_weight: float = default_weight
        self._result: FactorResult | None = None

    # ------------------------------------------------------------------
    # Registration
    # ------------------------------------------------------------------

    def register(
        self,
        factor: Factor | Callable[[pd.DataFrame], pd.Series],
        weight: float | None = None,
    ) -> None:
        """Register a factor with the framework.

        Parameters
        ----------
        factor : Factor or callable
            A :class:`Factor` instance or a callable that accepts a
            DataFrame and returns a Series.
        weight : float, optional
            The weight for this factor.  If ``None``, the default weight
            is used.
        """
        if isinstance(factor, Factor):
            self._factors.append(factor)
            self._weights[factor.name] = weight if weight is not None else self._default_weight
        elif callable(factor):
            # Wrap a plain callable in a Factor
            wrapped = _CallableFactor(factor)
            self._factors.append(wrapped)
            self._weights[wrapped.name] = weight if weight is not None else self._default_weight
        else:
            raise TypeError(f"factor must be a Factor or callable, got {type(factor)}")
        logger.info("Registered factor '%s' with weight %s", factor, weight)

    def register_many(
        self,
        factors: list[Factor | Callable[[pd.DataFrame], pd.Series]],
        weights: dict[str, float] | None = None,
    ) -> None:
        """Register multiple factors at once.

        Parameters
        ----------
        factors : list
            A list of Factor instances or callables.
        weights : dict, optional
            A mapping from factor name to weight.
        """
        for f in factors:
            w = None
            if weights is not None:
                name = f.name if isinstance(f, Factor) else f.__name__
                w = weights.get(name)
            self.register(f, weight=w)

    # ------------------------------------------------------------------
    # Normalization
    # ------------------------------------------------------------------

    @staticmethod
    def _normalize(series: pd.Series) -> pd.Series:
        """Z-score normalize a series.

        Parameters
        ----------
        series : pandas.Series
            The series to normalize.

        Returns
        -------
        pandas.Series
            The z-score-normalized series.
        """
        std = series.std()
        if std == 0 or np.isnan(std):
            return pd.Series(0.0, index=series.index)
        return (series - series.mean()) / std

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run_all(self, df: pd.DataFrame) -> FactorResult:
        """Compute all registered factors and combine into a composite score.

        Parameters
        ----------
        df : pandas.DataFrame
            The input data.

        Returns
        -------
        FactorResult
            A structured result containing raw values, normalized values,
            composite score, and weights.
        """
        logger.info(
            "Running %d factor(s) on DataFrame with %d rows",
            len(self._factors),
            len(df),
        )

        if not self._factors:
            return FactorResult(
                notes=["No factors registered."],
            )

        raw_values: dict[str, pd.Series] = {}
        normalized_values: dict[str, pd.Series] = {}

        for factor in self._factors:
            try:
                raw = factor.compute(df)
                raw_values[factor.name] = raw
                normalized_values[factor.name] = self._normalize(raw)
            except Exception as exc:
                logger.warning("Factor '%s' failed: %s", factor.name, exc)
                raw_values[factor.name] = pd.Series(np.nan, index=df.index)
                normalized_values[factor.name] = pd.Series(0.0, index=df.index)

        # --- Combine into composite score -------------------------------
        # Normalize weights so they sum to 1
        total_weight = sum(self._weights.values())
        if total_weight > 0:
            normalized_weights = {k: v / total_weight for k, v in self._weights.items()}
        else:
            normalized_weights = {k: 1.0 / len(self._weights) for k in self._weights}

        composite = pd.Series(0.0, index=df.index)
        for name, norm_vals in normalized_values.items():
            w = normalized_weights.get(name, 0.0)
            composite = composite.add(norm_vals.mul(w), fill_value=0.0)

        result = FactorResult(
            raw_values=raw_values,
            normalized_values=normalized_values,
            composite_score=composite,
            weights=normalized_weights,
        )
        self._result = result
        return result

    def summary(self) -> dict[str, Any]:
        """Return a summary of the factor analysis.

        If :meth:`run_all` has not been called yet, it will be called
        with an empty DataFrame (which will produce a note).

        Returns
        -------
        dict
            A dictionary with factor names, weights, and summary
            statistics of the composite score.
        """
        if self._result is None:
            return {
                "factors": [f.name for f in self._factors],
                "weights": dict(self._weights),
                "notes": ["run_all() has not been called yet."],
            }
        return {
            "factors": list(self._result.raw_values.keys()),
            "weights": self._result.weights,
            "composite_score_mean": float(self._result.composite_score.mean()),
            "composite_score_std": scalar_float(self._result.composite_score.std()),
            "notes": self._result.notes,
        }

    def results(self) -> FactorResult:
        """Return the full factor analysis results.

        If :meth:`run_all` has not been called yet, raises a
        :class:`RuntimeError`.

        Returns
        -------
        FactorResult
            The full structured result.
        """
        if self._result is None:
            raise RuntimeError("run_all() must be called before results().")
        return self._result


# ---------------------------------------------------------------------------
# Helper: wrap a plain callable as a Factor
# ---------------------------------------------------------------------------


class _CallableFactor(Factor):
    """Internal wrapper that adapts a plain callable to the Factor API."""

    def __init__(self, func: Callable[[pd.DataFrame], pd.Series]) -> None:
        self._func = func
        self.name = func.__name__
        self.description = getattr(func, "__doc__", "") or ""

    def compute(self, df: pd.DataFrame) -> pd.Series:
        return self._func(df)
