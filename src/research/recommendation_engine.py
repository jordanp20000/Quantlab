"""Recommendation engine for QuantLab.

This module provides the :class:`RecommendationEngine` class, which
generates human-readable recommendations based on research results.
The recommendations describe market conditions and suggest appropriate
execution strategies — they do **not** make investment recommendations
or tell the user to buy or sell.

Typical usage::

    from research.recommendation_engine import RecommendationEngine

    engine = RecommendationEngine(
        df=df_metrics,
        statistical_result=stat_result,
        probability_result=prob_result,
        risk_result=risk_result,
        score=quantlab_score,
    )
    recommendations = engine.run_all()
    for rec in recommendations:
        print(rec.text)
"""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
from typing import Any

import numpy as np
import pandas as pd
from pandas_utils import as_series, scalar_float

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Recommendation dataclass
# ---------------------------------------------------------------------------


@dataclass
class Recommendation:
    """A single human-readable recommendation.

    Attributes
    ----------
    category : str
        The category of the recommendation (e.g. ``"liquidity"``,
        ``"execution"``, ``"risk"``).
    text : str
        The human-readable recommendation text.
    priority : int
        The priority of the recommendation (1 = highest, 5 = lowest).
    contributing_metrics : dict
        Mapping from metric name to its value that contributed to the
        recommendation.
    """

    category: str = ""
    text: str = ""
    priority: int = 3
    contributing_metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert the recommendation to a plain dictionary.

        Returns
        -------
        dict
            A dictionary representation of the recommendation.
        """
        return {
            "category": self.category,
            "text": self.text,
            "priority": self.priority,
            "contributing_metrics": self.contributing_metrics,
        }


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------


class RecommendationEngine:
    """Generate human-readable recommendations from research results.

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
    """

    def __init__(
        self,
        df: pd.DataFrame | None = None,
        statistical_result: Any = None,
        probability_result: Any = None,
        risk_result: Any = None,
        score: Any = None,
    ) -> None:
        self.df = df
        self.statistical_result = statistical_result
        self.probability_result = probability_result
        self.risk_result = risk_result
        self.score = score
        self._recommendations: list[Recommendation] = []

    # ------------------------------------------------------------------
    # Individual recommendation generators
    # ------------------------------------------------------------------

    def _rec_liquidity(self) -> Recommendation | None:
        """Generate a liquidity recommendation."""
        if self.df is None or "liquidity_score" not in self.df.columns:
            return None

        avg_liq = scalar_float(as_series(self.df["liquidity_score"]).mean())

        if avg_liq > 70:
            return Recommendation(
                category="liquidity",
                text="Liquidity is high.",
                priority=2,
                contributing_metrics={"avg_liquidity_score": avg_liq},
            )
        elif avg_liq < 30:
            return Recommendation(
                category="liquidity",
                text="Liquidity is low. Consider trading during "
                "higher-liquidity periods or using smaller order sizes.",
                priority=1,
                contributing_metrics={"avg_liquidity_score": avg_liq},
            )
        else:
            return Recommendation(
                category="liquidity",
                text="Liquidity is moderate.",
                priority=3,
                contributing_metrics={"avg_liquidity_score": avg_liq},
            )

    def _rec_execution(self) -> Recommendation | None:
        """Generate an execution quality recommendation."""
        if self.df is None or "spread" not in self.df.columns:
            return None

        avg_spread = scalar_float(as_series(self.df["spread"]).mean())

        if avg_spread < 1.0:
            return Recommendation(
                category="execution",
                text="Execution costs are low.",
                priority=2,
                contributing_metrics={"avg_spread": avg_spread},
            )
        elif avg_spread > 5.0:
            return Recommendation(
                category="execution",
                text="Execution costs are high. Consider using "
                "limit orders or splitting large orders.",
                priority=1,
                contributing_metrics={"avg_spread": avg_spread},
            )
        else:
            return Recommendation(
                category="execution",
                text="Execution costs are moderate.",
                priority=3,
                contributing_metrics={"avg_spread": avg_spread},
            )

    def _rec_volatility(self) -> Recommendation | None:
        """Generate a volatility recommendation."""
        if self.df is None or "rolling_volatility" not in self.df.columns:
            if self.risk_result is not None:
                vol = self.risk_result.historical_volatility
                if not np.isnan(vol):
                    if vol > 0.3:
                        return Recommendation(
                            category="volatility",
                            text="Volatility is high. Consider using "
                            "wider stops or reducing position size.",
                            priority=1,
                            contributing_metrics={"historical_volatility": vol},
                        )
                    elif vol < 0.1:
                        return Recommendation(
                            category="volatility",
                            text="Volatility is low.",
                            priority=3,
                            contributing_metrics={"historical_volatility": vol},
                        )
            return None

        avg_vol = scalar_float(as_series(self.df["rolling_volatility"]).mean())

        if avg_vol > 0.05:
            return Recommendation(
                category="volatility",
                text="Volatility is increasing.",
                priority=2,
                contributing_metrics={"avg_rolling_volatility": avg_vol},
            )
        elif avg_vol < 0.01:
            return Recommendation(
                category="volatility",
                text="Volatility is low.",
                priority=3,
                contributing_metrics={"avg_rolling_volatility": avg_vol},
            )
        else:
            return Recommendation(
                category="volatility",
                text="Volatility is stable.",
                priority=3,
                contributing_metrics={"avg_rolling_volatility": avg_vol},
            )

    def _rec_risk(self) -> Recommendation | None:
        """Generate a risk recommendation."""
        if self.risk_result is None:
            return None

        max_dd = self.risk_result.max_drawdown
        vol = self.risk_result.historical_volatility

        if max_dd < -0.1:
            return Recommendation(
                category="risk",
                text="Risk has risen significantly over the previous hour.",
                priority=1,
                contributing_metrics={
                    "max_drawdown": max_dd,
                    "historical_volatility": vol,
                },
            )
        elif max_dd < -0.05:
            return Recommendation(
                category="risk",
                text="Risk has increased moderately.",
                priority=2,
                contributing_metrics={
                    "max_drawdown": max_dd,
                    "historical_volatility": vol,
                },
            )
        else:
            return Recommendation(
                category="risk",
                text="Risk levels are stable.",
                priority=3,
                contributing_metrics={
                    "max_drawdown": max_dd,
                    "historical_volatility": vol,
                },
            )

    def _rec_market_conditions(self) -> Recommendation | None:
        """Generate a market conditions recommendation."""
        if self.score is None:
            return None

        overall = self.score.overall_score

        if overall > 70:
            return Recommendation(
                category="market_conditions",
                text="Market conditions appear favorable for passive execution.",
                priority=2,
                contributing_metrics={"overall_score": overall},
            )
        elif overall > 40:
            return Recommendation(
                category="market_conditions",
                text="Market conditions are mixed. Consider active execution strategies.",
                priority=2,
                contributing_metrics={"overall_score": overall},
            )
        else:
            return Recommendation(
                category="market_conditions",
                text="Market conditions are challenging. Consider "
                "reducing activity or using defensive strategies.",
                priority=1,
                contributing_metrics={"overall_score": overall},
            )

    def _rec_tail_risk(self) -> Recommendation | None:
        """Generate a tail risk recommendation."""
        if self.probability_result is None:
            return None

        var = self.probability_result.var
        cvar = self.probability_result.cvar

        if cvar < var * 1.5:
            return Recommendation(
                category="tail_risk",
                text="Tail risk is elevated. Consider hedging or reducing exposure.",
                priority=1,
                contributing_metrics={"var": var, "cvar": cvar},
            )
        else:
            return Recommendation(
                category="tail_risk",
                text="Tail risk is contained.",
                priority=3,
                contributing_metrics={"var": var, "cvar": cvar},
            )

    def _rec_distribution(self) -> Recommendation | None:
        """Generate a distribution shape recommendation."""
        if self.statistical_result is None:
            return None

        skew = self.statistical_result.skewness
        kurt = self.statistical_result.kurtosis

        if not skew:
            return None

        avg_skew = float(np.mean(list(skew.values())))
        avg_kurt = float(np.mean(list(kurt.values())))

        if abs(avg_skew) > 1.0 or avg_kurt > 3.0:
            return Recommendation(
                category="distribution",
                text="Return distribution is non-normal. Consider non-parametric risk measures.",
                priority=2,
                contributing_metrics={
                    "avg_skewness": avg_skew,
                    "avg_kurtosis": avg_kurt,
                },
            )
        else:
            return Recommendation(
                category="distribution",
                text="Return distribution is approximately normal.",
                priority=3,
                contributing_metrics={
                    "avg_skewness": avg_skew,
                    "avg_kurtosis": avg_kurt,
                },
            )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run_all(self) -> list[Recommendation]:
        """Generate all recommendations.

        Returns
        -------
        list of Recommendation
            A list of all generated recommendations, sorted by priority.
        """
        logger.info("Generating recommendations...")

        all_recs = [
            self._rec_liquidity(),
            self._rec_execution(),
            self._rec_volatility(),
            self._rec_risk(),
            self._rec_tail_risk(),
            self._rec_distribution(),
            self._rec_market_conditions(),
        ]

        # Filter out None recommendations
        recs = [r for r in all_recs if r is not None]

        # Sort by priority (1 = highest)
        recs.sort(key=lambda r: r.priority)

        self._recommendations = recs
        return recs

    def summary(self) -> dict[str, Any]:
        """Return a summary of the recommendations.

        If :meth:`run_all` has not been called yet, it will be called
        automatically.

        Returns
        -------
        dict
            A dictionary with recommendation count and list.
        """
        if not self._recommendations:
            self.run_all()
        return {
            "count": len(self._recommendations),
            "recommendations": [r.to_dict() for r in self._recommendations],
        }

    def results(self) -> list[Recommendation]:
        """Return the full list of recommendations.

        If :meth:`run_all` has not been called yet, it will be called
        automatically.

        Returns
        -------
        list of Recommendation
            The full list of recommendations.
        """
        if not self._recommendations:
            self.run_all()
        return self._recommendations
