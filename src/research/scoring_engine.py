"""Scoring engine for QuantLab.

This module provides the :class:`ScoringEngine` class, which aggregates
every analysis into standardized scores from 0-100 for:

- **Liquidity**
- **Volatility**
- **Risk**
- **Market Quality**
- **Execution Quality**
- **Statistical Stability**

It also calculates an overall QuantLab Research Score.

Typical usage::

    from research.scoring_engine import ScoringEngine

    engine = ScoringEngine(
        df=df_metrics,
        statistical_result=stat_result,
        probability_result=prob_result,
        risk_result=risk_result,
    )
    score = engine.run_all()
    print(engine.summary())
"""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
from typing import Any, ClassVar

import numpy as np
import pandas as pd
from pandas_utils import as_series, scalar_float

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------


@dataclass
class QuantLabScore:
    """Structured result of a :meth:`ScoringEngine.run_all` call.

    Attributes
    ----------
    liquidity_score : float
        Score from 0-100 for liquidity.
    volatility_score : float
        Score from 0-100 for volatility.
    risk_score : float
        Score from 0-100 for risk.
    market_quality_score : float
        Score from 0-100 for market quality.
    execution_quality_score : float
        Score from 0-100 for execution quality.
    statistical_stability_score : float
        Score from 0-100 for statistical stability.
    overall_score : float
        The overall QuantLab Research Score (0-100).
    notes : list of str
        Human-readable notes about the analysis.
    """

    liquidity_score: float = 0.0
    volatility_score: float = 0.0
    risk_score: float = 0.0
    market_quality_score: float = 0.0
    execution_quality_score: float = 0.0
    statistical_stability_score: float = 0.0
    overall_score: float = 0.0
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Convert the score to a plain dictionary.

        Returns
        -------
        dict
            A dictionary representation of the score.
        """
        return {
            "liquidity_score": self.liquidity_score,
            "volatility_score": self.volatility_score,
            "risk_score": self.risk_score,
            "market_quality_score": self.market_quality_score,
            "execution_quality_score": self.execution_quality_score,
            "statistical_stability_score": self.statistical_stability_score,
            "overall_score": self.overall_score,
            "notes": self.notes,
        }


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------


class ScoringEngine:
    """Aggregate all analyses into standardized 0-100 scores.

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
    """

    # Weights for each dimension in the overall score
    _DIMENSION_WEIGHTS: ClassVar[dict[str, float]] = {
        "liquidity": 0.15,
        "volatility": 0.15,
        "risk": 0.20,
        "market_quality": 0.15,
        "execution_quality": 0.15,
        "statistical_stability": 0.20,
    }

    def __init__(
        self,
        df: pd.DataFrame | None = None,
        statistical_result: Any = None,
        probability_result: Any = None,
        risk_result: Any = None,
    ) -> None:
        self.df = df
        self.statistical_result = statistical_result
        self.probability_result = probability_result
        self.risk_result = risk_result
        self._result: QuantLabScore | None = None

    # ------------------------------------------------------------------
    # Scoring helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _normalize_to_100(value: float, min_val: float, max_val: float) -> float:
        """Normalize a value to a 0-100 scale.

        Parameters
        ----------
        value : float
            The value to normalize.
        min_val : float
            The minimum expected value.
        max_val : float
            The maximum expected value.

        Returns
        -------
        float
            A score from 0 to 100.
        """
        if max_val == min_val:
            return 50.0
        score = (value - min_val) / (max_val - min_val) * 100
        return float(np.clip(score, 0, 100))

    # ------------------------------------------------------------------
    # Individual scorers
    # ------------------------------------------------------------------

    def _score_liquidity(self) -> float:
        """Score liquidity from 0-100.

        Higher liquidity score = better liquidity.
        """
        if self.df is None or "liquidity_score" not in self.df.columns:
            return 50.0

        avg_liq = scalar_float(as_series(self.df["liquidity_score"]).mean())
        # liquidity_score is already 0-100
        return float(np.clip(avg_liq, 0, 100))

    def _score_volatility(self) -> float:
        """Score volatility from 0-100.

        Lower volatility = higher score (less risk).
        """
        if self.df is None or "rolling_volatility" not in self.df.columns:
            if self.risk_result is not None:
                vol = self.risk_result.historical_volatility
                if not np.isnan(vol):
                    # Annualized vol: 0.1 = 10% is moderate
                    return float(np.clip(100 * (1 - min(vol / 0.3, 1.0)), 0, 100))
            return 50.0

        avg_vol = scalar_float(as_series(self.df["rolling_volatility"]).mean())
        # Normalize: 0 = perfect, 0.05 = moderate, 0.2+ = high
        return float(np.clip(100 * (1 - min(avg_vol / 0.1, 1.0)), 0, 100))

    def _score_risk(self) -> float:
        """Score risk from 0-100.

        Lower risk = higher score.
        """
        if self.risk_result is None:
            return 50.0

        max_dd = self.risk_result.max_drawdown
        vol = self.risk_result.historical_volatility

        # Combine max drawdown and volatility into a risk score
        # Lower drawdown and volatility = higher score
        dd_score = 100 * (1 - min(abs(max_dd) / 0.2, 1.0)) if max_dd != 0 else 100
        vol_score = 100 * (1 - min(vol / 0.3, 1.0)) if not np.isnan(vol) else 50

        return float(np.clip(0.6 * dd_score + 0.4 * vol_score, 0, 100))

    def _score_market_quality(self) -> float:
        """Score market quality from 0-100.

        Based on order book balance, spread, and net order flow.
        """
        if self.df is None:
            return 50.0

        scores = []

        # Order book imbalance (closer to 0 = better)
        if "order_book_imbalance" in self.df.columns:
            avg_imbalance = scalar_float(as_series(self.df["order_book_imbalance"]).abs().mean())
            imbalance_score = 100 * (1 - min(avg_imbalance / 0.5, 1.0))
            scores.append(imbalance_score)

        # Spread (lower = better)
        if "spread" in self.df.columns:
            avg_spread = scalar_float(as_series(self.df["spread"]).mean())
            spread_score = 100 * (1 - min(avg_spread / 10.0, 1.0))
            scores.append(spread_score)

        # Net order flow (closer to 0 = more balanced)
        if "net_order_flow" in self.df.columns:
            avg_flow = scalar_float(as_series(self.df["net_order_flow"]).abs().mean())
            flow_score = 100 * (1 - min(avg_flow / 1000.0, 1.0))
            scores.append(flow_score)

        if not scores:
            return 50.0

        return float(np.mean(scores))

    def _score_execution_quality(self) -> float:
        """Score execution quality from 0-100.

        Based on spread and buy/sell ratio.
        """
        if self.df is None:
            return 50.0

        scores = []

        # Spread (lower = better execution)
        if "spread" in self.df.columns:
            avg_spread = scalar_float(as_series(self.df["spread"]).mean())
            spread_score = 100 * (1 - min(avg_spread / 10.0, 1.0))
            scores.append(spread_score)

        # Buy/sell ratio (closer to 1 = more balanced)
        if "buy_sell_ratio" in self.df.columns:
            avg_ratio = scalar_float(as_series(self.df["buy_sell_ratio"]).mean())
            ratio_score = 100 * (1 - min(abs(avg_ratio - 1.0) / 2.0, 1.0))
            scores.append(ratio_score)

        if not scores:
            return 50.0

        return float(np.mean(scores))

    def _score_statistical_stability(self) -> float:
        """Score statistical stability from 0-100.

        Based on skewness, kurtosis, and autocorrelation.
        """
        if self.statistical_result is None:
            return 50.0

        scores = []

        # Skewness (closer to 0 = more stable)
        if self.statistical_result.skewness:
            avg_skew = float(np.mean(list(self.statistical_result.skewness.values())))
            skew_score = 100 * (1 - min(abs(avg_skew) / 2.0, 1.0))
            scores.append(skew_score)

        # Kurtosis (closer to 0 = more stable)
        if self.statistical_result.kurtosis:
            avg_kurt = float(np.mean(list(self.statistical_result.kurtosis.values())))
            kurt_score = 100 * (1 - min(abs(avg_kurt) / 10.0, 1.0))
            scores.append(kurt_score)

        # Autocorrelation (closer to 0 = more stable)
        if self.statistical_result.autocorrelation:
            avg_autocorr = float(np.mean(list(self.statistical_result.autocorrelation.values())))
            autocorr_score = 100 * (1 - min(abs(avg_autocorr) / 0.5, 1.0))
            scores.append(autocorr_score)

        if not scores:
            return 50.0

        return float(np.mean(scores))

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run_all(self) -> QuantLabScore:
        """Compute all scores and the overall QuantLab Research Score.

        Returns
        -------
        QuantLabScore
            A structured result containing all dimension scores and the
            overall score.
        """
        logger.info("Computing QuantLab Research Scores...")

        liquidity = self._score_liquidity()
        volatility = self._score_volatility()
        risk = self._score_risk()
        market_quality = self._score_market_quality()
        execution_quality = self._score_execution_quality()
        statistical_stability = self._score_statistical_stability()

        # Overall score: weighted average of all dimensions
        overall = (
            liquidity * self._DIMENSION_WEIGHTS["liquidity"]
            + volatility * self._DIMENSION_WEIGHTS["volatility"]
            + risk * self._DIMENSION_WEIGHTS["risk"]
            + market_quality * self._DIMENSION_WEIGHTS["market_quality"]
            + execution_quality * self._DIMENSION_WEIGHTS["execution_quality"]
            + statistical_stability * self._DIMENSION_WEIGHTS["statistical_stability"]
        )

        result = QuantLabScore(
            liquidity_score=liquidity,
            volatility_score=volatility,
            risk_score=risk,
            market_quality_score=market_quality,
            execution_quality_score=execution_quality,
            statistical_stability_score=statistical_stability,
            overall_score=float(overall),
        )
        self._result = result
        return result

    def summary(self) -> dict[str, Any]:
        """Return a summary of the scores.

        If :meth:`run_all` has not been called yet, it will be called
        automatically.

        Returns
        -------
        dict
            A dictionary with all dimension scores and the overall score.
        """
        if self._result is None:
            self.run_all()
        if self._result is None:
            raise RuntimeError("Analysis result is unavailable; run_all() may have failed.")
        return {
            "Liquidity": self._result.liquidity_score,
            "Volatility": self._result.volatility_score,
            "Risk": self._result.risk_score,
            "Market Quality": self._result.market_quality_score,
            "Execution Quality": self._result.execution_quality_score,
            "Statistical Stability": self._result.statistical_stability_score,
            "Overall Score": self._result.overall_score,
            "Notes": self._result.notes,
        }

    def results(self) -> QuantLabScore:
        """Return the full score results.

        If :meth:`run_all` has not been called yet, it will be called
        automatically.

        Returns
        -------
        QuantLabScore
            The full structured result.
        """
        if self._result is None:
            self.run_all()
        if self._result is None:
            raise RuntimeError("Analysis result is unavailable; run_all() may have failed.")
        return self._result
