"""Research signal engine for QuantLab.

This module provides the :class:`SignalEngine` class, which combines
outputs from the Math Engine, Time Series Engine, Probability Engine,
Risk Engine, and Market Microstructure Engine into research signals.
Each signal includes a confidence score, explanation, contributing
metrics, supporting evidence, signal direction, and signal strength.

Typical usage::

    from research.signal_engine import SignalEngine

    engine = SignalEngine(
        statistical_result=stat_result,
        probability_result=prob_result,
        risk_result=risk_result,
        df=df_metrics,
        time_series_result=ts_result,
        math_engine_result=math_result,
    )
    signals = engine.run_all()
    for signal in signals:
        print(signal.direction, signal.strength, signal.confidence)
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
# Signal dataclass
# ---------------------------------------------------------------------------


@dataclass
class ResearchSignal:
    """A single research signal combining multiple analysis dimensions.

    Attributes
    ----------
    name : str
        The name of the signal (e.g. ``"volatility_regime"``).
    direction : str
        The direction of the signal: ``"positive"``, ``"negative"``,
        or ``"neutral"``.
    strength : float
        The strength of the signal, normalized to [0, 1].
    confidence : float
        A heuristic reliability weight for the signal, in [0, 1].

        .. note::
            This is **not** a statistically estimated or backtested
            predictive accuracy. Signal confidences are fixed,
            rule-based weights assigned per signal type; they express
            how much the engine trusts the underlying rule, not any
            measured forecasting performance.
    explanation : str
        A human-readable explanation of the signal.
    contributing_metrics : dict
        Mapping from metric name to its value that contributed to the
        signal.
    supporting_evidence : list of str
        A list of strings providing additional evidence that supports
        the signal's conclusion.
    """

    name: str = ""
    direction: str = "neutral"
    strength: float = 0.0
    confidence: float = 0.0
    explanation: str = ""
    contributing_metrics: dict[str, Any] = field(default_factory=dict)
    supporting_evidence: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Convert the signal to a plain dictionary.

        Returns
        -------
        dict
            A dictionary representation of the signal.
        """
        return {
            "name": self.name,
            "direction": self.direction,
            "strength": self.strength,
            "confidence": self.confidence,
            "explanation": self.explanation,
            "contributing_metrics": self.contributing_metrics,
            "supporting_evidence": self.supporting_evidence,
        }


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------


class SignalEngine:
    """Combine outputs from all analysis engines into research signals.

    The signal engine integrates results from the Math Engine (statistical
    analysis), Time Series Engine, Probability Engine, Risk Engine, and
    Market Microstructure Engine (via the enriched DataFrame) to produce
    actionable research signals.

    Parameters
    ----------
    statistical_result : object, optional
        The result from :meth:`StatisticalEngine.run` or
        :meth:`StatisticalEngine.run_from_plan`.
    probability_result : object, optional
        The result from :meth:`ProbabilityEngine.run_all`.
    risk_result : object, optional
        The result from :meth:`RiskEngine.run_all`.
    df : pandas.DataFrame, optional
        The enriched DataFrame (output of
        :func:`metrics.calculate_all_metrics`).
    time_series_result : object, optional
        The result from :meth:`TimeSeriesEngine.run`.
    math_engine_result : dict, optional
        The results from :meth:`MathEngine.run` — a mapping from
        analysis name to :class:`~math_engine.result.MathResult`.

    Attributes
    ----------
    statistical_result : object or None
        The statistical analysis result.
    probability_result : object or None
        The probability analysis result.
    risk_result : object or None
        The risk analysis result.
    df : pandas.DataFrame or None
        The enriched DataFrame.
    time_series_result : object or None
        The time-series analysis result.
    math_engine_result : dict or None
        The math engine results.
    """

    def __init__(
        self,
        statistical_result: Any = None,
        probability_result: Any = None,
        risk_result: Any = None,
        df: pd.DataFrame | None = None,
        time_series_result: Any = None,
        math_engine_result: Any = None,
    ) -> None:
        self.statistical_result = statistical_result
        self.probability_result = probability_result
        self.risk_result = risk_result
        self.df = df
        self.time_series_result = time_series_result
        self.math_engine_result = math_engine_result
        self._signals: list[ResearchSignal] = []

    # ------------------------------------------------------------------
    # Signal generators
    # ------------------------------------------------------------------

    def _signal_volatility_regime(self) -> ResearchSignal:
        """Generate a volatility regime signal from statistical results."""
        if self.statistical_result is None:
            return self._empty_signal("volatility_regime")

        vol = self.statistical_result.rolling_variance
        if vol.empty:
            return self._empty_signal("volatility_regime")

        # Use the last available rolling variance value
        latest_vol = vol.iloc[-1].mean()
        overall_vol = vol.stack().mean()

        evidence: list[str] = []

        if latest_vol > overall_vol * 1.2:
            direction = "positive"
            strength = min(1.0, (latest_vol / overall_vol - 1.0) / 2.0)
            explanation = f"Volatility is elevated ({latest_vol:.6f} vs average {overall_vol:.6f})."
            evidence.append(
                f"Latest rolling variance ({latest_vol:.6f}) is "
                f"{latest_vol / overall_vol:.1f}x the historical average."
            )
        elif latest_vol < overall_vol * 0.8:
            direction = "negative"
            strength = min(1.0, (1.0 - latest_vol / overall_vol) / 2.0)
            explanation = f"Volatility is subdued ({latest_vol:.6f} vs average {overall_vol:.6f})."
            evidence.append(
                f"Latest rolling variance ({latest_vol:.6f}) is "
                f"{latest_vol / overall_vol:.1f}x the historical average."
            )
        else:
            direction = "neutral"
            strength = 0.0
            explanation = f"Volatility is stable ({latest_vol:.6f} vs average {overall_vol:.6f})."
            evidence.append(
                f"Latest rolling variance ({latest_vol:.6f}) is "
                f"within normal range of the historical average."
            )

        # Augment with risk engine volatility if available
        if self.risk_result is not None:
            hist_vol = self.risk_result.historical_volatility
            if not np.isnan(hist_vol):
                evidence.append(f"Historical volatility (annualized) is {hist_vol:.4f}.")

        return ResearchSignal(
            name="volatility_regime",
            direction=direction,
            strength=strength,
            confidence=0.8,
            explanation=explanation,
            contributing_metrics={
                "latest_rolling_variance": float(latest_vol),
                "average_rolling_variance": float(overall_vol),
            },
            supporting_evidence=evidence,
        )

    def _signal_risk_level(self) -> ResearchSignal:
        """Generate a risk level signal from risk results."""
        if self.risk_result is None:
            return self._empty_signal("risk_level")

        max_dd = self.risk_result.max_drawdown
        vol = self.risk_result.historical_volatility

        evidence: list[str] = []

        if max_dd < -0.1 or vol > 0.3:
            direction = "negative"
            strength = min(1.0, abs(max_dd) / 0.2 + vol / 0.5)
            explanation = f"Risk is elevated (max drawdown={max_dd:.4f}, historical vol={vol:.4f})."
            evidence.append(f"Max drawdown of {max_dd:.4f} exceeds the -10% threshold.")
            if vol > 0.3:
                evidence.append(f"Historical volatility of {vol:.4f} exceeds the 30% threshold.")
        elif max_dd > -0.02 and vol < 0.1:
            direction = "positive"
            strength = min(1.0, 1.0 - abs(max_dd) / 0.02)
            explanation = f"Risk is low (max drawdown={max_dd:.4f}, historical vol={vol:.4f})."
            evidence.append(f"Max drawdown of {max_dd:.4f} is within the -2% threshold.")
            evidence.append(f"Historical volatility of {vol:.4f} is below the 10% threshold.")
        else:
            direction = "neutral"
            strength = 0.0
            explanation = f"Risk is moderate (max drawdown={max_dd:.4f}, historical vol={vol:.4f})."
            evidence.append(f"Max drawdown of {max_dd:.4f} is between -2% and -10%.")
            evidence.append(f"Historical volatility of {vol:.4f} is between 10% and 30%.")

        # Augment with probability engine VaR if available
        if self.probability_result is not None:
            var = self.probability_result.var
            if not np.isnan(var):
                evidence.append(
                    f"Value at Risk (VaR) at "
                    f"{self.probability_result.confidence_level:.0%} "
                    f"confidence is {var:.6f}."
                )

        return ResearchSignal(
            name="risk_level",
            direction=direction,
            strength=strength,
            confidence=0.85,
            explanation=explanation,
            contributing_metrics={
                "max_drawdown": float(max_dd),
                "historical_volatility": float(vol),
            },
            supporting_evidence=evidence,
        )

    def _signal_tail_risk(self) -> ResearchSignal:
        """Generate a tail risk signal from probability results."""
        if self.probability_result is None:
            return self._empty_signal("tail_risk")

        var = self.probability_result.var
        cvar = self.probability_result.cvar

        evidence: list[str] = []

        if cvar < var * 1.5:
            direction = "negative"
            strength = min(1.0, abs(cvar / var) / 3.0)
            explanation = f"Tail risk is elevated (VaR={var:.6f}, CVaR={cvar:.6f})."
            evidence.append(
                f"CVaR ({cvar:.6f}) is {cvar / var:.2f}x VaR ({var:.6f}), "
                f"indicating severe tail losses."
            )
        elif cvar > var * 1.1:
            direction = "positive"
            strength = min(1.0, 1.0 - abs(cvar / var) / 2.0)
            explanation = f"Tail risk is contained (VaR={var:.6f}, CVaR={cvar:.6f})."
            evidence.append(
                f"CVaR ({cvar:.6f}) is close to VaR ({var:.6f}), indicating well-behaved tails."
            )
        else:
            direction = "neutral"
            strength = 0.0
            explanation = f"Tail risk is moderate (VaR={var:.6f}, CVaR={cvar:.6f})."
            evidence.append(f"CVaR ({cvar:.6f}) is {cvar / var:.2f}x VaR ({var:.6f}).")

        # Augment with confidence interval if available
        if self.probability_result.ci_lower is not None:
            ci_lower = self.probability_result.ci_lower
            ci_upper = self.probability_result.ci_upper
            evidence.append(f"Bootstrap 95% CI for mean return: [{ci_lower:.6f}, {ci_upper:.6f}].")

        return ResearchSignal(
            name="tail_risk",
            direction=direction,
            strength=strength,
            confidence=0.75,
            explanation=explanation,
            contributing_metrics={
                "var": float(var),
                "cvar": float(cvar),
            },
            supporting_evidence=evidence,
        )

    def _signal_market_microstructure(self) -> ResearchSignal:
        """Generate a market microstructure signal from the DataFrame."""
        if self.df is None or self.df.empty:
            return self._empty_signal("market_microstructure")

        metrics: dict[str, Any] = {}
        explanation_parts: list[str] = []
        evidence: list[str] = []

        # Liquidity score
        if "liquidity_score" in self.df.columns:
            avg_liq = scalar_float(as_series(self.df["liquidity_score"]).mean())
            metrics["avg_liquidity_score"] = avg_liq
            if avg_liq > 70:
                explanation_parts.append(f"Liquidity is high (score={avg_liq:.1f}/100).")
                evidence.append(
                    f"Average liquidity score of {avg_liq:.1f} exceeds the 70 threshold."
                )
            elif avg_liq < 30:
                explanation_parts.append(f"Liquidity is low (score={avg_liq:.1f}/100).")
                evidence.append(
                    f"Average liquidity score of {avg_liq:.1f} is below the 30 threshold."
                )
            else:
                explanation_parts.append(f"Liquidity is moderate (score={avg_liq:.1f}/100).")
                evidence.append(
                    f"Average liquidity score of {avg_liq:.1f} is within the normal range."
                )

        # Spread
        if "spread" in self.df.columns:
            avg_spread = scalar_float(as_series(self.df["spread"]).mean())
            metrics["avg_spread"] = avg_spread
            if avg_spread < 1.0:
                explanation_parts.append(f"Execution costs are low (avg spread={avg_spread:.4f}).")
                evidence.append(f"Average spread of {avg_spread:.4f} is below 1.0.")
            elif avg_spread > 5.0:
                explanation_parts.append(f"Execution costs are high (avg spread={avg_spread:.4f}).")
                evidence.append(f"Average spread of {avg_spread:.4f} exceeds 5.0.")
            else:
                explanation_parts.append(
                    f"Execution costs are moderate (avg spread={avg_spread:.4f})."
                )
                evidence.append(f"Average spread of {avg_spread:.4f} is within normal range.")

        # Order book imbalance
        if "order_book_imbalance" in self.df.columns:
            avg_imbalance = scalar_float(as_series(self.df["order_book_imbalance"]).mean())
            metrics["avg_order_book_imbalance"] = avg_imbalance
            if abs(avg_imbalance) > 0.1:
                explanation_parts.append(f"Order book is imbalanced (avg={avg_imbalance:.4f}).")
                evidence.append(
                    f"Average order book imbalance of {avg_imbalance:.4f} "
                    f"exceeds the 0.1 threshold."
                )
            else:
                explanation_parts.append(f"Order book is balanced (avg={avg_imbalance:.4f}).")
                evidence.append(
                    f"Average order book imbalance of {avg_imbalance:.4f} "
                    f"is within the balanced range."
                )

        # Net order flow
        if "net_order_flow" in self.df.columns:
            avg_flow = scalar_float(as_series(self.df["net_order_flow"]).mean())
            metrics["avg_net_order_flow"] = avg_flow
            evidence.append(f"Average net order flow is {avg_flow:.2f}.")

        # Buy/sell ratio
        if "buy_sell_ratio" in self.df.columns:
            avg_ratio = scalar_float(as_series(self.df["buy_sell_ratio"]).mean())
            metrics["avg_buy_sell_ratio"] = avg_ratio
            evidence.append(f"Average buy/sell ratio is {avg_ratio:.4f}.")

        if not explanation_parts:
            return self._empty_signal("market_microstructure")

        explanation = " ".join(explanation_parts)

        # Determine direction based on liquidity and spread
        if "avg_liquidity_score" in metrics and "avg_spread" in metrics:
            if metrics["avg_liquidity_score"] > 70 and metrics["avg_spread"] < 1.0:
                direction = "positive"
                strength = 0.8
            elif metrics["avg_liquidity_score"] < 30 and metrics["avg_spread"] > 5.0:
                direction = "negative"
                strength = 0.8
            else:
                direction = "neutral"
                strength = 0.4
        else:
            direction = "neutral"
            strength = 0.5

        return ResearchSignal(
            name="market_microstructure",
            direction=direction,
            strength=strength,
            confidence=0.9,
            explanation=explanation,
            contributing_metrics=metrics,
            supporting_evidence=evidence,
        )

    def _signal_distribution_shape(self) -> ResearchSignal:
        """Generate a distribution shape signal from statistical results."""
        if self.statistical_result is None:
            return self._empty_signal("distribution_shape")

        skew = self.statistical_result.skewness
        kurt = self.statistical_result.kurtosis

        if not skew:
            return self._empty_signal("distribution_shape")

        # Average skewness and kurtosis across columns
        avg_skew = float(np.mean(list(skew.values())))
        avg_kurt = float(np.mean(list(kurt.values())))

        evidence: list[str] = []

        if abs(avg_skew) > 1.0 or avg_kurt > 3.0:
            direction = "negative"
            strength = min(1.0, (abs(avg_skew) + avg_kurt) / 5.0)
            explanation = (
                f"Distribution is non-normal (skew={avg_skew:.4f}, kurtosis={avg_kurt:.4f})."
            )
            if abs(avg_skew) > 1.0:
                evidence.append(
                    f"Skewness of {avg_skew:.4f} exceeds the 1.0 threshold, "
                    f"indicating significant asymmetry."
                )
            if avg_kurt > 3.0:
                evidence.append(
                    f"Kurtosis of {avg_kurt:.4f} exceeds the 3.0 threshold, indicating fat tails."
                )
        elif abs(avg_skew) < 0.5 and avg_kurt < 1.0:
            direction = "positive"
            strength = min(1.0, 1.0 - abs(avg_skew) / 0.5)
            explanation = (
                f"Distribution is near-normal (skew={avg_skew:.4f}, kurtosis={avg_kurt:.4f})."
            )
            evidence.append(f"Skewness of {avg_skew:.4f} is within the ±0.5 range.")
            evidence.append(f"Kurtosis of {avg_kurt:.4f} is below the 1.0 threshold.")
        else:
            direction = "neutral"
            strength = 0.0
            explanation = (
                f"Distribution is moderately normal (skew={avg_skew:.4f}, kurtosis={avg_kurt:.4f})."
            )
            evidence.append(
                f"Skewness of {avg_skew:.4f} and kurtosis of "
                f"{avg_kurt:.4f} indicate moderate deviation from normality."
            )

        # Augment with entropy if available
        if self.statistical_result.entropy:
            avg_entropy = float(np.mean(list(self.statistical_result.entropy.values())))
            evidence.append(f"Average Shannon entropy is {avg_entropy:.4f} bits.")

        return ResearchSignal(
            name="distribution_shape",
            direction=direction,
            strength=strength,
            confidence=0.7,
            explanation=explanation,
            contributing_metrics={
                "avg_skewness": avg_skew,
                "avg_kurtosis": avg_kurt,
            },
            supporting_evidence=evidence,
        )

    def _signal_autocorrelation(self) -> ResearchSignal:
        """Generate an autocorrelation signal from statistical results."""
        if self.statistical_result is None:
            return self._empty_signal("autocorrelation")

        autocorr = self.statistical_result.autocorrelation
        if not autocorr:
            return self._empty_signal("autocorrelation")

        avg_autocorr = float(np.mean(list(autocorr.values())))

        evidence: list[str] = []

        if abs(avg_autocorr) > 0.3:
            direction = "positive"
            strength = min(1.0, abs(avg_autocorr))
            explanation = f"Strong autocorrelation detected (avg={avg_autocorr:.4f})."
            evidence.append(
                f"Average lag-1 autocorrelation of {avg_autocorr:.4f} exceeds the 0.3 threshold."
            )
        elif abs(avg_autocorr) > 0.1:
            direction = "neutral"
            strength = abs(avg_autocorr)
            explanation = f"Moderate autocorrelation detected (avg={avg_autocorr:.4f})."
            evidence.append(
                f"Average lag-1 autocorrelation of {avg_autocorr:.4f} is between 0.1 and 0.3."
            )
        else:
            direction = "neutral"
            strength = 0.0
            explanation = f"Weak autocorrelation (avg={avg_autocorr:.4f})."
            evidence.append(
                f"Average lag-1 autocorrelation of {avg_autocorr:.4f} is below the 0.1 threshold."
            )

        # Augment with time series results if available
        if self.time_series_result is not None:
            ts = self.time_series_result
            if hasattr(ts, "regime_results") and ts.regime_results:
                regime_names = list(ts.regime_results.keys())
                evidence.append(
                    f"Time-series regime detection identified "
                    f"{len(regime_names)} regime(s): "
                    f"{', '.join(regime_names[:5])}."
                )
            if hasattr(ts, "stationarity_results") and ts.stationarity_results:
                stat_names = list(ts.stationarity_results.keys())
                evidence.append(f"Stationarity tests performed: {', '.join(stat_names[:5])}.")

        # Augment with math engine results if available
        if self.math_engine_result is not None:
            math_results = self.math_engine_result
            if isinstance(math_results, dict):
                analysis_names = list(math_results.keys())
                evidence.append(f"Math engine produced {len(analysis_names)} analysis result(s).")

        return ResearchSignal(
            name="autocorrelation",
            direction=direction,
            strength=strength,
            confidence=0.75,
            explanation=explanation,
            contributing_metrics={
                "avg_autocorrelation": avg_autocorr,
            },
            supporting_evidence=evidence,
        )

    @staticmethod
    def _empty_signal(name: str) -> ResearchSignal:
        """Create an empty (neutral) signal."""
        return ResearchSignal(
            name=name,
            direction="neutral",
            strength=0.0,
            confidence=0.0,
            explanation=f"Insufficient data for {name} signal.",
            contributing_metrics={},
            supporting_evidence=[],
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run_all(self) -> list[ResearchSignal]:
        """Generate all research signals.

        Returns
        -------
        list of ResearchSignal
            A list of all generated research signals.
        """
        logger.info("Generating research signals...")

        signals = [
            self._signal_volatility_regime(),
            self._signal_risk_level(),
            self._signal_tail_risk(),
            self._signal_market_microstructure(),
            self._signal_distribution_shape(),
            self._signal_autocorrelation(),
        ]

        self._signals = signals
        return signals

    def summary(self) -> dict[str, Any]:
        """Return a summary of the research signals.

        If :meth:`run_all` has not been called yet, it will be called
        automatically.

        Returns
        -------
        dict
            A dictionary with signal names, directions, strengths, and
            confidence scores.
        """
        if not self._signals:
            self.run_all()
        return {
            "signals": [s.to_dict() for s in self._signals],
            "count": len(self._signals),
            "positive_count": sum(1 for s in self._signals if s.direction == "positive"),
            "negative_count": sum(1 for s in self._signals if s.direction == "negative"),
            "neutral_count": sum(1 for s in self._signals if s.direction == "neutral"),
        }

    def results(self) -> list[ResearchSignal]:
        """Return the full list of research signals.

        If :meth:`run_all` has not been called yet, it will be called
        automatically.

        Returns
        -------
        list of ResearchSignal
            The full list of research signals.
        """
        if not self._signals:
            self.run_all()
        return self._signals
