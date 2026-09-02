"""Risk analysis engine for QuantLab.

This module provides the :class:`RiskEngine` class, which computes
risk metrics from a series of returns:

- **Drawdown** — the peak-to-trough decline of cumulative returns.
- **Sortino** — return per unit of downside risk.
- **Calmar** — return per unit of maximum drawdown.
- **Beta** — systematic risk relative to a benchmark.
- **Historical Volatility** — annualized standard deviation of returns.
- **Tracking Error** — annualized standard deviation of active returns.

Typical usage::

    from math_engine.risk_engine import RiskEngine

    engine = RiskEngine(returns, benchmark=benchmark_returns)
    result = engine.run_all()
    print(engine.summary())
"""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
from typing import Any

import numpy as np
import pandas as pd
from pandas_utils import scalar_float

from .statistics import covariance

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------


@dataclass
class RiskResult:
    """Structured result of a :meth:`RiskEngine.run_all` call.

    Attributes
    ----------
    max_drawdown : float
        The maximum peak-to-trough decline of cumulative returns.
        A negative number (e.g. -0.2 means a 20% drawdown).
    sortino_ratio : float
        The Sortino ratio (return per unit of downside risk).
    calmar_ratio : float
        The Calmar ratio (return per unit of maximum drawdown).
    beta : float
        The beta coefficient (systematic risk relative to benchmark).
        ``NaN`` if no benchmark is provided.
    historical_volatility : float
        The annualized standard deviation of returns.
    tracking_error : float
        The annualized standard deviation of active returns
        (returns - benchmark).  ``NaN`` if no benchmark is provided.
    drawdown_series : pandas.Series
        The drawdown at each time step.
    notes : list of str
        Human-readable notes about the analysis.
    """

    max_drawdown: float = float("nan")
    sortino_ratio: float = float("nan")
    calmar_ratio: float = float("nan")
    beta: float = float("nan")
    historical_volatility: float = float("nan")
    tracking_error: float = float("nan")
    drawdown_series: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Convert the result to a plain dictionary.

        Returns
        -------
        dict
            A dictionary representation of the risk result.
        """
        return {
            "max_drawdown": self.max_drawdown,
            "sortino_ratio": self.sortino_ratio,
            "calmar_ratio": self.calmar_ratio,
            "beta": self.beta,
            "historical_volatility": self.historical_volatility,
            "tracking_error": self.tracking_error,
            "drawdown_series": self.drawdown_series.to_dict(),
            "notes": self.notes,
        }


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------


class RiskEngine:
    """Compute risk metrics from a returns series.

    Parameters
    ----------
    returns : pandas.Series
        A series of returns (e.g. daily or minute-level).
    benchmark : pandas.Series, optional
        A series of benchmark returns for Beta and Tracking Error
        calculations.  If ``None``, Beta and Tracking Error will be
        ``NaN``.
    periods_per_year : int, optional
        Number of periods per year for annualization (e.g. 252 for
        daily, 390 for minute-level), by default 252.
    risk_free_rate : float, optional
        The risk-free rate (annualized), by default 0.0.

    Attributes
    ----------
    returns : pandas.Series
        The cleaned (NaN-dropped) returns series.
    benchmark : pandas.Series or None
        The cleaned benchmark returns series, or ``None``.
    periods_per_year : int
        The number of periods per year for annualization.
    risk_free_rate : float
        The annualized risk-free rate.

    Examples
    --------
    >>> from math_engine.risk_engine import RiskEngine
    >>> engine = RiskEngine(returns, benchmark=benchmark_returns)
    >>> result = engine.run_all()
    >>> print(engine.summary())
    """

    def __init__(
        self,
        returns: pd.Series,
        benchmark: pd.Series | None = None,
        periods_per_year: int = 252,
        risk_free_rate: float = 0.0,
    ) -> None:
        self.returns: pd.Series = returns.dropna()
        self.benchmark: pd.Series | None = benchmark.dropna() if benchmark is not None else None
        self.periods_per_year: int = periods_per_year
        self.risk_free_rate: float = risk_free_rate
        self._result: RiskResult | None = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run_all(self) -> RiskResult:
        """Run all risk analyses and return the result.

        Computes drawdown, Sortino ratio, Calmar ratio, Beta,
        historical volatility, and tracking error in a single pass.

        Returns
        -------
        RiskResult
            A structured result containing all computed risk metrics.
        """
        logger.info(
            "Running risk analysis on %d returns (periods_per_year=%d, risk_free_rate=%.4f)",
            len(self.returns),
            self.periods_per_year,
            self.risk_free_rate,
        )

        if len(self.returns) == 0:
            return RiskResult(
                notes=["No returns data available for analysis."],
            )

        # --- Drawdown ---------------------------------------------------
        # Cumulative returns: (1 + r).cumprod()
        cumulative = (1 + self.returns).cumprod()
        running_max = cumulative.cummax()
        drawdown_series = (cumulative - running_max) / running_max
        max_drawdown = float(drawdown_series.min())

        # --- Sortino Ratio ----------------------------------------------
        # Sortino = (mean_return - risk_free_rate) / downside_deviation
        # Downside deviation uses only returns below the risk-free rate.
        mar = self.risk_free_rate / self.periods_per_year
        excess = self.returns - mar
        downside = excess[excess < 0]
        downside_deviation = float(np.sqrt((downside**2).mean())) if len(downside) > 0 else 0.0

        if downside_deviation > 0:
            sortino_ratio = float((self.returns.mean() - mar) / downside_deviation)
        else:
            sortino_ratio = float("inf")

        # --- Calmar Ratio -----------------------------------------------
        # Calmar = (mean_return - risk_free_rate) / |max_drawdown|
        if max_drawdown != 0:
            calmar_ratio = float((self.returns.mean() - mar) / abs(max_drawdown))
        else:
            calmar_ratio = float("inf")

        # --- Beta -------------------------------------------------------
        # Beta = Cov(returns, benchmark) / Var(benchmark)
        beta = float("nan")
        if self.benchmark is not None and len(self.benchmark) > 0:
            # Align the two series on common indices
            aligned = pd.concat([self.returns, self.benchmark], axis=1, join="inner")
            if len(aligned) > 1:
                r = aligned.iloc[:, 0]
                b = aligned.iloc[:, 1]
                cov_rb = scalar_float(covariance(r, b))
                var_b = float(b.var())
                if var_b > 0:
                    beta = cov_rb / var_b

        # --- Historical Volatility --------------------------------------
        # Annualized standard deviation of returns
        historical_volatility = float(self.returns.std() * np.sqrt(self.periods_per_year))

        # --- Tracking Error ---------------------------------------------
        # Annualized standard deviation of active returns
        tracking_error = float("nan")
        if self.benchmark is not None and len(self.benchmark) > 0:
            aligned = pd.concat([self.returns, self.benchmark], axis=1, join="inner")
            if len(aligned) > 1:
                r = aligned.iloc[:, 0]
                b = aligned.iloc[:, 1]
                active_returns = r - b
                tracking_error = float(active_returns.std() * np.sqrt(self.periods_per_year))

        result = RiskResult(
            max_drawdown=max_drawdown,
            sortino_ratio=sortino_ratio,
            calmar_ratio=calmar_ratio,
            beta=beta,
            historical_volatility=historical_volatility,
            tracking_error=tracking_error,
            drawdown_series=drawdown_series,
        )
        self._result = result
        return result

    def summary(self) -> dict[str, Any]:
        """Return a summary of the risk analysis results.

        If :meth:`run_all` has not been called yet, it will be called
        automatically.

        Returns
        -------
        dict
            A dictionary with max drawdown, Sortino ratio, Calmar
            ratio, beta, historical volatility, and tracking error.
        """
        if self._result is None:
            self.run_all()
        if self._result is None:
            raise RuntimeError("Analysis result is unavailable; run_all() may have failed.")
        return {
            "Max Drawdown": self._result.max_drawdown,
            "Sortino Ratio": self._result.sortino_ratio,
            "Calmar Ratio": self._result.calmar_ratio,
            "Beta": self._result.beta,
            "Historical Volatility": self._result.historical_volatility,
            "Tracking Error": self._result.tracking_error,
        }

    def results(self) -> RiskResult:
        """Return the full risk analysis results.

        If :meth:`run_all` has not been called yet, it will be called
        automatically.

        Returns
        -------
        RiskResult
            The full structured result.
        """
        if self._result is None:
            self.run_all()
        if self._result is None:
            raise RuntimeError("Analysis result is unavailable; run_all() may have failed.")
        return self._result
