"""Probability analysis engine for QuantLab.

This module provides the :class:`ProbabilityEngine` class, which
computes probability-based risk metrics from a series of returns:

- **VaR** (Value at Risk) — the maximum loss not exceeded with a given
  confidence level over a given period (historical method).
- **CVaR** (Conditional Value at Risk) — the expected loss given that
  the loss exceeds VaR (historical method).
- **KDE** (Kernel Density Estimation) — a smooth estimate of the
  probability density function of returns.
- **Bootstrap** — resampling with replacement to estimate the
  distribution of the mean return.
- **Confidence Intervals** — confidence intervals for the mean return
  based on the bootstrap distribution.

Typical usage::

    from math_engine.probability_engine import ProbabilityEngine

    engine = ProbabilityEngine(returns, confidence_level=0.95)
    result = engine.run_all()
    print(engine.summary())
"""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------


@dataclass
class ProbabilityResult:
    """Structured result of a :meth:`ProbabilityEngine.run_all` call.

    Attributes
    ----------
    var : float
        Value at Risk at the configured confidence level (historical
        method).  A negative number representing the maximum loss.
    cvar : float
        Conditional Value at Risk (Expected Shortfall) — the average
        loss in the worst ``(1 - confidence_level)`` of cases.
    kde : object or None
        A fitted ``scipy.stats.gaussian_kde`` object, or ``None`` if
        scipy is not available.
    bootstrap_means : numpy.ndarray
        Array of bootstrap sample means.
    ci_lower : float
        Lower bound of the confidence interval for the mean return.
    ci_upper : float
        Upper bound of the confidence interval for the mean return.
    confidence_level : float
        The confidence level used for VaR, CVaR, and CI calculations.
    notes : list of str
        Human-readable notes about the analysis.
    """

    var: float = float("nan")
    cvar: float = float("nan")
    kde: Any = None
    bootstrap_means: np.ndarray = field(default_factory=lambda: np.array([]))
    ci_lower: float = float("nan")
    ci_upper: float = float("nan")
    confidence_level: float = 0.95
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Convert the result to a plain dictionary.

        The ``kde`` object is excluded (not JSON-serializable).

        Returns
        -------
        dict
            A dictionary representation of the probability result.
        """
        return {
            "var": self.var,
            "cvar": self.cvar,
            "ci_lower": self.ci_lower,
            "ci_upper": self.ci_upper,
            "confidence_level": self.confidence_level,
            "bootstrap_means": self.bootstrap_means.tolist(),
            "notes": self.notes,
        }


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------


class ProbabilityEngine:
    """Compute probability-based risk metrics from a returns series.

    Parameters
    ----------
    returns : pandas.Series
        A series of returns (e.g. daily or minute-level).
    confidence_level : float, optional
        The confidence level for VaR, CVaR, and confidence intervals,
        by default 0.95.
    n_bootstrap : int, optional
        Number of bootstrap resamples, by default 1000.

    Attributes
    ----------
    returns : pandas.Series
        The cleaned (NaN-dropped) returns series.
    confidence_level : float
        The confidence level for risk metrics.
    n_bootstrap : int
        The number of bootstrap resamples.

    Examples
    --------
    >>> from math_engine.probability_engine import ProbabilityEngine
    >>> engine = ProbabilityEngine(returns, confidence_level=0.95)
    >>> result = engine.run_all()
    >>> print(engine.summary())
    """

    def __init__(
        self,
        returns: pd.Series,
        confidence_level: float = 0.95,
        n_bootstrap: int = 1000,
    ) -> None:
        self.returns: pd.Series = returns.dropna()
        self.confidence_level: float = confidence_level
        self.n_bootstrap: int = n_bootstrap
        self._result: ProbabilityResult | None = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run_all(self) -> ProbabilityResult:
        """Run all probability analyses and return the result.

        Computes VaR, CVaR, KDE, bootstrap distribution, and
        confidence intervals in a single pass.

        Returns
        -------
        ProbabilityResult
            A structured result containing all computed metrics.
        """
        logger.info(
            "Running probability analysis on %d returns (confidence=%.1f%%, bootstrap=%d)",
            len(self.returns),
            self.confidence_level * 100,
            self.n_bootstrap,
        )

        if len(self.returns) == 0:
            return ProbabilityResult(
                confidence_level=self.confidence_level,
                notes=["No returns data available for analysis."],
            )

        # --- VaR (historical method) ------------------------------------
        # VaR is the (1 - confidence_level) quantile of returns.
        # A negative value means a loss.
        var = float(self.returns.quantile(1 - self.confidence_level))

        # --- CVaR (historical method) -----------------------------------
        # CVaR is the average of returns that are at or below VaR.
        tail_returns = self.returns[self.returns <= var]
        # Fallback: if no returns below VaR, use VaR itself.
        cvar = float(tail_returns.mean()) if len(tail_returns) > 0 else var

        # --- KDE (Kernel Density Estimation) ----------------------------
        kde = None
        notes: list[str] = []
        try:
            from scipy.stats import gaussian_kde

            values = self.returns.to_numpy()
            if len(values) > 1:
                kde = gaussian_kde(values)
            else:
                notes.append("KDE skipped because only one return value is available.")
        except ImportError:
            logger.warning("scipy not available; KDE will be None.")
        except ValueError as exc:
            logger.warning("KDE could not be fitted: %s", exc)
            notes.append(f"KDE skipped: {exc}")

        # --- Bootstrap --------------------------------------------------
        n = len(self.returns)
        bootstrap_means = np.array(
            [self.returns.sample(n=n, replace=True).mean() for _ in range(self.n_bootstrap)]
        )

        # --- Confidence Intervals (for the mean) ------------------------
        alpha = 1 - self.confidence_level
        ci_lower = float(np.percentile(bootstrap_means, (alpha / 2) * 100))
        ci_upper = float(np.percentile(bootstrap_means, (1 - alpha / 2) * 100))

        result = ProbabilityResult(
            var=var,
            cvar=cvar,
            kde=kde,
            bootstrap_means=bootstrap_means,
            ci_lower=ci_lower,
            ci_upper=ci_upper,
            confidence_level=self.confidence_level,
            notes=notes,
        )
        self._result = result
        return result

    def summary(self) -> dict[str, Any]:
        """Return a summary of the probability analysis results.

        If :meth:`run_all` has not been called yet, it will be called
        automatically.

        Returns
        -------
        dict
            A dictionary with VaR, CVaR, confidence interval bounds,
            and the confidence level.
        """
        if self._result is None:
            self.run_all()
        if self._result is None:
            raise RuntimeError("Analysis result is unavailable; run_all() may have failed.")
        return {
            "VaR": self._result.var,
            "CVaR": self._result.cvar,
            "CI Lower": self._result.ci_lower,
            "CI Upper": self._result.ci_upper,
            "Confidence Level": self._result.confidence_level,
        }

    def results(self) -> ProbabilityResult:
        """Return the full probability analysis results.

        If :meth:`run_all` has not been called yet, it will be called
        automatically.

        Returns
        -------
        ProbabilityResult
            The full structured result.
        """
        if self._result is None:
            self.run_all()
        if self._result is None:
            raise RuntimeError("Analysis result is unavailable; run_all() may have failed.")
        return self._result
