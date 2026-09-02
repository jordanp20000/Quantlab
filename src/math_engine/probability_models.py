"""Probability models module for QuantLab.

This module provides reusable probability utilities for quantitative
finance, including distribution functions, kernel density estimation,
bootstrap sampling, confidence intervals, maximum likelihood estimation,
and risk metrics (VaR, CVaR).

All functions return :class:`MathResult` objects.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from .result import MathResult

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Input validation helpers
# ---------------------------------------------------------------------------


def _validate_numeric(data: Any, name: str = "data") -> np.ndarray:
    """Validate and convert input to a 1-D numpy array of floats."""
    if data is None:
        raise ValueError(f"{name} must not be None.")
    if isinstance(data, pd.Series):
        arr = data.to_numpy(dtype=float)
    elif isinstance(data, pd.DataFrame):
        raise TypeError(f"{name} must be a Series, not a DataFrame.")
    else:
        arr = np.asarray(data, dtype=float)
    arr = np.ravel(arr)
    if arr.size == 0:
        raise ValueError(f"{name} must not be empty.")
    return arr


# ---------------------------------------------------------------------------
# Distributions
# ---------------------------------------------------------------------------


def normal_distribution(
    data: Any,
    name: str = "normal_distribution",
) -> MathResult:
    """Fit a normal distribution to the data.

    Parameters
    ----------
    data : array-like
        The input data.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the mean and std of the fitted
        distribution.
    """
    arr = _validate_numeric(data)
    n = arr.size
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1))

    return MathResult(
        analysis_name=name,
        description=(
            "The normal (Gaussian) distribution is a continuous "
            "probability distribution characterized by its mean and "
            "standard deviation."
        ),
        value={"mean": mean, "std": std},
        interpretation=(f"Fitted normal distribution: mean={mean:.4f}, std={std:.4f}"),
        assumptions=[
            "Data is continuous.",
            "Data is approximately normally distributed.",
        ],
        warnings=[] if std > 0 else ["Standard deviation is zero."],
        metadata={"n": n},
        visualization_recommendations=["histogram"],
    )


def student_t_distribution(
    data: Any,
    name: str = "student_t_distribution",
) -> MathResult:
    """Fit a Student's t-distribution to the data.

    The Student's t-distribution is similar to the normal distribution
    but has heavier tails.  It is appropriate for small sample sizes
    or when the population standard deviation is unknown.

    Parameters
    ----------
    data : array-like
        The input data.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the mean, std, and degrees of
        freedom.
    """
    arr = _validate_numeric(data)
    n = arr.size
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1))
    df = n - 1

    return MathResult(
        analysis_name=name,
        description=(
            "The Student's t-distribution is similar to the normal "
            "distribution but has heavier tails.  It is appropriate "
            "for small sample sizes or when the population standard "
            "deviation is unknown."
        ),
        value={"mean": mean, "std": std, "df": df},
        interpretation=(f"Fitted t-distribution: mean={mean:.4f}, std={std:.4f}, df={df}"),
        assumptions=[
            "Data is continuous.",
            "Data is approximately t-distributed.",
        ],
        warnings=[] if std > 0 else ["Standard deviation is zero."],
        metadata={"n": n, "df": df},
        visualization_recommendations=["histogram"],
    )


def log_normal_distribution(
    data: Any,
    name: str = "log_normal_distribution",
) -> MathResult:
    """Fit a log-normal distribution to the data.

    A log-normal distribution is one for which the logarithm of the
    variable is normally distributed.  It is commonly used to model
    stock prices and other positive-valued quantities.

    Parameters
    ----------
    data : array-like
        The input data.  All values must be positive.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the mean and std of the log.
    """
    arr = _validate_numeric(data)
    n = arr.size

    warnings: list[str] = []
    if np.any(arr <= 0):
        warnings.append("Data contains non-positive values; log-normal fit may be invalid.")

    log_arr = np.log(arr[arr > 0]) if np.any(arr > 0) else arr
    mean_log = float(np.mean(log_arr))
    std_log = float(np.std(log_arr, ddof=1)) if len(log_arr) > 1 else 0.0

    return MathResult(
        analysis_name=name,
        description=(
            "A log-normal distribution is one for which the logarithm "
            "of the variable is normally distributed.  Commonly used "
            "to model stock prices."
        ),
        value={"mean_log": mean_log, "std_log": std_log},
        interpretation=(f"Fitted log-normal: mean(log)={mean_log:.4f}, std(log)={std_log:.4f}"),
        assumptions=[
            "Data is positive-valued.",
            "Log of data is normally distributed.",
        ],
        warnings=warnings,
        metadata={"n": n},
        visualization_recommendations=["histogram"],
    )


def poisson_distribution(
    data: Any,
    name: str = "poisson_distribution",
) -> MathResult:
    """Fit a Poisson distribution to the data.

    The Poisson distribution models the number of events occurring in
    a fixed interval of time or space.

    Parameters
    ----------
    data : array-like
        The input data (count data).
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the rate parameter (lambda).
    """
    arr = _validate_numeric(data)
    n = arr.size
    lam = float(np.mean(arr))

    return MathResult(
        analysis_name=name,
        description=(
            "The Poisson distribution models the number of events "
            "occurring in a fixed interval of time or space."
        ),
        value={"lambda": lam},
        interpretation=(f"Fitted Poisson: lambda={lam:.4f}"),
        assumptions=[
            "Data is count data (non-negative integers).",
            "Events occur independently.",
        ],
        warnings=[],
        metadata={"n": n},
        visualization_recommendations=["histogram"],
    )


def exponential_distribution(
    data: Any,
    name: str = "exponential_distribution",
) -> MathResult:
    """Fit an exponential distribution to the data.

    The exponential distribution models the time between events in a
    Poisson process.

    Parameters
    ----------
    data : array-like
        The input data.  All values must be non-negative.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the rate parameter (lambda).
    """
    arr = _validate_numeric(data)
    n = arr.size

    warnings: list[str] = []
    if np.any(arr < 0):
        warnings.append("Data contains negative values; exponential fit may be invalid.")

    mean_val = float(np.mean(arr))
    lam = 1.0 / mean_val if mean_val > 0 else float("inf")

    return MathResult(
        analysis_name=name,
        description=(
            "The exponential distribution models the time between events in a Poisson process."
        ),
        value={"lambda": lam, "mean": mean_val},
        interpretation=(f"Fitted exponential: lambda={lam:.4f}, mean={mean_val:.4f}"),
        assumptions=[
            "Data is non-negative.",
            "Events occur independently at a constant rate.",
        ],
        warnings=warnings,
        metadata={"n": n},
        visualization_recommendations=["histogram"],
    )


# ---------------------------------------------------------------------------
# Methods
# ---------------------------------------------------------------------------


def kernel_density_estimation(
    data: Any,
    bandwidth: float | None = None,
    name: str = "kde",
) -> MathResult:
    """Perform kernel density estimation (KDE).

    KDE estimates the probability density function of a dataset using
    a kernel function (typically Gaussian).

    Parameters
    ----------
    data : array-like
        The input data.
    bandwidth : float, optional
        The bandwidth (smoothing parameter).  If ``None``, uses
        Silverman's rule of thumb.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the KDE grid and density values.
    """
    arr = _validate_numeric(data)
    n = arr.size

    if bandwidth is None:
        # Silverman's rule of thumb
        std = float(np.std(arr, ddof=1)) if n > 1 else 1.0
        bandwidth = 1.06 * std * float(n) ** (-0.2) if std > 0 else 1.0
    bw = bandwidth if bandwidth is not None else 1.0

    # Create a grid of points
    x_min = float(np.min(arr))
    x_max = float(np.max(arr))
    grid = np.linspace(x_min, x_max, 200)

    # Gaussian kernel
    density = np.zeros_like(grid)
    for xi in arr:
        density += np.exp(-0.5 * ((grid - xi) / bw) ** 2)
    density /= n * bw * np.sqrt(2 * np.pi)

    return MathResult(
        analysis_name=name,
        description=(
            "Kernel density estimation (KDE) estimates the probability "
            "density function of a dataset using a kernel function."
        ),
        value={"grid": grid, "density": density, "bandwidth": bw},
        interpretation=(f"KDE with bandwidth={bw:.4f} over {n} points."),
        assumptions=[
            "Data is continuous.",
            "Gaussian kernel is used.",
        ],
        warnings=[],
        metadata={"n": n, "bandwidth": bw},
        visualization_recommendations=["line_chart"],
    )


def empirical_distribution(
    data: Any,
    name: str = "empirical_distribution",
) -> MathResult:
    """Compute the empirical distribution function.

    The empirical distribution function (EDF) is a step function that
    jumps by 1/n at each data point.

    Parameters
    ----------
    data : array-like
        The input data.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the sorted data and cumulative
        probabilities.
    """
    arr = _validate_numeric(data)
    n = arr.size
    sorted_data = np.sort(arr)
    cumulative_probs = np.arange(1, n + 1) / n

    return MathResult(
        analysis_name=name,
        description=(
            "The empirical distribution function (EDF) is a step "
            "function that jumps by 1/n at each data point."
        ),
        value={"sorted_data": sorted_data, "cumulative_probs": cumulative_probs},
        interpretation=(f"Empirical distribution with {n} data points."),
        assumptions=["Data is numeric."],
        warnings=[],
        metadata={"n": n},
        visualization_recommendations=["line_chart"],
    )


def probability_density_function(
    data: Any,
    bins: int = 30,
    name: str = "pdf",
) -> MathResult:
    """Estimate the probability density function.

    Parameters
    ----------
    data : array-like
        The input data.
    bins : int, optional
        Number of histogram bins, by default 30.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the bin edges and densities.
    """
    arr = _validate_numeric(data)
    n = arr.size
    counts, bin_edges = np.histogram(arr, bins=bins, density=True)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

    return MathResult(
        analysis_name=name,
        description=(
            "The probability density function (PDF) describes the "
            "relative likelihood of a random variable taking on a "
            "given value."
        ),
        value={"bin_centers": bin_centers, "density": counts, "bin_edges": bin_edges},
        interpretation=(f"PDF estimated with {bins} bins over {n} data points."),
        assumptions=["Data is continuous."],
        warnings=[],
        metadata={"n": n, "bins": bins},
        visualization_recommendations=["histogram"],
    )


def cumulative_distribution_function(
    data: Any,
    name: str = "cdf",
) -> MathResult:
    """Compute the cumulative distribution function.

    Parameters
    ----------
    data : array-like
        The input data.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the sorted data and cumulative
        probabilities.
    """
    arr = _validate_numeric(data)
    n = arr.size
    sorted_data = np.sort(arr)
    cumulative_probs = np.arange(1, n + 1) / n

    return MathResult(
        analysis_name=name,
        description=(
            "The cumulative distribution function (CDF) gives the "
            "probability that a random variable takes a value less "
            "than or equal to a given value."
        ),
        value={"sorted_data": sorted_data, "cumulative_probs": cumulative_probs},
        interpretation=(f"CDF computed for {n} data points."),
        assumptions=["Data is numeric."],
        warnings=[],
        metadata={"n": n},
        visualization_recommendations=["line_chart"],
    )


def bootstrap_sampling(
    data: Any,
    n_bootstrap: int = 1000,
    statistic: str = "mean",
    confidence_level: float = 0.95,
    name: str = "bootstrap_sampling",
) -> MathResult:
    """Perform bootstrap sampling.

    Bootstrap sampling estimates the sampling distribution of a
    statistic by resampling with replacement.

    Parameters
    ----------
    data : array-like
        The input data.
    n_bootstrap : int, optional
        Number of bootstrap resamples, by default 1000.
    statistic : str, optional
        The statistic to compute: ``"mean"``, ``"median"``, or
        ``"std"``, by default ``"mean"``.
    confidence_level : float, optional
        The confidence level for the confidence interval, by default
        0.95.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the bootstrap statistics and
        confidence interval.
    """
    arr = _validate_numeric(data)
    n = arr.size

    stat_funcs: dict[str, Any] = {
        "mean": np.mean,
        "median": np.median,
        "std": lambda x: np.std(x, ddof=1),
    }

    if statistic not in stat_funcs:
        raise ValueError(f"Unknown statistic '{statistic}'. Use one of: {list(stat_funcs.keys())}")

    rng = np.random.default_rng(seed=42)
    bootstrap_stats = np.array(
        [stat_funcs[statistic](rng.choice(arr, size=n, replace=True)) for _ in range(n_bootstrap)]
    )

    alpha = 1 - confidence_level
    ci_lower = float(np.percentile(bootstrap_stats, alpha / 2 * 100))
    ci_upper = float(np.percentile(bootstrap_stats, (1 - alpha / 2) * 100))

    return MathResult(
        analysis_name=name,
        description=(
            f"Bootstrap sampling estimates the sampling distribution "
            f"of the {statistic} by resampling with replacement."
        ),
        value={
            "bootstrap_stats": bootstrap_stats,
            "ci_lower": ci_lower,
            "ci_upper": ci_upper,
            "confidence_level": confidence_level,
        },
        interpretation=(
            f"Bootstrap {statistic}: {float(np.mean(bootstrap_stats)):.4f} "
            f"(CI: [{ci_lower:.4f}, {ci_upper:.4f}])"
        ),
        assumptions=[
            "Data is i.i.d. (independent and identically distributed).",
            f"Bootstrap samples: {n_bootstrap}.",
        ],
        warnings=[],
        metadata={
            "n": n,
            "n_bootstrap": n_bootstrap,
            "statistic": statistic,
            "confidence_level": confidence_level,
        },
        visualization_recommendations=["histogram"],
    )


def confidence_interval(
    data: Any,
    confidence_level: float = 0.95,
    name: str = "confidence_interval",
) -> MathResult:
    """Compute a confidence interval for the mean.

    Uses the t-distribution for small samples and the normal
    distribution for large samples.

    Parameters
    ----------
    data : array-like
        The input data.
    confidence_level : float, optional
        The confidence level, by default 0.95.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the confidence interval.
    """
    arr = _validate_numeric(data)
    n = arr.size

    if n < 2:
        raise ValueError("Need at least 2 data points for a confidence interval.")

    mean_val = float(np.mean(arr))
    std_val = float(np.std(arr, ddof=1))
    se = std_val / np.sqrt(n)

    # Use t-distribution for small samples
    try:
        from scipy import stats as sp_stats

        t_crit = float(sp_stats.t.ppf((1 + confidence_level) / 2, df=n - 1))
    except ImportError:
        # Fallback: use normal approximation for large samples

        # Approximate t critical value using normal distribution
        # for large n, or use a simple approximation
        t_crit = 1.96 if confidence_level == 0.95 else 1.645
    margin = t_crit * se

    ci_lower = mean_val - margin
    ci_upper = mean_val + margin

    return MathResult(
        analysis_name=name,
        description=(
            "A confidence interval provides a range of values that "
            "is likely to contain the population mean."
        ),
        value={"ci_lower": ci_lower, "ci_upper": ci_upper, "mean": mean_val},
        interpretation=(f"{confidence_level:.0%} CI for mean: [{ci_lower:.4f}, {ci_upper:.4f}]"),
        assumptions=[
            "Data is i.i.d.",
            "Data is approximately normally distributed (or n is large).",
        ],
        warnings=[],
        metadata={
            "n": n,
            "confidence_level": confidence_level,
            "mean": mean_val,
            "std": std_val,
        },
        visualization_recommendations=["histogram"],
    )


def maximum_likelihood_estimation(
    data: Any,
    distribution: str = "normal",
    name: str = "mle",
) -> MathResult:
    """Perform maximum likelihood estimation (MLE).

    Parameters
    ----------
    data : array-like
        The input data.
    distribution : str, optional
        The distribution to fit: ``"normal"`` or ``"exponential"``,
        by default ``"normal"``.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the MLE parameters.
    """
    arr = _validate_numeric(data)
    n = arr.size

    if distribution == "normal":
        mean = float(np.mean(arr))
        std = float(np.std(arr, ddof=0))
        params = {"mean": mean, "std": std}
    elif distribution == "exponential":
        mean_val = float(np.mean(arr))
        lam = 1.0 / mean_val if mean_val > 0 else float("inf")
        params = {"lambda": lam, "mean": mean_val}
    else:
        raise ValueError(f"Unknown distribution '{distribution}'. Use 'normal' or 'exponential'.")

    return MathResult(
        analysis_name=name,
        description=(f"Maximum likelihood estimation (MLE) for the {distribution} distribution."),
        value=params,
        interpretation=(f"MLE parameters for {distribution}: {params}"),
        assumptions=[
            "Data is i.i.d.",
            f"Distribution: {distribution}.",
        ],
        warnings=[],
        metadata={"n": n, "distribution": distribution},
        visualization_recommendations=["histogram"],
    )


# ---------------------------------------------------------------------------
# Risk metrics
# ---------------------------------------------------------------------------


def value_at_risk(
    data: Any,
    confidence_level: float = 0.95,
    name: str = "var",
) -> MathResult:
    """Compute the Value at Risk (VaR).

    VaR is a measure of the risk of loss on an investment.  It
    represents the maximum loss not exceeded with a given probability.

    Parameters
    ----------
    data : array-like
        The input data (returns).
    confidence_level : float, optional
        The confidence level, by default 0.95.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the VaR.
    """
    arr = _validate_numeric(data)
    n = arr.size
    alpha = 1 - confidence_level
    var = float(np.percentile(arr, alpha * 100))

    return MathResult(
        analysis_name=name,
        description=(
            "Value at Risk (VaR) is a measure of the risk of loss on "
            "an investment.  It represents the maximum loss not "
            "exceeded with a given probability."
        ),
        value=var,
        interpretation=(
            f"VaR at {confidence_level:.0%} confidence: {var:.6f} "
            f"(loss not exceeded with {confidence_level:.0%} probability)"
        ),
        assumptions=[
            "Data represents returns.",
            "Returns are i.i.d.",
        ],
        warnings=[],
        metadata={"n": n, "confidence_level": confidence_level},
        visualization_recommendations=["histogram"],
    )


def conditional_value_at_risk(
    data: Any,
    confidence_level: float = 0.95,
    name: str = "cvar",
) -> MathResult:
    """Compute the Conditional Value at Risk (CVaR).

    CVaR (also known as Expected Shortfall) is the expected loss
    given that the loss exceeds the VaR threshold.

    Parameters
    ----------
    data : array-like
        The input data (returns).
    confidence_level : float, optional
        The confidence level, by default 0.95.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the CVaR.
    """
    arr = _validate_numeric(data)
    n = arr.size
    alpha = 1 - confidence_level
    var = float(np.percentile(arr, alpha * 100))
    tail_losses = arr[arr <= var]
    cvar = float(np.mean(tail_losses)) if len(tail_losses) > 0 else var

    return MathResult(
        analysis_name=name,
        description=(
            "Conditional Value at Risk (CVaR), also known as Expected "
            "Shortfall, is the expected loss given that the loss "
            "exceeds the VaR threshold."
        ),
        value=cvar,
        interpretation=(
            f"CVaR at {confidence_level:.0%} confidence: {cvar:.6f} "
            f"(expected loss in the worst {alpha:.0%} of cases)"
        ),
        assumptions=[
            "Data represents returns.",
            "Returns are i.i.d.",
        ],
        warnings=[] if len(tail_losses) > 0 else ["No tail losses found; CVaR equals VaR."],
        metadata={
            "n": n,
            "confidence_level": confidence_level,
            "var": var,
        },
        visualization_recommendations=["histogram"],
    )


# ---------------------------------------------------------------------------
# Module-level run function for MathEngine integration
# ---------------------------------------------------------------------------


def run(
    df: pd.DataFrame,
    columns: list[str] | None = None,
    window: int = 20,
) -> list[MathResult]:
    """Run probability analyses on the DataFrame.

    Parameters
    ----------
    df : pandas.DataFrame
        The input data.
    columns : list of str, optional
        Columns to analyze.  If ``None``, all numeric columns.
    window : int, optional
        Rolling window size (unused for probability models).

    Returns
    -------
    list of MathResult
        A list of results for each analysis.
    """
    results: list[MathResult] = []

    if columns is None:
        columns = df.select_dtypes(include="number").columns.tolist()

    for col in columns:
        if col not in df.columns:
            continue

        series = df[col].dropna()
        if len(series) < 2:
            continue

        try:
            results.append(normal_distribution(series, name=f"{col}_normal"))
        except Exception as exc:
            logger.warning("normal_distribution failed for %s: %s", col, exc)

        try:
            results.append(student_t_distribution(series, name=f"{col}_student_t"))
        except Exception as exc:
            logger.warning("student_t_distribution failed for %s: %s", col, exc)

        try:
            results.append(log_normal_distribution(series, name=f"{col}_log_normal"))
        except Exception as exc:
            logger.warning("log_normal_distribution failed for %s: %s", col, exc)

        try:
            results.append(kernel_density_estimation(series, name=f"{col}_kde"))
        except Exception as exc:
            logger.warning("kde failed for %s: %s", col, exc)

        try:
            results.append(bootstrap_sampling(series, name=f"{col}_bootstrap"))
        except Exception as exc:
            logger.warning("bootstrap_sampling failed for %s: %s", col, exc)

        try:
            results.append(confidence_interval(series, name=f"{col}_ci"))
        except Exception as exc:
            logger.warning("confidence_interval failed for %s: %s", col, exc)

        try:
            results.append(value_at_risk(series, name=f"{col}_var"))
        except Exception as exc:
            logger.warning("value_at_risk failed for %s: %s", col, exc)

        try:
            results.append(conditional_value_at_risk(series, name=f"{col}_cvar"))
        except Exception as exc:
            logger.warning("conditional_value_at_risk failed for %s: %s", col, exc)

    return results
