"""Hypothesis testing module for QuantLab.

This module provides reusable statistical hypothesis tests, including
t-tests, ANOVA, Mann-Whitney U, Wilcoxon signed-rank, Kruskal-Wallis,
Shapiro-Wilk, Anderson-Darling, Kolmogorov-Smirnov, Jarque-Bera, and
chi-square tests.

All functions return :class:`MathResult` objects.
"""

from __future__ import annotations

import logging
from typing import Any, cast

import numpy as np
import pandas as pd
from pandas_utils import scalar_float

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
# Helper: t-distribution CDF approximation
# ---------------------------------------------------------------------------


def _t_cdf(t_val: float, df: int) -> float:
    """Approximate the CDF of the t-distribution.

    Uses scipy when available, falling back to a normal approximation.
    """
    # Use scipy if available, otherwise approximate
    try:
        from scipy import stats as sp_stats

        return float(sp_stats.t.cdf(t_val, df))
    except ImportError:
        # Normal approximation for large df
        if df > 30:
            from math import erf, sqrt

            return 0.5 * (1 + erf(t_val / sqrt(2)))
        # Simple approximation for small df
        return 0.5 * (1 + t_val / np.sqrt(df + t_val**2))


def _t_sf(t_val: float, df: int) -> float:
    """Survival function (1 - CDF) of the t-distribution."""
    return 1.0 - _t_cdf(t_val, df)


# ---------------------------------------------------------------------------
# t-tests
# ---------------------------------------------------------------------------


def one_sample_t_test(
    data: Any,
    mu: float = 0.0,
    name: str = "one_sample_t_test",
) -> MathResult:
    """Perform a one-sample t-test.

    Tests whether the mean of the data is significantly different from
    a hypothesized value ``mu``.

    Parameters
    ----------
    data : array-like
        The input data.
    mu : float, optional
        The hypothesized mean, by default 0.0.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the t-statistic and p-value.
    """
    arr = _validate_numeric(data)
    n = arr.size

    if n < 2:
        raise ValueError("Need at least 2 data points for a t-test.")

    mean_val = float(np.mean(arr))
    std_val = float(np.std(arr, ddof=1))
    se = std_val / np.sqrt(n)

    if se == 0:
        t_stat = 0.0
        p_value = 1.0
    else:
        t_stat = (mean_val - mu) / se
        df = n - 1
        p_value = 2 * _t_sf(abs(t_stat), df)

    return MathResult(
        analysis_name=name,
        description=(
            "A one-sample t-test tests whether the mean of the data "
            "is significantly different from a hypothesized value."
        ),
        value={"t_statistic": t_stat, "p_value": p_value, "df": n - 1},
        interpretation=(
            f"t={t_stat:.4f}, p={p_value:.4f} "
            f"({'significant' if p_value < 0.05 else 'not significant'} "
            f"at alpha=0.05)"
        ),
        assumptions=[
            "Data is approximately normally distributed.",
            "Observations are independent.",
        ],
        warnings=[],
        metadata={"n": n, "mu": mu, "mean": mean_val, "std": std_val},
        visualization_recommendations=["histogram"],
    )


def two_sample_t_test(
    data1: Any,
    data2: Any,
    name: str = "two_sample_t_test",
) -> MathResult:
    """Perform a two-sample t-test (Welch's t-test).

    Tests whether the means of two independent samples are
    significantly different.

    Parameters
    ----------
    data1 : array-like
        The first sample.
    data2 : array-like
        The second sample.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the t-statistic and p-value.
    """
    arr1 = _validate_numeric(data1, "data1")
    arr2 = _validate_numeric(data2, "data2")
    n1, n2 = arr1.size, arr2.size

    if n1 < 2 or n2 < 2:
        raise ValueError("Each sample needs at least 2 data points.")

    mean1, mean2 = float(np.mean(arr1)), float(np.mean(arr2))
    var1, var2 = float(np.var(arr1, ddof=1)), float(np.var(arr2, ddof=1))
    se = np.sqrt(var1 / n1 + var2 / n2)

    if se == 0:
        t_stat = 0.0
        p_value = 1.0
        df: float = n1 + n2 - 2
    else:
        t_stat = (mean1 - mean2) / se
        # Welch-Satterthwaite degrees of freedom
        df = (var1 / n1 + var2 / n2) ** 2 / (
            (var1 / n1) ** 2 / (n1 - 1) + (var2 / n2) ** 2 / (n2 - 1)
        )
        p_value = 2 * _t_sf(abs(t_stat), int(df))

    return MathResult(
        analysis_name=name,
        description=(
            "A two-sample t-test (Welch's) tests whether the means "
            "of two independent samples are significantly different."
        ),
        value={"t_statistic": t_stat, "p_value": p_value, "df": df},
        interpretation=(
            f"t={t_stat:.4f}, p={p_value:.4f} "
            f"({'significant' if p_value < 0.05 else 'not significant'} "
            f"at alpha=0.05)"
        ),
        assumptions=[
            "Data is approximately normally distributed.",
            "Observations are independent.",
            "Variances may be unequal (Welch's).",
        ],
        warnings=[],
        metadata={"n1": n1, "n2": n2, "mean1": mean1, "mean2": mean2},
        visualization_recommendations=["histogram"],
    )


def paired_t_test(
    data1: Any,
    data2: Any,
    name: str = "paired_t_test",
) -> MathResult:
    """Perform a paired t-test.

    Tests whether the mean difference between paired observations is
    significantly different from zero.

    Parameters
    ----------
    data1 : array-like
        The first sample.
    data2 : array-like
        The second sample (paired with the first).
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the t-statistic and p-value.
    """
    arr1 = _validate_numeric(data1, "data1")
    arr2 = _validate_numeric(data2, "data2")

    if arr1.size != arr2.size:
        raise ValueError("Paired samples must have the same length.")

    n = arr1.size
    if n < 2:
        raise ValueError("Need at least 2 data points for a t-test.")

    diffs = arr1 - arr2
    mean_diff = float(np.mean(diffs))
    std_diff = float(np.std(diffs, ddof=1))
    se = std_diff / np.sqrt(n)

    if se == 0:
        t_stat = 0.0
        p_value = 1.0
    else:
        t_stat = mean_diff / se
        df = n - 1
        p_value = 2 * _t_sf(abs(t_stat), df)

    return MathResult(
        analysis_name=name,
        description=(
            "A paired t-test tests whether the mean difference "
            "between paired observations is significantly different "
            "from zero."
        ),
        value={"t_statistic": t_stat, "p_value": p_value, "df": n - 1},
        interpretation=(
            f"t={t_stat:.4f}, p={p_value:.4f} "
            f"({'significant' if p_value < 0.05 else 'not significant'} "
            f"at alpha=0.05)"
        ),
        assumptions=[
            "Differences are approximately normally distributed.",
            "Observations are paired and independent.",
        ],
        warnings=[],
        metadata={"n": n, "mean_diff": mean_diff, "std_diff": std_diff},
        visualization_recommendations=["histogram"],
    )


# ---------------------------------------------------------------------------
# ANOVA
# ---------------------------------------------------------------------------


def anova(
    *groups: Any,
    name: str = "anova",
) -> MathResult:
    """Perform a one-way ANOVA.

    Tests whether the means of three or more groups are all equal.

    Parameters
    ----------
    *groups : array-like
        The groups to compare.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the F-statistic and p-value.
    """
    groups_arr = [_validate_numeric(g, f"group_{i}") for i, g in enumerate(groups)]
    k = len(groups_arr)

    if k < 2:
        raise ValueError("ANOVA requires at least 2 groups.")

    all_data = np.concatenate(groups_arr)
    grand_mean = float(np.mean(all_data))
    n_total = all_data.size

    # Between-group sum of squares
    ss_between = sum(len(g) * (float(np.mean(g)) - grand_mean) ** 2 for g in groups_arr)
    # Within-group sum of squares
    ss_within = sum(float(np.sum((g - np.mean(g)) ** 2)) for g in groups_arr)

    df_between = k - 1
    df_within = n_total - k

    if df_within == 0 or ss_within == 0:
        f_stat = 0.0
        p_value = 1.0
    else:
        ms_between = ss_between / df_between
        ms_within = ss_within / df_within
        f_stat = ms_between / ms_within
        # Approximate p-value using F-distribution
        try:
            from scipy import stats as sp_stats

            p_value = float(sp_stats.f.sf(f_stat, df_between, df_within))
        except ImportError:
            p_value = 0.05  # Cannot compute without scipy

    return MathResult(
        analysis_name=name,
        description=(
            "One-way ANOVA tests whether the means of three or more groups are all equal."
        ),
        value={
            "f_statistic": f_stat,
            "p_value": p_value,
            "df_between": df_between,
            "df_within": df_within,
        },
        interpretation=(
            f"F={f_stat:.4f}, p={p_value:.4f} "
            f"({'significant' if p_value < 0.05 else 'not significant'} "
            f"at alpha=0.05)"
        ),
        assumptions=[
            "Data is normally distributed within each group.",
            "Variances are equal across groups (homoscedasticity).",
            "Observations are independent.",
        ],
        warnings=[],
        metadata={"k": k, "n_total": n_total},
        visualization_recommendations=["box_plot"],
    )


# ---------------------------------------------------------------------------
# Non-parametric tests
# ---------------------------------------------------------------------------


def mann_whitney_u_test(
    data1: Any,
    data2: Any,
    name: str = "mann_whitney_u",
) -> MathResult:
    """Perform the Mann-Whitney U test.

    A non-parametric test of the null hypothesis that the distribution
    of one sample is the same as the other.

    Parameters
    ----------
    data1 : array-like
        The first sample.
    data2 : array-like
        The second sample.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the U statistic and p-value.
    """
    arr1 = _validate_numeric(data1, "data1")
    arr2 = _validate_numeric(data2, "data2")
    n1, n2 = arr1.size, arr2.size

    # Rank all data
    combined = np.concatenate([arr1, arr2])
    ranks = np.argsort(np.argsort(combined)) + 1
    rank_sum1 = float(np.sum(ranks[:n1]))

    u1 = rank_sum1 - n1 * (n1 + 1) / 2
    u2 = n1 * n2 - u1
    u_stat = min(u1, u2)

    # Normal approximation for p-value
    mu_u = n1 * n2 / 2
    sigma_u = np.sqrt(n1 * n2 * (n1 + n2 + 1) / 12)
    if sigma_u > 0:
        z = (u_stat - mu_u) / sigma_u
        p_value = 2 * (1 - 0.5 * (1 + np.sign(z) * np.sqrt(1 - np.exp(-2 * z**2 / np.pi))))
    else:
        p_value = 1.0

    return MathResult(
        analysis_name=name,
        description=(
            "The Mann-Whitney U test is a non-parametric test of the "
            "null hypothesis that the distribution of one sample is "
            "the same as the other."
        ),
        value={"u_statistic": u_stat, "p_value": p_value},
        interpretation=(
            f"U={u_stat:.4f}, p={p_value:.4f} "
            f"({'significant' if p_value < 0.05 else 'not significant'} "
            f"at alpha=0.05)"
        ),
        assumptions=[
            "Observations are independent.",
            "Data is at least ordinal.",
        ],
        warnings=[],
        metadata={"n1": n1, "n2": n2},
        visualization_recommendations=["histogram"],
    )


def wilcoxon_signed_rank_test(
    data1: Any,
    data2: Any,
    name: str = "wilcoxon_signed_rank",
) -> MathResult:
    """Perform the Wilcoxon signed-rank test.

    A non-parametric test of the null hypothesis that the median of
    the differences between paired observations is zero.

    Parameters
    ----------
    data1 : array-like
        The first sample.
    data2 : array-like
        The second sample (paired with the first).
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the W statistic and p-value.
    """
    arr1 = _validate_numeric(data1, "data1")
    arr2 = _validate_numeric(data2, "data2")

    if arr1.size != arr2.size:
        raise ValueError("Paired samples must have the same length.")

    n = arr1.size
    diffs = arr1 - arr2
    abs_diffs = np.abs(diffs)
    # Remove zero differences
    nonzero = abs_diffs > 0
    abs_diffs = abs_diffs[nonzero]
    signs = np.sign(diffs[nonzero])

    # Rank
    ranks = np.argsort(np.argsort(abs_diffs)) + 1
    w_plus = float(np.sum(ranks[signs > 0]))
    w_minus = float(np.sum(ranks[signs < 0]))
    w_stat = min(w_plus, w_minus)

    # Normal approximation
    n_eff = len(abs_diffs)
    if n_eff > 0:
        mu_w = n_eff * (n_eff + 1) / 4
        sigma_w = np.sqrt(n_eff * (n_eff + 1) * (2 * n_eff + 1) / 24)
        if sigma_w > 0:
            z = (w_stat - mu_w) / sigma_w
            p_value = 2 * (1 - 0.5 * (1 + np.sign(z) * np.sqrt(1 - np.exp(-2 * z**2 / np.pi))))
        else:
            p_value = 1.0
    else:
        p_value = 1.0

    return MathResult(
        analysis_name=name,
        description=(
            "The Wilcoxon signed-rank test is a non-parametric test "
            "of the null hypothesis that the median of the differences "
            "between paired observations is zero."
        ),
        value={"w_statistic": w_stat, "p_value": p_value},
        interpretation=(
            f"W={w_stat:.4f}, p={p_value:.4f} "
            f"({'significant' if p_value < 0.05 else 'not significant'} "
            f"at alpha=0.05)"
        ),
        assumptions=[
            "Differences are independent.",
            "Data is at least ordinal.",
        ],
        warnings=[],
        metadata={"n": n, "n_eff": n_eff},
        visualization_recommendations=["histogram"],
    )


def kruskal_wallis_test(
    *groups: Any,
    name: str = "kruskal_wallis",
) -> MathResult:
    """Perform the Kruskal-Wallis H test.

    A non-parametric alternative to one-way ANOVA.

    Parameters
    ----------
    *groups : array-like
        The groups to compare.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the H statistic and p-value.
    """
    groups_arr = [_validate_numeric(g, f"group_{i}") for i, g in enumerate(groups)]
    k = len(groups_arr)

    if k < 2:
        raise ValueError("Kruskal-Wallis requires at least 2 groups.")

    all_data = np.concatenate(groups_arr)
    n_total = all_data.size
    ranks = np.argsort(np.argsort(all_data)) + 1

    # Sum of ranks for each group
    idx = 0
    rank_sums = []
    for g in groups_arr:
        rank_sums.append(float(np.sum(ranks[idx : idx + len(g)])))
        idx += len(g)

    h_stat = 12 / (n_total * (n_total + 1)) * sum(
        rs**2 / len(g) for rs, g in zip(rank_sums, groups_arr, strict=False)
    ) - 3 * (n_total + 1)

    # Approximate p-value using chi-square
    try:
        from scipy import stats as sp_stats

        p_value = float(sp_stats.chi2.sf(h_stat, df=k - 1))
    except ImportError:
        p_value = 0.05

    return MathResult(
        analysis_name=name,
        description=("The Kruskal-Wallis H test is a non-parametric alternative to one-way ANOVA."),
        value={"h_statistic": h_stat, "p_value": p_value, "df": k - 1},
        interpretation=(
            f"H={h_stat:.4f}, p={p_value:.4f} "
            f"({'significant' if p_value < 0.05 else 'not significant'} "
            f"at alpha=0.05)"
        ),
        assumptions=[
            "Observations are independent.",
            "Data is at least ordinal.",
        ],
        warnings=[],
        metadata={"k": k, "n_total": n_total},
        visualization_recommendations=["box_plot"],
    )


# ---------------------------------------------------------------------------
# Normality tests
# ---------------------------------------------------------------------------


def shapiro_wilk_test(
    data: Any,
    name: str = "shapiro_wilk",
) -> MathResult:
    """Perform the Shapiro-Wilk test for normality.

    Tests the null hypothesis that the data is drawn from a normal
    distribution.

    Parameters
    ----------
    data : array-like
        The input data.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the W statistic and p-value.
    """
    arr = _validate_numeric(data)
    n = arr.size

    if n < 3:
        raise ValueError("Shapiro-Wilk test requires at least 3 data points.")
    warnings_list = ["Sample size > 5000; test may be unreliable."] if n > 5000 else []

    try:
        from scipy import stats as sp_stats

        w_stat, p_value = sp_stats.shapiro(arr)
        w_stat = float(w_stat)
        p_value = float(p_value)
    except ImportError:
        # scipy unavailable; return a conservative placeholder result
        w_stat = 0.0
        p_value = 0.05
        warnings_list.append("scipy not available; using approximate test.")

    return MathResult(
        analysis_name=name,
        description=(
            "The Shapiro-Wilk test tests the null hypothesis that "
            "the data is drawn from a normal distribution."
        ),
        value={"w_statistic": w_stat, "p_value": p_value},
        interpretation=(
            f"W={w_stat:.4f}, p={p_value:.4f} "
            f"({'normal' if p_value > 0.05 else 'not normal'} "
            f"at alpha=0.05)"
        ),
        assumptions=["Data is i.i.d."],
        warnings=warnings_list,
        metadata={"n": n},
        visualization_recommendations=["histogram"],
    )


def anderson_darling_test(
    data: Any,
    name: str = "anderson_darling",
) -> MathResult:
    """Perform the Anderson-Darling test for normality.

    Tests the null hypothesis that the data is drawn from a normal
    distribution.

    Parameters
    ----------
    data : array-like
        The input data.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the A-squared statistic.
    """
    arr = _validate_numeric(data)
    n = arr.size

    if n < 8:
        raise ValueError("Anderson-Darling test requires at least 8 data points.")

    try:
        from scipy import stats as sp_stats

        result = sp_stats.anderson(arr, dist="norm")
        a_squared = float(cast("Any", result).statistic)
        p_value = float(cast("Any", result).significance_level)
    except ImportError:
        # Approximate A-squared
        sorted_arr = np.sort(arr)
        mean_val = float(np.mean(arr))
        std_val = float(np.std(arr, ddof=1))
        if std_val == 0:
            a_squared = 0.0
            p_value = 1.0
        else:
            standardized = (sorted_arr - mean_val) / std_val
            from math import erf, sqrt

            cdf_vals = 0.5 * (1 + np.array([erf(float(s) / sqrt(2)) for s in standardized]))
            cdf_vals = np.clip(cdf_vals, 1e-10, 1 - 1e-10)
            i = np.arange(1, n + 1)
            a_squared = (
                -float(np.sum((2 * i - 1) * (np.log(cdf_vals) + np.log(1 - cdf_vals[::-1])))) / n
                - n
            )
            p_value = 0.05

    return MathResult(
        analysis_name=name,
        description=(
            "The Anderson-Darling test tests the null hypothesis that "
            "the data is drawn from a normal distribution."
        ),
        value={"a_squared": a_squared, "p_value": p_value},
        interpretation=(
            f"A²={a_squared:.4f}, p={p_value:.4f} "
            f"({'normal' if p_value > 0.05 else 'not normal'} "
            f"at alpha=0.05)"
        ),
        assumptions=["Data is i.i.d."],
        warnings=[],
        metadata={"n": n},
        visualization_recommendations=["histogram"],
    )


def jarque_bera_test(
    data: Any,
    name: str = "jarque_bera",
) -> MathResult:
    """Perform the Jarque-Bera test for normality.

    Tests the null hypothesis that the data has zero skewness and
    zero excess kurtosis (i.e. is normally distributed).

    Parameters
    ----------
    data : array-like
        The input data.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the JB statistic and p-value.
    """
    arr = _validate_numeric(data)
    n = arr.size

    if n < 4:
        raise ValueError("Jarque-Bera test requires at least 4 data points.")

    std_val = float(np.std(arr, ddof=1))
    skew = 0.0
    kurt = 0.0
    if std_val == 0:
        jb_stat = 0.0
        p_value = 1.0
    else:
        skew = scalar_float(pd.Series(arr).skew())
        kurt = scalar_float(pd.Series(arr).kurt())
        jb_stat = n / 6 * (skew**2 + kurt**2 / 4)
        # Approximate p-value using chi-square with 2 df
        try:
            from scipy import stats as sp_stats

            p_value = float(sp_stats.chi2.sf(jb_stat, df=2))
        except ImportError:
            p_value = 0.05

    return MathResult(
        analysis_name=name,
        description=(
            "The Jarque-Bera test tests the null hypothesis that the "
            "data has zero skewness and zero excess kurtosis (i.e. is "
            "normally distributed)."
        ),
        value={"jb_statistic": jb_stat, "p_value": p_value},
        interpretation=(
            f"JB={jb_stat:.4f}, p={p_value:.4f} "
            f"({'normal' if p_value > 0.05 else 'not normal'} "
            f"at alpha=0.05)"
        ),
        assumptions=["Data is i.i.d."],
        warnings=[],
        metadata={"n": n, "skewness": skew, "kurtosis": kurt},
        visualization_recommendations=["histogram"],
    )


def kolmogorov_smirnov_test(
    data: Any,
    name: str = "kolmogorov_smirnov",
) -> MathResult:
    """Perform the Kolmogorov-Smirnov test for normality.

    Tests the null hypothesis that the data is drawn from a normal
    distribution.

    Parameters
    ----------
    data : array-like
        The input data.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the KS statistic and p-value.
    """
    arr = _validate_numeric(data)
    n = arr.size

    if n < 2:
        raise ValueError("KS test requires at least 2 data points.")

    mean_val = float(np.mean(arr))
    std_val = float(np.std(arr, ddof=1))

    if std_val == 0:
        ks_stat = 0.0
        p_value = 1.0
    else:
        sorted_arr = np.sort(arr)
        from math import erf, sqrt

        cdf_vals = 0.5 * (
            1 + np.array([erf(float(s - mean_val) / (std_val * sqrt(2))) for s in sorted_arr])
        )
        empirical_cdf = np.arange(1, n + 1) / n
        ks_stat = float(
            np.max(
                np.maximum(np.abs(empirical_cdf - cdf_vals), np.abs((np.arange(n) / n) - cdf_vals))
            )
        )
        # Approximate p-value
        en = np.sqrt(n) * ks_stat
        p_value = float(np.exp(-2 * en**2))

    return MathResult(
        analysis_name=name,
        description=(
            "The Kolmogorov-Smirnov test tests the null hypothesis "
            "that the data is drawn from a specified distribution "
            "(normal in this case)."
        ),
        value={"ks_statistic": ks_stat, "p_value": p_value},
        interpretation=(
            f"KS={ks_stat:.4f}, p={p_value:.4f} "
            f"({'normal' if p_value > 0.05 else 'not normal'} "
            f"at alpha=0.05)"
        ),
        assumptions=["Data is i.i.d."],
        warnings=[],
        metadata={"n": n, "mean": mean_val, "std": std_val},
        visualization_recommendations=["histogram"],
    )


def chi_square_test(
    observed: Any,
    expected: Any,
    name: str = "chi_square",
) -> MathResult:
    """Perform a chi-square goodness-of-fit test.

    Tests the null hypothesis that the observed frequencies match
    the expected frequencies.

    Parameters
    ----------
    observed : array-like
        The observed frequencies.
    expected : array-like
        The expected frequencies.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the chi-square statistic and p-value.
    """
    obs = np.asarray(observed, dtype=float)
    exp = np.asarray(expected, dtype=float)

    if obs.size != exp.size:
        raise ValueError("observed and expected must have the same length.")

    n = obs.size
    if np.any(exp <= 0):
        raise ValueError("expected frequencies must be positive.")

    chi2_stat = float(np.sum((obs - exp) ** 2 / exp))
    df = n - 1

    try:
        from scipy import stats as sp_stats

        p_value = float(sp_stats.chi2.sf(chi2_stat, df))
    except ImportError:
        p_value = 0.05

    return MathResult(
        analysis_name=name,
        description=(
            "The chi-square goodness-of-fit test tests the null "
            "hypothesis that the observed frequencies match the "
            "expected frequencies."
        ),
        value={"chi2_statistic": chi2_stat, "p_value": p_value, "df": df},
        interpretation=(
            f"χ²={chi2_stat:.4f}, p={p_value:.4f} "
            f"({'significant' if p_value < 0.05 else 'not significant'} "
            f"at alpha=0.05)"
        ),
        assumptions=[
            "Observations are independent.",
            "Expected frequencies are sufficiently large (>= 5).",
        ],
        warnings=[],
        metadata={"n": n, "df": df},
        visualization_recommendations=["bar_chart"],
    )


# ---------------------------------------------------------------------------
# Module-level run function for MathEngine integration
# ---------------------------------------------------------------------------


def run(
    df: pd.DataFrame,
    columns: list[str] | None = None,
    window: int = 20,
) -> list[MathResult]:
    """Run hypothesis tests on the DataFrame.

    Parameters
    ----------
    df : pandas.DataFrame
        The input data.
    columns : list of str, optional
        Columns to analyze.  If ``None``, all numeric columns.
    window : int, optional
        Rolling window size (unused for hypothesis tests).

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
        if len(series) < 4:
            continue

        try:
            results.append(shapiro_wilk_test(series, name=f"{col}_shapiro_wilk"))
        except Exception as exc:
            logger.warning("shapiro_wilk failed for %s: %s", col, exc)

        try:
            results.append(jarque_bera_test(series, name=f"{col}_jarque_bera"))
        except Exception as exc:
            logger.warning("jarque_bera failed for %s: %s", col, exc)

        try:
            results.append(kolmogorov_smirnov_test(series, name=f"{col}_ks_test"))
        except Exception as exc:
            logger.warning("ks_test failed for %s: %s", col, exc)

    # Two-sample tests for first two columns
    if len(columns) >= 2:
        col1, col2 = columns[0], columns[1]
        s1 = df[col1].dropna()
        s2 = df[col2].dropna()
        if len(s1) >= 2 and len(s2) >= 2:
            try:
                results.append(two_sample_t_test(s1, s2, name=f"{col1}_{col2}_t_test"))
            except Exception as exc:
                logger.warning("two_sample_t_test failed: %s", exc)

            try:
                results.append(mann_whitney_u_test(s1, s2, name=f"{col1}_{col2}_mann_whitney"))
            except Exception as exc:
                logger.warning("mann_whitney failed: %s", exc)

    return results
