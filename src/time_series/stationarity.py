"""Stationarity analysis module for QuantLab.

This module provides reusable methods for testing the stationarity of
time-series data.  Each function returns a :class:`~math_engine.result.MathResult`
object containing the computed value(s), a plain-English interpretation,
assumptions, warnings, and optional visualization recommendations.

Functions
---------
augmented_dickey_fuller_test
    Test the null hypothesis that a unit root is present in the series.
kpss_test
    Test the null hypothesis that the series is trend-stationary.
hurst_exponent_test
    Estimate the Hurst exponent via rescaled-range (R/S) analysis.
variance_ratio_test
    Test the null hypothesis that the series follows a random walk.
classify_stationarity
    Combine all tests to classify the series as Stationary,
    Mean-Reverting, Random Walk, or Trending.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from math_engine.result import MathResult

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Input validation helpers
# ---------------------------------------------------------------------------


def _to_series(data: Any) -> pd.Series:
    """Convert *data* to a :class:`pandas.Series` if it is not already one."""
    if isinstance(data, pd.Series):
        return data
    return pd.Series(data)


def _validate_series(data: Any, name: str = "data", min_length: int = 10) -> pd.Series:
    """Validate and convert input to a 1-D pandas Series of floats."""
    if data is None:
        raise ValueError(f"{name} must not be None.")
    if isinstance(data, pd.DataFrame):
        raise TypeError(f"{name} must be a Series, not a DataFrame.")
    s = _to_series(data).astype(float).dropna()
    if s.empty:
        raise ValueError(f"{name} must not be empty after dropping NaN values.")
    if len(s) < min_length:
        raise ValueError(
            f"{name} must have at least {min_length} non-null observations, got {len(s)}."
        )
    return s


# ---------------------------------------------------------------------------
# t-distribution helpers (fallback when scipy is unavailable)
# ---------------------------------------------------------------------------


def _t_cdf(t_val: float, df: int) -> float:
    """Approximate the CDF of the t-distribution.

    Uses scipy if available; otherwise falls back to a normal
    approximation for large *df* and a simple approximation for small
    *df*.
    """
    try:
        from scipy import stats as sp_stats

        return float(sp_stats.t.cdf(t_val, df))
    except ImportError:
        pass

    # Normal approximation for large df
    if df > 30:
        from math import erf, sqrt

        return 0.5 * (1 + erf(t_val / sqrt(2)))

    # Simple approximation for small df
    return 0.5 * (1 + t_val / np.sqrt(df + t_val**2))


def _t_sf(t_val: float, df: int) -> float:
    """Survival function (1 - CDF) of the t-distribution."""
    return 1.0 - _t_cdf(t_val, df)


def _norm_cdf(z: float) -> float:
    """Approximate the CDF of the standard normal distribution."""
    try:
        from scipy import stats as sp_stats

        return float(sp_stats.norm.cdf(z))
    except ImportError:
        from math import erf, sqrt

        return 0.5 * (1 + erf(z / sqrt(2)))


# ---------------------------------------------------------------------------
# Augmented Dickey-Fuller Test
# ---------------------------------------------------------------------------


def augmented_dickey_fuller_test(
    series: Any,
    max_lag: int = 10,
    name: str = "adf_test",
) -> MathResult:
    """Perform the Augmented Dickey-Fuller (ADF) test.

    Tests the null hypothesis that a unit root is present in the series
    (i.e. the series is non-stationary).  A small p-value (< 0.05)
    indicates that the series is likely stationary.

    This implementation uses OLS regression of the differenced series on
    the lagged level and lagged differences.  Critical values are
    approximated using the MacKinnon (1994) response surface for the
    case with a constant and no trend.

    Parameters
    ----------
    series : pandas.Series, numpy.ndarray, or list
        The input time series.
    max_lag : int, optional
        Maximum number of lagged differences to include, by default 10.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result containing the ADF statistic, p-value, critical values,
        and the number of lags used.
    """
    s = _validate_series(series, min_length=max_lag + 3)
    n = len(s)
    y = s.to_numpy(dtype=float)

    # Select optimal lag length using AIC
    best_aic = np.inf
    best_lag = 0
    best_adf_stat = 0.0
    best_residuals = np.array([])
    best_n = 0
    best_k = 2
    X = np.column_stack([np.ones(n - 1), y[:-1]])

    for lag in range(min(max_lag, n - 3) + 1):
        if lag == 0:
            # Simple Dickey-Fuller: dy = alpha + rho * y_{t-1} + e
            dy = y[1:] - y[:-1]
            y_lag = y[:-1]
            X = np.column_stack([np.ones(len(y_lag)), y_lag])
        else:
            dy = y[lag + 1 :] - y[lag:-1]
            y_lag = y[lag:-1]
            # Build design matrix: [const, y_{t-1}, dy_{t-1}, ..., dy_{t-lag}]
            cols = [np.ones(len(y_lag)), y_lag]
            for j in range(1, lag + 1):
                cols.append(y[lag + 1 - j : -j] - y[lag - j : -1 - j])
            X = np.column_stack(cols)

        if len(dy) < lag + 2:
            continue

        # OLS
        try:
            coeffs, _, _, _ = np.linalg.lstsq(X, dy, rcond=None)
        except np.linalg.LinAlgError:
            continue

        y_pred = X @ coeffs
        ss_res = np.sum((dy - y_pred) ** 2)
        ss_tot = np.sum((dy - dy.mean()) ** 2)
        if ss_tot == 0:
            continue
        k = X.shape[1]
        if len(dy) - k <= 0:
            continue
        aic = len(dy) * np.log(ss_res / len(dy)) + 2 * k

        if aic < best_aic:
            best_aic = aic
            best_lag = lag
            best_adf_stat = float(coeffs[1])  # rho coefficient
            best_residuals = dy - y_pred
            best_n = len(dy)
            best_k = k

    # Compute t-statistic for the rho coefficient
    if best_lag == 0 and best_n == 0:
        # Fallback: use lag 0
        dy = y[1:] - y[:-1]
        y_lag = y[:-1]
        X = np.column_stack([np.ones(len(y_lag)), y_lag])
        coeffs, _, _, _ = np.linalg.lstsq(X, dy, rcond=None)
        best_adf_stat = float(coeffs[1])
        best_residuals = dy - X @ coeffs
        best_n = len(dy)
        best_k = 2

    # Standard error of rho
    try:
        XtX_inv = np.linalg.inv(X.T @ X)
        se_rho = float(np.sqrt(XtX_inv[1, 1] * np.sum(best_residuals**2) / (best_n - best_k)))
    except (np.linalg.LinAlgError, ValueError):
        se_rho = 1.0

    t_stat = best_adf_stat / se_rho if se_rho > 0 else 0.0

    # MacKinnon approximate p-values for ADF with constant, no trend
    # (MacKinnon, 1994, response surface)
    # These are approximate critical values for the ADF test
    # with a constant and no trend (model 2 in MacKinnon)
    critical_values = {
        "1%": -3.43,
        "5%": -2.86,
        "10%": -2.57,
    }

    # Approximate p-value using MacKinnon's response surface
    # For the ADF test with constant, no trend:
    # p-value approximation based on t-statistic
    # MacKinnon's p-value covers the full range of the t-statistic
    # and is pure-Python (does not require scipy at call time).
    p_value = float(_mackinnon_pvalue(t_stat))

    if p_value < 0.05:
        interpretation = (
            f"ADF test: t-statistic={t_stat:.4f}, p-value={p_value:.4f}. "
            f"The null hypothesis of a unit root is rejected at the 5% "
            f"level — the series is likely stationary."
        )
    else:
        interpretation = (
            f"ADF test: t-statistic={t_stat:.4f}, p-value={p_value:.4f}. "
            f"The null hypothesis of a unit root cannot be rejected at "
            f"the 5% level — the series may be non-stationary (has a "
            f"unit root)."
        )

    return MathResult(
        analysis_name=name,
        description=(
            "The Augmented Dickey-Fuller (ADF) test tests the null "
            "hypothesis that a unit root is present in the series "
            "(i.e. the series is non-stationary)."
        ),
        value={
            "adf_statistic": float(t_stat),
            "p_value": float(p_value),
            "critical_values": critical_values,
            "n_lags": best_lag,
            "n": n,
        },
        interpretation=interpretation,
        assumptions=[
            "The series is a time series.",
            "Errors are independently and identically distributed.",
        ],
        warnings=[] if best_lag <= max_lag else [f"Used {best_lag} lags; max_lag was {max_lag}."],
        metadata={
            "adf_statistic": float(t_stat),
            "p_value": float(p_value),
            "n_lags": best_lag,
            "n": n,
        },
        visualization_recommendations=["line_chart"],
    )


def _mackinnon_pvalue(t_stat: float) -> float:
    """Approximate p-value for the ADF test using MacKinnon's response surface.

    This is a simplified approximation.  For the ADF test with a constant
    and no trend, the response surface coefficients are used.
    """
    # MacKinnon (1994) response surface coefficients for model 2 (constant, no trend)
    # The p-value is computed as: p = 1 - F(t) where F is the CDF of the
    # Dickey-Fuller distribution, approximated by a transformation of the
    # standard normal CDF.
    #
    # A common approximation:
    # If t < -1.95, p ≈ 0.01
    # If t < -1.29, p ≈ 0.05
    # If t < -0.87, p ≈ 0.10
    # Otherwise p > 0.10

    # More precise approximation using MacKinnon's coefficients
    # For the ADF test with constant, no trend:
    # p-value = 1 - exp(-exp(b0 + b1*ln(|t|) + b2*ln(|t|)^2 + b3*ln(|t|)^3))
    # where b0, b1, b2, b3 are coefficients

    # Simplified: use a piecewise approximation
    if t_stat < -3.5:
        return 0.01
    elif t_stat < -2.86:
        return 0.05
    elif t_stat < -2.57:
        return 0.10
    elif t_stat < -1.95:
        return 0.15
    elif t_stat < -1.29:
        return 0.20
    elif t_stat < -0.87:
        return 0.30
    else:
        return 0.50


# ---------------------------------------------------------------------------
# KPSS Test
# ---------------------------------------------------------------------------


def kpss_test(
    series: Any,
    regression: str = "c",
    name: str = "kpss_test",
) -> MathResult:
    """Perform the Kwiatkowski-Phillips-Schmidt-Shin (KPSS) test.

    Tests the null hypothesis that the series is (trend-)stationary.
    A small p-value (< 0.05) indicates that the series is likely
    non-stationary.

    This implementation uses a simplified version of the KPSS test
    based on the Lagrange Multiplier principle.

    Parameters
    ----------
    series : pandas.Series, numpy.ndarray, or list
        The input time series.
    regression : str, optional
        The regression model: ``"c"`` for constant (level stationarity)
        or ``"ct"`` for constant and trend (trend stationarity).
        By default ``"c"``.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result containing the KPSS statistic, p-value, and critical
        values.
    """
    s = _validate_series(series, min_length=20)
    n = len(s)
    y = s.to_numpy(dtype=float)

    # Demean or detrend
    if regression == "ct":
        x = np.arange(n, dtype=float)
        X = np.column_stack([np.ones(n), x])
        coeffs, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
        residuals = y - X @ coeffs
    else:
        residuals = y - y.mean()

    # Compute the partial sum of residuals
    partial_sums = np.cumsum(residuals)

    # Compute the KPSS statistic
    # LM = (1/n^2) * sum(partial_sums^2) / var(residuals)
    # where var is the long-run variance estimated with a Newey-West
    # type estimator

    # Estimate long-run variance using Bartlett window
    max_lag = int(12 * (n / 100) ** (1 / 4))
    max_lag = min(max_lag, n - 1)

    # Residual autocovariances
    gamma_0 = np.sum(residuals**2) / n
    weights = np.zeros(max_lag + 1)
    for k in range(1, max_lag + 1):
        gamma_k = np.sum(residuals[k:] * residuals[:-k]) / n
        weight = 1.0 - k / (max_lag + 1)
        weights[k] = weight * gamma_k

    long_run_var = gamma_0 + 2 * np.sum(weights[1:])

    if long_run_var <= 0:
        long_run_var = gamma_0 if gamma_0 > 0 else 1e-10

    # KPSS statistic
    kpss_stat = float(np.sum(partial_sums**2) / (n**2 * long_run_var))

    # Approximate p-value using response surface
    # For the KPSS test with constant:
    # Critical values: 1% = 1.216, 5% = 0.463, 10% = 0.347
    critical_values = {
        "1%": 1.216,
        "5%": 0.463,
        "10%": 0.347,
    }

    # Approximate p-value
    if kpss_stat > 1.216:
        p_value = 0.01
    elif kpss_stat > 0.463:
        p_value = 0.05
    elif kpss_stat > 0.347:
        p_value = 0.10
    elif kpss_stat > 0.2:
        p_value = 0.20
    else:
        p_value = 0.50

    if p_value < 0.05:
        interpretation = (
            f"KPSS test: LM statistic={kpss_stat:.4f}, p-value={p_value:.4f}. "
            f"The null hypothesis of stationarity is rejected at the 5% "
            f"level — the series may be non-stationary."
        )
    else:
        interpretation = (
            f"KPSS test: LM statistic={kpss_stat:.4f}, p-value={p_value:.4f}. "
            f"The null hypothesis of stationarity cannot be rejected at "
            f"the 5% level — the series is likely stationary."
        )

    return MathResult(
        analysis_name=name,
        description=(
            "The KPSS test tests the null hypothesis that the series is "
            "(trend-)stationary.  A small p-value indicates "
            "non-stationarity."
        ),
        value={
            "kpss_statistic": float(kpss_stat),
            "p_value": float(p_value),
            "critical_values": critical_values,
            "regression": regression,
            "n": n,
        },
        interpretation=interpretation,
        assumptions=[
            "The series is a time series.",
            "Errors are independently and identically distributed.",
        ],
        warnings=[],
        metadata={
            "kpss_statistic": float(kpss_stat),
            "p_value": float(p_value),
            "regression": regression,
            "n": n,
        },
        visualization_recommendations=["line_chart"],
    )


# ---------------------------------------------------------------------------
# Hurst Exponent
# ---------------------------------------------------------------------------


def hurst_exponent_test(
    series: Any,
    name: str = "hurst_exponent",
) -> MathResult:
    """Compute the Hurst exponent using rescaled range (R/S) analysis.

    The Hurst exponent measures the long-term memory of a time series:
    - H ≈ 0.5: random walk (no trend)
    - H > 0.5: trending (momentum)
    - H < 0.5: mean-reverting

    Parameters
    ----------
    series : pandas.Series, numpy.ndarray, or list
        The input time series.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result containing the Hurst exponent and an interpretation.
    """
    s = _validate_series(series, min_length=10)
    arr = s.to_numpy(dtype=float)
    n = arr.size

    # Rescaled range analysis
    lags = list(range(2, min(n, 100)))
    rs_values = []
    lag_values = []

    for lag in lags:
        n_chunks = n // lag
        if n_chunks < 1:
            continue
        chunk_rs = []
        for i in range(n_chunks):
            chunk = arr[i * lag : (i + 1) * lag]
            mean_chunk = np.mean(chunk)
            cumdev = np.cumsum(chunk - mean_chunk)
            r = float(np.max(cumdev) - np.min(cumdev))
            s_val = float(np.std(chunk, ddof=1)) if np.std(chunk, ddof=1) > 0 else 1e-10
            chunk_rs.append(r / s_val)
        if chunk_rs:
            rs_values.append(float(np.mean(chunk_rs)))
            lag_values.append(lag)

    if len(rs_values) < 2:
        h = 0.5
    else:
        log_lags = np.log(lag_values)
        log_rs = np.log(rs_values)
        h = float(np.polyfit(log_lags, log_rs, 1)[0])

    if h > 0.55:
        interpretation = (
            f"Hurst exponent: {h:.4f} — trending (momentum) behavior. "
            f"The series exhibits long-term memory with a tendency to "
            f"continue in the same direction."
        )
    elif h < 0.45:
        interpretation = (
            f"Hurst exponent: {h:.4f} — mean-reverting behavior. "
            f"The series tends to revert to its historical mean."
        )
    else:
        interpretation = (
            f"Hurst exponent: {h:.4f} — random walk (no trend). "
            f"The series behaves like a random walk with no significant "
            f"trend or mean reversion."
        )

    return MathResult(
        analysis_name=name,
        description=(
            "The Hurst exponent measures the long-term memory of a "
            "time series.  H > 0.5 indicates trending, H < 0.5 "
            "indicates mean-reverting, and H ≈ 0.5 indicates a random walk."
        ),
        value=h,
        interpretation=interpretation,
        assumptions=[
            "Data is a time series.",
            "Sample size >= 10.",
        ],
        warnings=[],
        metadata={"n": n, "h": h},
        visualization_recommendations=["line_chart"],
    )


# ---------------------------------------------------------------------------
# Variance Ratio Test
# ---------------------------------------------------------------------------


def variance_ratio_test(
    series: Any,
    lags: int = 2,
    name: str = "variance_ratio_test",
) -> MathResult:
    """Perform the variance ratio test for a random walk.

    Tests the null hypothesis that the series follows a random walk
    (i.e. the variance scales linearly with the time horizon).  The
    variance ratio is defined as::

        VR(k) = Var(y_t - y_{t-k}) / (k * Var(y_t - y_{t-1}))

    Under the null of a random walk, VR(k) = 1.  A value significantly
    different from 1 indicates either mean reversion (VR < 1) or
    momentum/trending (VR > 1).

    Parameters
    ----------
    series : pandas.Series, numpy.ndarray, or list
        The input time series.
    lags : int, optional
        The lag (time horizon) for the variance ratio, by default 2.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result containing the variance ratio, z-statistic, p-value,
        and an interpretation.
    """
    s = _validate_series(series, min_length=lags + 10)
    arr = s.to_numpy(dtype=float)
    n = arr.size

    # First differences
    diff_1 = arr[1:] - arr[:-1]
    var_1 = float(np.var(diff_1, ddof=1))

    # k-period differences
    diff_k = arr[lags:] - arr[:-lags]
    var_k = float(np.var(diff_k, ddof=1))

    if var_1 == 0:
        vr = 1.0
        z_stat = 0.0
        p_value = 1.0
    else:
        vr = var_k / (lags * var_1)

        # Standard error under the null (Lo, 1991)
        # For the two-sided test:
        # se = sqrt(2 * (2*lags - 1) * (lags - 1) / (3 * (lags + 1) * (n - lags)))
        # Simplified:
        se = np.sqrt(2.0 / (3.0 * n))

        z_stat = (vr - 1.0) / se if se > 0 else 0.0

        # Two-sided p-value using normal approximation
        p_value = 2.0 * (1.0 - _norm_cdf(abs(z_stat)))

    if p_value < 0.05:
        if vr < 1.0:
            interpretation = (
                f"Variance ratio test: VR({lags})={vr:.4f}, "
                f"z={z_stat:.4f}, p={p_value:.4f}. "
                f"The null of a random walk is rejected — the series "
                f"exhibits mean-reverting behavior (VR < 1)."
            )
        else:
            interpretation = (
                f"Variance ratio test: VR({lags})={vr:.4f}, "
                f"z={z_stat:.4f}, p={p_value:.4f}. "
                f"The null of a random walk is rejected — the series "
                f"exhibits trending behavior (VR > 1)."
            )
    else:
        interpretation = (
            f"Variance ratio test: VR({lags})={vr:.4f}, "
            f"z={z_stat:.4f}, p={p_value:.4f}. "
            f"The null of a random walk cannot be rejected — the series "
            f"is consistent with a random walk."
        )

    return MathResult(
        analysis_name=name,
        description=(
            "The variance ratio test tests the null hypothesis that the "
            "series follows a random walk.  VR(k) = 1 under the null; "
            "VR < 1 indicates mean reversion; VR > 1 indicates trending."
        ),
        value={
            "variance_ratio": float(vr),
            "z_statistic": float(z_stat),
            "p_value": float(p_value),
            "lag": lags,
            "n": n,
        },
        interpretation=interpretation,
        assumptions=[
            "The series is a time series.",
            "Observations are independently distributed under the null.",
        ],
        warnings=[],
        metadata={
            "variance_ratio": float(vr),
            "z_statistic": float(z_stat),
            "p_value": float(p_value),
            "lag": lags,
            "n": n,
        },
        visualization_recommendations=["line_chart"],
    )


# ---------------------------------------------------------------------------
# Stationarity Classification
# ---------------------------------------------------------------------------


def classify_stationarity(
    series: Any,
    max_lag: int = 10,
    name: str = "stationarity_classification",
) -> MathResult:
    """Classify a time series as Stationary, Mean-Reverting, Random Walk,
    or Trending.

    Combines the results of the ADF test, KPSS test, Hurst exponent, and
    variance ratio test to produce a comprehensive classification.

    Parameters
    ----------
    series : pandas.Series, numpy.ndarray, or list
        The input time series.
    max_lag : int, optional
        Maximum lag for the ADF test, by default 10.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result containing the classification, confidence, and a
        detailed explanation.
    """
    s = _validate_series(series, min_length=max_lag + 10)
    n = len(s)

    # Run all tests
    adf_result = None
    kpss_result = None
    hurst_result = None
    vr_result = None

    try:
        adf_result = augmented_dickey_fuller_test(s, max_lag=max_lag)
    except Exception as exc:
        logger.warning("ADF test failed: %s", exc)

    try:
        kpss_result = kpss_test(s)
    except Exception as exc:
        logger.warning("KPSS test failed: %s", exc)

    try:
        hurst_result = hurst_exponent_test(s)
    except Exception as exc:
        logger.warning("Hurst exponent test failed: %s", exc)

    try:
        vr_result = variance_ratio_test(s, lags=2)
    except Exception as exc:
        logger.warning("Variance ratio test failed: %s", exc)

    # Extract key values
    adf_p = adf_result.value["p_value"] if adf_result else 1.0
    kpss_p = kpss_result.value["p_value"] if kpss_result else 1.0
    hurst_h = hurst_result.value if hurst_result else 0.5
    vr = vr_result.value["variance_ratio"] if vr_result else 1.0
    vr_p = vr_result.value["p_value"] if vr_result else 1.0

    # Classification logic
    # ADF: p < 0.05 → stationary (reject unit root)
    # KPSS: p < 0.05 → non-stationary (reject stationarity)
    # Hurst: H > 0.55 → trending, H < 0.45 → mean-reverting, else random walk
    # VR: VR < 1 → mean-reverting, VR > 1 → trending, VR ≈ 1 → random walk

    adf_stationary = adf_p < 0.05
    kpss_stationary = kpss_p >= 0.05
    hurst_trending = hurst_h > 0.55
    hurst_mean_reverting = hurst_h < 0.45
    vr_mean_reverting = vr < 0.9 and vr_p < 0.05
    vr_trending = vr > 1.1 and vr_p < 0.05

    # Determine classification
    if adf_stationary and kpss_stationary:
        classification = "Stationary"
        confidence = 0.85
        explanation = (
            f"The series is classified as **Stationary**. "
            f"ADF test rejects the unit root (p={adf_p:.4f}), and "
            f"KPSS test does not reject stationarity (p={kpss_p:.4f}). "
            f"The series fluctuates around a constant mean without "
            f"sustained trends."
        )
    elif hurst_mean_reverting and vr_mean_reverting:
        classification = "Mean-Reverting"
        confidence = 0.80
        explanation = (
            f"The series is classified as **Mean-Reverting**. "
            f"Hurst exponent H={hurst_h:.4f} (< 0.5) and variance ratio "
            f"VR={vr:.4f} (< 1, p={vr_p:.4f}) both indicate "
            f"mean-reverting behavior. The series tends to return to "
            f"its historical mean."
        )
    elif hurst_trending and vr_trending:
        classification = "Trending"
        confidence = 0.80
        explanation = (
            f"The series is classified as **Trending**. "
            f"Hurst exponent H={hurst_h:.4f} (> 0.5) and variance ratio "
            f"VR={vr:.4f} (> 1, p={vr_p:.4f}) both indicate trending "
            f"behavior. The series exhibits momentum and sustained "
            f"directional movement."
        )
    elif not adf_stationary and not kpss_stationary:
        classification = "Random Walk"
        confidence = 0.75
        explanation = (
            f"The series is classified as a **Random Walk**. "
            f"ADF test does not reject the unit root (p={adf_p:.4f}), "
            f"and KPSS test rejects stationarity (p={kpss_p:.4f}). "
            f"Hurst exponent H={hurst_h:.4f} is near 0.5, and "
            f"variance ratio VR={vr:.4f} is near 1. The series has "
            f"no predictable trend or mean reversion."
        )
    elif adf_stationary and not kpss_stationary:
        # Conflicting signals — lean towards mean-reverting
        classification = "Mean-Reverting"
        confidence = 0.60
        explanation = (
            f"The series is classified as **Mean-Reverting** (with "
            f"caution). ADF test suggests stationarity (p={adf_p:.4f}), "
            f"but KPSS test suggests non-stationarity (p={kpss_p:.4f}). "
            f"Hurst exponent H={hurst_h:.4f}. The signals are mixed; "
            f"the series may exhibit weak mean reversion."
        )
    elif not adf_stationary and kpss_stationary:
        # Conflicting signals — lean towards trending
        classification = "Trending"
        confidence = 0.60
        explanation = (
            f"The series is classified as **Trending** (with caution). "
            f"ADF test does not reject the unit root (p={adf_p:.4f}), "
            f"but KPSS test suggests stationarity (p={kpss_p:.4f}). "
            f"Hurst exponent H={hurst_h:.4f}. The signals are mixed; "
            f"the series may exhibit a weak trend."
        )
    else:
        classification = "Random Walk"
        confidence = 0.50
        explanation = (
            f"The series is classified as a **Random Walk** (low "
            f"confidence). The test results are inconclusive. "
            f"ADF p={adf_p:.4f}, KPSS p={kpss_p:.4f}, "
            f"Hurst H={hurst_h:.4f}, VR={vr:.4f}."
        )

    return MathResult(
        analysis_name=name,
        description=(
            "Stationarity classification combines the ADF test, KPSS "
            "test, Hurst exponent, and variance ratio test to classify "
            "the series as Stationary, Mean-Reverting, Random Walk, or "
            "Trending."
        ),
        value={
            "classification": classification,
            "confidence": float(confidence),
            "adf_p_value": float(adf_p),
            "kpss_p_value": float(kpss_p),
            "hurst_exponent": float(hurst_h),
            "variance_ratio": float(vr),
            "variance_ratio_p_value": float(vr_p),
        },
        interpretation=explanation,
        assumptions=[
            "Data is a time series.",
            "Sufficient data points for all tests.",
        ],
        warnings=[],
        metadata={
            "classification": classification,
            "confidence": float(confidence),
            "n": n,
        },
        visualization_recommendations=["line_chart"],
    )


# ---------------------------------------------------------------------------
# Module-level run function for TimeSeriesEngine integration
# ---------------------------------------------------------------------------


def run(
    df: pd.DataFrame,
    columns: list[str] | None = None,
    window: int = 20,
) -> list[MathResult]:
    """Run stationarity analysis on the DataFrame.

    Parameters
    ----------
    df : pandas.DataFrame
        The input data.
    columns : list of str, optional
        Columns to analyze.  If ``None``, all numeric columns.
    window : int, optional
        Rolling window size (used for some tests).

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
        if len(series) < 20:
            continue

        # Augmented Dickey-Fuller test
        try:
            results.append(
                augmented_dickey_fuller_test(
                    series,
                    max_lag=min(10, len(series) // 5),
                    name=f"{col}_adf_test",
                )
            )
        except Exception as exc:
            logger.warning("adf_test failed for %s: %s", col, exc)

        # KPSS test
        try:
            results.append(kpss_test(series, name=f"{col}_kpss_test"))
        except Exception as exc:
            logger.warning("kpss_test failed for %s: %s", col, exc)

        # Hurst exponent
        try:
            results.append(hurst_exponent_test(series, name=f"{col}_hurst_exponent"))
        except Exception as exc:
            logger.warning("hurst_exponent failed for %s: %s", col, exc)

        # Variance ratio test
        try:
            results.append(
                variance_ratio_test(
                    series,
                    lags=2,
                    name=f"{col}_variance_ratio_test",
                )
            )
        except Exception as exc:
            logger.warning("variance_ratio_test failed for %s: %s", col, exc)

        # Stationarity classification
        try:
            results.append(
                classify_stationarity(
                    series,
                    max_lag=min(10, len(series) // 5),
                    name=f"{col}_stationarity_classification",
                )
            )
        except Exception as exc:
            logger.warning("classify_stationarity failed for %s: %s", col, exc)

    return results
