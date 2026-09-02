"""Mathematical utilities module for QuantLab.

This module provides reusable mathematical utilities for preprocessing,
including scaling (standardization, min-max, robust), transforms
(log, Box-Cox, Yeo-Johnson), and cleaning (winsorization, clipping,
rolling window helpers, missing value utilities).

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
# Scaling
# ---------------------------------------------------------------------------


def standardize(
    data: Any,
    name: str = "standardize",
) -> MathResult:
    """Standardize data to zero mean and unit variance (z-score).

    .. math::

        z_i = \\frac{x_i - \\bar{x}}{\\sigma}

    Parameters
    ----------
    data : array-like
        The input data.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the standardized data.
    """
    arr = _validate_numeric(data)
    n = arr.size
    mean_val = float(np.mean(arr))
    std_val = float(np.std(arr, ddof=1))

    if std_val == 0:
        standardized = np.zeros_like(arr)
        warnings_list = ["Standard deviation is zero; returning zeros."]
    else:
        standardized = (arr - mean_val) / std_val
        warnings_list = []

    return MathResult(
        analysis_name=name,
        description=(
            "Standardization (z-score normalization) transforms data "
            "to have zero mean and unit variance."
        ),
        value=standardized,
        interpretation=(f"Standardized {n} values (mean={mean_val:.4f}, std={std_val:.4f})."),
        assumptions=["Data is numeric."],
        warnings=warnings_list,
        metadata={"n": n, "mean": mean_val, "std": std_val},
        visualization_recommendations=["histogram"],
    )


def min_max_scale(
    data: Any,
    feature_range: tuple[float, float] = (0.0, 1.0),
    name: str = "min_max_scale",
) -> MathResult:
    """Scale data to a fixed range (default [0, 1]).

    .. math::

        x' = \\frac{x - \\min(x)}{\\max(x) - \\min(x)} \\times (b - a) + a

    Parameters
    ----------
    data : array-like
        The input data.
    feature_range : tuple of float, optional
        The target range (min, max), by default (0.0, 1.0).
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the scaled data.
    """
    arr = _validate_numeric(data)
    n = arr.size
    min_val = float(np.min(arr))
    max_val = float(np.max(arr))
    a, b = feature_range

    if max_val - min_val == 0:
        scaled = np.full_like(arr, a)
        warnings_list = ["Data is constant; returning feature_range min."]
    else:
        scaled = (arr - min_val) / (max_val - min_val) * (b - a) + a
        warnings_list = []

    return MathResult(
        analysis_name=name,
        description=(f"Min-max scaling transforms data to the range [{a}, {b}]."),
        value=scaled,
        interpretation=(f"Scaled {n} values to [{a}, {b}] (min={min_val:.4f}, max={max_val:.4f})."),
        assumptions=["Data is numeric."],
        warnings=warnings_list,
        metadata={"n": n, "min": min_val, "max": max_val, "feature_range": list(feature_range)},
        visualization_recommendations=["histogram"],
    )


def robust_scale(
    data: Any,
    name: str = "robust_scale",
) -> MathResult:
    """Scale data using the median and IQR (robust to outliers).

    .. math::

        x' = \\frac{x - \\text{median}(x)}{\\text{IQR}(x)}

    Parameters
    ----------
    data : array-like
        The input data.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the scaled data.
    """
    arr = _validate_numeric(data)
    n = arr.size
    median_val = float(np.median(arr))
    q1 = float(np.percentile(arr, 25))
    q3 = float(np.percentile(arr, 75))
    iqr = q3 - q1

    if iqr == 0:
        scaled = arr - median_val
        warnings_list = ["IQR is zero; returning centered data."]
    else:
        scaled = (arr - median_val) / iqr
        warnings_list = []

    return MathResult(
        analysis_name=name,
        description=("Robust scaling uses the median and IQR, making it robust to outliers."),
        value=scaled,
        interpretation=(f"Robust-scaled {n} values (median={median_val:.4f}, IQR={iqr:.4f})."),
        assumptions=["Data is numeric."],
        warnings=warnings_list,
        metadata={"n": n, "median": median_val, "iqr": iqr},
        visualization_recommendations=["histogram"],
    )


def normalize(
    data: Any,
    norm: str = "l2",
    name: str = "normalize",
) -> MathResult:
    """Normalize data to unit norm.

    Parameters
    ----------
    data : array-like
        The input data.
    norm : str, optional
        The norm to use: ``"l1"``, ``"l2"``, or ``"max"``, by default
        ``"l2"``.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the normalized data.
    """
    arr = _validate_numeric(data)
    n = arr.size

    if norm == "l1":
        norm_val = float(np.sum(np.abs(arr)))
    elif norm == "l2":
        norm_val = float(np.sqrt(np.sum(arr**2)))
    elif norm == "max":
        norm_val = float(np.max(np.abs(arr)))
    else:
        raise ValueError(f"Unknown norm '{norm}'. Use 'l1', 'l2', or 'max'.")

    if norm_val == 0:
        normalized = np.zeros_like(arr)
        warnings_list = ["Norm is zero; returning zeros."]
    else:
        normalized = arr / norm_val
        warnings_list = []

    return MathResult(
        analysis_name=name,
        description=(f"Normalization scales data to unit {norm} norm."),
        value=normalized,
        interpretation=(f"Normalized {n} values to unit {norm} norm."),
        assumptions=["Data is numeric."],
        warnings=warnings_list,
        metadata={"n": n, "norm": norm, "norm_value": norm_val},
        visualization_recommendations=["histogram"],
    )


# ---------------------------------------------------------------------------
# Transforms
# ---------------------------------------------------------------------------


def log_transform(
    data: Any,
    name: str = "log_transform",
) -> MathResult:
    """Apply a natural log transform to the data.

    .. math::

        x' = \\ln(x)

    Parameters
    ----------
    data : array-like
        The input data.  All values must be positive.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the transformed data.
    """
    arr = _validate_numeric(data)
    n = arr.size

    warnings_list: list[str] = []
    if np.any(arr <= 0):
        warnings_list.append("Data contains non-positive values; using log1p transform.")
        transformed = np.log1p(np.maximum(arr, 0))
    else:
        transformed = np.log(arr)

    return MathResult(
        analysis_name=name,
        description=(
            "The log transform compresses the range of data and "
            "can make skewed distributions more normal."
        ),
        value=transformed,
        interpretation=(f"Applied log transform to {n} values."),
        assumptions=["Data is positive (or log1p is used for non-positive)."],
        warnings=warnings_list,
        metadata={"n": n},
        visualization_recommendations=["histogram"],
    )


def box_cox_transform(
    data: Any,
    name: str = "box_cox",
) -> MathResult:
    """Apply the Box-Cox power transformation.

    The Box-Cox transform finds the optimal lambda parameter that
    makes the data as close to normally distributed as possible.

    .. math::

        x' = \\frac{x^\\lambda - 1}{\\lambda}

    Parameters
    ----------
    data : array-like
        The input data.  All values must be positive.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the transformed data and lambda.
    """
    arr = _validate_numeric(data)
    n = arr.size

    warnings_list: list[str] = []
    if np.any(arr <= 0):
        warnings_list.append("Data contains non-positive values; shifting to make positive.")
        arr = arr - np.min(arr) + 1

    # Find optimal lambda
    best_lambda = 0.0
    best_skew = float("inf")
    for lam in np.linspace(-2, 2, 41):
        transformed = np.log(arr) if lam == 0 else (arr**lam - 1) / lam
        mean_t = float(np.mean(transformed))
        std_t = float(np.std(transformed, ddof=1))
        skew = float(np.mean(((transformed - mean_t) / std_t) ** 3)) if std_t > 0 else 0.0
        if abs(skew) < abs(best_skew):
            best_skew = skew
            best_lambda = float(lam)

    transformed = np.log(arr) if best_lambda == 0 else (arr**best_lambda - 1) / best_lambda

    return MathResult(
        analysis_name=name,
        description=(
            "The Box-Cox transform finds the optimal lambda parameter "
            "that makes the data as close to normally distributed as possible."
        ),
        value={"transformed": transformed, "lambda": best_lambda},
        interpretation=(
            f"Applied Box-Cox transform with lambda={best_lambda:.4f} (skewness={best_skew:.4f})."
        ),
        assumptions=["Data is positive."],
        warnings=warnings_list,
        metadata={"n": n, "lambda": best_lambda},
        visualization_recommendations=["histogram"],
    )


def yeo_johnson_transform(
    data: Any,
    name: str = "yeo_johnson",
) -> MathResult:
    """Apply the Yeo-Johnson power transformation.

    Unlike Box-Cox, the Yeo-Johnson transform can handle negative
    values.

    Parameters
    ----------
    data : array-like
        The input data.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the transformed data and lambda.
    """
    arr = _validate_numeric(data)
    n = arr.size

    # Find optimal lambda
    best_lambda = 0.0
    best_skew = float("inf")
    for lam in np.linspace(-2, 2, 41):
        transformed = _yeo_johnson(arr, lam)
        mean_t = float(np.mean(transformed))
        std_t = float(np.std(transformed, ddof=1))
        skew = float(np.mean(((transformed - mean_t) / std_t) ** 3)) if std_t > 0 else 0.0
        if abs(skew) < abs(best_skew):
            best_skew = skew
            best_lambda = float(lam)

    transformed = _yeo_johnson(arr, best_lambda)

    return MathResult(
        analysis_name=name,
        description=(
            "The Yeo-Johnson transform is a power transformation that "
            "can handle negative values, unlike Box-Cox."
        ),
        value={"transformed": transformed, "lambda": best_lambda},
        interpretation=(
            f"Applied Yeo-Johnson transform with lambda={best_lambda:.4f} "
            f"(skewness={best_skew:.4f})."
        ),
        assumptions=["Data is numeric."],
        warnings=[],
        metadata={"n": n, "lambda": best_lambda},
        visualization_recommendations=["histogram"],
    )


def _yeo_johnson(data: np.ndarray, lam: float) -> np.ndarray:
    """Compute the Yeo-Johnson transform for a given lambda."""
    result = np.zeros_like(data)
    pos_mask = data >= 0
    neg_mask = ~pos_mask

    if lam != 0:
        result[pos_mask] = ((data[pos_mask] + 1) ** lam - 1) / lam
        result[neg_mask] = -((-data[neg_mask] + 1) ** (2 - lam) - 1) / (2 - lam)
    else:
        result[pos_mask] = np.log(data[pos_mask] + 1)
        result[neg_mask] = -np.log(-data[neg_mask] + 1)

    return result


# ---------------------------------------------------------------------------
# Cleaning
# ---------------------------------------------------------------------------


def winsorize(
    data: Any,
    limits: tuple[float, float] = (0.05, 0.05),
    name: str = "winsorize",
) -> MathResult:
    """Winsorize data by clipping extreme values.

    Values below the lower percentile are set to the lower percentile
    value, and values above the upper percentile are set to the upper
    percentile value.

    Parameters
    ----------
    data : array-like
        The input data.
    limits : tuple of float, optional
        The lower and upper percentile limits, by default (0.05, 0.05)
        (i.e. 5th and 95th percentiles).
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the winsorized data.
    """
    arr = _validate_numeric(data)
    n = arr.size
    lower_pct, upper_pct = limits

    lower_bound = float(np.percentile(arr, lower_pct * 100))
    upper_bound = float(np.percentile(arr, (1 - upper_pct) * 100))

    winsorized = np.clip(arr, lower_bound, upper_bound)
    n_clipped = int(np.sum((arr < lower_bound) | (arr > upper_bound)))

    return MathResult(
        analysis_name=name,
        description=("Winsorization clips extreme values to the specified percentile bounds."),
        value=winsorized,
        interpretation=(
            f"Winsorized {n} values: {n_clipped} clipped "
            f"(bounds: [{lower_bound:.4f}, {upper_bound:.4f}])."
        ),
        assumptions=["Data is numeric."],
        warnings=[],
        metadata={
            "n": n,
            "lower_bound": lower_bound,
            "upper_bound": upper_bound,
            "n_clipped": n_clipped,
        },
        visualization_recommendations=["histogram"],
    )


def clip(
    data: Any,
    lower: float | None = None,
    upper: float | None = None,
    name: str = "clip",
) -> MathResult:
    """Clip data to the specified range.

    Parameters
    ----------
    data : array-like
        The input data.
    lower : float, optional
        The lower bound.  If ``None``, no lower clipping.
    upper : float, optional
        The upper bound.  If ``None``, no upper clipping.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the clipped data.
    """
    arr = _validate_numeric(data)
    n = arr.size

    clipped = np.clip(arr, lower, upper)
    n_clipped = int(
        np.sum((arr < lower) if lower is not None else False)
        | (np.sum((arr > upper) if upper is not None else False))
    )

    return MathResult(
        analysis_name=name,
        description=(f"Clipping data to the range [{lower}, {upper}]."),
        value=clipped,
        interpretation=(f"Clipped {n} values: {n_clipped} values outside bounds."),
        assumptions=["Data is numeric."],
        warnings=[],
        metadata={"n": n, "lower": lower, "upper": upper, "n_clipped": n_clipped},
        visualization_recommendations=["histogram"],
    )


def fill_missing(
    data: Any,
    method: str = "mean",
    name: str = "fill_missing",
) -> MathResult:
    """Fill missing values in the data.

    Parameters
    ----------
    data : array-like
        The input data.
    method : str, optional
        The fill method: ``"mean"``, ``"median"``, ``"mode"``,
        ``"forward"``, ``"backward"``, or ``"zero"``, by default
        ``"mean"``.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the filled data.
    """
    arr = _validate_numeric(data)
    n = arr.size
    n_missing = int(np.sum(np.isnan(arr)))

    if n_missing == 0:
        return MathResult(
            analysis_name=name,
            description="No missing values found.",
            value=arr,
            interpretation="No missing values to fill.",
            assumptions=["Data is numeric."],
            warnings=[],
            metadata={"n": n, "n_missing": 0, "method": method},
            visualization_recommendations=["histogram"],
        )

    if method == "mean":
        fill_value = float(np.nanmean(arr))
    elif method == "median":
        fill_value = float(np.nanmedian(arr))
    elif method == "mode":
        fill_value = float(pd.Series(arr).mode().iloc[0])
    elif method == "zero":
        fill_value = 0.0
    elif method == "forward":
        series = pd.Series(arr)
        filled = series.ffill().bfill().to_numpy()
        return MathResult(
            analysis_name=name,
            description=f"Forward-filled {n_missing} missing values.",
            value=filled,
            interpretation=f"Filled {n_missing} missing values using forward fill.",
            assumptions=["Data is numeric."],
            warnings=[],
            metadata={"n": n, "n_missing": n_missing, "method": method},
            visualization_recommendations=["histogram"],
        )
    elif method == "backward":
        series = pd.Series(arr)
        filled = series.bfill().ffill().to_numpy()
        return MathResult(
            analysis_name=name,
            description=f"Backward-filled {n_missing} missing values.",
            value=filled,
            interpretation=f"Filled {n_missing} missing values using backward fill.",
            assumptions=["Data is numeric."],
            warnings=[],
            metadata={"n": n, "n_missing": n_missing, "method": method},
            visualization_recommendations=["histogram"],
        )
    else:
        raise ValueError(
            f"Unknown method '{method}'. Use 'mean', 'median', 'mode', "
            f"'forward', 'backward', or 'zero'."
        )

    filled = np.where(np.isnan(arr), fill_value, arr)

    return MathResult(
        analysis_name=name,
        description=f"Filled {n_missing} missing values using {method}.",
        value=filled,
        interpretation=f"Filled {n_missing} missing values with {method}={fill_value:.4f}.",
        assumptions=["Data is numeric."],
        warnings=[],
        metadata={"n": n, "n_missing": n_missing, "method": method, "fill_value": fill_value},
        visualization_recommendations=["histogram"],
    )


def drop_missing(
    data: Any,
    name: str = "drop_missing",
) -> MathResult:
    """Drop missing values from the data.

    Parameters
    ----------
    data : array-like
        The input data.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the cleaned data.
    """
    arr = _validate_numeric(data)
    n_original = arr.size
    cleaned = arr[~np.isnan(arr)]
    n_cleaned = cleaned.size
    n_dropped = n_original - n_cleaned

    return MathResult(
        analysis_name=name,
        description=("Drop missing values from the data."),
        value=cleaned,
        interpretation=(f"Dropped {n_dropped} missing values ({n_original} → {n_cleaned})."),
        assumptions=["Data is numeric."],
        warnings=[],
        metadata={"n_original": n_original, "n_cleaned": n_cleaned, "n_dropped": n_dropped},
        visualization_recommendations=["histogram"],
    )


# ---------------------------------------------------------------------------
# Rolling window helpers
# ---------------------------------------------------------------------------


def rolling_window(
    data: Any,
    window: int = 20,
    func: str = "mean",
    name: str = "rolling_window",
) -> MathResult:
    """Apply a rolling window function to the data.

    Parameters
    ----------
    data : array-like
        The input data.
    window : int, optional
        The rolling window size, by default 20.
    func : str, optional
        The function to apply: ``"mean"``, ``"std"``, ``"min"``,
        ``"max"``, ``"sum"``, or ``"median"``, by default ``"mean"``.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the rolling result.
    """
    arr = _validate_numeric(data)
    n = arr.size

    if window < 1:
        raise ValueError("window must be at least 1.")
    if window > n:
        raise ValueError(f"window ({window}) cannot exceed data length ({n}).")

    series = pd.Series(arr)
    func_map = {
        "mean": series.rolling(window=window).mean(),
        "std": series.rolling(window=window).std(),
        "min": series.rolling(window=window).min(),
        "max": series.rolling(window=window).max(),
        "sum": series.rolling(window=window).sum(),
        "median": series.rolling(window=window).median(),
    }

    if func not in func_map:
        raise ValueError(f"Unknown function '{func}'. Use one of: {list(func_map.keys())}")

    result = func_map[func]

    return MathResult(
        analysis_name=name,
        description=(f"Rolling {func} with window={window}."),
        value=result,
        interpretation=(f"Computed rolling {func} with window={window} over {n} observations."),
        assumptions=[
            "Data is numeric.",
            f"Window size: {window}.",
        ],
        warnings=[],
        metadata={"n": n, "window": window, "func": func},
        visualization_recommendations=["line_chart"],
    )


def rolling_zscore(
    data: Any,
    window: int = 20,
    name: str = "rolling_zscore",
) -> MathResult:
    """Compute the rolling z-score.

    .. math::

        z_t = \\frac{x_t - \\bar{x}_t}{\\sigma_t}

    Parameters
    ----------
    data : array-like
        The input data.
    window : int, optional
        The rolling window size, by default 20.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the rolling z-scores.
    """
    arr = _validate_numeric(data)
    n = arr.size

    if window < 2:
        raise ValueError("window must be at least 2 for z-score.")
    if window > n:
        raise ValueError(f"window ({window}) cannot exceed data length ({n}).")

    series = pd.Series(arr)
    rolling_mean = series.rolling(window=window).mean()
    rolling_std = series.rolling(window=window).std()
    zscore = (series - rolling_mean) / rolling_std

    return MathResult(
        analysis_name=name,
        description=(f"Rolling z-score with window={window}."),
        value=zscore,
        interpretation=(f"Computed rolling z-score with window={window} over {n} observations."),
        assumptions=[
            "Data is numeric.",
            f"Window size: {window}.",
        ],
        warnings=[],
        metadata={"n": n, "window": window},
        visualization_recommendations=["line_chart"],
    )


def rolling_quantile(
    data: Any,
    window: int = 20,
    quantile: float = 0.5,
    name: str = "rolling_quantile",
) -> MathResult:
    """Compute the rolling quantile.

    Parameters
    ----------
    data : array-like
        The input data.
    window : int, optional
        The rolling window size, by default 20.
    quantile : float, optional
        The quantile to compute (0 to 1), by default 0.5 (median).
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the rolling quantile.
    """
    arr = _validate_numeric(data)
    n = arr.size

    if not 0 <= quantile <= 1:
        raise ValueError("quantile must be in [0, 1].")
    if window < 1:
        raise ValueError("window must be at least 1.")
    if window > n:
        raise ValueError(f"window ({window}) cannot exceed data length ({n}).")

    series = pd.Series(arr)
    result = series.rolling(window=window).quantile(quantile)

    return MathResult(
        analysis_name=name,
        description=(f"Rolling quantile (q={quantile}) with window={window}."),
        value=result,
        interpretation=(
            f"Computed rolling quantile (q={quantile}) with window={window} over {n} observations."
        ),
        assumptions=[
            "Data is numeric.",
            f"Window size: {window}.",
        ],
        warnings=[],
        metadata={"n": n, "window": window, "quantile": quantile},
        visualization_recommendations=["line_chart"],
    )


# ---------------------------------------------------------------------------
# Module-level run function for MathEngine integration
# ---------------------------------------------------------------------------


def run(
    df: pd.DataFrame,
    columns: list[str] | None = None,
    window: int = 20,
) -> list[MathResult]:
    """Run math utility analyses on the DataFrame.

    Parameters
    ----------
    df : pandas.DataFrame
        The input data.
    columns : list of str, optional
        Columns to analyze.  If ``None``, all numeric columns.
    window : int, optional
        Rolling window size.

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
        if len(series) == 0:
            continue

        try:
            results.append(standardize(series, name=f"{col}_standardize"))
        except Exception as exc:
            logger.warning("standardize failed for %s: %s", col, exc)

        try:
            results.append(min_max_scale(series, name=f"{col}_min_max_scale"))
        except Exception as exc:
            logger.warning("min_max_scale failed for %s: %s", col, exc)

        try:
            results.append(robust_scale(series, name=f"{col}_robust_scale"))
        except Exception as exc:
            logger.warning("robust_scale failed for %s: %s", col, exc)

        try:
            results.append(normalize(series, name=f"{col}_normalize"))
        except Exception as exc:
            logger.warning("normalize failed for %s: %s", col, exc)

        try:
            results.append(log_transform(series, name=f"{col}_log_transform"))
        except Exception as exc:
            logger.warning("log_transform failed for %s: %s", col, exc)

        try:
            results.append(box_cox_transform(series, name=f"{col}_box_cox"))
        except Exception as exc:
            logger.warning("box_cox failed for %s: %s", col, exc)

        try:
            results.append(yeo_johnson_transform(series, name=f"{col}_yeo_johnson"))
        except Exception as exc:
            logger.warning("yeo_johnson failed for %s: %s", col, exc)

        try:
            results.append(winsorize(series, name=f"{col}_winsorize"))
        except Exception as exc:
            logger.warning("winsorize failed for %s: %s", col, exc)

        if len(series) >= window:
            try:
                results.append(rolling_zscore(series, window=window, name=f"{col}_rolling_zscore"))
            except Exception as exc:
                logger.warning("rolling_zscore failed for %s: %s", col, exc)

            try:
                results.append(rolling_quantile(series, window=window, name=f"{col}_rolling_quantile"))
            except Exception as exc:
                logger.warning("rolling_quantile failed for %s: %s", col, exc)

    return results
