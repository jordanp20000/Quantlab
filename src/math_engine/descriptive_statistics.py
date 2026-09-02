"""Descriptive statistics module for QuantLab.

This module provides reusable statistical functions for descriptive
analysis, including measures of central tendency, dispersion, shape,
and distributional characteristics.

All functions return :class:`MathResult` objects that include the
computed value(s), interpretation, assumptions, and warnings.

Typical usage::

    from math_engine.descriptive_statistics import arithmetic_mean

    result = arithmetic_mean(data)
    print(result.value)
    print(result.interpretation)
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from pandas_utils import scalar_float

from .result import MathResult

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Input validation helpers
# ---------------------------------------------------------------------------


def _validate_numeric(data: Any, name: str = "data") -> np.ndarray:
    """Validate and convert input to a 1-D numpy array of floats.

    Parameters
    ----------
    data : array-like
        The input data to validate.
    name : str
        The parameter name for error messages.

    Returns
    -------
    numpy.ndarray
        A 1-D float array.

    Raises
    ------
    ValueError
        If the data is empty or contains no finite values.
    TypeError
        If the data cannot be converted to numeric.
    """
    if data is None:
        raise ValueError(f"{name} must not be None.")

    if isinstance(data, pd.Series):
        arr = data.to_numpy(dtype=float)
    elif isinstance(data, pd.DataFrame):
        raise TypeError(f"{name} must be a Series or array-like, not a DataFrame.")
    else:
        arr = np.asarray(data, dtype=float)

    arr = np.ravel(arr)

    if arr.size == 0:
        raise ValueError(f"{name} must not be empty.")

    return arr


def _validate_weights(weights: Any, n: int) -> np.ndarray:
    """Validate a weights array.

    Parameters
    ----------
    weights : array-like
        The weights to validate.
    n : int
        Expected number of weights.

    Returns
    -------
    numpy.ndarray
        A 1-D float array of weights.

    Raises
    ------
    ValueError
        If weights are empty, negative, or length mismatch.
    """
    w = np.asarray(weights, dtype=float)
    w = np.ravel(w)

    if w.size == 0:
        raise ValueError("weights must not be empty.")

    if w.size != n:
        raise ValueError(f"weights length ({w.size}) must match data length ({n}).")

    if np.any(w < 0):
        raise ValueError("weights must be non-negative.")

    return w


# ---------------------------------------------------------------------------
# Measures of Central Tendency
# ---------------------------------------------------------------------------


def arithmetic_mean(
    data: Any,
    name: str = "arithmetic_mean",
) -> MathResult:
    """Compute the arithmetic mean.

    The arithmetic mean is the sum of all values divided by the count
    of values.  It is the most common measure of central tendency but
    is sensitive to outliers.

    .. math::

        \\bar{x} = \\frac{1}{n} \\sum_{i=1}^{n} x_i

    Parameters
    ----------
    data : array-like
        The input data.
    name : str, optional
        The analysis name for the result, by default
        ``"arithmetic_mean"``.

    Returns
    -------
    MathResult
        A result object containing the mean value, interpretation,
        assumptions, and warnings.
    """
    arr = _validate_numeric(data)
    n = arr.size
    mean_val = float(np.mean(arr))

    warnings: list[str] = []
    if np.any(~np.isfinite(arr)):
        warnings.append("Data contains non-finite values (inf/nan).")

    return MathResult(
        analysis_name=name,
        description=(
            "The arithmetic mean is the sum of all values divided by "
            "the count of values.  It is the most common measure of "
            "central tendency but is sensitive to outliers."
        ),
        value=mean_val,
        interpretation=(f"The average value is {mean_val:.4f} across {n} observations."),
        assumptions=[
            "Data is numeric.",
            "All observations are equally weighted.",
        ],
        warnings=warnings,
        metadata={"n": n},
        visualization_recommendations=["histogram", "box_plot"],
    )


def geometric_mean(
    data: Any,
    name: str = "geometric_mean",
) -> MathResult:
    """Compute the geometric mean.

    The geometric mean is the n-th root of the product of all values.
    It is appropriate for data that are multiplicative in nature, such
    as growth rates or ratios.

    .. math::

        \\text{GM} = \\left( \\prod_{i=1}^{n} x_i \\right)^{1/n}

    Parameters
    ----------
    data : array-like
        The input data.  All values must be positive.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the geometric mean.
    """
    arr = _validate_numeric(data)
    n = arr.size

    warnings: list[str] = []
    if np.any(arr <= 0):
        warnings.append(
            "Data contains non-positive values; geometric mean is undefined.  Returning NaN."
        )
        return MathResult(
            analysis_name=name,
            description=(
                "The geometric mean is the n-th root of the product "
                "of all values.  Appropriate for multiplicative data."
            ),
            value=float("nan"),
            interpretation=("Geometric mean is undefined for non-positive data."),
            assumptions=["All values must be positive."],
            warnings=warnings,
            metadata={"n": n},
            visualization_recommendations=["histogram"],
        )

    gm_val = float(np.exp(np.mean(np.log(arr))))

    return MathResult(
        analysis_name=name,
        description=(
            "The geometric mean is the n-th root of the product of "
            "all values.  Appropriate for multiplicative data such as "
            "growth rates or ratios."
        ),
        value=gm_val,
        interpretation=(f"The geometric mean is {gm_val:.4f} across {n} observations."),
        assumptions=[
            "All values are positive.",
            "Data is multiplicative in nature.",
        ],
        warnings=warnings,
        metadata={"n": n},
        visualization_recommendations=["histogram"],
    )


def harmonic_mean(
    data: Any,
    name: str = "harmonic_mean",
) -> MathResult:
    """Compute the harmonic mean.

    The harmonic mean is the reciprocal of the arithmetic mean of the
    reciprocals.  It is appropriate for rates and ratios, such as
    price-earnings ratios or speeds.

    .. math::

        \\text{HM} = \\frac{n}{\\sum_{i=1}^{n} \\frac{1}{x_i}}

    Parameters
    ----------
    data : array-like
        The input data.  All values must be non-zero.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the harmonic mean.
    """
    arr = _validate_numeric(data)
    n = arr.size

    warnings: list[str] = []
    if np.any(arr == 0):
        warnings.append("Data contains zero values; harmonic mean is undefined. Returning NaN.")
        return MathResult(
            analysis_name=name,
            description=(
                "The harmonic mean is the reciprocal of the arithmetic "
                "mean of the reciprocals.  Appropriate for rates and "
                "ratios."
            ),
            value=float("nan"),
            interpretation=("Harmonic mean is undefined for data containing zeros."),
            assumptions=["All values must be non-zero."],
            warnings=warnings,
            metadata={"n": n},
            visualization_recommendations=["histogram"],
        )

    hm_val = float(n / np.sum(1.0 / arr))

    return MathResult(
        analysis_name=name,
        description=(
            "The harmonic mean is the reciprocal of the arithmetic "
            "mean of the reciprocals.  Appropriate for rates and "
            "ratios such as price-earnings ratios or speeds."
        ),
        value=hm_val,
        interpretation=(f"The harmonic mean is {hm_val:.4f} across {n} observations."),
        assumptions=[
            "All values are non-zero.",
            "Data represents rates or ratios.",
        ],
        warnings=warnings,
        metadata={"n": n},
        visualization_recommendations=["histogram"],
    )


def weighted_mean(
    data: Any,
    weights: Any,
    name: str = "weighted_mean",
) -> MathResult:
    """Compute the weighted arithmetic mean.

    The weighted mean assigns different importance (weights) to each
    observation.

    .. math::

        \\bar{x}_w = \\frac{\\sum_{i=1}^{n} w_i x_i}{\\sum_{i=1}^{n} w_i}

    Parameters
    ----------
    data : array-like
        The input data.
    weights : array-like
        The weights for each observation.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the weighted mean.
    """
    arr = _validate_numeric(data)
    n = arr.size
    w = _validate_weights(weights, n)

    total_w = float(np.sum(w))
    if total_w == 0:
        raise ValueError("Sum of weights must not be zero.")

    wm_val = float(np.sum(w * arr) / total_w)

    return MathResult(
        analysis_name=name,
        description=(
            "The weighted arithmetic mean assigns different importance "
            "(weights) to each observation."
        ),
        value=wm_val,
        interpretation=(f"The weighted mean is {wm_val:.4f} across {n} observations."),
        assumptions=[
            "Data is numeric.",
            "Weights are non-negative and sum to a non-zero value.",
        ],
        warnings=[],
        metadata={"n": n, "sum_of_weights": total_w},
        visualization_recommendations=["histogram"],
    )


def trimmed_mean(
    data: Any,
    proportion: float = 0.1,
    name: str = "trimmed_mean",
) -> MathResult:
    """Compute the trimmed mean.

    The trimmed mean removes a specified proportion of the smallest and
    largest values before computing the arithmetic mean.  This makes it
    more robust to outliers than the standard arithmetic mean.

    Parameters
    ----------
    data : array-like
        The input data.
    proportion : float, optional
        The proportion of values to trim from each end, by default 0.1
        (i.e. 10% from each tail).
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the trimmed mean.
    """
    arr = _validate_numeric(data)
    n = arr.size

    if not 0 <= proportion < 0.5:
        raise ValueError("proportion must be in [0, 0.5).")

    sorted_arr = np.sort(arr)
    k = int(np.floor(n * proportion))
    trimmed = sorted_arr[k : n - k] if k > 0 else sorted_arr
    tm_val = float(np.mean(trimmed))

    return MathResult(
        analysis_name=name,
        description=(
            f"The trimmed mean removes {proportion:.0%} of the smallest "
            f"and largest values before computing the arithmetic mean. "
            f"This makes it more robust to outliers."
        ),
        value=tm_val,
        interpretation=(
            f"The trimmed mean is {tm_val:.4f} after removing {k} values from each tail."
        ),
        assumptions=[
            "Data is numeric.",
            f"Proportion trimmed: {proportion:.0%} from each tail.",
        ],
        warnings=[],
        metadata={"n": n, "trimmed_count": k, "proportion": proportion},
        visualization_recommendations=["histogram", "box_plot"],
    )


def median(
    data: Any,
    name: str = "median",
) -> MathResult:
    """Compute the median.

    The median is the middle value of a sorted dataset.  It is robust
    to outliers and is a better measure of central tendency for
    skewed distributions.

    Parameters
    ----------
    data : array-like
        The input data.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the median.
    """
    arr = _validate_numeric(data)
    n = arr.size
    med_val = float(np.median(arr))

    return MathResult(
        analysis_name=name,
        description=(
            "The median is the middle value of a sorted dataset.  It is "
            "robust to outliers and is a better measure of central "
            "tendency for skewed distributions."
        ),
        value=med_val,
        interpretation=(f"The median is {med_val:.4f} across {n} observations."),
        assumptions=["Data is numeric."],
        warnings=[],
        metadata={"n": n},
        visualization_recommendations=["histogram", "box_plot"],
    )


def mode(
    data: Any,
    name: str = "mode",
) -> MathResult:
    """Compute the mode.

    The mode is the most frequently occurring value(s) in the dataset.
    A dataset may have one mode (unimodal), multiple modes
    (multimodal), or no mode at all.

    Parameters
    ----------
    data : array-like
        The input data.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the mode(s).
    """
    arr = _validate_numeric(data)
    n = arr.size

    # Use pandas for mode computation (handles ties)
    series = pd.Series(arr)
    modes = series.mode().to_numpy()

    if len(modes) == 0:
        mode_val = float("nan")
        interpretation = "No mode found."
    elif len(modes) == 1:
        mode_val = float(modes[0])
        interpretation = f"The mode is {mode_val:.4f}."
    else:
        mode_val = modes.tolist()
        interpretation = (
            f"The data is multimodal with {len(modes)} modes: {[f'{m:.4f}' for m in modes]}."
        )

    return MathResult(
        analysis_name=name,
        description=(
            "The mode is the most frequently occurring value(s) in the "
            "dataset.  A dataset may be unimodal, multimodal, or have "
            "no mode."
        ),
        value=mode_val,
        interpretation=interpretation,
        assumptions=["Data is numeric."],
        warnings=[],
        metadata={"n": n, "num_modes": len(modes)},
        visualization_recommendations=["histogram"],
    )


# ---------------------------------------------------------------------------
# Measures of Dispersion
# ---------------------------------------------------------------------------


def variance(
    data: Any,
    ddof: int = 1,
    name: str = "variance",
) -> MathResult:
    """Compute the variance.

    The variance measures the average squared deviation from the mean.
    A higher variance indicates greater spread in the data.

    .. math::

        \\sigma^2 = \\frac{1}{n - d} \\sum_{i=1}^{n} (x_i - \\bar{x})^2

    where :math:`d` is the delta degrees of freedom (``ddof``).

    Parameters
    ----------
    data : array-like
        The input data.
    ddof : int, optional
        Delta degrees of freedom, by default 1 (sample variance).
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the variance.
    """
    arr = _validate_numeric(data)
    n = arr.size

    if n - ddof <= 0:
        raise ValueError(f"Not enough data points (n={n}) for ddof={ddof}.")

    var_val = float(np.var(arr, ddof=ddof))

    return MathResult(
        analysis_name=name,
        description=(
            "The variance measures the average squared deviation from "
            "the mean.  A higher variance indicates greater spread."
        ),
        value=var_val,
        interpretation=(f"The variance is {var_val:.4f} (ddof={ddof})."),
        assumptions=[
            "Data is numeric.",
            f"Delta degrees of freedom (ddof): {ddof}.",
        ],
        warnings=[],
        metadata={"n": n, "ddof": ddof},
        visualization_recommendations=["histogram", "box_plot"],
    )


def standard_deviation(
    data: Any,
    ddof: int = 1,
    name: str = "standard_deviation",
) -> MathResult:
    """Compute the standard deviation.

    The standard deviation is the square root of the variance.  It is
    expressed in the same units as the data, making it more
    interpretable than the variance.

    Parameters
    ----------
    data : array-like
        The input data.
    ddof : int, optional
        Delta degrees of freedom, by default 1 (sample std).
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the standard deviation.
    """
    arr = _validate_numeric(data)
    n = arr.size

    if n - ddof <= 0:
        raise ValueError(f"Not enough data points (n={n}) for ddof={ddof}.")

    std_val = float(np.std(arr, ddof=ddof))

    return MathResult(
        analysis_name=name,
        description=(
            "The standard deviation is the square root of the variance. "
            "It is expressed in the same units as the data."
        ),
        value=std_val,
        interpretation=(f"The standard deviation is {std_val:.4f} (ddof={ddof})."),
        assumptions=[
            "Data is numeric.",
            f"Delta degrees of freedom (ddof): {ddof}.",
        ],
        warnings=[],
        metadata={"n": n, "ddof": ddof},
        visualization_recommendations=["histogram", "box_plot"],
    )


def coefficient_of_variation(
    data: Any,
    ddof: int = 1,
    name: str = "coefficient_of_variation",
) -> MathResult:
    """Compute the coefficient of variation (CV).

    The coefficient of variation is the ratio of the standard deviation
    to the mean, expressed as a percentage.  It is a dimensionless
    measure of relative variability.

    .. math::

        \\text{CV} = \\frac{\\sigma}{\\bar{x}} \\times 100\\%

    Parameters
    ----------
    data : array-like
        The input data.
    ddof : int, optional
        Delta degrees of freedom, by default 1.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the coefficient of variation.
    """
    arr = _validate_numeric(data)
    n = arr.size

    if n - ddof <= 0:
        raise ValueError(f"Not enough data points (n={n}) for ddof={ddof}.")

    mean_val = float(np.mean(arr))
    if mean_val == 0:
        raise ValueError("Coefficient of variation is undefined when the mean is zero.")

    std_val = float(np.std(arr, ddof=ddof))
    cv_val = float(std_val / abs(mean_val) * 100)

    return MathResult(
        analysis_name=name,
        description=(
            "The coefficient of variation (CV) is the ratio of the "
            "standard deviation to the mean, expressed as a percentage. "
            "It is a dimensionless measure of relative variability."
        ),
        value=cv_val,
        interpretation=(
            f"The coefficient of variation is {cv_val:.2f}%, indicating "
            f"{'high' if cv_val > 50 else 'moderate' if cv_val > 15 else 'low'} "
            f"relative variability."
        ),
        assumptions=[
            "Data is numeric.",
            "Mean is non-zero.",
            f"Delta degrees of freedom (ddof): {ddof}.",
        ],
        warnings=[],
        metadata={"n": n, "ddof": ddof, "mean": mean_val, "std": std_val},
        visualization_recommendations=["histogram"],
    )


def interquartile_range(
    data: Any,
    name: str = "interquartile_range",
) -> MathResult:
    """Compute the interquartile range (IQR).

    The IQR is the range between the first quartile (25th percentile)
    and the third quartile (75th percentile).  It is a robust measure
    of statistical dispersion.

    .. math::

        \\text{IQR} = Q_3 - Q_1

    Parameters
    ----------
    data : array-like
        The input data.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the IQR.
    """
    arr = _validate_numeric(data)
    n = arr.size

    q1 = float(np.percentile(arr, 25))
    q3 = float(np.percentile(arr, 75))
    iqr_val = q3 - q1

    return MathResult(
        analysis_name=name,
        description=(
            "The interquartile range (IQR) is the range between the "
            "first quartile (25th percentile) and the third quartile "
            "(75th percentile).  It is a robust measure of dispersion."
        ),
        value=iqr_val,
        interpretation=(f"The IQR is {iqr_val:.4f} (Q1={q1:.4f}, Q3={q3:.4f})."),
        assumptions=["Data is numeric."],
        warnings=[],
        metadata={"n": n, "q1": q1, "q3": q3},
        visualization_recommendations=["box_plot"],
    )


def median_absolute_deviation(
    data: Any,
    name: str = "median_absolute_deviation",
) -> MathResult:
    """Compute the median absolute deviation (MAD).

    The MAD is the median of the absolute deviations from the median.
    It is a robust measure of statistical dispersion.

    .. math::

        \\text{MAD} = \\text{median}(|x_i - \\text{median}(x)|)

    Parameters
    ----------
    data : array-like
        The input data.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the MAD.
    """
    arr = _validate_numeric(data)
    n = arr.size

    med = float(np.median(arr))
    mad_val = float(np.median(np.abs(arr - med)))

    return MathResult(
        analysis_name=name,
        description=(
            "The median absolute deviation (MAD) is the median of the "
            "absolute deviations from the median.  It is a robust "
            "measure of statistical dispersion."
        ),
        value=mad_val,
        interpretation=(f"The MAD is {mad_val:.4f} (median={med:.4f})."),
        assumptions=["Data is numeric."],
        warnings=[],
        metadata={"n": n, "median": med},
        visualization_recommendations=["box_plot"],
    )


# ---------------------------------------------------------------------------
# Measures of Shape
# ---------------------------------------------------------------------------


def skewness(
    data: Any,
    name: str = "skewness",
) -> MathResult:
    """Compute the skewness.

    Skewness measures the asymmetry of the probability distribution.
    A positive skew indicates a longer right tail; a negative skew
    indicates a longer left tail.

    .. math::

        \\text{Skew} = \\frac{n}{(n-1)(n-2)} \\sum_{i=1}^{n}
        \\left( \\frac{x_i - \\bar{x}}{\\sigma} \\right)^3

    Parameters
    ----------
    data : array-like
        The input data.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the skewness.
    """
    arr = _validate_numeric(data)
    n = arr.size

    if n < 3:
        raise ValueError(f"Skewness requires at least 3 data points (n={n}).")

    mean_val = float(np.mean(arr))
    std_val = float(np.std(arr, ddof=1))

    if std_val == 0:
        skew_val = 0.0
        interpretation = "Skewness is 0 (constant data)."
    else:
        skew_val = float(
            np.mean(((arr - mean_val) / std_val) ** 3)
            * (n * np.sqrt((n - 1.0) * (n - 2.0)))
            / (n - 2.0)
            if n > 2
            else 0.0
        )
        # Use scipy-style formula for consistency
        skew_val = scalar_float(pd.Series(arr).skew())

        if skew_val > 0.5:
            interpretation = (
                f"Skewness is {skew_val:.4f}, indicating a right-skewed "
                f"(positively skewed) distribution."
            )
        elif skew_val < -0.5:
            interpretation = (
                f"Skewness is {skew_val:.4f}, indicating a left-skewed "
                f"(negatively skewed) distribution."
            )
        else:
            interpretation = (
                f"Skewness is {skew_val:.4f}, indicating an approximately symmetrical distribution."
            )

    return MathResult(
        analysis_name=name,
        description=(
            "Skewness measures the asymmetry of the probability "
            "distribution.  Positive skew indicates a longer right "
            "tail; negative skew indicates a longer left tail."
        ),
        value=skew_val,
        interpretation=interpretation,
        assumptions=[
            "Data is numeric.",
            "Sample size >= 3.",
        ],
        warnings=[] if std_val > 0 else ["Standard deviation is zero."],
        metadata={"n": n, "mean": mean_val, "std": std_val},
        visualization_recommendations=["histogram"],
    )


def kurtosis(
    data: Any,
    name: str = "kurtosis",
) -> MathResult:
    """Compute the excess kurtosis.

    Kurtosis measures the "tailedness" of the probability distribution.
    Excess kurtosis is the kurtosis minus 3, so that a normal
    distribution has excess kurtosis of 0.

    Parameters
    ----------
    data : array-like
        The input data.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the excess kurtosis.
    """
    arr = _validate_numeric(data)
    n = arr.size

    if n < 4:
        raise ValueError(f"Kurtosis requires at least 4 data points (n={n}).")

    kurt_val = scalar_float(pd.Series(arr).kurt())

    if kurt_val > 0:
        interpretation = (
            f"Excess kurtosis is {kurt_val:.4f}, indicating a "
            f"leptokurtic distribution (heavier tails than normal)."
        )
    elif kurt_val < 0:
        interpretation = (
            f"Excess kurtosis is {kurt_val:.4f}, indicating a "
            f"platykurtic distribution (lighter tails than normal)."
        )
    else:
        interpretation = (
            f"Excess kurtosis is {kurt_val:.4f}, indicating a "
            f"mesokurtic distribution (similar to normal)."
        )

    return MathResult(
        analysis_name=name,
        description=(
            "Kurtosis measures the 'tailedness' of the probability "
            "distribution.  Excess kurtosis (kurtosis - 3) is reported "
            "so that a normal distribution has excess kurtosis of 0."
        ),
        value=kurt_val,
        interpretation=interpretation,
        assumptions=[
            "Data is numeric.",
            "Sample size >= 4.",
        ],
        warnings=[],
        metadata={"n": n},
        visualization_recommendations=["histogram"],
    )


# ---------------------------------------------------------------------------
# Rolling Moments
# ---------------------------------------------------------------------------


def rolling_moments(
    data: Any,
    window: int = 20,
    name: str = "rolling_moments",
) -> MathResult:
    """Compute rolling moments (mean, std, min, max).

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
        A result object containing a DataFrame of rolling moments.
    """
    arr = _validate_numeric(data)
    n = arr.size

    if window < 1:
        raise ValueError("window must be at least 1.")

    if window > n:
        raise ValueError(f"window ({window}) cannot exceed data length ({n}).")

    series = pd.Series(arr)
    rolling = series.rolling(window=window)

    result_df = pd.DataFrame(
        {
            "rolling_mean": rolling.mean(),
            "rolling_std": rolling.std(),
            "rolling_min": rolling.min(),
            "rolling_max": rolling.max(),
        }
    )

    return MathResult(
        analysis_name=name,
        description=(f"Rolling moments (mean, std, min, max) computed with a window of {window}."),
        value=result_df,
        interpretation=(f"Computed rolling moments with window={window} over {n} observations."),
        assumptions=[
            "Data is numeric.",
            f"Window size: {window}.",
        ],
        warnings=[],
        metadata={"n": n, "window": window},
        visualization_recommendations=["line_chart"],
    )


# ---------------------------------------------------------------------------
# Quantiles and Percentiles
# ---------------------------------------------------------------------------


def quantiles(
    data: Any,
    q: float | list[float] = 0.5,
    name: str = "quantiles",
) -> MathResult:
    """Compute quantiles of the data.

    Parameters
    ----------
    data : array-like
        The input data.
    q : float or list of float, optional
        The quantile(s) to compute (0 to 1), by default 0.5 (median).
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the quantile(s).
    """
    arr = _validate_numeric(data)
    n = arr.size

    q_list = [float(q)] if isinstance(q, (int, float)) else [float(x) for x in q]

    for qi in q_list:
        if not 0 <= qi <= 1:
            raise ValueError(f"Quantile {qi} must be in [0, 1].")

    result = np.asarray(np.quantile(arr, q_list), dtype=float)

    value = float(result[0]) if len(q_list) == 1 else [float(r) for r in result]

    return MathResult(
        analysis_name=name,
        description=(
            "Quantiles divide the data into equal-sized groups. "
            "The q-th quantile is the value below which a fraction q "
            "of the data falls."
        ),
        value=value,
        interpretation=(f"Quantile(s) at {q_list}: {value}."),
        assumptions=["Data is numeric."],
        warnings=[],
        metadata={"n": n, "quantiles": q_list},
        visualization_recommendations=["histogram", "box_plot"],
    )


def percentiles(
    data: Any,
    p: float | list[float] = 50.0,
    name: str = "percentiles",
) -> MathResult:
    """Compute percentiles of the data.

    Parameters
    ----------
    data : array-like
        The input data.
    p : float or list of float, optional
        The percentile(s) to compute (0 to 100), by default 50.0.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the percentile(s).
    """
    arr = _validate_numeric(data)
    n = arr.size

    p_list = [float(p)] if isinstance(p, (int, float)) else [float(x) for x in p]

    for pi in p_list:
        if not 0 <= pi <= 100:
            raise ValueError(f"Percentile {pi} must be in [0, 100].")

    result = np.percentile(arr, p_list)

    value = float(result[0]) if len(p_list) == 1 else [float(r) for r in result]

    return MathResult(
        analysis_name=name,
        description=(
            "Percentiles divide the data into 100 equal-sized groups. "
            "The p-th percentile is the value below which a fraction "
            "p/100 of the data falls."
        ),
        value=value,
        interpretation=(f"Percentile(s) at {p_list}: {value}."),
        assumptions=["Data is numeric."],
        warnings=[],
        metadata={"n": n, "percentiles": p_list},
        visualization_recommendations=["histogram", "box_plot"],
    )


# ---------------------------------------------------------------------------
# Module-level run function for MathEngine integration
# ---------------------------------------------------------------------------


def run(
    df: pd.DataFrame,
    columns: list[str] | None = None,
    window: int = 20,
) -> list[MathResult]:
    """Run all descriptive statistics analyses on the DataFrame.

    Parameters
    ----------
    df : pandas.DataFrame
        The input data.
    columns : list of str, optional
        Columns to analyze.  If ``None``, all numeric columns.
    window : int, optional
        Rolling window size, by default 20.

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
            results.append(arithmetic_mean(series, name=f"{col}_arithmetic_mean"))
        except Exception as exc:
            logger.warning("arithmetic_mean failed for %s: %s", col, exc)

        try:
            results.append(geometric_mean(series, name=f"{col}_geometric_mean"))
        except Exception as exc:
            logger.warning("geometric_mean failed for %s: %s", col, exc)

        try:
            results.append(harmonic_mean(series, name=f"{col}_harmonic_mean"))
        except Exception as exc:
            logger.warning("harmonic_mean failed for %s: %s", col, exc)

        try:
            results.append(median(series, name=f"{col}_median"))
        except Exception as exc:
            logger.warning("median failed for %s: %s", col, exc)

        try:
            results.append(mode(series, name=f"{col}_mode"))
        except Exception as exc:
            logger.warning("mode failed for %s: %s", col, exc)

        try:
            results.append(variance(series, name=f"{col}_variance"))
        except Exception as exc:
            logger.warning("variance failed for %s: %s", col, exc)

        try:
            results.append(standard_deviation(series, name=f"{col}_std"))
        except Exception as exc:
            logger.warning("standard_deviation failed for %s: %s", col, exc)

        try:
            results.append(coefficient_of_variation(series, name=f"{col}_cv"))
        except Exception as exc:
            logger.warning("coefficient_of_variation failed for %s: %s", col, exc)

        try:
            results.append(interquartile_range(series, name=f"{col}_iqr"))
        except Exception as exc:
            logger.warning("interquartile_range failed for %s: %s", col, exc)

        try:
            results.append(median_absolute_deviation(series, name=f"{col}_mad"))
        except Exception as exc:
            logger.warning("median_absolute_deviation failed for %s: %s", col, exc)

        try:
            results.append(skewness(series, name=f"{col}_skewness"))
        except Exception as exc:
            logger.warning("skewness failed for %s: %s", col, exc)

        try:
            results.append(kurtosis(series, name=f"{col}_kurtosis"))
        except Exception as exc:
            logger.warning("kurtosis failed for %s: %s", col, exc)

        if len(series) >= window:
            try:
                results.append(rolling_moments(series, window=window, name=f"{col}_rolling_moments"))
            except Exception as exc:
                logger.warning("rolling_moments failed for %s: %s", col, exc)

        try:
            results.append(quantiles(series, q=[0.25, 0.5, 0.75], name=f"{col}_quantiles"))
        except Exception as exc:
            logger.warning("quantiles failed for %s: %s", col, exc)

        try:
            results.append(percentiles(series, p=[25, 50, 75], name=f"{col}_percentiles"))
        except Exception as exc:
            logger.warning("percentiles failed for %s: %s", col, exc)

    return results
