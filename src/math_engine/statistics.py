"""Reusable statistical functions for QuantLab.

This module provides a collection of pure, reusable statistical functions
that operate on pandas Series and numpy arrays.  Each function is designed
to be composable — the output of one can be fed directly into another —
and to handle common edge cases (empty input, all-NaN, insufficient
window size, division by zero) gracefully by returning ``NaN`` rather
than raising.

Functions
---------
rolling_zscore
    Standardized score over a rolling window.
ewma
    Exponentially weighted moving average.
covariance
    Covariance between two series (rolling or overall).
correlation
    Pearson correlation between two series (rolling or overall).
skewness
    Asymmetry of the distribution (rolling or overall).
kurtosis
    Tail-heaviness of the distribution (rolling or overall).
rolling_variance
    Variance over a rolling window.
mean_absolute_deviation
    Mean absolute deviation from the mean (rolling or overall).
entropy
    Shannon entropy of a series' value distribution.
autocorrelation
    Serial correlation at a given lag.
rolling_quantile
    Quantile over a rolling window.
"""

from __future__ import annotations

import logging
import warnings
from typing import Union, cast, overload

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Type alias for inputs that can be converted to a pandas Series.
SeriesLike = Union[pd.Series, np.ndarray, list, "pd.Series"]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _to_series(data: SeriesLike) -> pd.Series:
    """Convert *data* to a :class:`pandas.Series` if it is not already one.

    Parameters
    ----------
    data : pandas.Series, numpy.ndarray, or list
        The input data.

    Returns
    -------
    pandas.Series
        A Series wrapping *data*.
    """
    if isinstance(data, pd.Series):
        return data
    return pd.Series(data)


def _as_series(result: object) -> pd.Series:
    """Narrow a pandas ``Series | DataFrame`` union result to a Series.

    pandas 3.x types rolling/ewm aggregators as returning
    ``Series | DataFrame`` (because they also accept DataFrame input).
    At runtime a Series input always yields a Series, so assert that
    here for the type checker.
    """
    if isinstance(result, pd.Series):
        return result
    raise TypeError(
        "Expected a pandas Series result, got " + type(result).__name__
    )


# ---------------------------------------------------------------------------
# Rolling statistics
# ---------------------------------------------------------------------------


def rolling_zscore(
    series: SeriesLike,
    window: int = 20,
    min_periods: int | None = None,
) -> pd.Series:
    """Calculate the rolling z-score of a series.

    The z-score at each point is computed as::

        z_t = (x_t - mean_t) / std_t

    where ``mean_t`` and ``std_t`` are the rolling mean and rolling
    standard deviation over the preceding *window* observations.

    Parameters
    ----------
    series : pandas.Series, numpy.ndarray, or list
        The input data.
    window : int, optional
        Rolling window size in number of observations, by default 20.
    min_periods : int, optional
        Minimum number of observations in the window required to have
        a value (otherwise ``NaN``).  Defaults to *window*.

    Returns
    -------
    pandas.Series
        A Series of rolling z-scores aligned with the input index.
    """
    s = _to_series(series)
    rolling_mean = s.rolling(window=window, min_periods=min_periods).mean()
    rolling_std = s.rolling(window=window, min_periods=min_periods).std()
    return (s - rolling_mean) / rolling_std


def ewma(
    series: SeriesLike,
    span: int = 20,
    adjust: bool = False,
) -> pd.Series:
    """Calculate the Exponentially Weighted Moving Average (EWMA).

    The EWMA applies exponentially decreasing weights to past
    observations, giving more importance to recent values.  The
    smoothing factor is ``alpha = 2 / (span + 1)``.

    Parameters
    ----------
    series : pandas.Series, numpy.ndarray, or list
        The input data.
    span : int, optional
        The span for the EWMA.  Larger values produce smoother averages.
        By default 20.
    adjust : bool, optional
        Whether to use the adjusted (bias-corrected) formula, by
        default ``False``.

    Returns
    -------
    pandas.Series
        A Series of EWMA values aligned with the input index.
    """
    s = _to_series(series)
    return _as_series(s.ewm(span=span, adjust=adjust).mean())


def rolling_variance(
    series: SeriesLike,
    window: int = 20,
    min_periods: int | None = None,
) -> pd.Series:
    """Calculate the rolling variance of a series.

    Parameters
    ----------
    series : pandas.Series, numpy.ndarray, or list
        The input data.
    window : int, optional
        Rolling window size in number of observations, by default 20.
    min_periods : int, optional
        Minimum number of observations in the window required to have
        a value (otherwise ``NaN``).  Defaults to *window*.

    Returns
    -------
    pandas.Series
        A Series of rolling variance values aligned with the input index.
    """
    s = _to_series(series)
    return _as_series(s.rolling(window=window, min_periods=min_periods).var())


def rolling_quantile(
    series: SeriesLike,
    quantile: float = 0.5,
    window: int = 20,
    min_periods: int | None = None,
) -> pd.Series:
    """Calculate the rolling quantile of a series.

    Parameters
    ----------
    series : pandas.Series, numpy.ndarray, or list
        The input data.
    quantile : float, optional
        The quantile to compute (between 0 and 1), by default 0.5
        (the median).
    window : int, optional
        Rolling window size in number of observations, by default 20.
    min_periods : int, optional
        Minimum number of observations in the window required to have
        a value (otherwise ``NaN``).  Defaults to *window*.

    Returns
    -------
    pandas.Series
        A Series of rolling quantile values aligned with the input index.
    """
    s = _to_series(series)
    return _as_series(s.rolling(window=window, min_periods=min_periods).quantile(quantile))


# ---------------------------------------------------------------------------
# Bivariate statistics
# ---------------------------------------------------------------------------


def covariance(
    series1: SeriesLike,
    series2: SeriesLike,
    window: int | None = None,
    min_periods: int | None = None,
) -> pd.Series | float:
    """Calculate the covariance between two series.

    When *window* is ``None`` the overall (scalar) covariance is
    returned.  When *window* is provided, a rolling covariance Series
    is returned.

    Parameters
    ----------
    series1 : pandas.Series, numpy.ndarray, or list
        The first input series.
    series2 : pandas.Series, numpy.ndarray, or list
        The second input series.
    window : int, optional
        Rolling window size.  If ``None`` (the default), the overall
        covariance is returned as a scalar.
    min_periods : int, optional
        Minimum number of observations in the window required to have
        a value (otherwise ``NaN``).  Only used when *window* is not
        ``None``.  Defaults to *window*.

    Returns
    -------
    pandas.Series or float
        A Series of rolling covariances (when *window* is given) or a
        scalar covariance value.
    """
    s1 = _to_series(series1)
    s2 = _to_series(series2)

    if window is not None:
        return _as_series(s1.rolling(window=window, min_periods=min_periods).cov(s2))
    return float(s1.cov(s2))


def correlation(
    series1: SeriesLike,
    series2: SeriesLike,
    window: int | None = None,
    min_periods: int | None = None,
) -> pd.Series | float:
    """Calculate the Pearson correlation between two series.

    When *window* is ``None`` the overall (scalar) correlation is
    returned.  When *window* is provided, a rolling correlation Series
    is returned.

    Parameters
    ----------
    series1 : pandas.Series, numpy.ndarray, or list
        The first input series.
    series2 : pandas.Series, numpy.ndarray, or list
        The second input series.
    window : int, optional
        Rolling window size.  If ``None`` (the default), the overall
        correlation is returned as a scalar.
    min_periods : int, optional
        Minimum number of observations in the window required to have
        a value (otherwise ``NaN``).  Only used when *window* is not
        ``None``.  Defaults to *window*.

    Returns
    -------
    pandas.Series or float
        A Series of rolling correlations (when *window* is given) or a
        scalar correlation value.
    """
    s1 = _to_series(series1)
    s2 = _to_series(series2)

    # A zero-variance series or a single overlapping pair makes pandas'
    # internal corrcoef emit both a "Degrees of freedom <= 0" message
    # (via warnings) and an "invalid value in divide" numpy error-state
    # warning.  The NaN result is the correct outcome in both cases.
    with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="Degrees of freedom <= 0", category=RuntimeWarning
        )
        if window is not None:
            return _as_series(s1.rolling(window=window, min_periods=min_periods).corr(s2))
        return float(s1.corr(s2))


# ---------------------------------------------------------------------------
# Distribution shape statistics
# ---------------------------------------------------------------------------


@overload
def skewness(
    series: SeriesLike,
    window: None = None,
    min_periods: int | None = None,
) -> float: ...


@overload
def skewness(
    series: SeriesLike,
    window: int,
    min_periods: int | None = None,
) -> pd.Series: ...


def skewness(
    series: SeriesLike,
    window: int | None = None,
    min_periods: int | None = None,
) -> pd.Series | float:
    """Calculate the skewness of a series.

    Skewness measures the asymmetry of the distribution.  Positive
    skewness indicates a longer right tail; negative skewness indicates
    a longer left tail.

    When *window* is ``None`` the overall (scalar) skewness is
    returned.  When *window* is provided, a rolling skewness Series
    is returned.

    Parameters
    ----------
    series : pandas.Series, numpy.ndarray, or list
        The input data.
    window : int, optional
        Rolling window size.  If ``None`` (the default), the overall
        skewness is returned as a scalar.
    min_periods : int, optional
        Minimum number of observations in the window required to have
        a value (otherwise ``NaN``).  Only used when *window* is not
        ``None``.  Defaults to *window*.

    Returns
    -------
    pandas.Series or float
        A Series of rolling skewness values (when *window* is given)
        or a scalar skewness value.
    """
    s = _to_series(series)

    if window is not None:
        return _as_series(s.rolling(window=window, min_periods=min_periods).skew())
    # pandas 3.x types Series.skew() as ``Series | float``; at runtime a
    # scalar is always returned here, so cast for the type checker.
    return float(cast("float", s.skew()))


@overload
def kurtosis(
    series: SeriesLike,
    window: None = None,
    min_periods: int | None = None,
    fisher: bool = True,
) -> float: ...


@overload
def kurtosis(
    series: SeriesLike,
    window: int,
    min_periods: int | None = None,
    fisher: bool = True,
) -> pd.Series: ...


def kurtosis(
    series: SeriesLike,
    window: int | None = None,
    min_periods: int | None = None,
    fisher: bool = True,
) -> pd.Series | float:
    """Calculate the kurtosis of a series.

    Kurtosis measures the "tailedness" of the distribution.  High
    kurtosis indicates heavy tails and a sharp peak; low kurtosis
    indicates light tails and a flatter peak.

    When *window* is ``None`` the overall (scalar) kurtosis is
    returned.  When *window* is provided, a rolling kurtosis Series
    is returned.

    Parameters
    ----------
    series : pandas.Series, numpy.ndarray, or list
        The input data.
    window : int, optional
        Rolling window size.  If ``None`` (the default), the overall
        kurtosis is returned as a scalar.
    min_periods : int, optional
        Minimum number of observations in the window required to have
        a value (otherwise ``NaN``).  Only used when *window* is not
        ``None``.  Defaults to *window*.
    fisher : bool, optional
        If ``True`` (the default), Fisher's definition is used (normal
        distribution → 0.0).  If ``False``, Pearson's definition is
        used (normal distribution → 3.0).

    Returns
    -------
    pandas.Series or float
        A Series of rolling kurtosis values (when *window* is given)
        or a scalar kurtosis value.
    """
    s = _to_series(series)

    if window is not None:
        result = _as_series(
            s.rolling(window=window, min_periods=min_periods).kurt()
        )
        # pandas rolling kurtosis is always excess (Fisher); Pearson is
        # excess + 3.  NaN values are unaffected by the shift.
        return result + 3.0 if not fisher else result
    # See skewness(): pandas 3.x types Series.kurt() as a union.
    excess = float(cast("float", s.kurt()))
    return excess + 3.0 if not fisher else excess


# ---------------------------------------------------------------------------
# Dispersion statistics
# ---------------------------------------------------------------------------


@overload
def mean_absolute_deviation(
    series: SeriesLike,
    window: None = None,
    min_periods: int | None = None,
) -> float: ...


@overload
def mean_absolute_deviation(
    series: SeriesLike,
    window: int,
    min_periods: int | None = None,
) -> pd.Series: ...


def mean_absolute_deviation(
    series: SeriesLike,
    window: int | None = None,
    min_periods: int | None = None,
) -> pd.Series | float:
    """Calculate the Mean Absolute Deviation (MAD) of a series.

    MAD is the average of the absolute deviations from the mean.  It is
    a robust measure of statistical dispersion that is less sensitive
    to outliers than the standard deviation.

    When *window* is ``None`` the overall (scalar) MAD is returned.
    When *window* is provided, a rolling MAD Series is returned.

    Parameters
    ----------
    series : pandas.Series, numpy.ndarray, or list
        The input data.
    window : int, optional
        Rolling window size.  If ``None`` (the default), the overall
        MAD is returned as a scalar.
    min_periods : int, optional
        Minimum number of observations in the window required to have
        a value (otherwise ``NaN``).  Only used when *window* is not
        ``None``.  Defaults to *window*.

    Returns
    -------
    pandas.Series or float
        A Series of rolling MAD values (when *window* is given) or a
        scalar MAD value.
    """
    s = _to_series(series)

    if window is not None:
        rolling_mean = s.rolling(window=window, min_periods=min_periods).mean()
        return _as_series(
            (s - rolling_mean).abs().rolling(window=window, min_periods=min_periods).mean()
        )
    return float((s - s.mean()).abs().mean())


# ---------------------------------------------------------------------------
# Information-theoretic statistics
# ---------------------------------------------------------------------------


def entropy(
    series: SeriesLike,
    bins: int = 10,
    base: float = 2.0,
) -> float:
    """Calculate the Shannon entropy of a series' value distribution.

    The series is discretized into *bins* equal-width intervals, and
    the entropy of the resulting probability distribution is computed
    as::

        H = -sum(p_i * log(p_i))

    where ``p_i`` is the proportion of observations falling in bin
    *i*.  Higher entropy indicates a more uniform distribution; lower
    entropy indicates concentration.

    Parameters
    ----------
    series : pandas.Series, numpy.ndarray, or list
        The input data.
    bins : int, optional
        Number of equal-width bins for discretization, by default 10.
    base : float, optional
        The logarithm base.  ``2`` gives bits (the default), ``np.e``
        gives nats, ``10`` gives bans.

    Returns
    -------
    float
        The Shannon entropy of the binned distribution.  Returns
        ``0.0`` for empty or constant input.
    """
    s = _to_series(series).dropna()

    if len(s) == 0:
        return 0.0

    # If all values are identical, entropy is 0.
    if s.nunique() == 1:
        return 0.0

    # Build a histogram and normalize to probabilities.
    counts, _ = np.histogram(s, bins=bins)
    total = counts.sum()
    if total == 0:
        return 0.0

    probs = counts / total
    # Only consider non-zero probabilities to avoid log(0).
    probs = probs[probs > 0]

    return float(-np.sum(probs * np.log(probs) / np.log(base)))


# ---------------------------------------------------------------------------
# Time-series statistics
# ---------------------------------------------------------------------------


def autocorrelation(
    series: SeriesLike,
    lag: int = 1,
) -> float:
    """Calculate the autocorrelation of a series at a given lag.

    Autocorrelation measures the linear correlation between the series
    and a lagged version of itself.  It ranges from -1 (perfect
    anti-correlation) to +1 (perfect correlation).

    Parameters
    ----------
    series : pandas.Series, numpy.ndarray, or list
        The input data.
    lag : int, optional
        The lag (number of periods to shift), by default 1.

    Returns
    -------
    float
        The autocorrelation coefficient at the given lag.  Returns
        ``NaN`` if the series has fewer than ``lag + 1`` non-null
        observations or if the standard deviation is zero.
    """
    s = _to_series(series)

    if lag < 0:
        raise ValueError(f"lag must be non-negative, got {lag}")

    if len(s) <= lag:
        return float("nan")

    # Autocorrelation at *lag* correlates ``len(s) - lag`` pairs; fewer
    # than 2 pairs cannot produce a meaningful coefficient and would make
    # numpy emit a "Degrees of freedom <= 0" RuntimeWarning.
    if len(s) - lag < 2:
        return float("nan")

    # A constant series has zero standard deviation and fewer than two
    # effective pairs can make pandas' internal corrcoef emit both a
    # "Degrees of freedom <= 0" message (via warnings) and an
    # "invalid value in divide" numpy error-state warning.  The NaN
    # result is the correct outcome in both cases.
    with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="Degrees of freedom <= 0", category=RuntimeWarning
        )
        return float(s.autocorr(lag=lag))
