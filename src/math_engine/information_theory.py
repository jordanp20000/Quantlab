"""Information theory module for QuantLab.

This module provides reusable information-theoretic utilities,
including Shannon entropy, rolling entropy, conditional entropy,
joint entropy, relative entropy (KL divergence), Jensen-Shannon
divergence, and mutual information.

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


def _to_probability_distribution(data: np.ndarray, bins: int = 30) -> np.ndarray:
    """Convert data to a probability distribution via histogram."""
    counts, _ = np.histogram(data, bins=bins, density=False)
    total = counts.sum()
    if total == 0:
        return np.ones(bins) / bins
    return counts / total


# ---------------------------------------------------------------------------
# Entropy
# ---------------------------------------------------------------------------


def shannon_entropy(
    data: Any,
    bins: int = 30,
    name: str = "shannon_entropy",
) -> MathResult:
    """Compute the Shannon entropy of the data.

    Shannon entropy measures the uncertainty or information content
    of a random variable.

    .. math::

        H(X) = -\\sum_{i} p_i \\log_2 p_i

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
        A result object containing the entropy.
    """
    arr = _validate_numeric(data)
    n = arr.size
    probs = _to_probability_distribution(arr, bins)
    probs = probs[probs > 0]
    entropy = float(-np.sum(probs * np.log2(probs)))

    return MathResult(
        analysis_name=name,
        description=(
            "Shannon entropy measures the uncertainty or information content of a random variable."
        ),
        value=entropy,
        interpretation=(f"Shannon entropy: {entropy:.4f} bits."),
        assumptions=[
            "Data is discretized into bins.",
            f"Bins: {bins}.",
        ],
        warnings=[],
        metadata={"n": n, "bins": bins},
        visualization_recommendations=["histogram"],
    )


def rolling_entropy(
    data: Any,
    window: int = 20,
    bins: int = 10,
    name: str = "rolling_entropy",
) -> MathResult:
    """Compute rolling Shannon entropy.

    Parameters
    ----------
    data : array-like
        The input data.
    window : int, optional
        Rolling window size, by default 20.
    bins : int, optional
        Number of histogram bins, by default 10.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the rolling entropy series.
    """
    arr = _validate_numeric(data)
    n = arr.size

    if window > n:
        raise ValueError(f"window ({window}) cannot exceed data length ({n}).")

    series = pd.Series(arr)
    rolling_ent = series.rolling(window=window).apply(
        lambda x: _compute_entropy(np.asarray(x, dtype=float), bins), raw=True
    )

    return MathResult(
        analysis_name=name,
        description=(f"Rolling Shannon entropy with window={window}."),
        value=rolling_ent,
        interpretation=(f"Computed rolling entropy with window={window} over {n} observations."),
        assumptions=[
            "Data is discretized into bins.",
            f"Window: {window}, Bins: {bins}.",
        ],
        warnings=[],
        metadata={"n": n, "window": window, "bins": bins},
        visualization_recommendations=["line_chart"],
    )


def _compute_entropy(data: np.ndarray, bins: int = 10) -> float:
    """Helper to compute Shannon entropy of a 1-D array."""
    if len(data) == 0:
        return 0.0
    probs = _to_probability_distribution(data, bins)
    probs = probs[probs > 0]
    return float(-np.sum(probs * np.log2(probs)))


def conditional_entropy(
    x: Any,
    y: Any,
    bins: int = 30,
    name: str = "conditional_entropy",
) -> MathResult:
    """Compute the conditional entropy H(X|Y).

    .. math::

        H(X|Y) = -\\sum_{x,y} p(x,y) \\log_2 \\frac{p(x,y)}{p(y)}

    Parameters
    ----------
    x : array-like
        The first variable.
    y : array-like
        The conditioning variable.
    bins : int, optional
        Number of histogram bins, by default 30.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the conditional entropy.
    """
    x_arr = _validate_numeric(x, "x")
    y_arr = _validate_numeric(y, "y")

    if x_arr.size != y_arr.size:
        raise ValueError("x and y must have the same length.")

    n = x_arr.size
    # 2D histogram
    hist_2d, _, _ = np.histogram2d(x_arr, y_arr, bins=bins)
    p_xy = hist_2d / hist_2d.sum()
    p_y = np.sum(p_xy, axis=0)

    # H(X|Y) = -sum p(x,y) * log2(p(x,y) / p(y))
    mask = p_xy > 0
    p_y_safe = np.where(p_y > 0, p_y, 1)
    cond_ent = float(-np.sum(p_xy[mask] * np.log2(p_xy[mask] / p_y_safe[mask % len(p_y_safe)])))

    return MathResult(
        analysis_name=name,
        description=("Conditional entropy H(X|Y) measures the remaining uncertainty in X given Y."),
        value=cond_ent,
        interpretation=(f"Conditional entropy H(X|Y): {cond_ent:.4f} bits."),
        assumptions=[
            "Data is discretized into bins.",
            f"Bins: {bins}.",
        ],
        warnings=[],
        metadata={"n": n, "bins": bins},
        visualization_recommendations=["heatmap"],
    )


def joint_entropy(
    x: Any,
    y: Any,
    bins: int = 30,
    name: str = "joint_entropy",
) -> MathResult:
    """Compute the joint entropy H(X, Y).

    .. math::

        H(X, Y) = -\\sum_{x,y} p(x,y) \\log_2 p(x,y)

    Parameters
    ----------
    x : array-like
        The first variable.
    y : array-like
        The second variable.
    bins : int, optional
        Number of histogram bins, by default 30.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the joint entropy.
    """
    x_arr = _validate_numeric(x, "x")
    y_arr = _validate_numeric(y, "y")

    if x_arr.size != y_arr.size:
        raise ValueError("x and y must have the same length.")

    n = x_arr.size
    hist_2d, _, _ = np.histogram2d(x_arr, y_arr, bins=bins)
    p_xy = hist_2d / hist_2d.sum()
    p_xy = p_xy[p_xy > 0]
    j_ent = float(-np.sum(p_xy * np.log2(p_xy)))

    return MathResult(
        analysis_name=name,
        description=(
            "Joint entropy H(X, Y) measures the total uncertainty "
            "in the joint distribution of X and Y."
        ),
        value=j_ent,
        interpretation=(f"Joint entropy H(X, Y): {j_ent:.4f} bits."),
        assumptions=[
            "Data is discretized into bins.",
            f"Bins: {bins}.",
        ],
        warnings=[],
        metadata={"n": n, "bins": bins},
        visualization_recommendations=["heatmap"],
    )


def relative_entropy(
    p: Any,
    q: Any,
    bins: int = 30,
    name: str = "kl_divergence",
) -> MathResult:
    """Compute the Kullback-Leibler (KL) divergence.

    KL divergence measures how one probability distribution diverges
    from a second, expected probability distribution.

    .. math::

        D_{KL}(P \\| Q) = \\sum_{i} p_i \\log \\frac{p_i}{q_i}

    Parameters
    ----------
    p : array-like
        The first distribution (data).
    q : array-like
        The second distribution (data).
    bins : int, optional
        Number of histogram bins, by default 30.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the KL divergence.
    """
    p_arr = _validate_numeric(p, "p")
    q_arr = _validate_numeric(q, "q")

    p_probs = _to_probability_distribution(p_arr, bins)
    q_probs = _to_probability_distribution(q_arr, bins)

    # Avoid division by zero
    mask = (p_probs > 0) & (q_probs > 0)
    kl_div = float(np.sum(p_probs[mask] * np.log(p_probs[mask] / q_probs[mask])))

    return MathResult(
        analysis_name=name,
        description=(
            "Kullback-Leibler (KL) divergence measures how one "
            "probability distribution diverges from a second, expected "
            "probability distribution."
        ),
        value=kl_div,
        interpretation=(f"KL divergence: {kl_div:.6f} nats."),
        assumptions=[
            "Data is discretized into bins.",
            f"Bins: {bins}.",
        ],
        warnings=[],
        metadata={"n_p": p_arr.size, "n_q": q_arr.size, "bins": bins},
        visualization_recommendations=["histogram"],
    )


def jensen_shannon_divergence(
    p: Any,
    q: Any,
    bins: int = 30,
    name: str = "js_divergence",
) -> MathResult:
    """Compute the Jensen-Shannon divergence.

    JS divergence is a symmetric, smoothed version of KL divergence.

    .. math::

        D_{JS}(P \\| Q) = \\frac{1}{2} D_{KL}(P \\| M) + \\frac{1}{2} D_{KL}(Q \\| M)

    where :math:`M = \\frac{1}{2}(P + Q)`.

    Parameters
    ----------
    p : array-like
        The first distribution (data).
    q : array-like
        The second distribution (data).
    bins : int, optional
        Number of histogram bins, by default 30.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the JS divergence.
    """
    p_arr = _validate_numeric(p, "p")
    q_arr = _validate_numeric(q, "q")

    p_probs = _to_probability_distribution(p_arr, bins)
    q_probs = _to_probability_distribution(q_arr, bins)
    m_probs = 0.5 * (p_probs + q_probs)

    mask_p = (p_probs > 0) & (m_probs > 0)
    mask_q = (q_probs > 0) & (m_probs > 0)

    kl_pm = float(np.sum(p_probs[mask_p] * np.log(p_probs[mask_p] / m_probs[mask_p])))
    kl_qm = float(np.sum(q_probs[mask_q] * np.log(q_probs[mask_q] / m_probs[mask_q])))
    js_div = 0.5 * kl_pm + 0.5 * kl_qm

    return MathResult(
        analysis_name=name,
        description=(
            "Jensen-Shannon divergence is a symmetric, smoothed version of KL divergence."
        ),
        value=js_div,
        interpretation=(f"JS divergence: {js_div:.6f} nats."),
        assumptions=[
            "Data is discretized into bins.",
            f"Bins: {bins}.",
        ],
        warnings=[],
        metadata={"n_p": p_arr.size, "n_q": q_arr.size, "bins": bins},
        visualization_recommendations=["histogram"],
    )


def mutual_information(
    x: Any,
    y: Any,
    bins: int = 30,
    name: str = "mutual_information",
) -> MathResult:
    """Compute the mutual information I(X; Y).

    Mutual information measures the amount of information obtained
    about one random variable through observing another.

    .. math::

        I(X; Y) = H(X) + H(Y) - H(X, Y)

    Parameters
    ----------
    x : array-like
        The first variable.
    y : array-like
        The second variable.
    bins : int, optional
        Number of histogram bins, by default 30.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the mutual information.
    """
    x_arr = _validate_numeric(x, "x")
    y_arr = _validate_numeric(y, "y")

    if x_arr.size != y_arr.size:
        raise ValueError("x and y must have the same length.")

    n = x_arr.size

    # H(X)
    p_x = _to_probability_distribution(x_arr, bins)
    p_x = p_x[p_x > 0]
    h_x = float(-np.sum(p_x * np.log2(p_x)))

    # H(Y)
    p_y = _to_probability_distribution(y_arr, bins)
    p_y = p_y[p_y > 0]
    h_y = float(-np.sum(p_y * np.log2(p_y)))

    # H(X, Y)
    hist_2d, _, _ = np.histogram2d(x_arr, y_arr, bins=bins)
    p_xy = hist_2d / hist_2d.sum()
    p_xy = p_xy[p_xy > 0]
    h_xy = float(-np.sum(p_xy * np.log2(p_xy)))

    mi = h_x + h_y - h_xy

    return MathResult(
        analysis_name=name,
        description=(
            "Mutual information I(X; Y) measures the amount of "
            "information obtained about one random variable through "
            "observing another."
        ),
        value=mi,
        interpretation=(f"Mutual information: {mi:.4f} bits."),
        assumptions=[
            "Data is discretized into bins.",
            f"Bins: {bins}.",
        ],
        warnings=[],
        metadata={"n": n, "bins": bins},
        visualization_recommendations=["heatmap"],
    )


# ---------------------------------------------------------------------------
# Module-level run function for MathEngine integration
# ---------------------------------------------------------------------------


def run(
    df: pd.DataFrame,
    columns: list[str] | None = None,
    window: int = 20,
) -> list[MathResult]:
    """Run information theory analyses on the DataFrame.

    Parameters
    ----------
    df : pandas.DataFrame
        The input data.
    columns : list of str, optional
        Columns to analyze.  If ``None``, all numeric columns.
    window : int, optional
        Rolling window size for rolling entropy.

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
            results.append(shannon_entropy(series, name=f"{col}_shannon_entropy"))
        except Exception as exc:
            logger.warning("shannon_entropy failed for %s: %s", col, exc)

        if len(series) >= window:
            try:
                results.append(rolling_entropy(series, window=window, name=f"{col}_rolling_entropy"))
            except Exception as exc:
                logger.warning("rolling_entropy failed for %s: %s", col, exc)

    # Pairwise mutual information for first two columns
    if len(columns) >= 2:
        col1, col2 = columns[0], columns[1]
        s1 = df[col1].dropna()
        s2 = df[col2].dropna()
        min_len = min(len(s1), len(s2))
        if min_len >= 2:
            try:
                results.append(
                    mutual_information(
                        s1.iloc[:min_len],
                        s2.iloc[:min_len],
                        name=f"{col1}_{col2}_mutual_information",
                    )
                )
            except Exception as exc:
                logger.warning("mutual_information failed: %s", exc)

    return results
