"""Spectral analysis module for QuantLab.

This module provides reusable spectral analysis utilities, including
Fast Fourier Transform (FFT), inverse FFT, power spectrum, Welch's
method for power spectral density estimation, periodogram, and
spectral entropy.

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
# Spectral Analysis
# ---------------------------------------------------------------------------


def fast_fourier_transform(
    data: Any,
    name: str = "fft",
) -> MathResult:
    """Compute the Fast Fourier Transform (FFT) of the data.

    The FFT is an efficient algorithm for computing the discrete
    Fourier transform (DFT) and its inverse.

    Parameters
    ----------
    data : array-like
        The input signal.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the FFT coefficients.
    """
    arr = _validate_numeric(data)
    n = arr.size
    fft_vals = np.fft.fft(arr)
    frequencies = np.fft.fftfreq(n)

    return MathResult(
        analysis_name=name,
        description=(
            "The Fast Fourier Transform (FFT) is an efficient algorithm "
            "for computing the discrete Fourier transform (DFT) and "
            "its inverse."
        ),
        value={"fft": fft_vals, "frequencies": frequencies},
        interpretation=(f"Computed FFT of {n} data points."),
        assumptions=["Data is a discrete signal."],
        warnings=[],
        metadata={"n": n},
        visualization_recommendations=["line_chart"],
    )


def inverse_fast_fourier_transform(
    fft_data: Any,
    name: str = "ifft",
) -> MathResult:
    """Compute the inverse FFT.

    Parameters
    ----------
    fft_data : array-like
        The FFT coefficients.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the reconstructed signal.
    """
    arr = np.asarray(fft_data, dtype=complex)
    n = arr.size
    signal = np.fft.ifft(arr)

    return MathResult(
        analysis_name=name,
        description=(
            "The inverse FFT reconstructs the original signal from "
            "its frequency-domain representation."
        ),
        value=signal,
        interpretation=(f"Reconstructed signal of {n} data points."),
        assumptions=["Input is valid FFT coefficients."],
        warnings=[],
        metadata={"n": n},
        visualization_recommendations=["line_chart"],
    )


def power_spectrum(
    data: Any,
    name: str = "power_spectrum",
) -> MathResult:
    """Compute the power spectrum of the data.

    The power spectrum shows the power present in each frequency
    component of the signal.

    Parameters
    ----------
    data : array-like
        The input signal.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the power spectrum.
    """
    arr = _validate_numeric(data)
    n = arr.size
    fft_vals = np.fft.fft(arr)
    power = np.abs(fft_vals) ** 2
    frequencies = np.fft.fftfreq(n)

    return MathResult(
        analysis_name=name,
        description=(
            "The power spectrum shows the power present in each frequency component of the signal."
        ),
        value={"power": power, "frequencies": frequencies},
        interpretation=(f"Computed power spectrum of {n} data points."),
        assumptions=["Data is a discrete signal."],
        warnings=[],
        metadata={"n": n},
        visualization_recommendations=["line_chart"],
    )


def welch_psd(
    data: Any,
    window: int = 256,
    overlap: int | None = None,
    name: str = "welch_psd",
) -> MathResult:
    """Estimate the power spectral density using Welch's method.

    Welch's method divides the signal into overlapping segments,
    computes a periodogram for each, and averages them.

    Parameters
    ----------
    data : array-like
        The input signal.
    window : int, optional
        Segment length, by default 256.
    overlap : int, optional
        Overlap between segments.  If ``None``, uses 50% overlap.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the PSD estimate.
    """
    arr = _validate_numeric(data)
    n = arr.size

    if overlap is None:
        overlap = window // 2

    if window > n:
        window = n

    # Number of segments
    step = window - overlap
    n_segments = max(1, (n - window) // step + 1)

    psd_sum = np.zeros(window // 2 + 1)
    for i in range(n_segments):
        start = i * step
        segment = arr[start : start + window]
        # Apply Hann window
        hann = np.hanning(window)
        windowed = segment * hann
        fft_vals = np.fft.rfft(windowed)
        psd_sum += np.abs(fft_vals) ** 2

    psd = psd_sum / n_segments
    frequencies = np.fft.rfftfreq(window)

    return MathResult(
        analysis_name=name,
        description=(
            "Welch's method estimates the power spectral density by "
            "averaging periodograms of overlapping segments."
        ),
        value={"psd": psd, "frequencies": frequencies},
        interpretation=(
            f"Estimated PSD with {n_segments} segments, window={window}, overlap={overlap}."
        ),
        assumptions=[
            "Data is a stationary signal.",
            f"Window: {window}, Overlap: {overlap}.",
        ],
        warnings=[],
        metadata={"n": n, "window": window, "overlap": overlap, "n_segments": n_segments},
        visualization_recommendations=["line_chart"],
    )


def periodogram(
    data: Any,
    name: str = "periodogram",
) -> MathResult:
    """Compute the periodogram of the data.

    The periodogram is an estimate of the spectral density of a signal.

    Parameters
    ----------
    data : array-like
        The input signal.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the periodogram.
    """
    arr = _validate_numeric(data)
    n = arr.size
    fft_vals = np.fft.fft(arr)
    power = np.abs(fft_vals) ** 2 / n
    frequencies = np.fft.fftfreq(n)

    return MathResult(
        analysis_name=name,
        description=("The periodogram is an estimate of the spectral density of a signal."),
        value={"power": power, "frequencies": frequencies},
        interpretation=(f"Computed periodogram of {n} data points."),
        assumptions=["Data is a discrete signal."],
        warnings=[],
        metadata={"n": n},
        visualization_recommendations=["line_chart"],
    )


def spectral_entropy(
    data: Any,
    name: str = "spectral_entropy",
) -> MathResult:
    """Compute the spectral entropy of the data.

    Spectral entropy measures the complexity of the frequency
    distribution of a signal.

    .. math::

        H = -\\sum_{i} p_i \\log_2 p_i

    where :math:`p_i` is the normalized power at frequency :math:`i`.

    Parameters
    ----------
    data : array-like
        The input signal.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the spectral entropy.
    """
    arr = _validate_numeric(data)
    n = arr.size
    fft_vals = np.fft.fft(arr)
    power = np.abs(fft_vals) ** 2
    total_power = np.sum(power)
    if total_power == 0:
        entropy = 0.0
    else:
        probs = power / total_power
        probs = probs[probs > 0]
        entropy = float(-np.sum(probs * np.log2(probs)))

    return MathResult(
        analysis_name=name,
        description=(
            "Spectral entropy measures the complexity of the frequency distribution of a signal."
        ),
        value=entropy,
        interpretation=(f"Spectral entropy: {entropy:.4f} bits."),
        assumptions=["Data is a discrete signal."],
        warnings=[] if total_power > 0 else ["Total power is zero."],
        metadata={"n": n},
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
    """Run spectral analysis on the DataFrame.

    Parameters
    ----------
    df : pandas.DataFrame
        The input data.
    columns : list of str, optional
        Columns to analyze.  If ``None``, all numeric columns.
    window : int, optional
        Window size for Welch's method.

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
            results.append(fast_fourier_transform(series, name=f"{col}_fft"))
        except Exception as exc:
            logger.warning("fft failed for %s: %s", col, exc)

        try:
            results.append(power_spectrum(series, name=f"{col}_power_spectrum"))
        except Exception as exc:
            logger.warning("power_spectrum failed for %s: %s", col, exc)

        try:
            results.append(
                welch_psd(series, window=min(window, len(series)), name=f"{col}_welch_psd")
            )
        except Exception as exc:
            logger.warning("welch_psd failed for %s: %s", col, exc)

        try:
            results.append(periodogram(series, name=f"{col}_periodogram"))
        except Exception as exc:
            logger.warning("periodogram failed for %s: %s", col, exc)

        try:
            results.append(spectral_entropy(series, name=f"{col}_spectral_entropy"))
        except Exception as exc:
            logger.warning("spectral_entropy failed for %s: %s", col, exc)

    return results
