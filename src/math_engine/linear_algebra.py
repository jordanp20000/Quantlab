"""Linear algebra module for QuantLab.

This module provides reusable linear algebra routines needed by
QuantLab, including matrix operations, eigenvalue decomposition,
singular value decomposition, and principal component analysis.

All functions return :class:`MathResult` objects.
"""

from __future__ import annotations

import logging
from typing import Any, Literal

import numpy as np
import pandas as pd

from .result import MathResult

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Input validation helpers
# ---------------------------------------------------------------------------


def _validate_matrix(data: Any, name: str = "data") -> np.ndarray:
    """Validate and convert input to a 2-D numpy array of floats.

    Parameters
    ----------
    data : array-like
        The input data to validate.
    name : str
        The parameter name for error messages.

    Returns
    -------
    numpy.ndarray
        A 2-D float array.

    Raises
    ------
    ValueError
        If the data is empty or not 2-D.
    TypeError
        If the data cannot be converted to numeric.
    """
    if data is None:
        raise ValueError(f"{name} must not be None.")

    if isinstance(data, pd.DataFrame):
        arr = data.to_numpy(dtype=float)
    else:
        arr = np.asarray(data, dtype=float)

    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)

    if arr.ndim != 2:
        raise ValueError(f"{name} must be 2-D, got {arr.ndim}-D.")

    if arr.size == 0:
        raise ValueError(f"{name} must not be empty.")

    return arr


# ---------------------------------------------------------------------------
# Matrix operations
# ---------------------------------------------------------------------------


def matrix_inverse(
    data: Any,
    name: str = "matrix_inverse",
) -> MathResult:
    """Compute the inverse of a square matrix.

    The inverse of a matrix :math:`A` is :math:`A^{-1}` such that
    :math:`A \\cdot A^{-1} = I`.  The matrix must be square and
    non-singular (i.e. its determinant must be non-zero).

    Parameters
    ----------
    data : array-like
        A square 2-D matrix.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the inverse matrix.
    """
    arr = _validate_matrix(data)
    n_rows, n_cols = arr.shape

    if n_rows != n_cols:
        raise ValueError(f"Matrix must be square (got {n_rows}x{n_cols}).")

    warnings: list[str] = []
    try:
        inv = np.linalg.inv(arr)
    except np.linalg.LinAlgError:
        warnings.append("Matrix is singular; inverse does not exist.")
        return MathResult(
            analysis_name=name,
            description="The inverse of a square matrix.",
            value=None,
            interpretation="Matrix is singular; inverse does not exist.",
            assumptions=["Matrix is square."],
            warnings=warnings,
            metadata={"shape": list(arr.shape)},
            visualization_recommendations=["heatmap"],
        )

    return MathResult(
        analysis_name=name,
        description=(
            "The inverse of a matrix A is A^{-1} such that "
            "A * A^{-1} = I.  The matrix must be square and non-singular."
        ),
        value=inv,
        interpretation=(f"Computed the inverse of a {n_rows}x{n_cols} matrix."),
        assumptions=["Matrix is square.", "Matrix is non-singular."],
        warnings=warnings,
        metadata={"shape": list(arr.shape)},
        visualization_recommendations=["heatmap"],
    )


def matrix_determinant(
    data: Any,
    name: str = "matrix_determinant",
) -> MathResult:
    """Compute the determinant of a square matrix.

    The determinant is a scalar value that can be computed from the
    elements of a square matrix.  It provides important information
    about the matrix, such as whether it is invertible (non-zero
    determinant) and the scaling factor of the linear transformation
    it represents.

    Parameters
    ----------
    data : array-like
        A square 2-D matrix.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the determinant.
    """
    arr = _validate_matrix(data)
    n_rows, n_cols = arr.shape

    if n_rows != n_cols:
        raise ValueError(f"Matrix must be square (got {n_rows}x{n_cols}).")

    det_val = float(np.linalg.det(arr))

    return MathResult(
        analysis_name=name,
        description=(
            "The determinant is a scalar value computed from the "
            "elements of a square matrix.  A non-zero determinant "
            "indicates the matrix is invertible."
        ),
        value=det_val,
        interpretation=(
            f"The determinant is {det_val:.6f}. "
            f"{'Matrix is invertible.' if abs(det_val) > 1e-10 else 'Matrix is singular.'}"
        ),
        assumptions=["Matrix is square."],
        warnings=[],
        metadata={"shape": list(arr.shape)},
        visualization_recommendations=[],
    )


def matrix_trace(
    data: Any,
    name: str = "matrix_trace",
) -> MathResult:
    """Compute the trace of a square matrix.

    The trace is the sum of the diagonal elements of a square matrix.
    It is equal to the sum of the matrix's eigenvalues.

    Parameters
    ----------
    data : array-like
        A square 2-D matrix.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the trace.
    """
    arr = _validate_matrix(data)
    n_rows, n_cols = arr.shape

    if n_rows != n_cols:
        raise ValueError(f"Matrix must be square (got {n_rows}x{n_cols}).")

    trace_val = float(np.trace(arr))

    return MathResult(
        analysis_name=name,
        description=(
            "The trace is the sum of the diagonal elements of a square "
            "matrix.  It is equal to the sum of the matrix's eigenvalues."
        ),
        value=trace_val,
        interpretation=f"The trace is {trace_val:.6f}.",
        assumptions=["Matrix is square."],
        warnings=[],
        metadata={"shape": list(arr.shape)},
        visualization_recommendations=[],
    )


def matrix_rank(
    data: Any,
    name: str = "matrix_rank",
) -> MathResult:
    """Compute the rank of a matrix.

    The rank of a matrix is the dimension of the vector space
    generated by its rows (or columns).  It is the maximum number of
    linearly independent rows or columns.

    Parameters
    ----------
    data : array-like
        A 2-D matrix.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the rank.
    """
    arr = _validate_matrix(data)
    rank_val = int(np.linalg.matrix_rank(arr))

    return MathResult(
        analysis_name=name,
        description=(
            "The rank of a matrix is the dimension of the vector "
            "space generated by its rows or columns.  It is the "
            "maximum number of linearly independent rows or columns."
        ),
        value=rank_val,
        interpretation=f"The matrix rank is {rank_val}.",
        assumptions=["Matrix is 2-D."],
        warnings=[],
        metadata={"shape": list(arr.shape)},
        visualization_recommendations=[],
    )


def matrix_norm(
    data: Any,
    ord: int | float | Literal["fro", "nuc"] | None = "fro",
    name: str = "matrix_norm",
) -> MathResult:
    """Compute the norm of a matrix.

    Parameters
    ----------
    data : array-like
        A 2-D matrix.
    ord : str or int or float, optional
        The order of the norm, by default ``"fro"`` (Frobenius norm).
        See :func:`numpy.linalg.norm` for available options.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the norm.
    """
    arr = _validate_matrix(data)
    norm_val = float(np.linalg.norm(arr, ord=ord))

    return MathResult(
        analysis_name=name,
        description=(f"The {ord} norm of a matrix is a scalar measure of its magnitude."),
        value=norm_val,
        interpretation=f"The matrix norm is {norm_val:.6f}.",
        assumptions=["Matrix is 2-D."],
        warnings=[],
        metadata={"shape": list(arr.shape), "ord": str(ord)},
        visualization_recommendations=[],
    )


def frobenius_norm(
    data: Any,
    name: str = "frobenius_norm",
) -> MathResult:
    """Compute the Frobenius norm of a matrix.

    The Frobenius norm is the square root of the sum of the absolute
    squares of the matrix elements.  It is equivalent to the Euclidean
    norm of the vectorized matrix.

    .. math::

        \\|A\\|_F = \\sqrt{\\sum_{i=1}^{m} \\sum_{j=1}^{n} |a_{ij}|^2}

    Parameters
    ----------
    data : array-like
        A 2-D matrix.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the Frobenius norm.
    """
    arr = _validate_matrix(data)
    frob_val = float(np.linalg.norm(arr, ord="fro"))

    return MathResult(
        analysis_name=name,
        description=(
            "The Frobenius norm is the square root of the sum of the "
            "absolute squares of the matrix elements."
        ),
        value=frob_val,
        interpretation=f"The Frobenius norm is {frob_val:.6f}.",
        assumptions=["Matrix is 2-D."],
        warnings=[],
        metadata={"shape": list(arr.shape)},
        visualization_recommendations=[],
    )


def condition_number(
    data: Any,
    name: str = "condition_number",
) -> MathResult:
    """Compute the condition number of a matrix.

    The condition number measures the sensitivity of the solution of a
    system of linear equations to errors in the data.  A high
    condition number indicates an ill-conditioned matrix.

    Parameters
    ----------
    data : array-like
        A 2-D matrix.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the condition number.
    """
    arr = _validate_matrix(data)
    cond_val = float(np.linalg.cond(arr))

    if cond_val > 1e12:
        interpretation = (
            f"The condition number is {cond_val:.2e}, indicating an "
            f"ill-conditioned matrix (numerically unstable)."
        )
    elif cond_val > 1e6:
        interpretation = (
            f"The condition number is {cond_val:.2e}, indicating a moderately conditioned matrix."
        )
    else:
        interpretation = (
            f"The condition number is {cond_val:.2e}, indicating a well-conditioned matrix."
        )

    return MathResult(
        analysis_name=name,
        description=(
            "The condition number measures the sensitivity of the "
            "solution of a system of linear equations to errors in "
            "the data.  A high condition number indicates an "
            "ill-conditioned matrix."
        ),
        value=cond_val,
        interpretation=interpretation,
        assumptions=["Matrix is 2-D."],
        warnings=[],
        metadata={"shape": list(arr.shape)},
        visualization_recommendations=[],
    )


def eigenvalues(
    data: Any,
    name: str = "eigenvalues",
) -> MathResult:
    """Compute the eigenvalues of a square matrix.

    Eigenvalues are the scalar values :math:`\\lambda` such that
    :math:`A v = \\lambda v` for some non-zero vector :math:`v`.

    Parameters
    ----------
    data : array-like
        A square 2-D matrix.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the eigenvalues.
    """
    arr = _validate_matrix(data)
    n_rows, n_cols = arr.shape

    if n_rows != n_cols:
        raise ValueError(f"Matrix must be square (got {n_rows}x{n_cols}).")

    eigvals = np.linalg.eigvals(arr)

    return MathResult(
        analysis_name=name,
        description=(
            "Eigenvalues are the scalar values lambda such that "
            "A * v = lambda * v for some non-zero vector v."
        ),
        value=eigvals,
        interpretation=(f"Computed {len(eigvals)} eigenvalues."),
        assumptions=["Matrix is square."],
        warnings=[],
        metadata={"shape": list(arr.shape)},
        visualization_recommendations=["line_chart"],
    )


def eigenvectors(
    data: Any,
    name: str = "eigenvectors",
) -> MathResult:
    """Compute the eigenvalues and eigenvectors of a square matrix.

    Parameters
    ----------
    data : array-like
        A square 2-D matrix.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the eigenvalues and eigenvectors.
    """
    arr = _validate_matrix(data)
    n_rows, n_cols = arr.shape

    if n_rows != n_cols:
        raise ValueError(f"Matrix must be square (got {n_rows}x{n_cols}).")

    eigvals, eigvecs = np.linalg.eig(arr)

    return MathResult(
        analysis_name=name,
        description=(
            "Eigenvectors are non-zero vectors that change at most by "
            "a scalar factor under a linear transformation."
        ),
        value={"eigenvalues": eigvals, "eigenvectors": eigvecs},
        interpretation=(f"Computed {len(eigvals)} eigenvalues and eigenvectors."),
        assumptions=["Matrix is square."],
        warnings=[],
        metadata={"shape": list(arr.shape)},
        visualization_recommendations=["heatmap"],
    )


def singular_value_decomposition(
    data: Any,
    name: str = "svd",
) -> MathResult:
    """Compute the Singular Value Decomposition (SVD) of a matrix.

    The SVD decomposes a matrix :math:`A` into :math:`U \\Sigma V^T`
    where :math:`U` and :math:`V` are orthogonal matrices and
    :math:`\\Sigma` is a diagonal matrix of singular values.

    Parameters
    ----------
    data : array-like
        A 2-D matrix.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing U, S, and Vt.
    """
    arr = _validate_matrix(data)
    U, S, Vt = np.linalg.svd(arr, full_matrices=False)

    return MathResult(
        analysis_name=name,
        description=(
            "The Singular Value Decomposition (SVD) decomposes a matrix "
            "A into U * Sigma * V^T, where U and V are orthogonal "
            "matrices and Sigma is a diagonal matrix of singular values."
        ),
        value={"U": U, "S": S, "Vt": Vt},
        interpretation=(f"Computed SVD with {len(S)} singular values."),
        assumptions=["Matrix is 2-D."],
        warnings=[],
        metadata={"shape": list(arr.shape)},
        visualization_recommendations=["heatmap"],
    )


def principal_component_analysis(
    data: Any,
    n_components: int = 2,
    name: str = "pca",
) -> MathResult:
    """Perform Principal Component Analysis (PCA).

    PCA is a dimensionality reduction technique that transforms the
    data into a new coordinate system such that the greatest variance
    lies on the first coordinate (first principal component).

    Parameters
    ----------
    data : array-like
        A 2-D matrix of observations (rows) x features (columns).
    n_components : int, optional
        Number of principal components to compute, by default 2.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the principal components and
        explained variance ratios.
    """
    arr = _validate_matrix(data)
    n_rows, n_cols = arr.shape

    if n_components > min(n_rows, n_cols):
        n_components = min(n_rows, n_cols)

    # Center the data
    centered = arr - np.mean(arr, axis=0)

    # Compute covariance matrix
    cov_matrix = np.cov(centered, rowvar=False)

    # Eigenvalue decomposition
    eigvals, eigvecs = np.linalg.eigh(cov_matrix)

    # Sort by descending eigenvalue
    idx = np.argsort(eigvals)[::-1]
    eigvals = eigvals[idx]
    eigvecs = eigvecs[:, idx]

    # Select top components
    components = eigvecs[:, :n_components]
    explained_variance = eigvals[:n_components]
    total_var = float(np.sum(eigvals))
    explained_variance_ratio = (
        explained_variance / total_var if total_var > 0 else explained_variance
    )

    # Project data
    projected = centered @ components

    return MathResult(
        analysis_name=name,
        description=(
            "Principal Component Analysis (PCA) is a dimensionality "
            "reduction technique that transforms data into a new "
            "coordinate system where the greatest variance lies on the "
            "first coordinate."
        ),
        value={
            "components": components,
            "explained_variance": explained_variance,
            "explained_variance_ratio": explained_variance_ratio,
            "projected": projected,
        },
        interpretation=(
            f"Computed {n_components} principal components explaining "
            f"{float(np.sum(explained_variance_ratio) * 100):.1f}% "
            f"of total variance."
        ),
        assumptions=[
            "Data is 2-D.",
            "Data is centered (mean-subtracted).",
        ],
        warnings=[],
        metadata={
            "shape": list(arr.shape),
            "n_components": n_components,
        },
        visualization_recommendations=["scatter_plot"],
    )


# ---------------------------------------------------------------------------
# Module-level run function for MathEngine integration
# ---------------------------------------------------------------------------


def run(
    df: pd.DataFrame,
    columns: list[str] | None = None,
    window: int = 20,
) -> list[MathResult]:
    """Run linear algebra analyses on the DataFrame.

    Parameters
    ----------
    df : pandas.DataFrame
        The input data.
    columns : list of str, optional
        Columns to analyze.  If ``None``, all numeric columns.
    window : int, optional
        Rolling window size (unused for linear algebra).

    Returns
    -------
    list of MathResult
        A list of results for each analysis.
    """
    results: list[MathResult] = []

    if columns is None:
        columns = df.select_dtypes(include="number").columns.tolist()

    if len(columns) < 2:
        return results

    # Use the numeric columns as a matrix
    matrix = df[columns].dropna().to_numpy(dtype=float)
    if matrix.shape[0] < 2:
        return results

    if matrix.shape[0] == matrix.shape[1]:
        try:
            results.append(matrix_determinant(matrix, name="matrix_determinant"))
        except Exception as exc:
            logger.warning("matrix_determinant failed: %s", exc)

        try:
            results.append(matrix_trace(matrix, name="matrix_trace"))
        except Exception as exc:
            logger.warning("matrix_trace failed: %s", exc)

        try:
            results.append(eigenvalues(matrix, name="eigenvalues"))
        except Exception as exc:
            logger.warning("eigenvalues failed: %s", exc)

    try:
        results.append(matrix_rank(matrix, name="matrix_rank"))
    except Exception as exc:
        logger.warning("matrix_rank failed: %s", exc)

    try:
        results.append(frobenius_norm(matrix, name="frobenius_norm"))
    except Exception as exc:
        logger.warning("frobenius_norm failed: %s", exc)

    try:
        results.append(condition_number(matrix, name="condition_number"))
    except Exception as exc:
        logger.warning("condition_number failed: %s", exc)

    try:
        results.append(singular_value_decomposition(matrix, name="svd"))
    except Exception as exc:
        logger.warning("svd failed: %s", exc)

    try:
        results.append(
            principal_component_analysis(matrix, n_components=min(2, *matrix.shape), name="pca")
        )
    except Exception as exc:
        logger.warning("pca failed: %s", exc)

    return results
