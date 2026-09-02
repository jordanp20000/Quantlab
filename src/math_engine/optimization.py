"""Optimization module for QuantLab.

This module provides reusable optimization and numerical analysis
utilities, including gradient descent, Newton optimization, Kelly
criterion, root-finding methods, least squares regression, numerical
differentiation, numerical integration, and portfolio optimization.

All functions return :class:`MathResult` objects.
"""

from __future__ import annotations

from collections.abc import Callable
import logging
from typing import Any

import numpy as np
import pandas as pd
from pandas_utils import as_frame

from .result import MathResult

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Optimization
# ---------------------------------------------------------------------------


def gradient_descent(
    func: Callable[[np.ndarray], float],
    grad: Callable[[np.ndarray], np.ndarray],
    x0: np.ndarray,
    learning_rate: float = 0.01,
    max_iter: int = 1000,
    tol: float = 1e-6,
    name: str = "gradient_descent",
) -> MathResult:
    """Minimize a function using gradient descent.

    Gradient descent iteratively updates the parameters in the
    direction of the negative gradient.

    .. math::

        x_{k+1} = x_k - \\alpha \\nabla f(x_k)

    Parameters
    ----------
    func : callable
        The objective function to minimize.
    grad : callable
        The gradient of the objective function.
    x0 : numpy.ndarray
        The initial parameter vector.
    learning_rate : float, optional
        The step size, by default 0.01.
    max_iter : int, optional
        Maximum number of iterations, by default 1000.
    tol : float, optional
        Convergence tolerance, by default 1e-6.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the optimal parameters and history.
    """
    x = np.asarray(x0, dtype=float).copy()
    history: list[float] = []

    for _i in range(max_iter):
        f_val = float(func(x))
        history.append(f_val)
        g = np.asarray(grad(x), dtype=float)
        x_new = x - learning_rate * g
        if np.linalg.norm(x_new - x) < tol:
            x = x_new
            break
        x = x_new

    final_val = float(func(x))

    return MathResult(
        analysis_name=name,
        description=(
            "Gradient descent minimizes a function by iteratively "
            "updating parameters in the direction of the negative "
            "gradient."
        ),
        value={"x": x, "f_val": final_val, "history": history},
        interpretation=(f"Converged to f(x)={final_val:.6f} after {len(history)} iterations."),
        assumptions=[
            "Function is differentiable.",
            "Learning rate is appropriate.",
        ],
        warnings=(
            [] if len(history) < max_iter else ["Maximum iterations reached without convergence."]
        ),
        metadata={
            "learning_rate": learning_rate,
            "max_iter": max_iter,
            "tol": tol,
            "iterations": len(history),
        },
        visualization_recommendations=["line_chart"],
    )


def newton_optimization(
    func: Callable[[np.ndarray], float],
    grad: Callable[[np.ndarray], np.ndarray],
    hess: Callable[[np.ndarray], np.ndarray],
    x0: np.ndarray,
    max_iter: int = 100,
    tol: float = 1e-6,
    name: str = "newton_optimization",
) -> MathResult:
    """Minimize a function using Newton's method.

    Newton's method uses second-order information (the Hessian) to
    achieve faster convergence than gradient descent.

    .. math::

        x_{k+1} = x_k - H^{-1}(x_k) \\nabla f(x_k)

    Parameters
    ----------
    func : callable
        The objective function to minimize.
    grad : callable
        The gradient of the objective function.
    hess : callable
        The Hessian matrix of the objective function.
    x0 : numpy.ndarray
        The initial parameter vector.
    max_iter : int, optional
        Maximum number of iterations, by default 100.
    tol : float, optional
        Convergence tolerance, by default 1e-6.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the optimal parameters and history.
    """
    x = np.asarray(x0, dtype=float).copy()
    history: list[float] = []

    for _i in range(max_iter):
        f_val = float(func(x))
        history.append(f_val)
        g = np.asarray(grad(x), dtype=float)
        h = np.asarray(hess(x), dtype=float)
        try:
            delta = np.linalg.solve(h, g)
        except np.linalg.LinAlgError:
            delta = np.linalg.lstsq(h, g, rcond=None)[0]
        x_new = x - delta
        if np.linalg.norm(x_new - x) < tol:
            x = x_new
            break
        x = x_new

    final_val = float(func(x))

    return MathResult(
        analysis_name=name,
        description=(
            "Newton's method uses second-order information (the Hessian) "
            "to achieve faster convergence than gradient descent."
        ),
        value={"x": x, "f_val": final_val, "history": history},
        interpretation=(f"Converged to f(x)={final_val:.6f} after {len(history)} iterations."),
        assumptions=[
            "Function is twice differentiable.",
            "Hessian is invertible (or near-invertible).",
        ],
        warnings=(
            [] if len(history) < max_iter else ["Maximum iterations reached without convergence."]
        ),
        metadata={
            "max_iter": max_iter,
            "tol": tol,
            "iterations": len(history),
        },
        visualization_recommendations=["line_chart"],
    )


def kelly_criterion(
    win_prob: float,
    win_amount: float,
    loss_amount: float,
    name: str = "kelly_criterion",
) -> MathResult:
    """Compute the Kelly criterion fraction.

    The Kelly criterion determines the optimal fraction of capital to
    bet in order to maximize the long-term growth rate.

    .. math::

        f^* = \\frac{p}{a} - \\frac{1-p}{b}

    where :math:`p` is the win probability, :math:`a` is the amount
    won per unit bet, and :math:`b` is the amount lost per unit bet.

    Parameters
    ----------
    win_prob : float
        The probability of winning (0 to 1).
    win_amount : float
        The amount won per unit bet.
    loss_amount : float
        The amount lost per unit bet.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the Kelly fraction.
    """
    if not 0 <= win_prob <= 1:
        raise ValueError("win_prob must be in [0, 1].")
    if win_amount <= 0 or loss_amount <= 0:
        raise ValueError("win_amount and loss_amount must be positive.")

    kelly = win_prob / loss_amount - (1 - win_prob) / win_amount

    return MathResult(
        analysis_name=name,
        description=(
            "The Kelly criterion determines the optimal fraction of "
            "capital to bet to maximize the long-term growth rate."
        ),
        value=kelly,
        interpretation=(
            f"The optimal Kelly fraction is {kelly:.4f} ({'bet' if kelly > 0 else 'do not bet'})."
        ),
        assumptions=[
            "Win probability is known.",
            "Win and loss amounts are known.",
        ],
        warnings=[] if kelly > 0 else ["Kelly fraction is negative; do not bet."],
        metadata={
            "win_prob": win_prob,
            "win_amount": win_amount,
            "loss_amount": loss_amount,
        },
        visualization_recommendations=[],
    )


# ---------------------------------------------------------------------------
# Numerical Methods
# ---------------------------------------------------------------------------


def newton_raphson(
    func: Callable[[float], float],
    deriv: Callable[[float], float],
    x0: float,
    max_iter: int = 100,
    tol: float = 1e-10,
    name: str = "newton_raphson",
) -> MathResult:
    """Find a root of a function using the Newton-Raphson method.

    .. math::

        x_{k+1} = x_k - \\frac{f(x_k)}{f'(x_k)}

    Parameters
    ----------
    func : callable
        The function whose root to find.
    deriv : callable
        The derivative of the function.
    x0 : float
        The initial guess.
    max_iter : int, optional
        Maximum number of iterations, by default 100.
    tol : float, optional
        Convergence tolerance, by default 1e-10.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the root.
    """
    x = float(x0)
    history: list[float] = []

    for _i in range(max_iter):
        f_val = float(func(x))
        history.append(f_val)
        d = float(deriv(x))
        if abs(d) < 1e-15:
            break
        x_new = x - f_val / d
        if abs(x_new - x) < tol:
            x = x_new
            break
        x = x_new

    return MathResult(
        analysis_name=name,
        description=(
            "The Newton-Raphson method finds a root of a function "
            "using the derivative to iteratively improve the guess."
        ),
        value=x,
        interpretation=(f"Found root at x={x:.10f} after {len(history)} iterations."),
        assumptions=[
            "Function is differentiable.",
            "Initial guess is sufficiently close to the root.",
        ],
        warnings=(
            [] if len(history) < max_iter else ["Maximum iterations reached without convergence."]
        ),
        metadata={
            "x0": x0,
            "max_iter": max_iter,
            "tol": tol,
            "iterations": len(history),
        },
        visualization_recommendations=["line_chart"],
    )


def bisection_method(
    func: Callable[[float], float],
    a: float,
    b: float,
    max_iter: int = 100,
    tol: float = 1e-10,
    name: str = "bisection_method",
) -> MathResult:
    """Find a root of a function using the bisection method.

    The bisection method repeatedly bisects an interval and selects
    the subinterval where the function changes sign.

    Parameters
    ----------
    func : callable
        The function whose root to find.
    a : float
        The left endpoint of the interval.
    b : float
        The right endpoint of the interval.
    max_iter : int, optional
        Maximum number of iterations, by default 100.
    tol : float, optional
        Convergence tolerance, by default 1e-10.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the root.
    """
    fa = float(func(a))
    fb = float(func(b))

    if fa * fb > 0:
        raise ValueError("Function must have opposite signs at a and b.")

    history: list[float] = []

    for _i in range(max_iter):
        c = (a + b) / 2.0
        fc = float(func(c))
        history.append(fc)
        if abs(fc) < tol or (b - a) / 2 < tol:
            break
        if fa * fc < 0:
            b = c
            fb = fc
        else:
            a = c
            fa = fc

    root = (a + b) / 2.0

    return MathResult(
        analysis_name=name,
        description=(
            "The bisection method finds a root by repeatedly bisecting "
            "an interval and selecting the subinterval where the "
            "function changes sign."
        ),
        value=root,
        interpretation=(f"Found root at x={root:.10f} after {len(history)} iterations."),
        assumptions=[
            "Function is continuous on [a, b].",
            "Function has opposite signs at a and b.",
        ],
        warnings=(
            [] if len(history) < max_iter else ["Maximum iterations reached without convergence."]
        ),
        metadata={
            "a": a,
            "b": b,
            "max_iter": max_iter,
            "tol": tol,
            "iterations": len(history),
        },
        visualization_recommendations=["line_chart"],
    )


def secant_method(
    func: Callable[[float], float],
    x0: float,
    x1: float,
    max_iter: int = 100,
    tol: float = 1e-10,
    name: str = "secant_method",
) -> MathResult:
    """Find a root of a function using the secant method.

    The secant method is similar to Newton's method but uses a finite
    difference approximation of the derivative.

    Parameters
    ----------
    func : callable
        The function whose root to find.
    x0 : float
        The first initial guess.
    x1 : float
        The second initial guess.
    max_iter : int, optional
        Maximum number of iterations, by default 100.
    tol : float, optional
        Convergence tolerance, by default 1e-10.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the root.
    """
    x_prev = float(x0)
    x_curr = float(x1)
    history: list[float] = []

    for _i in range(max_iter):
        f_prev = float(func(x_prev))
        f_curr = float(func(x_curr))
        history.append(f_curr)
        if abs(f_curr - f_prev) < 1e-15:
            break
        x_new = x_curr - f_curr * (x_curr - x_prev) / (f_curr - f_prev)
        if abs(x_new - x_curr) < tol:
            x_curr = x_new
            break
        x_prev = x_curr
        x_curr = x_new

    return MathResult(
        analysis_name=name,
        description=(
            "The secant method finds a root using a finite difference "
            "approximation of the derivative."
        ),
        value=x_curr,
        interpretation=(f"Found root at x={x_curr:.10f} after {len(history)} iterations."),
        assumptions=[
            "Function is continuous.",
            "Initial guesses are sufficiently close to the root.",
        ],
        warnings=(
            [] if len(history) < max_iter else ["Maximum iterations reached without convergence."]
        ),
        metadata={
            "x0": x0,
            "x1": x1,
            "max_iter": max_iter,
            "tol": tol,
            "iterations": len(history),
        },
        visualization_recommendations=["line_chart"],
    )


def least_squares_regression(
    x: Any,
    y: Any,
    name: str = "least_squares_regression",
) -> MathResult:
    """Perform ordinary least squares regression.

    Fits a line :math:`y = \\beta_0 + \\beta_1 x` to the data by
    minimizing the sum of squared residuals.

    Parameters
    ----------
    x : array-like
        The independent variable.
    y : array-like
        The dependent variable.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the regression coefficients.
    """
    x_arr = np.asarray(x, dtype=float).ravel()
    y_arr = np.asarray(y, dtype=float).ravel()

    if x_arr.size != y_arr.size:
        raise ValueError("x and y must have the same length.")
    if x_arr.size < 2:
        raise ValueError("Need at least 2 data points.")

    n = x_arr.size
    x_mean = float(np.mean(x_arr))
    y_mean = float(np.mean(y_arr))

    ss_xy = float(np.sum((x_arr - x_mean) * (y_arr - y_mean)))
    ss_xx = float(np.sum((x_arr - x_mean) ** 2))

    if ss_xx == 0:
        raise ValueError("x has zero variance; cannot fit regression line.")

    slope = ss_xy / ss_xx
    intercept = y_mean - slope * x_mean

    y_pred = intercept + slope * x_arr
    residuals = y_arr - y_pred
    ss_res = float(np.sum(residuals**2))
    ss_tot = float(np.sum((y_arr - y_mean) ** 2))
    r_squared = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0

    return MathResult(
        analysis_name=name,
        description=(
            "Ordinary least squares regression fits a line to data by "
            "minimizing the sum of squared residuals."
        ),
        value={
            "slope": slope,
            "intercept": intercept,
            "r_squared": r_squared,
            "residuals": residuals,
        },
        interpretation=(f"y = {intercept:.4f} + {slope:.4f} * x (R² = {r_squared:.4f})"),
        assumptions=[
            "Linear relationship between x and y.",
            "Residuals are independent and normally distributed.",
        ],
        warnings=[],
        metadata={"n": n, "r_squared": r_squared},
        visualization_recommendations=["scatter_plot", "line_chart"],
    )


def numerical_differentiation(
    func: Callable[[float], float],
    x: float,
    h: float = 1e-5,
    name: str = "numerical_differentiation",
) -> MathResult:
    """Compute the numerical derivative of a function.

    Uses the central difference formula:

    .. math::

        f'(x) \\approx \\frac{f(x + h) - f(x - h)}{2h}

    Parameters
    ----------
    func : callable
        The function to differentiate.
    x : float
        The point at which to evaluate the derivative.
    h : float, optional
        The step size, by default 1e-5.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the derivative.
    """
    f_plus = float(func(x + h))
    f_minus = float(func(x - h))
    deriv = (f_plus - f_minus) / (2 * h)

    return MathResult(
        analysis_name=name,
        description=(
            "Numerical differentiation approximates the derivative "
            "using the central difference formula."
        ),
        value=deriv,
        interpretation=(f"f'({x:.4f}) ≈ {deriv:.6f}"),
        assumptions=[
            "Function is differentiable at x.",
            f"Step size h = {h}.",
        ],
        warnings=[],
        metadata={"x": x, "h": h},
        visualization_recommendations=[],
    )


def numerical_integration(
    func: Callable[[float], float],
    a: float,
    b: float,
    n: int = 1000,
    method: str = "simpson",
    name: str = "numerical_integration",
) -> MathResult:
    """Numerically integrate a function.

    Parameters
    ----------
    func : callable
        The function to integrate.
    a : float
        The lower bound of integration.
    b : float
        The upper bound of integration.
    n : int, optional
        Number of intervals, by default 1000.
    method : str, optional
        The integration method: ``"trapezoidal"`` or ``"simpson"``,
        by default ``"simpson"``.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the integral.
    """
    if method == "trapezoidal":
        x = np.linspace(a, b, n + 1)
        y = np.array([float(func(xi)) for xi in x])
        integral = float(np.sum((y[:-1] + y[1:]) / 2 * np.diff(x)))
    elif method == "simpson":
        if n % 2 != 0:
            n += 1
        x = np.linspace(a, b, n + 1)
        y = np.array([float(func(xi)) for xi in x])
        integral = float(
            (b - a) / (3 * n) * (y[0] + y[-1] + 4 * np.sum(y[1:-1:2]) + 2 * np.sum(y[2:-1:2]))
        )
    else:
        raise ValueError(f"Unknown method '{method}'. Use 'trapezoidal' or 'simpson'.")

    return MathResult(
        analysis_name=name,
        description=(f"Numerical integration using the {method} rule with {n} intervals."),
        value=integral,
        interpretation=(f"The integral from {a:.4f} to {b:.4f} is {integral:.6f}."),
        assumptions=[
            "Function is integrable on [a, b].",
            f"Method: {method}.",
        ],
        warnings=[],
        metadata={"a": a, "b": b, "n": n, "method": method},
        visualization_recommendations=["line_chart"],
    )


# ---------------------------------------------------------------------------
# Portfolio Optimization
# ---------------------------------------------------------------------------


def mean_variance_optimization(
    returns: pd.DataFrame,
    target_return: float | None = None,
    name: str = "mean_variance_optimization",
) -> MathResult:
    """Perform mean-variance optimization (Markowitz portfolio).

    Parameters
    ----------
    returns : pandas.DataFrame
        A DataFrame of asset returns (columns = assets, rows = time).
    target_return : float, optional
        The target return.  If ``None``, the maximum Sharpe ratio
        portfolio is computed.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the optimal weights.
    """
    if returns.shape[1] < 2:
        return MathResult(
            analysis_name=name,
            description="Mean-variance optimization requires at least 2 assets.",
            value=None,
            interpretation="Insufficient assets for portfolio optimization.",
            assumptions=["At least 2 assets available."],
            warnings=["Need at least 2 assets."],
            metadata={"n_assets": returns.shape[1]},
            visualization_recommendations=[],
        )

    mu = returns.mean().to_numpy()
    cov = returns.cov().to_numpy()
    n_assets = len(mu)

    if target_return is None:
        # Maximum Sharpe ratio portfolio (tangency portfolio)
        inv_cov = np.linalg.inv(cov)
        weights = inv_cov @ mu
        weights = weights / np.sum(weights)
    else:
        # Minimum variance portfolio for target return
        inv_cov = np.linalg.inv(cov)
        ones = np.ones(n_assets)
        A = np.array(
            [
                [mu @ inv_cov @ mu, mu @ inv_cov @ ones],
                [ones @ inv_cov @ mu, ones @ inv_cov @ ones],
            ]
        )
        b = np.array([target_return, 1.0])
        lambdas = np.linalg.solve(A, b)
        weights = lambdas[0] * (inv_cov @ mu) + lambdas[1] * (inv_cov @ ones)

    portfolio_return = float(weights @ mu)
    portfolio_vol = float(np.sqrt(weights @ cov @ weights))

    return MathResult(
        analysis_name=name,
        description=(
            "Mean-variance optimization (Markowitz portfolio) finds "
            "the portfolio that minimizes risk for a given level of "
            "expected return."
        ),
        value={"weights": weights, "return": portfolio_return, "volatility": portfolio_vol},
        interpretation=(
            f"Optimal portfolio: return={portfolio_return:.4f}, volatility={portfolio_vol:.4f}"
        ),
        assumptions=[
            "Returns are normally distributed.",
            "Investors are risk-averse and rational.",
        ],
        warnings=[],
        metadata={"n_assets": n_assets, "target_return": target_return},
        visualization_recommendations=["bar_chart"],
    )


def minimum_variance_portfolio(
    returns: pd.DataFrame,
    name: str = "minimum_variance_portfolio",
) -> MathResult:
    """Compute the minimum variance portfolio.

    Parameters
    ----------
    returns : pandas.DataFrame
        A DataFrame of asset returns.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the optimal weights.
    """
    if returns.shape[1] < 2:
        return MathResult(
            analysis_name=name,
            description="Minimum variance portfolio requires at least 2 assets.",
            value=None,
            interpretation="Insufficient assets for portfolio optimization.",
            assumptions=["At least 2 assets available."],
            warnings=["Need at least 2 assets."],
            metadata={"n_assets": returns.shape[1]},
            visualization_recommendations=[],
        )

    cov = returns.cov().to_numpy()
    n_assets = cov.shape[0]
    inv_cov = np.linalg.inv(cov)
    ones = np.ones(n_assets)
    weights = inv_cov @ ones / (ones @ inv_cov @ ones)

    portfolio_vol = float(np.sqrt(weights @ cov @ weights))

    return MathResult(
        analysis_name=name,
        description=(
            "The minimum variance portfolio is the portfolio with the "
            "lowest possible risk (variance) for a given set of assets."
        ),
        value={"weights": weights, "volatility": portfolio_vol},
        interpretation=(f"Minimum variance portfolio: volatility={portfolio_vol:.4f}"),
        assumptions=[
            "Returns are normally distributed.",
        ],
        warnings=[],
        metadata={"n_assets": n_assets},
        visualization_recommendations=["bar_chart"],
    )


def sharpe_ratio_optimization(
    returns: pd.DataFrame,
    risk_free_rate: float = 0.0,
    name: str = "sharpe_ratio_optimization",
) -> MathResult:
    """Optimize the Sharpe ratio.

    Parameters
    ----------
    returns : pandas.DataFrame
        A DataFrame of asset returns.
    risk_free_rate : float, optional
        The risk-free rate, by default 0.0.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the optimal weights and Sharpe ratio.
    """
    if returns.shape[1] < 2:
        return MathResult(
            analysis_name=name,
            description="Sharpe ratio optimization requires at least 2 assets.",
            value=None,
            interpretation="Insufficient assets for portfolio optimization.",
            assumptions=["At least 2 assets available."],
            warnings=["Need at least 2 assets."],
            metadata={"n_assets": returns.shape[1]},
            visualization_recommendations=[],
        )

    mu = returns.mean().to_numpy()
    cov = returns.cov().to_numpy()
    n_assets = len(mu)
    inv_cov = np.linalg.inv(cov)
    excess_returns = mu - risk_free_rate
    weights = inv_cov @ excess_returns
    weights = weights / np.sum(weights)

    portfolio_return = float(weights @ mu)
    portfolio_vol = float(np.sqrt(weights @ cov @ weights))
    sharpe = (portfolio_return - risk_free_rate) / portfolio_vol if portfolio_vol > 0 else 0.0

    return MathResult(
        analysis_name=name,
        description=(
            "Sharpe ratio optimization finds the portfolio that maximizes the risk-adjusted return."
        ),
        value={"weights": weights, "sharpe_ratio": sharpe},
        interpretation=(f"Optimal Sharpe ratio: {sharpe:.4f}"),
        assumptions=[
            "Returns are normally distributed.",
        ],
        warnings=[],
        metadata={"n_assets": n_assets, "risk_free_rate": risk_free_rate},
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
    """Run optimization analyses on the DataFrame.

    Parameters
    ----------
    df : pandas.DataFrame
        The input data.
    columns : list of str, optional
        Columns to analyze.  If ``None``, all numeric columns.
    window : int, optional
        Rolling window size (unused for optimization).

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

    # Compute returns for portfolio optimization
    returns_df = as_frame(df[columns].pct_change().dropna())
    if returns_df.shape[0] < 2:
        return results

    try:
        results.append(mean_variance_optimization(returns_df))
    except Exception as exc:
        logger.warning("mean_variance_optimization failed: %s", exc)

    try:
        results.append(minimum_variance_portfolio(returns_df))
    except Exception as exc:
        logger.warning("minimum_variance_portfolio failed: %s", exc)

    try:
        results.append(sharpe_ratio_optimization(returns_df))
    except Exception as exc:
        logger.warning("sharpe_ratio_optimization failed: %s", exc)

    return results
