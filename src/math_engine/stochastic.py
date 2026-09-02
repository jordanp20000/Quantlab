"""Stochastic processes module for QuantLab.

This module provides reusable stochastic process models including
random walk, Wiener process, Brownian motion, geometric Brownian motion,
Ornstein-Uhlenbeck process, Cox-Ingersoll-Ross process, Vasicek model,
Merton jump diffusion, and Monte Carlo simulation.

All functions return :class:`MathResult` objects.
"""

from __future__ import annotations

from collections.abc import Callable
import logging

import numpy as np
import pandas as pd

from .result import MathResult

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Stochastic Processes
# ---------------------------------------------------------------------------


def random_walk(
    n_steps: int = 1000,
    start: float = 0.0,
    step_size: float = 1.0,
    seed: int | None = None,
    name: str = "random_walk",
) -> MathResult:
    """Simulate a random walk.

    A random walk is a stochastic process where each step is an
    independent random variable.

    Parameters
    ----------
    n_steps : int, optional
        Number of steps, by default 1000.
    start : float, optional
        Starting value, by default 0.0.
    step_size : float, optional
        Standard deviation of each step, by default 1.0.
    seed : int, optional
        Random seed for reproducibility.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the simulated path.
    """
    rng = np.random.default_rng(seed)
    steps = rng.normal(0, step_size, n_steps)
    path = start + np.cumsum(steps)

    return MathResult(
        analysis_name=name,
        description=(
            "A random walk is a stochastic process where each step is "
            "an independent random variable."
        ),
        value=path,
        interpretation=(f"Simulated {n_steps} steps starting at {start}."),
        assumptions=[
            "Steps are i.i.d. normal.",
            f"Step size (std): {step_size}.",
        ],
        warnings=[],
        metadata={"n_steps": n_steps, "start": start, "step_size": step_size, "seed": seed},
        visualization_recommendations=["line_chart"],
    )


def wiener_process(
    n_steps: int = 1000,
    T: float = 1.0,
    start: float = 0.0,
    seed: int | None = None,
    name: str = "wiener_process",
) -> MathResult:
    """Simulate a Wiener process (standard Brownian motion).

    A Wiener process is a continuous-time stochastic process with
    independent, normally distributed increments.

    Parameters
    ----------
    n_steps : int, optional
        Number of time steps, by default 1000.
    T : float, optional
        Total time, by default 1.0.
    start : float, optional
        Starting value, by default 0.0.
    seed : int, optional
        Random seed for reproducibility.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the simulated path.
    """
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    increments = rng.normal(0, np.sqrt(dt), n_steps)
    path = start + np.cumsum(increments)

    return MathResult(
        analysis_name=name,
        description=(
            "A Wiener process (standard Brownian motion) is a "
            "continuous-time stochastic process with independent, "
            "normally distributed increments."
        ),
        value=path,
        interpretation=(f"Simulated {n_steps} steps over time {T} starting at {start}."),
        assumptions=[
            "Increments are i.i.d. normal.",
            f"Time horizon: {T}.",
        ],
        warnings=[],
        metadata={"n_steps": n_steps, "T": T, "start": start, "seed": seed},
        visualization_recommendations=["line_chart"],
    )


def brownian_motion(
    n_steps: int = 1000,
    T: float = 1.0,
    start: float = 0.0,
    mu: float = 0.0,
    sigma: float = 1.0,
    seed: int | None = None,
    name: str = "brownian_motion",
) -> MathResult:
    """Simulate a Brownian motion with drift.

    .. math::

        dW_t = \\mu dt + \\sigma dZ_t

    Parameters
    ----------
    n_steps : int, optional
        Number of time steps, by default 1000.
    T : float, optional
        Total time, by default 1.0.
    start : float, optional
        Starting value, by default 0.0.
    mu : float, optional
        Drift parameter, by default 0.0.
    sigma : float, optional
        Volatility parameter, by default 1.0.
    seed : int, optional
        Random seed for reproducibility.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the simulated path.
    """
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    increments = rng.normal(mu * dt, sigma * np.sqrt(dt), n_steps)
    path = start + np.cumsum(increments)

    return MathResult(
        analysis_name=name,
        description=("Brownian motion with drift: dW = mu*dt + sigma*dZ."),
        value=path,
        interpretation=(f"Simulated {n_steps} steps with mu={mu}, sigma={sigma}."),
        assumptions=[
            "Increments are i.i.d. normal.",
            f"Drift: {mu}, Volatility: {sigma}.",
        ],
        warnings=[],
        metadata={
            "n_steps": n_steps,
            "T": T,
            "start": start,
            "mu": mu,
            "sigma": sigma,
            "seed": seed,
        },
        visualization_recommendations=["line_chart"],
    )


def geometric_brownian_motion(
    n_steps: int = 1000,
    T: float = 1.0,
    S0: float = 100.0,
    mu: float = 0.05,
    sigma: float = 0.2,
    seed: int | None = None,
    name: str = "gbm",
) -> MathResult:
    """Simulate geometric Brownian motion.

    GBM is the standard model for stock prices in the Black-Scholes
    framework.

    .. math::

        dS_t = \\mu S_t dt + \\sigma S_t dZ_t

    Parameters
    ----------
    n_steps : int, optional
        Number of time steps, by default 1000.
    T : float, optional
        Total time in years, by default 1.0.
    S0 : float, optional
        Initial price, by default 100.0.
    mu : float, optional
        Drift (expected return), by default 0.05.
    sigma : float, optional
        Volatility, by default 0.2.
    seed : int, optional
        Random seed for reproducibility.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the simulated price path.
    """
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    # Exact solution: S_t = S0 * exp((mu - sigma^2/2)*t + sigma*W_t)
    drift = (mu - 0.5 * sigma**2) * dt
    diffusion = sigma * np.sqrt(dt) * rng.standard_normal(n_steps)
    log_returns = drift + diffusion
    path = S0 * np.exp(np.cumsum(log_returns))

    return MathResult(
        analysis_name=name,
        description=(
            "Geometric Brownian motion (GBM) is the standard model "
            "for stock prices in the Black-Scholes framework."
        ),
        value=path,
        interpretation=(f"Simulated {n_steps} steps: S0={S0}, mu={mu}, sigma={sigma}."),
        assumptions=[
            "Returns are log-normally distributed.",
            "Volatility and drift are constant.",
        ],
        warnings=[],
        metadata={
            "n_steps": n_steps,
            "T": T,
            "S0": S0,
            "mu": mu,
            "sigma": sigma,
            "seed": seed,
        },
        visualization_recommendations=["line_chart"],
    )


def ornstein_uhlenbeck_process(
    n_steps: int = 1000,
    T: float = 1.0,
    start: float = 0.0,
    theta: float = 0.5,
    mu: float = 0.0,
    sigma: float = 0.1,
    seed: int | None = None,
    name: str = "ornstein_uhlenbeck",
) -> MathResult:
    """Simulate an Ornstein-Uhlenbeck process.

    The OU process is a mean-reverting stochastic process.

    .. math::

        dX_t = \\theta (\\mu - X_t) dt + \\sigma dZ_t

    Parameters
    ----------
    n_steps : int, optional
        Number of time steps, by default 1000.
    T : float, optional
        Total time, by default 1.0.
    start : float, optional
        Starting value, by default 0.0.
    theta : float, optional
        Mean reversion speed, by default 0.5.
    mu : float, optional
        Long-term mean, by default 0.0.
    sigma : float, optional
        Volatility, by default 0.1.
    seed : int, optional
        Random seed for reproducibility.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the simulated path.
    """
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    path = np.zeros(n_steps)
    path[0] = start

    for i in range(1, n_steps):
        path[i] = (
            path[i - 1]
            + theta * (mu - path[i - 1]) * dt
            + sigma * np.sqrt(dt) * rng.standard_normal()
        )

    return MathResult(
        analysis_name=name,
        description=("The Ornstein-Uhlenbeck process is a mean-reverting stochastic process."),
        value=path,
        interpretation=(f"Simulated {n_steps} steps with theta={theta}, mu={mu}, sigma={sigma}."),
        assumptions=[
            "Process is mean-reverting.",
            f"Mean reversion speed: {theta}.",
        ],
        warnings=[],
        metadata={
            "n_steps": n_steps,
            "T": T,
            "start": start,
            "theta": theta,
            "mu": mu,
            "sigma": sigma,
            "seed": seed,
        },
        visualization_recommendations=["line_chart"],
    )


def cox_ingersoll_ross_process(
    n_steps: int = 1000,
    T: float = 1.0,
    start: float = 0.05,
    theta: float = 0.05,
    kappa: float = 0.5,
    sigma: float = 0.1,
    seed: int | None = None,
    name: str = "cir",
) -> MathResult:
    """Simulate a Cox-Ingersoll-Ross process.

    The CIR process is a mean-reverting square-root process commonly
    used to model interest rates.

    .. math::

        dX_t = \\kappa (\\theta - X_t) dt + \\sigma \\sqrt{X_t} dZ_t

    Parameters
    ----------
    n_steps : int, optional
        Number of time steps, by default 1000.
    T : float, optional
        Total time, by default 1.0.
    start : float, optional
        Starting value, by default 0.05.
    theta : float, optional
        Long-term mean, by default 0.05.
    kappa : float, optional
        Mean reversion speed, by default 0.5.
    sigma : float, optional
        Volatility, by default 0.1.
    seed : int, optional
        Random seed for reproducibility.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the simulated path.
    """
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    path = np.zeros(n_steps)
    path[0] = start

    for i in range(1, n_steps):
        path[i] = (
            path[i - 1]
            + kappa * (theta - path[i - 1]) * dt
            + sigma * np.sqrt(max(path[i - 1], 0)) * np.sqrt(dt) * rng.standard_normal()
        )
        path[i] = max(path[i], 0)  # Ensure non-negative

    return MathResult(
        analysis_name=name,
        description=(
            "The Cox-Ingersoll-Ross (CIR) process is a mean-reverting "
            "square-root process commonly used to model interest rates."
        ),
        value=path,
        interpretation=(
            f"Simulated {n_steps} steps with kappa={kappa}, theta={theta}, sigma={sigma}."
        ),
        assumptions=[
            "Process is mean-reverting.",
            "Feller condition: 2*kappa*theta >= sigma^2.",
        ],
        warnings=[],
        metadata={
            "n_steps": n_steps,
            "T": T,
            "start": start,
            "theta": theta,
            "kappa": kappa,
            "sigma": sigma,
            "seed": seed,
        },
        visualization_recommendations=["line_chart"],
    )


def vasicek_model(
    n_steps: int = 1000,
    T: float = 1.0,
    start: float = 0.05,
    theta: float = 0.05,
    kappa: float = 0.5,
    sigma: float = 0.1,
    seed: int | None = None,
    name: str = "vasicek",
) -> MathResult:
    """Simulate a Vasicek interest rate model.

    The Vasicek model is a mean-reverting process for interest rates.

    .. math::

        dX_t = \\kappa (\\theta - X_t) dt + \\sigma dZ_t

    Parameters
    ----------
    n_steps : int, optional
        Number of time steps, by default 1000.
    T : float, optional
        Total time, by default 1.0.
    start : float, optional
        Starting value, by default 0.05.
    theta : float, optional
        Long-term mean, by default 0.05.
    kappa : float, optional
        Mean reversion speed, by default 0.5.
    sigma : float, optional
        Volatility, by default 0.1.
    seed : int, optional
        Random seed for reproducibility.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the simulated path.
    """
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    path = np.zeros(n_steps)
    path[0] = start

    for i in range(1, n_steps):
        path[i] = (
            path[i - 1]
            + kappa * (theta - path[i - 1]) * dt
            + sigma * np.sqrt(dt) * rng.standard_normal()
        )

    return MathResult(
        analysis_name=name,
        description=("The Vasicek model is a mean-reverting process for interest rates."),
        value=path,
        interpretation=(
            f"Simulated {n_steps} steps with kappa={kappa}, theta={theta}, sigma={sigma}."
        ),
        assumptions=[
            "Process is mean-reverting.",
            "Interest rates can be negative.",
        ],
        warnings=[],
        metadata={
            "n_steps": n_steps,
            "T": T,
            "start": start,
            "theta": theta,
            "kappa": kappa,
            "sigma": sigma,
            "seed": seed,
        },
        visualization_recommendations=["line_chart"],
    )


def merton_jump_diffusion(
    n_steps: int = 1000,
    T: float = 1.0,
    S0: float = 100.0,
    mu: float = 0.05,
    sigma: float = 0.2,
    lambda_jump: float = 0.1,
    mu_jump: float = -0.05,
    sigma_jump: float = 0.1,
    seed: int | None = None,
    name: str = "merton_jump_diffusion",
) -> MathResult:
    """Simulate a Merton jump-diffusion process.

    The Merton model extends GBM by adding a compound Poisson jump
    component.

    Parameters
    ----------
    n_steps : int, optional
        Number of time steps, by default 1000.
    T : float, optional
        Total time in years, by default 1.0.
    S0 : float, optional
        Initial price, by default 100.0.
    mu : float, optional
        Drift, by default 0.05.
    sigma : float, optional
        Volatility, by default 0.2.
    lambda_jump : float, optional
        Jump intensity (expected jumps per year), by default 0.1.
    mu_jump : float, optional
        Mean jump size, by default -0.05.
    sigma_jump : float, optional
        Jump volatility, by default 0.1.
    seed : int, optional
        Random seed for reproducibility.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the simulated price path.
    """
    rng = np.random.default_rng(seed)
    dt = T / n_steps

    # Diffusion component
    drift = (mu - 0.5 * sigma**2) * dt
    diffusion = sigma * np.sqrt(dt) * rng.standard_normal(n_steps)

    # Jump component
    n_jumps = rng.poisson(lambda_jump * dt, n_steps)
    jump_sizes = np.zeros(n_steps)
    for i in range(n_steps):
        if n_jumps[i] > 0:
            jump_sizes[i] = np.sum(rng.normal(mu_jump, sigma_jump, n_jumps[i]))

    log_returns = drift + diffusion + jump_sizes
    path = S0 * np.exp(np.cumsum(log_returns))

    return MathResult(
        analysis_name=name,
        description=(
            "The Merton jump-diffusion model extends GBM by adding a "
            "compound Poisson jump component."
        ),
        value=path,
        interpretation=(f"Simulated {n_steps} steps with {int(np.sum(n_jumps))} jumps."),
        assumptions=[
            "Jumps follow a compound Poisson process.",
            "Jump sizes are normally distributed.",
        ],
        warnings=[],
        metadata={
            "n_steps": n_steps,
            "T": T,
            "S0": S0,
            "mu": mu,
            "sigma": sigma,
            "lambda_jump": lambda_jump,
            "mu_jump": mu_jump,
            "sigma_jump": sigma_jump,
            "seed": seed,
        },
        visualization_recommendations=["line_chart"],
    )


def monte_carlo_simulation(
    func: Callable[[np.ndarray], np.ndarray],
    n_simulations: int = 10000,
    n_steps: int = 1000,
    seed: int | None = None,
    name: str = "monte_carlo",
) -> MathResult:
    """Perform a Monte Carlo simulation.

    Parameters
    ----------
    func : callable
        A function that takes a random array and returns a result.
    n_simulations : int, optional
        Number of simulations, by default 10000.
    n_steps : int, optional
        Number of steps per simulation, by default 1000.
    seed : int, optional
        Random seed for reproducibility.
    name : str, optional
        The analysis name for the result.

    Returns
    -------
    MathResult
        A result object containing the simulation results.
    """
    rng = np.random.default_rng(seed)
    results = np.zeros(n_simulations)

    for i in range(n_simulations):
        random_array = rng.standard_normal(n_steps)
        results[i] = float(np.mean(func(random_array)))

    return MathResult(
        analysis_name=name,
        description=(
            "Monte Carlo simulation estimates the distribution of a "
            "statistic by repeated random sampling."
        ),
        value=results,
        interpretation=(
            f"Ran {n_simulations} simulations with {n_steps} steps each. "
            f"Mean={float(np.mean(results)):.6f}, "
            f"Std={float(np.std(results, ddof=1)):.6f}"
        ),
        assumptions=[
            "Random samples are i.i.d.",
            f"Simulations: {n_simulations}.",
        ],
        warnings=[],
        metadata={
            "n_simulations": n_simulations,
            "n_steps": n_steps,
            "seed": seed,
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
    """Run stochastic process simulations.

    Parameters
    ----------
    df : pandas.DataFrame
        The input data.
    columns : list of str, optional
        Columns to analyze.  If ``None``, all numeric columns.
    window : int, optional
        Rolling window size (unused for stochastic processes).

    Returns
    -------
    list of MathResult
        A list of results for each analysis.
    """
    results: list[MathResult] = []

    # Run a few stochastic simulations with fixed parameters
    try:
        results.append(random_walk(n_steps=252, seed=42))
    except Exception as exc:
        logger.warning("random_walk failed: %s", exc)

    try:
        results.append(wiener_process(n_steps=252, seed=42))
    except Exception as exc:
        logger.warning("wiener_process failed: %s", exc)

    try:
        results.append(geometric_brownian_motion(n_steps=252, seed=42))
    except Exception as exc:
        logger.warning("gbm failed: %s", exc)

    try:
        results.append(ornstein_uhlenbeck_process(n_steps=252, seed=42))
    except Exception as exc:
        logger.warning("ornstein_uhlenbeck failed: %s", exc)

    try:
        results.append(
            monte_carlo_simulation(lambda x: x, n_simulations=1000, n_steps=252, seed=42)
        )
    except Exception as exc:
        logger.warning("monte_carlo failed: %s", exc)

    return results
