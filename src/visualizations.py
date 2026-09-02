"""Visualization functions for trading data.

This module provides reusable plotting functions that operate on a pandas
DataFrame containing time-indexed trading data (order-book snapshots,
OHLCV bars, or any dataset with the required columns). Each function
generates a chart and saves it as a PNG file in the ``plots/`` directory.

All functions use the non-interactive ``Agg`` backend so they work in
headless environments (servers, CI, etc.) without a display.

Typical usage::

    from core.dataset_manager import DatasetManager
    from visualizations import plot_midpoint_price, plot_spread

    dm = DatasetManager()
    df = dm.load_file("data/processed/{ASSET}_{TIMEFRAME}_metrics.csv")
    plot_midpoint_price(df)
    plot_spread(df)
"""

import inspect
import os

import matplotlib

# Use the non-interactive Agg backend so charts can be saved without a display.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------


def _ensure_plots_dir(plots_dir: str = "plots") -> str:
    """Ensure the plots output directory exists and return its absolute path.

    Parameters
    ----------
    plots_dir : str, optional
        Relative or absolute path to the plots directory, by default
        ``"plots"``.

    Returns
    -------
    str
        The absolute path to the plots directory.
    """
    abs_dir = os.path.abspath(plots_dir)
    os.makedirs(abs_dir, exist_ok=True)
    return abs_dir


_TIME_COLUMN_CANDIDATES = ("system_time", "timestamp", "datetime", "date", "time")


def _prepare_time_axis(df: pd.DataFrame, time_col: str = "system_time") -> pd.Series:
    """Extract and convert the time column to datetime for plotting.

    Parameters
    ----------
    df : pandas.DataFrame
        The trading data.
    time_col : str, optional
        Name of the datetime column, by default ``"system_time"``.  When the
        default is used and the column is absent, common alternatives
        (``timestamp``, ``datetime``, ``date``, ``time``) are tried so that
        OHLCV-style datasets plot without extra configuration.

    Returns
    -------
    pandas.Series
        A datetime Series suitable for use as the x-axis.

    Raises
    ------
    KeyError
        If no usable datetime column is present.
    """
    if time_col in df.columns:
        return pd.Series(pd.to_datetime(df[time_col]))
    if time_col == "system_time":
        for candidate in _TIME_COLUMN_CANDIDATES:
            if candidate in df.columns:
                return pd.Series(pd.to_datetime(df[candidate]))
    raise KeyError(time_col)


# ---------------------------------------------------------------------------
# Plotting functions
# ---------------------------------------------------------------------------


def plot_midpoint_price(df: pd.DataFrame, plots_dir: str = "plots") -> str:
    """Plot the midpoint price over time and save as a PNG.

    Parameters
    ----------
    df : pandas.DataFrame
        The trading data. Must contain ``system_time`` and ``midpoint``
        columns.
    plots_dir : str, optional
        Directory to save the plot, by default ``"plots"``.

    Returns
    -------
    str
        The absolute path to the saved PNG file.
    """
    out_dir = _ensure_plots_dir(plots_dir)
    x = _prepare_time_axis(df)
    y = df["midpoint"]

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(x, y, color="steelblue", linewidth=0.8)
    ax.set_title("Midpoint Price Over Time", fontsize=14)
    ax.set_xlabel("Time", fontsize=11)
    ax.set_ylabel("Midpoint Price (USD)", fontsize=11)
    ax.grid(True, alpha=0.3)
    fig.autofmt_xdate()
    fig.tight_layout()

    output_path = os.path.join(out_dir, "midpoint_price.png")
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_spread(df: pd.DataFrame, plots_dir: str = "plots") -> str:
    """Plot the bid-ask spread over time and save as a PNG.

    Parameters
    ----------
    df : pandas.DataFrame
        The trading data. Must contain ``system_time`` and ``spread``
        columns.
    plots_dir : str, optional
        Directory to save the plot, by default ``"plots"``.

    Returns
    -------
    str
        The absolute path to the saved PNG file.
    """
    out_dir = _ensure_plots_dir(plots_dir)
    x = _prepare_time_axis(df)
    y = df["spread"]

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(x, y, color="darkorange", linewidth=0.8)
    ax.set_title("Bid-Ask Spread Over Time", fontsize=14)
    ax.set_xlabel("Time", fontsize=11)
    ax.set_ylabel("Spread (USD)", fontsize=11)
    ax.grid(True, alpha=0.3)
    fig.autofmt_xdate()
    fig.tight_layout()

    output_path = os.path.join(out_dir, "spread.png")
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_order_book_imbalance(df: pd.DataFrame, plots_dir: str = "plots") -> str:
    """Plot the order book imbalance over time and save as a PNG.

    Parameters
    ----------
    df : pandas.DataFrame
        The trading data. Must contain ``system_time`` and
        ``order_book_imbalance`` columns.
    plots_dir : str, optional
        Directory to save the plot, by default ``"plots"``.

    Returns
    -------
    str
        The absolute path to the saved PNG file.
    """
    out_dir = _ensure_plots_dir(plots_dir)
    x = _prepare_time_axis(df)
    y = df["order_book_imbalance"]

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(x, y, color="seagreen", linewidth=0.8)
    ax.axhline(y=0, color="red", linestyle="--", linewidth=0.8, alpha=0.7)
    ax.set_title("Order Book Imbalance Over Time", fontsize=14)
    ax.set_xlabel("Time", fontsize=11)
    ax.set_ylabel("Order Book Imbalance", fontsize=11)
    ax.grid(True, alpha=0.3)
    fig.autofmt_xdate()
    fig.tight_layout()

    output_path = os.path.join(out_dir, "order_book_imbalance.png")
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_bid_vs_ask_liquidity(df: pd.DataFrame, plots_dir: str = "plots") -> str:
    """Plot total bid and ask liquidity on the same graph with a legend.

    Parameters
    ----------
    df : pandas.DataFrame
        The trading data. Must contain ``system_time``,
        ``total_bid_liquidity``, and ``total_ask_liquidity`` columns.
    plots_dir : str, optional
        Directory to save the plot, by default ``"plots"``.

    Returns
    -------
    str
        The absolute path to the saved PNG file.
    """
    out_dir = _ensure_plots_dir(plots_dir)
    x = _prepare_time_axis(df)

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(
        x,
        df["total_bid_liquidity"],
        label="Bid Liquidity",
        color="royalblue",
        linewidth=0.8,
    )
    ax.plot(
        x,
        df["total_ask_liquidity"],
        label="Ask Liquidity",
        color="coral",
        linewidth=0.8,
    )
    ax.set_title("Total Bid vs Ask Liquidity Over Time", fontsize=14)
    ax.set_xlabel("Time", fontsize=11)
    ax.set_ylabel("Notional (USD)", fontsize=11)
    ax.legend(loc="upper right", fontsize=10)
    ax.grid(True, alpha=0.3)
    fig.autofmt_xdate()
    fig.tight_layout()

    output_path = os.path.join(out_dir, "liquidity.png")
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_buy_vs_sell_volume(df: pd.DataFrame, plots_dir: str = "plots") -> str:
    """Plot buys and sells volume on the same graph.

    Parameters
    ----------
    df : pandas.DataFrame
        The trading data. Must contain ``system_time``, ``buys``, and
        ``sells`` columns.
    plots_dir : str, optional
        Directory to save the plot, by default ``"plots"``.

    Returns
    -------
    str
        The absolute path to the saved PNG file.
    """
    out_dir = _ensure_plots_dir(plots_dir)
    x = _prepare_time_axis(df)

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(
        x,
        df["buys"],
        label="Buys",
        color="green",
        linewidth=0.8,
    )
    ax.plot(
        x,
        df["sells"],
        label="Sells",
        color="red",
        linewidth=0.8,
    )
    ax.set_title("Buy vs Sell Volume Over Time", fontsize=14)
    ax.set_xlabel("Time", fontsize=11)
    ax.set_ylabel("Volume", fontsize=11)
    ax.legend(loc="upper right", fontsize=10)
    ax.grid(True, alpha=0.3)
    fig.autofmt_xdate()
    fig.tight_layout()

    output_path = os.path.join(out_dir, "order_flow.png")
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_liquidity_score(df: pd.DataFrame, plots_dir: str = "plots") -> str:
    """Plot the liquidity score over time and save as a PNG.

    The liquidity score is a normalized metric between 0 and 100 that
    combines total bid/ask liquidity, spread, and order book imbalance.
    A horizontal reference line is drawn at 50 (the neutral score) to
    help visualize whether liquidity is above or below average.

    Parameters
    ----------
    df : pandas.DataFrame
        The trading data. Must contain ``system_time`` and
        ``liquidity_score`` columns.
    plots_dir : str, optional
        Directory to save the plot, by default ``"plots"``.

    Returns
    -------
    str
        The absolute path to the saved PNG file.
    """
    out_dir = _ensure_plots_dir(plots_dir)
    x = _prepare_time_axis(df)
    y = df["liquidity_score"]

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(x, y, color="mediumpurple", linewidth=0.8)
    # Draw a horizontal reference line at the neutral score (50).
    ax.axhline(y=50, color="gray", linestyle="--", linewidth=0.8, alpha=0.7, label="Neutral (50)")
    ax.set_title("Liquidity Score Over Time", fontsize=14)
    ax.set_xlabel("Time", fontsize=11)
    ax.set_ylabel("Liquidity Score (0-100)", fontsize=11)
    ax.set_ylim(0, 100)
    ax.legend(loc="upper right", fontsize=10)
    ax.grid(True, alpha=0.3)
    fig.autofmt_xdate()
    fig.tight_layout()

    output_path = os.path.join(out_dir, "liquidity_score.png")
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_rolling_volatility(df: pd.DataFrame, plots_dir: str = "plots") -> str:
    """Plot the rolling volatility over time and save as a PNG.

    Rolling volatility measures the standard deviation of the midpoint
    price over a rolling window, providing a measure of price variability
    at each point in time. Higher values indicate greater price
    fluctuations.

    Parameters
    ----------
    df : pandas.DataFrame
        The trading data. Must contain ``system_time`` and
        ``rolling_volatility`` columns.
    plots_dir : str, optional
        Directory to save the plot, by default ``"plots"``.

    Returns
    -------
    str
        The absolute path to the saved PNG file.
    """
    out_dir = _ensure_plots_dir(plots_dir)
    x = _prepare_time_axis(df)
    y = df["rolling_volatility"]

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(x, y, color="teal", linewidth=0.8)
    ax.set_title("Rolling Volatility Over Time", fontsize=14)
    ax.set_xlabel("Time", fontsize=11)
    ax.set_ylabel("Rolling Volatility (USD)", fontsize=11)
    ax.grid(True, alpha=0.3)
    fig.autofmt_xdate()
    fig.tight_layout()

    output_path = os.path.join(out_dir, "rolling_volatility.png")
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_market_regime(df: pd.DataFrame, plots_dir: str = "plots") -> str:
    """Plot the detected market regime over time and save as a PNG.

    This function visualizes the ``market_regime`` column using two
    complementary techniques so that each regime is clearly
    distinguishable:

    1. **Background regions** — contiguous runs of the same regime are
       highlighted with a semi-transparent coloured band (``axvspan``)
       spanning the full height of the plot.  This makes regime
       transitions immediately visible at a glance.
    2. **Colour-coded markers** — a scatter point is drawn for every
       observation, coloured according to its regime.  This preserves
       the exact timestamp of each data point.

    The regime colour mapping is:

    * **High Liquidity** — green
    * **Low Liquidity** — red
    * **Volatile** — orange
    * **Balanced** — blue

    Parameters
    ----------
    df : pandas.DataFrame
        The trading data. Must contain ``system_time`` and
        ``market_regime`` columns.
    plots_dir : str, optional
        Directory to save the plot, by default ``"plots"``.

    Returns
    -------
    str
        The absolute path to the saved PNG file.
    """
    out_dir = _ensure_plots_dir(plots_dir)
    x = _prepare_time_axis(df)
    regimes = df["market_regime"]

    # Colour map for each regime category.
    regime_colors = {
        "High Liquidity": "green",
        "Low Liquidity": "red",
        "Volatile": "orange",
        "Balanced": "blue",
    }

    fig, ax = plt.subplots(figsize=(14, 4))

    # --- Background regions ------------------------------------------------
    # Draw a coloured band for each contiguous run of the same regime.
    # This makes regime transitions immediately visible.
    if len(regimes) > 0:
        # Identify contiguous blocks of identical regime values using
        # pandas' ``shift`` — ``np.diff`` cannot be used on string arrays.
        # ``regimes != regimes.shift()`` is True wherever the regime
        # changes from the previous row (and True for the first row
        # because ``shift`` produces NaN there).
        change_mask = regimes != regimes.shift()
        block_starts = np.where(change_mask.to_numpy())[0]
        # Append the end of the array so the last block is closed.
        block_ends = np.append(block_starts[1:], len(regimes))

        for start, end in zip(block_starts, block_ends, strict=False):
            regime = regimes.iloc[start]
            color = regime_colors.get(regime, "gray")
            x_start = x.iloc[start]
            x_end = x.iloc[end - 1]
            ax.axvspan(x_start, x_end, alpha=0.15, color=color, zorder=0)

    # --- Scatter markers ---------------------------------------------------
    # Plot each regime as a separate scatter series so the legend
    # correctly labels each colour.
    for regime, color in regime_colors.items():
        mask = regimes == regime
        if mask.any():
            ax.scatter(
                x[mask],
                np.zeros(mask.sum()),
                color=color,
                label=regime,
                s=20,
                alpha=0.7,
                edgecolors="white",
                linewidths=0.3,
                zorder=3,
            )

    ax.set_title("Market Regime Over Time", fontsize=14)
    ax.set_xlabel("Time", fontsize=11)
    ax.set_ylabel("Regime", fontsize=11)
    ax.set_yticks([])
    # Only add a legend when there are labelled artists to display.
    # This avoids a UserWarning when the DataFrame is empty.
    handles, _ = ax.get_legend_handles_labels()
    if handles:
        ax.legend(loc="upper right", fontsize=10)
    ax.grid(True, axis="x", alpha=0.3)
    fig.autofmt_xdate()
    fig.tight_layout()

    output_path = os.path.join(out_dir, "market_regime.png")
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_close_price(df: pd.DataFrame, plots_dir: str = "plots") -> str:
    """Plot the close price over time and save as a PNG.

    Designed for OHLCV-style datasets that contain ``close`` and a datetime
    column. The time axis falls back to common datetime column names such as
    ``timestamp`` or ``date`` when ``system_time`` is absent.

    Parameters
    ----------
    df : pandas.DataFrame
        The trading data. Must contain ``close`` and a datetime column.
    plots_dir : str, optional
        Directory to save the plot, by default ``"plots"``.

    Returns
    -------
    str
        The absolute path to the saved PNG file.
    """
    out_dir = _ensure_plots_dir(plots_dir)
    x = _prepare_time_axis(df)
    y = df["close"]

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(x, y, color="seagreen", linewidth=0.8)
    ax.set_title("Close Price Over Time", fontsize=14)
    ax.set_xlabel("Time", fontsize=11)
    ax.set_ylabel("Close Price (USD)", fontsize=11)
    ax.grid(True, alpha=0.3)
    fig.autofmt_xdate()
    fig.tight_layout()

    output_path = os.path.join(out_dir, "close_price.png")
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_volume(df: pd.DataFrame, plots_dir: str = "plots") -> str:
    """Plot traded volume over time and save as a PNG.

    Designed for OHLCV-style datasets that contain ``volume`` and a datetime
    column. The time axis falls back to common datetime column names such as
    ``timestamp`` or ``date`` when ``system_time`` is absent.

    Parameters
    ----------
    df : pandas.DataFrame
        The trading data. Must contain ``volume`` and a datetime column.
    plots_dir : str, optional
        Directory to save the plot, by default ``"plots"``.

    Returns
    -------
    str
        The absolute path to the saved PNG file.
    """
    out_dir = _ensure_plots_dir(plots_dir)
    x = _prepare_time_axis(df)
    y = df["volume"]

    fig, ax = plt.subplots(figsize=(14, 4))
    ax.bar(x, y, width=1.0, color="slateblue", alpha=0.7)
    ax.set_title("Volume Over Time", fontsize=14)
    ax.set_xlabel("Time", fontsize=11)
    ax.set_ylabel("Volume", fontsize=11)
    ax.grid(True, alpha=0.3)
    fig.autofmt_xdate()
    fig.tight_layout()

    output_path = os.path.join(out_dir, "volume.png")
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_all_visualizations(df: pd.DataFrame, plots_dir: str = "plots") -> list[str]:
    """Generate visualization charts and save them to the plots directory.

    This function discovers and calls every individual ``plot_*`` function
    defined in the module, skipping any plot that depends on columns missing
    from the provided DataFrame.
    """
    saved_files: list[str] = []
    current_module = inspect.getmodule(plot_all_visualizations)
    for name, func in sorted(inspect.getmembers(current_module, inspect.isfunction)):
        if name.startswith("plot_") and name != "plot_all_visualizations":
            try:
                saved_files.append(func(df, plots_dir))
            except (KeyError, ValueError, TypeError):
                continue
    return saved_files
