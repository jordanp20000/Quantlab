"""Execution cost estimation for market buy orders.

This module provides a function to estimate the execution cost (slippage)
of a market buy order using the ask-side order book.  The order book is
represented by the ``asks_notional_0`` through ``asks_notional_14`` and
``asks_distance_0`` through ``asks_distance_14`` columns in the trading
DataFrame.

Typical usage::

    from core.dataset_manager import DatasetManager
    from execution import estimate_slippage

    dm = DatasetManager()
    df = dm.load_file("data/processed/sample_metrics.csv")
    result = estimate_slippage(df, order_size_usd=50000)
    print(result)
"""

from collections.abc import Sequence
import os
import sys

import pandas as pd

# Ensure the src directory is importable when running as a script.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core.dataset_manager import DatasetManager

# ---------------------------------------------------------------------------
# Core function
# ---------------------------------------------------------------------------


def estimate_slippage(
    df: pd.DataFrame,
    order_size_usd: float,
    price_col: str = "midpoint",
) -> dict:
    """Estimate the execution cost of a market buy order.

    A market buy order consumes liquidity from the ask side of the order
    book, starting at the best ask (level 0) and walking up the book
    until the order is fully filled or the available liquidity is
    exhausted.  This function simulates that process and returns the
        volume-weighted average execution price, the slippage relative to
    the reference price, the total liquidity consumed, and any unfilled amount.

    Assumptions
    -----------
    1. **Snapshot row**: The function uses the **last row** of the
       DataFrame as the order-book snapshot.  This represents the most
       recent market state.
        2. **Ask price**: The ask price at level *i* is computed as
       ``reference_price + asks_distance_i``, where
       ``reference_price`` is the value in the column specified by
       ``price_col`` (default ``"midpoint"``) and ``asks_distance_i``
       is the price distance from the reference price to the *i*-th
       ask level.
    3. **Quantity**: The quantity available at level *i* is
       derived from the notional and the ask price:
       ``quantity_i = asks_notional_i / ask_price_i``.
    4. **Order consumption**: A market buy order consumes liquidity
       level-by-level, starting from level 0.  At each level, the
       function consumes as much notional as needed (up to the level's
       available notional) before moving to the next level.
    5. **Execution price**: The average execution price is the
       volume-weighted average price (VWAP) across all consumed levels,
           weighted by the quantity consumed at each level.
    6. **Slippage**: Slippage is defined as
              ``(avg_execution_price - reference_price) / reference_price`` and
       is expressed as a fraction (e.g. ``0.001`` means 0.1 %).
    7. **Insufficient liquidity**: If the total available ask-side
       liquidity is less than ``order_size_usd``, the order is only
       partially filled.  The ``unfilled_amount`` field reports the
       remaining USD that could not be executed, and the execution
       price / slippage are computed based on the liquidity that *was*
       consumed.
    8. **Zero or negative order size**: If ``order_size_usd`` is zero or
       negative, the function returns zero consumption with no slippage.

    Parameters
    ----------
    df : pandas.DataFrame
        The trading data.  Must contain ``midpoint``,
        ``asks_distance_0`` through ``asks_distance_14``, and
        ``asks_notional_0`` through ``asks_notional_14`` columns.
    order_size_usd : float
        The size of the market buy order in USD.

    Returns
    -------
    dict
        A dictionary with the following keys:

        * ``avg_execution_price`` (float) — The VWAP across all
          consumed levels.  ``0.0`` if no liquidity was consumed.
        * ``slippage`` (float) — Slippage relative to the midpoint,
          expressed as a fraction.  ``0.0`` if no liquidity was
          consumed.
        * ``total_liquidity_consumed`` (float) — Total USD notional
          consumed from the order book.
        * ``unfilled_amount`` (float) — Remaining USD that could not be
          filled due to insufficient liquidity.

    Raises
    ------
    ValueError
        If any of the required columns are missing from the DataFrame.
    """
    # --- Validate required columns -----------------------------------------
    required_cols = ["midpoint"]
    for i in range(15):
        required_cols.append(f"asks_distance_{i}")
        required_cols.append(f"asks_notional_{i}")
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Missing required columns: {missing_cols}. "
            f"Expected 'midpoint', 'asks_distance_0' through "
            f"'asks_distance_14', and 'asks_notional_0' through "
            f"'asks_notional_14'."
        )

    # --- Handle edge case: zero or negative order size ---------------------
    if order_size_usd <= 0:
        return {
            "avg_execution_price": 0.0,
            "slippage": 0.0,
            "total_liquidity_consumed": 0.0,
            "unfilled_amount": 0.0,
        }

    # --- Use the last row as the order-book snapshot -----------------------
    row = df.iloc[-1]
    midpoint = float(row["midpoint"])

    # --- Build the ask-side order book -------------------------------------
    # Each level has a price (midpoint + distance) and a notional value.
    # The quantity at each level is notional / price.
    levels = []
    for i in range(15):
        distance = float(row[f"asks_distance_{i}"])
        notional = float(row[f"asks_notional_{i}"])
        ask_price = midpoint + distance
        if ask_price > 0 and notional > 0:
            quantity = notional / ask_price
            levels.append(
                {
                    "price": ask_price,
                    "notional": notional,
                    "quantity": quantity,
                }
            )

    # --- Walk the book to fill the order -----------------------------------
    remaining = order_size_usd
    total_notional_consumed = 0.0
    total_quantity_consumed = 0.0

    for level in levels:
        if remaining <= 0:
            break
        # Consume as much as possible from this level.
        consume_notional = min(remaining, level["notional"])
        consume_quantity = consume_notional / level["price"]
        total_notional_consumed += consume_notional
        total_quantity_consumed += consume_quantity
        remaining -= consume_notional

    unfilled_amount = remaining

    # --- Compute execution price and slippage ------------------------------
    if total_quantity_consumed > 0:
        avg_execution_price = total_notional_consumed / total_quantity_consumed
        slippage = (avg_execution_price - midpoint) / midpoint
    else:
        avg_execution_price = 0.0
        slippage = 0.0

    return {
        "avg_execution_price": avg_execution_price,
        "slippage": slippage,
        "total_liquidity_consumed": total_notional_consumed,
        "unfilled_amount": unfilled_amount,
    }


# ---------------------------------------------------------------------------
# Example / demo
# ---------------------------------------------------------------------------


def _print_slippage_table(df: pd.DataFrame, order_sizes: Sequence[float]) -> None:
    """Print a clean, readable table of slippage estimates.

    Parameters
    ----------
    df : pandas.DataFrame
        The trading data (must contain the columns required by
        :func:`estimate_slippage`).
    order_sizes : Sequence of float
        A sequence of order sizes in USD to estimate slippage for.
    """
    # Use the last row for display purposes.
    row = df.iloc[-1]
    midpoint = float(row["midpoint"])

    print("\n" + "=" * 70)
    print("Market Buy Order Slippage Estimation")
    print("=" * 70)
    print(f"  Reference (midpoint price): ${midpoint:,.2f}")
    print("-" * 70)
    header = (
        f"{'Order Size':>14} | {'Avg Exec Price':>16} | "
        f"{'Slippage':>10} | {'Liquidity Consumed':>18} | "
        f"{'Unfilled':>12}"
    )
    print(header)
    print("-" * 70)

    for size in order_sizes:
        result = estimate_slippage(df, order_size_usd=size)
        avg_price = result["avg_execution_price"]
        slippage = result["slippage"]
        consumed = result["total_liquidity_consumed"]
        unfilled = result["unfilled_amount"]

        print(
            f"${size:>12,.0f} | ${avg_price:>14,.2f} | "
            f"{slippage:>8.4%} | ${consumed:>16,.2f} | "
            f"${unfilled:>10,.2f}"
        )

    print("=" * 70)


if __name__ == "__main__":
    # Load the cleaned data via DatasetManager.
    data_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "..",
        "data",
        "processed",
        "BTC_1min_clean.csv",
    )
    dm = DatasetManager()
    try:
        df = dm.load_file(data_path)
    except FileNotFoundError:
        print(f"Data file not found: {data_path}")
        print("Please run clean_data.py first to generate it.")
        sys.exit(1)

    # Estimate slippage for market buy orders of $10K, $50K, and $100K.
    order_sizes = [10_000, 50_000, 100_000]
    _print_slippage_table(df, order_sizes)
