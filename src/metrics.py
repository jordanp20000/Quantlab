"""Market microstructure metrics for trading data.

This module provides reusable functions that operate on a pandas DataFrame
containing market microstructure data (e.g. order-book snapshots, trades,
or bar data).  Every function accepts the column names it needs via
explicit parameters — the defaults (``midpoint``, ``spread``, ``buys``,
``sells``) match the canonical order-book schema used by the sample
dataset, but any CSV with equivalent columns works equally well.

Each function is designed to be **pure** — it does not modify the input
DataFrame unless it is explicitly intended to create a new metric column
(in which case the function name and docstring make that clear).

Typical usage::

    from core.dataset_manager import DatasetManager
    from metrics import calculate_returns, calculate_volume_imbalance

    dm = DatasetManager()
    df = dm.load_file("data/processed/sample_clean.csv")
    returns = calculate_returns(df, price_col="midpoint")
    imbalance = calculate_volume_imbalance(df)
"""

import numpy as np
import pandas as pd


def _as_series(result: object) -> pd.Series:
    """Narrow a pandas ``Series | DataFrame`` union result to a Series.

    pandas 3.x types many aggregators (rolling, ewm, resample) as
    returning ``Series | DataFrame`` because they also accept DataFrame
    input.  At runtime a Series input always yields a Series, so assert
    that here for the type checker.
    """
    if isinstance(result, pd.Series):
        return result
    raise TypeError(
        "Expected a pandas Series result, got " + type(result).__name__
    )


def _as_frame(result: object) -> pd.DataFrame:
    """Narrow a pandas ``Series | DataFrame`` union result to a DataFrame."""
    if isinstance(result, pd.DataFrame):
        return result
    raise TypeError(
        "Expected a pandas DataFrame result, got " + type(result).__name__
    )


# ---------------------------------------------------------------------------
# Price-based metrics
# ---------------------------------------------------------------------------


def calculate_returns(df: pd.DataFrame, price_col: str = "midpoint") -> pd.Series:
    """Calculate simple (percentage) returns for a price column.

    Returns are computed as ``(P_t - P_{t-1}) / P_{t-1}``. The first row
    will be ``NaN`` because there is no prior price to compare against.

    Parameters
    ----------
    df : pandas.DataFrame
        The trading data. Must contain the column specified by ``price_col``.
    price_col : str, optional
        Name of the column to use as the price series, by default
        ``"midpoint"``.

    Returns
    -------
    pandas.Series
        A Series of simple returns aligned with ``df``'s index.
    """
    price = _as_series(df[price_col])
    return price.pct_change()


def calculate_log_returns(df: pd.DataFrame, price_col: str = "midpoint") -> pd.Series:
    """Calculate logarithmic returns for a price column.

    Log returns are computed as ``ln(P_t / P_{t-1})``. They are preferred
    over simple returns in many quantitative analyses because they are
    additive across time.

    Parameters
    ----------
    df : pandas.DataFrame
        The trading data. Must contain the column specified by ``price_col``.
    price_col : str, optional
        Name of the column to use as the price series, by default
        ``"midpoint"``.

    Returns
    -------
    pandas.Series
        A Series of log returns aligned with ``df``'s index.
    """
    price = _as_series(df[price_col])
    ratio = price.div(price.shift(1))
    # Compute over an explicitly-typed float64 array: numpy's ufunc stubs
    # only resolve completely for concrete ndarray dtypes, so calling
    # np.log directly on a Series leaves the inferred type incomplete.
    # Zero or negative prices are invalid market data; log of them yields
    # -inf / nan.  The errstate guard keeps that well-defined result
    # without emitting numpy divide/invalid warnings (values are
    # unchanged from the plain np.log computation).
    with np.errstate(divide="ignore", invalid="ignore"):
        log_values = np.log(ratio.to_numpy(dtype=np.float64))
    return pd.Series(log_values, index=ratio.index, name=ratio.name)


def calculate_price_volatility(
    df: pd.DataFrame,
    price_col: str = "midpoint",
    window: int = 20,
) -> pd.Series:
    """Calculate rolling price volatility (standard deviation of returns).

    Volatility is computed as the rolling standard deviation of simple
    returns over a specified window. A larger window produces a smoother
    but more lagged volatility estimate.

    Parameters
    ----------
    df : pandas.DataFrame
        The trading data. Must contain the column specified by ``price_col``.
    price_col : str, optional
        Name of the column to use as the price series, by default
        ``"midpoint"``.
    window : int, optional
        Rolling window size in number of rows, by default 20.

    Returns
    -------
    pandas.Series
        A Series of rolling volatility values aligned with ``df``'s index.
    """
    returns = calculate_returns(df, price_col=price_col)
    return _as_series(returns.rolling(window=window).std())


def calculate_price_range(df: pd.DataFrame, price_col: str = "midpoint") -> pd.Series:
    """Calculate the price range (max - min) of the price column.

    This returns a single scalar value wrapped in a Series, representing
    the total price range over the entire dataset.

    Parameters
    ----------
    df : pandas.DataFrame
        The trading data. Must contain the column specified by ``price_col``.
    price_col : str, optional
        Name of the column to use as the price series, by default
        ``"midpoint"``.

    Returns
    -------
    pandas.Series
        A one-element Series containing the price range.
    """
    price = df[price_col]
    return pd.Series(price.max() - price.min())


# ---------------------------------------------------------------------------
# Volume-based metrics
# ---------------------------------------------------------------------------


def calculate_total_volume(df: pd.DataFrame) -> pd.Series:
    """Calculate total trading volume (buys + sells) for each row.

    Parameters
    ----------
    df : pandas.DataFrame
        The trading data. Must contain ``buys`` and ``sells`` columns.

    Returns
    -------
    pandas.Series
        A Series of total volume per row.
    """
    return df["buys"] + df["sells"]


def calculate_volume_imbalance(df: pd.DataFrame) -> pd.Series:
    """Calculate the volume imbalance between buys and sells.

    The volume imbalance is defined as::

        (buys - sells) / (buys + sells)

    A value of +1 means all volume was buys; -1 means all sells; 0 means
    equal buys and sells. Rows where total volume is zero return ``NaN``.

    Parameters
    ----------
    df : pandas.DataFrame
        The trading data. Must contain ``buys`` and ``sells`` columns.

    Returns
    -------
    pandas.Series
        A Series of volume imbalance values in the range [-1, 1].
    """
    total = calculate_total_volume(df)
    # Avoid division by zero: replace zero totals with NaN
    return (df["buys"] - df["sells"]) / total.replace(0, np.nan)


def calculate_buy_sell_ratio(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate the ratio of buys to sells for each row.

    This function computes ``buys / sells`` for each row and stores the
    result in a new column called ``buy_sell_ratio``. A ratio > 1
    indicates more buying than selling volume. Rows where the sells
    volume is zero return ``NaN`` to avoid division-by-zero errors.

    Unlike the other pure functions in this module, this function
    **modifies** the DataFrame by adding a new column. A copy of the
    DataFrame is made internally so the caller's original DataFrame is
    not affected.

    Parameters
    ----------
    df : pandas.DataFrame
        The trading data. Must contain ``buys`` and ``sells`` columns.

    Returns
    -------
    pandas.DataFrame
        A copy of the DataFrame with an added ``buy_sell_ratio`` column.

    Raises
    ------
    ValueError
        If ``buys`` or ``sells`` columns are missing from the DataFrame.
    """
    # Validate that required columns exist
    required_cols = ["buys", "sells"]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Missing required columns: {missing_cols}. Expected columns 'buys' and 'sells'."
        )

    # Work on a copy to avoid modifying the caller's DataFrame
    df_copy = df.copy()

    # Calculate buys / sells, replacing zero sells with NaN to handle
    # division by zero gracefully
    df_copy["buy_sell_ratio"] = df_copy["buys"] / df_copy["sells"].replace(0, np.nan)

    return df_copy


def calculate_net_order_flow(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate the net order flow (buys - sells) for each row.

    Net order flow represents the difference between buying and selling
    volume. A positive value indicates net buying pressure, while a
    negative value indicates net selling pressure.

    This function **modifies** the DataFrame by adding a new column.
    A copy of the DataFrame is made internally so the caller's original
    DataFrame is not affected.

    Parameters
    ----------
    df : pandas.DataFrame
        The trading data. Must contain ``buys`` and ``sells`` columns.

    Returns
    -------
    pandas.DataFrame
        A copy of the DataFrame with an added ``net_order_flow`` column.

    Raises
    ------
    ValueError
        If ``buys`` or ``sells`` columns are missing from the DataFrame.
    """
    # Validate that required columns exist
    required_cols = ["buys", "sells"]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Missing required columns: {missing_cols}. Expected columns 'buys' and 'sells'."
        )

    # Work on a copy to avoid modifying the caller's DataFrame
    df_copy = df.copy()

    # Calculate net order flow: buys minus sells
    df_copy["net_order_flow"] = df_copy["buys"] - df_copy["sells"]

    return df_copy


def calculate_volume_ma(
    df: pd.DataFrame,
    window: int = 20,
) -> pd.Series:
    """Calculate the rolling moving average of total volume.

    Parameters
    ----------
    df : pandas.DataFrame
        The trading data. Must contain ``buys`` and ``sells`` columns.
    window : int, optional
        Rolling window size in number of rows, by default 20.

    Returns
    -------
    pandas.Series
        A Series of rolling volume moving averages.
    """
    total = calculate_total_volume(df)
    return _as_series(total.rolling(window=window).mean())


# ---------------------------------------------------------------------------
# Order book depth metrics
# ---------------------------------------------------------------------------


def calculate_bid_depth(df: pd.DataFrame, levels: int = 5) -> pd.Series:
    """Calculate the total bid-side order book depth.

    Sums the ``bids_notional_*`` columns from level 0 up to ``levels - 1``.

    Parameters
    ----------
    df : pandas.DataFrame
        The trading data. Must contain ``bids_notional_0`` through
        ``bids_notional_{levels-1}`` columns.
    levels : int, optional
        Number of order book levels to include, by default 5.

    Returns
    -------
    pandas.Series
        A Series of total bid depth per row.
    """
    cols = [f"bids_notional_{i}" for i in range(levels)]
    return df[cols].sum(axis=1)


def calculate_ask_depth(df: pd.DataFrame, levels: int = 5) -> pd.Series:
    """Calculate the total ask-side order book depth.

    Sums the ``asks_notional_*`` columns from level 0 up to ``levels - 1``.

    Parameters
    ----------
    df : pandas.DataFrame
        The trading data. Must contain ``asks_notional_0`` through
        ``asks_notional_{levels-1}`` columns.
    levels : int, optional
        Number of order book levels to include, by default 5.

    Returns
    -------
    pandas.Series
        A Series of total ask depth per row.
    """
    cols = [f"asks_notional_{i}" for i in range(levels)]
    return df[cols].sum(axis=1)


def calculate_order_book_imbalance(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate order book imbalance and add it as a new column.

    This function uses the pre-computed ``total_bid_liquidity`` and
    ``total_ask_liquidity`` columns to calculate the order book
    imbalance, defined as::

        (total_bid_liquidity - total_ask_liquidity) / (total_bid_liquidity + total_ask_liquidity)

    The result is stored in a new column called ``order_book_imbalance``.
    Division-by-zero is handled safely by replacing zero totals with NaN.

    Unlike the other pure functions in this module, this function
    **modifies** the DataFrame by adding a new column. A copy of the
    DataFrame is made internally so the caller's original DataFrame is
    not affected.

    Parameters
    ----------
    df : pandas.DataFrame
        The trading data. Must contain ``total_bid_liquidity`` and
        ``total_ask_liquidity`` columns.

    Returns
    -------
    pandas.DataFrame
        A copy of the DataFrame with an added ``order_book_imbalance``
        column.

    Raises
    ------
    ValueError
        If ``total_bid_liquidity`` or ``total_ask_liquidity`` columns
        are missing from the DataFrame.
    """
    # Validate that required columns exist
    required_cols = ["total_bid_liquidity", "total_ask_liquidity"]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Missing required columns: {missing_cols}. "
            f"Expected columns total_bid_liquidity and total_ask_liquidity."
        )

    # Work on a copy to avoid modifying the caller's DataFrame
    df_copy = df.copy()

    # Calculate the order book imbalance, handling division-by-zero safely
    bid_liq = df_copy["total_bid_liquidity"]
    ask_liq = df_copy["total_ask_liquidity"]
    total = bid_liq + ask_liq
    df_copy["order_book_imbalance"] = (bid_liq - ask_liq) / total.replace(0, np.nan)

    return df_copy


def calculate_market_impact_cost(df: pd.DataFrame) -> pd.Series:
    """Calculate the weighted average market impact cost.

    This metric combines the order book imbalance with the spread to
    estimate the effective cost of executing a market order. It is
    computed as::

        order_book_imbalance * spread

    where ``order_book_imbalance`` is calculated from the
    ``total_bid_liquidity`` and ``total_ask_liquidity`` columns, and
    ``spread`` is the bid-ask spread. A higher absolute value indicates
    a more expensive execution environment.

    .. note::
        This is a simple first-order approximation, **not** a textbook
        price-impact model (e.g. Kyle's lambda or Almgren-Chriss): it
        does not model trade size, temporary vs. permanent impact, or
        nonlinearity. Use it as a comparative indicator across rows or
        datasets, not as an absolute execution-cost prediction.

    Parameters
    ----------
    df : pandas.DataFrame
        The trading data. Must contain ``total_bid_liquidity``,
        ``total_ask_liquidity``, and ``spread`` columns.

    Returns
    -------
    pandas.Series
        A Series of market impact cost values.
    """
    df_with_imbalance = calculate_order_book_imbalance(df)
    return df_with_imbalance["order_book_imbalance"] * df["spread"]


# ---------------------------------------------------------------------------
# Time-based metrics
# ---------------------------------------------------------------------------


def calculate_time_between_observations(
    df: pd.DataFrame,
    time_col: str = "system_time",
) -> pd.Series:
    """Calculate the time difference between consecutive observations.

    The result is returned in seconds as a float Series. The first row
    will be ``NaT`` (not a time) because there is no prior observation.

    Parameters
    ----------
    df : pandas.DataFrame
        The trading data. Must contain the column specified by ``time_col``
        as a datetime type.
    time_col : str, optional
        Name of the datetime column, by default ``"system_time"``.

    Returns
    -------
    pandas.Series
        A Series of time differences in seconds.
    """
    time_diff = df[time_col].diff()
    return time_diff.dt.total_seconds()


def calculate_observation_frequency(
    df: pd.DataFrame,
    time_col: str = "system_time",
) -> pd.Series:
    """Calculate the observation frequency (observations per second).

    This is the inverse of the time between observations. It is useful
    for detecting irregular sampling or gaps in the data.

    Parameters
    ----------
    df : pandas.DataFrame
        The trading data. Must contain the column specified by ``time_col``
        as a datetime type.
    time_col : str, optional
        Name of the datetime column, by default ``"system_time"``.

    Returns
    -------
    pandas.Series
        A Series of observation frequencies (obs/sec).
    """
    time_diff = calculate_time_between_observations(df, time_col=time_col)
    return 1.0 / time_diff.replace(0, np.nan)


# ---------------------------------------------------------------------------
# Resample / aggregation helpers
# ---------------------------------------------------------------------------


def resample_ohlc(
    df: pd.DataFrame,
    price_col: str = "midpoint",
    volume_cols: list | None = None,
    rule: str = "5min",
) -> pd.DataFrame:
    """Resample the data to a coarser time frequency and compute OHLC.

    This function groups the data by the specified time rule and computes
    open, high, low, close (OHLC) values for the price column, along with
    the sum of volume columns.

    Parameters
    ----------
    df : pandas.DataFrame
        The trading data. Must contain a ``system_time`` column as a
        datetime type (set as the index internally).
    price_col : str, optional
        Name of the column to compute OHLC for, by default ``"midpoint"``.
    volume_cols : list of str, optional
        List of volume column names to sum during resampling. If ``None``,
        no volume columns are included.
    rule : str, optional
        Resampling frequency rule (e.g., ``"5min"``, ``"1H"``), by default
        ``"5min"``.

    Returns
    -------
    pandas.DataFrame
        A new DataFrame with OHLC columns and (optionally) summed volume
        columns, indexed by the resampled time periods.
    """
    # Work on a copy to avoid modifying the caller's DataFrame
    df_copy = df.copy()
    df_copy = df_copy.set_index("system_time")

    # Compute OHLC for the price column
    ohlc = _as_frame(df_copy[price_col].resample(rule).ohlc())

    # Optionally sum volume columns
    if volume_cols:
        vol_sums = _as_frame(df_copy[volume_cols].resample(rule).sum())
        result = pd.concat([ohlc, vol_sums], axis=1)
    else:
        result = ohlc

    return result


def calculate_rolling_correlation(
    df: pd.DataFrame,
    col_a: str,
    col_b: str,
    window: int = 20,
) -> pd.Series:
    """Calculate the rolling correlation between two columns.

    Parameters
    ----------
    df : pandas.DataFrame
        The trading data. Must contain both ``col_a`` and ``col_b``.
    col_a : str
        Name of the first column.
    col_b : str
        Name of the second column.
    window : int, optional
        Rolling window size in number of rows, by default 20.

    Returns
    -------
    pandas.Series
        A Series of rolling correlation values.
    """
    # Zero-variance windows make numpy's corrcoef divide by zero;
    # suppress that RuntimeWarning (NaN results are the correct outcome).
    with np.errstate(invalid="ignore", divide="ignore"):
        return _as_series(df[col_a].rolling(window=window).corr(df[col_b]))


# ---------------------------------------------------------------------------
# Metric-creation functions (these DO add columns to the DataFrame)
# ---------------------------------------------------------------------------


def add_returns_column(
    df: pd.DataFrame,
    price_col: str = "midpoint",
    inplace: bool = False,
) -> pd.DataFrame:
    """Add a ``returns`` column to the DataFrame.

    Unlike the other functions in this module, this function **modifies**
    the DataFrame by adding a new column. Use ``inplace=True`` to modify
    the original DataFrame, or ``inplace=False`` (default) to return a
    copy with the new column.

    Parameters
    ----------
    df : pandas.DataFrame
        The trading data. Must contain the column specified by ``price_col``.
    price_col : str, optional
        Name of the column to use as the price series, by default
        ``"midpoint"``.
    inplace : bool, optional
        If ``True``, modify the DataFrame in place. If ``False``, return
        a copy. By default ``False``.

    Returns
    -------
    pandas.DataFrame
        The DataFrame with an added ``returns`` column.
    """
    target = df if inplace else df.copy()
    target["returns"] = calculate_returns(df, price_col=price_col)
    return target


def add_volume_imbalance_column(
    df: pd.DataFrame,
    inplace: bool = False,
) -> pd.DataFrame:
    """Add a ``volume_imbalance`` column to the DataFrame.

    Unlike the other functions in this module, this function **modifies**
    the DataFrame by adding a new column. Use ``inplace=True`` to modify
    the original DataFrame, or ``inplace=False`` (default) to return a
    copy with the new column.

    Parameters
    ----------
    df : pandas.DataFrame
        The trading data. Must contain ``buys`` and ``sells`` columns.
    inplace : bool, optional
        If ``True``, modify the DataFrame in place. If ``False``, return
        a copy. By default ``False``.

    Returns
    -------
    pandas.DataFrame
        The DataFrame with an added ``volume_imbalance`` column.
    """
    target = df if inplace else df.copy()
    target["volume_imbalance"] = calculate_volume_imbalance(df)
    return target


def add_order_book_imbalance_column(
    df: pd.DataFrame,
    inplace: bool = False,
) -> pd.DataFrame:
    """Add an ``order_book_imbalance`` column to the DataFrame.

    This is a convenience wrapper around
    :func:`calculate_order_book_imbalance` that adds the
    ``order_book_imbalance`` column to the DataFrame. Use
    ``inplace=True`` to modify the original DataFrame, or
    ``inplace=False`` (default) to return a copy with the new column.

    Parameters
    ----------
    df : pandas.DataFrame
        The trading data. Must contain ``total_bid_liquidity`` and
        ``total_ask_liquidity`` columns.
    inplace : bool, optional
        If ``True``, modify the DataFrame in place. If ``False``, return
        a copy. By default ``False``.

    Returns
    -------
    pandas.DataFrame
        The DataFrame with an added ``order_book_imbalance`` column.
    """
    result = calculate_order_book_imbalance(df)
    if inplace:
        df["order_book_imbalance"] = result["order_book_imbalance"]
        return df
    return result


def calculate_total_bid_liquidity(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate total bid liquidity and add it as a new column.

    This function sums the ``bids_notional_0`` through
    ``bids_notional_14`` columns for every row and stores the result in a
    new column called ``total_bid_liquidity``. The updated DataFrame is
    then returned.

    Unlike the other pure functions in this module, this function
    **modifies** the DataFrame by adding a new column. A copy of the
    DataFrame is made internally so the caller's original DataFrame is
    not affected.

    Parameters
    ----------
    df : pandas.DataFrame
        The trading data. Must contain columns ``bids_notional_0``
        through ``bids_notional_14``.

    Returns
    -------
    pandas.DataFrame
        A copy of the DataFrame with an added ``total_bid_liquidity``
        column.

    Raises
    ------
    ValueError
        If any of the required columns (``bids_notional_0`` through
        ``bids_notional_14``) are missing from the DataFrame.
    """
    # Validate that all required columns exist before performing the
    # calculation.
    required_cols = [f"bids_notional_{i}" for i in range(15)]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Missing required columns: {missing_cols}. "
            f"Expected columns bids_notional_0 through bids_notional_14."
        )

    # Work on a copy to avoid modifying the caller's DataFrame
    df_copy = df.copy()

    # Sum the bid notional columns across all 15 levels for each row
    df_copy["total_bid_liquidity"] = df_copy[required_cols].sum(axis=1)

    return df_copy


def calculate_total_ask_liquidity(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate total ask liquidity and add it as a new column.

    This function sums the ``asks_notional_0`` through
    ``asks_notional_14`` columns for every row and stores the result in a
    new column called ``total_ask_liquidity``. The updated DataFrame is
    then returned.

    Unlike the other pure functions in this module, this function
    **modifies** the DataFrame by adding a new column. A copy of the
    DataFrame is made internally so the caller's original DataFrame is
    not affected.

    Parameters
    ----------
    df : pandas.DataFrame
        The trading data. Must contain columns ``asks_notional_0``
        through ``asks_notional_14``.

    Returns
    -------
    pandas.DataFrame
        A copy of the DataFrame with an added ``total_ask_liquidity``
        column.

    Raises
    ------
    ValueError
        If any of the required columns (``asks_notional_0`` through
        ``asks_notional_14``) are missing from the DataFrame.
    """
    # Validate that all required columns exist before performing the
    # calculation.
    required_cols = [f"asks_notional_{i}" for i in range(15)]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Missing required columns: {missing_cols}. "
            f"Expected columns asks_notional_0 through asks_notional_14."
        )

    # Work on a copy to avoid modifying the caller's DataFrame
    df_copy = df.copy()

    # Sum the ask notional columns across all 15 levels for each row
    df_copy["total_ask_liquidity"] = df_copy[required_cols].sum(axis=1)

    return df_copy


def calculate_rolling_spread(
    df: pd.DataFrame,
    window: int = 20,
) -> pd.DataFrame:
    """Calculate the rolling average of the spread column.

    This function computes the rolling mean of the ``spread`` column
    over a configurable window size and stores the result in a new
    column called ``rolling_spread``.

    Unlike the other pure functions in this module, this function
    **modifies** the DataFrame by adding a new column. A copy of the
    DataFrame is made internally so the caller's original DataFrame is
    not affected.

    Parameters
    ----------
    df : pandas.DataFrame
        The trading data. Must contain a ``spread`` column.
    window : int, optional
        Rolling window size in number of rows, by default 20.

    Returns
    -------
    pandas.DataFrame
        A copy of the DataFrame with an added ``rolling_spread`` column.

    Raises
    ------
    ValueError
        If the ``spread`` column is missing from the DataFrame.
    """
    # Validate that the required column exists
    if "spread" not in df.columns:
        raise ValueError(
            "Missing required column: 'spread'. The DataFrame must contain a 'spread' column."
        )

    # Work on a copy to avoid modifying the caller's DataFrame
    df_copy = df.copy()

    # Calculate the rolling average of the spread column
    df_copy["rolling_spread"] = df_copy["spread"].rolling(window=window).mean()

    return df_copy


def calculate_rolling_volatility(
    df: pd.DataFrame,
    window: int = 20,
    price_col: str = "midpoint",
) -> pd.DataFrame:
    """Calculate the rolling standard deviation of a price column.

    This function computes the rolling standard deviation of the given
    price column over a configurable window size and stores the result in
    a new column called ``rolling_volatility``.

    Rolling volatility is a measure of price variability over time. A
    larger window produces a smoother but more lagged estimate, while a
    smaller window is more responsive but noisier. The first
    ``window - 1`` rows will be ``NaN`` because there is not enough data
    to compute the standard deviation.

    Unlike the other pure functions in this module, this function
    **modifies** the DataFrame by adding a new column. A copy of the
    DataFrame is made internally so the caller's original DataFrame is
    not affected.

    Parameters
    ----------
    df : pandas.DataFrame
        The trading data. Must contain the column specified by ``price_col``.
    window : int, optional
        Rolling window size in number of rows, by default 20.
    price_col : str, optional
        Name of the column to use as the price series, by default
        ``"midpoint"``.

    Returns
    -------
    pandas.DataFrame
        A copy of the DataFrame with an added ``rolling_volatility``
        column.

    Raises
    ------
    ValueError
        If the ``price_col`` column is missing from the DataFrame.
    """
    # Validate that the required column exists
    if price_col not in df.columns:
        raise ValueError(
            f"Missing required column: '{price_col}'. The DataFrame must contain a '{price_col}' column."
        )

    # Work on a copy to avoid modifying the caller's DataFrame
    df_copy = df.copy()

    # Calculate the rolling standard deviation of the price column.
    # The first (window - 1) rows will be NaN because there is not
    # enough data to compute the standard deviation.
    df_copy["rolling_volatility"] = df_copy[price_col].rolling(window=window).std()

    return df_copy


def calculate_liquidity_score(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate a normalized liquidity score between 0 and 100.

    This metric combines four order-book signals into a single
    dimensionless score:

    1. **Total bid liquidity** — the sum of all bid-side notional
       values (``total_bid_liquidity``).
    2. **Total ask liquidity** — the sum of all ask-side notional
       values (``total_ask_liquidity``).
    3. **Spread** — the bid-ask spread (``spread`` column).
    4. **Order book imbalance** — the signed difference between bid
       and ask liquidity normalized by their sum
       (``order_book_imbalance`` column, or computed from
       ``total_bid_liquidity`` and ``total_ask_liquidity`` if the
       column is not present).

    The score rewards **high liquidity** (more depth on both sides of
    the book), **low spread** (tighter markets), and a **balanced order
    book** (imbalance close to zero).  Each component is min-max
    normalized to the [0, 1] range so that no single signal dominates
    the result.  The three normalized sub-scores are then averaged and
    scaled to [0, 100].

    Calculation steps
    -----------------
    * ``total_liquidity = total_bid_liquidity + total_ask_liquidity``
    * ``liquidity_component`` — min-max normalization of
      ``total_liquidity`` (higher is better).
    * ``spread_component`` — *inverse* min-max normalization of
      ``spread`` so that lower spreads receive higher scores.
    * ``imbalance_component`` — *inverse* min-max normalization of
      ``|order_book_imbalance|`` so that a more balanced book
      (imbalance closer to zero) receives a higher score.
    * ``liquidity_score = (liquidity_component + spread_component
      + imbalance_component) / 3 * 100``

    Edge cases
    ----------
    * If a component has zero range (all values identical), a neutral
      score of 0.5 is assigned so the other components can still drive
      the result.
    * If any required column is missing, a ``ValueError`` is raised.

    Parameters
    ----------
    df : pandas.DataFrame
        The trading data. Must contain ``total_bid_liquidity``,
        ``total_ask_liquidity``, and ``spread`` columns. If
        ``order_book_imbalance`` is present it is used directly;
        otherwise it is computed from the bid and ask liquidity
        columns.

    Returns
    -------
    pandas.DataFrame
        A copy of the DataFrame with an added ``liquidity_score``
        column containing values in the range [0, 100].

    Raises
    ------
    ValueError
        If any of the required columns are missing from the DataFrame.
    """
    # Validate that required columns exist
    required_cols = ["total_bid_liquidity", "total_ask_liquidity", "spread"]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Missing required columns: {missing_cols}. "
            f"Expected columns 'total_bid_liquidity', 'total_ask_liquidity', "
            f"and 'spread'."
        )

    # Work on a copy to avoid modifying the caller's DataFrame
    df_copy = df.copy()

    bid_liq = df_copy["total_bid_liquidity"]
    ask_liq = df_copy["total_ask_liquidity"]
    spread = df_copy["spread"]

    # --- Step 1: total liquidity (higher is better) -------------------
    # Total liquidity is the sum of bid and ask liquidity. More depth on
    # both sides of the book means traders can execute larger orders with
    # less price impact.
    total_liquidity = bid_liq + ask_liq

    # --- Step 2: normalize liquidity to [0, 1] -------------------------
    # Min-max scaling: (x - min) / (max - min)
    # Higher total liquidity → higher component score.
    liq_range = total_liquidity.max() - total_liquidity.min()
    if liq_range > 0:
        liquidity_component = (total_liquidity - total_liquidity.min()) / liq_range
    else:
        # No variation — assign a neutral score so the other components
        # can still contribute.
        liquidity_component = pd.Series(0.5, index=df_copy.index)

    # --- Step 3: normalize spread inversely (lower spread is better) ---
    # Inverse min-max: (max - x) / (max - min)
    # This gives 1.0 for the lowest spread and 0.0 for the highest.
    # A tighter spread indicates a more liquid, efficient market.
    spread_range = spread.max() - spread.min()
    if spread_range > 0:
        spread_component = (spread.max() - spread) / spread_range
    else:
        spread_component = pd.Series(0.5, index=df_copy.index)

    # --- Step 4: normalize order book imbalance inversely --------------
    # Order book imbalance ranges from -1 (all ask) to +1 (all bid).
    # A value near 0 means the book is balanced, which is favorable for
    # liquidity because neither side dominates. We take the absolute value
    # and apply inverse min-max normalization so that lower |imbalance|
    # (more balanced) receives a higher score.
    #
    # If the ``order_book_imbalance`` column is already present (e.g.
    # produced by calculate_order_book_imbalance), use it directly.
    # Otherwise, compute it from the bid and ask liquidity columns.
    if "order_book_imbalance" in df_copy.columns:
        imbalance = df_copy["order_book_imbalance"]
    else:
        # Compute order book imbalance from bid/ask liquidity, handling
        # division-by-zero safely (rows where bid+ask == 0 get NaN).
        total = bid_liq + ask_liq
        imbalance = (bid_liq - ask_liq) / total.replace(0, np.nan)

    # Use the absolute value: a balanced book (|imbalance| ≈ 0) is best.
    abs_imbalance = imbalance.abs()
    imb_range = abs_imbalance.max() - abs_imbalance.min()
    if imb_range > 0:
        # Inverse min-max: (max - x) / (max - min)
        # Lower |imbalance| → higher component score.
        imbalance_component = (abs_imbalance.max() - abs_imbalance) / imb_range
    else:
        # No variation — assign a neutral score.
        imbalance_component = pd.Series(0.5, index=df_copy.index)

    # --- Step 5: combine and scale to [0, 100] ------------------------
    # Equal-weight the three components, then scale to 0-100.
    # Each component is in [0, 1], so the average is also in [0, 1].
    # Multiplying by 100 maps the result to the [0, 100] range.
    df_copy["liquidity_score"] = (
        (liquidity_component + spread_component + imbalance_component) / 3 * 100
    )

    return df_copy


def calculate_market_pressure(df: pd.DataFrame) -> pd.DataFrame:
    """Classify market pressure as Bullish, Bearish, or Neutral.

    This function uses three signals to determine the directional
    pressure of the market for each row:

    1. **Buy volume** (``buys`` column) — the number of buy trades.
    2. **Sell volume** (``sells`` column) — the number of sell trades.
    3. **Order book imbalance** (``order_book_imbalance`` column) —
       the signed difference between bid and ask liquidity normalized
       by their sum. A positive value means more bid liquidity
       (bullish bias); a negative value means more ask liquidity
       (bearish bias).

    Classification rules
    --------------------
    * **Bullish** — ``buys > sells`` **and** ``order_book_imbalance > 0``.
      Both the trade flow and the order book favour buying.
    * **Bearish** — ``sells > buys`` **and** ``order_book_imbalance < 0``.
      Both the trade flow and the order book favour selling.
    * **Neutral** — all other cases. This includes rows where the
      trade flow and order book send conflicting signals, or where
      either signal is exactly balanced (zero).

    The result is stored in a new column called ``market_pressure``
    containing the string values ``"Bullish"``, ``"Bearish"``, or
    ``"Neutral"``.

    Unlike the other pure functions in this module, this function
    **modifies** the DataFrame by adding a new column. A copy of the
    DataFrame is made internally so the caller's original DataFrame is
    not affected.

    Parameters
    ----------
    df : pandas.DataFrame
        The trading data. Must contain ``buys``, ``sells``, and
        ``order_book_imbalance`` columns.

    Returns
    -------
    pandas.DataFrame
        A copy of the DataFrame with an added ``market_pressure``
        column.

    Raises
    ------
    ValueError
        If any of the required columns are missing from the DataFrame.
    """
    # Validate that required columns exist
    required_cols = ["buys", "sells", "order_book_imbalance"]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Missing required columns: {missing_cols}. "
            f"Expected columns 'buys', 'sells', and 'order_book_imbalance'."
        )

    # Work on a copy to avoid modifying the caller's DataFrame
    df_copy = df.copy()

    buys = df_copy["buys"]
    sells = df_copy["sells"]
    imbalance = df_copy["order_book_imbalance"]

    # --- Classification rules ------------------------------------------
    # Bullish: buying pressure in both trade flow and order book.
    #   - More buy trades than sell trades (buys > sells)
    #   - More bid liquidity than ask liquidity (imbalance > 0)
    bullish_mask = (buys > sells) & (imbalance > 0)

    # Bearish: selling pressure in both trade flow and order book.
    #   - More sell trades than buy trades (sells > buys)
    #   - More ask liquidity than bid liquidity (imbalance < 0)
    bearish_mask = (sells > buys) & (imbalance < 0)

    # Neutral: all other cases (conflicting signals, or balanced).
    # Start with everything as Neutral, then override with Bullish/Bearish.
    df_copy["market_pressure"] = "Neutral"
    df_copy.loc[bullish_mask, "market_pressure"] = "Bullish"
    df_copy.loc[bearish_mask, "market_pressure"] = "Bearish"

    return df_copy


def detect_market_regime(df: pd.DataFrame) -> pd.DataFrame:
    """Classify each observation into a market regime category.

    This function uses three signals to classify each row into one of
    four market regimes:

    1. **Liquidity Score** (``liquidity_score`` column) — a normalized
       score between 0 and 100 that combines total liquidity, spread,
       and order book imbalance. Higher values indicate better liquidity.
    2. **Rolling Volatility** (``rolling_volatility`` column) — the
       rolling standard deviation of the price column. Higher values
       indicate greater price variability.
    3. **Spread** (``spread`` column) — the bid-ask spread. Higher
       values indicate wider, less efficient markets.

    Classification rules
    --------------------
    The classification uses data-driven thresholds based on the median
    of each column within the current DataFrame:

    * **High Liquidity** — ``liquidity_score >= 70`` **and**
      ``spread <= spread.median()``. The market has strong depth and
      tight spreads, making it favorable for trading.
    * **Low Liquidity** — ``liquidity_score < 30`` **and**
      ``spread > spread.median()``. The market has weak depth and wide
      spreads, making it costly to trade.
    * **Volatile** — ``rolling_volatility > rolling_volatility.median()``
      and the row is not already classified as High or Low Liquidity.
      The market is experiencing above-average price variability.
    * **Balanced** — all other cases. The market is in a normal state
      with moderate liquidity, spread, and volatility.

    The priority order is: High Liquidity → Low Liquidity → Volatile →
    Balanced. This means a row with high liquidity and high volatility
    will be classified as "High Liquidity" rather than "Volatile",
    because the liquidity signal is considered more fundamental.

    The result is stored in a new column called ``market_regime``
    containing the string values ``"High Liquidity"``, ``"Low Liquidity"``,
    ``"Volatile"``, or ``"Balanced"``.

    Unlike the other pure functions in this module, this function
    **modifies** the DataFrame by adding a new column. A copy of the
    DataFrame is made internally so the caller's original DataFrame is
    not affected.

    Parameters
    ----------
    df : pandas.DataFrame
        The trading data. Must contain ``liquidity_score``,
        ``rolling_volatility``, and ``spread`` columns.

    Returns
    -------
    pandas.DataFrame
        A copy of the DataFrame with an added ``market_regime``
        column.

    Raises
    ------
    ValueError
        If any of the required columns are missing from the DataFrame.
    """
    # Validate that required columns exist
    required_cols = ["liquidity_score", "rolling_volatility", "spread"]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Missing required columns: {missing_cols}. "
            f"Expected columns 'liquidity_score', 'rolling_volatility', "
            f"and 'spread'."
        )

    # Work on a copy to avoid modifying the caller's DataFrame
    df_copy = df.copy()

    liquidity_score = df_copy["liquidity_score"]
    rolling_volatility = df_copy["rolling_volatility"]
    spread = df_copy["spread"]

    # --- Compute data-driven thresholds -------------------------------
    # Use the median of each column as a relative threshold. This makes
    # the classification adaptive to the specific dataset.
    spread_median = spread.median()
    vol_median = rolling_volatility.median()

    # --- Classification rules (in priority order) ---------------------
    # 1. High Liquidity: high liquidity score (>= 70) and tight spread
    #    (at or below the median spread).
    high_liquidity_mask = (liquidity_score >= 70) & (spread <= spread_median)

    # 2. Low Liquidity: low liquidity score (< 30) and wide spread
    #    (above the median spread).
    low_liquidity_mask = (liquidity_score < 30) & (spread > spread_median)

    # 3. Volatile: above-median rolling volatility, and not already
    #    classified as High or Low Liquidity.
    volatile_mask = (rolling_volatility > vol_median) & ~high_liquidity_mask & ~low_liquidity_mask

    # 4. Balanced: all remaining rows (default).
    # Start with everything as Balanced, then override in priority order.
    df_copy["market_regime"] = "Balanced"
    df_copy.loc[volatile_mask, "market_regime"] = "Volatile"
    df_copy.loc[low_liquidity_mask, "market_regime"] = "Low Liquidity"
    df_copy.loc[high_liquidity_mask, "market_regime"] = "High Liquidity"

    return df_copy


def generate_market_summary(
    df: pd.DataFrame,
    price_col: str = "midpoint",
) -> dict:
    """Generate a summary of key market statistics.

    Computes the average (mean), minimum, and maximum of several
    important market microstructure metrics and returns them as a Python
    dictionary.

    The returned dictionary contains the following keys:

    * ``average_price`` — mean of the price column (``price_col``).
    * ``average_spread`` — mean of the ``spread`` column.
    * ``average_total_bid_liquidity`` — mean of ``total_bid_liquidity``.
    * ``average_total_ask_liquidity`` — mean of ``total_ask_liquidity``.
    * ``average_order_book_imbalance`` — mean of ``order_book_imbalance``.
    * ``average_buy_sell_ratio`` — mean of ``buy_sell_ratio``.
    * ``average_liquidity_score`` — mean of ``liquidity_score``.
    * ``min_liquidity_score`` — minimum of ``liquidity_score``.
    * ``max_liquidity_score`` — maximum of ``liquidity_score``.

    Parameters
    ----------
    df : pandas.DataFrame
        The trading data. Should contain the columns listed above.
        Typically this is the output of :func:`calculate_all_metrics`.
    price_col : str, optional
        Name of the column to use as the price series for the
        ``average_price`` statistic, by default ``"midpoint"``.

    Returns
    -------
    dict
        A dictionary mapping metric names to their average, minimum,
        and maximum values.

    Raises
    ------
    ValueError
        If any of the required columns are missing from the DataFrame.
    """
    required_cols = [
        price_col,
        "spread",
        "total_bid_liquidity",
        "total_ask_liquidity",
        "order_book_imbalance",
        "buy_sell_ratio",
        "liquidity_score",
    ]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Missing required columns: {missing_cols}. "
            f"Run calculate_all_metrics(df) first to generate all metric columns."
        )

    summary = {
        f"average_{price_col}": df[price_col].mean(),
        "average_spread": df["spread"].mean(),
        "average_total_bid_liquidity": df["total_bid_liquidity"].mean(),
        "average_total_ask_liquidity": df["total_ask_liquidity"].mean(),
        "average_order_book_imbalance": df["order_book_imbalance"].mean(),
        "average_buy_sell_ratio": df["buy_sell_ratio"].mean(),
        "average_liquidity_score": df["liquidity_score"].mean(),
        "min_liquidity_score": df["liquidity_score"].min(),
        "max_liquidity_score": df["liquidity_score"].max(),
    }

    return summary


def calculate_all_metrics(df: pd.DataFrame, price_col: str = "midpoint") -> pd.DataFrame:
    """Calculate every metric in the correct order and return the result.

    This is a convenience function that sequentially calls all
    column-adding metric functions in the correct dependency order.
    The order matters because some functions depend on columns created
    by earlier functions:

    1. :func:`calculate_total_bid_liquidity` — needs ``bids_notional_*``
    2. :func:`calculate_total_ask_liquidity` — needs ``asks_notional_*``
    3. :func:`calculate_order_book_imbalance` — needs total bid/ask liquidity
    4. :func:`add_volume_imbalance_column` — needs ``buys`` and ``sells``
    5. :func:`calculate_buy_sell_ratio` — needs ``buys`` and ``sells``
    6. :func:`calculate_net_order_flow` — needs ``buys`` and ``sells``
    7. :func:`calculate_liquidity_score` — needs total bid/ask liquidity,
       spread, and order book imbalance
    8. :func:`calculate_market_pressure` — needs ``buys``, ``sells``,
       and ``order_book_imbalance``
    9. :func:`add_returns_column` — needs the price column (``price_col``)
    10. :func:`calculate_rolling_spread` — needs ``spread``
    11. :func:`calculate_rolling_volatility` — needs the price column (``price_col``)
    12. :func:`detect_market_regime` — needs ``liquidity_score``,
        ``rolling_volatility``, and ``spread``

    Parameters
    ----------
    df : pandas.DataFrame
        The raw trading data. Must contain the base columns required by
        each individual function (e.g. ``bids_notional_0`` through
        ``bids_notional_14``, ``asks_notional_0`` through
        ``asks_notional_14``, ``buys``, ``sells``, ``spread``, and a price column
        (by default ``midpoint``).
    price_col : str, optional
        Name of the column to use as the price series, by default
        ``"midpoint"``.

    Returns
    -------
    pandas.DataFrame
        A copy of the DataFrame with all metric columns added.

    Raises
    ------
    ValueError
        If any required base columns are missing (propagated from the
        individual metric functions).
    """
    # Each function returns a new DataFrame copy with an added column.
    # We chain them so that downstream functions can use columns created
    # by upstream ones.
    df = calculate_total_bid_liquidity(df)
    df = calculate_total_ask_liquidity(df)
    df = calculate_order_book_imbalance(df)
    df = add_volume_imbalance_column(df)
    df = calculate_buy_sell_ratio(df)
    df = calculate_net_order_flow(df)
    df = calculate_liquidity_score(df)
    df = calculate_market_pressure(df)
    df = add_returns_column(df, price_col=price_col)
    df = calculate_rolling_spread(df)
    df = calculate_rolling_volatility(df, price_col=price_col)
    df = detect_market_regime(df)

    return df
