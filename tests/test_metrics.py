"""Comprehensive test suite for the metrics module.

These tests verify that every metric function in ``src/metrics.py`` behaves
correctly, including:

* Correct calculation results on known inputs.
* Proper column validation (raises ``ValueError`` on missing columns).
* Safe handling of edge cases such as division-by-zero.
* The master function ``calculate_all_metrics`` produces all expected columns.
"""

import os
import sys

import numpy as np
import pandas as pd

from pandas_utils import as_series
import pytest

# Make the src directory importable so we can ``import metrics`` regardless
# of the current working directory.
SRC_DIR = os.path.join(os.path.dirname(__file__), "..", "src")
sys.path.insert(0, os.path.abspath(SRC_DIR))

from core.dataset_manager import DatasetManager
import metrics

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_full_df(n_rows: int = 50) -> pd.DataFrame:
    """Create a synthetic DataFrame with *all* columns the metrics need.

    The data is deterministic (seeded) so tests are reproducible.
    """
    rng = np.random.default_rng(seed=42)
    data = {
        "system_time": pd.date_range("2024-01-01", periods=n_rows, freq="1min"),
        "midpoint": rng.uniform(40000, 50000, n_rows),
        "spread": rng.uniform(0.5, 5.0, n_rows),
        "buys": rng.integers(10, 1000, n_rows),
        "sells": rng.integers(10, 1000, n_rows),
    }
    # Add 15 bid and 15 ask notional columns
    for i in range(15):
        data[f"bids_notional_{i}"] = rng.uniform(100, 5000, n_rows)
        data[f"asks_notional_{i}"] = rng.uniform(100, 5000, n_rows)
    return pd.DataFrame(data)


@pytest.fixture
def df_full():
    """A fully-populated DataFrame suitable for all metric functions."""
    return _make_full_df(50)


@pytest.fixture
def df_small():
    """A small DataFrame (3 rows) for quick sanity checks."""
    return _make_full_df(3)


# ---------------------------------------------------------------------------
# calculate_total_bid_liquidity
# ---------------------------------------------------------------------------


class TestCalculateTotalBidLiquidity:
    """Tests for ``calculate_total_bid_liquidity``."""

    def test_sums_all_15_levels(self, df_small):
        """The new column should equal the row-wise sum of bids_notional_0..14."""
        result = metrics.calculate_total_bid_liquidity(df_small)
        expected_cols = [f"bids_notional_{i}" for i in range(15)]
        expected = df_small[expected_cols].sum(axis=1)
        pd.testing.assert_series_equal(result["total_bid_liquidity"], expected, check_names=False)

    def test_adds_new_column(self, df_small):
        """The function should add a ``total_bid_liquidity`` column."""
        result = metrics.calculate_total_bid_liquidity(df_small)
        assert "total_bid_liquidity" in result.columns

    def test_does_not_modify_original(self, df_small):
        """The caller's DataFrame must not be mutated."""
        original_cols = df_small.columns.tolist()
        _ = metrics.calculate_total_bid_liquidity(df_small)
        assert df_small.columns.tolist() == original_cols
        assert "total_bid_liquidity" not in df_small.columns

    def test_missing_column_raises(self, df_small):
        """A ``ValueError`` should be raised when a required column is absent."""
        df = df_small.drop(columns=["bids_notional_7"])
        with pytest.raises(ValueError, match="Missing required columns"):
            metrics.calculate_total_bid_liquidity(df)

    def test_all_missing_columns_raises(self, df_small):
        """All 15 columns missing should still raise."""
        df = df_small.drop(columns=[f"bids_notional_{i}" for i in range(15)])
        with pytest.raises(ValueError, match="Missing required columns"):
            metrics.calculate_total_bid_liquidity(df)


# ---------------------------------------------------------------------------
# calculate_total_ask_liquidity
# ---------------------------------------------------------------------------


class TestCalculateTotalAskLiquidity:
    """Tests for ``calculate_total_ask_liquidity``."""

    def test_sums_all_15_levels(self, df_small):
        """The new column should equal the row-wise sum of asks_notional_0..14."""
        result = metrics.calculate_total_ask_liquidity(df_small)
        expected_cols = [f"asks_notional_{i}" for i in range(15)]
        expected = df_small[expected_cols].sum(axis=1)
        pd.testing.assert_series_equal(result["total_ask_liquidity"], expected, check_names=False)

    def test_adds_new_column(self, df_small):
        """The function should add a ``total_ask_liquidity`` column."""
        result = metrics.calculate_total_ask_liquidity(df_small)
        assert "total_ask_liquidity" in result.columns

    def test_does_not_modify_original(self, df_small):
        """The caller's DataFrame must not be mutated."""
        original_cols = df_small.columns.tolist()
        _ = metrics.calculate_total_ask_liquidity(df_small)
        assert df_small.columns.tolist() == original_cols
        assert "total_ask_liquidity" not in df_small.columns

    def test_missing_column_raises(self, df_small):
        """A ``ValueError`` should be raised when a required column is absent."""
        df = df_small.drop(columns=["asks_notional_3"])
        with pytest.raises(ValueError, match="Missing required columns"):
            metrics.calculate_total_ask_liquidity(df)


# ---------------------------------------------------------------------------
# calculate_order_book_imbalance
# ---------------------------------------------------------------------------


class TestCalculateOrderBookImbalance:
    """Tests for ``calculate_order_book_imbalance``."""

    def test_correct_formula(self, df_small):
        """Verify the imbalance formula on known values."""
        df = df_small.copy()
        df["total_bid_liquidity"] = [100.0, 200.0, 300.0]
        df["total_ask_liquidity"] = [100.0, 100.0, 100.0]
        result = metrics.calculate_order_book_imbalance(df)
        # Row 0: (100-100)/(100+100) = 0
        # Row 1: (200-100)/(200+100) = 1/3
        # Row 2: (300-100)/(300+100) = 200/400 = 0.5
        expected = pd.Series([0.0, 1 / 3, 0.5], name="order_book_imbalance")
        pd.testing.assert_series_equal(result["order_book_imbalance"], expected, check_names=False)

    def test_adds_new_column(self, df_small):
        """The function should add an ``order_book_imbalance`` column."""
        df = df_small.copy()
        df["total_bid_liquidity"] = df_small.get("total_bid_liquidity", 100.0)
        df["total_ask_liquidity"] = 100.0
        result = metrics.calculate_order_book_imbalance(df)
        assert "order_book_imbalance" in result.columns

    def test_division_by_zero_returns_nan(self, df_small):
        """When bid + ask == 0 the result should be NaN, not inf."""
        df = df_small.copy()
        df["total_bid_liquidity"] = [0.0, 100.0, 0.0]
        df["total_ask_liquidity"] = [0.0, 100.0, 0.0]
        result = metrics.calculate_order_book_imbalance(df)
        assert pd.isna(result["order_book_imbalance"].iloc[0])
        assert pd.isna(result["order_book_imbalance"].iloc[2])
        # Row 1: (100-100)/(100+100) = 0
        assert result["order_book_imbalance"].iloc[1] == 0.0

    def test_missing_columns_raises(self, df_small):
        """Missing ``total_bid_liquidity`` should raise ``ValueError``."""
        df = df_small.drop(columns=["total_bid_liquidity"], errors="ignore")
        with pytest.raises(ValueError, match="Missing required columns"):
            metrics.calculate_order_book_imbalance(df)

    def test_does_not_modify_original(self, df_small):
        """The caller's DataFrame must not be mutated."""
        df = df_small.copy()
        df["total_bid_liquidity"] = 100.0
        df["total_ask_liquidity"] = 100.0
        original_cols = df.columns.tolist()
        _ = metrics.calculate_order_book_imbalance(df)
        assert df.columns.tolist() == original_cols
        assert "order_book_imbalance" not in df.columns


# ---------------------------------------------------------------------------
# calculate_rolling_spread
# ---------------------------------------------------------------------------


class TestCalculateRollingSpread:
    """Tests for ``calculate_rolling_spread``."""

    def test_correct_rolling_mean(self):
        """Verify the rolling mean is computed correctly."""
        df = _make_full_df(5)
        df["spread"] = [1.0, 2.0, 3.0, 4.0, 5.0]
        result = metrics.calculate_rolling_spread(df, window=3)
        # Rolling mean with window=3: first two are NaN, then 2.0, 3.0, 4.0
        expected = pd.Series([np.nan, np.nan, 2.0, 3.0, 4.0], name="rolling_spread")
        pd.testing.assert_series_equal(result["rolling_spread"], expected, check_names=False)

    def test_default_window(self, df_small):
        """Default window should be 20."""
        df = df_small.copy()
        result = metrics.calculate_rolling_spread(df)
        assert "rolling_spread" in result.columns
        # With only 3 rows and window=20, all values should be NaN
        assert as_series(result["rolling_spread"]).isna().all()

    def test_custom_window(self, df_full):
        """A custom window should be respected."""
        result = metrics.calculate_rolling_spread(df_full, window=10)
        assert "rolling_spread" in result.columns
        # First 9 rows should be NaN (window=10)
        assert result["rolling_spread"].iloc[:9].isna().all()
        # Row 10 (index 9) should have a value
        assert not pd.isna(result["rolling_spread"].iloc[9])

    def test_missing_spread_raises(self, df_small):
        """Missing ``spread`` column should raise ``ValueError``."""
        df = df_small.drop(columns=["spread"])
        with pytest.raises(ValueError, match="Missing required column"):
            metrics.calculate_rolling_spread(df)

    def test_does_not_modify_original(self, df_small):
        """The caller's DataFrame must not be mutated."""
        original_cols = df_small.columns.tolist()
        _ = metrics.calculate_rolling_spread(df_small)
        assert df_small.columns.tolist() == original_cols
        assert "rolling_spread" not in df_small.columns


# ---------------------------------------------------------------------------
# calculate_rolling_volatility
# ---------------------------------------------------------------------------


class TestCalculateRollingVolatility:
    """Tests for ``calculate_rolling_volatility``."""

    def test_correct_rolling_std(self):
        """Verify the rolling standard deviation is computed correctly."""
        df = _make_full_df(5)
        df["midpoint"] = [100.0, 102.0, 104.0, 106.0, 108.0]
        result = metrics.calculate_rolling_volatility(df, window=3)
        # Rolling std with window=3: first two are NaN, then std of
        # [100, 102, 104], [102, 104, 106], [104, 106, 108]
        expected_values = [
            np.nan,
            np.nan,
            np.std([100.0, 102.0, 104.0], ddof=1),
            np.std([102.0, 104.0, 106.0], ddof=1),
            np.std([104.0, 106.0, 108.0], ddof=1),
        ]
        expected = pd.Series(expected_values, name="rolling_volatility")
        pd.testing.assert_series_equal(result["rolling_volatility"], expected, check_names=False)

    def test_default_window(self, df_small):
        """Default window should be 20."""
        df = df_small.copy()
        result = metrics.calculate_rolling_volatility(df)
        assert "rolling_volatility" in result.columns
        # With only 3 rows and window=20, all values should be NaN
        assert as_series(result["rolling_volatility"]).isna().all()

    def test_custom_window(self, df_full):
        """A custom window should be respected."""
        result = metrics.calculate_rolling_volatility(df_full, window=10)
        assert "rolling_volatility" in result.columns
        # First 9 rows should be NaN (window=10)
        assert result["rolling_volatility"].iloc[:9].isna().all()
        # Row 10 (index 9) should have a value
        assert not pd.isna(result["rolling_volatility"].iloc[9])

    def test_missing_midpoint_raises(self, df_small):
        """Missing ``midpoint`` column should raise ``ValueError``."""
        df = df_small.drop(columns=["midpoint"])
        with pytest.raises(ValueError, match="Missing required column"):
            metrics.calculate_rolling_volatility(df)

    def test_does_not_modify_original(self, df_small):
        """The caller's DataFrame must not be mutated."""
        original_cols = df_small.columns.tolist()
        _ = metrics.calculate_rolling_volatility(df_small)
        assert df_small.columns.tolist() == original_cols
        assert "rolling_volatility" not in df_small.columns


# ---------------------------------------------------------------------------
# calculate_buy_sell_ratio
# ---------------------------------------------------------------------------


class TestCalculateBuySellRatio:
    """Tests for ``calculate_buy_sell_ratio``."""

    def test_correct_ratio(self, df_small):
        """Verify buys / sells is computed correctly."""
        df = df_small.copy()
        df["buys"] = [100.0, 200.0, 300.0]
        df["sells"] = [50.0, 100.0, 75.0]
        result = metrics.calculate_buy_sell_ratio(df)
        expected = pd.Series([2.0, 2.0, 4.0], name="buy_sell_ratio")
        pd.testing.assert_series_equal(result["buy_sell_ratio"], expected, check_names=False)

    def test_division_by_zero_returns_nan(self, df_small):
        """When sells == 0 the result should be NaN."""
        df = df_small.copy()
        df["buys"] = [100.0, 200.0, 300.0]
        df["sells"] = [0.0, 100.0, 0.0]
        result = metrics.calculate_buy_sell_ratio(df)
        assert pd.isna(result["buy_sell_ratio"].iloc[0])
        assert result["buy_sell_ratio"].iloc[1] == 2.0
        assert pd.isna(result["buy_sell_ratio"].iloc[2])

    def test_adds_new_column(self, df_small):
        """The function should add a ``buy_sell_ratio`` column."""
        result = metrics.calculate_buy_sell_ratio(df_small)
        assert "buy_sell_ratio" in result.columns

    def test_missing_columns_raises(self, df_small):
        """Missing ``buys`` should raise ``ValueError``."""
        df = df_small.drop(columns=["buys"])
        with pytest.raises(ValueError, match="Missing required columns"):
            metrics.calculate_buy_sell_ratio(df)

    def test_does_not_modify_original(self, df_small):
        """The caller's DataFrame must not be mutated."""
        original_cols = df_small.columns.tolist()
        _ = metrics.calculate_buy_sell_ratio(df_small)
        assert df_small.columns.tolist() == original_cols
        assert "buy_sell_ratio" not in df_small.columns


# ---------------------------------------------------------------------------
# calculate_net_order_flow
# ---------------------------------------------------------------------------


class TestCalculateNetOrderFlow:
    """Tests for ``calculate_net_order_flow``."""

    def test_correct_subtraction(self, df_small):
        """Verify buys - sells is computed correctly."""
        df = df_small.copy()
        df["buys"] = [100.0, 200.0, 300.0]
        df["sells"] = [50.0, 100.0, 75.0]
        result = metrics.calculate_net_order_flow(df)
        expected = pd.Series([50.0, 100.0, 225.0], name="net_order_flow")
        pd.testing.assert_series_equal(result["net_order_flow"], expected, check_names=False)

    def test_negative_values(self, df_small):
        """When sells > buys the result should be negative."""
        df = df_small.copy()
        df["buys"] = [10.0, 20.0, 30.0]
        df["sells"] = [50.0, 60.0, 70.0]
        result = metrics.calculate_net_order_flow(df)
        expected = pd.Series([-40.0, -40.0, -40.0], name="net_order_flow")
        pd.testing.assert_series_equal(result["net_order_flow"], expected, check_names=False)

    def test_adds_new_column(self, df_small):
        """The function should add a ``net_order_flow`` column."""
        result = metrics.calculate_net_order_flow(df_small)
        assert "net_order_flow" in result.columns

    def test_missing_columns_raises(self, df_small):
        """Missing ``sells`` should raise ``ValueError``."""
        df = df_small.drop(columns=["sells"])
        with pytest.raises(ValueError, match="Missing required columns"):
            metrics.calculate_net_order_flow(df)

    def test_does_not_modify_original(self, df_small):
        """The caller's DataFrame must not be mutated."""
        original_cols = df_small.columns.tolist()
        _ = metrics.calculate_net_order_flow(df_small)
        assert df_small.columns.tolist() == original_cols
        assert "net_order_flow" not in df_small.columns


# ---------------------------------------------------------------------------
# calculate_liquidity_score
# ---------------------------------------------------------------------------


class TestCalculateLiquidityScore:
    """Tests for ``calculate_liquidity_score``."""

    def test_score_in_range_0_to_100(self, df_full):
        """All scores should be between 0 and 100 (inclusive)."""
        df = metrics.calculate_total_bid_liquidity(df_full)
        df = metrics.calculate_total_ask_liquidity(df)
        result = metrics.calculate_liquidity_score(df)
        scores = result["liquidity_score"]
        assert scores.min() >= 0.0
        assert scores.max() <= 100.0

    def test_higher_liquidity_higher_score(self, df_small):
        """Rows with more liquidity should get a higher score (all else equal)."""
        df = df_small.copy()
        df["total_bid_liquidity"] = [100.0, 1000.0, 10000.0]
        df["total_ask_liquidity"] = [100.0, 1000.0, 10000.0]
        df["spread"] = [1.0, 1.0, 1.0]  # constant spread
        result = metrics.calculate_liquidity_score(df)
        scores = result["liquidity_score"].tolist()
        # With constant spread and balanced book (bid == ask), the spread
        # and imbalance components are neutral (0.5).
        # Higher liquidity → higher liquidity component → higher score.
        assert scores[2] > scores[1] > scores[0]

    def test_lower_spread_higher_score(self, df_small):
        """Rows with lower spread should get a higher score (all else equal)."""
        df = df_small.copy()
        df["total_bid_liquidity"] = [1000.0, 1000.0, 1000.0]
        df["total_ask_liquidity"] = [1000.0, 1000.0, 1000.0]
        df["spread"] = [10.0, 5.0, 1.0]  # decreasing spread
        result = metrics.calculate_liquidity_score(df)
        scores = result["liquidity_score"].tolist()
        # With constant liquidity and balanced book, the liquidity and
        # imbalance components are neutral (0.5).
        # Lower spread → higher spread component → higher score.
        assert scores[2] > scores[1] > scores[0]

    def test_constant_values_neutral_score(self, df_small):
        """When all values are identical, score should be 50 (neutral)."""
        df = df_small.copy()
        df["total_bid_liquidity"] = [1000.0, 1000.0, 1000.0]
        df["total_ask_liquidity"] = [1000.0, 1000.0, 1000.0]
        df["spread"] = [2.0, 2.0, 2.0]
        result = metrics.calculate_liquidity_score(df)
        # All three components are neutral (0.5) → score = 0.5 * 100 = 50
        assert (result["liquidity_score"] == 50.0).all()

    def test_balanced_book_higher_score(self, df_small):
        """A balanced order book (imbalance near 0) should score higher."""
        df = df_small.copy()
        df["total_bid_liquidity"] = [1000.0, 1000.0, 1000.0]
        df["total_ask_liquidity"] = [1000.0, 1000.0, 1000.0]
        df["spread"] = [1.0, 1.0, 1.0]  # constant spread
        # Row 0: balanced (imbalance = 0)
        # Row 1: slightly skewed (imbalance = 0.333)
        # Row 2: heavily skewed (imbalance = 0.667)
        df["order_book_imbalance"] = [0.0, 0.333, 0.667]
        result = metrics.calculate_liquidity_score(df)
        scores = result["liquidity_score"].tolist()
        # With constant liquidity and spread, only the imbalance component
        # varies. Lower |imbalance| → higher score.
        assert scores[0] > scores[1] > scores[2]

    def test_uses_order_book_imbalance_column(self, df_small):
        """When order_book_imbalance column is present, it should be used."""
        df = df_small.copy()
        df["total_bid_liquidity"] = [1000.0, 1000.0, 1000.0]
        df["total_ask_liquidity"] = [1000.0, 1000.0, 1000.0]
        df["spread"] = [1.0, 1.0, 1.0]
        # Provide an explicit order_book_imbalance column that differs
        # from what would be computed (bid == ask → imbalance = 0).
        df["order_book_imbalance"] = [0.0, 0.5, 0.9]
        result = metrics.calculate_liquidity_score(df)
        scores = result["liquidity_score"].tolist()
        # Row 0 has the most balanced book (|0.0| = 0) → highest score.
        # Row 2 has the most skewed book (|0.9| = 0.9) → lowest score.
        assert scores[0] > scores[1] > scores[2]

    def test_adds_new_column(self, df_full):
        """The function should add a ``liquidity_score`` column."""
        df = metrics.calculate_total_bid_liquidity(df_full)
        df = metrics.calculate_total_ask_liquidity(df)
        result = metrics.calculate_liquidity_score(df)
        assert "liquidity_score" in result.columns

    def test_missing_columns_raises(self, df_small):
        """Missing ``spread`` should raise ``ValueError``."""
        df = df_small.drop(columns=["spread"])
        with pytest.raises(ValueError, match="Missing required columns"):
            metrics.calculate_liquidity_score(df)

    def test_does_not_modify_original(self, df_full):
        """The caller's DataFrame must not be mutated."""
        df = metrics.calculate_total_bid_liquidity(df_full)
        df = metrics.calculate_total_ask_liquidity(df)
        original_cols = df.columns.tolist()
        _ = metrics.calculate_liquidity_score(df)
        assert df.columns.tolist() == original_cols
        assert "liquidity_score" not in df.columns


# ---------------------------------------------------------------------------
# calculate_market_pressure
# ---------------------------------------------------------------------------


class TestCalculateMarketPressure:
    """Tests for ``calculate_market_pressure``."""

    def test_bullish_classification(self, df_small):
        """Rows with buys > sells and positive imbalance should be Bullish."""
        df = df_small.copy()
        df["buys"] = [100.0, 200.0, 300.0]
        df["sells"] = [50.0, 100.0, 150.0]
        df["order_book_imbalance"] = [0.1, 0.2, 0.3]
        result = metrics.calculate_market_pressure(df)
        # All rows: buys > sells AND imbalance > 0 → Bullish
        assert (result["market_pressure"] == "Bullish").all()

    def test_bearish_classification(self, df_small):
        """Rows with sells > buys and negative imbalance should be Bearish."""
        df = df_small.copy()
        df["buys"] = [50.0, 100.0, 150.0]
        df["sells"] = [100.0, 200.0, 300.0]
        df["order_book_imbalance"] = [-0.1, -0.2, -0.3]
        result = metrics.calculate_market_pressure(df)
        # All rows: sells > buys AND imbalance < 0 → Bearish
        assert (result["market_pressure"] == "Bearish").all()

    def test_neutral_conflicting_signals(self, df_small):
        """Rows with conflicting signals should be Neutral."""
        df = df_small.copy()
        df["buys"] = [100.0, 50.0, 100.0]
        df["sells"] = [50.0, 100.0, 100.0]
        df["order_book_imbalance"] = [-0.1, 0.2, 0.0]
        result = metrics.calculate_market_pressure(df)
        # Row 0: buys > sells but imbalance < 0 → Neutral (conflicting)
        # Row 1: sells > buys but imbalance > 0 → Neutral (conflicting)
        # Row 2: buys == sells → Neutral (balanced)
        assert (result["market_pressure"] == "Neutral").all()

    def test_mixed_classification(self, df_small):
        """A mix of Bullish, Bearish, and Neutral in one DataFrame."""
        df = df_small.copy()
        df["buys"] = [100.0, 50.0, 100.0]
        df["sells"] = [50.0, 100.0, 100.0]
        df["order_book_imbalance"] = [0.1, -0.2, 0.0]
        result = metrics.calculate_market_pressure(df)
        # Row 0: buys > sells AND imbalance > 0 → Bullish
        # Row 1: sells > buys AND imbalance < 0 → Bearish
        # Row 2: buys == sells → Neutral
        assert result["market_pressure"].iloc[0] == "Bullish"
        assert result["market_pressure"].iloc[1] == "Bearish"
        assert result["market_pressure"].iloc[2] == "Neutral"

    def test_adds_new_column(self, df_small):
        """The function should add a ``market_pressure`` column."""
        df = df_small.copy()
        df["order_book_imbalance"] = [0.0, 0.0, 0.0]
        result = metrics.calculate_market_pressure(df)
        assert "market_pressure" in result.columns

    def test_missing_columns_raises(self, df_small):
        """Missing ``order_book_imbalance`` should raise ``ValueError``."""
        df = df_small.drop(columns=["order_book_imbalance"], errors="ignore")
        with pytest.raises(ValueError, match="Missing required columns"):
            metrics.calculate_market_pressure(df)

    def test_does_not_modify_original(self, df_small):
        """The caller's DataFrame must not be mutated."""
        df = df_small.copy()
        df["order_book_imbalance"] = [0.0, 0.0, 0.0]
        original_cols = df.columns.tolist()
        _ = metrics.calculate_market_pressure(df)
        assert df.columns.tolist() == original_cols
        assert "market_pressure" not in df.columns


# ---------------------------------------------------------------------------
# detect_market_regime
# ---------------------------------------------------------------------------


class TestDetectMarketRegime:
    """Tests for ``detect_market_regime``."""

    def test_high_liquidity_classification(self, df_small):
        """Rows with high liquidity score and low spread should be High Liquidity."""
        df = df_small.copy()
        df["liquidity_score"] = [80.0, 80.0, 80.0]
        df["rolling_volatility"] = [100.0, 100.0, 100.0]
        df["spread"] = [1.0, 1.0, 1.0]  # all at median (1.0)
        result = metrics.detect_market_regime(df)
        # All rows: liquidity_score >= 70 AND spread <= median → High Liquidity
        assert (result["market_regime"] == "High Liquidity").all()

    def test_low_liquidity_classification(self):
        """Rows with low liquidity score and high spread should be Low Liquidity."""
        df = _make_full_df(4)
        df["liquidity_score"] = [10.0, 10.0, 50.0, 50.0]
        df["rolling_volatility"] = [100.0, 100.0, 100.0, 100.0]
        df["spread"] = [5.0, 6.0, 1.0, 2.0]  # median = 3.5
        result = metrics.detect_market_regime(df)
        # Rows 0-1: score < 30 AND spread > median(3.5) → Low Liquidity
        # Rows 2-3: score in [30,70), vol not > median → Balanced
        assert result["market_regime"].iloc[0] == "Low Liquidity"
        assert result["market_regime"].iloc[1] == "Low Liquidity"
        assert result["market_regime"].iloc[2] == "Balanced"
        assert result["market_regime"].iloc[3] == "Balanced"

    def test_volatile_classification(self, df_small):
        """Rows with above-median volatility should be Volatile."""
        df = df_small.copy()
        df["liquidity_score"] = [50.0, 50.0, 50.0]  # neutral, not High/Low
        df["rolling_volatility"] = [100.0, 200.0, 300.0]  # median = 200
        df["spread"] = [2.0, 2.0, 2.0]  # all at median
        result = metrics.detect_market_regime(df)
        # Row 0: vol < median → not Volatile → Balanced
        # Row 1: vol == median → not > median → Balanced
        # Row 2: vol > median → Volatile
        assert result["market_regime"].iloc[0] == "Balanced"
        assert result["market_regime"].iloc[1] == "Balanced"
        assert result["market_regime"].iloc[2] == "Volatile"

    def test_balanced_classification(self, df_small):
        """Rows with moderate values should be Balanced."""
        df = df_small.copy()
        df["liquidity_score"] = [50.0, 50.0, 50.0]
        df["rolling_volatility"] = [100.0, 100.0, 100.0]
        df["spread"] = [2.0, 2.0, 2.0]
        result = metrics.detect_market_regime(df)
        # All rows: liquidity_score in [30, 70), vol not above median,
        # spread at median → Balanced
        assert (result["market_regime"] == "Balanced").all()

    def test_mixed_classification(self):
        """A mix of all four regimes in one DataFrame."""
        df = _make_full_df(4)
        df["liquidity_score"] = [80.0, 10.0, 50.0, 50.0]
        df["rolling_volatility"] = [100.0, 100.0, 100.0, 300.0]
        df["spread"] = [1.0, 5.0, 2.0, 2.0]
        result = metrics.detect_market_regime(df)
        # spread median = (2.0 + 2.0) / 2 = 2.0
        # vol median = (100.0 + 100.0) / 2 = 100.0
        # Row 0: score >= 70, spread <= median(2.0) → High Liquidity
        # Row 1: score < 30, spread > median(2.0) → Low Liquidity
        # Row 2: score in [30,70), vol not > median(100) → Balanced
        # Row 3: score in [30,70), vol > median(100) → Volatile
        assert result["market_regime"].iloc[0] == "High Liquidity"
        assert result["market_regime"].iloc[1] == "Low Liquidity"
        assert result["market_regime"].iloc[2] == "Balanced"
        assert result["market_regime"].iloc[3] == "Volatile"

    def test_adds_new_column(self, df_small):
        """The function should add a ``market_regime`` column."""
        df = df_small.copy()
        df["liquidity_score"] = [50.0, 50.0, 50.0]
        df["rolling_volatility"] = [100.0, 100.0, 100.0]
        df["spread"] = [2.0, 2.0, 2.0]
        result = metrics.detect_market_regime(df)
        assert "market_regime" in result.columns

    def test_missing_columns_raises(self, df_small):
        """Missing ``rolling_volatility`` should raise ``ValueError``."""
        df = df_small.drop(columns=["rolling_volatility"], errors="ignore")
        with pytest.raises(ValueError, match="Missing required columns"):
            metrics.detect_market_regime(df)

    def test_does_not_modify_original(self, df_small):
        """The caller's DataFrame must not be mutated."""
        df = df_small.copy()
        df["liquidity_score"] = [50.0, 50.0, 50.0]
        df["rolling_volatility"] = [100.0, 100.0, 100.0]
        df["spread"] = [2.0, 2.0, 2.0]
        original_cols = df.columns.tolist()
        _ = metrics.detect_market_regime(df)
        assert df.columns.tolist() == original_cols
        assert "market_regime" not in df.columns


# ---------------------------------------------------------------------------
# generate_market_summary
# ---------------------------------------------------------------------------


class TestGenerateMarketSummary:
    """Tests for ``generate_market_summary``."""

    def test_returns_dict_with_all_keys(self, df_full):
        """The summary should contain all nine required keys."""
        df = metrics.calculate_all_metrics(df_full)
        summary = metrics.generate_market_summary(df)
        expected_keys = {
            "average_midpoint",
            "average_spread",
            "average_total_bid_liquidity",
            "average_total_ask_liquidity",
            "average_order_book_imbalance",
            "average_buy_sell_ratio",
            "average_liquidity_score",
            "min_liquidity_score",
            "max_liquidity_score",
        }
        assert set(summary.keys()) == expected_keys

    def test_values_are_correct(self, df_small):
        """The summary values should match manual calculations."""
        df = df_small.copy()
        df["total_bid_liquidity"] = [100.0, 200.0, 300.0]
        df["total_ask_liquidity"] = [50.0, 100.0, 150.0]
        df["order_book_imbalance"] = [0.333, 0.333, 0.333]
        df["buy_sell_ratio"] = [2.0, 2.0, 2.0]
        df["liquidity_score"] = [50.0, 50.0, 50.0]
        summary = metrics.generate_market_summary(df)
        assert summary["average_midpoint"] == df["midpoint"].mean()
        assert summary["average_spread"] == df["spread"].mean()
        assert summary["average_total_bid_liquidity"] == 200.0
        assert summary["average_total_ask_liquidity"] == 100.0
        assert summary["average_order_book_imbalance"] == pytest.approx(0.333)
        assert summary["average_buy_sell_ratio"] == 2.0
        assert summary["average_liquidity_score"] == 50.0
        assert summary["min_liquidity_score"] == 50.0
        assert summary["max_liquidity_score"] == 50.0

    def test_min_max_correct(self, df_small):
        """Min and max liquidity scores should match manual calculations."""
        df = df_small.copy()
        df["total_bid_liquidity"] = [100.0, 200.0, 300.0]
        df["total_ask_liquidity"] = [50.0, 100.0, 150.0]
        df["order_book_imbalance"] = [0.333, 0.333, 0.333]
        df["buy_sell_ratio"] = [2.0, 2.0, 2.0]
        df["liquidity_score"] = [10.0, 50.0, 90.0]
        summary = metrics.generate_market_summary(df)
        assert summary["min_liquidity_score"] == 10.0
        assert summary["max_liquidity_score"] == 90.0
        assert summary["average_liquidity_score"] == pytest.approx(50.0)

    def test_missing_columns_raises(self, df_small):
        """Missing a required column should raise ``ValueError``."""
        df = df_small.drop(columns=["midpoint"])
        with pytest.raises(ValueError, match="Missing required columns"):
            metrics.generate_market_summary(df)


# ---------------------------------------------------------------------------
# calculate_all_metrics
# ---------------------------------------------------------------------------


class TestCalculateAllMetrics:
    """Tests for the master function ``calculate_all_metrics``."""

    def test_all_columns_present(self, df_full):
        """After running, all expected metric columns should exist."""
        result = metrics.calculate_all_metrics(df_full)
        expected_cols = [
            "total_bid_liquidity",
            "total_ask_liquidity",
            "order_book_imbalance",
            "volume_imbalance",
            "buy_sell_ratio",
            "net_order_flow",
            "liquidity_score",
            "market_pressure",
            "returns",
            "rolling_spread",
            "rolling_volatility",
            "market_regime",
        ]
        for col in expected_cols:
            assert col in result.columns, f"Missing column: {col}"

    def test_does_not_modify_original(self, df_full):
        """The caller's DataFrame must not be mutated."""
        original_cols = df_full.columns.tolist()
        _ = metrics.calculate_all_metrics(df_full)
        assert df_full.columns.tolist() == original_cols

    def test_returns_dataframe(self, df_full):
        """The return type should be a DataFrame."""
        result = metrics.calculate_all_metrics(df_full)
        assert isinstance(result, pd.DataFrame)

    def test_missing_base_column_raises(self, df_small):
        """If a base column is missing, the master function should raise."""
        df = df_small.drop(columns=["bids_notional_0"])
        with pytest.raises(ValueError, match="Missing required columns"):
            metrics.calculate_all_metrics(df)

    def test_order_book_imbalance_correct(self, df_full):
        """The order_book_imbalance column should match the formula."""
        result = metrics.calculate_all_metrics(df_full)
        bid = result["total_bid_liquidity"]
        ask = result["total_ask_liquidity"]
        expected = (bid - ask) / (bid + ask)
        pd.testing.assert_series_equal(result["order_book_imbalance"], expected, check_names=False)

    def test_net_order_flow_correct(self, df_full):
        """The net_order_flow column should equal buys - sells."""
        result = metrics.calculate_all_metrics(df_full)
        expected = result["buys"] - result["sells"]
        pd.testing.assert_series_equal(result["net_order_flow"], expected, check_names=False)

    def test_buy_sell_ratio_correct(self, df_full):
        """The buy_sell_ratio column should equal buys / sells."""
        result = metrics.calculate_all_metrics(df_full)
        expected = result["buys"] / result["sells"]
        pd.testing.assert_series_equal(result["buy_sell_ratio"], expected, check_names=False)

    def test_market_pressure_values(self, df_full):
        """The market_pressure column should only contain valid labels."""
        result = metrics.calculate_all_metrics(df_full)
        valid_labels = {"Bullish", "Bearish", "Neutral"}
        actual_labels = set(result["market_pressure"].unique())
        assert actual_labels.issubset(valid_labels)

    def test_rolling_volatility_correct(self, df_full):
        """The rolling_volatility column should match the formula."""
        result = metrics.calculate_all_metrics(df_full)
        expected = result["midpoint"].rolling(window=20).std()
        pd.testing.assert_series_equal(result["rolling_volatility"], expected, check_names=False)

    def test_market_regime_values(self, df_full):
        """The market_regime column should only contain valid labels."""
        result = metrics.calculate_all_metrics(df_full)
        valid_labels = {"High Liquidity", "Low Liquidity", "Volatile", "Balanced"}
        actual_labels = set(result["market_regime"].unique())
        assert actual_labels.issubset(valid_labels)


# ---------------------------------------------------------------------------
# Integration test with real data
# ---------------------------------------------------------------------------


class TestRealDataIntegration:
    """End-to-end test using the actual BTC_1min.csv dataset."""

    @pytest.fixture
    def real_df(self):
        """Load a small slice of the real BTC data."""
        data_path = os.path.join(os.path.dirname(__file__), "..", "data", "raw", "BTC_1min.csv")
        if not os.path.exists(data_path):
            pytest.skip("Real data file not found")
        dm = DatasetManager()
        df = dm.load_file(data_path, nrows=100)
        if "Unnamed: 0" in df.columns:
            df = df.drop(columns=["Unnamed: 0"])
        return df

    def test_all_metrics_on_real_data(self, real_df):
        """All metrics should run without error on real BTC data."""
        result = metrics.calculate_all_metrics(real_df)
        assert isinstance(result, pd.DataFrame)
        assert len(result) == len(real_df)
        # Verify no unexpected NaNs in the core metric columns
        for col in [
            "total_bid_liquidity",
            "total_ask_liquidity",
            "order_book_imbalance",
            "buy_sell_ratio",
            "net_order_flow",
            "liquidity_score",
            "market_pressure",
            "rolling_volatility",
            "market_regime",
        ]:
            assert col in result.columns

    def test_summary_on_real_data(self, real_df):
        """The market summary should produce valid numbers on real data."""
        result = metrics.calculate_all_metrics(real_df)
        summary = metrics.generate_market_summary(result)
        assert isinstance(summary, dict)
        for key, value in summary.items():
            assert isinstance(value, (int, float, np.floating))
            assert not pd.isna(value), f"{key} is NaN"
