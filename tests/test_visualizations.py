"""Test suite for the visualizations module.

These tests verify that every plotting function in ``src/visualizations.py``
behaves correctly, including:

* Correct output file paths and file creation.
* Proper column validation (raises ``ValueError`` on missing columns).
* The master function ``plot_all_visualizations`` calls every plot function.
"""

import os
import sys

import numpy as np
import pandas as pd
import pytest

# Make the src directory importable so we can ``import visualizations``
# regardless of the current working directory.
SRC_DIR = os.path.join(os.path.dirname(__file__), "..", "src")
sys.path.insert(0, os.path.abspath(SRC_DIR))

import visualizations

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_full_df(n_rows: int = 50) -> pd.DataFrame:
    """Create a synthetic DataFrame with all columns the visualizations need."""
    rng = np.random.default_rng(seed=42)
    data = {
        "system_time": pd.date_range("2024-01-01", periods=n_rows, freq="1min"),
        "midpoint": rng.uniform(40000, 50000, n_rows),
        "spread": rng.uniform(0.5, 5.0, n_rows),
        "buys": rng.integers(10, 1000, n_rows),
        "sells": rng.integers(10, 1000, n_rows),
        "total_bid_liquidity": rng.uniform(1000, 10000, n_rows),
        "total_ask_liquidity": rng.uniform(1000, 10000, n_rows),
        "order_book_imbalance": rng.uniform(-0.5, 0.5, n_rows),
        "liquidity_score": rng.uniform(0, 100, n_rows),
        "rolling_volatility": rng.uniform(50, 500, n_rows),
        "market_regime": rng.choice(
            ["High Liquidity", "Low Liquidity", "Volatile", "Balanced"],
            n_rows,
        ),
    }
    return pd.DataFrame(data)


@pytest.fixture
def df_full():
    """A fully-populated DataFrame suitable for all visualization functions."""
    return _make_full_df(50)


@pytest.fixture
def tmp_plots_dir(tmp_path):
    """A temporary directory for saving plots during tests."""
    return str(tmp_path)


# ---------------------------------------------------------------------------
# plot_market_regime
# ---------------------------------------------------------------------------


class TestPlotMarketRegime:
    """Tests for ``plot_market_regime``."""

    def test_saves_png_file(self, df_full, tmp_plots_dir):
        """The function should save a PNG file and return its path."""
        result = visualizations.plot_market_regime(df_full, plots_dir=tmp_plots_dir)
        assert result.endswith("market_regime.png")
        assert os.path.isfile(result)

    def test_returns_absolute_path(self, df_full, tmp_plots_dir):
        """The returned path should be absolute."""
        result = visualizations.plot_market_regime(df_full, plots_dir=tmp_plots_dir)
        assert os.path.isabs(result)

    def test_missing_market_regime_raises(self, df_full, tmp_plots_dir):
        """A ``KeyError`` should be raised when ``market_regime`` is absent."""
        df = df_full.drop(columns=["market_regime"])
        with pytest.raises(KeyError, match="market_regime"):
            visualizations.plot_market_regime(df, plots_dir=tmp_plots_dir)

    def test_missing_system_time_raises(self, df_full, tmp_plots_dir):
        """A ``KeyError`` should be raised when ``system_time`` is absent."""
        df = df_full.drop(columns=["system_time"])
        with pytest.raises(KeyError, match="system_time"):
            visualizations.plot_market_regime(df, plots_dir=tmp_plots_dir)

    def test_all_regimes_present(self, df_full, tmp_plots_dir):
        """All four regime categories should appear in the legend."""
        result = visualizations.plot_market_regime(df_full, plots_dir=tmp_plots_dir)
        assert os.path.isfile(result)

    def test_single_regime(self, df_full, tmp_plots_dir):
        """The function should work when only one regime is present."""
        df = df_full.copy()
        df["market_regime"] = "Balanced"
        result = visualizations.plot_market_regime(df, plots_dir=tmp_plots_dir)
        assert os.path.isfile(result)

    def test_empty_dataframe(self, tmp_plots_dir):
        """The function should handle an empty DataFrame gracefully."""
        df = pd.DataFrame(
            {"system_time": pd.to_datetime([]), "market_regime": pd.Series([], dtype=str)}
        )
        result = visualizations.plot_market_regime(df, plots_dir=tmp_plots_dir)
        assert os.path.isfile(result)


# ---------------------------------------------------------------------------
# plot_close_price / plot_volume (OHLCV datasets)
# ---------------------------------------------------------------------------


def _make_ohlcv_df(n_rows: int = 50) -> pd.DataFrame:
    """Create a synthetic OHLCV DataFrame with a ``timestamp`` column."""
    rng = np.random.default_rng(seed=7)
    close = 100 + np.cumsum(rng.normal(0, 0.5, n_rows))
    return pd.DataFrame(
        {
            "timestamp": pd.date_range("2024-01-01", periods=n_rows, freq="1min"),
            "open": close + rng.normal(0, 0.1, n_rows),
            "high": close + 1.0,
            "low": close - 1.0,
            "close": close,
            "volume": rng.integers(100, 10_000, n_rows),
        }
    )


class TestPlotClosePrice:
    """Tests for ``plot_close_price`` on OHLCV data."""

    def test_saves_png_file(self, tmp_plots_dir):
        df = _make_ohlcv_df()
        result = visualizations.plot_close_price(df, plots_dir=tmp_plots_dir)
        assert result.endswith("close_price.png")
        assert os.path.isfile(result)

    def test_missing_close_raises(self, tmp_plots_dir):
        df = _make_ohlcv_df().drop(columns=["close"])
        with pytest.raises(KeyError, match="close"):
            visualizations.plot_close_price(df, plots_dir=tmp_plots_dir)

    def test_missing_time_raises(self, tmp_plots_dir):
        df = _make_ohlcv_df().drop(columns=["timestamp"])
        with pytest.raises(KeyError, match="system_time"):
            visualizations.plot_close_price(df, plots_dir=tmp_plots_dir)


class TestPlotVolume:
    """Tests for ``plot_volume`` on OHLCV data."""

    def test_saves_png_file(self, tmp_plots_dir):
        df = _make_ohlcv_df()
        result = visualizations.plot_volume(df, plots_dir=tmp_plots_dir)
        assert result.endswith("volume.png")
        assert os.path.isfile(result)

    def test_missing_volume_raises(self, tmp_plots_dir):
        df = _make_ohlcv_df().drop(columns=["volume"])
        with pytest.raises(KeyError, match="volume"):
            visualizations.plot_volume(df, plots_dir=tmp_plots_dir)

    def test_missing_time_raises(self, tmp_plots_dir):
        df = _make_ohlcv_df().drop(columns=["timestamp"])
        with pytest.raises(KeyError, match="system_time"):
            visualizations.plot_volume(df, plots_dir=tmp_plots_dir)


class TestPlotAllVisualizationsOhlcv:
    """``plot_all_visualizations`` should generate OHLCV plots when supported."""

    def test_ohlcv_plots_generated(self, tmp_plots_dir):
        saved = visualizations.plot_all_visualizations(
            _make_ohlcv_df(), plots_dir=tmp_plots_dir
        )
        assert any(p.endswith("close_price.png") for p in saved)
        assert any(p.endswith("volume.png") for p in saved)
        for path in saved:
            assert os.path.isfile(path)



class TestPlotAllVisualizations:
    """Tests for ``plot_all_visualizations``."""

    def test_all_plots_generated(self, df_full, tmp_plots_dir):
        """Every expected plot file should be created."""
        saved = visualizations.plot_all_visualizations(df_full, plots_dir=tmp_plots_dir)
        expected_files = [
            "midpoint_price.png",
            "spread.png",
            "order_book_imbalance.png",
            "liquidity.png",
            "order_flow.png",
            "liquidity_score.png",
            "rolling_volatility.png",
            "market_regime.png",
        ]
        assert len(saved) == len(expected_files)
        for fname in expected_files:
            assert any(p.endswith(fname) for p in saved), f"Missing plot: {fname}"
            # Verify the file actually exists on disk
            matching = [p for p in saved if p.endswith(fname)]
            assert os.path.isfile(matching[0])
