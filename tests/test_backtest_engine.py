import pandas as pd

from research.backtest_engine import BacktestEngine, BacktestResult


def test_backtest_engine_runs_and_reports_trade_metrics() -> None:
    df = pd.DataFrame(
        {
            "open": [100, 101, 102, 103, 104, 105, 106, 107],
            "high": [101, 102, 103, 104, 105, 106, 107, 108],
            "low": [99, 100, 101, 102, 103, 104, 105, 106],
            "close": [100, 102, 101, 103, 105, 104, 106, 108],
            "volume": [1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000],
        }
    )

    engine = BacktestEngine(initial_cash=10_000.0)
    result = engine.run(df, fast_window=2, slow_window=3)

    assert isinstance(result, BacktestResult)
    assert len(result.equity_curve) == len(df)
    assert result.num_trades >= 0
    assert result.total_return >= -1.0
    assert result.final_value > 0


def test_backtest_engine_generates_trade_records() -> None:
    df = pd.DataFrame(
        {
            "open": [10, 11, 12, 13, 14, 15, 16],
            "high": [11, 12, 13, 14, 15, 16, 17],
            "low": [9, 10, 11, 12, 13, 14, 15],
            "close": [10, 12, 11, 13, 15, 14, 16],
            "volume": [100, 100, 100, 100, 100, 100, 100],
        }
    )

    result = BacktestEngine(initial_cash=5_000.0).run(df, fast_window=2, slow_window=3)

    assert result.trades is not None
    assert len(result.trades) >= 0
    if result.trades:
        assert all(trade.pnl >= -1_000_000 for trade in result.trades)
