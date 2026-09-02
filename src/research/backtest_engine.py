"""Simple vectorized backtesting utilities for QuantLab.

This module provides a lightweight moving-average crossover backtester that fits
QuantLab's research-oriented workflow without forcing a heavy backtesting stack
such as VectorBT into the core project.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd


@dataclass
class Trade:
    """A single completed trade within the backtest."""

    entry_index: int
    exit_index: int
    side: str
    entry_price: float
    exit_price: float
    quantity: float
    pnl: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "entry_index": self.entry_index,
            "exit_index": self.exit_index,
            "side": self.side,
            "entry_price": self.entry_price,
            "exit_price": self.exit_price,
            "quantity": self.quantity,
            "pnl": self.pnl,
        }


@dataclass
class BacktestResult:
    """Summary metrics from a completed backtest."""

    equity_curve: pd.Series
    trades: list[Trade] = field(default_factory=list)
    initial_cash: float = 0.0
    final_value: float = 0.0
    total_return: float = 0.0
    num_trades: int = 0
    win_rate: float = 0.0
    average_trade_pnl: float = 0.0
    position_series: pd.Series | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "initial_cash": self.initial_cash,
            "final_value": self.final_value,
            "total_return": self.total_return,
            "num_trades": self.num_trades,
            "win_rate": self.win_rate,
            "average_trade_pnl": self.average_trade_pnl,
            "equity_curve": self.equity_curve.to_dict(),
            "trades": [trade.to_dict() for trade in self.trades],
        }


class BacktestEngine:
    """Backtest a simple moving-average crossover strategy.

    Parameters
    ----------
    initial_cash : float
        Cash available at the start of the backtest.
    commission : float, default 0.0
        Fractional commission applied on each trade.
    slippage : float, default 0.0
        Fractional slippage applied to the fill price.
    allow_short : bool, default True
        If False, only long positions are allowed.
    """

    def __init__(
        self,
        initial_cash: float = 10_000.0,
        commission: float = 0.0,
        slippage: float = 0.0,
        allow_short: bool = True,
    ) -> None:
        self.initial_cash = float(initial_cash)
        self.commission = float(commission)
        self.slippage = float(slippage)
        self.allow_short = allow_short

    def run(
        self,
        df: pd.DataFrame,
        fast_window: int = 10,
        slow_window: int = 20,
        price_col: str = "close",
        signal_col: str | None = None,
    ) -> BacktestResult:
        """Run a moving-average crossover backtest on a price DataFrame."""
        if df.empty:
            raise ValueError("DataFrame is empty.")
        if price_col not in df.columns:
            raise ValueError(f"Price column '{price_col}' not found in DataFrame.")
        if fast_window <= 0 or slow_window <= 0:
            raise ValueError("Window sizes must be positive integers.")
        if fast_window >= slow_window:
            raise ValueError("fast_window must be smaller than slow_window.")

        working = df.copy()
        working["close"] = pd.to_numeric(working[price_col], errors="coerce")
        working = working.dropna(subset=["close"]).copy()

        if working.empty:
            raise ValueError("No valid price data available after cleaning.")

        fast_ma = working["close"].rolling(window=fast_window, min_periods=fast_window).mean()
        slow_ma = working["close"].rolling(window=slow_window, min_periods=slow_window).mean()

        if signal_col is not None:
            signal = pd.Series(working[signal_col], index=working.index)
        else:
            signal = pd.Series(0, index=working.index, dtype=float)
            signal.loc[fast_ma > slow_ma] = 1.0
            signal.loc[fast_ma < slow_ma] = -1.0

        position = pd.Series(0.0, index=working.index, dtype=float)
        if self.allow_short:
            position = signal.shift(1).fillna(0.0)
        else:
            position = signal.shift(1).fillna(0.0).clip(lower=0.0)

        cash = self.initial_cash
        units = 0.0
        entry_price = 0.0
        pnl_total = 0.0
        entry_bar = 0
        trades: list[Trade] = []
        equity_curve: list[float] = []

        for idx, row in working.iterrows():
            close_price = float(row["close"])
            target_position = float(position.loc[idx])
            trade_cost = 0.0

            if target_position != 0 and units == 0:
                entry_price = close_price * (1.0 + self.slippage)
                trade_cost = entry_price * abs(target_position) * self.commission
                units = (cash * 0.99) / entry_price if target_position > 0 else -(cash * 0.99) / entry_price
                cash = cash - (entry_price * abs(units)) - trade_cost
                entry_bar = idx

            elif target_position == 0 and units != 0:
                exit_price = close_price * (1.0 - self.slippage)
                trade_pnl = (exit_price - entry_price) * units if units > 0 else (entry_price - exit_price) * (-units)
                cash = cash + (exit_price * abs(units))
                cash -= abs(units) * exit_price * self.commission
                pnl_total += trade_pnl
                trades.append(
                    Trade(
                        entry_index=int(entry_bar),
                        exit_index=int(idx),
                        side="long" if units > 0 else "short",
                        entry_price=entry_price,
                        exit_price=exit_price,
                        quantity=abs(units),
                        pnl=trade_pnl,
                    )
                )
                units = 0.0
                entry_price = 0.0

            elif target_position != 0 and units != 0 and target_position != (1.0 if units > 0 else -1.0):
                exit_price = close_price * (1.0 - self.slippage)
                trade_pnl = (exit_price - entry_price) * units if units > 0 else (entry_price - exit_price) * (-units)
                cash = cash + (exit_price * abs(units))
                cash -= abs(units) * exit_price * self.commission
                pnl_total += trade_pnl
                trades.append(
                    Trade(
                        entry_index=int(entry_bar),
                        exit_index=int(idx),
                        side="long" if units > 0 else "short",
                        entry_price=entry_price,
                        exit_price=exit_price,
                        quantity=abs(units),
                        pnl=trade_pnl,
                    )
                )

                entry_price = close_price * (1.0 + self.slippage)
                trade_cost = entry_price * abs(target_position) * self.commission
                units = (cash * 0.99) / entry_price if target_position > 0 else -(cash * 0.99) / entry_price
                cash = cash - (entry_price * abs(units)) - trade_cost
                entry_bar = idx

            # Evaluate current portfolio value using the current close price.
            portfolio_value = cash + (units * close_price)
            equity_curve.append(portfolio_value)

        if units != 0:
            final_close = float(working["close"].iloc[-1])
            exit_price = final_close * (1.0 - self.slippage)
            trade_pnl = (exit_price - entry_price) * units if units > 0 else (entry_price - exit_price) * (-units)
            cash = cash + (exit_price * abs(units))
            cash -= abs(units) * exit_price * self.commission
            pnl_total += trade_pnl
            trades.append(
                Trade(
                    entry_index=int(entry_bar),
                    exit_index=int(working.index[-1]),
                    side="long" if units > 0 else "short",
                    entry_price=entry_price,
                    exit_price=exit_price,
                    quantity=abs(units),
                    pnl=trade_pnl,
                )
            )
            units = 0.0

        equity_series = pd.Series(equity_curve, index=working.index)
        final_value = float(cash)
        if trades:
            pnl_values = [trade.pnl for trade in trades]
            win_rate = sum(1 for pnl in pnl_values if pnl > 0) / len(pnl_values)
            average_trade_pnl = sum(pnl_values) / len(pnl_values)
        else:
            win_rate = 0.0
            average_trade_pnl = 0.0

        total_return = (final_value - self.initial_cash) / self.initial_cash if self.initial_cash else 0.0
        result = BacktestResult(
            equity_curve=equity_series,
            trades=trades,
            initial_cash=self.initial_cash,
            final_value=final_value,
            total_return=total_return,
            num_trades=len(trades),
            win_rate=win_rate,
            average_trade_pnl=average_trade_pnl,
            position_series=position,
        )
        return result
