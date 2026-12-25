"""Daily-bar backtest engine.

Point-in-time discipline: strategies only ever see bars up to the decision date (close),
and their target weights are executed at the NEXT day's open with slippage — signals
computed on a close can never be filled at that same close.
"""

from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Protocol

import pandas as pd

from stock_bot.config import ExitRulesConfig
from stock_bot.execution.exit_rules import FULL_STOPS, build_snapshot, evaluate_exit


class Strategy(Protocol):
    name: str

    def rebalance_dates(self, trading_days: pd.DatetimeIndex) -> set[pd.Timestamp]:
        """Which days (at the close) the strategy re-decides its weights."""
        ...

    def target_weights(
        self,
        as_of: pd.Timestamp,
        history: dict[str, pd.DataFrame],
        current_weights: dict[str, float],
        portfolio_value: float,
    ) -> dict[str, float]:
        """Target portfolio weights (0..1 per symbol, sum <= 1). Rest is cash."""
        ...


@dataclass
class BacktestResult:
    equity_curve: pd.Series
    exposure: pd.Series  # invested fraction of equity per day
    trades: list[dict] = field(default_factory=list)

    @property
    def n_trades(self) -> int:
        return len(self.trades)


def run_engine(
    bars: dict[str, pd.DataFrame],
    strategy: Strategy,
    start: date,
    end: date,
    initial_cash: float = 100_000.0,
    commission_per_trade: float = 0.0,
    slippage_bps: float = 5.0,
    exit_rules: ExitRulesConfig | None = None,
) -> BacktestResult:
    """Run one strategy over daily bars; returns the equity curve and trade log.

    With `exit_rules`, the live hard exit rules are checked at every close and their sells
    fill at the next open, replacing the strategy's target for that symbol that day.
    """
    calendar = _trading_calendar(bars, start, end)
    if len(calendar) < 2:
        raise ValueError("Not enough trading days in the requested window")
    rebalance = strategy.rebalance_dates(calendar)
    slip = slippage_bps / 10_000

    cash = initial_cash
    shares: dict[str, float] = {}
    pending_weights: dict[str, float] | None = None
    equity_points: list[tuple[pd.Timestamp, float]] = []
    exposure_points: list[tuple[pd.Timestamp, float]] = []
    trades: list[dict] = []
    # Per-position bookkeeping for the exit rules: cost basis, open date, trims already used.
    avg_entry: dict[str, float] = {}
    opened_on: dict[str, date] = {}
    fired: dict[str, set[str]] = {}
    pending_exits: dict[str, tuple[int, str]] = {}
    cooldown_until: dict[str, date] = {}  # no re-buys before this date after a stop

    def trade(day: pd.Timestamp, sym: str, delta: int, price: float, reason: str | None) -> None:
        nonlocal cash
        fill = price * (1 + slip) if delta > 0 else price * (1 - slip)
        cash -= delta * fill + commission_per_trade
        before = shares.get(sym, 0)
        shares[sym] = before + delta
        if delta > 0:
            avg_entry[sym] = (avg_entry.get(sym, 0.0) * before + fill * delta) / shares[sym]
            opened_on.setdefault(sym, day.date())
        if shares[sym] == 0:
            del shares[sym]
            for book in (avg_entry, opened_on, fired):
                book.pop(sym, None)
        record = {
            "date": day.date(),
            "symbol": sym,
            "side": "buy" if delta > 0 else "sell",
            "quantity": abs(delta),
            "fill_price": round(fill, 4),
        }
        if reason:
            record["reason"] = reason
        trades.append(record)

    for day in calendar:
        opens = _prices(bars, day, "open")
        closes = _prices(bars, day, "close")

        # 1a. Exit-rule sells decided at the previous close, at today's open.
        exited_today = set()
        for sym, (qty, rule) in pending_exits.items():
            price = opens.get(sym)
            if price is None or price <= 0 or sym not in shares:
                continue
            qty = min(qty, int(shares[sym]))
            fired.setdefault(sym, set()).add(rule)
            trade(day, sym, -qty, price, f"exit rule: {rule}")
            exited_today.add(sym)
            if rule in FULL_STOPS and exit_rules.rebuy_cooldown_days:
                cooldown_until[sym] = day.date() + timedelta(days=exit_rules.rebuy_cooldown_days)
        pending_exits = {}

        # 1b. Execute weights decided at the previous close, at today's open.
        if pending_weights is not None:
            open_equity = cash + sum(
                qty * opens.get(sym, _last_known(bars[sym], day)) for sym, qty in shares.items()
            )
            for sym in sorted(set(shares) | set(pending_weights)):
                price = opens.get(sym)
                if price is None or price <= 0:
                    continue  # can't trade what didn't print an open today
                target_qty = int(pending_weights.get(sym, 0.0) * open_equity / price)
                delta = target_qty - shares.get(sym, 0)
                # After an exit sell the strategy may only sell further that day, as live
                # (an exit sell grows to the PM's larger sell but is never bought back).
                if delta == 0 or (sym in exited_today and delta > 0):
                    continue
                if delta > 0 and day.date() < cooldown_until.get(sym, day.date()):
                    continue  # re-buy cooldown after a stop
                trade(day, sym, delta, price, None)
            pending_weights = None

        # 2. Mark to market at the close.
        position_value = sum(
            qty * closes.get(sym, _last_known(bars[sym], day)) for sym, qty in shares.items()
        )
        equity = cash + position_value
        equity_points.append((day, equity))
        exposure_points.append((day, position_value / equity if equity > 0 else 0.0))

        # 2b. Check the hard exit rules at the close (filled next open).
        if exit_rules is not None and exit_rules.enabled and day != calendar[-1]:
            for sym, qty in shares.items():
                if sym not in closes:
                    continue
                snapshot = build_snapshot(
                    sym,
                    qty,
                    avg_entry[sym],
                    bars[sym].loc[:day],
                    opened_on.get(sym),
                    frozenset(fired.get(sym, set())),
                )
                signal = evaluate_exit(snapshot, exit_rules) if snapshot else None
                if signal is not None:
                    pending_exits[sym] = (signal.quantity, signal.rule)

        # 3. Decide new weights at the close of a rebalance day (filled next open).
        if day in rebalance and day != calendar[-1]:
            history = {sym: df.loc[:day] for sym, df in bars.items()}
            current_weights = {
                sym: qty * closes.get(sym, _last_known(bars[sym], day)) / equity
                for sym, qty in shares.items()
                if equity > 0
            }
            pending_weights = strategy.target_weights(day, history, current_weights, equity)

    curve = pd.Series(dict(equity_points), name="equity")
    exposure = pd.Series(dict(exposure_points), name="exposure")
    return BacktestResult(equity_curve=curve, exposure=exposure, trades=trades)


def _trading_calendar(
    bars: dict[str, pd.DataFrame], start: date, end: date
) -> pd.DatetimeIndex:
    """Union of all bar dates within the window (SPY effectively defines it)."""
    all_days: pd.DatetimeIndex | None = None
    for df in bars.values():
        all_days = df.index if all_days is None else all_days.union(df.index)
    if all_days is None:
        return pd.DatetimeIndex([])
    return all_days[(all_days >= pd.Timestamp(start)) & (all_days <= pd.Timestamp(end))]


def _prices(bars: dict[str, pd.DataFrame], day: pd.Timestamp, column: str) -> dict[str, float]:
    out = {}
    for sym, df in bars.items():
        if day in df.index:
            value = df.at[day, column]
            if pd.notna(value) and value > 0:
                out[sym] = float(value)
    return out


def _last_known(df: pd.DataFrame, day: pd.Timestamp) -> float:
    """Last close at or before `day` (for marking halted/missing symbols)."""
    sliced = df.loc[:day, "close"]
    return float(sliced.iloc[-1]) if len(sliced) else 0.0
