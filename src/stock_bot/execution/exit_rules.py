"""Hard exit rules: deterministic sells checked in code after the portfolio manager decides.

Pure module (no I/O, no LLM). The rules only ever produce sells of shares already held, and
their decisions replace whatever the PM proposed for that ticker, so the LLM cannot override
them. Each partial trim fires once per position, which the live run tracks through tagged
broker order ids and the backtest tracks in memory.

Rules, in priority order (first match wins):
- hard_stop:     sell all when the close is hard_stop_loss_pct below the average entry price
- trailing_stop: sell all when the close is trailing_stop_pct below the peak close since entry
- take_profit:   sell take_profit_sell_fraction once the gain reaches take_profit_pct
- stretch_trim:  sell stretch_sell_fraction when up stretch_min_gain_pct AND Bollinger
                 z-score > stretch_zscore AND RSI(14) > stretch_rsi
"""

import math
from dataclasses import dataclass
from datetime import date, timedelta

import pandas as pd

from stock_bot.agents.state import TradeDecision
from stock_bot.config import ExitRulesConfig
from stock_bot.metrics.technicals import bollinger_zscore, rsi

HARD_STOP = "hard_stop"
TRAILING_STOP = "trailing_stop"
TAKE_PROFIT = "take_profit"
STRETCH_TRIM = "stretch_trim"
ONCE_PER_POSITION = frozenset({TAKE_PROFIT, STRETCH_TRIM})
FULL_STOPS = frozenset({HARD_STOP, TRAILING_STOP})
STOP_ORDER_TYPES = frozenset({"stop", "stop_limit", "trailing_stop"})

# Broker client_order_id prefix that marks a sell placed by an exit rule.
EXIT_ORDER_PREFIX = "stockbot-exit-"


@dataclass(frozen=True)
class HoldingSnapshot:
    """Everything the rules need about one long position, as of the latest close."""

    ticker: str
    quantity: int  # whole shares held
    avg_entry_price: float
    last_close: float
    peak_close: float  # highest close since the position was opened (>= entry price)
    rsi14: float | None = None
    bollinger_zscore: float | None = None
    rules_already_fired: frozenset[str] = frozenset()


@dataclass(frozen=True)
class ExitSignal:
    ticker: str
    rule: str
    quantity: int
    reason: str
    held: int = 0  # whole shares held, the most any merged sell may ask for


@dataclass(frozen=True)
class Fill:
    """One filled order for a ticker, as the broker reports it."""

    side: str  # "buy" or "sell"
    quantity: float
    filled_on: date
    client_order_id: str | None = None
    ticker: str = ""
    order_type: str | None = None  # "market", "limit", "stop", ...


def _finite(value: float | None) -> bool:
    return value is not None and math.isfinite(value)


def _trim_quantity(quantity: int, fraction: float) -> int:
    """Whole shares for a partial trim; 0 when the position is too small to trim."""
    if quantity < 2:
        return 0
    return min(math.ceil(quantity * fraction), quantity)


def evaluate_exit(holding: HoldingSnapshot, cfg: ExitRulesConfig) -> ExitSignal | None:
    """The highest-priority exit rule that fires for one holding, or None."""
    if not cfg.enabled or holding.quantity < 1:
        return None
    entry, close = holding.avg_entry_price, holding.last_close
    if not (_finite(entry) and _finite(close)) or entry <= 0 or close <= 0:
        return None
    # Rounded so a close exactly at a threshold (92.0 vs an 8% stop) isn't missed to float error.
    gain_pct = round((close / entry - 1) * 100, 6)

    if cfg.hard_stop_loss_pct is not None and gain_pct <= -cfg.hard_stop_loss_pct:
        return ExitSignal(
            holding.ticker,
            HARD_STOP,
            holding.quantity,
            f"hard stop: down {-gain_pct:.1f}% from entry {entry:.2f} "
            f"(limit {cfg.hard_stop_loss_pct:g}%)",
            holding.quantity,
        )

    peak = max(holding.peak_close, entry) if _finite(holding.peak_close) else entry
    drop_pct = round((1 - close / peak) * 100, 6)
    if cfg.trailing_stop_pct is not None and drop_pct >= cfg.trailing_stop_pct:
        return ExitSignal(
            holding.ticker,
            TRAILING_STOP,
            holding.quantity,
            f"trailing stop: {drop_pct:.1f}% below peak close {peak:.2f} "
            f"(limit {cfg.trailing_stop_pct:g}%)",
            holding.quantity,
        )

    fired = holding.rules_already_fired
    if (
        cfg.take_profit_pct is not None
        and TAKE_PROFIT not in fired
        and gain_pct >= cfg.take_profit_pct
    ):
        qty = _trim_quantity(holding.quantity, cfg.take_profit_sell_fraction)
        if qty:
            return ExitSignal(
                holding.ticker,
                TAKE_PROFIT,
                qty,
                f"take profit: up {gain_pct:.1f}% (target {cfg.take_profit_pct:g}%), "
                f"selling {cfg.take_profit_sell_fraction:.0%}",
                holding.quantity,
            )

    if (
        cfg.stretch_min_gain_pct is not None
        and STRETCH_TRIM not in fired
        and gain_pct >= cfg.stretch_min_gain_pct
        and _finite(holding.bollinger_zscore)
        and _finite(holding.rsi14)
        and holding.bollinger_zscore > cfg.stretch_zscore
        and holding.rsi14 > cfg.stretch_rsi
    ):
        qty = _trim_quantity(holding.quantity, cfg.stretch_sell_fraction)
        if qty:
            return ExitSignal(
                holding.ticker,
                STRETCH_TRIM,
                qty,
                f"stretched: up {gain_pct:.1f}%, Bollinger z {holding.bollinger_zscore:.2f}, "
                f"RSI {holding.rsi14:.0f}, selling {cfg.stretch_sell_fraction:.0%}",
                holding.quantity,
            )
    return None


def evaluate_exits(holdings: list[HoldingSnapshot], cfg: ExitRulesConfig) -> list[ExitSignal]:
    """Exit signals for every holding that trips a rule."""
    return [s for h in holdings if (s := evaluate_exit(h, cfg)) is not None]


def merge_exit_decisions(
    pm_decisions: list[TradeDecision], signals: list[ExitSignal]
) -> tuple[list[TradeDecision], dict[str, str]]:
    """Replace the PM's decisions for every ticker an exit rule fired on.

    Each such ticker gets exactly one market sell, tagged with the rule. When the PM wanted
    to sell more than a trim, that sell grows to the PM's total, capped at the shares held,
    so a PM sell the hard checks would reject can never suppress the rule. Returns the
    merged decisions and {ticker: rule} for every exit sell.
    """
    by_ticker = {s.ticker: s for s in signals}
    pm_sold: dict[str, int] = {}
    for d in pm_decisions:
        if d.action == "sell" and d.ticker in by_ticker:
            pm_sold[d.ticker] = pm_sold.get(d.ticker, 0) + d.quantity
    merged = [d for d in pm_decisions if d.ticker not in by_ticker]
    tags: dict[str, str] = {}
    for ticker, signal in by_ticker.items():
        quantity = signal.quantity
        pm_qty = pm_sold.get(ticker, 0)
        if pm_qty > quantity:
            quantity = min(pm_qty, max(signal.held, signal.quantity))
        merged.append(exit_decision(signal, quantity))
        tags[ticker] = signal.rule
    return merged, tags


def exit_decision(signal: ExitSignal, quantity: int | None = None) -> TradeDecision:
    """A market sell for an exit signal. Confidence 100: rules are not opinions."""
    quantity = signal.quantity if quantity is None else quantity
    extra = (
        f" Sized up to {quantity} shares to include the PM's own sell."
        if quantity > signal.quantity
        else ""
    )
    return TradeDecision(
        ticker=signal.ticker,
        action="sell",
        quantity=quantity,
        order_type="market",
        confidence=100,
        reasoning=f"[exit rule: {signal.rule}] {signal.reason}.{extra}",
    )


def exit_order_id(rule: str, unique: str) -> str:
    """Broker client_order_id that records which rule placed a sell."""
    return f"{EXIT_ORDER_PREFIX}{rule}-{unique}"


def rule_from_order_id(client_order_id: str | None) -> str | None:
    """The exit rule encoded in a client_order_id, or None for other orders."""
    if not client_order_id or not client_order_id.startswith(EXIT_ORDER_PREFIX):
        return None
    rest = client_order_id.removeprefix(EXIT_ORDER_PREFIX)
    for rule in (HARD_STOP, TRAILING_STOP, TAKE_PROFIT, STRETCH_TRIM):
        if rest.startswith(f"{rule}-"):
            return rule
    return None


def position_opened_on(fills: list[Fill], current_quantity: float) -> date | None:
    """Date the current position was opened, by walking fills back until it was flat.

    Returns the earliest buy seen when the history runs out first, or None without buys.
    """
    net = current_quantity
    earliest_buy: date | None = None
    for fill in sorted(fills, key=lambda f: f.filled_on, reverse=True):
        if fill.side == "buy":
            net -= fill.quantity
            earliest_buy = fill.filled_on
            if net <= 1e-9:
                return fill.filled_on
        elif fill.side == "sell":
            net += fill.quantity
    return earliest_buy


def rules_fired_since(fills: list[Fill], opened_on: date | None) -> frozenset[str]:
    """Once-per-position rules already used by exit sells since the position opened."""
    fired = set()
    for fill in fills:
        if fill.side != "sell" or (opened_on is not None and fill.filled_on < opened_on):
            continue
        rule = rule_from_order_id(fill.client_order_id)
        if rule in ONCE_PER_POSITION:
            fired.add(rule)
    return frozenset(fired)


def is_stop_out(fill: Fill) -> bool:
    """A sell made by a stop: an exit-rule stop, or a stop order filled at the broker."""
    if fill.side != "sell":
        return False
    return (
        rule_from_order_id(fill.client_order_id) in FULL_STOPS
        or fill.order_type in STOP_ORDER_TYPES
    )


def rebuy_cooldowns(fills: list[Fill], today: date, days: int | None) -> dict[str, str]:
    """{ticker: reason} for tickers a stop sold within the last `days` calendar days."""
    if not days:
        return {}
    latest: dict[str, date] = {}
    for fill in fills:
        if fill.ticker and is_stop_out(fill):
            latest[fill.ticker] = max(fill.filled_on, latest.get(fill.ticker, fill.filled_on))
    out = {}
    for ticker, stopped_on in latest.items():
        until = stopped_on + timedelta(days=days)
        if today < until:
            out[ticker] = (
                f"re-buy cooldown: a stop sold it on {stopped_on.isoformat()}, "
                f"buys allowed again from {until.isoformat()}"
            )
    return out


def build_snapshot(
    ticker: str,
    quantity: float,
    avg_entry_price: float,
    bars: pd.DataFrame,
    opened_on: date | None,
    rules_already_fired: frozenset[str] = frozenset(),
) -> HoldingSnapshot | None:
    """Snapshot for one holding from its daily bars (must end at the latest close)."""
    if bars is None or bars.empty:
        return None
    close = bars["close"].astype(float)
    last_close = float(close.iloc[-1])
    since = close[close.index.date >= opened_on] if opened_on is not None else close.iloc[-1:]
    peak = float(since.max()) if len(since) else last_close
    rsi_value = float(rsi(close).iloc[-1]) if len(close) >= 15 else None
    z = bollinger_zscore(close).iloc[-1] if len(close) >= 20 else None
    return HoldingSnapshot(
        ticker=ticker,
        quantity=int(math.floor(quantity + 1e-9)),
        avg_entry_price=float(avg_entry_price),
        last_close=last_close,
        peak_close=max(peak, float(avg_entry_price)),
        rsi14=rsi_value,
        bollinger_zscore=float(z) if z is not None and pd.notna(z) else None,
        rules_already_fired=rules_already_fired,
    )
