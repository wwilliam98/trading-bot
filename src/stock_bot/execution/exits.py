"""Live exit-rule pass: gathers each holding's bars and fills, then applies the pure rules.

The rules themselves live in `exit_rules.py`. This module only does the I/O around them and
folds the resulting sells into the PM's decisions before the hard risk checks run.
"""

import logging
from dataclasses import dataclass, field
from datetime import date
from typing import Protocol

from rich.console import Console
from rich.markup import escape

from stock_bot.agents.state import PortfolioDecision, TradeDecision
from stock_bot.config import ExitRulesConfig, RiskConfig
from stock_bot.data.market import get_daily_bars
from stock_bot.execution.exit_rules import (
    FULL_STOPS,
    ONCE_PER_POSITION,
    ExitSignal,
    Fill,
    build_snapshot,
    evaluate_exits,
    merge_exit_decisions,
    position_opened_on,
    rebuy_cooldowns,
    rules_fired_since,
)
from stock_bot.execution.portfolio import PortfolioState
from stock_bot.execution.risk_limits import RiskCheckResult, apply_risk_limits

logger = logging.getLogger(__name__)

# Calendar days a holding's last bar may be old before the rules ignore it (long weekends).
MAX_BAR_AGE_DAYS = 5


class FillSource(Protocol):
    def filled_orders(self, ticker: str) -> list[Fill]: ...

    def recent_sell_fills(self, days: int) -> list[Fill]: ...


class OrderSink(Protocol):
    def submit(self, decision: TradeDecision, exit_rule: str | None = None) -> str: ...


@dataclass
class ExitOutcome:
    decisions: list[TradeDecision]
    exit_tags: dict[str, str] = field(default_factory=dict)  # ticker -> rule, for submit()
    signals: list[ExitSignal] = field(default_factory=list)
    last_closes: dict[str, float] = field(default_factory=dict)  # every long holding
    missing_data: list[str] = field(default_factory=list)
    # ticker -> reason: no new buys while a recent stop-out's cooldown runs.
    cooldowns: dict[str, str] = field(default_factory=dict)


def plan_exits(
    broker: FillSource | None,
    portfolio: PortfolioState,
    pm_decisions: list[TradeDecision],
    cfg: ExitRulesConfig,
    today: date | None = None,
) -> ExitOutcome:
    """Evaluate exit rules for every long holding and merge them into the PM's decisions."""
    today = today or date.today()
    cooldowns = _cooldowns(broker, cfg, today)
    outcome = _plan(broker, portfolio, pm_decisions, cfg, today)
    for signal in outcome.signals:
        if signal.rule in FULL_STOPS and cfg.rebuy_cooldown_days:
            cooldowns.setdefault(signal.ticker, "re-buy cooldown: a stop is selling it this run")
    outcome.cooldowns = cooldowns
    return outcome


def _cooldowns(broker: FillSource | None, cfg: ExitRulesConfig, today: date) -> dict[str, str]:
    if broker is None or not cfg.rebuy_cooldown_days:
        return {}
    try:
        fills = broker.recent_sell_fills(cfg.rebuy_cooldown_days)
    except Exception as exc:
        logger.warning("Recent sells unavailable (%s); re-buy cooldown not checked", exc)
        return {}
    return rebuy_cooldowns(fills, today, cfg.rebuy_cooldown_days)


def _plan(
    broker: FillSource | None,
    portfolio: PortfolioState,
    pm_decisions: list[TradeDecision],
    cfg: ExitRulesConfig,
    today: date,
) -> ExitOutcome:
    held = {t: p for t, p in portfolio.positions.items() if p.quantity >= 1}
    if not held:
        return ExitOutcome(decisions=list(pm_decisions))
    bars = {
        t: df
        for t, df in get_daily_bars(sorted(held), lookback_days=400).items()
        # Stale bars (cache fallback after a failed fetch) must never drive a liquidation.
        if not df.empty and (today - df.index[-1].date()).days <= MAX_BAR_AGE_DAYS
    }
    last_closes = {t: float(df["close"].iloc[-1]) for t, df in bars.items()}
    missing = sorted(t for t in held if t not in last_closes)
    if missing:
        logger.warning("No recent price history for held %s; exit rules skip them", missing)
    if not cfg.enabled:
        return ExitOutcome(list(pm_decisions), last_closes=last_closes, missing_data=missing)

    snapshots = []
    for ticker, position in held.items():
        if ticker in missing:
            continue
        try:
            fills = broker.filled_orders(ticker) if broker is not None else []
            opened_on = position_opened_on(fills, position.quantity)
            fired = rules_fired_since(fills, opened_on)
        except Exception as exc:
            # Without order history the stops still work (trailing from entry/today), but
            # the once-per-position trims are skipped rather than risk firing twice.
            logger.warning("Order history for %s unavailable (%s); trims skipped", ticker, exc)
            opened_on, fired = None, ONCE_PER_POSITION
        snapshot = build_snapshot(
            ticker, position.quantity, position.avg_entry_price, bars[ticker], opened_on, fired
        )
        if snapshot is not None:
            snapshots.append(snapshot)
    signals = evaluate_exits(snapshots, cfg)
    merged, tags = merge_exit_decisions(pm_decisions, signals)
    return ExitOutcome(merged, tags, signals, last_closes, missing)


def apply_exits_to_state(
    state: dict,
    broker: FillSource | None,
    portfolio: PortfolioState,
    cfg: ExitRulesConfig,
    today: date | None = None,
) -> ExitOutcome:
    """Run the exit pass and write the merged decisions back into the pipeline state."""
    decision: PortfolioDecision | None = state.get("portfolio_decision")
    outcome = plan_exits(broker, portfolio, decision.decisions if decision else [], cfg, today)
    if outcome.signals:
        base = decision or PortfolioDecision(decisions=[])
        state["portfolio_decision"] = base.model_copy(update={"decisions": outcome.decisions})
    return outcome


def print_exit_signals(outcome: ExitOutcome, console: Console) -> None:
    """Show which exit rules fired and which holdings they could not check."""
    sells = {d.ticker: d.quantity for d in outcome.decisions if d.action == "sell"}
    for signal in outcome.signals:
        quantity = sells.get(signal.ticker, signal.quantity)
        note = " (includes the PM's larger sell)" if quantity > signal.quantity else ""
        console.print(
            f"[bold magenta]Exit rule {signal.rule}[/] {escape(signal.ticker)}: sell "
            f"{quantity}{note} — {escape(signal.reason)}"
        )
    for ticker, reason in sorted(outcome.cooldowns.items()):
        console.print(f"[magenta]No buys of {escape(ticker)}[/]: {escape(reason)}")
    if outcome.missing_data:
        console.print(
            f"[yellow]No price history for held {', '.join(outcome.missing_data)}; "
            "exit rules could not check them.[/]"
        )


def exits_only(
    broker: FillSource,
    portfolio: PortfolioState,
    risk: RiskConfig,
    orders_already_today: int = 0,
    today: date | None = None,
) -> tuple[ExitOutcome, RiskCheckResult]:
    """Exit sells with no PM input, for when the LLM pipeline fails: stops must not depend
    on it. The sells still pass every hard risk check."""
    outcome = plan_exits(broker, portfolio, [], risk.exits, today)
    result = apply_risk_limits(
        outcome.decisions,
        portfolio,
        risk,
        outcome.last_closes,
        orders_already_today=orders_already_today,
        blocked_buys=outcome.cooldowns,
    )
    return outcome, result


def submit_orders(
    broker: OrderSink, decisions: list[TradeDecision], exit_tags: dict[str, str], console: Console
) -> int:
    """Submit approved paper orders one by one, then print a summary; returns the failures.

    A rejected order is reported and the rest are still sent, so one failure can't block
    the exit sells after it.
    """
    failed: list[str] = []
    for decision in decisions:
        rule = exit_tags.get(decision.ticker) if decision.action == "sell" else None
        label = f"{decision.action.upper()} {decision.quantity} {decision.ticker}"
        try:
            console.print(f"  {escape(broker.submit(decision, exit_rule=rule))}")
        except Exception as exc:  # broker/network errors vary; report each and keep going
            logger.error("Order failed: %s: %s", label, exc)
            console.print(f"  [red]FAILED {escape(label)}: {escape(str(exc))}[/]")
            failed.append(label)
    sent = len(decisions) - len(failed)
    if failed:
        console.print(
            f"[bold red]{len(failed)} of {len(decisions)} paper order(s) failed[/] "
            f"({escape(', '.join(failed))}); {sent} submitted. Check `stockbot status`."
        )
    else:
        console.print(f"[green]Submitted all {sent} paper order(s).[/]")
    return len(failed)
