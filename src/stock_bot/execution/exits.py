"""Live exit-rule pass: gathers each holding's bars and fills, then applies the pure rules.

The rules themselves live in `exit_rules.py`. This module only does the I/O around them and
folds the resulting sells into the PM's decisions before the hard risk checks run.
"""

import logging
from dataclasses import dataclass, field
from typing import Protocol

from rich.console import Console

from stock_bot.agents.state import PortfolioDecision, TradeDecision
from stock_bot.config import ExitRulesConfig
from stock_bot.data.market import get_daily_bars
from stock_bot.execution.exit_rules import (
    ExitSignal,
    Fill,
    build_snapshot,
    evaluate_exits,
    merge_exit_decisions,
    position_opened_on,
    rules_fired_since,
)
from stock_bot.execution.portfolio import PortfolioState

logger = logging.getLogger(__name__)


class FillSource(Protocol):
    def filled_orders(self, ticker: str) -> list[Fill]: ...


@dataclass
class ExitOutcome:
    decisions: list[TradeDecision]
    exit_tags: dict[str, str] = field(default_factory=dict)  # ticker -> rule, for submit()
    signals: list[ExitSignal] = field(default_factory=list)
    last_closes: dict[str, float] = field(default_factory=dict)  # every long holding
    missing_data: list[str] = field(default_factory=list)


def plan_exits(
    broker: FillSource | None,
    portfolio: PortfolioState,
    pm_decisions: list[TradeDecision],
    cfg: ExitRulesConfig,
) -> ExitOutcome:
    """Evaluate exit rules for every long holding and merge them into the PM's decisions."""
    held = {t: p for t, p in portfolio.positions.items() if p.quantity >= 1}
    if not held:
        return ExitOutcome(decisions=list(pm_decisions))
    bars = get_daily_bars(sorted(held), lookback_days=400)
    last_closes = {t: float(df["close"].iloc[-1]) for t, df in bars.items() if not df.empty}
    missing = sorted(t for t in held if t not in last_closes)
    if missing:
        logger.warning("No price history for held %s; exit rules skip them", ", ".join(missing))
    if not cfg.enabled:
        return ExitOutcome(list(pm_decisions), last_closes=last_closes, missing_data=missing)

    snapshots = []
    for ticker, position in held.items():
        if ticker in missing:
            continue
        fills = broker.filled_orders(ticker) if broker is not None else []
        opened_on = position_opened_on(fills, position.quantity)
        snapshot = build_snapshot(
            ticker,
            position.quantity,
            position.avg_entry_price,
            bars[ticker],
            opened_on,
            rules_fired_since(fills, opened_on),
        )
        if snapshot is not None:
            snapshots.append(snapshot)
    signals = evaluate_exits(snapshots, cfg)
    merged, tags = merge_exit_decisions(pm_decisions, signals)
    return ExitOutcome(merged, tags, signals, last_closes, missing)


def apply_exits_to_state(
    state: dict, broker: FillSource | None, portfolio: PortfolioState, cfg: ExitRulesConfig
) -> ExitOutcome:
    """Run the exit pass and write the merged decisions back into the pipeline state."""
    decision: PortfolioDecision | None = state.get("portfolio_decision")
    outcome = plan_exits(broker, portfolio, decision.decisions if decision else [], cfg)
    if outcome.signals:
        base = decision or PortfolioDecision(decisions=[])
        state["portfolio_decision"] = base.model_copy(update={"decisions": outcome.decisions})
    return outcome


def print_exit_signals(outcome: ExitOutcome, console: Console) -> None:
    """Show which exit rules fired and which holdings they could not check."""
    for signal in outcome.signals:
        used = outcome.exit_tags.get(signal.ticker) == signal.rule
        note = "" if used else " — the PM's larger sell was kept instead"
        console.print(
            f"[bold magenta]Exit rule {signal.rule}[/] {signal.ticker}: sell "
            f"{signal.quantity} ({signal.reason}){note}"
        )
    if outcome.missing_data:
        console.print(
            f"[yellow]No price history for held {', '.join(outcome.missing_data)}; "
            "exit rules could not check them.[/]"
        )
