"""Market-hours scheduler: premarket analysis, at-open execution, end-of-day report.

Not a 24/7 daemon by design — US equities trade 9:30-16:00 ET weekdays and macro data
updates daily at most, so three scheduled runs cover everything without burning API credits.
"""

import logging
from datetime import datetime

from rich.console import Console

from stock_bot.config import REPORTS_DIR, get_config

logger = logging.getLogger(__name__)


def _hour_minute(hhmm: str) -> tuple[int, int]:
    hour, minute = hhmm.split(":")
    return int(hour), int(minute)


def _premarket_job(console: Console) -> None:
    from stock_bot.agents.orchestrator import run_pipeline
    from stock_bot.data.market import refresh_all
    from stock_bot.ledger import store
    from stock_bot.reporting.report import save_markdown_report

    config = get_config()
    console.rule("[bold]Premarket analysis")
    refresh_all(config.watchlist)
    state = run_pipeline(tickers=config.watchlist)
    console.print(f"Premarket report: {save_markdown_report(state)}")
    store.record_run(state)  # one signal set per trading day, for later attribution


def _open_execution_job(console: Console, execute: bool) -> None:
    from stock_bot.agents.orchestrator import run_pipeline
    from stock_bot.execution.broker import PaperBroker
    from stock_bot.execution.exits import (
        apply_exits_to_state,
        exits_only,
        print_exit_signals,
        submit_orders,
    )
    from stock_bot.execution.risk_limits import apply_risk_limits
    from stock_bot.reporting.report import save_markdown_report

    config = get_config()
    console.rule("[bold]Market-open run")
    try:
        broker = PaperBroker()
    except RuntimeError as exc:
        console.print(f"[red]Skipping execution run: {exc}[/]")
        return
    portfolio = broker.portfolio_state()
    try:
        state = run_pipeline(tickers=config.watchlist, portfolio=portfolio.to_state_dict())
    except Exception:
        # The stops must not depend on the LLM: check them on their own, then fail loudly.
        console.print("[red]Pipeline failed. Checking the hard exit rules alone.[/]")
        outcome, result = exits_only(broker, portfolio, config.risk, broker.orders_today())
        print_exit_signals(outcome, console)
        if execute and result.approved:
            submit_orders(broker, result.approved, outcome.exit_tags, console)
        raise
    # Hard exit rules replace the PM's call for any holding they fire on.
    exits = apply_exits_to_state(state, broker, portfolio, config.risk.exits)
    print_exit_signals(exits, console)
    decision = state.get("portfolio_decision")
    if not decision:
        console.print("[yellow]No decision produced.[/]")
        return
    result = apply_risk_limits(
        decision.decisions,
        portfolio,
        config.risk,
        {**exits.last_closes, **state["market_data"].get("last_closes", {})},
        risk_assessment=state.get("risk_assessment"),
        orders_already_today=broker.orders_today(),
    )
    console.print(f"Report: {save_markdown_report(state, result)}")
    if not execute:
        console.print(
            f"[dim]Dry-run: {len(result.approved)} order(s) would have been submitted. "
            "Start with `stockbot schedule --execute` to place paper orders.[/]"
        )
        return
    sent = submit_orders(broker, result.approved, exits.exit_tags, console)
    console.print(f"[green]Submitted {sent} paper order(s).[/]")


def eod_report(console: Console) -> None:
    """Write today's account snapshot (equity, positions, P&L) to reports/eod_<date>.md."""
    from stock_bot.execution.broker import PaperBroker

    console.rule("[bold]End-of-day report")
    try:
        broker = PaperBroker()
    except RuntimeError as exc:
        console.print(f"[red]Skipping EOD report: {exc}[/]")
        return
    portfolio = broker.portfolio_state()
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y-%m-%d")
    lines = [
        f"# End-of-day account report — {stamp}",
        "",
        f"- Equity: ${portfolio.equity:,.2f}",
        f"- Cash: ${portfolio.cash:,.2f}",
        f"- Exposure: {portfolio.exposure_pct():.1f}%",
        f"- Drawdown from 1y peak: {portfolio.drawdown_pct}%",
        "",
        "| Ticker | Qty | Avg entry | Market value | Unrealized P&L % |",
        "|---|---|---|---|---|",
    ]
    for ticker, p in sorted(portfolio.positions.items()):
        lines.append(
            f"| {ticker} | {p.quantity:g} | {p.avg_entry_price:,.2f} "
            f"| {p.market_value:,.2f} | {p.unrealized_pl_pct} |"
        )
    path = REPORTS_DIR / f"eod_{stamp}.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    console.print(f"EOD report: {path}")


def run_scheduler(console: Console, execute: bool = False) -> None:
    """Blocking scheduler with three weekday jobs (premarket, open, EOD)."""
    from apscheduler.schedulers.blocking import BlockingScheduler
    from apscheduler.triggers.cron import CronTrigger

    schedule = get_config().schedule
    scheduler = BlockingScheduler(timezone=schedule.timezone)

    for label, hhmm, job, kwargs in (
        ("premarket analysis", schedule.premarket_analysis, _premarket_job, {}),
        (
            "market-open execution" if execute else "market-open dry-run",
            schedule.market_open_execution,
            _open_execution_job,
            {"execute": execute},
        ),
        ("end-of-day report", schedule.end_of_day_report, eod_report, {}),
    ):
        hour, minute = _hour_minute(hhmm)
        scheduler.add_job(
            job,
            CronTrigger(day_of_week="mon-fri", hour=hour, minute=minute),
            args=[console],
            kwargs=kwargs,
            name=label,
            misfire_grace_time=1800,
        )
        console.print(
            f"Scheduled [bold]{label}[/] at {hhmm} {schedule.timezone}, weekdays."
        )
    if execute:
        console.print(
            "[bold yellow]--execute is on: approved PAPER orders will be submitted "
            "at the market-open run without further confirmation.[/]"
        )
    else:
        console.print("[dim]Dry-run mode: no orders will be placed.[/]")
    console.print("Scheduler running — Ctrl+C to stop.")
    try:
        scheduler.start()
    except (KeyboardInterrupt, SystemExit):
        console.print("Scheduler stopped.")
