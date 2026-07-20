"""Typer CLI — entry point `stockbot`. Order placement always requires --execute + confirm."""

import logging
from datetime import datetime

import typer
from rich.console import Console
from rich.table import Table

from stock_bot.config import get_config

app = typer.Typer(
    name="stockbot",
    help="LangGraph hedge-fund orchestrator with Alpaca paper trading. Not financial advice.",
    no_args_is_help=True,
    pretty_exceptions_show_locals=False,
)
data_app = typer.Typer(help="Data cache management.")
app.add_typer(data_app, name="data")

console = Console()
logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")


def _current_portfolio() -> tuple[dict, object | None]:
    """Portfolio state dict for the graph + the broker (None when keys are missing)."""
    from stock_bot.execution.broker import PaperBroker

    try:
        broker = PaperBroker()
        return broker.portfolio_state().to_state_dict(), broker
    except RuntimeError as exc:
        console.print(f"[yellow]Running without broker: {exc}[/]")
        return {}, None


@app.command()
def analyze(
    tickers: list[str] = typer.Argument(..., help="Ticker symbols, e.g. AAPL MSFT"),
) -> None:
    """Run the analyst pipeline on specific tickers (no orders are ever placed)."""
    from stock_bot.agents.orchestrator import run_pipeline
    from stock_bot.reporting.report import render_decisions, render_signals, save_markdown_report

    symbols = [t.upper() for t in tickers]
    with console.status(f"Running hedge-fund pipeline on {', '.join(symbols)}..."):
        state = run_pipeline(tickers=symbols)
    render_signals(state, console)
    render_decisions(state, console)
    console.print(f"Report saved: [bold]{save_markdown_report(state)}[/]")


@app.command()
def run(
    execute: bool = typer.Option(
        False, "--execute", help="Actually place approved PAPER orders (asks to confirm)."
    ),
) -> None:
    """Full pipeline over the configured watchlist. Dry-run unless --execute is passed."""
    from stock_bot.agents.orchestrator import run_pipeline
    from stock_bot.execution.portfolio import PortfolioState
    from stock_bot.execution.risk_limits import apply_risk_limits
    from stock_bot.reporting.report import render_decisions, render_signals, save_markdown_report

    config = get_config()
    portfolio_dict, broker = _current_portfolio()

    with console.status("Running hedge-fund pipeline on the watchlist..."):
        state = run_pipeline(tickers=config.watchlist, portfolio=portfolio_dict)
    render_signals(state, console)

    decision = state.get("portfolio_decision")
    risk_result = None
    if decision and broker is not None:
        portfolio_state = broker.portfolio_state()
        risk_result = apply_risk_limits(
            decision.decisions,
            portfolio_state,
            config.risk,
            state["market_data"].get("last_closes", {}),
            risk_assessment=state.get("risk_assessment"),
            orders_already_today=broker.orders_today(),
        )
    elif decision:
        # No broker: still show what the hard limits would say against a nominal account.
        cash = config.backtest.initial_cash
        nominal = PortfolioState(equity=cash, cash=cash)
        risk_result = apply_risk_limits(
            decision.decisions,
            nominal,
            config.risk,
            state["market_data"].get("last_closes", {}),
            risk_assessment=state.get("risk_assessment"),
        )
    render_decisions(state, console, risk_result)
    report_path = save_markdown_report(state, risk_result)
    console.print(f"Report saved: [bold]{report_path}[/]")

    if not execute:
        console.print("[dim]Dry-run complete. Use --execute to place approved paper orders.[/]")
        return
    if broker is None:
        console.print("[red]Cannot execute: Alpaca paper keys are not configured.[/]")
        raise typer.Exit(1)
    if not risk_result or not risk_result.approved:
        console.print("[yellow]No orders passed the risk checks — nothing to execute.[/]")
        return
    console.print(f"[bold]{len(risk_result.approved)}[/] paper order(s) ready to submit.")
    if not typer.confirm("Submit these PAPER orders to Alpaca?"):
        console.print("Aborted — no orders placed.")
        return
    for approved in risk_result.approved:
        console.print(f"  {broker.submit(approved)}")
    console.print("[green]Done. Check `stockbot status` for fills.[/]")


@app.command()
def status() -> None:
    """Paper account equity, positions, open orders, and P&L."""
    from stock_bot.execution.broker import PaperBroker

    try:
        broker = PaperBroker()
    except RuntimeError as exc:
        console.print(f"[red]{exc}[/]")
        raise typer.Exit(1) from None
    portfolio = broker.portfolio_state()
    drawdown = portfolio.drawdown_pct if portfolio.drawdown_pct is not None else "n/a"
    console.print(
        f"Equity: [bold]${portfolio.equity:,.2f}[/]   Cash: ${portfolio.cash:,.2f}   "
        f"Exposure: {portfolio.exposure_pct():.1f}%   Drawdown from peak: {drawdown}%"
    )
    if portfolio.positions:
        table = Table(title="Positions")
        for col in ("Ticker", "Qty", "Avg entry", "Market value", "Unrealized P&L %"):
            table.add_column(col, justify="right")
        for ticker, p in sorted(portfolio.positions.items()):
            style = "green" if (p.unrealized_pl_pct or 0) >= 0 else "red"
            table.add_row(
                ticker, f"{p.quantity:g}", f"${p.avg_entry_price:,.2f}",
                f"${p.market_value:,.2f}", f"[{style}]{p.unrealized_pl_pct}[/]",
            )
        console.print(table)
    else:
        console.print("No open positions.")
    open_orders = broker.open_orders()
    if open_orders:
        table = Table(title="Open Orders")
        for col in ("Symbol", "Side", "Qty", "Type", "Status", "Submitted"):
            table.add_column(col)
        for o in open_orders:
            table.add_row(
                o["symbol"], o["side"], f"{o['qty']:g}" if o["qty"] else "-", o["type"],
                o["status"], o["submitted_at"],
            )
        console.print(table)


@app.command()
def backtest(
    start: str = typer.Option(..., help="Start date YYYY-MM-DD"),
    end: str = typer.Option(..., help="End date YYYY-MM-DD"),
    strategy: str = typer.Option(
        "quant",
        help="'quant' (free), 'agents' (LLM replay, costs $), or 'portfolio' (your holdings)",
    ),
) -> None:
    """Backtest a strategy over daily bars and report performance vs the benchmark."""
    from stock_bot.backtest.runner import run_backtest

    start_date = datetime.strptime(start, "%Y-%m-%d").date()
    end_date = datetime.strptime(end, "%Y-%m-%d").date()
    if strategy not in ("quant", "agents", "portfolio"):
        console.print("[red]strategy must be 'quant', 'agents', or 'portfolio'[/]")
        raise typer.Exit(1)
    run_backtest(start_date, end_date, strategy, console)


@data_app.command("refresh")
def data_refresh() -> None:
    """Warm the parquet cache (bars, indices, macro, fundamentals)."""
    from stock_bot.data.fundamentals import get_fundamentals
    from stock_bot.data.macro import get_macro_series
    from stock_bot.data.market import refresh_all

    config = get_config()
    with console.status("Fetching bars and indices..."):
        loaded = refresh_all(config.watchlist)
    console.print(f"Cached bars/indices for {len(loaded)} symbols.")
    with console.status("Fetching FRED macro series..."):
        macro = get_macro_series()
    console.print(f"Cached {len(macro)} FRED series.")
    with console.status("Fetching fundamentals..."):
        fundamentals = get_fundamentals(config.watchlist)
    console.print(f"Cached fundamentals for {len(fundamentals)} tickers.")


@data_app.command("clear")
def data_clear() -> None:
    """Delete all cached parquet files."""
    from stock_bot.data import cache

    console.print(f"Removed {cache.clear()} cache files.")


@app.command()
def eod() -> None:
    """Write today's end-of-day account report to reports/ (same as the scheduled job)."""
    from stock_bot.scheduler import eod_report

    eod_report(console)


@app.command()
def schedule(
    execute: bool = typer.Option(
        False,
        "--execute",
        help="Let the market-open job submit approved PAPER orders unattended.",
    ),
) -> None:
    """Run the market-hours scheduler (premarket analysis, open execution, EOD report)."""
    from stock_bot.scheduler import run_scheduler

    run_scheduler(console, execute=execute)


if __name__ == "__main__":
    app()
