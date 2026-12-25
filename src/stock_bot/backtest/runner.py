"""Backtest orchestration: data, strategy, engine, metrics, report, equity-curve chart."""

from datetime import date, datetime

import typer
from rich.console import Console
from rich.table import Table

from stock_bot.backtest.engine import run_engine
from stock_bot.backtest.metrics import benchmark_curve, performance_metrics
from stock_bot.backtest.strategies import (
    AgentReplayStrategy,
    PortfolioBuyHoldStrategy,
    QuantMomentumStrategy,
)
from stock_bot.config import REPORTS_DIR, get_config, get_secrets
from stock_bot.data.market import get_daily_bars

# Rough per-rebalance cost of the 9-call pipeline on the default Sonnet config.
EST_COST_PER_REBALANCE_USD = 0.25


def _current_holding_weights(console: Console) -> dict[str, float]:
    """Current paper positions as weights normalized to 100% invested (stock-picking view)."""
    from stock_bot.execution.broker import PaperBroker

    try:
        broker = PaperBroker()
    except RuntimeError as exc:
        console.print(f"[red]--strategy portfolio needs Alpaca paper keys: {exc}[/]")
        raise typer.Exit(1) from None
    positions = broker.portfolio_state().positions
    mv = {t: p.market_value for t, p in positions.items() if p.market_value > 0}
    if not mv:
        console.print("[red]No open positions to backtest.[/]")
        raise typer.Exit(1)
    total = sum(mv.values())
    return {t: v / total for t, v in mv.items()}


def run_backtest(
    start: date, end: date, strategy_name: str, console: Console, exits: bool = True
) -> None:
    """Run a backtest and render/save the results. strategy: 'quant', 'agents', 'portfolio'.

    `exits` applies the hard exit rules from config (risk.exits) on top of the strategy.
    """
    config = get_config()
    watchlist = config.watchlist
    benchmark_symbol = config.backtest.benchmark

    # Portfolio strategy backtests actual holdings, so its universe comes from the broker.
    holding_weights: dict[str, float] | None = None
    if strategy_name == "portfolio":
        holding_weights = _current_holding_weights(console)
        universe = sorted(holding_weights)
    else:
        universe = watchlist

    lookback = (date.today() - start).days + 30
    with console.status("Loading price history..."):
        bars = get_daily_bars(
            list(dict.fromkeys([*universe, benchmark_symbol, "SPY"])),
            lookback_days=max(lookback + 400, 800),
        )
    missing = [s for s in universe if s not in bars]
    if missing:
        console.print(f"[yellow]No data for {', '.join(missing)} — excluded.[/]")
    if benchmark_symbol not in bars:
        console.print(f"[red]No data for benchmark {benchmark_symbol}; aborting.[/]")
        raise typer.Exit(1)

    if strategy_name == "agents":
        strategy = AgentReplayStrategy(watchlist, config.backtest.agent_sample_freq)
        if not get_secrets().has_anthropic:
            console.print("[red]--strategy agents needs ANTHROPIC_API_KEY in .env[/]")
            raise typer.Exit(1)
        calendar = bars[benchmark_symbol].loc[str(start) : str(end)].index
        n = strategy.n_rebalances(calendar)
        console.print(
            f"[bold yellow]Agent replay will run the full LLM pipeline ~{n} times "
            f"(~${n * EST_COST_PER_REBALANCE_USD:.0f} in API credits at the default config).[/]"
        )
        console.print(
            "[dim]Caveat: fundamentals are current-day (no free point-in-time history).[/]"
        )
        if not typer.confirm("Proceed?"):
            raise typer.Exit(0)
    elif strategy_name == "portfolio":
        # Drop symbols without data and renormalize the remaining weights to 100%.
        weights = {t: w for t, w in holding_weights.items() if t in bars}
        total_w = sum(weights.values())
        weights = {t: w / total_w for t, w in weights.items()}
        strategy = PortfolioBuyHoldStrategy(weights)
        console.print("[bold]Holdings backtested (weights normalized to 100% invested):[/]")
        for ticker in sorted(weights, key=weights.get, reverse=True):
            console.print(f"  {ticker:6} {weights[ticker] * 100:5.1f}%")
    else:
        strategy = QuantMomentumStrategy(watchlist)

    exit_rules = config.risk.exits if exits and config.risk.exits.enabled else None
    console.print(
        "Exit rules: [bold]on[/] (risk.exits in config)" if exit_rules else "Exit rules: off"
    )
    label = f"{strategy.name}-exits" if exit_rules else strategy.name
    with console.status(f"Running '{label}' backtest {start} -> {end}..."):
        result = run_engine(
            bars,
            strategy,
            start,
            end,
            initial_cash=config.backtest.initial_cash,
            commission_per_trade=config.backtest.commission_per_trade,
            slippage_bps=config.backtest.slippage_bps,
            exit_rules=exit_rules,
        )

    bench = benchmark_curve(
        bars[benchmark_symbol].loc[result.equity_curve.index[0] :, "close"].loc[
            : result.equity_curve.index[-1]
        ],
        config.backtest.initial_cash,
    )
    strat_metrics = performance_metrics(result.equity_curve, result.exposure)
    bench_metrics = performance_metrics(bench)

    table = Table(title=f"Backtest: {label} vs {benchmark_symbol} ({start} -> {end})")
    table.add_column("Metric", style="bold")
    table.add_column("Strategy", justify="right")
    table.add_column(f"{benchmark_symbol} buy & hold", justify="right")
    for key in (
        "total_return_pct", "cagr_pct", "volatility_pct", "sharpe", "sortino",
        "max_drawdown_pct", "daily_win_rate_pct", "profit_factor_daily", "avg_exposure_pct",
    ):
        table.add_row(
            key.replace("_", " "),
            str(strat_metrics.get(key, "-")),
            str(bench_metrics.get(key, "-")),
        )
    table.add_row("trades", str(result.n_trades), "-")
    if exit_rules:
        by_rule: dict[str, int] = {}
        for t in result.trades:
            if t.get("reason"):
                by_rule[t["reason"]] = by_rule.get(t["reason"], 0) + 1
        summary = ", ".join(f"{k.removeprefix('exit rule: ')} {v}" for k, v in by_rule.items())
        table.add_row("exit-rule sells", summary or "0", "-")
    console.print(table)
    console.print(
        "[dim]Assumptions: fills at next open, "
        f"{config.backtest.slippage_bps}bps slippage, "
        f"${config.backtest.commission_per_trade} commission. Short windows overfit; "
        "past performance is not predictive. Not financial advice.[/]"
    )

    chart_path = _save_chart(result.equity_curve, bench, benchmark_symbol, label)
    report_path = _save_report(
        label, start, end, strat_metrics, bench_metrics, benchmark_symbol, result.n_trades
    )
    console.print(f"Saved: [bold]{report_path}[/] and [bold]{chart_path}[/]")


def _save_chart(equity, bench, benchmark_symbol: str, strategy_name: str) -> str:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(equity.index, equity.values, label=f"{strategy_name} strategy", linewidth=1.6)
    if not bench.empty:
        ax.plot(bench.index, bench.values, label=f"{benchmark_symbol} buy & hold", linewidth=1.2)
    ax.set_title(f"Equity curve — {strategy_name}")
    ax.set_ylabel("Portfolio value ($)")
    ax.legend()
    ax.grid(alpha=0.3)
    stamp = datetime.now().strftime("%Y-%m-%d_%H%M")
    path = REPORTS_DIR / f"backtest_{strategy_name}_{stamp}.png"
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return str(path)


def _save_report(
    strategy_name: str, start: date, end: date, strat: dict, bench: dict,
    benchmark_symbol: str, n_trades: int,
) -> str:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y-%m-%d_%H%M")
    lines = [
        f"# Backtest report — {strategy_name} ({start} → {end})",
        "",
        "> Paper research only. Past performance is not predictive. Not financial advice.",
        "",
        f"| Metric | Strategy | {benchmark_symbol} buy & hold |",
        "|---|---|---|",
    ]
    keys = sorted(set(strat) | set(bench))
    lines += [f"| {k} | {strat.get(k, '-')} | {bench.get(k, '-')} |" for k in keys]
    lines += ["", f"Trades executed: {n_trades}"]
    path = REPORTS_DIR / f"backtest_{strategy_name}_{stamp}.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return str(path)
