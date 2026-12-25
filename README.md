# stock-bot

An AI "hedge fund" that analyzes a watchlist with five specialist Claude analysts, debates the
evidence, applies hard risk limits, and paper-trades through Alpaca.

> **Paper trading only.** This project cannot connect to a live brokerage account by design.
> Nothing it produces is financial advice — it is an experiment in multi-agent LLM systems.

## How it works

```
market data ─► market_context (deterministic metrics, no LLM)
                    │
    ┌───────────┬───┴────────┬─────────────┬─────────────┐
    ▼           ▼            ▼             ▼             ▼
  quant      breadth &   sentiment &   credit &     fundamental
  analyst    trend       volatility    macro        analyst
    └───────────┴───┬────────┴─────────────┴─────────────┘
                    ▼
             bull vs bear debate
                    ▼
              risk manager  ──►  hard risk limits (code, not prompts)
                    ▼
            portfolio manager ──► paper orders (only with --execute)
```

Every analyst is two layers: a **deterministic metrics layer** (pure Python, unit-tested — RSI,
breadth proxies, VIX term structure, FRED credit spreads, valuation ratios) and an **LLM layer**
(Claude interprets the metrics into a structured signal). The LLM never computes numbers, and
risk limits are enforced in code *after* the LLM decides.

| Analyst | Watches |
|---|---|
| Quant | Per-ticker technicals: trend, momentum (RSI/MACD/12-1), mean reversion, volume, ATR |
| Breadth & trend | SPY/QQQ/IWM structure, SPY:RSP ratio, sector rotation, % above 50/200DMA |
| Sentiment & volatility | VIX level/percentile/term structure, VVIX, fear/greed composite, news tone |
| Credit & macro | Yield curve, HY/IG spreads (FRED), NFCI, Sahm gap, CPI, Fed funds, HYG:LQD |
| Fundamental | P/E, EV/EBITDA, PEG, FCF yield, margins, ROE, growth (via yfinance) |

## Setup

1. **Install** (needs [uv](https://docs.astral.sh/uv/); Python 3.12+ — 3.14 works):
   ```sh
   uv sync
   ```
2. **API keys** — copy `.env.example` to `.env` and fill in:
   - `ALPACA_PAPER_API_KEY` / `ALPACA_PAPER_SECRET_KEY` — free at
     [alpaca.markets](https://app.alpaca.markets/) (use the **Paper Trading** keys)
   - `ANTHROPIC_API_KEY` — [console.anthropic.com](https://console.anthropic.com/)
   - `FRED_API_KEY` — free at
     [fred.stlouisfed.org](https://fred.stlouisfed.org/docs/api/api_key.html)

   Everything degrades gracefully: without Alpaca keys, bars fall back to yfinance and no
   orders can be placed; without a FRED key the macro analyst runs degraded; the quant
   backtest needs no keys at all.
3. **Configure** — `config/config.yaml`: watchlist, risk limits, schedule times, and per-agent
   Claude models (default `claude-sonnet-5`; an Opus override is included, commented out).

## Usage

```sh
uv run stockbot data refresh                 # warm the local parquet cache
uv run stockbot analyze AAPL NVDA            # analyst signals for specific tickers
uv run stockbot run                          # full pipeline, DRY-RUN (default)
uv run stockbot run --execute                # ...and place approved paper orders (confirms first)
uv run stockbot status                       # paper account equity, positions, open orders
uv run stockbot eod                          # save today's end-of-day account report
uv run stockbot attribution                  # per-analyst hit rate & calibration over time
uv run stockbot ledger status                # how much decision history has accumulated
uv run stockbot backtest --start 2024-01-01 --end 2025-06-30 --strategy quant
uv run stockbot backtest --start 2024-01-01 --end 2025-06-30 --strategy agents     # costs API $
uv run stockbot backtest --start 2024-07-01 --end 2026-07-15 --strategy portfolio  # your holdings vs SPY
uv run stockbot schedule                     # weekday scheduler (analysis+reports, no orders)
uv run stockbot schedule --execute           # scheduler may submit approved paper orders
```

Reports (markdown + equity-curve charts) land in `reports/`. New to the terminology?
Every financial term the bot uses is explained in plain English in
[docs/financial-terms.md](docs/financial-terms.md).

### Costs

One full pipeline run makes ~9 Claude calls — roughly **$0.10–$0.40** on the default
`claude-sonnet-5` config depending on watchlist size. The agent-replay backtest runs the whole
pipeline once per week of the tested window (it prints an estimate and asks before running).
The `quant` backtest strategy is deterministic and free.

### Scheduling

`stockbot schedule` is deliberately **not** a 24/7 loop: it runs premarket analysis (8:30 ET),
a market-open execution pass (9:35 ET), and an end-of-day report (16:15 ET) on weekdays.
Keep the terminal open, or wire the same commands into Windows Task Scheduler / cron.

## Analyst attribution — does any of this actually work?

Every `run` and `analyze` records its analyst signals and decisions to a SQLite ledger
(`data/ledger.db`, gitignored). Later, `stockbot attribution` grades each past signal against
what the price actually did over the next few trading days (per-ticker signals vs the ticker,
market-level signals vs SPY) and reports, per analyst:

- **hit rate** — how often the analyst pointed the right way,
- **calibration** — is a "confidence 75" signal actually right ~75% of the time? (a Brier score
  and an overconfidence gap quantify this — LLMs are often more sure than they are correct),
- broken down into a confidence-bucket table.

This closes the loop: instead of guessing whether the breadth analyst earns its seat, you
measure it. Signals need `score_horizon_days` (default 5) trading days to mature before they
can be graded, so the numbers fill in as history accumulates. Tune the horizon in
`config.yaml`.

## Safety rails

- `TradingClient` is constructed with `paper=True`, hardcoded; the account number is verified
  to be a paper account (`PA…`) before any call; env vars are named `ALPACA_PAPER_*` on purpose.
- Hard limits in `src/stock_bot/execution/risk_limits.py` (applied AFTER the LLM decides):
  max position % of equity, max total exposure, max orders/day, no shorting, minimum
  confidence, and a drawdown circuit breaker that blocks new buys.
- Hard exit rules in `src/stock_bot/execution/exit_rules.py` (thresholds under `risk.exits`
  in `config/config.yaml`): sell everything at -8% from entry or 15% below the peak close
  since entry; sell half once at +25%; sell a quarter once when up 10%+ and overextended
  (Bollinger z > 2.5, RSI > 75). They replace the PM's call for that ticker, still pass the
  hard limits, and run even if the LLM pipeline fails. Buy stop-losses are good-till-cancelled.
  After any stop sells a ticker, new buys of it are refused for `rebuy_cooldown_days` (7).
  Compare with `stockbot backtest ... --exits` vs `--no-exits`.
- Orders require the explicit `--execute` flag everywhere; interactive runs also confirm.
- Backtests are point-in-time: strategies only see data up to the decision date and fill at
  the *next* open. Fundamentals have no free historical snapshots, so in agent-replay
  backtests the fundamental analyst abstains rather than see today's numbers.

## Development

```sh
uv run pytest            # 64 tests, all offline (synthetic fixtures)
uv run ruff check .      # lint
uv run ruff format .     # format
```

Project conventions live in `CLAUDE.md` and `.claude/rules/` (the repo is set up for
[Claude Code](https://claude.com/claude-code): rules auto-load, `/add-analyst`, `/backtest`
and `/run-pipeline` skills, and a read-only `strategy-reviewer` agent are included).

## Disclaimer

This software is for research and education. It trades a simulated paper account only.
Past performance of any strategy, simulated or otherwise, does not guarantee future results.
Nothing in this repository is investment, legal, or tax advice.
