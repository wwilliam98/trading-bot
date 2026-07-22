# stock-bot

LangGraph "hedge fund" that analyzes a watchlist with specialist AI analysts and paper-trades
through Alpaca. **Paper trading only — this project must never touch a live brokerage account.**

## Commands

- Install deps: `uv sync`
- Tests: `uv run pytest`
- Lint: `uv run ruff check .` / Format: `uv run ruff format .`
- Analyze tickers: `uv run stockbot analyze AAPL MSFT`
- Full pipeline (dry-run): `uv run stockbot run`
- Full pipeline + paper orders: `uv run stockbot run --execute`
- Account status: `uv run stockbot status`
- End-of-day report: `uv run stockbot eod`
- Analyst attribution (hit rate / calibration): `uv run stockbot attribution`
- Backtest: `uv run stockbot backtest --start 2024-01-01 --end 2025-06-30 --strategy quant`
  (strategies: `quant`, `agents`, `portfolio` = current holdings vs benchmark)
- Warm data cache: `uv run stockbot data refresh`
- Market-hours scheduler: `uv run stockbot schedule`

## Architecture

`src/stock_bot/`:

| Package | Role |
|---|---|
| `data/` | Fetchers with parquet TTL cache: `market.py` (Alpaca bars, yfinance indices), `macro.py` (FRED), `news.py` (Alpaca news) |
| `metrics/` | Pure, deterministic computations (no LLM, no I/O): technicals, breadth, volatility, credit_macro, sentiment, fundamentals |
| `agents/` | LangGraph nodes: 5 analysts → bull/bear debate → risk manager → portfolio manager. Graph wiring in `orchestrator.py` |
| `execution/` | `broker.py` (paper-only Alpaca wrapper), `risk_limits.py` (hard checks), `portfolio.py` |
| `backtest/` | Daily-bar engine, performance metrics, quant + agent-replay strategies |
| `ledger/` | SQLite record of every run's signals/decisions, scored against forward returns for per-analyst attribution (`store.py`, `attribution.py` pure grading, `scoring.py`) |
| `reporting/` | Rich console output + markdown reports to `reports/` |

**The analyst pattern** (core convention): every analyst = a deterministic metrics layer
(`metrics/*.py`, unit-tested) + an LLM interpretation layer (Claude turns the metrics dict into a
structured `Signal`). The LLM never computes numbers; the metrics layer never calls an LLM.

## Key conventions

- All LLM outputs use structured output with pydantic schemas — never parse free text.
- Every data fetcher and metrics function accepts `as_of` for point-in-time correctness
  (backtests must not see the future).
- Risk limits are hard code checks in `execution/risk_limits.py`, applied AFTER the LLM decides.
- New analysts: follow the `/add-analyst` skill checklist.
- Config in `config/config.yaml` (watchlist, models, risk limits); secrets in `.env` only.

## Pointers

- Safety rules: `.claude/rules/trading-safety.md` (read before touching execution/ or broker code)
- Per-agent model selection: `models:` block in `config/config.yaml`
- API keys required: Alpaca paper, Anthropic, FRED — see `.env.example`
