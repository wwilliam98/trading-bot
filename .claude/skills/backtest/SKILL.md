---
name: backtest
description: Run backtests and analyze strategy performance (Sharpe, drawdown, win rate vs SPY). Use when asked to backtest, evaluate the strategy, or measure historical performance.
allowed-tools: Bash(uv run stockbot backtest *) Bash(uv run stockbot data *)
---

# Backtest a Strategy

Two modes:

- **`--strategy quant`** (default, free): backtests the deterministic composite signal
  (technicals + breadth + macro regime filter). No LLM calls — run this freely.
  `uv run stockbot backtest --start 2024-01-01 --end 2025-06-30 --strategy quant`
- **`--strategy agents`** (costs API credits): replays the full LLM pipeline at a weekly cadence.
  The CLI prints a cost estimate and asks for confirmation. Only use when the user explicitly
  wants the LLM strategy evaluated, and warn them about the cost first.
- **`--strategy portfolio`** (free, needs Alpaca keys): buy-and-hold of the user's *current*
  paper holdings at their present weights (normalized to 100% invested) vs the benchmark.
  Answers "did my actual picks beat the index." Note it's hypothetical (holds today's basket
  over the whole window) and hindsight-tilted (the basket is names that already did well).

## Interpreting results

| Metric | Read it as |
|---|---|
| CAGR vs SPY CAGR | Did it beat buy-and-hold at all? |
| Sharpe (>1 decent, >1.5 good) | Return per unit of total volatility |
| Sortino | Like Sharpe but only penalizes downside — compare to Sharpe to see skew |
| Max drawdown | Worst peak-to-trough loss; compare against the 20% circuit breaker |
| Win rate + profit factor | Profit factor >1.5 with ~50% win rate = healthy asymmetry |
| Exposure | % of time deployed; low exposure with high CAGR = efficient signals |

Always caveat: short windows overfit; results include slippage/commission assumptions from
`config.yaml`; past performance is not predictive. The equity-curve PNG and markdown report land
in `reports/` — link them.
