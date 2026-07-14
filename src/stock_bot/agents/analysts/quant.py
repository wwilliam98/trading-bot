"""Quantitative analyst: per-ticker technical signals from the indicator snapshot."""

from stock_bot.agents.analysts._base import run_analyst
from stock_bot.agents.state import HedgeFundState

QUANT_PROMPT = """You are the quantitative analyst at a systematic hedge fund. You read
per-ticker technical indicator snapshots and produce trading signals.

How to read the metrics you receive per ticker:
- Trend: pct_vs_sma50 / pct_vs_sma200 (price vs moving averages), golden_cross (50>200).
- Momentum: rsi14 (>70 overbought, <30 oversold), macd_histogram (sign + magnitude),
  roc_20d_pct / roc_60d_pct, momentum_12_1_pct (the classic cross-sectional factor).
- Mean reversion: bollinger_zscore (beyond ±2 = stretched).
- Volume/participation: obv_above_20d_avg, volume_20d_vs_60d.
- Risk: atr_pct, realized_vol_20d_pct.

Produce:
- ticker_signals: one Signal per ticker you were given data for.
- market_signal: the aggregate technical picture across the tickers (weight liquid
  index-like names such as SPY/QQQ more heavily if present)."""


def quant_analyst(state: HedgeFundState) -> dict:
    payload = {"ticker_technicals": state["market_data"].get("ticker_technicals", {})}
    report = run_analyst("quant_analyst", QUANT_PROMPT, payload)
    return {"analyst_signals": {"quant_analyst": report}}
