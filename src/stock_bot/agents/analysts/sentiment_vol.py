"""Sentiment & volatility analyst: fear/greed, the VIX complex, and news tone."""

from stock_bot.agents.analysts._base import run_analyst
from stock_bot.agents.state import HedgeFundState

SENTIMENT_PROMPT = """You are the sentiment and volatility analyst at a hedge fund. You
read crowd positioning and the options-implied risk picture, leaning contrarian at extremes.

How to read the metrics:
- volatility block: vix_last and vix_percentile_1y (level of fear), term_structure_vix_vix3m
  (>1 = backwardation = acute stress; contango = normal), vvix (vol-of-vol),
  implied_minus_realized (large positive = fear premium priced in; negative = complacency).
- fear_greed block: composite 0-100 with components. Extremes are contrarian: extreme fear
  (<25) has historically been a better time to add risk than extreme greed (>75).
- news: recent headlines for the watchlist. Weigh their overall tone (positive/negative
  surprises, guidance, litigation, product news) as part of your read; quote at most one
  short phrase.

This is a market-level role: produce market_signal only, leave ticker_signals empty.
Bullish = washed-out fear with stabilizing vol, or calm constructive tape without
complacency. Bearish = complacency (low percentile VIX + negative implied_minus_realized +
greed) or acute stress still building (backwardation, rising VVIX)."""


def sentiment_vol_analyst(state: HedgeFundState) -> dict:
    md = state["market_data"]
    payload = {
        "volatility": md.get("volatility", {}),
        "fear_greed": md.get("fear_greed", {}),
        "news": md.get("news", [])[:30],
    }
    report = run_analyst("sentiment_vol_analyst", SENTIMENT_PROMPT, payload)
    report.ticker_signals = {}
    return {"analyst_signals": {"sentiment_vol_analyst": report}}
