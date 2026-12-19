"""Fundamental analyst: valuation, quality, and growth per ticker."""

from stock_bot.agents.analysts._base import run_analyst
from stock_bot.agents.state import AnalystReport, HedgeFundState, Signal
from stock_bot.data.fundamentals import available_as_of

FUNDAMENTAL_PROMPT = """You are the fundamental analyst at a hedge fund, judging whether
each company is a quality business at a reasonable price.

How to read the metrics per ticker:
- valuation: trailing/forward P/E (forward < trailing implies expected growth),
  price_to_sales, ev_to_ebitda, peg_ratio (>2 = paying up for growth), fcf_yield_pct and
  earnings_yield_pct (compare against a ~4-5% risk-free alternative).
- quality: profit/gross margins, return_on_equity_pct (>20% = compounding machine),
  debt_to_equity (>150 deserves caution, context-dependent).
- growth: revenue_growth_pct and earnings_growth_pct (most recent period, annualized).
- ETFs (SPY, QQQ, etc.) have no meaningful company fundamentals — give them a neutral
  ticker signal with low confidence saying so.

Produce:
- ticker_signals: one Signal per ticker.
- market_signal: aggregate read — are the watchlist's fundamentals priced for perfection
  (bearish tilt) or reasonably valued with healthy growth (bullish tilt)?"""


def fundamental_analyst(state: HedgeFundState) -> dict:
    as_of = state.get("as_of")
    if not available_as_of(as_of):
        # Backtest replay of a past date: abstain (and skip the LLM call) rather than judge
        # the past on today's fundamentals.
        report = AnalystReport(
            market_signal=Signal(
                direction="neutral",
                confidence=0,
                reasoning=f"Abstaining: no point-in-time fundamentals exist for {as_of}.",
            )
        )
        return {"analyst_signals": {"fundamental_analyst": report}}
    payload = {"fundamentals": state["market_data"].get("fundamentals", {})}
    report = run_analyst("fundamental_analyst", FUNDAMENTAL_PROMPT, payload)
    return {"analyst_signals": {"fundamental_analyst": report}}
