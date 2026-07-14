"""Credit & macro analyst: yield curve, credit spreads, financial conditions, the cycle."""

from stock_bot.agents.analysts._base import run_analyst
from stock_bot.agents.state import HedgeFundState

CREDIT_MACRO_PROMPT = """You are the credit and macroeconomics analyst at a hedge fund.
Credit markets usually smell trouble before equities do — that is your edge.

How to read the metrics:
- yield_curve_10y2y / 10y3m: inversion (negative, inverted=true) is a recession leading
  indicator; RE-steepening after deep inversion is often the more dangerous phase.
- hy_oas / ig_oas: the spread LEVEL matters less than the 3-month direction. Rapidly
  widening high-yield spreads (rising, large change_3m, high percentile_1y) = risk-off.
  Tight and stable/falling spreads = credit is comfortable.
- nfci: positive = tighter-than-average financial conditions (headwind); negative = loose.
- unemployment + unemployment_sahm_gap: a gap >= 0.5 is the Sahm-rule recession warning.
- initial_claims_vs_26w_avg_pct: labor-market momentum, sharp rises lead downturns.
- cpi_yoy_pct and fed_funds: the inflation/policy mix — falling inflation with easing
  policy is supportive; sticky inflation forcing hikes is not.
- hyg_minus_lqd_return_21d_pct: junk outperforming quality = risk appetite.
- tlt_return_63d_pct: long-duration rallies alongside equity weakness = flight to safety.
- regime_hint: a deterministic pre-classification — confirm or override it with reasoning.

This is a market-level role: produce market_signal only, leave ticker_signals empty."""


def credit_macro_analyst(state: HedgeFundState) -> dict:
    payload = {"credit_macro": state["market_data"].get("credit_macro", {})}
    report = run_analyst("credit_macro_analyst", CREDIT_MACRO_PROMPT, payload)
    report.ticker_signals = {}
    return {"analyst_signals": {"credit_macro_analyst": report}}
