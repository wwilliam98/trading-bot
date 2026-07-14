"""Portfolio manager: synthesizes everything into concrete, sized trade decisions."""

import json

from stock_bot.agents.llm import invoke_structured
from stock_bot.agents.state import HedgeFundState, PortfolioDecision
from stock_bot.config import get_config

PM_PROMPT = """You are the portfolio manager at a hedge fund. Synthesize the analyst
signals, the bull/bear debate, and the risk manager's assessment into concrete decisions.

Decision rules:
- Only trade tickers from the provided watchlist. Never touch a ticker the risk manager
  vetoed (hold it or exit it if it's a currently held position and you agree with the veto).
- action="buy": size in whole shares using last_closes and the position cap
  (max_position_pct of equity, or the risk manager's tighter override). Scale size with
  conviction — half-size positions for moderate conviction are fine. Respect available cash.
- action="sell": only for currently held positions, quantity <= held shares (no shorting).
- action="hold": quantity 0 — use it to explicitly record why you're not acting.
- Prefer market orders; use limit orders only with a clear price rationale. For new buys,
  set stop_loss at a sensible technical level (e.g. below recent support / ~2 ATR).
- Skip trades where your conviction is below min_confidence — the execution layer will
  reject them anyway.
- You do not have to trade. In elevated/high risk regimes, doing less is a decision.

Be decisive and internally consistent: your market_stance, the debate winner, and your
trades should tell one coherent story.

Output completeness: ALWAYS populate market_stance (bullish/bearish/neutral) and summary —
they are required fields, not optional commentary."""


def portfolio_manager(state: HedgeFundState) -> dict:
    md = state["market_data"]
    risk = state.get("risk_assessment")
    payload = {
        "watchlist": state["tickers"],
        "last_closes": md.get("last_closes", {}),
        "analyst_signals": {
            name: {
                "market_signal": r.market_signal.model_dump(),
                "ticker_signals": {t: s.model_dump() for t, s in r.ticker_signals.items()},
            }
            for name, r in state.get("analyst_signals", {}).items()
        },
        "debate": [d.model_dump() for d in state.get("debate", [])],
        "risk_assessment": risk.model_dump() if risk else None,
        "current_portfolio": state.get("portfolio", {}),
        "limits": get_config().risk.model_dump(),
    }
    decision = invoke_structured(
        "portfolio_manager",
        PortfolioDecision,
        [("system", PM_PROMPT), ("human", json.dumps(payload, indent=1, default=str))],
    )
    return {"portfolio_decision": decision}
