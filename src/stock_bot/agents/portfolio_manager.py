"""Portfolio manager: synthesizes everything into concrete, sized trade decisions."""

import json

from stock_bot.agents.llm import invoke_structured
from stock_bot.agents.state import HedgeFundState, PortfolioDecision, RiskAssessment
from stock_bot.config import get_config


def max_additional_shares(
    equity: float,
    cash: float,
    positions: dict,
    last_closes: dict[str, float],
    cap_pct: float,
) -> dict[str, int]:
    """Deterministic per-ticker ceiling on NEW shares purchasable under the position cap.

    The LLM cannot be trusted with integer-share arithmetic (it repeatedly proposed adds
    that breached the cap once existing holdings were counted), so we compute the exact
    headroom here: (equity * cap - existing position value, bounded by cash) / price.
    """
    out: dict[str, int] = {}
    if equity <= 0:
        return out
    cap_value = equity * cap_pct / 100
    for ticker, price in last_closes.items():
        if not price or price <= 0:
            out[ticker] = 0
            continue
        existing = float((positions.get(ticker) or {}).get("market_value", 0.0))
        headroom = min(cap_value - existing, cash)
        out[ticker] = max(int(headroom // price), 0)
    return out


def _effective_cap_pct(risk: RiskAssessment | None) -> float:
    cap = get_config().risk.max_position_pct
    if risk and risk.max_position_pct_override is not None:
        cap = min(cap, risk.max_position_pct_override)
    return cap

PM_PROMPT = """You are the portfolio manager at a hedge fund. Synthesize the analyst
signals, the bull/bear debate, and the risk manager's assessment into concrete decisions.

Decision rules:
- Only trade tickers from the provided watchlist. Never touch a ticker the risk manager
  vetoed (hold it or exit it if it's a currently held position and you agree with the veto).
- action="buy": size in whole shares using last_closes and the position cap
  (max_position_pct of equity, or the risk manager's tighter override). Scale size with
  conviction — half-size positions for moderate conviction are fine. Respect available cash.
- max_additional_shares (when provided) is the precomputed HARD ceiling on new shares per
  ticker under the position cap, already accounting for what is currently held. Never
  propose a buy above it. If it is 0, the position is already at the cap — do not propose
  a buy for that ticker (use hold, and say the cap is why). The ceilings each assume full
  cash could go to that one ticker, so across MULTIPLE buys also stay within total cash.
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
    portfolio = state.get("portfolio") or {}
    sizing = None
    if portfolio.get("equity"):
        sizing = max_additional_shares(
            portfolio["equity"],
            portfolio.get("cash", 0.0),
            portfolio.get("positions", {}),
            md.get("last_closes", {}),
            _effective_cap_pct(risk),
        )
    payload = {
        "watchlist": state["tickers"],
        "last_closes": md.get("last_closes", {}),
        "max_additional_shares": sizing,
        "effective_position_cap_pct": _effective_cap_pct(risk),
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
