"""Portfolio manager: synthesizes everything into concrete, sized trade decisions."""

import json
import math
from collections.abc import Collection

from stock_bot.agents.llm import invoke_structured
from stock_bot.agents.state import (
    HedgeFundState,
    PortfolioDecision,
    RiskAssessment,
    TradeDecision,
)
from stock_bot.config import RiskConfig, get_config


def _rounding_slack(positions: dict) -> float:
    """Money margin covering the cent rounding of equity, cash and each position value.

    Portfolio state dicts round money to cents, so the true headroom can be a fraction of a
    cent per figure smaller than it looks here; an exact-fit order would then fail the hard
    check by that fraction.
    """
    return 0.005 * (len(positions) + 2)


def _long_value(positions: dict) -> float:
    """Total long market value, counted the same way as the hard exposure check."""
    values = (float((p or {}).get("market_value", 0.0)) for p in positions.values())
    return sum(v for v in values if v > 0)


def _buy_budget(equity: float, cash: float, positions: dict, max_exposure_pct: float) -> float:
    """Money available for new buys: cash, bounded by the room left under the exposure cap."""
    return min(cash, equity * max_exposure_pct / 100 - _long_value(positions))


def _whole_shares(budget: float, price: float, slack: float) -> int:
    return max(int((budget - slack) // price), 0)


def max_additional_shares(
    equity: float,
    cash: float,
    positions: dict,
    last_closes: dict[str, float],
    cap_pct: float,
    max_exposure_pct: float | None = None,
) -> dict[str, int]:
    """Deterministic per-ticker ceiling on NEW shares purchasable under the position cap.

    The LLM cannot be trusted with integer-share arithmetic (it repeatedly proposed adds
    that breached the cap once existing holdings were counted), so we compute the exact
    headroom here: min(equity * cap - existing position value, total-exposure headroom,
    cash) / price.
    """
    out: dict[str, int] = {}
    if equity <= 0:
        return out
    cap_value = equity * cap_pct / 100
    slack = _rounding_slack(positions)
    budget = cash
    if max_exposure_pct is not None:
        budget = _buy_budget(equity, cash, positions, max_exposure_pct)
    for ticker, price in last_closes.items():
        if not price or not math.isfinite(price) or price <= 0:
            out[ticker] = 0
            continue
        existing = float((positions.get(ticker) or {}).get("market_value", 0.0))
        out[ticker] = _whole_shares(min(cap_value - existing, budget), price, slack)
    return out


def fit_buys_to_budget(
    decisions: list[TradeDecision],
    portfolio: dict,
    last_closes: dict[str, float],
    limits: RiskConfig,
    cap_pct: float,
    vetoed: set[str] | frozenset[str] = frozenset(),
) -> list[TradeDecision]:
    """Trim buy quantities so the PM's buys fit cash, the exposure cap and the position cap.

    The per-ticker ceilings each assume the whole budget goes to one ticker, so several buys
    that are individually fine can together overdraw cash or total exposure, and the hard
    checks then reject them outright. This walks the decisions the way those checks do,
    highest confidence first, and spends the budget in that order. Proceeds of a sell that
    will pass the hard sell checks count for the buys after it, as they do there. A buy is
    only ever made smaller, never larger; one with no room for even a single share becomes a
    hold. Sells pass through untouched. Buys the hard checks will reject anyway (low
    confidence, vetoed, no price, drawdown breaker) are left as they are and use no budget.
    """
    equity = float(portfolio.get("equity") or 0.0)
    drawdown = portfolio.get("drawdown_pct")
    if equity <= 0 or (drawdown is not None and drawdown >= limits.max_drawdown_pct):
        return list(decisions)
    positions = portfolio.get("positions") or {}
    slack = _rounding_slack(positions)
    cash = float(portfolio.get("cash") or 0.0)
    long_value = _long_value(positions)
    exposure_cap = equity * limits.max_total_exposure_pct / 100
    cap_value = equity * cap_pct / 100
    bought: dict[str, float] = {}
    sold: dict[str, int] = {}

    def passes_checks(d: TradeDecision) -> bool:
        return (
            d.confidence >= limits.min_confidence
            and (d.action != "buy" or d.ticker not in vetoed)
            and math.isfinite(last_closes.get(d.ticker) or 0)
            and (last_closes.get(d.ticker) or 0) > 0
        )

    sized = list(decisions)
    actionable = [i for i, d in enumerate(decisions) if d.action != "hold" and d.quantity > 0]
    for i in sorted(actionable, key=lambda i: decisions[i].confidence, reverse=True):
        decision = decisions[i]
        if not passes_checks(decision):
            continue
        ticker = decision.ticker
        price = last_closes[ticker]
        held = positions.get(ticker) or {}
        if decision.action == "sell":
            available = float(held.get("quantity", 0.0)) - sold.get(ticker, 0)
            if 0 < decision.quantity <= available:
                sold[ticker] = sold.get(ticker, 0) + decision.quantity
                cash += price * decision.quantity
                long_value -= min(price * decision.quantity, long_value)
            continue
        existing = float(held.get("market_value", 0.0))
        room = {
            "the position cap": cap_value - existing - bought.get(ticker, 0.0),
            "the total exposure cap": exposure_cap - long_value,
            "available cash": cash,
        }
        binding = min(room, key=room.__getitem__)
        fits = _whole_shares(room[binding], price, slack)
        if fits == 0:
            sized[i] = decision.model_copy(
                update={
                    "action": "hold",
                    "quantity": 0,
                    "reasoning": f"{decision.reasoning} [Not bought: no room for even one "
                    f"share under {binding}.]",
                }
            )
            continue
        if decision.quantity > fits:
            sized[i] = decision.model_copy(
                update={
                    "quantity": fits,
                    "reasoning": f"{decision.reasoning} [Sized down from {decision.quantity} "
                    f"to {fits} shares to fit {binding}.]",
                }
            )
        spent = price * sized[i].quantity
        cash -= spent
        long_value += spent
        bought[ticker] = bought.get(ticker, 0.0) + spent
    return sized


def size_decision(
    decision: PortfolioDecision,
    portfolio: dict,
    last_closes: dict[str, float],
    risk: RiskAssessment | None,
    blocked_buys: Collection[str] = (),
) -> PortfolioDecision:
    """The PM decision with its buys sized to fit the given account snapshot.

    `blocked_buys` are tickers whose buys the hard checks will refuse (re-buy cooldown), so
    they use no budget, like vetoed ones.
    """
    if not portfolio.get("equity"):
        return decision
    vetoed = (set(risk.vetoed_tickers) if risk else set()) | set(blocked_buys)
    sized = fit_buys_to_budget(
        decision.decisions,
        portfolio,
        last_closes,
        get_config().risk,
        _effective_cap_pct(risk),
        vetoed,
    )
    return decision.model_copy(update={"decisions": sized})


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
  ticker under the position cap and the total exposure cap, already accounting for what is
  currently held. Never propose a buy above it. If it is 0, there is no room for that
  ticker — do not propose a buy for it (use hold, and say which cap is why). The ceilings
  each assume the whole buy_budget could go to that one ticker, so across MULTIPLE buys
  stay within buy_budget in total (a sell you rank above a buy frees cash for it). If your
  buys together exceed the budget, they are filled in order of confidence and the
  lower-confidence ones are sized down, so make confidence reflect which ideas you want
  funded first.
- action="sell": only for currently held positions, quantity <= held shares (no shorting).
- limits.exits are hard exit rules the code applies after you decide (stop-loss, trailing
  stop, take-profit and "too stretched" trims on held positions). They replace your call for
  any ticker they fire on. You don't need to copy them, and you may still sell earlier.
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
    limits = get_config().risk
    cap_pct = _effective_cap_pct(risk)
    last_closes = md.get("last_closes", {})
    sizing = None
    buy_budget = None
    if portfolio.get("equity"):
        equity = portfolio["equity"]
        cash = portfolio.get("cash", 0.0)
        positions = portfolio.get("positions", {})
        max_exposure = limits.max_total_exposure_pct
        sizing = max_additional_shares(equity, cash, positions, last_closes, cap_pct, max_exposure)
        buy_budget = round(max(_buy_budget(equity, cash, positions, max_exposure), 0.0), 2)
    payload = {
        "watchlist": state["tickers"],
        "last_closes": last_closes,
        "max_additional_shares": sizing,
        "buy_budget": buy_budget,
        "effective_position_cap_pct": cap_pct,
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
        "limits": limits.model_dump(),
    }
    decision = invoke_structured(
        "portfolio_manager",
        PortfolioDecision,
        [("system", PM_PROMPT), ("human", json.dumps(payload, indent=1, default=str))],
    )
    return {"portfolio_decision": size_decision(decision, portfolio, last_closes, risk)}
