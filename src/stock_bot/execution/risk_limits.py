"""Hard risk checks applied to every LLM trade decision. These are code, not prompts.

Safety invariant: the LLM proposes, this module disposes. Never weaken or bypass a check
here without an explicit user request (see .claude/rules/trading-safety.md).
"""

import math
from dataclasses import dataclass, field

from stock_bot.agents.state import RiskAssessment, TradeDecision
from stock_bot.config import RiskConfig
from stock_bot.execution.portfolio import PortfolioState


@dataclass
class RiskCheckResult:
    approved: list[TradeDecision] = field(default_factory=list)
    rejected: list[tuple[TradeDecision, str]] = field(default_factory=list)


def apply_risk_limits(
    decisions: list[TradeDecision],
    portfolio: PortfolioState,
    limits: RiskConfig,
    last_closes: dict[str, float],
    risk_assessment: RiskAssessment | None = None,
    orders_already_today: int = 0,
    blocked_buys: dict[str, str] | None = None,
) -> RiskCheckResult:
    """Filter LLM decisions through every hard limit; returns approved + rejected(reason).

    `blocked_buys` ({ticker: reason}) refuses buys only, e.g. a re-buy cooldown after a stop.
    """
    result = RiskCheckResult()
    position_cap_pct = limits.max_position_pct
    if risk_assessment and risk_assessment.max_position_pct_override is not None:
        position_cap_pct = min(position_cap_pct, risk_assessment.max_position_pct_override)

    projected_cash = portfolio.cash
    projected_long_value = sum(
        p.market_value for p in portfolio.positions.values() if p.market_value > 0
    )
    order_budget = max(limits.max_orders_per_day - orders_already_today, 0)
    # Per-ticker totals already approved this run, so repeat orders for one ticker are checked
    # together: buys against the position cap, sells against the shares actually held.
    bought_value: dict[str, float] = {}
    sold_qty: dict[str, int] = {}

    actionable = [d for d in decisions if d.action != "hold" and d.quantity > 0]
    # Highest conviction first so the daily order budget goes to the best ideas.
    for decision in sorted(actionable, key=lambda d: d.confidence, reverse=True):
        reason = None
        if decision.action == "buy" and blocked_buys and decision.ticker in blocked_buys:
            reason = blocked_buys[decision.ticker]
        reason = reason or _check_one(
            decision,
            portfolio,
            limits,
            last_closes,
            risk_assessment,
            position_cap_pct,
            projected_cash,
            projected_long_value,
            bought_value.get(decision.ticker, 0.0),
            sold_qty.get(decision.ticker, 0),
        )
        if reason is None and len(result.approved) >= order_budget:
            reason = f"daily order budget exhausted ({limits.max_orders_per_day}/day)"
        if reason:
            result.rejected.append((decision, reason))
            continue
        price = last_closes[decision.ticker]
        if decision.action == "buy":
            projected_cash -= price * decision.quantity
            projected_long_value += price * decision.quantity
            bought_value[decision.ticker] = bought_value.get(decision.ticker, 0.0) + (
                price * decision.quantity
            )
        else:
            projected_cash += price * decision.quantity
            projected_long_value -= min(price * decision.quantity, projected_long_value)
            sold_qty[decision.ticker] = sold_qty.get(decision.ticker, 0) + decision.quantity
        result.approved.append(decision)
    return result


def _check_one(
    decision: TradeDecision,
    portfolio: PortfolioState,
    limits: RiskConfig,
    last_closes: dict[str, float],
    risk_assessment: RiskAssessment | None,
    position_cap_pct: float,
    projected_cash: float,
    projected_long_value: float,
    bought_this_run: float,
    sold_this_run: int,
) -> str | None:
    """Return a rejection reason, or None if the decision passes every check."""
    ticker = decision.ticker

    if decision.confidence < limits.min_confidence:
        return f"confidence {decision.confidence} below minimum {limits.min_confidence}"
    # A veto refuses new exposure only. Exiting a vetoed holding must stay possible.
    if decision.action == "buy" and risk_assessment and ticker in risk_assessment.vetoed_tickers:
        return f"vetoed by risk manager: {risk_assessment.vetoed_tickers[ticker]}"
    price = last_closes.get(ticker)
    # NaN slips past `<= 0` and every later comparison, then poisons the projected totals.
    if price is None or not math.isfinite(price) or price <= 0:
        return "no reliable price available"

    held = portfolio.positions.get(ticker)

    if decision.action == "sell":
        if held is None or held.quantity <= 0:
            return "sell rejected: no long position held" + (
                "" if limits.allow_shorting else " (shorting disabled)"
            )
        remaining = held.quantity - sold_this_run
        if decision.quantity > remaining:
            if sold_this_run:
                return (
                    f"sell of {decision.quantity} exceeds the {remaining:g} shares left after "
                    f"{sold_this_run} already sold this run (no shorting)"
                )
            return f"sell of {decision.quantity} exceeds held {held.quantity:g} shares"
        return None

    # Buys.
    if portfolio.drawdown_pct is not None and portfolio.drawdown_pct >= limits.max_drawdown_pct:
        return (
            f"drawdown circuit breaker: account down {portfolio.drawdown_pct:.1f}% "
            f">= {limits.max_drawdown_pct}% — no new buys"
        )
    order_value = price * decision.quantity
    existing_value = (held.market_value if held else 0.0) + bought_this_run
    cap_value = portfolio.equity * position_cap_pct / 100
    if existing_value + order_value > cap_value:
        return (
            f"position would be {(existing_value + order_value) / portfolio.equity * 100:.1f}% "
            f"of equity, cap is {position_cap_pct:.1f}%"
        )
    exposure_cap_value = portfolio.equity * limits.max_total_exposure_pct / 100
    if projected_long_value + order_value > exposure_cap_value:
        return (
            f"total exposure would exceed {limits.max_total_exposure_pct:.0f}% of equity"
        )
    if order_value > projected_cash:
        return f"insufficient cash: order needs {order_value:,.0f}, have {projected_cash:,.0f}"
    return None
