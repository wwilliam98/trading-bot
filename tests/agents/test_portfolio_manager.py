"""Deterministic PM sizing: trimmed buys must always clear the hard risk checks."""

import random

from stock_bot.agents.portfolio_manager import fit_buys_to_budget, max_additional_shares
from stock_bot.agents.state import RiskAssessment, TradeDecision
from stock_bot.config import RiskConfig
from stock_bot.execution.portfolio import PortfolioState, Position
from stock_bot.execution.risk_limits import apply_risk_limits

LIMITS = RiskConfig(
    max_position_pct=10,
    max_total_exposure_pct=90,
    max_orders_per_day=10,
    allow_shorting=False,
    max_drawdown_pct=20,
    min_confidence=60,
)
PRICES = {"AAPL": 200.0, "MSFT": 400.0, "NVDA": 100.0, "JPM": 325.0}


def _buy(ticker: str, qty: int, confidence: int = 80) -> TradeDecision:
    return TradeDecision(
        ticker=ticker, action="buy", quantity=qty, confidence=confidence, reasoning="r"
    )


def _held(market_value: float, price: float = 100.0) -> Position:
    return Position(quantity=market_value / price, avg_entry_price=price, market_value=market_value)


def _sized_and_checked(decisions, portfolio: PortfolioState, risk=None):
    """Run the PM's deterministic sizing on the state dict, then the real hard checks."""
    vetoed = set(risk.vetoed_tickers) if risk else set()
    sized = fit_buys_to_budget(
        decisions, portfolio.to_state_dict(), PRICES, LIMITS, LIMITS.max_position_pct, vetoed
    )
    return sized, apply_risk_limits(sized, portfolio, LIMITS, PRICES, risk_assessment=risk)


def test_buys_that_together_overdraw_cash_are_trimmed_to_fit():
    # 18k cash; each buy is under its own ceiling but together they need 18.6k.
    portfolio = PortfolioState(equity=100_000, cash=18_000, positions={"SPY": _held(10_000)})
    decisions = [_buy("AAPL", 45, 70), _buy("MSFT", 24, 90), _buy("NVDA", 0, 50)]
    old = apply_risk_limits(decisions, portfolio, LIMITS, PRICES)
    assert "insufficient cash" in old.rejected[0][1]  # what the hard checks did before

    sized, result = _sized_and_checked(decisions, portfolio)
    assert sized[1] is decisions[1]  # highest confidence is funded in full (9.6k)
    assert sized[0].quantity == 41  # the remaining 8.4k, less a cent, / 200
    assert "Sized down from 45 to 41 shares to fit available cash" in sized[0].reasoning
    assert sized[2] is decisions[2]  # zero-quantity decision passes through untouched
    assert not result.rejected and len(result.approved) == 2


def test_total_exposure_cap_binds_before_cash():
    # 85k already long, 90% cap -> only 5k of room although 15k is in cash.
    portfolio = PortfolioState(
        equity=100_000,
        cash=15_000,
        positions={"SPY": _held(45_000), "QQQ": _held(40_000)},
    )
    sized, result = _sized_and_checked([_buy("AAPL", 40)], portfolio)
    assert sized[0].quantity == 24  # floor(4,999.99 / 200)
    assert "total exposure cap" in sized[0].reasoning
    assert not result.rejected


def test_repeat_buys_of_one_ticker_share_its_position_cap():
    portfolio = PortfolioState(equity=100_000, cash=100_000)
    sized, result = _sized_and_checked([_buy("NVDA", 60, 90), _buy("NVDA", 60, 80)], portfolio)
    assert sized[0].quantity == 60
    assert sized[1].quantity == 39  # 10k cap - 6k already bought this run
    assert sum(d.quantity for d in result.approved) * PRICES["NVDA"] <= 10_000


def test_rejected_buys_use_no_budget_and_keep_their_rejection_reason():
    portfolio = PortfolioState(equity=100_000, cash=10_000)
    risk = RiskAssessment(market_risk_level="moderate", vetoed_tickers={"MSFT": "earnings"})
    decisions = [
        _buy("MSFT", 25, 95),  # vetoed: must not eat the cash
        _buy("JPM", 30, 40),  # below min_confidence
        _buy("AAPL", 50, 70),
    ]
    sized, result = _sized_and_checked(decisions, portfolio, risk)
    assert sized[0] is decisions[0] and sized[1] is decisions[1]
    assert sized[2].quantity == 49  # all 10k (less a cent) went to the one valid buy
    reasons = {d.ticker: r for d, r in result.rejected}
    assert "vetoed" in reasons["MSFT"] and "confidence" in reasons["JPM"]
    assert [d.ticker for d in result.approved] == ["AAPL"]


def test_buy_with_no_room_for_one_share_becomes_a_hold():
    portfolio = PortfolioState(equity=100_000, cash=50, positions={})
    sized, result = _sized_and_checked([_buy("AAPL", 10)], portfolio)
    assert (sized[0].action, sized[0].quantity) == ("hold", 0)
    assert "no room for even one share under available cash" in sized[0].reasoning
    assert not result.approved and not result.rejected


def test_repeat_buy_with_no_room_left_becomes_a_hold():
    # 99 NVDA shares fill the 10k cap, so the second buy has no room and is not sent on.
    portfolio = PortfolioState(equity=100_000, cash=100_000)
    sized, result = _sized_and_checked([_buy("NVDA", 100, 90), _buy("NVDA", 60, 80)], portfolio)
    assert sized[0].quantity == 99
    assert (sized[1].action, sized[1].quantity) == ("hold", 0)
    assert [d.quantity for d in result.approved] == [99]


def _rotation(sell_confidence: int):
    # 89.5k long under a 90% exposure cap: 500 of room until the AAPL sale frees 10k.
    portfolio = PortfolioState(
        equity=100_000,
        cash=10_500,
        positions={"AAPL": _held(10_000, price=200.0), "SPY": _held(79_500)},
    )
    sell = TradeDecision(
        ticker="AAPL", action="sell", quantity=50, confidence=sell_confidence, reasoning="r"
    )
    return _sized_and_checked([sell, _buy("MSFT", 20, 80)], portfolio)


def test_sell_ranked_above_a_buy_funds_it():
    sized, result = _rotation(sell_confidence=90)
    assert sized[1].quantity == 20
    assert not result.rejected and len(result.approved) == 2


def test_sell_ranked_below_a_buy_does_not_fund_it():
    # The hard checks spend in confidence order, so the sale's cash arrives too late.
    sized, result = _rotation(sell_confidence=70)
    assert sized[1].quantity == 1  # floor((500 - slack) / 400)
    assert not result.rejected and len(result.approved) == 2


def test_drawdown_breaker_leaves_decisions_alone():
    portfolio = PortfolioState(equity=100_000, cash=5_000, drawdown_pct=25)
    decisions = [_buy("AAPL", 100)]
    sized, result = _sized_and_checked(decisions, portfolio)
    assert sized[0] is decisions[0]
    assert "drawdown" in result.rejected[0][1]


def test_exact_fit_survives_cent_rounding_of_the_state_dict():
    # True holding 9,000.004 rounds to 9,000.00 in the state dict. Sizing to exactly the
    # rounded headroom (10 x 100 = 1,000) would breach the true cap by 0.004.
    portfolio = PortfolioState(equity=100_000, cash=50_000, positions={"NVDA": _held(9_000.004)})
    sized, result = _sized_and_checked([_buy("NVDA", 10)], portfolio)
    assert sized[0].quantity == 9
    assert not result.rejected


def test_non_finite_prices_get_no_ceiling_and_fund_nothing():
    ceilings = max_additional_shares(
        100_000, 50_000, {}, {"AAPL": float("nan"), "MSFT": float("inf")}, cap_pct=10
    )
    assert ceilings == {"AAPL": 0, "MSFT": 0}

    # An inf-priced sell ranked first must not count as freeing cash for the buy after it.
    portfolio = PortfolioState(
        equity=100_000,
        cash=1_000,
        positions={"AAPL": _held(2_000, price=200.0), "SPY": _held(50_000)},
    )
    prices = {**PRICES, "AAPL": float("inf")}
    sell = TradeDecision(ticker="AAPL", action="sell", quantity=10, confidence=95, reasoning="r")
    decisions = [sell, _buy("NVDA", 50, 80)]
    sized = fit_buys_to_budget(decisions, portfolio.to_state_dict(), prices, LIMITS, 10)
    assert sized[1].quantity == 9  # only the real 1k of cash, less slack
    result = apply_risk_limits(sized, portfolio, LIMITS, prices)
    assert [d.ticker for d in result.approved] == ["NVDA"]
    assert result.rejected[0][1] == "no reliable price available"


def test_max_additional_shares_respects_exposure_cap():
    result = max_additional_shares(
        equity=100_000,
        cash=15_000,
        positions={"SPY": {"market_value": 85_000.0}},
        last_closes={"AAPL": 200.0},
        cap_pct=10,
        max_exposure_pct=90,
    )
    assert result["AAPL"] == 24  # 5k of exposure room, not 10k of cap or 15k of cash


def test_sized_decisions_never_fail_a_size_check_or_breach_a_position_cap():
    """Randomized: whatever the PM proposes, nothing sized is rejected for its size."""
    rng = random.Random(42)
    size_reasons = ("of equity, cap is", "total exposure", "insufficient cash")
    tickers = sorted(PRICES)
    trimmed = 0
    for _ in range(1000):
        equity = rng.uniform(20_000, 200_000)
        positions = {
            t: _held(rng.uniform(1, equity * 0.12), PRICES[t])
            for t in rng.sample(tickers, rng.randint(0, 4))
        }
        long_value = sum(p.market_value for p in positions.values())
        portfolio = PortfolioState(
            equity=equity,
            cash=max(equity - long_value, 0) * rng.uniform(0, 1),
            positions=positions,
        )
        decisions = []
        for _ in range(rng.randint(1, 6)):
            ticker = rng.choice(tickers)
            if ticker in positions and rng.random() < 0.3:
                held = int(positions[ticker].quantity)
                decisions.append(
                    TradeDecision(
                        ticker=ticker,
                        action="sell",
                        quantity=rng.randint(0, held) if held else 0,
                        confidence=rng.randint(60, 100),
                        reasoning="r",
                    )
                )
            else:
                decisions.append(_buy(ticker, rng.randint(1, 120), rng.randint(60, 100)))
        sized, result = _sized_and_checked(decisions, portfolio)
        for original, new in zip(decisions, sized, strict=True):
            assert new.quantity <= original.quantity
            assert new.action in (original.action, "hold")
            trimmed += new.quantity < original.quantity
        for _, reason in result.rejected:
            assert not any(s in reason for s in size_reasons), reason
        for ticker in tickers:
            existing = positions[ticker].market_value if ticker in positions else 0.0
            added = sum(
                d.quantity * PRICES[ticker]
                for d in result.approved
                if d.ticker == ticker and d.action == "buy"
            )
            assert not added or existing + added <= equity * LIMITS.max_position_pct / 100
    assert trimmed > 200  # the scenarios really exercise trimming


def test_pm_node_sizes_the_llm_decision_before_it_leaves_the_node(monkeypatch):
    """The node hands the LLM a buy budget and returns decisions already sized to fit."""
    import json

    from stock_bot.agents import portfolio_manager as pm
    from stock_bot.agents.state import PortfolioDecision
    from stock_bot.config import AppConfig

    monkeypatch.setattr(pm, "get_config", lambda: AppConfig(risk=LIMITS))
    seen: dict = {}

    def fake_llm(agent, schema, messages):
        seen.update(json.loads(messages[1][1]))
        return PortfolioDecision(
            market_stance="bullish",
            decisions=[_buy("MSFT", 24, 90), _buy("AAPL", 45, 70)],
        )

    monkeypatch.setattr(pm, "invoke_structured", fake_llm)
    portfolio = PortfolioState(equity=100_000, cash=18_000, positions={"SPY": _held(10_000)})
    out = pm.portfolio_manager(
        {
            "tickers": ["MSFT", "AAPL"],
            "market_data": {"last_closes": PRICES},
            "portfolio": portfolio.to_state_dict(),
        }
    )
    assert seen["buy_budget"] == 18_000
    assert seen["max_additional_shares"]["AAPL"] == 49
    decisions = out["portfolio_decision"].decisions
    assert [d.quantity for d in decisions] == [24, 41]
    result = apply_risk_limits(decisions, portfolio, LIMITS, PRICES)
    assert not result.rejected and len(result.approved) == 2


def test_sell_of_vetoed_holding_funds_later_buys():
    # The vetoed AAPL sell passes the hard checks, so its proceeds count for the NVDA buy.
    risk = RiskAssessment(market_risk_level="moderate", vetoed_tickers={"AAPL": "earnings"})
    held = {"AAPL": Position(quantity=10, avg_entry_price=200, market_value=2_000)}
    portfolio = PortfolioState(equity=100_000, cash=0, positions=held)
    sell = TradeDecision(ticker="AAPL", action="sell", quantity=10, confidence=90, reasoning="exit")
    sized, result = _sized_and_checked([sell, _buy("NVDA", 20, 80)], portfolio, risk)
    assert sized[1].quantity == 19  # 2k of proceeds, less rounding slack, / 100
    assert not result.rejected and len(result.approved) == 2
