"""Hard risk-limit tests — the safety net under the LLM. Keep these strict."""

from stock_bot.agents.state import RiskAssessment, TradeDecision
from stock_bot.config import RiskConfig
from stock_bot.execution.portfolio import PortfolioState, Position, drawdown_from_peak
from stock_bot.execution.risk_limits import apply_risk_limits

LIMITS = RiskConfig(
    max_position_pct=10,
    max_total_exposure_pct=90,
    max_orders_per_day=10,
    allow_shorting=False,
    max_drawdown_pct=20,
    min_confidence=60,
)
PRICES = {"AAPL": 200.0, "MSFT": 400.0, "NVDA": 100.0}


def _portfolio(cash=100_000.0, equity=100_000.0, positions=None, drawdown=None):
    return PortfolioState(
        equity=equity, cash=cash, positions=positions or {}, drawdown_pct=drawdown
    )


def _buy(ticker="AAPL", qty=10, confidence=80):
    return TradeDecision(
        ticker=ticker, action="buy", quantity=qty, confidence=confidence, reasoning="t"
    )


def _sell(ticker="AAPL", qty=10, confidence=80):
    return TradeDecision(
        ticker=ticker, action="sell", quantity=qty, confidence=confidence, reasoning="t"
    )


def test_approves_reasonable_buy():
    result = apply_risk_limits([_buy(qty=10)], _portfolio(), LIMITS, PRICES)
    assert len(result.approved) == 1 and not result.rejected


def test_rejects_low_confidence():
    result = apply_risk_limits([_buy(confidence=40)], _portfolio(), LIMITS, PRICES)
    assert not result.approved
    assert "confidence" in result.rejected[0][1]


def test_rejects_position_cap_breach():
    result = apply_risk_limits([_buy(qty=100)], _portfolio(), LIMITS, PRICES)  # 20k > 10%
    assert not result.approved
    assert "cap is 10.0%" in result.rejected[0][1]


def test_position_cap_counts_existing_position():
    held = {"AAPL": Position(quantity=40, avg_entry_price=150, market_value=8_000)}
    result = apply_risk_limits(
        [_buy(qty=20)], _portfolio(positions=held), LIMITS, PRICES  # 8k + 4k > 10k cap
    )
    assert not result.approved


def test_rejects_sell_without_position_no_shorting():
    result = apply_risk_limits([_sell()], _portfolio(), LIMITS, PRICES)
    assert not result.approved
    assert "shorting disabled" in result.rejected[0][1]


def test_rejects_oversized_sell():
    held = {"AAPL": Position(quantity=5, avg_entry_price=150, market_value=1_000)}
    result = apply_risk_limits([_sell(qty=10)], _portfolio(positions=held), LIMITS, PRICES)
    assert not result.approved


def test_allows_sell_up_to_held():
    held = {"AAPL": Position(quantity=10, avg_entry_price=150, market_value=2_000)}
    result = apply_risk_limits([_sell(qty=10)], _portfolio(positions=held), LIMITS, PRICES)
    assert len(result.approved) == 1


def test_drawdown_circuit_breaker_blocks_buys_not_sells():
    held = {"AAPL": Position(quantity=10, avg_entry_price=150, market_value=2_000)}
    portfolio = _portfolio(positions=held, drawdown=25.0)
    decisions = [_buy(ticker="MSFT", qty=5), _sell(qty=5)]
    result = apply_risk_limits(decisions, portfolio, LIMITS, PRICES)
    approved_actions = {d.action for d in result.approved}
    assert approved_actions == {"sell"}
    assert any("circuit breaker" in reason for _, reason in result.rejected)


def test_risk_manager_veto_respected():
    veto = RiskAssessment(
        market_risk_level="elevated", vetoed_tickers={"AAPL": "binary event"}, notes="n"
    )
    result = apply_risk_limits([_buy()], _portfolio(), LIMITS, PRICES, risk_assessment=veto)
    assert not result.approved
    assert "vetoed" in result.rejected[0][1]


def test_risk_manager_override_tightens_cap():
    tighter = RiskAssessment(
        market_risk_level="elevated", max_position_pct_override=2.0, notes="n"
    )
    result = apply_risk_limits(
        [_buy(qty=15)], _portfolio(), LIMITS, PRICES, risk_assessment=tighter  # 3k > 2%
    )
    assert not result.approved


def test_daily_order_budget_prefers_high_confidence():
    limits = RiskConfig(max_orders_per_day=1, min_confidence=60)
    decisions = [
        _buy(ticker="NVDA", qty=5, confidence=65),
        _buy(ticker="AAPL", qty=5, confidence=90),
    ]
    result = apply_risk_limits(decisions, _portfolio(), limits, PRICES)
    assert [d.ticker for d in result.approved] == ["AAPL"]
    assert "budget" in result.rejected[0][1]


def test_insufficient_cash_rejected():
    result = apply_risk_limits(
        [_buy(qty=40)], _portfolio(cash=1_000, equity=100_000), LIMITS, PRICES
    )
    assert not result.approved
    assert "insufficient cash" in result.rejected[0][1]


def test_total_exposure_cap():
    held = {"MSFT": Position(quantity=220, avg_entry_price=380, market_value=88_000)}
    result = apply_risk_limits(
        [_buy(ticker="NVDA", qty=50)], _portfolio(cash=12_000, positions=held), LIMITS, PRICES
    )
    assert not result.approved
    assert "exposure" in result.rejected[0][1]


def test_holds_and_zero_qty_ignored():
    hold = TradeDecision(ticker="AAPL", action="hold", quantity=0, confidence=90, reasoning="t")
    result = apply_risk_limits([hold], _portfolio(), LIMITS, PRICES)
    assert not result.approved and not result.rejected


def test_unknown_price_rejected():
    result = apply_risk_limits([_buy(ticker="ZZZZ")], _portfolio(), LIMITS, {})
    assert not result.approved


def test_drawdown_from_peak():
    assert drawdown_from_peak([100, 120, 90]) == 25.0
    assert drawdown_from_peak([100]) is None
    assert drawdown_from_peak([]) is None


def test_repeat_buys_of_one_ticker_share_the_position_cap():
    # Each 6k NVDA buy fits the 10k cap alone; together they would make a 12% position.
    decisions = [_buy(ticker="NVDA", qty=60, confidence=90), _buy(ticker="NVDA", qty=60)]
    result = apply_risk_limits(decisions, _portfolio(), LIMITS, PRICES)
    assert [d.quantity for d in result.approved] == [60]
    assert "position would be 12.0% of equity" in result.rejected[0][1]


def test_repeat_sells_cannot_go_net_short():
    held = {"AAPL": Position(quantity=100, avg_entry_price=150, market_value=20_000)}
    decisions = [_sell(qty=60, confidence=90), _sell(qty=60)]
    result = apply_risk_limits(decisions, _portfolio(positions=held), LIMITS, PRICES)
    assert [d.quantity for d in result.approved] == [60]
    assert "40 shares left after 60 already sold" in result.rejected[0][1]


def test_repeat_sells_up_to_the_holding_are_allowed():
    held = {"AAPL": Position(quantity=100, avg_entry_price=150, market_value=20_000)}
    decisions = [_sell(qty=60, confidence=90), _sell(qty=40)]
    result = apply_risk_limits(decisions, _portfolio(positions=held), LIMITS, PRICES)
    assert len(result.approved) == 2


def test_non_finite_prices_are_rejected_and_do_not_poison_later_checks():
    held = {"AAPL": Position(quantity=10, avg_entry_price=150, market_value=2_000)}
    prices = {**PRICES, "AAPL": float("nan"), "MSFT": float("inf")}
    decisions = [
        _sell(ticker="AAPL", qty=10, confidence=95),
        _buy(ticker="MSFT", qty=1, confidence=90),
        _buy(ticker="NVDA", qty=50, confidence=80),  # 5k: more than the 1k of cash
    ]
    result = apply_risk_limits(
        decisions, _portfolio(cash=1_000, positions=held), LIMITS, prices
    )
    reasons = {d.ticker: r for d, r in result.rejected}
    assert reasons["AAPL"] == reasons["MSFT"] == "no reliable price available"
    assert "insufficient cash" in reasons["NVDA"]
    assert not result.approved


def test_veto_blocks_buys_but_not_exiting_a_held_position():
    veto = RiskAssessment(
        market_risk_level="elevated", vetoed_tickers={"AAPL": "binary event"}, notes="n"
    )
    held = {"AAPL": Position(quantity=20, avg_entry_price=190, market_value=4_000)}
    result = apply_risk_limits(
        [_sell(qty=20)], _portfolio(positions=held), LIMITS, PRICES, risk_assessment=veto
    )
    assert len(result.approved) == 1 and not result.rejected


def test_blocked_buys_reject_buys_only():
    held = {"AAPL": Position(quantity=20, avg_entry_price=190, market_value=4_000)}
    blocked = {"AAPL": "re-buy cooldown: test"}
    result = apply_risk_limits(
        [_buy(qty=5), _sell(qty=5)], _portfolio(positions=held), LIMITS, PRICES,
        blocked_buys=blocked,
    )
    assert [d.action for d in result.approved] == ["sell"]
    assert result.rejected[0][1] == "re-buy cooldown: test"
