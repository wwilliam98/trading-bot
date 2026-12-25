"""Graph wiring and schema tests — no LLM calls, no network."""

import pytest
from pydantic import ValidationError

from stock_bot.agents.orchestrator import build_graph
from stock_bot.agents.state import AnalystReport, Signal, TradeDecision, merge_dicts

EXPECTED_NODES = {
    "market_context",
    "quant_analyst",
    "breadth_trend_analyst",
    "sentiment_vol_analyst",
    "credit_macro_analyst",
    "fundamental_analyst",
    "research_debate",
    "risk_manager",
    "portfolio_manager",
}


def test_graph_compiles_with_all_nodes():
    graph = build_graph()
    assert set(graph.get_graph().nodes) >= EXPECTED_NODES


def test_analysts_fan_out_and_in():
    edges = {(e.source, e.target) for e in build_graph().get_graph().edges}
    analysts = {n for n in EXPECTED_NODES if n.endswith("_analyst")}
    for analyst in analysts:
        assert ("market_context", analyst) in edges
        assert (analyst, "research_debate") in edges
    assert ("research_debate", "risk_manager") in edges
    assert ("risk_manager", "portfolio_manager") in edges


def test_merge_dicts_reducer():
    a = {"quant_analyst": 1}
    b = {"fundamental_analyst": 2}
    assert merge_dicts(a, b) == {"quant_analyst": 1, "fundamental_analyst": 2}


def test_signal_validation_bounds():
    with pytest.raises(ValidationError):
        Signal(direction="bullish", confidence=150, reasoning="x")
    with pytest.raises(ValidationError):
        Signal(direction="sideways", confidence=50, reasoning="x")


def test_trade_decision_rejects_negative_quantity():
    with pytest.raises(ValidationError):
        TradeDecision(
            ticker="AAPL", action="buy", quantity=-5, confidence=80, reasoning="x"
        )


def test_analyst_report_defaults():
    report = AnalystReport(
        market_signal=Signal(direction="neutral", confidence=50, reasoning="mixed")
    )
    assert report.ticker_signals == {}


def test_analyst_report_coerces_json_string_fields():
    # LLMs occasionally emit nested objects as JSON strings — schema must tolerate it.
    report = AnalystReport(
        market_signal='{"direction": "bearish", "confidence": 62, "reasoning": "r"}',
        ticker_signals='{"AAPL": {"direction": "bullish", "confidence": 70, "reasoning": "r"}}',
    )
    assert report.market_signal.direction == "bearish"
    assert report.ticker_signals["AAPL"].confidence == 70


def test_analyst_report_coerces_malformed_trailing_garbage():
    # Seen live: a valid JSON object followed by a stray extra brace / newline.
    report = AnalystReport(
        market_signal='{"direction": "bearish", "confidence": 60, "reasoning": "r"}}\n',
    )
    assert report.market_signal.direction == "bearish"


def test_debate_points_coerce_from_prose_string():
    from stock_bot.agents.state import DebateArgument

    arg = DebateArgument(
        stance="bear",
        argument="a",
        strongest_points="• Tight HY spreads can gap out\n- Breadth is fraying",
    )
    assert arg.strongest_points == ["Tight HY spreads can gap out", "Breadth is fraying"]


def test_portfolio_decision_tolerates_missing_stance():
    from stock_bot.agents.state import PortfolioDecision

    decision = PortfolioDecision(decisions=[])
    assert decision.market_stance is None
    assert decision.summary == ""


def test_max_additional_shares_sizing():
    from stock_bot.agents.portfolio_manager import max_additional_shares

    # Equity 100k, 7.5% cap = 7,500 per position.
    result = max_additional_shares(
        equity=100_000,
        cash=50_000,
        positions={"NVDA": {"market_value": 7_100.0}},  # only 400 of headroom left
        last_closes={"NVDA": 190.0, "JPM": 325.0, "ZERO": 0.0},
        cap_pct=7.5,
    )
    assert result["NVDA"] == 2  # floor(400 / 190)
    assert result["JPM"] == 23  # floor(7500 / 325) — no existing position
    assert result["ZERO"] == 0  # unpriceable -> no buys


def test_max_additional_shares_bounds():
    from stock_bot.agents.portfolio_manager import max_additional_shares

    # Position already over the cap -> 0, never negative.
    over = max_additional_shares(
        equity=100_000, cash=50_000,
        positions={"MU": {"market_value": 9_000.0}},
        last_closes={"MU": 900.0}, cap_pct=7.5,
    )
    assert over["MU"] == 0
    # Cash is the binding constraint when tighter than the cap headroom.
    tight_cash = max_additional_shares(
        equity=100_000, cash=500.0, positions={}, last_closes={"JPM": 325.0}, cap_pct=7.5,
    )
    assert tight_cash["JPM"] == 1  # floor(500 / 325), not floor(7500 / 325)
    # No equity information -> empty (caller omits the hint).
    assert max_additional_shares(0, 0, {}, {"A": 10.0}, 7.5) == {}


def test_enum_fields_normalize_case():
    signal = Signal(direction="BULLISH", confidence=70, reasoning="r")
    assert signal.direction == "bullish"
    decision = TradeDecision(
        ticker="AAPL", action="BUY", quantity=5, order_type="Market",
        confidence=80, reasoning="r",
    )
    assert decision.action == "buy"
    assert decision.order_type == "market"


def test_coercion_leaves_prose_strings_alone():
    # Regression: recursion must not JSON-parse prose fields. A reasoning string
    # starting with a digit ("358x P/E...") was being converted to the number 358.
    from stock_bot.agents.state import PortfolioDecision

    decision = PortfolioDecision(
        market_stance="neutral",
        decisions=[
            {
                "ticker": "TSLA",
                "action": "hold",
                "quantity": 0,
                "confidence": 20,
                "reasoning": "358x P/E and PEG 5.1 leave no margin of safety.",
            }
        ],
        summary="2 buys, 1 hold.",
    )
    assert decision.decisions[0].reasoning.startswith("358x")
    assert decision.summary == "2 buys, 1 hold."


def test_analyst_report_coerces_per_ticker_json_strings():
    # Each dict value arriving as its own JSON string must also be coerced.
    report = AnalystReport(
        market_signal={"direction": "neutral", "confidence": 50, "reasoning": "r"},
        ticker_signals={
            "MSFT": '{"direction": "bearish", "confidence": 55, "reasoning": "r"}',
        },
    )
    assert report.ticker_signals["MSFT"].direction == "bearish"


def test_portfolio_decision_unwraps_nested_decision():
    from stock_bot.agents.state import PortfolioDecision

    trade = {"ticker": "AAPL", "action": "buy", "quantity": 3, "confidence": 70, "reasoning": "x"}
    decision = PortfolioDecision.model_validate(
        {
            "decisions": {
                "decisions": [trade],
                "market_stance": "Bullish",
                "summary": "Leaning in with the broader tape.",
            }
        }
    )
    assert [d.ticker for d in decision.decisions] == ["AAPL"]
    assert decision.market_stance == "bullish"
    assert decision.summary == "Leaning in with the broader tape."


def test_portfolio_decision_unwraps_nested_json_string_and_keeps_top_level_fields():
    import json

    from stock_bot.agents.state import PortfolioDecision

    inner = {"decisions": [], "market_stance": "bearish", "summary": "inner"}
    decision = PortfolioDecision.model_validate(
        {"decisions": json.dumps(inner), "market_stance": "neutral", "summary": "outer"}
    )
    assert decision.decisions == []
    assert decision.market_stance == "neutral"
    assert decision.summary == "outer"


def test_fundamental_analyst_abstains_for_a_past_date_without_calling_the_llm(monkeypatch):
    from datetime import date

    from stock_bot.agents.analysts import fundamental

    def no_llm(*args, **kwargs):
        raise AssertionError("no LLM call for a historical replay")

    monkeypatch.setattr(fundamental, "run_analyst", no_llm)
    state = {"as_of": date(2024, 3, 4), "market_data": {"fundamentals": {}}}
    report = fundamental.fundamental_analyst(state)["analyst_signals"]["fundamental_analyst"]
    assert report.market_signal.direction == "neutral"
    assert report.market_signal.confidence == 0
    assert report.ticker_signals == {}
