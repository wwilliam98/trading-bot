"""Console rendering: LLM and rule text must show verbatim, never be read as Rich markup."""

from rich.console import Console

from stock_bot.agents.state import PortfolioDecision, TradeDecision
from stock_bot.execution.risk_limits import RiskCheckResult
from stock_bot.reporting.report import render_decisions


def test_exit_rule_label_survives_the_console_table():
    sell = TradeDecision(
        ticker="AAPL",
        action="sell",
        quantity=10,
        confidence=100,
        reasoning="[exit rule: hard_stop] hard stop: down 9.0% from entry 100.00 (limit 8%).",
    )
    buy = TradeDecision(
        ticker="MSFT", action="buy", quantity=1, confidence=90, reasoning="[bold]not markup[/]"
    )
    state = {"portfolio_decision": PortfolioDecision(decisions=[sell, buy], summary="[x] ok")}
    risk = RiskCheckResult(approved=[sell], rejected=[(buy, "re-buy cooldown: [test]")])
    console = Console(record=True, width=400)
    render_decisions(state, console, risk)
    out = console.export_text()
    assert "[exit rule: hard_stop] hard stop" in out
    assert "[bold]not markup[/]" in out and "re-buy cooldown: [test]" in out
    assert "[x] ok" in out
