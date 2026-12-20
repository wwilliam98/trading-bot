"""Live exit pass glue: holdings + bars + fills -> merged decisions (data fetch stubbed)."""

from datetime import date

import pandas as pd

from stock_bot.agents.state import PortfolioDecision, TradeDecision
from stock_bot.config import ExitRulesConfig, RiskConfig
from stock_bot.execution import exits
from stock_bot.execution.exit_rules import HARD_STOP, Fill
from stock_bot.execution.portfolio import PortfolioState, Position

TODAY = date(2025, 6, 30)


class Fills:
    def filled_orders(self, ticker):
        return [Fill("buy", 10, date(2025, 6, 2))]


def _bars(last_close: float) -> pd.DataFrame:
    idx = pd.bdate_range(end="2025-06-30", periods=40)
    close = pd.Series(100.0, index=idx)
    close.iloc[-1] = last_close
    return pd.DataFrame({"close": close})


def _portfolio() -> PortfolioState:
    return PortfolioState(
        equity=100_000,
        cash=50_000,
        positions={
            "OFFLIST": Position(quantity=10, avg_entry_price=100, market_value=900),
            "KEEP": Position(quantity=4, avg_entry_price=100, market_value=400),
        },
    )


def test_exit_pass_sells_stopped_holding_and_prices_off_watchlist_names(monkeypatch):
    monkeypatch.setattr(
        exits, "get_daily_bars", lambda symbols, **kw: {"OFFLIST": _bars(90.0), "KEEP": _bars(101)}
    )
    pm = PortfolioDecision(
        decisions=[
            TradeDecision(
                ticker="OFFLIST", action="hold", quantity=0, confidence=70, reasoning="pm"
            )
        ]
    )
    state = {"portfolio_decision": pm}
    outcome = exits.apply_exits_to_state(
        state, Fills(), _portfolio(), ExitRulesConfig(), today=TODAY
    )
    assert outcome.last_closes == {"OFFLIST": 90.0, "KEEP": 101.0}
    assert outcome.exit_tags == {"OFFLIST": HARD_STOP}
    (decision,) = state["portfolio_decision"].decisions
    assert (decision.ticker, decision.action, decision.quantity) == ("OFFLIST", "sell", 10)


def test_exit_pass_reports_missing_data_and_respects_disabled(monkeypatch):
    monkeypatch.setattr(exits, "get_daily_bars", lambda symbols, **kw: {"KEEP": _bars(50.0)})
    off = ExitRulesConfig(enabled=False)
    outcome = exits.plan_exits(Fills(), _portfolio(), [], off, today=TODAY)
    assert outcome.missing_data == ["OFFLIST"] and not outcome.signals
    assert outcome.last_closes == {"KEEP": 50.0}


def test_stale_bars_never_drive_an_exit(monkeypatch):
    monkeypatch.setattr(exits, "get_daily_bars", lambda symbols, **kw: {"OFFLIST": _bars(50.0)})
    outcome = exits.plan_exits(Fills(), _portfolio(), [], ExitRulesConfig(), today=date(2025, 7, 9))
    assert not outcome.signals and outcome.missing_data == ["KEEP", "OFFLIST"]


def test_missing_order_history_keeps_stops_but_skips_trims(monkeypatch):
    class Broken:
        def filled_orders(self, ticker):
            raise ConnectionError("down")

    monkeypatch.setattr(
        exits, "get_daily_bars", lambda symbols, **kw: {"OFFLIST": _bars(130.0), "KEEP": _bars(90)}
    )
    outcome = exits.plan_exits(Broken(), _portfolio(), [], ExitRulesConfig(), today=TODAY)
    assert {s.ticker: s.rule for s in outcome.signals} == {"KEEP": HARD_STOP}  # no take-profit


def test_exits_only_runs_rules_through_the_hard_checks(monkeypatch):
    monkeypatch.setattr(exits, "get_daily_bars", lambda symbols, **kw: {"OFFLIST": _bars(90.0)})
    outcome, result = exits.exits_only(Fills(), _portfolio(), RiskConfig(), today=TODAY)
    assert [(d.ticker, d.action, d.quantity) for d in result.approved] == [("OFFLIST", "sell", 10)]
    assert outcome.exit_tags == {"OFFLIST": HARD_STOP}
