"""Store round-trip tests against a temporary SQLite file."""

from datetime import date

from stock_bot.agents.state import (
    AnalystReport,
    PortfolioDecision,
    Signal,
    TradeDecision,
)
from stock_bot.ledger import store


def _state() -> dict:
    return {
        "tickers": ["AAPL", "SPY"],
        "as_of": date(2025, 6, 2),
        "analyst_signals": {
            "quant_analyst": AnalystReport(
                market_signal=Signal(direction="bullish", confidence=60, reasoning="trend"),
                ticker_signals={
                    "AAPL": Signal(direction="bullish", confidence=72, reasoning="golden cross"),
                },
            ),
            "credit_macro_analyst": AnalystReport(
                market_signal=Signal(direction="bearish", confidence=55, reasoning="spreads"),
            ),
        },
        "portfolio_decision": PortfolioDecision(
            market_stance="neutral",
            decisions=[
                TradeDecision(
                    ticker="AAPL", action="buy", quantity=5, confidence=70, reasoning="ok"
                )
            ],
            summary="one buy",
        ),
    }


def test_record_and_counts(tmp_path):
    db = tmp_path / "ledger.db"
    run_id = store.record_run(_state(), db_path=db)
    assert len(run_id) == 12
    c = store.counts(db)
    assert c["runs"] == 1
    assert c["signals"] == 3  # 2 market-level + 1 per-ticker
    assert c["signals_scored"] == 0
    assert c["decisions"] == 1
    assert c["first_run"] == "2025-06-02"


def test_unscored_then_scored_roundtrip(tmp_path):
    db = tmp_path / "ledger.db"
    store.record_run(_state(), db_path=db)
    pending = store.fetch_unscored_signals(db)
    assert len(pending) == 3
    ticker_sig = next(s for s in pending if s["scope"] == "ticker")
    assert ticker_sig["ticker"] == "AAPL"

    store.save_score(ticker_sig["id"], horizon_days=5, forward_return_pct=3.2, hit=True, db_path=db)
    assert len(store.fetch_unscored_signals(db)) == 2
    scored = store.fetch_scored_signals(db)
    assert len(scored) == 1
    assert scored[0]["hit"] == 1
    assert scored[0]["forward_return_pct"] == 3.2
    assert store.counts(db)["signals_pending"] == 2


def test_decision_date_defaults_to_today_when_as_of_none(tmp_path):
    db = tmp_path / "ledger.db"
    state = _state()
    state["as_of"] = None
    store.record_run(state, db_path=db)
    assert store.counts(db)["first_run"] == date.today().isoformat()


def test_clear(tmp_path):
    db = tmp_path / "ledger.db"
    store.record_run(_state(), db_path=db)
    assert db.exists()
    store.clear(db)
    assert not db.exists()
