"""Hard exit-rule tests: deterministic sells that the LLM cannot override."""

from datetime import date

import numpy as np
import pandas as pd

from stock_bot.agents.state import TradeDecision
from stock_bot.config import ExitRulesConfig
from stock_bot.execution.exit_rules import (
    HARD_STOP,
    STRETCH_TRIM,
    TAKE_PROFIT,
    TRAILING_STOP,
    Fill,
    HoldingSnapshot,
    build_snapshot,
    evaluate_exit,
    exit_order_id,
    merge_exit_decisions,
    position_opened_on,
    rebuy_cooldowns,
    rule_from_order_id,
    rules_fired_since,
)

CFG = ExitRulesConfig()


def _holding(close, entry=100.0, peak=None, qty=10, rsi=50.0, z=0.0, fired=frozenset()):
    return HoldingSnapshot(
        ticker="AAPL",
        quantity=qty,
        avg_entry_price=entry,
        last_close=close,
        peak_close=peak if peak is not None else max(close, entry),
        rsi14=rsi,
        bollinger_zscore=z,
        rules_already_fired=fired,
    )


def test_no_rule_fires_in_normal_range():
    assert evaluate_exit(_holding(105.0), CFG) is None


def test_hard_stop_sells_everything_at_threshold():
    signal = evaluate_exit(_holding(92.0), CFG)
    assert signal.rule == HARD_STOP and signal.quantity == 10
    assert evaluate_exit(_holding(92.5), CFG) is None


def test_trailing_stop_measures_from_peak_close():
    signal = evaluate_exit(_holding(118.0, peak=140.0), CFG)  # 15.7% below peak, +18% gain
    assert signal.rule == TRAILING_STOP and signal.quantity == 10
    assert evaluate_exit(_holding(120.0, peak=140.0), CFG) is None  # 14.3% below


def test_hard_stop_wins_over_trailing_stop():
    assert evaluate_exit(_holding(90.0, peak=110.0), CFG).rule == HARD_STOP


def test_take_profit_sells_half_once():
    signal = evaluate_exit(_holding(125.0), CFG)
    assert signal.rule == TAKE_PROFIT and signal.quantity == 5
    assert evaluate_exit(_holding(130.0, fired=frozenset({TAKE_PROFIT})), CFG) is None


def test_trim_rounds_up_and_skips_single_share():
    assert evaluate_exit(_holding(125.0, qty=3), CFG).quantity == 2
    assert evaluate_exit(_holding(125.0, qty=1), CFG) is None


def test_stretch_trim_needs_gain_zscore_and_rsi():
    signal = evaluate_exit(_holding(112.0, rsi=80, z=2.8), CFG)
    assert signal.rule == STRETCH_TRIM and signal.quantity == 3  # ceil(10 * 0.25)
    assert evaluate_exit(_holding(108.0, rsi=80, z=2.8), CFG) is None  # gain < 10%
    assert evaluate_exit(_holding(112.0, rsi=70, z=2.8), CFG) is None
    assert evaluate_exit(_holding(112.0, rsi=80, z=2.0), CFG) is None
    assert evaluate_exit(_holding(112.0, rsi=80, z=None), CFG) is None
    fired = frozenset({STRETCH_TRIM})
    assert evaluate_exit(_holding(112.0, rsi=80, z=2.8, fired=fired), CFG) is None


def test_take_profit_wins_over_stretch_trim():
    assert evaluate_exit(_holding(130.0, rsi=85, z=3.0), CFG).rule == TAKE_PROFIT


def test_null_threshold_disables_one_rule_and_enabled_false_disables_all():
    no_stop = CFG.model_copy(update={"hard_stop_loss_pct": None})
    assert evaluate_exit(_holding(91.0), no_stop) is None
    off = CFG.model_copy(update={"enabled": False})
    assert evaluate_exit(_holding(80.0), off) is None


def test_bad_prices_never_fire():
    assert evaluate_exit(_holding(float("nan")), CFG) is None
    assert evaluate_exit(_holding(50.0, entry=0.0), CFG) is None


def _decision(ticker, action, qty, confidence=80):
    return TradeDecision(
        ticker=ticker, action=action, quantity=qty, confidence=confidence, reasoning="pm"
    )


def test_merge_replaces_pm_call_for_exited_ticker():
    stop = evaluate_exit(_holding(90.0), CFG)
    pm = [_decision("AAPL", "buy", 5), _decision("MSFT", "buy", 2)]
    merged, tags = merge_exit_decisions(pm, [stop])
    assert [(d.ticker, d.action, d.quantity) for d in merged] == [
        ("MSFT", "buy", 2),
        ("AAPL", "sell", 10),
    ]
    assert merged[1].confidence == 100 and "[exit rule: hard_stop]" in merged[1].reasoning
    assert tags == {"AAPL": HARD_STOP}


def test_merge_grows_trim_to_pm_sell_capped_at_held():
    trim = evaluate_exit(_holding(125.0), CFG)  # sells 5 of 10
    pm = [_decision("AAPL", "sell", 4), _decision("AAPL", "sell", 4)]  # 8 in total
    merged, tags = merge_exit_decisions(pm, [trim])
    assert [(d.action, d.quantity, d.confidence) for d in merged] == [("sell", 8, 100)]
    assert tags == {"AAPL": TAKE_PROFIT}
    oversized, _ = merge_exit_decisions([_decision("AAPL", "sell", 50)], [trim])
    assert oversized[0].quantity == 10


def test_merge_never_defers_a_stop_to_a_pm_sell():
    stop = evaluate_exit(_holding(90.0), CFG)
    low_conf = _decision("AAPL", "sell", 20, confidence=10)  # would fail the hard checks
    merged, tags = merge_exit_decisions([low_conf], [stop])
    assert [(d.quantity, d.confidence) for d in merged] == [(10, 100)]
    assert tags == {"AAPL": HARD_STOP}


def test_order_id_round_trip():
    assert rule_from_order_id(exit_order_id(TAKE_PROFIT, "abc123")) == TAKE_PROFIT
    assert rule_from_order_id(exit_order_id(HARD_STOP, "x")) == HARD_STOP
    assert rule_from_order_id("some-other-order") is None
    assert rule_from_order_id(None) is None


def test_position_opened_on_walks_back_to_flat():
    fills = [
        Fill("buy", 10, date(2026, 1, 5)),
        Fill("sell", 10, date(2026, 2, 1)),  # flat here
        Fill("buy", 6, date(2026, 3, 2)),  # current position opens
        Fill("buy", 4, date(2026, 3, 9)),
        Fill("sell", 5, date(2026, 4, 1)),
    ]
    assert position_opened_on(fills, current_quantity=5) == date(2026, 3, 2)


def test_position_opened_on_falls_back_to_earliest_buy():
    assert position_opened_on([Fill("buy", 3, date(2026, 5, 1))], 10) == date(2026, 5, 1)
    assert position_opened_on([], 10) is None


def test_rules_fired_only_counts_this_position():
    fills = [
        Fill("sell", 5, date(2026, 2, 1), exit_order_id(TAKE_PROFIT, "old")),
        Fill("sell", 2, date(2026, 4, 1), exit_order_id(STRETCH_TRIM, "new")),
        Fill("sell", 1, date(2026, 4, 2), "manual"),
    ]
    assert rules_fired_since(fills, date(2026, 3, 2)) == frozenset({STRETCH_TRIM})


def test_build_snapshot_peak_since_open():
    idx = pd.bdate_range("2026-01-01", periods=60)
    close = pd.Series(np.linspace(100, 160, 60), index=idx)
    close.iloc[-1] = 130.0
    bars = pd.DataFrame({"close": close})
    snap = build_snapshot("AAPL", 7.0, 110.0, bars, idx[30].date())
    assert snap.quantity == 7 and snap.last_close == 130.0
    assert snap.peak_close == close.iloc[-2]
    assert snap.rsi14 is not None and snap.bollinger_zscore is not None
    # Unknown open date: the trail starts from entry / today, never an older peak.
    assert build_snapshot("AAPL", 7.0, 110.0, bars, None).peak_close == 130.0


def test_rebuy_cooldown_after_any_stop_but_not_after_trims():
    today = date(2026, 4, 10)
    fills = [
        Fill("sell", 10, date(2026, 4, 6), exit_order_id(HARD_STOP, "a"), ticker="AAPL"),
        Fill("sell", 5, date(2026, 4, 8), "broker-leg", ticker="MSFT", order_type="stop"),
        Fill("sell", 5, date(2026, 4, 8), exit_order_id(TAKE_PROFIT, "b"), ticker="NVDA"),
        Fill("sell", 5, date(2026, 4, 2), exit_order_id(TRAILING_STOP, "c"), ticker="AMD"),
        Fill("sell", 5, date(2026, 4, 8), "pm-sell", ticker="JPM", order_type="market"),
    ]
    cooldowns = rebuy_cooldowns(fills, today, 7)
    assert set(cooldowns) == {"AAPL", "MSFT"}  # AMD's stop was 8 days ago
    assert "buys allowed again from 2026-04-13" in cooldowns["AAPL"]
    assert rebuy_cooldowns(fills, today, None) == {}
