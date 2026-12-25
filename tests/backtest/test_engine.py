"""Engine correctness: fills, accounting, no look-ahead, degenerate cases."""

from datetime import date

import pandas as pd
import pytest

from stock_bot.backtest.engine import run_engine
from stock_bot.backtest.metrics import benchmark_curve, performance_metrics
from stock_bot.backtest.strategies import QuantMomentumStrategy
from tests.conftest import make_ohlcv

START, END = date(2025, 1, 1), date(2025, 6, 30)


class BuyAndHoldSPY:
    name = "bh"

    def rebalance_dates(self, trading_days):
        return {trading_days[0]}

    def target_weights(self, as_of, history, current_weights, portfolio_value):
        return {"SPY": 0.99}


class LookaheadProbe:
    """Asserts the engine never shows the strategy bars beyond the decision date."""

    name = "probe"

    def rebalance_dates(self, trading_days):
        return set(trading_days[::10])

    def target_weights(self, as_of, history, current_weights, portfolio_value):
        for df in history.values():
            assert df.index.max() <= as_of, "engine leaked future bars to the strategy"
        return {"SPY": 0.5}


def _bars():
    return {"SPY": make_ohlcv(days=400, drift=0.0008, seed=21),
            "AAA": make_ohlcv(days=400, drift=0.002, seed=22),
            "BBB": make_ohlcv(days=400, drift=-0.002, seed=23)}


def test_buy_and_hold_accounting():
    bars = _bars()
    result = run_engine(bars, BuyAndHoldSPY(), START, END, initial_cash=100_000,
                        slippage_bps=0, commission_per_trade=0)
    assert result.n_trades == 1
    spy = bars["SPY"].loc[str(START):str(END)]
    qty = result.trades[0]["quantity"]
    expected_final = 100_000 - qty * result.trades[0]["fill_price"] + qty * spy["close"].iloc[-1]
    # fill_price in the trade log is rounded to 4dp for display; cash uses the exact price.
    assert result.equity_curve.iloc[-1] == pytest.approx(expected_final, rel=1e-6)


def test_no_lookahead():
    run_engine(_bars(), LookaheadProbe(), START, END)  # raises inside probe if leaked


def test_fills_happen_next_open_not_same_close():
    bars = _bars()
    result = run_engine(bars, BuyAndHoldSPY(), START, END, slippage_bps=0)
    first_day = result.equity_curve.index[0]
    trade_day = pd.Timestamp(result.trades[0]["date"])
    assert trade_day > first_day  # decided at first close, filled at a later open
    assert result.trades[0]["fill_price"] == pytest.approx(
        float(bars["SPY"].at[trade_day, "open"])
    )


def test_slippage_worsens_buy_fill():
    bars = _bars()
    no_slip = run_engine(bars, BuyAndHoldSPY(), START, END, slippage_bps=0)
    with_slip = run_engine(bars, BuyAndHoldSPY(), START, END, slippage_bps=50)
    assert with_slip.trades[0]["fill_price"] > no_slip.trades[0]["fill_price"]


def test_quant_strategy_goes_cash_in_downtrend():
    down_spy = make_ohlcv(days=400, drift=-0.003, vol=0.004, seed=24)
    strategy = QuantMomentumStrategy(["AAA"])
    weights = strategy.target_weights(
        down_spy.index[-1],
        {"SPY": down_spy, "AAA": make_ohlcv(days=400, drift=0.002, seed=25)},
        {},
        100_000,
    )
    assert weights == {}  # regime filter: SPY below its 200dma


def test_quant_strategy_picks_uptrending_names():
    strategy = QuantMomentumStrategy(["AAA", "BBB"], top_n=1)
    history = {
        "SPY": make_ohlcv(days=400, drift=0.001, vol=0.004, seed=26),
        "AAA": make_ohlcv(days=400, drift=0.003, vol=0.004, seed=27),
        "BBB": make_ohlcv(days=400, drift=-0.003, vol=0.004, seed=28),
    }
    weights = strategy.target_weights(history["SPY"].index[-1], history, {}, 100_000)
    assert set(weights) == {"AAA"}
    assert 0 < weights["AAA"] <= 0.2


def test_portfolio_buyhold_holds_fixed_weights():
    from stock_bot.backtest.strategies import PortfolioBuyHoldStrategy

    bars = _bars()
    strategy = PortfolioBuyHoldStrategy({"AAA": 0.6, "BBB": 0.4})
    result = run_engine(bars, strategy, START, END, slippage_bps=0)
    trade_days = {t["date"] for t in result.trades}
    assert len(trade_days) == 1  # bought once, then held
    assert {t["symbol"] for t in result.trades} == {"AAA", "BBB"}


def test_engine_rejects_empty_window():
    with pytest.raises(ValueError):
        run_engine(_bars(), BuyAndHoldSPY(), date(1990, 1, 1), date(1990, 1, 2))


def test_performance_metrics_sane():
    curve = pd.Series(
        [100_000 * (1.001**i) for i in range(252)],
        index=pd.bdate_range("2024-01-01", periods=252),
    )
    m = performance_metrics(curve)
    assert m["total_return_pct"] > 0
    assert m["max_drawdown_pct"] == 0.0
    assert m["daily_win_rate_pct"] == 100.0
    assert m["sharpe"] is not None and m["sharpe"] > 3


def test_benchmark_curve_normalized():
    close = pd.Series([50.0, 55.0, 60.0], index=pd.bdate_range("2024-01-01", periods=3))
    curve = benchmark_curve(close, 100_000)
    assert curve.iloc[0] == 100_000
    assert curve.iloc[-1] == pytest.approx(120_000)


class HoldAAPL:
    name = "hold"

    def rebalance_dates(self, trading_days):
        return {trading_days[0]}

    def target_weights(self, as_of, history, current_weights, portfolio_value):
        return {"AAPL": 0.5}


def _crash_bars():
    idx = pd.bdate_range("2025-01-01", periods=60)
    close = pd.Series([100.0] * 30 + [80.0] * 30, index=idx)
    frame = pd.DataFrame({"open": close, "high": close, "low": close, "close": close})
    frame.iloc[30, frame.columns.get_loc("open")] = 100.0
    return {"AAPL": frame}


def test_engine_exit_rules_stop_out_next_open():
    from stock_bot.config import ExitRulesConfig

    bars = _crash_bars()
    start, end = date(2025, 1, 1), date(2025, 3, 31)
    plain = run_engine(bars, HoldAAPL(), start, end, slippage_bps=0)
    stopped = run_engine(bars, HoldAAPL(), start, end, slippage_bps=0, exit_rules=ExitRulesConfig())
    assert len(plain.trades) == 1
    sell = stopped.trades[-1]
    assert sell["side"] == "sell" and sell["reason"] == "exit rule: hard_stop"
    assert sell["date"] == bars["AAPL"].index[31].date()  # decided at day-30 close
    assert stopped.exposure.iloc[-1] == 0


class WeeklyAAPL(HoldAAPL):
    def rebalance_dates(self, trading_days):
        return set(trading_days)  # re-decide every day, so it always wants AAPL back


def test_engine_rebuy_cooldown_after_stop():
    from stock_bot.config import ExitRulesConfig

    bars = _crash_bars()
    result = run_engine(
        bars, WeeklyAAPL(), date(2025, 1, 1), date(2025, 3, 31), slippage_bps=0,
        exit_rules=ExitRulesConfig(rebuy_cooldown_days=7),
    )
    stop = next(t for t in result.trades if t.get("reason") == "exit rule: hard_stop")
    rebuy = next(t for t in result.trades if t["side"] == "buy" and t["date"] > stop["date"])
    assert (rebuy["date"] - stop["date"]).days >= 7
