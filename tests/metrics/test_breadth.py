from stock_bot.metrics import breadth as b
from tests.conftest import make_ohlcv


def _frames(**kwargs):
    return {name: make_ohlcv(**params) for name, params in kwargs.items()}


def test_pct_above_ma_extremes():
    ups = {f"U{i}": make_ohlcv(drift=0.003, vol=0.002, seed=i) for i in range(4)}
    downs = {f"D{i}": make_ohlcv(drift=-0.003, vol=0.002, seed=i + 10) for i in range(4)}
    assert b.pct_above_ma(ups, 50) == 100.0
    assert b.pct_above_ma(downs, 50) == 0.0
    assert b.pct_above_ma({**ups, **downs}, 50) == 50.0


def test_pct_above_ma_insufficient_history():
    assert b.pct_above_ma({"X": make_ohlcv(days=10)}, 50) is None


def test_index_trend_uptrend(uptrend):
    trend = b.index_trend(uptrend)
    assert trend["above_sma50"] is True
    assert trend["above_sma200"] is True
    assert trend["golden_cross"] is True
    assert trend["return_20d_pct"] > 0


def test_ratio_trend_available(uptrend, downtrend):
    result = b.ratio_trend(uptrend["close"], downtrend["close"])
    assert result["available"] is True
    assert result["above_50d_avg"] is True  # numerator outperforming
    assert result["change_63d_pct"] > 0


def test_sector_relative_strength_ordering(uptrend, downtrend, ohlcv):
    sectors = {"XLK": uptrend, "XLU": downtrend}
    rows = b.sector_relative_strength(sectors, ohlcv["close"])
    assert rows[0]["symbol"] == "XLK"
    assert rows[0]["excess_return_21d_pct"] >= rows[-1]["excess_return_21d_pct"]


def test_new_highs_lows(uptrend, downtrend):
    result = b.new_highs_lows({"UP": uptrend, "DOWN": downtrend}, 20)
    assert result["new_highs"] >= 0 and result["new_lows"] >= 0
    assert result["net"] == result["new_highs"] - result["new_lows"]


def test_compute_breadth_metrics_smoke(uptrend, downtrend, ohlcv):
    watch = {"AAA": uptrend, "BBB": downtrend}
    market = {"SPY": ohlcv, "RSP": downtrend, "QQQ": uptrend}
    sectors = {"XLK": uptrend, "XLP": downtrend}
    m = b.compute_breadth_metrics(watch, market, sectors)
    assert m["watchlist_pct_above_sma50"] == 50.0
    assert "spy_trend" in m and "spy_rsp_ratio" in m
    assert isinstance(m["sector_relative_strength"], list)
    assert m["defensive_rotation_21d"] is not None
