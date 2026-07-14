import numpy as np
import pandas as pd

from stock_bot.metrics import technicals as t
from tests.conftest import make_ohlcv


def test_sma_known_values():
    s = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
    result = t.sma(s, 3)
    assert result.iloc[-1] == 4.0
    assert pd.isna(result.iloc[1])


def test_rsi_bounds_and_direction(uptrend, downtrend):
    up = t.rsi(uptrend["close"]).dropna()
    down = t.rsi(downtrend["close"]).dropna()
    assert ((up >= 0) & (up <= 100)).all()
    assert up.iloc[-1] > 55  # persistent uptrend → elevated RSI
    assert down.iloc[-1] < 45


def test_macd_shapes(ohlcv):
    line, signal, hist = t.macd(ohlcv["close"])
    assert len(line) == len(ohlcv)
    pd.testing.assert_series_equal(hist, line - signal)


def test_bollinger_zscore_centered(ohlcv):
    z = t.bollinger_zscore(ohlcv["close"]).dropna()
    assert abs(z.mean()) < 1.0
    assert z.abs().max() < 6.0


def test_atr_positive(ohlcv):
    atr = t.atr(ohlcv).dropna()
    assert (atr > 0).all()


def test_obv_monotonic_when_price_only_rises():
    df = make_ohlcv(days=50, drift=0.01, vol=0.0001, seed=3)
    obv = t.obv(df)
    assert obv.iloc[-1] > obv.iloc[1]


def test_realized_vol_zero_for_constant_series():
    close = pd.Series(np.full(60, 100.0))
    rv = t.realized_vol(close).dropna()
    assert (rv == 0).all()


def test_momentum_12_1_requires_history():
    short = make_ohlcv(days=100)
    assert t.momentum_12_1(short["close"]) is None
    long = make_ohlcv(days=300, drift=0.002, seed=4)
    assert t.momentum_12_1(long["close"]) > 0


def test_compute_ticker_metrics_full(ohlcv):
    m = t.compute_ticker_metrics(ohlcv)
    assert m["last_close"] is not None
    assert m["history_days"] == len(ohlcv)
    assert 0 <= m["rsi14"] <= 100
    assert isinstance(m["golden_cross"], bool)
    assert m["atr_pct"] > 0


def test_compute_ticker_metrics_short_history():
    m = t.compute_ticker_metrics(make_ohlcv(days=10))
    assert m["note"] == "insufficient history for most indicators"
    assert m["last_close"] is not None
