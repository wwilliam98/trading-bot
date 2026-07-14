import numpy as np
import pandas as pd

from stock_bot.metrics import sentiment as s
from tests.conftest import make_ohlcv


def _series(values) -> pd.Series:
    return pd.Series(values, index=pd.bdate_range(end="2025-06-30", periods=len(values)))


def test_scale_clamps():
    assert s.scale(999, 0, 10) == 100.0
    assert s.scale(-999, 0, 10) == 0.0
    assert s.scale(5, 0, 10) == 50.0
    assert s.scale(1, 1, 1) == 50.0  # degenerate range


def test_fear_greed_greedy_market():
    up = make_ohlcv(days=300, drift=0.003, vol=0.004, seed=11)
    down = make_ohlcv(days=300, drift=-0.003, vol=0.004, seed=12)
    calm_vix = _series(np.full(300, 13.0))
    result = s.compute_fear_greed(
        spy_close=up["close"],
        vix=calm_vix,
        hyg_close=up["close"],
        lqd_close=make_ohlcv(days=300, drift=0.0, vol=0.002, seed=13)["close"],
        tlt_close=down["close"],
        watchlist_frames={"A": up, "B": make_ohlcv(drift=0.002, seed=14)},
    )
    assert result["available"]
    assert result["composite"] > 60
    assert result["label"] in ("greed", "extreme greed")


def test_fear_greed_fearful_market():
    down = make_ohlcv(days=300, drift=-0.004, vol=0.01, seed=15)
    spiking_vix = _series(np.concatenate([np.full(250, 15.0), np.linspace(15, 45, 50)]))
    result = s.compute_fear_greed(
        spy_close=down["close"],
        vix=spiking_vix,
        hyg_close=down["close"],
        lqd_close=make_ohlcv(days=300, drift=0.001, vol=0.002, seed=16)["close"],
        tlt_close=make_ohlcv(days=300, drift=0.002, vol=0.003, seed=17)["close"],
        watchlist_frames={"A": down, "B": make_ohlcv(drift=-0.003, seed=18)},
    )
    assert result["available"]
    assert result["composite"] < 40
    assert result["label"] in ("fear", "extreme fear")


def test_fear_greed_no_data():
    empty = pd.Series(dtype=float)
    assert s.compute_fear_greed(empty, empty, empty, empty, empty, {}) == {"available": False}
