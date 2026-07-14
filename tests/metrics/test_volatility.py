import numpy as np
import pandas as pd

from stock_bot.metrics import volatility as v
from tests.conftest import make_ohlcv


def _series(values) -> pd.Series:
    return pd.Series(values, index=pd.bdate_range(end="2025-06-30", periods=len(values)))


def test_percentile_of_latest_extremes():
    rising = _series(np.linspace(10, 40, 260))
    assert v.percentile_of_latest(rising) == 100.0
    falling = _series(np.linspace(40, 10, 260))
    assert v.percentile_of_latest(falling) < 2.0


def test_percentile_requires_history():
    assert v.percentile_of_latest(_series([1.0] * 5)) is None


def test_compute_volatility_metrics_full():
    vix = _series(np.concatenate([np.full(200, 18.0), np.full(60, 30.0)]))
    vix3m = _series(np.full(260, 20.0))
    vvix = _series(np.full(260, 95.0))
    spy = make_ohlcv(days=260, seed=5)["close"]
    m = v.compute_volatility_metrics(vix, vix3m, vvix, spy)
    assert m["vix_last"] == 30.0
    assert m["term_structure_vix_vix3m"] == 1.5
    assert "backwardation" in m["term_structure_state"]
    assert m["vvix_last"] == 95.0
    assert m["spy_realized_vol_20d_pct"] > 0
    assert m["implied_minus_realized"] == round(30.0 - m["spy_realized_vol_20d_pct"], 1)


def test_compute_volatility_metrics_degrades_empty():
    empty = pd.Series(dtype=float)
    m = v.compute_volatility_metrics(empty, empty, empty, empty)
    assert m == {}
