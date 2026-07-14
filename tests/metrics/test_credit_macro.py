import numpy as np
import pandas as pd

from stock_bot.metrics import credit_macro as cm
from tests.conftest import make_ohlcv


def _daily(values) -> pd.Series:
    return pd.Series(values, index=pd.bdate_range(end="2025-06-30", periods=len(values)))


def _monthly(values) -> pd.Series:
    return pd.Series(values, index=pd.date_range(end="2025-06-01", periods=len(values), freq="MS"))


def test_series_snapshot_direction():
    snap = cm.series_snapshot(_daily(np.linspace(1.0, 2.0, 100)))
    assert snap["available"] and snap["last"] == 2.0
    assert snap["direction_3m"] == "rising"
    assert cm.series_snapshot(pd.Series(dtype=float)) == {"available": False}


def test_yoy_pct():
    cpi = _monthly(np.linspace(300, 312, 25))  # steady climb
    assert cm.yoy_pct(cpi) > 0
    assert cm.yoy_pct(_monthly([300.0] * 5)) is None


def test_sahm_gap_flags_rising_unemployment():
    stable = _monthly([4.0] * 24)
    rising = _monthly([3.5] * 21 + [4.2, 4.4, 4.6])
    assert cm.unemployment_sahm_gap(stable) == 0.0
    assert cm.unemployment_sahm_gap(rising) >= 0.5


def test_classify_regime_risk_on_vs_off():
    risk_on = {
        "yield_curve_10y2y": {"available": True, "last": 0.5},
        "hy_oas": {"available": True, "direction_3m": "falling", "change_3m": -0.3},
        "nfci": {"available": True, "last": -0.5},
        "unemployment_sahm_gap": 0.0,
        "cpi_yoy_pct": 2.5,
    }
    risk_off = {
        "yield_curve_10y2y": {"available": True, "last": -0.4},
        "hy_oas": {"available": True, "direction_3m": "rising", "change_3m": 1.2},
        "nfci": {"available": True, "last": 0.4},
        "unemployment_sahm_gap": 0.7,
        "cpi_yoy_pct": 5.1,
    }
    assert cm.classify_regime(risk_on) == "expansion / risk-on"
    assert cm.classify_regime(risk_off) == "contraction risk / risk-off"


def test_compute_credit_macro_metrics_smoke():
    macro = {
        "T10Y2Y": _daily(np.linspace(0.5, -0.2, 300)),
        "BAMLH0A0HYM2": _daily(np.linspace(3.0, 4.5, 300)),
        "NFCI": _daily(np.full(60, -0.3)),
        "UNRATE": _monthly([4.0] * 24),
        "CPIAUCSL": _monthly(np.linspace(300, 310, 25)),
        "FEDFUNDS": _monthly([5.25] * 12),
    }
    bars = {"HYG": make_ohlcv(seed=8), "LQD": make_ohlcv(seed=9), "TLT": make_ohlcv(seed=10)}
    m = cm.compute_credit_macro_metrics(macro, bars)
    assert m["yield_curve_10y2y"]["inverted"] is True
    assert m["hy_oas"]["direction_3m"] == "rising"
    assert "hyg_minus_lqd_return_21d_pct" in m
    assert "regime_hint" in m


def test_compute_handles_missing_everything():
    m = cm.compute_credit_macro_metrics({}, {})
    assert m["regime_hint"]  # still classifies (neutral-ish) instead of crashing
