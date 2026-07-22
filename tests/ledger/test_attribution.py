"""Pure grading + attribution logic tests (no DB, no network)."""

import pandas as pd
import pytest

from stock_bot.ledger.attribution import attribution, forward_return_pct, grade


def _closes(values, start="2025-01-01") -> pd.Series:
    return pd.Series(values, index=pd.bdate_range(start, periods=len(values)))


def test_forward_return_basic():
    close = _closes([100, 101, 102, 103, 104, 110])
    # decision on day 0 (100), 5 trading days later = 110 -> +10%
    assert forward_return_pct(close, "2025-01-01", 5) == pytest.approx(10.0)


def test_forward_return_uses_last_close_on_or_before_decision():
    # Wed 100, Thu 105, Fri 110, Mon 115, Tue 120
    close = _closes([100, 105, 110, 115, 120], start="2025-01-01")
    # A Saturday decision date anchors to Friday's close (110); +1 trading day = Monday (115).
    assert forward_return_pct(close, "2025-01-04", 1) == pytest.approx((115 / 110 - 1) * 100)


def test_forward_return_none_when_not_matured():
    close = _closes([100, 101, 102])
    assert forward_return_pct(close, "2025-01-02", 5) is None  # horizon runs past the data


def test_forward_return_none_before_series():
    close = _closes([100, 101], start="2025-06-01")
    assert forward_return_pct(close, "2025-01-01", 1) is None


def test_grade_directions():
    assert grade("bullish", 3.0, 2.0) is True
    assert grade("bullish", -1.0, 2.0) is False
    assert grade("bearish", -3.0, 2.0) is True
    assert grade("bearish", 1.0, 2.0) is False
    assert grade("neutral", 1.0, 2.0) is True   # stayed within band
    assert grade("neutral", 5.0, 2.0) is False  # moved too much


def test_attribution_ranks_and_scores():
    signals = [
        # analyst A: 3 right out of 4 (75%)
        {"analyst": "A", "direction": "bullish", "confidence": 80, "hit": 1},
        {"analyst": "A", "direction": "bullish", "confidence": 70, "hit": 1},
        {"analyst": "A", "direction": "bearish", "confidence": 60, "hit": 1},
        {"analyst": "A", "direction": "bullish", "confidence": 90, "hit": 0},
        # analyst B: 1 right out of 4 (25%), overconfident
        {"analyst": "B", "direction": "bullish", "confidence": 85, "hit": 0},
        {"analyst": "B", "direction": "bearish", "confidence": 80, "hit": 0},
        {"analyst": "B", "direction": "neutral", "confidence": 75, "hit": 1},
        {"analyst": "B", "direction": "bullish", "confidence": 70, "hit": 0},
    ]
    result = attribution(signals)
    names = list(result["analysts"])
    assert names == ["A", "B"]  # A ranks first (higher hit rate)
    assert result["analysts"]["A"]["hit_rate_pct"] == 75.0
    assert result["analysts"]["B"]["hit_rate_pct"] == 25.0
    assert result["analysts"]["B"]["overconfidence_gap"] > 40  # 77.5 avg conf vs 25 hit
    assert result["overall"]["n"] == 8
    # A's directional hit rate = 3/4 (all 4 are bull/bear)
    assert result["analysts"]["A"]["directional_hit_rate_pct"] == 75.0
    # B's directional = 0/3 (the neutral is excluded)
    assert result["analysts"]["B"]["directional_hit_rate_pct"] == 0.0


def test_attribution_empty():
    assert attribution([]) == {"analysts": {}, "overall": {}, "calibration": []}


def test_calibration_buckets():
    signals = [
        {"analyst": "A", "direction": "bullish", "confidence": 72, "hit": 1},
        {"analyst": "A", "direction": "bullish", "confidence": 78, "hit": 0},
        {"analyst": "A", "direction": "bearish", "confidence": 85, "hit": 1},
    ]
    buckets = {b["bucket"]: b for b in attribution(signals)["calibration"]}
    assert buckets["70-79"]["n"] == 2
    assert buckets["70-79"]["hit_rate_pct"] == 50.0
    assert buckets["80-89"]["n"] == 1
