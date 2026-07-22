"""Pure scoring and attribution logic: grade a signal against its outcome, aggregate stats.

No I/O, no DB — deterministic functions over plain values, so they are cheap to unit-test.
A signal is graded against forward return: the ticker's return for per-ticker signals, the
benchmark's return for market-level signals.
"""

import pandas as pd


def forward_return_pct(
    close: pd.Series, decision_date: str, horizon_days: int
) -> float | None:
    """% return from the close on/at `decision_date` to `horizon_days` trading days later.

    Returns None if the decision date predates the series or the horizon hasn't elapsed yet
    (the signal is not yet mature enough to grade).
    """
    if close.empty:
        return None
    idx = close.index
    pos = int(idx.searchsorted(pd.Timestamp(decision_date), side="right")) - 1
    if pos < 0:
        return None
    future = pos + horizon_days
    if future >= len(close):
        return None
    start, end = float(close.iloc[pos]), float(close.iloc[future])
    if start <= 0:
        return None
    return (end / start - 1) * 100


def grade(direction: str, ret_pct: float, neutral_band_pct: float) -> bool:
    """Was the signal right? Bullish wants up, bearish wants down, neutral wants flat."""
    if direction == "bullish":
        return ret_pct > 0
    if direction == "bearish":
        return ret_pct < 0
    return abs(ret_pct) <= neutral_band_pct  # neutral


def _calibration_buckets(signals: list[dict]) -> list[dict]:
    """Confidence-bucketed hit rate: is a '70-80' signal right ~75% of the time?"""
    edges = [(0, 50), (50, 60), (60, 70), (70, 80), (80, 90), (90, 101)]
    out = []
    for lo, hi in edges:
        bucket = [s for s in signals if lo <= s["confidence"] < hi]
        if not bucket:
            continue
        hits = sum(s["hit"] for s in bucket)
        out.append(
            {
                "bucket": f"{lo}-{hi - 1}",
                "n": len(bucket),
                "hit_rate_pct": round(hits / len(bucket) * 100, 1),
                "avg_confidence": round(sum(s["confidence"] for s in bucket) / len(bucket), 1),
            }
        )
    return out


def _stats(signals: list[dict]) -> dict:
    """Aggregate a set of graded signals into hit rate, calibration gap, and Brier score."""
    n = len(signals)
    hits = sum(s["hit"] for s in signals)
    hit_rate = hits / n * 100
    avg_conf = sum(s["confidence"] for s in signals) / n
    # Brier score: mean( (confidence_as_prob - outcome)^2 ). Lower is better; 0.25 = coin flip.
    brier = sum((s["confidence"] / 100 - s["hit"]) ** 2 for s in signals) / n
    directional = [s for s in signals if s["direction"] in ("bullish", "bearish")]
    dir_hits = sum(s["hit"] for s in directional)
    return {
        "n": n,
        "hit_rate_pct": round(hit_rate, 1),
        "avg_confidence": round(avg_conf, 1),
        "overconfidence_gap": round(avg_conf - hit_rate, 1),  # +ve = more sure than right
        "directional_n": len(directional),
        "directional_hit_rate_pct": (
            round(dir_hits / len(directional) * 100, 1) if directional else None
        ),
        "brier": round(brier, 3),
    }


def attribution(scored_signals: list[dict]) -> dict:
    """Per-analyst and overall attribution from graded signals.

    Each input row needs: analyst, direction, confidence, hit (0/1).
    """
    if not scored_signals:
        return {"analysts": {}, "overall": {}, "calibration": []}
    by_analyst: dict[str, list[dict]] = {}
    for s in scored_signals:
        by_analyst.setdefault(s["analyst"], []).append(s)
    analysts = {name: _stats(rows) for name, rows in by_analyst.items()}
    # Rank by hit rate, then by sample size (more signals = more trustworthy).
    ranked = dict(
        sorted(analysts.items(), key=lambda kv: (kv[1]["hit_rate_pct"], kv[1]["n"]), reverse=True)
    )
    return {
        "analysts": ranked,
        "overall": _stats(scored_signals),
        "calibration": _calibration_buckets(scored_signals),
    }
