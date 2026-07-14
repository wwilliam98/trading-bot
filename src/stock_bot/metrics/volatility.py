"""Volatility-complex metrics: VIX level/percentile, term structure, realized vs implied."""

import pandas as pd

from stock_bot.metrics.technicals import realized_vol, sma


def percentile_of_latest(series: pd.Series, lookback: int = 252) -> float | None:
    """Percentile rank (0-100) of the latest value within its trailing window."""
    tail = series.dropna().iloc[-lookback:]
    if len(tail) < 20:
        return None
    return round(float((tail <= tail.iloc[-1]).mean() * 100), 1)


def compute_volatility_metrics(
    vix: pd.Series,
    vix3m: pd.Series,
    vvix: pd.Series,
    spy_close: pd.Series,
) -> dict:
    """Volatility snapshot for the sentiment/volatility analyst. Empty inputs degrade to None."""
    out: dict = {}

    if not vix.empty:
        out["vix_last"] = round(float(vix.iloc[-1]), 2)
        out["vix_percentile_1y"] = percentile_of_latest(vix)
        ma50 = sma(vix, 50)
        if len(vix) >= 50 and not pd.isna(ma50.iloc[-1]):
            out["vix_vs_50d_avg_pct"] = round(float(vix.iloc[-1] / ma50.iloc[-1] - 1) * 100, 1)

    if not vix.empty and not vix3m.empty:
        aligned = pd.concat([vix.rename("vix"), vix3m.rename("vix3m")], axis=1).dropna()
        if not aligned.empty:
            ratio = float(aligned["vix"].iloc[-1] / aligned["vix3m"].iloc[-1])
            out["term_structure_vix_vix3m"] = round(ratio, 3)
            out["term_structure_state"] = (
                "backwardation (stress)" if ratio > 1 else "contango (normal)"
            )

    if not vvix.empty:
        out["vvix_last"] = round(float(vvix.iloc[-1]), 1)
        out["vvix_percentile_1y"] = percentile_of_latest(vvix)

    if not spy_close.empty and len(spy_close) > 21:
        rv = realized_vol(spy_close, 20)
        if not pd.isna(rv.iloc[-1]):
            out["spy_realized_vol_20d_pct"] = round(float(rv.iloc[-1]), 1)
            if "vix_last" in out:
                out["implied_minus_realized"] = round(
                    out["vix_last"] - out["spy_realized_vol_20d_pct"], 1
                )
                out["implied_minus_realized_note"] = (
                    "large positive = fear premium; negative = complacency vs realized moves"
                )
    return out
