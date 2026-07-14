"""Credit spreads, yield curve, and macroeconomic regime metrics from FRED series."""

import pandas as pd

from stock_bot.metrics.volatility import percentile_of_latest


def series_snapshot(series: pd.Series, periods_3m: int = 63) -> dict:
    """Last value, ~3-month change, and direction for a (business-daily) series."""
    s = series.dropna()
    if s.empty:
        return {"available": False}
    last = float(s.iloc[-1])
    chg = float(last - s.iloc[-periods_3m]) if len(s) > periods_3m else None
    return {
        "available": True,
        "last": round(last, 3),
        "change_3m": round(chg, 3) if chg is not None else None,
        "direction_3m": None if chg is None else ("rising" if chg > 0 else "falling"),
    }


def yoy_pct(series: pd.Series, periods: int = 12) -> float | None:
    """Year-over-year % change for a monthly index series (e.g. CPI)."""
    s = series.dropna()
    if len(s) <= periods:
        return None
    return round(float(s.iloc[-1] / s.iloc[-1 - periods] - 1) * 100, 2)


def unemployment_sahm_gap(unrate: pd.Series) -> float | None:
    """3-month average unemployment minus its 12-month low (Sahm-rule style, >=0.5 = warning)."""
    s = unrate.dropna()
    if len(s) < 15:
        return None
    avg3 = float(s.iloc[-3:].mean())
    low12 = float(s.iloc[-15:-3].min()) if len(s) >= 15 else float(s.min())
    return round(avg3 - low12, 2)


def classify_regime(metrics: dict) -> str:
    """Simple deterministic regime hint the analyst can confirm or override."""
    score = 0
    curve = metrics.get("yield_curve_10y2y", {})
    if curve.get("available") and curve["last"] < 0:
        score -= 1
    hy = metrics.get("hy_oas", {})
    if hy.get("available"):
        if hy.get("direction_3m") == "rising" and (hy.get("change_3m") or 0) > 0.25:
            score -= 2
        elif hy.get("direction_3m") == "falling":
            score += 1
    nfci = metrics.get("nfci", {})
    if nfci.get("available"):
        score += 1 if nfci["last"] < 0 else -1  # negative NFCI = looser than average
    sahm = metrics.get("unemployment_sahm_gap")
    if sahm is not None and sahm >= 0.5:
        score -= 2
    cpi = metrics.get("cpi_yoy_pct")
    if cpi is not None and cpi > 4:
        score -= 1
    if score >= 2:
        return "expansion / risk-on"
    if score >= 0:
        return "late-cycle / neutral"
    if score >= -2:
        return "slowdown / risk-off tilt"
    return "contraction risk / risk-off"


def compute_credit_macro_metrics(
    macro: dict[str, pd.Series], bars: dict[str, pd.DataFrame]
) -> dict:
    """Credit + macro snapshot for the credit/macro analyst. Missing series degrade gracefully."""
    out: dict = {}

    if "T10Y2Y" in macro:
        snap = series_snapshot(macro["T10Y2Y"])
        snap["inverted"] = snap.get("last", 1) < 0 if snap.get("available") else None
        out["yield_curve_10y2y"] = snap
    if "T10Y3M" in macro:
        snap = series_snapshot(macro["T10Y3M"])
        snap["inverted"] = snap.get("last", 1) < 0 if snap.get("available") else None
        out["yield_curve_10y3m"] = snap
    if "BAMLH0A0HYM2" in macro:
        snap = series_snapshot(macro["BAMLH0A0HYM2"])
        snap["percentile_1y"] = percentile_of_latest(macro["BAMLH0A0HYM2"])
        out["hy_oas"] = snap
    if "BAMLC0A0CM" in macro:
        out["ig_oas"] = series_snapshot(macro["BAMLC0A0CM"])
    if "NFCI" in macro:
        snap = series_snapshot(macro["NFCI"], periods_3m=13)  # weekly series
        snap["note"] = "positive = tighter-than-average financial conditions"
        out["nfci"] = snap
    if "UNRATE" in macro:
        out["unemployment"] = series_snapshot(macro["UNRATE"], periods_3m=3)
        out["unemployment_sahm_gap"] = unemployment_sahm_gap(macro["UNRATE"])
    if "ICSA" in macro:
        claims = macro["ICSA"].dropna()
        if len(claims) >= 26:
            out["initial_claims_vs_26w_avg_pct"] = round(
                float(claims.iloc[-1] / claims.iloc[-26:].mean() - 1) * 100, 1
            )
    if "CPIAUCSL" in macro:
        out["cpi_yoy_pct"] = yoy_pct(macro["CPIAUCSL"])
    if "FEDFUNDS" in macro:
        out["fed_funds"] = series_snapshot(macro["FEDFUNDS"], periods_3m=6)

    # Credit/risk appetite via ETF price action.
    if "HYG" in bars and "LQD" in bars:
        hyg, lqd = bars["HYG"]["close"], bars["LQD"]["close"]
        if len(hyg) > 21 and len(lqd) > 21:
            out["hyg_minus_lqd_return_21d_pct"] = round(
                (float(hyg.iloc[-1] / hyg.iloc[-22] - 1) - float(lqd.iloc[-1] / lqd.iloc[-22] - 1))
                * 100,
                2,
            )
    if "TLT" in bars and len(bars["TLT"]) > 63:
        tlt = bars["TLT"]["close"]
        out["tlt_return_63d_pct"] = round(float(tlt.iloc[-1] / tlt.iloc[-64] - 1) * 100, 2)

    out["regime_hint"] = classify_regime(out)
    return out
