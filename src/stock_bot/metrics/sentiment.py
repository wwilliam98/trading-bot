"""Fear/greed composite from free inputs (CNN-style, using available proxies)."""

import pandas as pd

from stock_bot.metrics.breadth import new_highs_lows
from stock_bot.metrics.technicals import sma


def scale(value: float, worst: float, best: float) -> float:
    """Linearly map value to 0-100 where `worst` -> 0 and `best` -> 100, clamped."""
    if best == worst:
        return 50.0
    score = (value - worst) / (best - worst) * 100
    return round(min(100.0, max(0.0, score)), 1)


def _return_pct(close: pd.Series, days: int) -> float | None:
    if len(close) <= days:
        return None
    return float(close.iloc[-1] / close.iloc[-days - 1] - 1) * 100


def compute_fear_greed(
    spy_close: pd.Series,
    vix: pd.Series,
    hyg_close: pd.Series,
    lqd_close: pd.Series,
    tlt_close: pd.Series,
    watchlist_frames: dict[str, pd.DataFrame],
) -> dict:
    """Composite 0 (extreme fear) - 100 (extreme greed) from available components."""
    components: dict[str, float] = {}

    # 1. Market momentum: SPY vs its 125-day average.
    if len(spy_close) >= 125:
        ma125 = sma(spy_close, 125).iloc[-1]
        if not pd.isna(ma125):
            gap_pct = float(spy_close.iloc[-1] / ma125 - 1) * 100
            components["market_momentum"] = scale(gap_pct, -8, 8)

    # 2. Price strength: net new 20d highs across the watchlist.
    if watchlist_frames:
        hl = new_highs_lows(watchlist_frames, 20)
        n = max(len(watchlist_frames), 1)
        components["price_strength"] = scale(hl["net"] / n, -0.5, 0.5)

    # 3. Volatility: VIX vs its 50-day average (higher VIX = fear).
    if len(vix) >= 50:
        vix_ma = sma(vix, 50).iloc[-1]
        if not pd.isna(vix_ma):
            vix_gap = float(vix.iloc[-1] / vix_ma - 1) * 100
            components["volatility"] = scale(-vix_gap, -30, 30)

    # 4. Safe-haven demand: SPY 20d return minus TLT 20d return.
    spy_r, tlt_r = _return_pct(spy_close, 20), _return_pct(tlt_close, 20)
    if spy_r is not None and tlt_r is not None:
        components["safe_haven_demand"] = scale(spy_r - tlt_r, -8, 8)

    # 5. Junk-bond demand: HYG 20d return minus LQD 20d return.
    hyg_r, lqd_r = _return_pct(hyg_close, 20), _return_pct(lqd_close, 20)
    if hyg_r is not None and lqd_r is not None:
        components["junk_bond_demand"] = scale(hyg_r - lqd_r, -3, 3)

    if not components:
        return {"available": False}
    composite = round(sum(components.values()) / len(components), 1)
    if composite < 25:
        label = "extreme fear"
    elif composite < 45:
        label = "fear"
    elif composite <= 55:
        label = "neutral"
    elif composite <= 75:
        label = "greed"
    else:
        label = "extreme greed"
    return {"available": True, "composite": composite, "label": label, "components": components}
