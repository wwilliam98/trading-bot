"""Market breadth and trend metrics from ETF proxies and the watchlist.

Free-data honesty: true NYSE advance/decline data isn't freely available, so breadth is
proxied via SPY:RSP (cap vs equal weight), sector ETF relative strength, and the share of
watchlist names above their moving averages.
"""

import pandas as pd

from stock_bot.metrics.technicals import sma

SECTOR_NAMES = {
    "XLK": "Technology",
    "XLF": "Financials",
    "XLV": "Health Care",
    "XLE": "Energy",
    "XLI": "Industrials",
    "XLY": "Consumer Discretionary",
    "XLP": "Consumer Staples",
    "XLU": "Utilities",
    "XLB": "Materials",
    "XLRE": "Real Estate",
    "XLC": "Communication Services",
}

DEFENSIVE_SECTORS = {"XLP", "XLU", "XLV"}
CYCLICAL_SECTORS = {"XLK", "XLY", "XLF", "XLI", "XLE", "XLB", "XLC"}


def pct_above_ma(frames: dict[str, pd.DataFrame], window: int) -> float | None:
    """Share (0-100) of symbols trading above their `window`-day SMA."""
    above, counted = 0, 0
    for df in frames.values():
        if len(df) < window:
            continue
        ma = sma(df["close"], window).iloc[-1]
        if pd.isna(ma):
            continue
        counted += 1
        if df["close"].iloc[-1] > ma:
            above += 1
    return round(above / counted * 100, 1) if counted else None


def index_trend(df: pd.DataFrame) -> dict:
    """Trend structure for one index/ETF frame."""
    close = df["close"]
    out: dict = {"last_close": round(float(close.iloc[-1]), 2)}
    for window in (50, 200):
        ma = sma(close, window).iloc[-1] if len(close) >= window else float("nan")
        out[f"above_sma{window}"] = bool(close.iloc[-1] > ma) if not pd.isna(ma) else None
    sma50 = sma(close, 50).iloc[-1] if len(close) >= 50 else float("nan")
    sma200 = sma(close, 200).iloc[-1] if len(close) >= 200 else float("nan")
    out["golden_cross"] = (
        bool(sma50 > sma200) if not (pd.isna(sma50) or pd.isna(sma200)) else None
    )
    out["return_20d_pct"] = (
        round(float(close.iloc[-1] / close.iloc[-21] - 1) * 100, 2) if len(close) > 21 else None
    )
    return out


def ratio_trend(numerator: pd.Series, denominator: pd.Series, window: int = 50) -> dict:
    """Ratio of two close series vs its own SMA — rising SPY:RSP = narrow leadership."""
    ratio = (numerator / denominator).dropna()
    if len(ratio) < window:
        return {"available": False}
    ma = ratio.rolling(window).mean().iloc[-1]
    chg = float(ratio.iloc[-1] / ratio.iloc[-63] - 1) * 100 if len(ratio) > 63 else None
    return {
        "available": True,
        "above_50d_avg": bool(ratio.iloc[-1] > ma),
        "change_63d_pct": round(chg, 2) if chg is not None else None,
    }


def sector_relative_strength(
    sector_frames: dict[str, pd.DataFrame], spy_close: pd.Series
) -> list[dict]:
    """Per-sector 21d/63d excess return vs SPY, sorted strongest first."""
    rows = []
    for symbol, df in sector_frames.items():
        close = df["close"]
        if len(close) < 64 or len(spy_close) < 64:
            continue
        r21 = float(close.iloc[-1] / close.iloc[-22] - 1) - float(
            spy_close.iloc[-1] / spy_close.iloc[-22] - 1
        )
        r63 = float(close.iloc[-1] / close.iloc[-64] - 1) - float(
            spy_close.iloc[-1] / spy_close.iloc[-64] - 1
        )
        rows.append(
            {
                "sector": SECTOR_NAMES.get(symbol, symbol),
                "symbol": symbol,
                "excess_return_21d_pct": round(r21 * 100, 2),
                "excess_return_63d_pct": round(r63 * 100, 2),
            }
        )
    return sorted(rows, key=lambda r: r["excess_return_21d_pct"], reverse=True)


def new_highs_lows(frames: dict[str, pd.DataFrame], window: int = 20) -> dict:
    """Count of symbols at fresh `window`-day highs/lows."""
    highs = lows = 0
    for df in frames.values():
        close = df["close"]
        if len(close) < window:
            continue
        recent = close.iloc[-window:]
        if close.iloc[-1] >= recent.max():
            highs += 1
        elif close.iloc[-1] <= recent.min():
            lows += 1
    return {"new_highs": highs, "new_lows": lows, "net": highs - lows}


def _defensive_rotation(rs_rows: list[dict]) -> bool | None:
    """True when defensive sectors lead cyclicals over 21d (risk-off tell)."""
    def_scores = [r["excess_return_21d_pct"] for r in rs_rows if r["symbol"] in DEFENSIVE_SECTORS]
    cyc_scores = [r["excess_return_21d_pct"] for r in rs_rows if r["symbol"] in CYCLICAL_SECTORS]
    if not def_scores or not cyc_scores:
        return None
    return sum(def_scores) / len(def_scores) > sum(cyc_scores) / len(cyc_scores)


def compute_breadth_metrics(
    watchlist_frames: dict[str, pd.DataFrame],
    market_frames: dict[str, pd.DataFrame],
    sector_frames: dict[str, pd.DataFrame],
) -> dict:
    """Full breadth/trend snapshot for the breadth analyst."""
    out: dict = {
        "watchlist_pct_above_sma50": pct_above_ma(watchlist_frames, 50),
        "watchlist_pct_above_sma200": pct_above_ma(watchlist_frames, 200),
        "watchlist_new_highs_lows_20d": new_highs_lows(watchlist_frames, 20),
    }
    for symbol in ("SPY", "QQQ", "IWM"):
        if symbol in market_frames:
            out[f"{symbol.lower()}_trend"] = index_trend(market_frames[symbol])
    if "SPY" in market_frames and "RSP" in market_frames:
        out["spy_rsp_ratio"] = ratio_trend(
            market_frames["SPY"]["close"], market_frames["RSP"]["close"]
        )
        out["spy_rsp_note"] = "rising ratio = narrow mega-cap leadership (weak breadth)"
    if sector_frames and "SPY" in market_frames:
        rs = sector_relative_strength(sector_frames, market_frames["SPY"]["close"])
        out["sector_relative_strength"] = rs
        out["defensive_rotation_21d"] = _defensive_rotation(rs)
    return out
