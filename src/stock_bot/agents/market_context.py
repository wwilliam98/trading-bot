"""Deterministic data-prep node: fetch everything once, compute all metrics, no LLM."""

import logging

import pandas as pd

from stock_bot.agents.state import HedgeFundState
from stock_bot.data import fundamentals as fundamentals_data
from stock_bot.data import macro as macro_data
from stock_bot.data import news as news_data
from stock_bot.data.market import (
    MARKET_ETFS,
    SECTOR_ETFS,
    get_daily_bars,
    get_index_series,
)
from stock_bot.metrics.breadth import compute_breadth_metrics
from stock_bot.metrics.credit_macro import compute_credit_macro_metrics
from stock_bot.metrics.fundamentals import summarize_fundamentals
from stock_bot.metrics.sentiment import compute_fear_greed
from stock_bot.metrics.technicals import compute_ticker_metrics
from stock_bot.metrics.volatility import compute_volatility_metrics

logger = logging.getLogger(__name__)

_EMPTY = pd.Series(dtype=float)


def _close(frames: dict[str, pd.DataFrame], symbol: str) -> pd.Series:
    return frames[symbol]["close"] if symbol in frames else _EMPTY


def market_context(state: HedgeFundState) -> dict:
    """Build the full deterministic metrics blob the analysts will interpret."""
    tickers = state["tickers"]
    as_of = state.get("as_of")
    warnings: list[str] = []

    equities = list(dict.fromkeys([*tickers, *MARKET_ETFS, *SECTOR_ETFS]))
    bars = get_daily_bars(equities, as_of=as_of)
    watchlist_frames = {t: bars[t] for t in tickers if t in bars}
    market_frames = {s: bars[s] for s in MARKET_ETFS if s in bars}
    sector_frames = {s: bars[s] for s in SECTOR_ETFS if s in bars}
    missing = [t for t in tickers if t not in bars]
    if missing:
        warnings.append(f"no price data for: {', '.join(missing)}")

    vix = get_index_series("^VIX", as_of=as_of)
    vix3m = get_index_series("^VIX3M", as_of=as_of)
    vvix = get_index_series("^VVIX", as_of=as_of)
    if vix.empty:
        warnings.append("VIX unavailable")

    macro = macro_data.get_macro_series(as_of=as_of)
    if not macro:
        warnings.append("FRED macro series unavailable (no key or fetch failure)")

    headlines = news_data.get_news(tickers, as_of=as_of)
    if not headlines:
        warnings.append("no news headlines available")

    raw_fundamentals = fundamentals_data.get_fundamentals(tickers, as_of=as_of)
    if not fundamentals_data.available_as_of(as_of):
        warnings.append("fundamentals withheld: no point-in-time history for a past date")
    elif not raw_fundamentals:
        warnings.append("fundamentals unavailable")

    spy_close = _close(market_frames, "SPY")
    market_data = {
        "ticker_technicals": {
            t: compute_ticker_metrics(df) for t, df in watchlist_frames.items()
        },
        "breadth": compute_breadth_metrics(watchlist_frames, market_frames, sector_frames),
        "volatility": compute_volatility_metrics(vix, vix3m, vvix, spy_close),
        "fear_greed": compute_fear_greed(
            spy_close,
            vix,
            _close(market_frames, "HYG"),
            _close(market_frames, "LQD"),
            _close(market_frames, "TLT"),
            watchlist_frames,
        ),
        "news": headlines,
        "credit_macro": compute_credit_macro_metrics(macro, market_frames),
        "fundamentals": {
            t: summarize_fundamentals(info) for t, info in raw_fundamentals.items()
        },
        "last_closes": {
            t: round(float(df["close"].iloc[-1]), 2) for t, df in watchlist_frames.items()
        },
        "data_warnings": warnings,
    }
    if warnings:
        logger.warning("market_context degraded: %s", "; ".join(warnings))
    return {"market_data": market_data}
