"""Daily OHLCV bars (Alpaca primary, yfinance fallback) and index series (yfinance).

All frames: tz-naive DatetimeIndex, columns [open, high, low, close, volume].
Every public function accepts `as_of` and returns data strictly at or before it.
"""

import logging
from datetime import date, datetime, timedelta

import pandas as pd

from stock_bot.config import get_secrets
from stock_bot.data import cache

logger = logging.getLogger(__name__)

FETCH_YEARS = 6  # cache a generous window once, slice locally afterwards
BAR_COLUMNS = ["open", "high", "low", "close", "volume"]
BARS_TTL = 12 * cache.HOUR
# Cache key prefix. Bumped when bars became split/dividend adjusted, so raw caches are ignored.
BARS_KEY = "bars_adj_"

# Symbols used by the breadth / volatility / macro metrics beyond the watchlist.
SECTOR_ETFS = ["XLK", "XLF", "XLV", "XLE", "XLI", "XLY", "XLP", "XLU", "XLB", "XLRE", "XLC"]
MARKET_ETFS = ["SPY", "QQQ", "IWM", "RSP", "HYG", "LQD", "TLT"]
INDEX_SYMBOLS = ["^VIX", "^VIX3M", "^VVIX"]


def _normalize_index(df: pd.DataFrame) -> pd.DataFrame:
    idx = pd.DatetimeIndex(df.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    df = df.copy()
    df.index = idx.normalize()
    return df[~df.index.duplicated(keep="last")].sort_index()


def _slice(df: pd.DataFrame, as_of: date | None, lookback_days: int) -> pd.DataFrame:
    end = pd.Timestamp(as_of) if as_of else pd.Timestamp.max
    out = df.loc[df.index <= end]
    if lookback_days:
        out = out.iloc[-lookback_days:]
    return out


def _fetch_bars_alpaca(symbols: list[str]) -> dict[str, pd.DataFrame]:
    from alpaca.data.enums import Adjustment
    from alpaca.data.historical import StockHistoricalDataClient
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame

    secrets = get_secrets()
    client = StockHistoricalDataClient(
        secrets.alpaca_paper_api_key, secrets.alpaca_paper_secret_key
    )
    request = StockBarsRequest(
        symbol_or_symbols=symbols,
        timeframe=TimeFrame.Day,
        # Adjusted like the yfinance fallback. Raw bars jump N-fold across a split, which
        # breaks every indicator and would trip the exit rules on a split day.
        adjustment=Adjustment.ALL,
        start=datetime.now() - timedelta(days=FETCH_YEARS * 365),
        end=datetime.now() - timedelta(minutes=16),  # free tier: no last-15-min SIP data
    )
    frames: dict[str, pd.DataFrame] = {}
    df = client.get_stock_bars(request).df
    if df.empty:
        return frames
    for symbol in df.index.get_level_values("symbol").unique():
        sub = df.xs(symbol, level="symbol")[BAR_COLUMNS]
        frames[symbol] = _normalize_index(sub)
    return frames


def _fetch_bars_yf(symbols: list[str]) -> dict[str, pd.DataFrame]:
    import yfinance as yf

    raw = yf.download(
        symbols,
        period=f"{FETCH_YEARS}y",
        interval="1d",
        auto_adjust=True,
        progress=False,
        group_by="ticker",
    )
    frames: dict[str, pd.DataFrame] = {}
    if raw is None or raw.empty:
        return frames
    for symbol in symbols:
        sub = raw[symbol] if isinstance(raw.columns, pd.MultiIndex) else raw
        sub = sub.rename(columns=str.lower)
        sub = sub.dropna(subset=["close"])
        if sub.empty:
            continue
        frames[symbol] = _normalize_index(sub[BAR_COLUMNS])
    return frames


def _load_bars(symbols: list[str]) -> dict[str, pd.DataFrame]:
    """Per-symbol cache with batched fetching of the misses."""
    frames: dict[str, pd.DataFrame] = {}
    misses: list[str] = []
    for symbol in symbols:
        key = f"{BARS_KEY}{symbol}"
        if cache.is_fresh(key, BARS_TTL):
            cached = cache.load(key)
            if cached is not None:
                frames[symbol] = cached
                continue
        misses.append(symbol)

    if misses:
        fetched: dict[str, pd.DataFrame] = {}
        if get_secrets().has_alpaca:
            try:
                fetched = _fetch_bars_alpaca(misses)
            except Exception as exc:
                logger.warning("Alpaca bars failed (%s); falling back to yfinance", exc)
        still_missing = [s for s in misses if s not in fetched]
        if still_missing:
            try:
                fetched.update(_fetch_bars_yf(still_missing))
            except Exception as exc:
                logger.warning("yfinance bars failed for %s: %s", still_missing, exc)
        for symbol, df in fetched.items():
            cache.store(f"{BARS_KEY}{symbol}", df)
            frames[symbol] = df
        for symbol in misses:
            if symbol not in frames:
                stale = cache.load(f"{BARS_KEY}{symbol}")
                if stale is not None:
                    logger.warning("Using stale bars for %s", symbol)
                    frames[symbol] = stale
    return frames


def get_daily_bars(
    symbols: list[str], as_of: date | None = None, lookback_days: int = 400
) -> dict[str, pd.DataFrame]:
    """Daily OHLCV per symbol, at most `lookback_days` rows ending at `as_of`."""
    loaded = _load_bars(list(dict.fromkeys(symbols)))
    out = {}
    for symbol, df in loaded.items():
        sliced = _slice(df, as_of, lookback_days)
        if not sliced.empty:
            out[symbol] = sliced
    return out


def get_index_series(
    symbol: str, as_of: date | None = None, lookback_days: int = 400
) -> pd.Series:
    """Close series for an index symbol (^VIX, ^VIX3M, ^VVIX) via yfinance."""

    def fetch() -> pd.DataFrame:
        import yfinance as yf

        raw = yf.download(
            symbol, period=f"{FETCH_YEARS}y", interval="1d", auto_adjust=True, progress=False
        )
        if raw is None or raw.empty:
            return pd.DataFrame()
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)
        raw = raw.rename(columns=str.lower).dropna(subset=["close"])
        return _normalize_index(raw[["close"]])

    df = cache.cached_frame(f"index_{symbol}", BARS_TTL, fetch)
    if df is None or df.empty:
        return pd.Series(dtype=float, name=symbol)
    return _slice(df, as_of, lookback_days)["close"].rename(symbol)


def refresh_all(watchlist: list[str]) -> list[str]:
    """Warm the cache for everything the pipeline needs; returns loaded symbols."""
    equities = list(dict.fromkeys([*watchlist, *MARKET_ETFS, *SECTOR_ETFS]))
    loaded = list(get_daily_bars(equities, lookback_days=0).keys())
    for idx in INDEX_SYMBOLS:
        if not get_index_series(idx).empty:
            loaded.append(idx)
    return loaded
