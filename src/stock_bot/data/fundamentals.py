"""Company fundamentals snapshot via yfinance (cached daily).

Note: yfinance only exposes *current* fundamentals — there is no free point-in-time
history. So for a past `as_of` (agent-replay backtests) nothing is returned rather than
today's numbers, which would let the backtest see the future.
"""

import logging
from datetime import date

import pandas as pd

from stock_bot.data import cache

logger = logging.getLogger(__name__)

FUNDAMENTALS_TTL = 24 * cache.HOUR

_FIELDS = [
    "trailingPE",
    "forwardPE",
    "priceToSalesTrailing12Months",
    "enterpriseToEbitda",
    "trailingPegRatio",
    "profitMargins",
    "grossMargins",
    "returnOnEquity",
    "debtToEquity",
    "revenueGrowth",
    "earningsGrowth",
    "freeCashflow",
    "marketCap",
    "dividendYield",
]


def available_as_of(as_of: date | None) -> bool:
    """Whether fundamentals exist for `as_of`: only today's are available, never history."""
    return as_of is None or as_of >= date.today()


def get_fundamentals(symbols: list[str], as_of: date | None = None) -> dict[str, dict]:
    """Selected fundamental fields per symbol: {symbol: {field: value|None}}.

    Returns {} for a past `as_of`, since only current fundamentals can be fetched.
    """
    if not available_as_of(as_of):
        return {}

    def fetch() -> pd.DataFrame:
        import yfinance as yf

        rows = []
        for symbol in symbols:
            try:
                info = yf.Ticker(symbol).info or {}
            except Exception as exc:
                logger.warning("Fundamentals fetch failed for %s: %s", symbol, exc)
                info = {}
            row: dict = {"symbol": symbol}
            for field in _FIELDS:
                value = info.get(field)
                row[field] = float(value) if isinstance(value, int | float) else None
            rows.append(row)
        return pd.DataFrame(rows)

    key = f"fundamentals_{'_'.join(sorted(symbols))}"
    try:
        df = cache.cached_frame(key, FUNDAMENTALS_TTL, fetch)
    except Exception as exc:
        logger.warning("Fundamentals unavailable: %s", exc)
        return {}
    if df is None or df.empty:
        return {}
    out: dict[str, dict] = {}
    for record in df.to_dict("records"):
        symbol = record.pop("symbol")
        out[symbol] = {k: (None if pd.isna(v) else v) for k, v in record.items()}
    return out
