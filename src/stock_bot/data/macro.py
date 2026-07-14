"""FRED macro series (cached daily). Degrades to empty dict when no FRED key is set."""

import logging
from datetime import date

import pandas as pd

from stock_bot.config import get_secrets
from stock_bot.data import cache

logger = logging.getLogger(__name__)

FRED_SERIES: dict[str, str] = {
    "T10Y2Y": "10Y-2Y Treasury spread (%)",
    "T10Y3M": "10Y-3M Treasury spread (%)",
    "BAMLH0A0HYM2": "ICE BofA US High Yield OAS (%)",
    "BAMLC0A0CM": "ICE BofA US Corporate (IG) OAS (%)",
    "NFCI": "Chicago Fed National Financial Conditions Index",
    "UNRATE": "Unemployment rate (%)",
    "ICSA": "Initial jobless claims",
    "CPIAUCSL": "CPI, all urban consumers (index)",
    "FEDFUNDS": "Effective federal funds rate (%)",
}

MACRO_TTL = 24 * cache.HOUR


def get_macro_series(as_of: date | None = None) -> dict[str, pd.Series]:
    """All FRED series as {series_id: Series}, sliced to <= as_of."""
    secrets = get_secrets()
    if not secrets.has_fred:
        logger.warning("FRED_API_KEY not set — macro analyst will run degraded")
        return {}

    from fredapi import Fred

    fred = Fred(api_key=secrets.fred_api_key)
    out: dict[str, pd.Series] = {}
    for series_id in FRED_SERIES:

        def fetch(sid: str = series_id) -> pd.DataFrame:
            series = fred.get_series(sid)
            return series.rename("value").to_frame()

        try:
            df = cache.cached_frame(f"fred_{series_id}", MACRO_TTL, fetch)
        except Exception as exc:
            logger.warning("FRED fetch failed for %s: %s", series_id, exc)
            continue
        if df is None or df.empty:
            continue
        series = df["value"].dropna()
        series.index = pd.DatetimeIndex(series.index)
        if as_of is not None:
            series = series.loc[series.index <= pd.Timestamp(as_of)]
        if not series.empty:
            out[series_id] = series
    return out
