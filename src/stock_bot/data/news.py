"""Recent news headlines via the Alpaca News API. Degrades to [] without keys."""

import logging
from datetime import date, datetime, timedelta

import pandas as pd

from stock_bot.config import get_secrets
from stock_bot.data import cache

logger = logging.getLogger(__name__)

NEWS_TTL = 1 * cache.HOUR


def get_news(
    symbols: list[str], days: int = 5, limit: int = 40, as_of: date | None = None
) -> list[dict]:
    """Recent headlines for `symbols`: [{headline, symbols, created_at, source, summary}]."""
    secrets = get_secrets()
    if not secrets.has_alpaca:
        logger.warning("Alpaca keys not set — sentiment analyst runs without news")
        return []

    end = datetime.combine(as_of, datetime.min.time()) if as_of else datetime.now()
    start = end - timedelta(days=days)
    key = f"news_{'_'.join(sorted(symbols))}_{end.date()}"

    def fetch() -> pd.DataFrame:
        from alpaca.data.historical.news import NewsClient
        from alpaca.data.requests import NewsRequest

        client = NewsClient(secrets.alpaca_paper_api_key, secrets.alpaca_paper_secret_key)
        request = NewsRequest(
            symbols=",".join(symbols), start=start, end=end, limit=limit, include_content=False
        )
        articles = client.get_news(request).data.get("news", [])
        rows = [
            {
                "headline": a.headline,
                "symbols": ",".join(a.symbols or []),
                "created_at": str(a.created_at),
                "source": a.source or "",
                "summary": (a.summary or "")[:300],
            }
            for a in articles
        ]
        return pd.DataFrame(rows)

    try:
        df = cache.cached_frame(key, NEWS_TTL, fetch)
    except Exception as exc:
        logger.warning("News fetch failed: %s", exc)
        return []
    if df is None or df.empty:
        return []
    return df.to_dict("records")
