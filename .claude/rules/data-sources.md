---
paths:
  - "src/stock_bot/data/**"
  - "src/stock_bot/metrics/**"
---

# Data Source Rules

Who owns what:

| Source | Used for | Module |
|---|---|---|
| Alpaca (paper keys) | daily OHLCV bars for equities/ETFs, news headlines, account/orders | `data/market.py`, `data/news.py` |
| yfinance | indices Alpaca lacks (`^VIX`, `^VIX3M`, `^VVIX`), fundamentals via `Ticker.info`, fallback bars when Alpaca keys are missing | `data/market.py`, `data/fundamentals.py` |
| FRED (`fredapi`) | macro series: `T10Y2Y`, `T10Y3M`, `BAMLH0A0HYM2` (HY OAS), `BAMLC0A0CM` (IG OAS), `NFCI`, `UNRATE`, `ICSA`, `CPIAUCSL`, `FEDFUNDS` | `data/macro.py` |

Rules:

- Every fetch goes through `data/cache.py` (parquet + TTL). Do not call APIs directly from
  metrics/, agents/, or the CLI.
- Every fetcher accepts `as_of: date | None`; when set, return data strictly ≤ `as_of`
  (point-in-time correctness for backtests — no look-ahead).
- Metrics functions are pure: DataFrame/Series in, dict/float out. No network, no cache access.
- Rate limits to respect: yfinance is unauthenticated (batch downloads, don't loop per ticker),
  FRED allows ~120 req/min (cache for ≥ 12h), Alpaca free tier is 200 req/min.
- Free-data honesty: true NYSE advance/decline isn't available free. Breadth uses documented
  proxies (SPY:RSP ratio, sector ETF relative strength, watchlist % above 50/200DMA).
