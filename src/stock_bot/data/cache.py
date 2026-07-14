"""Parquet-backed TTL cache. Every remote fetch in data/ goes through here."""

import hashlib
import logging
import time
from collections.abc import Callable

import pandas as pd

from stock_bot.config import CACHE_DIR

logger = logging.getLogger(__name__)

HOUR = 3600
DAY = 24 * HOUR


def _path_for(key: str):
    digest = hashlib.md5(key.encode()).hexdigest()[:10]
    slug = "".join(c if c.isalnum() or c in "-_" else "_" for c in key)[:60]
    return CACHE_DIR / f"{slug}-{digest}.parquet"


def is_fresh(key: str, ttl_seconds: float) -> bool:
    path = _path_for(key)
    return path.exists() and (time.time() - path.stat().st_mtime) < ttl_seconds


def load(key: str) -> pd.DataFrame | None:
    """Load a cached frame regardless of age; None if absent or unreadable."""
    path = _path_for(key)
    if not path.exists():
        return None
    try:
        return pd.read_parquet(path)
    except Exception:  # corrupt file — treat as a miss
        logger.warning("Corrupt cache file %s; ignoring", path.name)
        return None


def store(key: str, df: pd.DataFrame) -> None:
    if df is None or df.empty:
        return
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(_path_for(key))


def cached_frame(
    key: str, ttl_seconds: float, fetch: Callable[[], pd.DataFrame | None]
) -> pd.DataFrame | None:
    """Return the cached frame for `key` if younger than ttl, else fetch() and store.

    Falls back to a stale cached copy if the fetch fails.
    """
    if is_fresh(key, ttl_seconds):
        cached = load(key)
        if cached is not None:
            return cached
    try:
        df = fetch()
    except Exception as exc:
        stale = load(key)
        if stale is not None:
            logger.warning("Fetch failed for %s (%s); using stale cache", key, exc)
            return stale
        raise
    if df is not None:
        store(key, df)
    return df


def clear() -> int:
    """Delete all cache files; returns how many were removed."""
    if not CACHE_DIR.exists():
        return 0
    files = list(CACHE_DIR.glob("*.parquet"))
    for f in files:
        f.unlink()
    return len(files)
