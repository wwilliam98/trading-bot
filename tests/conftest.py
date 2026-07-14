"""Shared synthetic fixtures — no network access in tests, ever."""

import numpy as np
import pandas as pd
import pytest


def make_ohlcv(
    days: int = 300,
    start_price: float = 100.0,
    drift: float = 0.0005,
    vol: float = 0.01,
    seed: int = 7,
) -> pd.DataFrame:
    """Deterministic geometric random-walk OHLCV frame."""
    rng = np.random.default_rng(seed)
    returns = rng.normal(drift, vol, days)
    close = start_price * np.exp(np.cumsum(returns))
    open_ = np.concatenate([[start_price], close[:-1]])
    high = np.maximum(open_, close) * (1 + rng.uniform(0, 0.005, days))
    low = np.minimum(open_, close) * (1 - rng.uniform(0, 0.005, days))
    volume = rng.integers(1_000_000, 5_000_000, days).astype(float)
    index = pd.bdate_range(end="2025-06-30", periods=days)
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume}, index=index
    )


@pytest.fixture
def ohlcv() -> pd.DataFrame:
    return make_ohlcv()


@pytest.fixture
def uptrend() -> pd.DataFrame:
    return make_ohlcv(drift=0.003, vol=0.005, seed=1)


@pytest.fixture
def downtrend() -> pd.DataFrame:
    return make_ohlcv(drift=-0.003, vol=0.005, seed=2)
