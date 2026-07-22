"""Orchestrates scoring: read unscored signals, fetch forward returns, grade, write back.

Ties together the store (I/O), the data layer (prices), and attribution (pure grading).
"""

import logging
from pathlib import Path

from stock_bot.config import get_config
from stock_bot.data.market import get_daily_bars
from stock_bot.ledger import store
from stock_bot.ledger.attribution import forward_return_pct, grade

logger = logging.getLogger(__name__)


def score_matured_signals(db_path: Path = store.DEFAULT_DB) -> dict:
    """Grade every unscored signal whose horizon has elapsed. Returns a small summary.

    Per-ticker signals are graded against the ticker's forward return; market-level signals
    against the configured benchmark (e.g. SPY).
    """
    cfg = get_config()
    horizon = cfg.ledger.score_horizon_days
    band = cfg.ledger.neutral_band_pct
    benchmark = cfg.backtest.benchmark

    pending = store.fetch_unscored_signals(db_path)
    if not pending:
        return {"scored": 0, "still_pending": 0}

    symbols = {s["ticker"] for s in pending if s["ticker"]} | {benchmark}
    bars = get_daily_bars(sorted(symbols), lookback_days=400)
    closes = {sym: df["close"] for sym, df in bars.items()}

    scored = still_pending = 0
    for sig in pending:
        symbol = sig["ticker"] if sig["scope"] == "ticker" else benchmark
        close = closes.get(symbol)
        if close is None or close.empty:
            still_pending += 1
            continue
        ret = forward_return_pct(close, sig["decision_date"], horizon)
        if ret is None:  # not enough elapsed trading days yet
            still_pending += 1
            continue
        store.save_score(sig["id"], horizon, ret, grade(sig["direction"], ret, band), db_path)
        scored += 1
    logger.info("Scored %d signals; %d still awaiting maturity", scored, still_pending)
    return {"scored": scored, "still_pending": still_pending}
