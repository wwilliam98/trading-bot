"""SQLite persistence for the decision ledger. I/O only — grading logic lives in attribution.

Schema:
- runs      : one row per pipeline invocation
- signals   : one row per analyst signal (market-level or per-ticker), scored later
- decisions : one row per portfolio-manager trade decision (recorded for the audit trail)
"""

import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date, datetime
from pathlib import Path

from stock_bot.config import PROJECT_ROOT

DEFAULT_DB = PROJECT_ROOT / "data" / "ledger.db"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id        TEXT PRIMARY KEY,
    created_at    TEXT NOT NULL,
    decision_date TEXT NOT NULL,
    tickers       TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS signals (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id        TEXT NOT NULL,
    analyst       TEXT NOT NULL,
    scope         TEXT NOT NULL,           -- 'market' or 'ticker'
    ticker        TEXT,                    -- NULL for market-level signals
    direction     TEXT NOT NULL,
    confidence    INTEGER NOT NULL,
    reasoning     TEXT,
    decision_date TEXT NOT NULL,
    scored_at     TEXT,                    -- NULL until graded
    horizon_days  INTEGER,
    forward_return_pct REAL,
    hit           INTEGER,                 -- 1 / 0 / NULL
    FOREIGN KEY (run_id) REFERENCES runs (run_id)
);
CREATE TABLE IF NOT EXISTS decisions (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id        TEXT NOT NULL,
    ticker        TEXT NOT NULL,
    action        TEXT NOT NULL,
    quantity      INTEGER NOT NULL,
    confidence    INTEGER NOT NULL,
    reasoning     TEXT,
    decision_date TEXT NOT NULL,
    FOREIGN KEY (run_id) REFERENCES runs (run_id)
);
CREATE INDEX IF NOT EXISTS idx_signals_unscored ON signals (scored_at);
"""


@contextmanager
def _connect(db_path: Path) -> Iterator[sqlite3.Connection]:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        conn.executescript(_SCHEMA)
        yield conn
        conn.commit()
    finally:
        conn.close()


def record_run(state: dict, db_path: Path = DEFAULT_DB) -> str:
    """Persist one pipeline run's analyst signals and trade decisions. Returns the run id."""
    run_id = uuid.uuid4().hex[:12]
    decision_date = (state.get("as_of") or date.today()).isoformat()
    tickers = ",".join(state.get("tickers", []))
    signals = state.get("analyst_signals", {})
    decision = state.get("portfolio_decision")

    with _connect(db_path) as conn:
        conn.execute(
            "INSERT INTO runs (run_id, created_at, decision_date, tickers) VALUES (?, ?, ?, ?)",
            (run_id, datetime.now().isoformat(timespec="seconds"), decision_date, tickers),
        )
        for analyst, report in signals.items():
            ms = report.market_signal
            conn.execute(
                "INSERT INTO signals (run_id, analyst, scope, ticker, direction, confidence, "
                "reasoning, decision_date) VALUES (?, ?, 'market', NULL, ?, ?, ?, ?)",
                (run_id, analyst, ms.direction, ms.confidence, ms.reasoning, decision_date),
            )
            for ticker, sig in report.ticker_signals.items():
                conn.execute(
                    "INSERT INTO signals (run_id, analyst, scope, ticker, direction, "
                    "confidence, reasoning, decision_date) VALUES (?, ?, 'ticker', ?, ?, ?, ?, ?)",
                    (run_id, analyst, ticker, sig.direction, sig.confidence, sig.reasoning,
                     decision_date),
                )
        if decision is not None:
            for d in decision.decisions:
                conn.execute(
                    "INSERT INTO decisions (run_id, ticker, action, quantity, confidence, "
                    "reasoning, decision_date) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (run_id, d.ticker, d.action, d.quantity, d.confidence, d.reasoning,
                     decision_date),
                )
    return run_id


def fetch_unscored_signals(db_path: Path = DEFAULT_DB) -> list[dict]:
    """Signals that have not yet been graded."""
    with _connect(db_path) as conn:
        rows = conn.execute(
            "SELECT id, analyst, scope, ticker, direction, confidence, decision_date "
            "FROM signals WHERE scored_at IS NULL"
        ).fetchall()
    return [dict(r) for r in rows]


def save_score(
    signal_id: int, horizon_days: int, forward_return_pct: float, hit: bool,
    db_path: Path = DEFAULT_DB,
) -> None:
    with _connect(db_path) as conn:
        conn.execute(
            "UPDATE signals SET scored_at = ?, horizon_days = ?, forward_return_pct = ?, "
            "hit = ? WHERE id = ?",
            (datetime.now().isoformat(timespec="seconds"), horizon_days,
             round(forward_return_pct, 4), int(hit), signal_id),
        )


def fetch_scored_signals(db_path: Path = DEFAULT_DB) -> list[dict]:
    """All graded signals, for attribution."""
    with _connect(db_path) as conn:
        rows = conn.execute(
            "SELECT analyst, scope, ticker, direction, confidence, forward_return_pct, hit, "
            "horizon_days FROM signals WHERE scored_at IS NOT NULL"
        ).fetchall()
    return [dict(r) for r in rows]


def counts(db_path: Path = DEFAULT_DB) -> dict:
    """Summary counts for `stockbot ledger status`."""
    with _connect(db_path) as conn:
        runs = conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
        total = conn.execute("SELECT COUNT(*) FROM signals").fetchone()[0]
        scored = conn.execute(
            "SELECT COUNT(*) FROM signals WHERE scored_at IS NOT NULL"
        ).fetchone()[0]
        decisions = conn.execute("SELECT COUNT(*) FROM decisions").fetchone()[0]
        first = conn.execute("SELECT MIN(decision_date) FROM runs").fetchone()[0]
        last = conn.execute("SELECT MAX(decision_date) FROM runs").fetchone()[0]
    return {
        "runs": runs, "signals": total, "signals_scored": scored,
        "signals_pending": total - scored, "decisions": decisions,
        "first_run": first, "last_run": last,
    }


def clear(db_path: Path = DEFAULT_DB) -> None:
    if db_path.exists():
        db_path.unlink()
