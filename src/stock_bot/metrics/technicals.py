"""Technical indicators over daily OHLCV frames (columns: open/high/low/close/volume)."""

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def sma(close: pd.Series, window: int) -> pd.Series:
    return close.rolling(window).mean()


def ema(close: pd.Series, window: int) -> pd.Series:
    return close.ewm(span=window, adjust=False).mean()


def rsi(close: pd.Series, window: int = 14) -> pd.Series:
    """Wilder's RSI, 0-100."""
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / window, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / window, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    out = 100 - 100 / (1 + rs)
    return out.fillna(50.0)


def macd(
    close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Returns (macd_line, signal_line, histogram)."""
    line = ema(close, fast) - ema(close, slow)
    sig = line.ewm(span=signal, adjust=False).mean()
    return line, sig, line - sig


def roc(close: pd.Series, window: int) -> pd.Series:
    """Rate of change over `window` days, in percent."""
    return close.pct_change(window) * 100


def bollinger_zscore(close: pd.Series, window: int = 20) -> pd.Series:
    """How many rolling standard deviations price sits from its rolling mean."""
    mean = close.rolling(window).mean()
    std = close.rolling(window).std(ddof=0)
    return (close - mean) / std.replace(0, np.nan)


def atr(df: pd.DataFrame, window: int = 14) -> pd.Series:
    """Wilder's Average True Range."""
    prev_close = df["close"].shift()
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1 / window, adjust=False).mean()


def obv(df: pd.DataFrame) -> pd.Series:
    """On-balance volume."""
    direction = np.sign(df["close"].diff()).fillna(0)
    return (direction * df["volume"]).cumsum()


def realized_vol(close: pd.Series, window: int = 20) -> pd.Series:
    """Annualized realized volatility in percent."""
    return close.pct_change().rolling(window).std(ddof=0) * np.sqrt(TRADING_DAYS) * 100


def momentum_12_1(close: pd.Series) -> float | None:
    """Classic 12-1 momentum: 12-month return excluding the most recent month, in %."""
    if len(close) < TRADING_DAYS + 1:
        return None
    return float((close.iloc[-21] / close.iloc[-TRADING_DAYS] - 1) * 100)


def _last(series: pd.Series) -> float | None:
    if series.empty or pd.isna(series.iloc[-1]):
        return None
    return round(float(series.iloc[-1]), 3)


def compute_ticker_metrics(df: pd.DataFrame) -> dict:
    """Compact per-ticker technical snapshot for the quant analyst. Missing values are None."""
    close = df["close"]
    out: dict = {"last_close": _last(close), "history_days": int(len(df))}
    if len(df) < 30:
        out["note"] = "insufficient history for most indicators"
        return out

    sma50, sma200 = sma(close, 50), sma(close, 200)
    out["pct_vs_sma50"] = (
        round(float(close.iloc[-1] / sma50.iloc[-1] - 1) * 100, 2)
        if not pd.isna(sma50.iloc[-1])
        else None
    )
    out["pct_vs_sma200"] = (
        round(float(close.iloc[-1] / sma200.iloc[-1] - 1) * 100, 2)
        if not pd.isna(sma200.iloc[-1])
        else None
    )
    out["golden_cross"] = (
        bool(sma50.iloc[-1] > sma200.iloc[-1]) if not pd.isna(sma200.iloc[-1]) else None
    )
    out["rsi14"] = _last(rsi(close))
    _, _, hist = macd(close)
    out["macd_histogram"] = _last(hist)
    out["roc_20d_pct"] = _last(roc(close, 20))
    out["roc_60d_pct"] = _last(roc(close, 60)) if len(close) > 60 else None
    out["bollinger_zscore"] = _last(bollinger_zscore(close))
    atr_series = atr(df)
    out["atr_pct"] = (
        round(float(atr_series.iloc[-1] / close.iloc[-1]) * 100, 2)
        if not pd.isna(atr_series.iloc[-1])
        else None
    )
    obv_series = obv(df)
    obv_sma20 = obv_series.rolling(20).mean()
    out["obv_above_20d_avg"] = (
        bool(obv_series.iloc[-1] > obv_sma20.iloc[-1]) if not pd.isna(obv_sma20.iloc[-1]) else None
    )
    out["momentum_12_1_pct"] = (
        round(momentum_12_1(close), 2) if momentum_12_1(close) is not None else None
    )
    out["realized_vol_20d_pct"] = _last(realized_vol(close))
    vol20 = df["volume"].rolling(20).mean()
    vol60 = df["volume"].rolling(60).mean()
    out["volume_20d_vs_60d"] = (
        round(float(vol20.iloc[-1] / vol60.iloc[-1]), 2)
        if len(df) >= 60 and vol60.iloc[-1] > 0
        else None
    )
    return out
