"""Performance metrics for backtest equity curves. Daily-return based, clearly labeled."""

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def performance_metrics(equity: pd.Series, exposure: pd.Series | None = None) -> dict:
    """Standard performance statistics for an equity curve."""
    equity = equity.dropna()
    if len(equity) < 2:
        return {}
    returns = equity.pct_change().dropna()
    years = len(returns) / TRADING_DAYS
    total_return = float(equity.iloc[-1] / equity.iloc[0] - 1)
    cagr = (1 + total_return) ** (1 / years) - 1 if years > 0 else total_return
    vol = float(returns.std(ddof=0) * np.sqrt(TRADING_DAYS))
    downside = returns[returns < 0]
    downside_vol = float(downside.std(ddof=0) * np.sqrt(TRADING_DAYS)) if len(downside) else 0.0
    mean_annual = float(returns.mean() * TRADING_DAYS)

    running_peak = equity.cummax()
    drawdown = (equity - running_peak) / running_peak
    gains = float(returns[returns > 0].sum())
    losses = float(-returns[returns < 0].sum())

    out = {
        "total_return_pct": round(total_return * 100, 2),
        "cagr_pct": round(cagr * 100, 2),
        "volatility_pct": round(vol * 100, 2),
        "sharpe": round(mean_annual / vol, 2) if vol > 0 else None,
        "sortino": round(mean_annual / downside_vol, 2) if downside_vol > 0 else None,
        "max_drawdown_pct": round(float(drawdown.min()) * 100, 2),
        "daily_win_rate_pct": round(float((returns > 0).mean()) * 100, 1),
        "profit_factor_daily": round(gains / losses, 2) if losses > 0 else None,
    }
    if exposure is not None and len(exposure):
        out["avg_exposure_pct"] = round(float(exposure.mean()) * 100, 1)
    return out


def benchmark_curve(close: pd.Series, initial_cash: float) -> pd.Series:
    """Buy-and-hold curve normalized to the starting cash."""
    close = close.dropna()
    if close.empty:
        return pd.Series(dtype=float)
    return close / close.iloc[0] * initial_cash
