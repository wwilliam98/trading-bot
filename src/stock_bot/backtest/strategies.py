"""Backtest strategies: the free deterministic quant composite and the LLM agent replay."""

import logging

import pandas as pd

from stock_bot.metrics.technicals import momentum_12_1, roc, sma

logger = logging.getLogger(__name__)


class QuantMomentumStrategy:
    """Deterministic composite: weekly cross-sectional momentum with a regime filter.

    - Regime filter: all cash when SPY closes below its 200-day SMA (don't fight the tape).
    - Selection: rank watchlist by 12-1 momentum (fallback: 60-day ROC when history is
      short); hold the top `top_n` names that are also above their own 100-day SMA.
    - Sizing: equal weight across holdings, capped at `max_weight` each.
    """

    name = "quant"

    def __init__(self, watchlist: list[str], top_n: int = 5, max_weight: float = 0.2):
        self.watchlist = watchlist
        self.top_n = top_n
        self.max_weight = max_weight

    def rebalance_dates(self, trading_days: pd.DatetimeIndex) -> set[pd.Timestamp]:
        # Mondays (or the first trading day of the window).
        return set(trading_days[trading_days.weekday == 0]) | {trading_days[0]}

    def target_weights(
        self,
        as_of: pd.Timestamp,
        history: dict[str, pd.DataFrame],
        current_weights: dict[str, float],
        portfolio_value: float,
    ) -> dict[str, float]:
        spy = history.get("SPY")
        if spy is not None and len(spy) >= 200:
            spy_close = spy["close"]
            if spy_close.iloc[-1] < sma(spy_close, 200).iloc[-1]:
                return {}  # risk-off: cash

        scores: dict[str, float] = {}
        for symbol in self.watchlist:
            df = history.get(symbol)
            if df is None or len(df) < 120:
                continue
            close = df["close"]
            if close.iloc[-1] < sma(close, 100).iloc[-1]:
                continue  # only own names in their own uptrend
            score = momentum_12_1(close)
            if score is None:
                score_series = roc(close, 60)
                score = float(score_series.iloc[-1]) if pd.notna(score_series.iloc[-1]) else None
            if score is not None and score > 0:
                scores[symbol] = score

        if not scores:
            return {}
        top = sorted(scores, key=scores.get, reverse=True)[: self.top_n]
        weight = min(1.0 / len(top), self.max_weight)
        return {symbol: weight for symbol in top}


class PortfolioBuyHoldStrategy:
    """Buy a fixed set of weights on day one and hold — for benchmarking actual holdings.

    Weights should sum to ~1.0 (fully invested); the point is to measure stock selection
    against the benchmark, not cash drag.
    """

    name = "portfolio"

    def __init__(self, weights: dict[str, float]):
        self.weights = weights

    def rebalance_dates(self, trading_days: pd.DatetimeIndex) -> set[pd.Timestamp]:
        return {trading_days[0]}

    def target_weights(
        self,
        as_of: pd.Timestamp,
        history: dict[str, pd.DataFrame],
        current_weights: dict[str, float],
        portfolio_value: float,
    ) -> dict[str, float]:
        return {t: w for t, w in self.weights.items() if t in history}


class AgentReplayStrategy:
    """Replays the full LLM pipeline at a sampled cadence. Costs API credits.

    Fundamentals caveat: yfinance has no free point-in-time fundamentals, so the
    fundamental analyst abstains (neutral, confidence 0) at every historical date instead
    of seeing today's numbers. The replay therefore runs on four analysts' views.
    """

    name = "agents"

    def __init__(self, watchlist: list[str], sample_freq: str = "W-MON"):
        self.watchlist = watchlist
        self.sample_freq = sample_freq

    def rebalance_dates(self, trading_days: pd.DatetimeIndex) -> set[pd.Timestamp]:
        targets = pd.date_range(trading_days[0], trading_days[-1], freq=self.sample_freq)
        chosen = set()
        for target in targets:
            eligible = trading_days[trading_days >= target]
            if len(eligible):
                chosen.add(eligible[0])
        return chosen | {trading_days[0]}

    def n_rebalances(self, trading_days: pd.DatetimeIndex) -> int:
        return len(self.rebalance_dates(trading_days))

    def target_weights(
        self,
        as_of: pd.Timestamp,
        history: dict[str, pd.DataFrame],
        current_weights: dict[str, float],
        portfolio_value: float,
    ) -> dict[str, float]:
        from stock_bot.agents.orchestrator import run_pipeline
        from stock_bot.config import get_config
        from stock_bot.execution.portfolio import PortfolioState, Position
        from stock_bot.execution.risk_limits import apply_risk_limits

        closes = {
            sym: float(df["close"].iloc[-1])
            for sym, df in history.items()
            if sym in self.watchlist and len(df)
        }
        invested = sum(current_weights.values())
        positions = {
            sym: Position(
                quantity=w * portfolio_value / closes[sym],
                avg_entry_price=closes[sym],
                market_value=w * portfolio_value,
            )
            for sym, w in current_weights.items()
            if sym in closes and w > 0
        }
        sim_portfolio = PortfolioState(
            equity=portfolio_value,
            cash=portfolio_value * max(1 - invested, 0.0),
            positions=positions,
        )

        state = run_pipeline(
            tickers=self.watchlist,
            as_of=as_of.date(),
            portfolio=sim_portfolio.to_state_dict(),
        )
        decision = state.get("portfolio_decision")
        if not decision:
            logger.warning("No decision at %s — keeping previous weights", as_of.date())
            return current_weights

        result = apply_risk_limits(
            decision.decisions,
            sim_portfolio,
            get_config().risk,
            state["market_data"].get("last_closes", closes),
            risk_assessment=state.get("risk_assessment"),
        )
        weights = dict(current_weights)
        for d in result.approved:
            price = closes.get(d.ticker) or state["market_data"]["last_closes"].get(d.ticker)
            if not price:
                continue
            delta = d.quantity * price / portfolio_value
            new_weight = weights.get(d.ticker, 0.0) + (delta if d.action == "buy" else -delta)
            weights[d.ticker] = max(new_weight, 0.0)
        return {sym: w for sym, w in weights.items() if w > 1e-6}
