"""Paper-only Alpaca broker wrapper. There is deliberately no way to reach a live account."""

import logging
from datetime import datetime, time

from stock_bot.agents.state import TradeDecision
from stock_bot.config import get_secrets
from stock_bot.execution.portfolio import PortfolioState, Position, drawdown_from_peak

logger = logging.getLogger(__name__)


class PaperBroker:
    """Wraps alpaca-py's TradingClient with paper=True hardcoded and verified."""

    def __init__(self) -> None:
        secrets = get_secrets()
        if not secrets.has_alpaca:
            raise RuntimeError(
                "Alpaca paper keys not set — fill ALPACA_PAPER_API_KEY / "
                "ALPACA_PAPER_SECRET_KEY in .env (Paper Trading section of the dashboard)"
            )
        from alpaca.trading.client import TradingClient

        # SAFETY: paper=True is hardcoded. Never parameterize this.
        self._client = TradingClient(
            secrets.alpaca_paper_api_key, secrets.alpaca_paper_secret_key, paper=True
        )
        account = self._client.get_account()
        # Alpaca paper account numbers start with "PA" — verify before anything else.
        if not str(account.account_number).startswith("PA"):
            raise RuntimeError(
                f"Account {account.account_number} does not look like a PAPER account — refusing."
            )
        self._account = account

    def portfolio_state(self) -> PortfolioState:
        """Current account snapshot including drawdown from 1-year peak equity."""
        account = self._client.get_account()
        positions = {}
        for p in self._client.get_all_positions():
            positions[p.symbol] = Position(
                quantity=float(p.qty),
                avg_entry_price=float(p.avg_entry_price),
                market_value=float(p.market_value),
                unrealized_pl_pct=round(float(p.unrealized_plpc) * 100, 2)
                if p.unrealized_plpc is not None
                else None,
            )
        return PortfolioState(
            equity=float(account.equity),
            cash=float(account.cash),
            buying_power=float(account.buying_power),
            positions=positions,
            drawdown_pct=self._drawdown_pct(float(account.equity)),
        )

    def _drawdown_pct(self, current_equity: float) -> float | None:
        try:
            from alpaca.trading.requests import GetPortfolioHistoryRequest

            history = self._client.get_portfolio_history(
                GetPortfolioHistoryRequest(period="1A", timeframe="1D")
            )
            series = [float(v) for v in (history.equity or []) if v is not None]
            series.append(current_equity)
            return drawdown_from_peak(series)
        except Exception as exc:
            logger.warning("Portfolio history unavailable (%s); drawdown breaker inactive", exc)
            return None

    def orders_today(self) -> int:
        """Number of orders submitted since midnight (for the daily order budget)."""
        from alpaca.trading.enums import QueryOrderStatus
        from alpaca.trading.requests import GetOrdersRequest

        midnight = datetime.combine(datetime.now().date(), time.min)
        orders = self._client.get_orders(
            GetOrdersRequest(status=QueryOrderStatus.ALL, after=midnight, limit=200)
        )
        return len(orders)

    def submit(self, decision: TradeDecision) -> str:
        """Place one approved paper order; returns a short human-readable receipt."""
        from alpaca.trading.enums import OrderClass, OrderSide, TimeInForce
        from alpaca.trading.requests import (
            LimitOrderRequest,
            MarketOrderRequest,
            StopLossRequest,
        )

        side = OrderSide.BUY if decision.action == "buy" else OrderSide.SELL
        common: dict = {
            "symbol": decision.ticker,
            "qty": decision.quantity,
            "side": side,
            "time_in_force": TimeInForce.DAY,
        }
        if decision.action == "buy" and decision.stop_loss:
            common["order_class"] = OrderClass.OTO
            common["stop_loss"] = StopLossRequest(stop_price=round(decision.stop_loss, 2))

        if decision.order_type == "limit" and decision.limit_price:
            request = LimitOrderRequest(limit_price=round(decision.limit_price, 2), **common)
        else:
            request = MarketOrderRequest(**common)

        order = self._client.submit_order(request)
        receipt = (
            f"{decision.action.upper()} {decision.quantity} {decision.ticker} "
            f"({decision.order_type}) — order {order.id}, status {order.status}"
        )
        logger.info("Submitted paper order: %s", receipt)
        return receipt

    def open_orders(self) -> list[dict]:
        from alpaca.trading.enums import QueryOrderStatus
        from alpaca.trading.requests import GetOrdersRequest

        orders = self._client.get_orders(GetOrdersRequest(status=QueryOrderStatus.OPEN))
        return [
            {
                "symbol": o.symbol,
                "side": str(o.side.value if o.side else "?"),
                "qty": float(o.qty) if o.qty else None,
                "type": str(o.order_type.value if o.order_type else "?"),
                "status": str(o.status.value if o.status else "?"),
                "submitted_at": str(o.submitted_at),
            }
            for o in orders
        ]
