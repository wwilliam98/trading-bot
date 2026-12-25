"""Paper-only Alpaca broker wrapper. There is deliberately no way to reach a live account."""

import logging
import uuid
from datetime import datetime, time, timedelta
from time import monotonic, sleep

from stock_bot.agents.state import TradeDecision
from stock_bot.config import get_secrets
from stock_bot.execution.exit_rules import Fill, exit_order_id
from stock_bot.execution.portfolio import PortfolioState, Position, drawdown_from_peak

logger = logging.getLogger(__name__)

_CLOSED_STATUSES = {"canceled", "filled", "expired", "rejected", "replaced"}


def _enum_str(value: object) -> str:
    return str(getattr(value, "value", value))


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

    def submit(self, decision: TradeDecision, exit_rule: str | None = None) -> str:
        """Place one approved paper order; returns a short human-readable receipt.

        Buys with a stop_loss attach it as an OTO leg. Market buys use good-till-cancelled
        so the stop keeps protecting the position after the first day (a leg shares its
        parent's time in force). Limit buys stay DAY so a stale entry can't fill days later;
        the code-side hard stop covers those positions. Sells go through `_submit_sell`.
        """
        if decision.action == "sell":
            return self._submit_sell(decision, exit_rule)

        from alpaca.trading.enums import OrderClass, OrderSide, TimeInForce
        from alpaca.trading.requests import StopLossRequest

        is_limit = decision.order_type == "limit" and bool(decision.limit_price)
        common: dict = {
            "symbol": decision.ticker,
            "qty": decision.quantity,
            "side": OrderSide.BUY,
            "time_in_force": TimeInForce.DAY,
        }
        if decision.stop_loss:
            common["order_class"] = OrderClass.OTO
            common["stop_loss"] = StopLossRequest(stop_price=round(decision.stop_loss, 2))
            if not is_limit:
                common["time_in_force"] = TimeInForce.GTC
        return self._send(decision, decision.quantity, common, is_limit, None)

    def _submit_sell(self, decision: TradeDecision, exit_rule: str | None) -> str:
        """Sell held shares, keeping a protective stop on whatever is not being sold.

        An open stop holds its shares, so it is cancelled first. Whatever happens next, the
        stop is put back: for the shares left after the sell, or for every available share
        if the sell itself could not be placed. `exit_rule` tags the order id so
        once-per-position rules can see it later.
        """
        from alpaca.trading.enums import OrderSide, TimeInForce

        ticker = decision.ticker
        stop_price = self._cancel_open_stops(ticker)
        try:
            available = self._available_quantity(ticker)
            quantity = min(decision.quantity, available)
            if quantity <= 0:
                receipt = f"SELL {ticker} skipped: no shares available to sell"
            else:
                common: dict = {
                    "symbol": ticker,
                    "qty": quantity,
                    "side": OrderSide.SELL,
                    "time_in_force": TimeInForce.DAY,
                }
                if exit_rule:
                    common["client_order_id"] = exit_order_id(exit_rule, uuid.uuid4().hex[:12])
                is_limit = decision.order_type == "limit" and bool(decision.limit_price)
                receipt = self._send(decision, quantity, common, is_limit, exit_rule)
        except Exception:
            # Never leave the position without its stop because the sell failed.
            if stop_price is not None:
                self._restore_stop(ticker, stop_price)
            raise
        remaining = available - max(quantity, 0)
        if stop_price is not None and remaining > 0:
            receipt += "; " + self._restore_stop(ticker, stop_price, remaining)
        return receipt

    def _send(
        self,
        decision: TradeDecision,
        quantity: int,
        common: dict,
        is_limit: bool,
        exit_rule: str | None,
    ) -> str:
        from alpaca.trading.requests import LimitOrderRequest, MarketOrderRequest

        if is_limit:
            request = LimitOrderRequest(limit_price=round(decision.limit_price, 2), **common)
        else:
            request = MarketOrderRequest(**common)
        order = self._client.submit_order(request)
        receipt = (
            f"{decision.action.upper()} {quantity} {decision.ticker} "
            f"({decision.order_type}{f', exit rule {exit_rule}' if exit_rule else ''}) "
            f"— order {order.id}, status {order.status}"
        )
        logger.info("Submitted paper order: %s", receipt)
        return receipt

    def _cancel_open_stops(self, ticker: str) -> float | None:
        """Cancel open stop orders for `ticker`; returns the tightest stop price cancelled.

        Only stop-type sells are touched, so an earlier sell from the same run stays open.
        """
        from alpaca.common.exceptions import APIError
        from alpaca.trading.enums import OrderSide, QueryOrderStatus
        from alpaca.trading.requests import GetOrdersRequest

        orders = self._client.get_orders(
            GetOrdersRequest(
                status=QueryOrderStatus.OPEN, symbols=[ticker], side=OrderSide.SELL, limit=100
            )
        )
        # A "held" leg waits on an unfilled parent buy and doesn't reserve any shares yet.
        stops = [o for o in orders if o.stop_price is not None and _enum_str(o.status) != "held"]
        cancelled = []
        for order in stops:
            try:
                self._client.cancel_order_by_id(order.id)
                cancelled.append(order)
            except APIError as exc:
                logger.warning("Could not cancel %s stop %s: %s", ticker, order.id, exc)
        for order in cancelled:
            self._wait_until_closed(order.id)
        if cancelled:
            logger.info("Cancelled %d open stop order(s) for %s", len(cancelled), ticker)
        prices = [float(o.stop_price) for o in cancelled]
        return max(prices) if prices else None

    def _wait_until_closed(self, order_id: object, timeout_s: float = 10.0) -> None:
        """Block until a cancel request settles, so the shares it held are free again."""
        deadline = monotonic() + timeout_s
        while monotonic() < deadline:
            if _enum_str(self._client.get_order_by_id(order_id).status) in _CLOSED_STATUSES:
                return
            sleep(0.25)
        logger.warning("Order %s still open after %.0fs", order_id, timeout_s)

    def _available_quantity(self, ticker: str) -> int:
        """Whole shares held and not already reserved by another open order (0 if none)."""
        from alpaca.common.exceptions import APIError

        try:
            position = self._client.get_open_position(ticker)
        except APIError as exc:
            if exc.status_code == 404:  # Alpaca's answer when no position is open
                return 0
            raise
        available = position.qty_available if position.qty_available is not None else position.qty
        return max(int(float(available)), 0)

    def _restore_stop(self, ticker: str, stop_price: float, quantity: int | None = None) -> str:
        """Good-till-cancelled protective stop for `quantity` (default: all available) shares."""
        from alpaca.trading.enums import OrderSide, TimeInForce
        from alpaca.trading.requests import StopOrderRequest

        try:
            if quantity is None:
                quantity = self._available_quantity(ticker)
            if quantity <= 0:
                return f"no {ticker} shares left to protect"
            order = self._client.submit_order(
                StopOrderRequest(
                    symbol=ticker,
                    qty=quantity,
                    side=OrderSide.SELL,
                    time_in_force=TimeInForce.GTC,
                    stop_price=round(stop_price, 2),
                )
            )
        except Exception as exc:
            logger.error(
                "Could NOT re-place the %s stop at %.2f (%s) — the position has no "
                "broker-side stop until the next run's exit rules",
                ticker,
                stop_price,
                exc,
            )
            return f"WARNING: could not re-arm the {ticker} stop ({exc})"
        logger.info("Re-armed stop for %d %s at %.2f", quantity, ticker, stop_price)
        return f"re-armed stop for {quantity} {ticker} at {stop_price:.2f} (order {order.id})"

    def filled_orders(self, ticker: str) -> list[Fill]:
        """Filled (or partly filled) closed orders for `ticker`, newest first."""
        from alpaca.trading.enums import QueryOrderStatus
        from alpaca.trading.requests import GetOrdersRequest

        return self._fills(
            GetOrdersRequest(status=QueryOrderStatus.CLOSED, symbols=[ticker], limit=500)
        )

    def recent_sell_fills(self, days: int) -> list[Fill]:
        """Filled sells across all tickers submitted in the last `days` calendar days."""
        from alpaca.trading.enums import OrderSide, QueryOrderStatus
        from alpaca.trading.requests import GetOrdersRequest

        after = datetime.combine(datetime.now().date() - timedelta(days=days), time.min)
        return self._fills(
            GetOrdersRequest(
                status=QueryOrderStatus.CLOSED, side=OrderSide.SELL, after=after, limit=500
            )
        )

    def _fills(self, request: object) -> list[Fill]:
        fills = []
        for o in self._client.get_orders(request):
            qty = float(o.filled_qty or 0)
            when = o.filled_at or o.updated_at or o.submitted_at
            if qty <= 0 or when is None:
                continue
            order_type = getattr(o, "type", None) or getattr(o, "order_type", None)
            fills.append(
                Fill(
                    side=_enum_str(o.side),
                    quantity=qty,
                    filled_on=when.date(),
                    client_order_id=o.client_order_id,
                    ticker=str(getattr(o, "symbol", "") or ""),
                    order_type=_enum_str(order_type) if order_type is not None else None,
                )
            )
        return fills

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
