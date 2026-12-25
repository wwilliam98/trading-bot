"""Broker order plumbing against a fake Alpaca client (no network, paper-only class)."""

from datetime import datetime
from types import SimpleNamespace

import pytest
from alpaca.common.exceptions import APIError

from stock_bot.agents.state import TradeDecision
from stock_bot.execution.broker import PaperBroker
from stock_bot.execution.exit_rules import TAKE_PROFIT, rule_from_order_id


def _api_error(status: int) -> APIError:
    http_error = SimpleNamespace(response=SimpleNamespace(status_code=status))
    return APIError('{"code": 1, "message": "x"}', http_error)


class FakeClient:
    def __init__(self, held_qty=10.0, open_orders=(), closed_orders=(), fail_on=None):
        self.held_qty = held_qty
        self.open_orders = list(open_orders)
        self.closed_orders = list(closed_orders)
        self.submitted = []
        self.cancelled = []
        self.fail_on = fail_on  # order class name whose submit raises

    def get_orders(self, request):
        status = str(getattr(request.status, "value", request.status))
        return self.open_orders if status == "open" else self.closed_orders

    def cancel_order_by_id(self, order_id):
        self.cancelled.append(order_id)

    def get_order_by_id(self, order_id):
        return SimpleNamespace(status="canceled")

    def get_open_position(self, ticker):
        if self.held_qty == 0:
            raise _api_error(404)
        if self.held_qty < 0:
            raise _api_error(503)
        reserved = sum(r.qty for r in self.submitted if str(r.side.value) == "sell")
        return SimpleNamespace(qty=str(self.held_qty), qty_available=str(self.held_qty - reserved))

    def submit_order(self, request):
        if self.fail_on and type(request).__name__ == self.fail_on:
            raise _api_error(403)
        self.submitted.append(request)
        return SimpleNamespace(id=f"order-{len(self.submitted)}", status="accepted")


def _broker(client: FakeClient) -> PaperBroker:
    broker = object.__new__(PaperBroker)  # skip __init__: no keys, no network
    broker._client = client
    return broker


def _decision(action, qty, **kw):
    return TradeDecision(
        ticker="AAPL", action=action, quantity=qty, confidence=90, reasoning="r", **kw
    )


def _tif(request) -> str:
    return str(getattr(request.time_in_force, "value", request.time_in_force))


def test_market_buy_stop_is_good_till_cancelled():
    client = FakeClient()
    _broker(client).submit(_decision("buy", 5, stop_loss=180.0))
    (request,) = client.submitted
    assert _tif(request) == "gtc" and request.stop_loss.stop_price == 180.0


def test_limit_buy_stays_day_order():
    client = FakeClient()
    _broker(client).submit(
        _decision("buy", 5, stop_loss=180.0, order_type="limit", limit_price=195.0)
    )
    assert _tif(client.submitted[0]) == "day"


def test_partial_sell_cancels_stop_and_rearms_it_for_the_rest():
    stop = SimpleNamespace(id="stop-1", stop_price="181.5", status="new")
    client = FakeClient(held_qty=10, open_orders=[stop])
    receipt = _broker(client).submit(_decision("sell", 5), exit_rule=TAKE_PROFIT)
    assert client.cancelled == ["stop-1"]
    sell, rearm = client.submitted
    assert sell.qty == 5 and rule_from_order_id(sell.client_order_id) == TAKE_PROFIT
    assert rearm.qty == 5 and rearm.stop_price == 181.5 and _tif(rearm) == "gtc"
    assert "re-armed stop" in receipt


def test_full_sell_does_not_rearm_and_leaves_held_legs_and_other_sells_alone():
    stop = SimpleNamespace(id="stop-1", stop_price="181.5", status="new")
    held_leg = SimpleNamespace(id="leg-2", stop_price="170", status="held")
    limit_sell = SimpleNamespace(id="sell-3", stop_price=None, status="new")
    client = FakeClient(held_qty=10, open_orders=[stop, held_leg, limit_sell])
    _broker(client).submit(_decision("sell", 10))
    assert client.cancelled == ["stop-1"]
    (sell,) = client.submitted
    assert sell.qty == 10 and sell.client_order_id is None


def test_sell_is_capped_to_shares_still_held():
    client = FakeClient(held_qty=3)
    receipt = _broker(client).submit(_decision("sell", 10))
    assert client.submitted[0].qty == 3 and "SELL 3 AAPL" in receipt
    empty = FakeClient(held_qty=0)
    assert "skipped" in _broker(empty).submit(_decision("sell", 10))
    assert not empty.submitted


@pytest.mark.parametrize("filled_qty", ["0", None])
def test_filled_orders_skips_unfilled(filled_qty):
    when = datetime(2026, 3, 2, 15, 0)
    orders = [
        SimpleNamespace(
            side="buy",
            filled_qty="4",
            filled_at=when,
            updated_at=None,
            submitted_at=when,
            client_order_id="c1",
        ),
        SimpleNamespace(
            side="sell",
            filled_qty=filled_qty,
            filled_at=None,
            updated_at=when,
            submitted_at=when,
            client_order_id="c2",
        ),
    ]
    fills = _broker(FakeClient(closed_orders=orders)).filled_orders("AAPL")
    assert [(f.side, f.quantity, f.filled_on.isoformat()) for f in fills] == [
        ("buy", 4.0, "2026-03-02")
    ]


def test_failed_sell_puts_the_stop_back_on_every_share():
    stop = SimpleNamespace(id="stop-1", stop_price="181.5", status="new")
    client = FakeClient(held_qty=10, open_orders=[stop], fail_on="MarketOrderRequest")
    with pytest.raises(APIError):
        _broker(client).submit(_decision("sell", 4))
    (rearm,) = client.submitted
    assert type(rearm).__name__ == "StopOrderRequest" and rearm.qty == 10


def test_position_lookup_error_is_not_mistaken_for_no_position():
    stop = SimpleNamespace(id="stop-1", stop_price="181.5", status="new")
    client = FakeClient(held_qty=-1, open_orders=[stop])  # 503 from the positions endpoint
    with pytest.raises(APIError):
        _broker(client).submit(_decision("sell", 4))
    assert not client.submitted  # the stop re-place also failed to read the position


def test_failed_rearm_is_reported_not_raised():
    stop = SimpleNamespace(id="stop-1", stop_price="181.5", status="new")
    client = FakeClient(held_qty=10, open_orders=[stop], fail_on="StopOrderRequest")
    receipt = _broker(client).submit(_decision("sell", 4))
    assert "WARNING: could not re-arm" in receipt and client.submitted[0].qty == 4


def test_submit_orders_keeps_going_after_a_failure():
    from rich.console import Console

    from stock_bot.execution.exits import submit_orders

    class Flaky:
        def __init__(self):
            self.calls = []

        def submit(self, decision, exit_rule=None):
            self.calls.append((decision.ticker, exit_rule))
            if decision.ticker == "AAPL":
                raise _api_error(403)
            return "ok"

    broker = Flaky()
    decisions = [
        _decision("sell", 1),
        TradeDecision(ticker="MSFT", action="sell", quantity=2, confidence=100, reasoning="r"),
    ]
    console = Console(record=True, width=200)
    failures = submit_orders(broker, decisions, {"MSFT": TAKE_PROFIT}, console)
    assert failures == 1 and broker.calls == [("AAPL", None), ("MSFT", TAKE_PROFIT)]
    out = console.export_text()
    assert "FAILED SELL 1 AAPL" in out and "1 of 2 paper order(s) failed" in out
    assert "Submitted all" not in out


def test_fills_carry_ticker_and_order_type():
    when = datetime(2026, 3, 2, 15, 0)
    stop_fill = SimpleNamespace(
        symbol="AAPL",
        side="sell",
        type=SimpleNamespace(value="stop"),
        filled_qty="5",
        filled_at=when,
        updated_at=None,
        submitted_at=when,
        client_order_id="leg",
    )
    (fill,) = _broker(FakeClient(closed_orders=[stop_fill])).recent_sell_fills(7)
    assert (fill.ticker, fill.order_type, fill.side) == ("AAPL", "stop", "sell")
