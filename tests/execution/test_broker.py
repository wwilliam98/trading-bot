"""Broker order plumbing against a fake Alpaca client (no network, paper-only class)."""

from datetime import datetime
from types import SimpleNamespace

import pytest

from stock_bot.agents.state import TradeDecision
from stock_bot.execution.broker import PaperBroker
from stock_bot.execution.exit_rules import TAKE_PROFIT, rule_from_order_id


class FakeClient:
    def __init__(self, held_qty=10.0, open_orders=(), closed_orders=()):
        self.held_qty = held_qty
        self.open_orders = list(open_orders)
        self.closed_orders = list(closed_orders)
        self.submitted = []
        self.cancelled = []

    def get_orders(self, request):
        status = str(getattr(request.status, "value", request.status))
        return self.open_orders if status == "open" else self.closed_orders

    def cancel_order_by_id(self, order_id):
        self.cancelled.append(order_id)

    def get_order_by_id(self, order_id):
        return SimpleNamespace(status="canceled")

    def get_open_position(self, ticker):
        return SimpleNamespace(qty=str(self.held_qty))

    def submit_order(self, request):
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


def test_full_sell_does_not_rearm_and_held_legs_are_left_alone():
    stop = SimpleNamespace(id="stop-1", stop_price="181.5", status="new")
    held_leg = SimpleNamespace(id="leg-2", stop_price="170", status="held")
    client = FakeClient(held_qty=10, open_orders=[stop, held_leg])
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
