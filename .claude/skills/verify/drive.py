"""Verification harness: runs the real `stockbot` CLI with Alpaca + Claude + market data stubbed.

State of the fake paper account persists in $FAKE_STATE (JSON) across invocations.
Usage: python drive.py <cli args...>   env: FAKE_STATE, LLM_MODE=ok|fail
"""
import json, os, sys, uuid, zlib
from datetime import date, datetime, timedelta
from types import SimpleNamespace as NS

import numpy as np
import pandas as pd

STATE = os.environ["FAKE_STATE"]
os.environ["ALPACA_PAPER_API_KEY"] = "fake"
os.environ["ALPACA_PAPER_SECRET_KEY"] = "fake"
os.environ["ANTHROPIC_API_KEY"] = "fake"
TODAY = date.today()


def load():
    with open(STATE) as f:
        return json.load(f)


def save(s):
    with open(STATE, "w") as f:
        json.dump(s, f, indent=1, default=str)


# ---------- synthetic bars ----------
PATHS = {  # ticker: (start, mid, mid_day_from_end, last)
    "AAPL": (210, 205, 30, 182.0),
    "NVDA": (90, 100, 60, 130.0),
    "MSFT": (380, 500, 20, 410.0),
    "GOOGL": (150, 152, 30, 155.0),
    "ZZZ": (55, 50, 30, 44.0),
}


def bars_for(sym: str) -> pd.DataFrame:
    idx = pd.bdate_range(end=TODAY - timedelta(days=1), periods=400)
    rng = np.random.default_rng(zlib.crc32(sym.encode()))
    if sym in PATHS:
        a, m, k, z = PATHS[sym]
        n = len(idx)
        first = np.linspace(a, m, n - k)
        second = np.linspace(m, z, k + 1)[1:]
        close = np.concatenate([first, second]) * (1 + rng.normal(0, 0.002, n))
        close[-1] = z
    else:
        close = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.012, len(idx))))
    df = pd.DataFrame(
        {"open": close, "high": close * 1.01, "low": close * 0.99, "close": close,
         "volume": 1e6}, index=idx)
    return df


import stock_bot.data.market as market  # noqa: E402

market._fetch_bars_alpaca = lambda syms: {s: bars_for(s) for s in syms if s != "NODATA"}
market._fetch_bars_yf = lambda syms: {}

# ---------- fake Alpaca TradingClient ----------
from alpaca.common.exceptions import APIError  # noqa: E402


class FakeClient:
    def __init__(self, key, secret, paper=None, **kw):
        assert paper is True, "TradingClient constructed without paper=True!"

    def get_account(self):
        s = load()
        mv = sum(p["qty"] * p["price"] for p in s["positions"].values())
        return NS(account_number="PA123FAKE", equity=s["cash"] + mv, cash=s["cash"],
                  buying_power=s["cash"])

    def get_all_positions(self):
        s = load()
        return [NS(symbol=t, qty=p["qty"], avg_entry_price=p["entry"],
                   market_value=p["qty"] * p["price"],
                   unrealized_plpc=p["price"] / p["entry"] - 1) for t, p in s["positions"].items()]

    def get_portfolio_history(self, req):
        return NS(equity=[self.get_account().equity])

    def _orders(self):
        return [NS(**{**o, "status": NS(value=o["status"]), "side": NS(value=o["side"]),
                      "order_type": NS(value=o["type"]),
                      "filled_at": datetime.fromisoformat(o["filled_at"]) if o.get("filled_at") else None,
                      "updated_at": None,
                      "submitted_at": datetime.fromisoformat(o["submitted_at"])})
                for o in load()["orders"]]

    def get_orders(self, req):
        st = str(getattr(req.status, "value", req.status))
        out = []
        for o in self._orders():
            closed = o.status.value in ("filled", "canceled")
            if st == "open" and closed or st == "closed" and not closed:
                continue
            if req.symbols and o.symbol not in req.symbols:
                continue
            if getattr(req, "side", None) and o.side.value != str(req.side.value):
                continue
            if getattr(req, "after", None) and o.submitted_at < req.after:
                continue
            out.append(o)
        return out

    def get_order_by_id(self, oid):
        return next(o for o in self._orders() if o.id == str(oid))

    def cancel_order_by_id(self, oid):
        s = load()
        for o in s["orders"]:
            if o["id"] == str(oid):
                o["status"] = "canceled"
        save(s)
        print(f"    [fake-alpaca] cancel {oid}")

    def get_open_position(self, sym):
        s = load()
        if sym not in s["positions"]:
            raise APIError(json.dumps({"code": 40410000, "message": "position does not exist"}),
                           NS(status_code=404))
        p = s["positions"][sym]
        reserved = sum(o["qty"] for o in s["orders"] if o["symbol"] == sym and o["side"] == "sell"
                       and o["status"] in ("new", "accepted"))
        return NS(qty=p["qty"], qty_available=p["qty"] - reserved)

    def submit_order(self, req):
        s = load()
        side = str(req.side.value)
        tif = str(req.time_in_force.value)
        kind = type(req).__name__
        oid = uuid.uuid4().hex[:8]
        now = datetime.now().isoformat()
        print(f"    [fake-alpaca] submit {kind} {side} {req.qty} {req.symbol} tif={tif}"
              f" class={getattr(req, 'order_class', None) and req.order_class.value}"
              f" stop={getattr(req, 'stop_price', None) or (req.stop_loss.stop_price if getattr(req, 'stop_loss', None) else None)}"
              f" coid={req.client_order_id}")
        sym, qty = req.symbol, float(req.qty)
        if sym == os.environ.get("FAIL_SYM") and kind != "StopOrderRequest":
            raise APIError(json.dumps({"code": 50010000, "message": "simulated broker outage"}), NS(status_code=500))
        if kind == "StopOrderRequest":
            s["orders"].append(dict(id=oid, symbol=sym, side="sell", qty=qty, type="stop",
                                    stop_price=req.stop_price, status="new", filled_qty=0,
                                    client_order_id=req.client_order_id, submitted_at=now))
        else:
            price = s["positions"].get(sym, {}).get("price") or float(bars_for(sym)["close"].iloc[-1])
            if side == "sell":
                p = s["positions"][sym]
                if qty > p["qty"]:
                    raise APIError("insufficient qty", NS(status_code=403))
                p["qty"] -= qty
                s["cash"] += qty * price
                if p["qty"] <= 0:
                    del s["positions"][sym]
            else:
                p = s["positions"].setdefault(sym, {"qty": 0, "entry": price, "price": price})
                p["entry"] = (p["entry"] * p["qty"] + price * qty) / (p["qty"] + qty)
                p["qty"] += qty
                s["cash"] -= qty * price
                if getattr(req, "stop_loss", None):
                    s["orders"].append(dict(id=uuid.uuid4().hex[:8], symbol=sym, side="sell",
                                            qty=qty, type="stop", stop_price=req.stop_loss.stop_price,
                                            status="new", filled_qty=0, client_order_id=None,
                                            submitted_at=now))
            s["orders"].append(dict(id=oid, symbol=sym, side=side, qty=qty, type="market",
                                    stop_price=None, status="filled", filled_qty=qty,
                                    filled_at=now, client_order_id=req.client_order_id,
                                    submitted_at=now))
        save(s)
        return NS(id=oid, status="accepted")


import alpaca.trading.client as tc  # noqa: E402

tc.TradingClient = FakeClient

# ---------- fake Claude ----------
import stock_bot.agents.llm as llm  # noqa: E402
from stock_bot.agents.state import (AnalystReport, DebateArgument, PortfolioDecision,  # noqa
                                    RiskAssessment)

PM_RAW = json.loads(os.environ.get("PM_RAW") or "null") or {
    # Nested the way the model sometimes emits it (the crash PR #3 fixes).
    "decisions": json.dumps({
        "market_stance": "bullish",
        "summary": "Add AMZN and META, trim NVDA, add a bit of AAPL.",
        "decisions": [
            {"ticker": "AAPL", "action": "buy", "quantity": 10, "confidence": 70,
             "reasoning": "Buy the dip.", "stop_loss": 170},
            {"ticker": "AMZN", "action": "buy", "quantity": 400, "confidence": 80,
             "reasoning": "Strong trend.", "stop_loss": 80},
            {"ticker": "META", "action": "buy", "quantity": 300, "confidence": 75,
             "reasoning": "Momentum."},
            {"ticker": "NVDA", "action": "sell", "quantity": 30, "confidence": 70,
             "reasoning": "Take some off."},
            {"ticker": "TSLA", "action": "buy", "quantity": 5, "confidence": 90,
             "reasoning": "Vetoed buy should be rejected."},
            {"ticker": "GOOGL", "action": "hold", "quantity": 0, "confidence": 60,
             "reasoning": "Fine."},
        ]}),
}


class FakeStructured:
    def __init__(self, agent, schema):
        self.agent, self.schema = agent, schema

    def invoke(self, messages):
        if os.environ.get("LLM_MODE") == "fail":
            raise RuntimeError("simulated Anthropic 400: tool_choice not supported")
        sig = {"direction": "bullish", "confidence": 65, "reasoning": "stub"}
        if self.schema is AnalystReport:
            raw = {"market_signal": sig, "ticker_signals": {}}
        elif self.schema is DebateArgument:
            raw = {"stance": "bull" if "bull" in self.agent else "bear", "argument": "stub",
                   "strongest_points": ["a", "b"]}
        elif self.schema is RiskAssessment:
            raw = {"market_risk_level": "moderate",
                   "vetoed_tickers": {"TSLA": "too volatile", "MSFT": "earnings risk"}}
        elif self.schema is PortfolioDecision:
            raw = PM_RAW
        else:
            raise AssertionError(self.schema)
        return self.schema.model_validate(raw)


class FakeLLM:
    def __init__(self, agent):
        self.agent = agent

    def with_structured_output(self, schema, **kw):
        return FakeStructured(self.agent, schema)


llm.get_llm = lambda agent: FakeLLM(agent)

from stock_bot.cli import app  # noqa: E402

sys.argv = ["stockbot", *sys.argv[1:]]
app()
