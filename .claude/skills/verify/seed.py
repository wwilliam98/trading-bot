import json, sys
from datetime import datetime, timedelta
now = datetime.now()
def ago(d): return (now - timedelta(days=d)).isoformat()
P = {"AAPL": (50, 200, 182.0, 40), "NVDA": (40, 100, 130.0, 60), "MSFT": (20, 400, 410.0, 45),
     "GOOGL": (30, 150, 155.0, 30), "ZZZ": (100, 50, 44.0, 30)}
orders = []
for t, (q, e, p, d) in P.items():
    orders.append(dict(id=f"buy{t}", symbol=t, side="buy", qty=q, type="market", stop_price=None,
                       status="filled", filled_qty=q, filled_at=ago(d), client_order_id=None,
                       submitted_at=ago(d)))
orders.append(dict(id="stopAAPL", symbol="AAPL", side="sell", qty=50, type="stop",
                   stop_price=170.0, status="new", filled_qty=0, client_order_id=None,
                   submitted_at=ago(40)))
s = {"cash": 30000.0, "orders": orders,
     "positions": {t: {"qty": q, "entry": e, "price": p} for t, (q, e, p, d) in P.items()}}
json.dump(s, open(sys.argv[1], "w"), indent=1)
