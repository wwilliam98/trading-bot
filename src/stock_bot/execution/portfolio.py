"""Pure portfolio-state helpers shared by the broker, risk checks, and backtester."""

from pydantic import BaseModel, Field


class Position(BaseModel):
    quantity: float
    avg_entry_price: float
    market_value: float
    unrealized_pl_pct: float | None = None


class PortfolioState(BaseModel):
    equity: float
    cash: float
    buying_power: float | None = None
    positions: dict[str, Position] = Field(default_factory=dict)
    drawdown_pct: float | None = None  # decline from peak equity, positive number

    def exposure_pct(self) -> float:
        """Long market value as % of equity."""
        if self.equity <= 0:
            return 0.0
        long_value = sum(p.market_value for p in self.positions.values() if p.market_value > 0)
        return long_value / self.equity * 100

    def to_state_dict(self) -> dict:
        """Plain dict for the LangGraph state / LLM payloads."""
        return {
            "equity": round(self.equity, 2),
            "cash": round(self.cash, 2),
            "exposure_pct": round(self.exposure_pct(), 1),
            "drawdown_pct": self.drawdown_pct,
            "positions": {
                t: {
                    "quantity": p.quantity,
                    "avg_entry_price": p.avg_entry_price,
                    "market_value": round(p.market_value, 2),
                    "unrealized_pl_pct": p.unrealized_pl_pct,
                }
                for t, p in self.positions.items()
            },
        }


def drawdown_from_peak(equity_series: list[float]) -> float | None:
    """Current % decline from the running peak of an equity history."""
    values = [v for v in equity_series if v and v > 0]
    if len(values) < 2:
        return None
    peak = max(values)
    return round((peak - values[-1]) / peak * 100, 2)
