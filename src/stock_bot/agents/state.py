"""Shared graph state and the structured schemas every LLM output must use."""

import json
from datetime import date
from typing import Annotated, Literal, TypedDict

from pydantic import BaseModel, Field, field_validator, model_validator

Direction = Literal["bullish", "bearish", "neutral"]


def _parse_if_json_string(value: object) -> object:
    """Models occasionally emit nested structures as JSON strings — coerce before validating.

    Uses raw_decode so trailing garbage (e.g. a stray closing brace, which Sonnet has
    produced in practice) doesn't break the parse. Recurses into dict values and list
    items so per-entry JSON strings are coerced too.
    """
    if isinstance(value, str):
        stripped = value.lstrip()
        # Only parse strings that look like JSON containers. raw_decode would also
        # "parse" a leading scalar — turning prose like "358x P/E is extreme" into 358.
        if not stripped.startswith(("{", "[")):
            return value
        try:
            parsed, _ = json.JSONDecoder().raw_decode(stripped)
        except json.JSONDecodeError:
            return value
        return parsed
    if isinstance(value, dict):
        return {k: _parse_if_json_string(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_parse_if_json_string(v) for v in value]
    return value


def _lowercase_if_string(value: object) -> object:
    """Normalize enum-ish fields: models sometimes emit 'BUY' / 'Bullish' etc."""
    return value.strip().lower() if isinstance(value, str) else value


class Signal(BaseModel):
    """One analyst opinion: direction, conviction, and a short justification."""

    direction: Direction
    confidence: int = Field(ge=0, le=100, description="Conviction 0-100")
    reasoning: str = Field(description="At most three sentences grounded in the given metrics")

    _lower = field_validator("direction", mode="before")(_lowercase_if_string)


class AnalystReport(BaseModel):
    """What every analyst node returns."""

    market_signal: Signal = Field(description="Overall stance from this analyst's domain")
    ticker_signals: dict[str, Signal] = Field(
        default_factory=dict, description="Per-ticker signals (per-ticker analysts only)"
    )

    _coerce = field_validator("market_signal", "ticker_signals", mode="before")(
        _parse_if_json_string
    )


class DebateArgument(BaseModel):
    stance: Literal["bull", "bear"]
    argument: str = Field(description="The core case, one paragraph")
    strongest_points: list[str] = Field(
        default_factory=list, description="2-4 bullet points"
    )

    _lower = field_validator("stance", mode="before")(_lowercase_if_string)

    @field_validator("strongest_points", mode="before")
    @classmethod
    def _coerce_points(cls, value: object) -> object:
        """Accept a JSON-string list, or split a prose string into bullet lines."""
        value = _parse_if_json_string(value)
        if isinstance(value, str):
            lines = [line.strip("•-* \t") for line in value.splitlines() if line.strip()]
            return lines or [value]
        return value


class RiskAssessment(BaseModel):
    market_risk_level: Literal["low", "moderate", "elevated", "high"]
    max_position_pct_override: float | None = Field(
        default=None,
        description="Tighter single-position cap (% of equity) than the config default",
    )
    vetoed_tickers: dict[str, str] = Field(
        default_factory=dict, description="Ticker -> reason for refusing new exposure"
    )
    notes: str = Field(default="", description="Key risks the portfolio manager must respect")

    _coerce = field_validator("vetoed_tickers", mode="before")(_parse_if_json_string)
    _lower = field_validator("market_risk_level", mode="before")(_lowercase_if_string)


class TradeDecision(BaseModel):
    ticker: str
    action: Literal["buy", "sell", "hold"]
    quantity: int = Field(ge=0, description="Whole shares; 0 for hold")
    order_type: Literal["market", "limit"] = "market"
    limit_price: float | None = None
    stop_loss: float | None = Field(
        default=None, description="Optional protective stop price for buys"
    )
    confidence: int = Field(ge=0, le=100)
    reasoning: str

    _lower = field_validator("action", "order_type", mode="before")(_lowercase_if_string)


class PortfolioDecision(BaseModel):
    # Optional with None default: the PM occasionally omits it despite prompting, and a
    # burned retry costs more than rendering "unspecified".
    market_stance: Direction | None = Field(
        default=None, description="Overall stance: bullish, bearish, or neutral. Required."
    )
    decisions: list[TradeDecision]
    summary: str = Field(
        default="", description="Two or three sentences explaining the overall plan"
    )

    _coerce = field_validator("decisions", mode="before")(_parse_if_json_string)
    _lower = field_validator("market_stance", mode="before")(_lowercase_if_string)

    @model_validator(mode="before")
    @classmethod
    def _unwrap_nested_decision(cls, data: object) -> object:
        """Hoist a whole decision the model nested inside `decisions`.

        Models sometimes emit {"decisions": {"decisions": [...], "market_stance": ...,
        "summary": ...}}. Unwrap it, keeping any top-level stance/summary the model also gave.
        """
        if not isinstance(data, dict):
            return data
        inner = _parse_if_json_string(data.get("decisions"))
        if not (isinstance(inner, dict) and "decisions" in inner):
            return data
        merged = {k: v for k, v in inner.items() if k in cls.model_fields}
        top_level = {k: v for k, v in data.items() if k != "decisions" and v not in (None, "")}
        merged.update(top_level)
        merged["decisions"] = inner["decisions"]
        return merged


def merge_dicts(left: dict, right: dict) -> dict:
    """Reducer that lets parallel analyst nodes write into the same state key."""
    return {**left, **right}


class HedgeFundState(TypedDict, total=False):
    tickers: list[str]
    as_of: date | None
    portfolio: dict  # {"equity": float, "cash": float, "positions": {ticker: {...}}}
    market_data: dict  # deterministic metrics blobs prepared by market_context
    analyst_signals: Annotated[dict[str, AnalystReport], merge_dicts]
    debate: list[DebateArgument]
    risk_assessment: RiskAssessment
    portfolio_decision: PortfolioDecision
