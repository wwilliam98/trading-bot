"""Risk manager: judgment layer over the debate. Hard limits are enforced in code later."""

import json

from stock_bot.agents.llm import get_llm
from stock_bot.agents.state import HedgeFundState, RiskAssessment
from stock_bot.config import get_config

RISK_PROMPT = """You are the risk manager at a hedge fund. The analysts and researchers
have spoken; your job is to decide how much rope the portfolio manager gets. You do NOT
pick trades. You may:
- set market_risk_level (low / moderate / elevated / high),
- tighten the single-position cap via max_position_pct_override (never loosen it),
- veto specific tickers (vetoed_tickers: ticker -> one-line reason) when their risk profile
  is unacceptable right now (e.g. extreme volatility, binary event risk, broken trend with
  high conviction from multiple analysts),
- write notes the portfolio manager must respect.

Consider: disagreement between analysts (high disagreement = smaller sizing), volatility
regime, credit/macro warnings, concentration in the current portfolio, and drawdown state.
Note: your assessment guides the PM, but hard limits are enforced in code regardless of
what anyone says — do not restate the config limits as notes, add judgment beyond them."""


def risk_manager(state: HedgeFundState) -> dict:
    signals = {
        name: report.market_signal.model_dump()
        for name, report in state.get("analyst_signals", {}).items()
    }
    payload = {
        "analyst_market_signals": signals,
        "debate": [d.model_dump() for d in state.get("debate", [])],
        "current_portfolio": state.get("portfolio", {}),
        "config_limits": get_config().risk.model_dump(),
        "volatility_snapshot": state["market_data"].get("volatility", {}),
        "data_warnings": state["market_data"].get("data_warnings", []),
    }
    llm = get_llm("risk_manager").with_structured_output(RiskAssessment)
    assessment = llm.invoke(
        [("system", RISK_PROMPT), ("human", json.dumps(payload, indent=1, default=str))]
    )
    # Never allow the LLM to loosen the configured cap.
    cap = get_config().risk.max_position_pct
    if assessment.max_position_pct_override is not None:
        assessment.max_position_pct_override = min(assessment.max_position_pct_override, cap)
    return {"risk_assessment": assessment}
