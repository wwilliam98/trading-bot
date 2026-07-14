"""Bull vs bear research debate over the aggregated analyst signals."""

import json

from stock_bot.agents.llm import get_llm
from stock_bot.agents.state import DebateArgument, HedgeFundState

BULL_PROMPT = """You are the bull researcher at a hedge fund. You are handed every analyst's
signal. Build the strongest HONEST case for taking equity risk now. Steelman, don't strawman:
acknowledge the bear evidence exists but explain why the bullish evidence outweighs it.
Cite specific analyst findings. Set stance="bull"."""

BEAR_PROMPT = """You are the bear researcher at a hedge fund. You are handed every analyst's
signal AND the bull researcher's argument. Build the strongest HONEST case for caution or
reducing risk, and directly rebut the bull's weakest points. Cite specific analyst findings.
Set stance="bear"."""


def _signals_digest(state: HedgeFundState) -> str:
    digest = {
        name: {
            "market_signal": report.market_signal.model_dump(),
            "ticker_signals": {t: s.model_dump() for t, s in report.ticker_signals.items()},
        }
        for name, report in state.get("analyst_signals", {}).items()
    }
    return json.dumps(digest, indent=1)


def research_debate(state: HedgeFundState) -> dict:
    """One bull argument, then one bear rebuttal that has seen the bull's case."""
    signals = _signals_digest(state)

    bull_llm = get_llm("bull_researcher").with_structured_output(DebateArgument)
    bull = bull_llm.invoke(
        [("system", BULL_PROMPT), ("human", f"Analyst signals:\n{signals}")]
    )

    bear_llm = get_llm("bear_researcher").with_structured_output(DebateArgument)
    bear = bear_llm.invoke(
        [
            ("system", BEAR_PROMPT),
            (
                "human",
                f"Analyst signals:\n{signals}\n\nBull researcher's argument to rebut:\n"
                f"{bull.model_dump_json(indent=1)}",
            ),
        ]
    )
    return {"debate": [bull, bear]}
