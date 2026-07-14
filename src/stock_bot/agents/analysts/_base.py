"""Shared plumbing for analyst nodes: metrics dict in, structured AnalystReport out."""

import json

from stock_bot.agents.llm import get_llm
from stock_bot.agents.state import AnalystReport

COMMON_RULES = """
Rules:
- Use ONLY the metrics provided. Never invent numbers.
- If a metric block is missing or marked unavailable, work with what remains and say so
  briefly in your reasoning — do not refuse.
- reasoning: at most three sentences, citing the specific metrics that drove the call.
- confidence: 0-100. Use <50 when evidence is mixed or data is degraded.
"""


def run_analyst(agent_name: str, system_prompt: str, payload: dict) -> AnalystReport:
    """Invoke one analyst LLM with a metrics payload and get a validated AnalystReport."""
    llm = get_llm(agent_name).with_structured_output(AnalystReport)
    body = json.dumps(payload, indent=1, default=str)
    return llm.invoke(
        [
            ("system", system_prompt + COMMON_RULES),
            ("human", f"Metrics as of the analysis date:\n{body}"),
        ]
    )
