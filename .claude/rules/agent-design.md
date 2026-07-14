---
paths:
  - "src/stock_bot/agents/**"
---

# Agent Design Rules

- Every analyst is two layers: deterministic metrics (from `stock_bot.metrics`) + LLM
  interpretation. The LLM receives a metrics dict and returns a structured signal. The LLM never
  computes indicator values; the metrics layer never calls an LLM.
- All LLM calls go through `agents/llm.py::get_llm(agent_name)` so per-agent models stay
  configurable from `config/config.yaml`. Never instantiate `ChatAnthropic` elsewhere.
- Every LLM output is a pydantic schema via `.with_structured_output(...)` — never parse free
  text, never regex an LLM response.
- Analysts return `{"analyst_signals": {"<agent_name>": AnalystReport(...)}}` so the fan-in
  reducer can merge parallel results. Never mutate other keys of `HedgeFundState` from an analyst.
- Prompts live as module-level constants in the agent's own module.
- Market-level analysts (breadth, sentiment/vol, credit/macro) emit one market signal;
  per-ticker analysts (quant, fundamental) also emit a signal per ticker.
- Keep agents resilient: if a data source failed upstream, the analyst should still run on the
  metrics that exist and say so in its reasoning, not crash the graph.
