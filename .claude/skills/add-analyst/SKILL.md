---
name: add-analyst
description: Scaffold a new analyst agent (e.g. insider-activity analyst, seasonality analyst) following the project's metrics-layer/LLM-layer pattern. Use when asked to add a new analyst, signal source, or specialist agent.
---

# Add a New Analyst

Follow this checklist in order. Look at `src/stock_bot/agents/analysts/quant.py` (per-ticker) or
`credit_macro.py` (market-level) as the reference implementation.

1. **Metrics module** — `src/stock_bot/metrics/<name>.py`: pure functions that turn
   DataFrames/Series into a compact metrics dict. No network calls, no LLM. Accepts data computed
   as-of a date (the caller slices).
2. **Tests first-class** — `tests/metrics/test_<name>.py` with synthetic fixture data. Cover
   boundary behavior (empty data, short history) — analysts must degrade, not crash.
3. **Data needs** — if a new source/series is required, add the fetcher to `src/stock_bot/data/`
   going through `cache.py`, with `as_of` support. Update `.claude/rules/data-sources.md`.
4. **Analyst node** — `src/stock_bot/agents/analysts/<name>.py`:
   - module-level prompt constant,
   - build metrics dict → `get_llm("<name>_analyst").with_structured_output(...)`,
   - return `{"analyst_signals": {"<name>_analyst": AnalystReport(...)}}`.
5. **Register in the graph** — add the node in `agents/orchestrator.py` and wire it into the
   parallel fan-out (edge from `market_context`, edge to `research_debate`).
6. **Config** — add the agent key to the `models:` comment block in `config/config.yaml`.
7. **Docs** — mention the analyst in `CLAUDE.md`'s architecture table and the README.
8. **Verify** — `uv run pytest`, `uv run ruff check .`, then `uv run stockbot analyze AAPL` and
   confirm the new analyst's signal appears.
