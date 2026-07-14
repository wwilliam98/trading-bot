---
name: run-pipeline
description: Run the full trading pipeline (data refresh, analyst signals, decisions) and interpret the results. Use when asked to "run the bot", "analyze the market", or check what the hedge fund would do today.
allowed-tools: Bash(uv run stockbot data *) Bash(uv run stockbot analyze *) Bash(uv run stockbot run)
---

# Run the Trading Pipeline

1. Warm the cache first so agent runs don't stall on API calls:
   `uv run stockbot data refresh`
2. Run the pipeline in dry-run mode (never skip this step):
   `uv run stockbot run`
3. Read the output:
   - **Analyst signal table** — one row per analyst: direction (bullish/bearish/neutral),
     confidence 0-100, one-line reasoning. Per-ticker signals from quant + fundamental analysts.
   - **Debate summary** — the bull and bear researchers' strongest points.
   - **Risk assessment** — vetoes and position-size caps, with reasons.
   - **Proposed orders** — what the portfolio manager wants to do, after hard risk limits.
4. Summarize for the user: overall market stance, strongest per-ticker convictions, and what
   the proposed orders are. Note any analysts that ran degraded (missing data).
5. **Executing orders**: only run `uv run stockbot run --execute` if the user explicitly asks to
   place the paper trades in this conversation. Never run it proactively — it always prompts.

A full markdown report is saved to `reports/` — link the user to it.

Cost note: one full run makes ~8-9 Claude calls (~$0.10-$0.40 on the default Sonnet 5 config).
