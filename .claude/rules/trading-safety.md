# Trading Safety Rules (non-negotiable)

- **Paper trading only.** `TradingClient` must always be constructed with `paper=True`. Never add
  a code path, flag, or config option that connects to a live brokerage account.
- Environment variables are deliberately named `ALPACA_PAPER_API_KEY` / `ALPACA_PAPER_SECRET_KEY`.
  Never rename them to generic names and never read `ALPACA_API_KEY`-style live-looking vars.
- Never read, print, log, or commit the contents of `.env`. Never hardcode API keys.
- Risk limits in `src/stock_bot/execution/risk_limits.py` are **hard code checks** applied after
  the LLM decides. Never move risk enforcement into a prompt, and never weaken or bypass a limit
  unless the user explicitly asks for that specific change.
- `stockbot run` must stay dry-run by default; placing orders must always require the explicit
  `--execute` flag. Never allowlist `stockbot run --execute` in settings.
- Never place orders as a side effect of `analyze`, `backtest`, `status`, or any data command.
- The output of this bot is not financial advice; keep disclaimers in README and reports intact.
