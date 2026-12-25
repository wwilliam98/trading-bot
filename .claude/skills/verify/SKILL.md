---
name: verify
description: Run the real stockbot CLI with Alpaca, Claude and market data stubbed, to verify a change at the CLI surface in a keyless cloud session.
---

# Verify stockbot changes without API keys

Cloud sessions have no `.env`, and Yahoo/Alpaca hosts are blocked by the proxy. `drive.py`
patches only the outer edges and then calls the real `stock_bot.cli.app`:

- `alpaca.trading.client.TradingClient` → in-memory paper account persisted in `$FAKE_STATE`
  (JSON), so several CLI runs share state (fills, open stops, `client_order_id`s).
  It asserts `paper=True`.
- `stock_bot.data.market._fetch_bars_alpaca` → deterministic synthetic bars (seeded by crc32
  of the symbol; `PATHS` shapes the held tickers; `NODATA` gets none).
- `stock_bot.agents.llm.get_llm` → canned structured outputs validated by the real pydantic
  schemas. The PM output is nested as a JSON string (the shape that used to crash).
  Override with `PM_RAW='<json>'`. `LLM_MODE=fail` makes every LLM call raise.
- `FAIL_SYM=AAPL` makes the broker reject market orders for that symbol.

## Recipe

```bash
uv sync
cp .claude/skills/verify/*.py /tmp/harness/   # run from outside the repo dir is fine
python /tmp/harness/seed.py /tmp/acct.json     # 5 holdings: hard stop, take profit, trailing, flat, off-watchlist
export FAKE_STATE=/tmp/acct.json
rm -rf data/cache                              # cached parquet from another seed skews prices
uv run python /tmp/harness/drive.py run                       # dry-run
echo y | uv run python /tmp/harness/drive.py run --execute    # paper orders into the fake
LLM_MODE=fail uv run python /tmp/harness/drive.py run         # exits-only fallback
uv run python /tmp/harness/drive.py backtest --start 2026-03-01 --end 2026-12-20 --strategy quant --no-exits
```

## Gotchas

- yfinance/FRED/news failures print lots of ERROR/WARNING noise; it is expected. Filter with grep.
- The fake's portfolio history returns current equity, so the drawdown breaker stays off.
  Change it to test the breaker.
- Rich tables wrap; set `COLUMNS=200` to read whole rows.
- The `stockbot schedule` path is not covered by this harness.
