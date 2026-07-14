# Python Style

- Type hints on all function signatures. `from __future__ import annotations` not needed (py312).
- Ruff is the linter and formatter; line length 100. Run `uv run ruff check .` before finishing.
- Pydantic models (not raw dicts) at module boundaries: config, LLM outputs, trade decisions.
- No bare `except:`; catch specific exceptions. Data fetchers may catch broad `Exception` only to
  fall back to an alternative source, and must log a warning when they do.
- `pathlib.Path` over `os.path`. All project paths derive from `stock_bot.config.PROJECT_ROOT`.
- Docstrings: one-line summary for public functions; module docstring saying what the module owns.
- Tests live in `tests/`, mirroring the `src/stock_bot/` layout; use synthetic fixture data,
  never network calls.
