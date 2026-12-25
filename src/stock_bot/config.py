"""Configuration: secrets from .env, everything else from config/config.yaml."""

from functools import lru_cache
from pathlib import Path

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_FILE = PROJECT_ROOT / "config" / "config.yaml"
CACHE_DIR = PROJECT_ROOT / "data" / "cache"
REPORTS_DIR = PROJECT_ROOT / "reports"


class Secrets(BaseSettings):
    """API keys, loaded from the environment / .env. All optional so that
    keyless workflows (quant backtests on yfinance data) still work."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env", env_file_encoding="utf-8", extra="ignore"
    )

    alpaca_paper_api_key: str = ""
    alpaca_paper_secret_key: str = ""
    anthropic_api_key: str = ""
    fred_api_key: str = ""

    @property
    def has_alpaca(self) -> bool:
        return bool(self.alpaca_paper_api_key and self.alpaca_paper_secret_key)

    @property
    def has_fred(self) -> bool:
        return bool(self.fred_api_key)

    @property
    def has_anthropic(self) -> bool:
        return bool(self.anthropic_api_key)


class ModelsConfig(BaseModel):
    default: str = "claude-sonnet-5"
    max_tokens: int = 4096
    # Any other key in the yaml block is a per-agent override, captured via model_extra.
    model_config = {"extra": "allow"}

    def model_for(self, agent_name: str) -> str:
        override = (self.model_extra or {}).get(agent_name)
        return override if isinstance(override, str) else self.default


class ExitRulesConfig(BaseModel):
    """Hard exit rules checked in code after the PM decides. Set a threshold to null to
    turn that one rule off."""

    enabled: bool = True
    hard_stop_loss_pct: float | None = Field(default=8.0, gt=0)
    trailing_stop_pct: float | None = Field(default=15.0, gt=0, lt=100)
    take_profit_pct: float | None = Field(default=25.0, gt=0)
    take_profit_sell_fraction: float = Field(default=0.5, gt=0, le=1)
    stretch_min_gain_pct: float | None = Field(default=10.0, ge=0)
    stretch_zscore: float = 2.5
    stretch_rsi: float = Field(default=75.0, gt=0, lt=100)
    stretch_sell_fraction: float = Field(default=0.25, gt=0, le=1)
    # No new buys of a ticker for this many calendar days after a stop sold it (an exit-rule
    # stop or a broker-side stop order). Applies even with enabled: false. null = no cooldown.
    rebuy_cooldown_days: int | None = Field(default=7, ge=1)


class RiskConfig(BaseModel):
    max_position_pct: float = 10.0
    max_total_exposure_pct: float = 90.0
    max_orders_per_day: int = 10
    allow_shorting: bool = False
    max_drawdown_pct: float = 20.0
    min_confidence: int = 60
    exits: ExitRulesConfig = Field(default_factory=ExitRulesConfig)


class ScheduleConfig(BaseModel):
    timezone: str = "America/New_York"
    premarket_analysis: str = "08:30"
    market_open_execution: str = "09:35"
    end_of_day_report: str = "16:15"


class BacktestConfig(BaseModel):
    initial_cash: float = 100_000.0
    commission_per_trade: float = 0.0
    slippage_bps: float = 5.0
    benchmark: str = "SPY"
    agent_sample_freq: str = "W-MON"


class LedgerConfig(BaseModel):
    score_horizon_days: int = 5  # trading days ahead to measure a signal's outcome
    neutral_band_pct: float = 2.0  # a "neutral" call is correct if |return| <= this


class AppConfig(BaseModel):
    watchlist: list[str] = Field(default_factory=lambda: ["SPY", "QQQ"])
    models: ModelsConfig = Field(default_factory=ModelsConfig)
    risk: RiskConfig = Field(default_factory=RiskConfig)
    schedule: ScheduleConfig = Field(default_factory=ScheduleConfig)
    backtest: BacktestConfig = Field(default_factory=BacktestConfig)
    ledger: LedgerConfig = Field(default_factory=LedgerConfig)


@lru_cache(maxsize=1)
def get_config() -> AppConfig:
    """Load config/config.yaml (cached)."""
    if CONFIG_FILE.exists():
        raw = yaml.safe_load(CONFIG_FILE.read_text(encoding="utf-8")) or {}
        return AppConfig.model_validate(raw)
    return AppConfig()


@lru_cache(maxsize=1)
def get_secrets() -> Secrets:
    """Load API keys from .env / environment (cached)."""
    return Secrets()
