"""Engine configuration.

Two layers:
- ``EngineEnv``: process-level settings from environment variables (secrets, paths, ports).
  These are never sent to the browser.
- ``StrategySettings``: user-tunable research parameters, persisted to disk and editable
  from the dashboard Settings page.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

Timeframe = Literal["M1", "M5", "M15", "H1"]
TIMEFRAMES: tuple[Timeframe, ...] = ("M1", "M5", "M15", "H1")
TF_MINUTES: dict[str, int] = {"M1": 1, "M5": 5, "M15": 15, "H1": 60}


class EngineEnv(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="XMG_", env_file=".env", extra="ignore")

    host: str = "127.0.0.1"
    port: int = 8000
    data_dir: Path = Path("./data")

    # Shared secret between the Next.js server and this engine. When unset, the engine
    # only accepts requests from loopback addresses.
    api_key: str | None = None

    # MT5 terminal login. Optional: if omitted, the engine attaches to an already
    # logged-in terminal. Never exposed through the API.
    mt5_path: str | None = None
    mt5_login: int | None = None
    mt5_password: str | None = None
    mt5_server: str | None = None

    # "none" disables the reference feed. "yahoo" pulls delayed COMEX gold futures (GC=F)
    # purely for research when MT5 is unavailable. It is always labelled as non-broker data.
    reference_feed: Literal["none", "yahoo"] = "none"

    # High-impact news calendar source: "faireconomy" (public weekly JSON), "file"
    # (<data_dir>/news_calendar.json) or "none".
    news_source: Literal["faireconomy", "file", "none"] = "faireconomy"

    # Allowed browser origins for the WebSocket (comma separated). The dashboard's REST calls
    # are proxied server-side by Next.js, so CORS is only needed for the direct WS stream.
    cors_origins: str = "http://localhost:3000"

    # Live (real-money) trading requires this flag AND an explicit API confirmation.
    live_trading_allowed: bool = False

    history_days: int = 30
    poll_seconds: float = 1.0


class SessionWindow(BaseModel):
    name: Literal["asian", "london", "newyork"]
    enabled: bool = True
    start: str = Field(pattern=r"^\d{2}:\d{2}$")
    end: str = Field(pattern=r"^\d{2}:\d{2}$")
    timezone: str = "Asia/Kolkata"


class IndicatorParams(BaseModel):
    ema_fast: int = 20
    ema_mid: int = 50
    ema_slow: int = 200
    rsi_period: int = 14
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    atr_period: int = 14
    adx_period: int = 14
    roc_period: int = 10
    adx_trend_threshold: float = 23.0
    adx_range_threshold: float = 18.0
    high_vol_atr_ratio: float = 1.6


class SmcParams(BaseModel):
    swing_length: int = Field(3, ge=1, le=20)
    major_swing_length: int = Field(10, ge=2, le=50)
    displacement_body_atr: float = 1.2
    displacement_body_ratio: float = 0.6
    fvg_min_atr: float = 0.15
    equal_level_atr_tolerance: float = 0.1
    sweep_lookback_bars: int = 6
    zone_atr_padding: float = 0.25


class RiskParams(BaseModel):
    risk_per_trade_pct: float = Field(0.5, gt=0, le=5)
    max_open_positions: int = Field(1, ge=1, le=10)
    max_total_risk_pct: float = Field(1.5, gt=0, le=10)
    max_daily_loss_pct: float = 2.0
    max_weekly_loss_pct: float = 4.0
    max_drawdown_pct: float = 10.0
    max_spread_points: float = 40.0
    max_spread_atr_fraction: float = 0.25
    min_reward_risk: float = 1.5
    max_trades_per_session: int = 6
    cooldown_minutes_after_loss: int = 15
    max_slippage_points: float = 30.0


class ManagementParams(BaseModel):
    sl_atr_buffer: float = 0.2
    sl_min_atr: float = 0.6
    sl_max_atr: float = 3.0
    tp_rr_default: float = 2.0
    breakeven_trigger_r: float = 1.0
    breakeven_lock_r: float = 0.1
    trailing_mode: Literal["none", "fixed", "atr", "swing"] = "atr"
    trailing_start_r: float = 1.5
    trailing_atr_mult: float = 1.5
    trailing_fixed_points: float = 300.0
    partial_enabled: bool = True
    partial_at_r: float = 1.5
    partial_close_pct: float = 50.0


class PyramidParams(BaseModel):
    enabled: bool = False
    max_adds: int = Field(2, ge=0, le=5)
    require_breakeven_before_add: bool = True
    min_bars_between_entries: int = 3
    add_size_factor: float = Field(0.5, gt=0, le=1)


class ScoringWeights(BaseModel):
    structure: float = 25
    levels_liquidity: float = 25
    momentum: float = 20
    regime: float = 15
    session_volatility: float = 15

    def normalized(self) -> dict[str, float]:
        total = sum(self.model_dump().values()) or 1.0
        return {k: v / total for k, v in self.model_dump().items()}


class SignalParams(BaseModel):
    entry_timeframe: Timeframe = "M5"
    timing_timeframe: Timeframe = "M1"
    bias_timeframes: list[Timeframe] = ["H1", "M15"]
    min_score: float = Field(62, ge=0, le=100)
    min_score_margin: float = Field(12, ge=0, le=100)
    mtf_weights: dict[str, float] = {"H1": 0.4, "M15": 0.3, "M5": 0.2, "M1": 0.1}


class NewsParams(BaseModel):
    enabled: bool = True
    minutes_before: int = 15
    minutes_after: int = 15
    impact_levels: list[str] = ["high"]


class StrategySettings(BaseModel):
    symbol_candidates: list[str] = ["GOLD", "XAUUSD", "XAUUSD.", "XAUUSDm", "GOLD."]
    trading_days: list[int] = [0, 1, 2, 3, 4]
    session_mode: Literal["fixed_ist", "dst_aware"] = "fixed_ist"
    sessions: list[SessionWindow] = [
        SessionWindow(name="asian", start="05:30", end="13:30"),
        SessionWindow(name="london", start="13:30", end="22:30"),
        SessionWindow(name="newyork", start="18:30", end="03:30"),
    ]
    indicators: IndicatorParams = IndicatorParams()
    smc: SmcParams = SmcParams()
    risk: RiskParams = RiskParams()
    management: ManagementParams = ManagementParams()
    pyramiding: PyramidParams = PyramidParams()
    weights: ScoringWeights = ScoringWeights()
    signal: SignalParams = SignalParams()
    news: NewsParams = NewsParams()

    @field_validator("trading_days")
    @classmethod
    def _valid_days(cls, v: list[int]) -> list[int]:
        if any(d < 0 or d > 6 for d in v):
            raise ValueError("trading_days must be 0 (Mon) .. 6 (Sun)")
        return sorted(set(v))


class SettingsStore:
    """Persists StrategySettings as JSON next to the database."""

    def __init__(self, path: Path):
        self.path = path
        self._settings = self._load()

    def _load(self) -> StrategySettings:
        if self.path.exists():
            try:
                return StrategySettings.model_validate_json(self.path.read_text(encoding="utf-8"))
            except (ValueError, OSError) as exc:
                raise ValueError(f"Cannot load strategy settings from {self.path}") from exc
        return StrategySettings()

    @property
    def settings(self) -> StrategySettings:
        return self._settings

    def update(self, patch: dict) -> StrategySettings:
        merged = _deep_merge(self._settings.model_dump(), patch)
        self._settings = StrategySettings.model_validate(merged)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(self._settings.model_dump_json(indent=2))
        return self._settings



def _deep_merge(base: dict, patch: dict) -> dict:
    out = dict(base)

    for k, v in patch.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v

    return out

