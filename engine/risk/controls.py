"""Pre-trade checks for broker-derived snapshots, not an order execution API.

The caller must obtain the account, market, symbol and position data from a trusted,
current broker connection. A successful decision is not an order reservation: the
execution layer must serialize, refresh and recheck immediately before placing an order.
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta
from decimal import Decimal, DecimalException
from typing import Literal, Mapping

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, ValidationError, field_validator

from ..config import RiskParams
from .kill_switch import KillSwitch


class BrokerRiskSnapshot(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, allow_inf_nan=False)

    observed_at: AwareDatetime
    broker_connected: bool
    broker_data_verified: bool
    news_clear: bool
    kill_switch_engaged: bool
    equity: float = Field(gt=0)
    day_start_equity: float = Field(gt=0)
    week_start_equity: float = Field(gt=0)
    peak_equity: float = Field(gt=0)
    open_positions: int = Field(ge=0)
    pending_orders: int = Field(ge=0)
    open_risk_money: float = Field(ge=0)
    session_entries: int = Field(ge=0)
    last_loss_at: AwareDatetime | None
    spread_points: float = Field(ge=0)
    point: float = Field(gt=0)
    atr: float = Field(gt=0)
    tick_size: float = Field(gt=0)
    tick_value_loss: float = Field(gt=0)
    volume_min: float = Field(gt=0)
    volume_max: float = Field(gt=0)
    volume_step: float = Field(gt=0)


class ProposedTrade(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, allow_inf_nan=False)

    direction: Literal[-1, 1]
    entry: float = Field(gt=0)
    stop: float = Field(gt=0)
    target: float = Field(gt=0)
    volume: float = Field(gt=0)
    commission_per_lot: float = Field(ge=0)
    slippage_points: float = Field(ge=0)

    @field_validator("direction", mode="before")
    @classmethod
    def validate_direction(cls, value):
        if type(value) is not int or value not in (-1, 1):
            raise ValueError("direction must be the integer -1 or 1")
        return value


class RiskDecision(BaseModel):
    model_config = ConfigDict(frozen=True)

    allowed: bool
    reasons: tuple[str, ...]
    estimated_risk_money: float | None = None


def _valid_limits(p: RiskParams) -> bool:
    positive = (p.risk_per_trade_pct, p.max_total_risk_pct, p.max_daily_loss_pct,
                p.max_weekly_loss_pct, p.max_drawdown_pct, p.max_spread_points,
                p.max_spread_atr_fraction, p.min_reward_risk)
    try:
        return (all(not isinstance(v, bool) and math.isfinite(v) and v > 0 for v in positive)
                and all(v <= 100 for v in positive[:5])
                and isinstance(p.max_open_positions, int) and not isinstance(p.max_open_positions, bool)
                and p.max_open_positions > 0
                and isinstance(p.max_trades_per_session, int) and not isinstance(p.max_trades_per_session, bool)
                and p.max_trades_per_session > 0
                and isinstance(p.cooldown_minutes_after_loss, int) and not isinstance(p.cooldown_minutes_after_loss, bool)
                and p.cooldown_minutes_after_loss >= 0
                and not isinstance(p.max_slippage_points, bool) and math.isfinite(p.max_slippage_points)
                and p.max_slippage_points >= 0)
    except (TypeError, ValueError, OverflowError):
        return False


def assess_trade(snapshot: Mapping, trade: Mapping, limits: RiskParams, *, now: datetime,
                 kill_switch: KillSwitch | None = None, max_snapshot_age_seconds: int = 30) -> RiskDecision:
    """Reject incomplete, stale or unsafe proposals; no external action is performed."""
    try:
        if not isinstance(kill_switch, KillSwitch) or kill_switch.status().engaged:
            return RiskDecision(allowed=False, reasons=("kill switch engaged or unavailable",))
        s = BrokerRiskSnapshot.model_validate(snapshot)
        t = ProposedTrade.model_validate(trade)
        if (not isinstance(now, datetime) or now.utcoffset() is None
                or isinstance(max_snapshot_age_seconds, bool)
                or not isinstance(max_snapshot_age_seconds, int) or max_snapshot_age_seconds <= 0
                or not isinstance(limits, RiskParams) or not _valid_limits(limits)):
            return RiskDecision(allowed=False, reasons=("invalid risk configuration or clock",))
        age = now - s.observed_at
        if age < timedelta(0) or age > timedelta(seconds=max_snapshot_age_seconds):
            return RiskDecision(allowed=False, reasons=("broker snapshot is stale or in the future",))
        if s.last_loss_at is not None and s.last_loss_at > now:
            return RiskDecision(allowed=False, reasons=("last loss timestamp is in the future",))
        if s.peak_equity < s.equity or s.volume_min > s.volume_max:
            return RiskDecision(allowed=False, reasons=("inconsistent broker snapshot",))

        reasons = []
        if s.kill_switch_engaged:
            reasons.append("kill switch engaged")
        if not s.broker_connected or not s.broker_data_verified:
            reasons.append("broker connection or data is unverified")
        if not s.news_clear:
            reasons.append("news status is blocked or unavailable")
        if (s.day_start_equity - s.equity) / s.day_start_equity * 100 >= limits.max_daily_loss_pct:
            reasons.append("daily loss limit")
        if (s.week_start_equity - s.equity) / s.week_start_equity * 100 >= limits.max_weekly_loss_pct:
            reasons.append("weekly loss limit")
        if (s.peak_equity - s.equity) / s.peak_equity * 100 >= limits.max_drawdown_pct:
            reasons.append("drawdown limit")
        if s.last_loss_at is not None and now - s.last_loss_at < timedelta(minutes=limits.cooldown_minutes_after_loss):
            reasons.append("loss cooldown")
        if s.session_entries >= limits.max_trades_per_session:
            reasons.append("session trade limit")
        if s.open_positions + s.pending_orders >= limits.max_open_positions:
            reasons.append("open position limit")
        if s.open_positions or s.pending_orders:
            reasons.append("additional positions are not supported")
        if s.spread_points > limits.max_spread_points or s.spread_points * s.point > limits.max_spread_atr_fraction * s.atr:
            reasons.append("spread limit")
        if t.slippage_points > limits.max_slippage_points:
            reasons.append("slippage limit")

        d = Decimal
        volume, minimum, maximum, step = map(lambda x: d(str(x)), (t.volume, s.volume_min, s.volume_max, s.volume_step))
        if not minimum <= volume <= maximum or volume % step != 0:
            reasons.append("invalid broker volume")
        entry, stop, target = map(lambda x: d(str(x)), (t.entry, t.stop, t.target))
        direction = d(t.direction)
        stop_distance = direction * (entry - stop)
        reward = direction * (target - entry)
        if stop_distance <= 0 or reward <= 0:
            reasons.append("invalid stop or target")
            return RiskDecision(allowed=False, reasons=tuple(reasons))
        if reward / stop_distance < d(str(limits.min_reward_risk)):
            reasons.append("reward-to-risk limit")
        risk = volume * ((stop_distance + d(str(t.slippage_points)) * d(str(s.point)))
                         / d(str(s.tick_size)) * d(str(s.tick_value_loss)) + d(str(t.commission_per_lot)))
        equity = d(str(s.equity))
        if risk > equity * d(str(limits.risk_per_trade_pct)) / 100:
            reasons.append("per-trade risk limit")
        if risk + d(str(s.open_risk_money)) > equity * d(str(limits.max_total_risk_pct)) / 100:
            reasons.append("total risk limit")
        if not math.isfinite(float(risk)):
            return RiskDecision(allowed=False, reasons=("invalid calculated risk",))
        return RiskDecision(allowed=not reasons, reasons=tuple(reasons), estimated_risk_money=float(risk))
    except (ValidationError, ValueError, TypeError, OverflowError, DecimalException):
        return RiskDecision(allowed=False, reasons=("invalid or incomplete risk inputs",))
