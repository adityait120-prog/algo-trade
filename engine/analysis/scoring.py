"""Directional scoring (0-100) built from five weighted components.

Each component is a number in [0, 1] computed by explicit rules (listed below); the total is
``100 * sum(normalized_weight * component)``. These rules are heuristics: the thresholds are
starting points that must be validated by backtesting, not proven edges.

Components (for direction ``d`` = +1 long / -1 short)
-----------------------------------------------------
- structure: weighted agreement of per-timeframe structure trends with ``d``
  (disagreement counts as 0, never negative).
- levels_liquidity: +0.5 for a recent sweep in direction ``d`` (+0.2 more if it swept equal
  levels) and +0.5 if price sits in an active same-direction FVG/OB; capped at 1.
- momentum: +0.4 MACD histogram agrees, +0.3 ROC agrees, +0.3 RSI in a healthy band
  (long 45-70, short 30-55).
- regime: trend regime with EMA alignment == d -> 1.0; trend regime against d -> 0.0; trend
  regime without EMA alignment -> 0.3; transition 0.4; range 0.3; unknown 0. Halved in high vol.
- session_volatility: 0.6 for one active session, 1.0 for an overlap, 0 for none; halved
  unless ATR ratio is within [0.6, high_vol_atr_ratio].
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Mapping

from ..config import ScoringWeights
from .smc import Sweep


@dataclass(frozen=True)
class ScoringContext:
    mtf_trends: Mapping[str, int]
    recent_sweeps: tuple[Sweep, ...] = ()
    zone_directions: frozenset[int] = frozenset()
    macd_hist: float | None = None
    rsi: float | None = None
    roc: float | None = None
    regime: str = "unknown"
    regime_trend_dir: int = 0
    high_vol: bool = False
    atr_ratio: float | None = None
    active_session_count: int = 0
    high_vol_atr_ratio: float = 1.6


@dataclass(frozen=True)
class ScoreBreakdown:
    direction: int
    total: float
    components: Mapping[str, float] = field(default_factory=dict)


def _num(x: float | None) -> float | None:
    return float(x) if x is not None and math.isfinite(x) else None


def _structure(d: int, ctx: ScoringContext, mtf_weights: Mapping[str, float]) -> float:
    total_w = 0.0
    agree = 0.0
    for tf, trend in ctx.mtf_trends.items():
        w = float(mtf_weights.get(tf, 0.0))
        if w <= 0:
            continue
        total_w += w
        agree += w * trend * d
    if total_w <= 0:
        return 0.0
    return min(1.0, max(0.0, agree / total_w))


def _levels(d: int, ctx: ScoringContext) -> float:
    score = 0.0
    sweeps = [s for s in ctx.recent_sweeps if s.direction == d]
    if sweeps:
        score += 0.5
        if any(s.equal for s in sweeps):
            score += 0.2
    if d in ctx.zone_directions:
        score += 0.5
    return min(1.0, score)


def _momentum(d: int, ctx: ScoringContext) -> float:
    score = 0.0
    macd, roc, rsi = _num(ctx.macd_hist), _num(ctx.roc), _num(ctx.rsi)
    if macd is not None and macd * d > 0:
        score += 0.4
    if roc is not None and roc * d > 0:
        score += 0.3
    if rsi is not None and ((d == 1 and 45 <= rsi <= 70) or (d == -1 and 30 <= rsi <= 55)):
        score += 0.3
    return score


def _regime(d: int, ctx: ScoringContext) -> float:
    if ctx.regime == "trend":
        if ctx.regime_trend_dir == d:
            base = 1.0
        elif ctx.regime_trend_dir == -d:
            base = 0.0
        else:
            base = 0.3
    elif ctx.regime == "transition":
        base = 0.4
    elif ctx.regime == "range":
        base = 0.3
    else:
        base = 0.0
    return base * 0.5 if ctx.high_vol else base


def _session_vol(ctx: ScoringContext) -> float:
    if ctx.active_session_count <= 0:
        return 0.0
    base = 0.6 if ctx.active_session_count == 1 else 1.0
    ratio = _num(ctx.atr_ratio)
    healthy = ratio is not None and 0.6 <= ratio <= ctx.high_vol_atr_ratio
    return base if healthy else base * 0.5


def score_direction(d: int, ctx: ScoringContext, weights: ScoringWeights,
                    mtf_weights: Mapping[str, float]) -> ScoreBreakdown:
    if d not in (-1, 1):
        raise ValueError("direction must be -1 or 1")
    w = weights.normalized()
    if any(v < 0 for v in weights.model_dump().values()) or sum(weights.model_dump().values()) <= 0:
        return ScoreBreakdown(d, 0.0, {})
    comps = {
        "structure": _structure(d, ctx, mtf_weights),
        "levels_liquidity": _levels(d, ctx),
        "momentum": _momentum(d, ctx),
        "regime": _regime(d, ctx),
        "session_volatility": _session_vol(ctx),
    }
    total = 100.0 * sum(w[k] * v for k, v in comps.items())
    return ScoreBreakdown(d, float(total), comps)


def score_both(ctx: ScoringContext, weights: ScoringWeights,
               mtf_weights: Mapping[str, float]) -> dict[int, ScoreBreakdown]:
    return {d: score_direction(d, ctx, weights, mtf_weights) for d in (1, -1)}
