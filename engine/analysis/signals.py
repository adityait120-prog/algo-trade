"""Signal generation from closed multi-timeframe bars.

``generate_signal`` is pure: same inputs give the same output, it reads no clock and does no
I/O. It fails closed: any invalid, stale or insufficient input returns a rejection with a
reason instead of raising or guessing.

Pipeline (every step must pass)
-------------------------------
1. Clock is timezone-aware; at least one enabled session is open on an allowed trading day.
2. Every needed timeframe (entry, timing, bias) is present, valid, closed at ``now``, long
   enough, and fresh (last bar closed no more than ``max_bar_lag`` bars ago).
3. Both directions are scored; the best must reach ``min_score`` and beat the other by
   ``min_score_margin``.
4. Bias gate: the weighted bias-timeframe structure trend must agree with the direction.
5. Trigger: a same-direction liquidity sweep or structure break within ``sweep_lookback_bars``
   entry-timeframe bars.
6. Timing gate: the last closed timing-timeframe (M1) bar must close in the trade direction and
   beyond the previous close.
7. Stop sits beyond the sweep extreme (or last confirmed swing) plus ``sl_atr_buffer`` ATR;
   widened to ``sl_min_atr`` ATR if tighter; rejected if wider than ``sl_max_atr`` ATR. Target is
   ``tp_rr_default`` times the stop distance and must satisfy ``risk.min_reward_risk``.

``reference_entry`` is the last closed entry-bar close, NOT an executable price: the executor
must re-price from the live quote and re-run the risk checks. Deduplicate repeated signals
on ``bar_time``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime
from typing import Mapping

import pandas as pd

from ..config import TF_MINUTES, StrategySettings
from .indicators import atr, macd, roc, rsi
from .ohlc import closed_bars, validate_ohlc
from .regime import classify_regime
from .scoring import ScoringContext, score_both
from .sessions import active_sessions
from .smc import find_fvgs, find_order_blocks, find_sweeps, recent_sweeps
from .structure import analyze_structure, find_swings, last_confirmed_swing

MAX_BARS_ENTRY = 1500
MAX_BARS_OTHER = 500
MIN_BARS_OTHER = 40
ENTRY_EXTRA_WARMUP = 20


@dataclass(frozen=True)
class Signal:
    direction: int
    bar_time: pd.Timestamp
    reference_entry: float
    stop: float
    target: float
    atr: float
    score: float
    score_margin: float
    reward_risk: float
    sessions: tuple[str, ...]
    regime: str
    components: Mapping[str, float]
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class SignalDecision:
    signal: Signal | None
    reasons: tuple[str, ...] = ()
    long_score: float | None = None
    short_score: float | None = None


def _reject(*reasons: str, long_score: float | None = None, short_score: float | None = None) -> SignalDecision:
    return SignalDecision(None, tuple(reasons), long_score, short_score)


def _prepare(frames: Mapping[str, pd.DataFrame], tf: str, now: datetime, min_bars: int, max_bars: int,
             max_bar_lag: float) -> tuple[pd.DataFrame | None, str | None]:
    raw = frames.get(tf)
    if raw is None:
        return None, f"missing {tf} data"
    try:
        validate_ohlc(raw, tf)
    except ValueError as exc:
        return None, f"invalid {tf} data: {exc}"
    df = closed_bars(raw, tf, now)
    if len(df) < min_bars:
        return None, f"insufficient {tf} history ({len(df)} < {min_bars} closed bars)"
    last_close = df.index[-1] + pd.Timedelta(minutes=TF_MINUTES[tf])
    lag = pd.Timestamp(now) - last_close
    if lag > pd.Timedelta(minutes=TF_MINUTES[tf] * max_bar_lag):
        return None, f"stale {tf} data (last closed bar ended {lag} ago)"
    return df.iloc[-max_bars:], None


def generate_signal(frames: Mapping[str, pd.DataFrame], settings: StrategySettings, now: datetime,
                    *, max_bar_lag: float = 2.0) -> SignalDecision:
    try:
        return _generate(frames, settings, now, max_bar_lag)
    except (ValueError, KeyError, TypeError, ArithmeticError) as exc:
        return _reject(f"signal error: {type(exc).__name__}: {exc}")


def _generate(frames: Mapping[str, pd.DataFrame], settings: StrategySettings, now: datetime,
              max_bar_lag: float) -> SignalDecision:
    if not isinstance(now, datetime) or now.utcoffset() is None:
        return _reject("invalid clock (now must be timezone-aware)")
    if not isinstance(frames, Mapping):
        return _reject("frames must be a mapping of timeframe to DataFrame")

    sessions = active_sessions(settings, now)
    if not sessions:
        return _reject("outside enabled sessions or trading days")

    sig, ind, smc_p = settings.signal, settings.indicators, settings.smc
    entry_tf, timing_tf = sig.entry_timeframe, sig.timing_timeframe
    needed = {entry_tf, timing_tf, *sig.bias_timeframes}
    prepared: dict[str, pd.DataFrame] = {}
    for tf in sorted(needed, key=lambda x: TF_MINUTES[x]):
        if tf == entry_tf:
            min_bars, max_bars = ind.ema_slow + ENTRY_EXTRA_WARMUP, MAX_BARS_ENTRY
        else:
            min_bars, max_bars = MIN_BARS_OTHER, MAX_BARS_OTHER
        df, err = _prepare(frames, tf, now, min_bars, max_bars, max_bar_lag)
        if err:
            return _reject(err)
        prepared[tf] = df

    # Per-timeframe structure trend (bias timeframes use the major swing length).
    mtf_trends: dict[str, int] = {}
    for tf in sig.bias_timeframes:
        mtf_trends[tf] = int(analyze_structure(prepared[tf], smc_p.major_swing_length)["trend"].iloc[-1])
    for tf in {entry_tf, timing_tf}:
        mtf_trends[tf] = int(analyze_structure(prepared[tf], smc_p.swing_length)["trend"].iloc[-1])

    # Entry timeframe analysis.
    df = prepared[entry_tf]
    t = len(df) - 1
    close_t = float(df["close"].iloc[t])
    a_series = atr(df["high"], df["low"], df["close"], ind.atr_period)
    atr_t = float(a_series.iloc[t]) if pd.notna(a_series.iloc[t]) else math.nan
    if not math.isfinite(atr_t) or atr_t <= 0:
        return _reject("entry ATR unavailable")

    swings = find_swings(df, smc_p.swing_length)
    structure = analyze_structure(df, smc_p.swing_length, swings)
    regime = classify_regime(df, ind)
    fvgs = find_fvgs(df, a_series, smc_p)
    obs = find_order_blocks(df, a_series, smc_p)
    sweeps = find_sweeps(df, swings, a_series, smc_p)
    recent = recent_sweeps(sweeps, t, smc_p.sweep_lookback_bars)

    pad = smc_p.zone_atr_padding * atr_t
    zone_dirs = frozenset(
        z.direction for z in (*fvgs, *obs) if z.active_at(t) and z.low - pad <= close_t <= z.high + pad
    )
    macd_hist = macd(df["close"], ind.macd_fast, ind.macd_slow, ind.macd_signal)["macd_hist"].iloc[t]
    rsi_v = rsi(df["close"], ind.rsi_period).iloc[t]
    roc_v = roc(df["close"], ind.roc_period).iloc[t]
    reg = regime.iloc[t]
    ctx = ScoringContext(
        mtf_trends=mtf_trends,
        recent_sweeps=tuple(recent),
        zone_directions=zone_dirs,
        macd_hist=None if pd.isna(macd_hist) else float(macd_hist),
        rsi=None if pd.isna(rsi_v) else float(rsi_v),
        roc=None if pd.isna(roc_v) else float(roc_v),
        regime=str(reg["regime"]),
        regime_trend_dir=int(reg["trend_dir"]),
        high_vol=bool(reg["high_vol"]),
        atr_ratio=None if pd.isna(reg["atr_ratio"]) else float(reg["atr_ratio"]),
        active_session_count=len(sessions),
        high_vol_atr_ratio=ind.high_vol_atr_ratio,
    )
    scores = score_both(ctx, settings.weights, sig.mtf_weights)
    long_s, short_s = scores[1].total, scores[-1].total
    d = 1 if long_s >= short_s else -1
    best, other = scores[d], scores[-d]
    margin = best.total - other.total
    if best.total < sig.min_score:
        return _reject(f"score {best.total:.1f} below minimum {sig.min_score}", long_score=long_s, short_score=short_s)
    if margin < sig.min_score_margin:
        return _reject(f"score margin {margin:.1f} below minimum {sig.min_score_margin}",
                       long_score=long_s, short_score=short_s)

    def rej(msg: str) -> SignalDecision:
        return _reject(msg, long_score=long_s, short_score=short_s)

    # Bias gate.
    bias_w = [(tf, float(sig.mtf_weights.get(tf, 1.0))) for tf in sig.bias_timeframes]
    total_w = sum(w for _, w in bias_w)
    if total_w <= 0:
        return rej("bias weights are not positive")
    bias = sum(w * mtf_trends[tf] for tf, w in bias_w) / total_w
    if bias * d <= 0:
        return rej("higher-timeframe bias does not support the trade")

    # Trigger.
    reasons: list[str] = []
    side = "bullish" if d == 1 else "bearish"
    dir_sweeps = [s for s in recent if s.direction == d]
    window = structure.iloc[max(0, t - smc_p.sweep_lookback_bars + 1): t + 1]
    broke = bool(((window["bos"] == d) | (window["choch"] == d)).any())
    if dir_sweeps:
        reasons.append(f"{side} liquidity sweep" + (" of equal levels" if any(s.equal for s in dir_sweeps) else ""))
    if broke:
        reasons.append(f"{side} structure break")
    if not reasons:
        return rej("no sweep or structure-break trigger in the lookback window")
    reasons.append("higher-timeframe bias aligned")

    # Timing gate (e.g. M1 confirmation).
    tdf = prepared[timing_tf]
    if len(tdf) < 2:
        return rej(f"insufficient {timing_tf} bars for timing confirmation")
    t_open, t_close, t_prev = (float(tdf["open"].iloc[-1]), float(tdf["close"].iloc[-1]),
                               float(tdf["close"].iloc[-2]))
    if not ((t_close - t_open) * d > 0 and (t_close - t_prev) * d > 0):
        return rej(f"{timing_tf} timing confirmation missing")
    reasons.append(f"{timing_tf} timing confirmed")

    # Stop and target.
    lows = df["low"].to_numpy(dtype=float)
    highs = df["high"].to_numpy(dtype=float)
    if d == 1:
        if dir_sweeps:
            sweep = max(dir_sweeps, key=lambda s: s.pos)
            anchor = float(lows[sweep.pos: t + 1].min())
        else:
            pivot = last_confirmed_swing(swings, "low", t)
            if pivot is None:
                return rej("no structural stop anchor")
            anchor = float(lows[pivot.pos: t + 1].min())
        stop = anchor - settings.management.sl_atr_buffer * atr_t
        dist = close_t - stop
    else:
        if dir_sweeps:
            sweep = max(dir_sweeps, key=lambda s: s.pos)
            anchor = float(highs[sweep.pos: t + 1].max())
        else:
            pivot = last_confirmed_swing(swings, "high", t)
            if pivot is None:
                return rej("no structural stop anchor")
            anchor = float(highs[pivot.pos: t + 1].max())
        stop = anchor + settings.management.sl_atr_buffer * atr_t
        dist = stop - close_t
    if dist <= 0:
        return rej("stop anchor is on the wrong side of the entry")
    min_dist = settings.management.sl_min_atr * atr_t
    if dist < min_dist:
        dist = min_dist
        stop = close_t - d * dist
    if dist > settings.management.sl_max_atr * atr_t:
        return rej("stop distance exceeds the maximum ATR multiple")
    rr = settings.management.tp_rr_default
    if rr < settings.risk.min_reward_risk:
        return rej("target reward/risk is below the configured minimum")
    target = close_t + d * rr * dist
    if stop <= 0 or target <= 0:
        return rej("invalid stop or target price")

    signal = Signal(
        direction=d, bar_time=df.index[t], reference_entry=close_t, stop=float(stop), target=float(target),
        atr=atr_t, score=float(best.total), score_margin=float(margin), reward_risk=float(rr),
        sessions=tuple(s.name for s in sessions), regime=str(reg["regime"]),
        components=dict(best.components), reasons=tuple(reasons),
    )
    return SignalDecision(signal, (), long_s, short_s)
