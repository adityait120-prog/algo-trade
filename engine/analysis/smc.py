"""Smart-money-concept primitives (simplified, rule-based, causal).

All detectors use the *previous* bar's ATR (``atr.shift(1)``) as the size reference so a
candle never inflates its own threshold, and every record is stamped with the bar at which
it became known. Anything that depends on later bars (zone invalidation) is stored as a
position and must be read with ``Zone.active_at(pos)``.

These are explicit, testable rules, not a claim of predictive edge.

Definitions
-----------
- Displacement: body >= ``displacement_body_atr`` * ATR and body/range >= ``displacement_body_ratio``.
- Fair value gap (FVG): bullish when ``low[t] > high[t-2]`` (zone = that gap); bearish when
  ``high[t] < low[t-2]``. Gap must be >= ``fvg_min_atr`` * ATR. Known at bar ``t``.
  Invalidated by the first later *close* through the far side of the gap.
- Order block (OB): the last opposite-colour candle within ``ob_lookback`` bars before a
  displacement candle (zone = that candle's full high/low range). Known at the displacement
  bar. Invalidated by the first later close through its far side.
- Liquidity sweep: a bar whose wick trades beyond a still-unbroken confirmed swing level but
  whose close is back inside it. ``direction=+1`` means swing lows were swept (bullish
  reversal context); ``-1`` means swing highs were swept. ``equal=True`` when another open
  swing level of the same side lies within ``equal_level_atr_tolerance`` * ATR.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from ..config import SmcParams
from .ohlc import validate_ohlc
from .structure import Swing


@dataclass(frozen=True)
class Zone:
    kind: Literal["fvg", "ob"]
    direction: Literal[1, -1]
    low: float
    high: float
    created_pos: int
    invalidated_pos: int | None = None

    def active_at(self, pos: int) -> bool:
        """True if the zone is known and not yet invalidated at the close of bar ``pos``."""
        return self.created_pos <= pos and (self.invalidated_pos is None or self.invalidated_pos > pos)


@dataclass(frozen=True)
class Sweep:
    pos: int
    direction: Literal[1, -1]
    level: float
    extreme: float
    equal: bool


def _ref_atr(atr: pd.Series, n: int) -> np.ndarray:
    if len(atr) != n:
        raise ValueError("atr must have the same length as the frame")
    return atr.shift(1).to_numpy(dtype=float)


def _first_close_beyond(closes: np.ndarray, start: int, level: float, below: bool) -> int | None:
    seg = closes[start:]
    hits = np.flatnonzero(seg < level if below else seg > level)
    return start + int(hits[0]) if hits.size else None


def displacement_flags(df: pd.DataFrame, atr: pd.Series, params: SmcParams) -> pd.Series:
    """+1 / -1 for bullish / bearish displacement candles, else 0."""
    validate_ohlc(df)
    o, h, l, c = (df[k].to_numpy(dtype=float) for k in ("open", "high", "low", "close"))
    ref = _ref_atr(atr, len(df))
    body = np.abs(c - o)
    rng = h - l
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(rng > 0, body / rng, 0.0)
        big = body >= params.displacement_body_atr * ref
    ok = big & (ratio >= params.displacement_body_ratio) & np.isfinite(ref)
    flags = np.where(ok & (c > o), 1, np.where(ok & (c < o), -1, 0))
    return pd.Series(flags.astype(np.int8), index=df.index)


def find_fvgs(df: pd.DataFrame, atr: pd.Series, params: SmcParams) -> list[Zone]:
    validate_ohlc(df)
    h = df["high"].to_numpy(dtype=float)
    l = df["low"].to_numpy(dtype=float)
    c = df["close"].to_numpy(dtype=float)
    ref = _ref_atr(atr, len(df))
    zones: list[Zone] = []
    for t in range(2, len(df)):
        if not np.isfinite(ref[t]) or ref[t] <= 0:
            continue
        min_gap = params.fvg_min_atr * ref[t]
        if l[t] > h[t - 2] and l[t] - h[t - 2] >= min_gap:
            lo, hi = float(h[t - 2]), float(l[t])
            zones.append(Zone("fvg", 1, lo, hi, t, _first_close_beyond(c, t + 1, lo, below=True)))
        elif h[t] < l[t - 2] and l[t - 2] - h[t] >= min_gap:
            lo, hi = float(h[t]), float(l[t - 2])
            zones.append(Zone("fvg", -1, lo, hi, t, _first_close_beyond(c, t + 1, hi, below=False)))
    return zones


def find_order_blocks(df: pd.DataFrame, atr: pd.Series, params: SmcParams, ob_lookback: int = 5) -> list[Zone]:
    validate_ohlc(df)
    if ob_lookback < 1:
        raise ValueError("ob_lookback must be >= 1")
    o = df["open"].to_numpy(dtype=float)
    h = df["high"].to_numpy(dtype=float)
    l = df["low"].to_numpy(dtype=float)
    c = df["close"].to_numpy(dtype=float)
    flags = displacement_flags(df, atr, params).to_numpy()
    zones: list[Zone] = []
    used: set[tuple[int, int]] = set()
    for t in range(1, len(df)):
        d = int(flags[t])
        if d == 0:
            continue
        for j in range(t - 1, max(-1, t - 1 - ob_lookback), -1):
            opposite = c[j] < o[j] if d == 1 else c[j] > o[j]
            if not opposite:
                continue
            if (j, d) in used:
                break
            used.add((j, d))
            lo, hi = float(l[j]), float(h[j])
            if d == 1:
                zones.append(Zone("ob", 1, lo, hi, t, _first_close_beyond(c, t + 1, lo, below=True)))
            else:
                zones.append(Zone("ob", -1, lo, hi, t, _first_close_beyond(c, t + 1, hi, below=False)))
            break
    return zones


def find_sweeps(df: pd.DataFrame, swings: list[Swing], atr: pd.Series, params: SmcParams,
                max_levels: int = 30) -> list[Sweep]:
    validate_ohlc(df)
    n = len(df)
    h = df["high"].to_numpy(dtype=float)
    l = df["low"].to_numpy(dtype=float)
    c = df["close"].to_numpy(dtype=float)
    ref = _ref_atr(atr, n)
    by_conf: dict[int, list[Swing]] = defaultdict(list)
    for s in swings:
        by_conf[s.confirmed_pos].append(s)

    open_highs: list[float] = []
    open_lows: list[float] = []
    sweeps: list[Sweep] = []
    for t in range(n):
        tol = params.equal_level_atr_tolerance * ref[t] if np.isfinite(ref[t]) else None

        taken = [v for v in open_highs if v < h[t]]
        if taken:
            swept = [v for v in taken if c[t] < v]
            if swept:
                level = max(swept)
                equal = tol is not None and sum(1 for v in open_highs if abs(v - level) <= tol) >= 2
                sweeps.append(Sweep(t, -1, float(level), float(h[t]), bool(equal)))
            open_highs = [v for v in open_highs if v >= h[t]]

        taken = [v for v in open_lows if v > l[t]]
        if taken:
            swept = [v for v in taken if c[t] > v]
            if swept:
                level = min(swept)
                equal = tol is not None and sum(1 for v in open_lows if abs(v - level) <= tol) >= 2
                sweeps.append(Sweep(t, 1, float(level), float(l[t]), bool(equal)))
            open_lows = [v for v in open_lows if v <= l[t]]

        for s in by_conf.get(t, ()):
            (open_highs if s.kind == "high" else open_lows).append(s.price)
        open_highs = open_highs[-max_levels:]
        open_lows = open_lows[-max_levels:]
    return sweeps


def recent_sweeps(sweeps: list[Sweep], pos: int, lookback: int) -> list[Sweep]:
    """Sweeps that occurred within the last ``lookback`` bars up to and including ``pos``."""
    return [s for s in sweeps if 0 <= pos - s.pos < lookback]
