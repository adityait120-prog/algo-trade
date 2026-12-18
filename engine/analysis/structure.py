"""Swing points and market structure (BOS / CHoCH), computed without lookahead.

Definitions
-----------
- Swing high at bar ``i``: ``high[i]`` is strictly greater than the previous ``length`` highs
  and greater than or equal to the next ``length`` highs (the first of equal highs wins).
  Swing low is the mirror image. A swing is only *known* from bar ``i + length`` onwards
  (``confirmed_pos``); everything here respects that delay.
- The active high/low level is the most recently confirmed swing that has not yet been
  broken by a candle **close**. A close beyond it is a structure break.
- A break in the direction of the current trend is a BOS; a break against it is a CHoCH
  (and flips the trend). The first break from an undefined trend is reported as a BOS.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from .ohlc import validate_ohlc


@dataclass(frozen=True)
class Swing:
    pos: int
    kind: Literal["high", "low"]
    price: float
    confirmed_pos: int


def find_swings(df: pd.DataFrame, length: int) -> list[Swing]:
    """All swing points whose confirmation bar exists in ``df``, ordered by confirmation."""
    if isinstance(length, bool) or not isinstance(length, int) or length < 1:
        raise ValueError("length must be an integer >= 1")
    validate_ohlc(df)
    highs = df["high"].to_numpy(dtype=float)
    lows = df["low"].to_numpy(dtype=float)
    n = len(df)
    swings: list[Swing] = []
    for i in range(length, n - length):
        if highs[i] > highs[i - length:i].max() and highs[i] >= highs[i + 1:i + length + 1].max():
            swings.append(Swing(i, "high", float(highs[i]), i + length))
        if lows[i] < lows[i - length:i].min() and lows[i] <= lows[i + 1:i + length + 1].min():
            swings.append(Swing(i, "low", float(lows[i]), i + length))
    swings.sort(key=lambda s: (s.confirmed_pos, s.pos, s.kind))
    return swings


def last_confirmed_swing(swings: list[Swing], kind: str, at_pos: int) -> Swing | None:
    """Most recently confirmed swing of ``kind`` known at bar ``at_pos``."""
    best: Swing | None = None
    for s in swings:
        if s.kind == kind and s.confirmed_pos <= at_pos:
            if best is None or s.confirmed_pos > best.confirmed_pos or (
                s.confirmed_pos == best.confirmed_pos and s.pos > best.pos
            ):
                best = s
    return best


def analyze_structure(df: pd.DataFrame, length: int, swings: list[Swing] | None = None) -> pd.DataFrame:
    """Per-bar structure state using only information available at each bar's close.

    Columns: ``trend`` (+1/-1/0), ``bos`` (+1/-1/0), ``choch`` (+1/-1/0),
    ``active_high`` and ``active_low`` (price or NaN).
    """
    validate_ohlc(df)
    if swings is None:
        swings = find_swings(df, length)
    n = len(df)
    closes = df["close"].to_numpy(dtype=float)
    by_conf: dict[int, list[Swing]] = defaultdict(list)
    for s in swings:
        by_conf[s.confirmed_pos].append(s)

    trend = np.zeros(n, dtype=np.int8)
    bos = np.zeros(n, dtype=np.int8)
    choch = np.zeros(n, dtype=np.int8)
    active_high_out = np.full(n, np.nan)
    active_low_out = np.full(n, np.nan)

    cur_trend = 0
    active_high = math.nan
    active_low = math.nan
    for t in range(n):
        for s in by_conf.get(t, ()):
            if s.kind == "high":
                active_high = s.price
            else:
                active_low = s.price
        c = closes[t]
        broke_up = not math.isnan(active_high) and c > active_high
        broke_dn = not math.isnan(active_low) and c < active_low
        if broke_up and not broke_dn:
            if cur_trend == -1:
                choch[t] = 1
            else:
                bos[t] = 1
            cur_trend = 1
            active_high = math.nan
        elif broke_dn and not broke_up:
            if cur_trend == 1:
                choch[t] = -1
            else:
                bos[t] = -1
            cur_trend = -1
            active_low = math.nan
        trend[t] = cur_trend
        active_high_out[t] = active_high
        active_low_out[t] = active_low

    return pd.DataFrame(
        {"trend": trend, "bos": bos, "choch": choch,
         "active_high": active_high_out, "active_low": active_low_out},
        index=df.index,
    )
