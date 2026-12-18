import pandas as pd
import pytest

from engine.analysis.indicators import atr
from engine.analysis.smc import (displacement_flags, find_fvgs, find_order_blocks, find_sweeps,
                                 recent_sweeps)
from engine.analysis.structure import find_swings
from engine.config import SmcParams
from helpers import candles, make_ohlc, random_m1

P = SmcParams()


def const_atr(df, v=1.0):
    return pd.Series(v, index=df.index)


def test_bullish_fvg_detected_and_invalidated_by_close_through():
    df = candles([
        (10, 10.5, 9.5, 10), (10, 10.5, 9.5, 10), (10, 10.2, 9.8, 10),   # warm-up
        (10, 12.5, 10, 12.4),                                          # impulse candle
        (12.4, 13.5, 12.0, 13.0),                                      # low 12.0 > high of bar 2? no, set below
    ])
    # gap check: bar t=4 low (12.0) vs bar t-2=2 high (10.2): gap 1.8 >= 0.15
    zones = find_fvgs(df, const_atr(df), P)
    bull = [z for z in zones if z.direction == 1]
    assert any(z.created_pos == 4 and z.low == 10.2 and z.high == 12.0 for z in bull)
    z = next(z for z in bull if z.created_pos == 4)
    assert z.invalidated_pos is None and z.active_at(4) and not z.active_at(3)
    # Add a later close below the zone low -> invalidated at that bar.
    more = candles([*df.values.tolist(), (13, 13.1, 9.0, 9.5)])
    z2 = next(z for z in find_fvgs(more, const_atr(more), P) if z.created_pos == 4 and z.direction == 1)
    assert z2.invalidated_pos == 5 and z2.active_at(4) and not z2.active_at(5)


def test_fvg_below_minimum_size_is_ignored():
    df = candles([(10, 10.5, 9.5, 10), (10, 10.5, 9.5, 10), (10, 10.2, 9.8, 10),
                  (10, 10.4, 10.0, 10.3), (10.3, 10.6, 10.3, 10.5)])
    # bar4 low 10.3 vs bar2 high 10.2 -> gap 0.1 < 0.15 * 1.0
    assert find_fvgs(df, const_atr(df), P) == []


def test_bearish_fvg():
    df = candles([(10, 10.5, 9.5, 10), (10, 10.5, 9.5, 10), (10, 10.2, 9.8, 10),
                  (10, 10, 7.5, 7.6), (7.6, 8.0, 6.5, 6.6)])
    # bar4 high 8.0 < bar2 low 9.8 -> bearish gap [8.0, 9.8]
    z = [z for z in find_fvgs(df, const_atr(df), P) if z.direction == -1]
    assert any(x.created_pos == 4 and x.low == 8.0 and x.high == 9.8 for x in z)


def test_displacement_and_order_block():
    df = candles([(10, 10.5, 9.5, 10), (10, 10.5, 9.5, 10), (10, 10.3, 9.7, 10),
                  (10, 10.1, 9.4, 9.5),        # last bearish candle -> bullish OB
                  (9.5, 12.0, 9.5, 11.9)])     # bullish displacement
    flags = displacement_flags(df, const_atr(df), P)
    assert list(flags) == [0, 0, 0, 0, 1]
    obs = find_order_blocks(df, const_atr(df), P)
    assert len(obs) == 1
    ob = obs[0]
    assert (ob.direction, ob.low, ob.high, ob.created_pos) == (1, 9.4, 10.1, 4)


def test_sweep_of_swing_high_and_equal_levels():
    # Two near-equal swing highs (12.15 and 12.1) then a wick above both that closes back below.
    closes = [10, 11, 12, 11, 10, 11, 12, 11, 10, 11, 11.5, 11.0]
    df = make_ohlc(closes, wick=0.1)
    df.loc[df.index[2], "high"] = 12.15   # first swing high is the higher one, so bar 6 does not sweep it
    df.loc[df.index[10], "high"] = 12.6    # wick above both highs
    df.loc[df.index[10], "close"] = 11.5   # closes back below
    swings = find_swings(df, 2)
    sweeps = find_sweeps(df, swings, const_atr(df, 1.0), P)
    hi = [s for s in sweeps if s.direction == -1]
    assert len(hi) == 1
    assert hi[0].pos == 10 and hi[0].extreme == pytest.approx(12.6)
    assert hi[0].equal is True   # 12.15 vs 12.1 within 0.1 * ATR(1.0)


def test_close_beyond_level_is_a_break_not_a_sweep_and_consumes_the_level():
    closes = [10, 11, 12, 11, 10, 11, 13, 11.5, 11.0, 11.2]
    df = make_ohlc(closes, wick=0.1)
    swings = find_swings(df, 2)
    sweeps = find_sweeps(df, swings, const_atr(df), P)
    assert [s for s in sweeps if s.direction == -1] == []


def test_sweep_of_swing_low():
    closes = [12, 11, 10, 11, 12, 11, 12, 11, 12, 11.5]
    df = make_ohlc(closes, wick=0.1)
    df.loc[df.index[8], "low"] = 9.5       # wick below swing low 9.9
    sweeps = find_sweeps(df, find_swings(df, 2), const_atr(df), P)
    lo = [s for s in sweeps if s.direction == 1]
    assert len(lo) == 1 and lo[0].pos == 8
    assert recent_sweeps(sweeps, 9, 3) == lo
    assert recent_sweeps(sweeps, 12, 3) == []


def test_detectors_are_causal_on_random_data():
    full_df = random_m1(500, seed=5)
    a = atr(full_df["high"], full_df["low"], full_df["close"], 14)
    sw = find_swings(full_df, 3)
    full_z = find_fvgs(full_df, a, P) + find_order_blocks(full_df, a, P)
    full_s = find_sweeps(full_df, sw, a, P)
    for m in (80, 200, 350, 499):
        df = full_df.iloc[: m + 1]
        ap = atr(df["high"], df["low"], df["close"], 14)
        part_z = find_fvgs(df, ap, P) + find_order_blocks(df, ap, P)
        part_s = find_sweeps(df, find_swings(df, 3), ap, P)
        key = lambda z: (z.kind, z.direction, z.created_pos, z.low, z.high)
        assert sorted(((key(z), z.active_at(m)) for z in part_z)) == \
            sorted(((key(z), z.active_at(m)) for z in full_z if z.created_pos <= m))
        assert part_s == [s for s in full_s if s.pos <= m]
