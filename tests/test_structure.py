import numpy as np
import pandas as pd
import pandas.testing as pdt
import pytest

from engine.analysis.ohlc import closed_bars, validate_ohlc
from engine.analysis.structure import analyze_structure, find_swings, last_confirmed_swing
from helpers import candles, make_ohlc, random_m1


def test_find_swings_known_series_and_confirmation_delay():
    df = make_ohlc([10, 11, 12, 11, 10, 9, 10, 11, 12, 13])
    sw = find_swings(df, 2)
    assert [(s.kind, s.pos, s.confirmed_pos) for s in sw] == [("high", 2, 4), ("low", 5, 7)]
    assert sw[0].price == pytest.approx(12.1)
    assert sw[1].price == pytest.approx(8.9)
    # Not known before confirmation.
    assert last_confirmed_swing(sw, "high", 3) is None
    assert last_confirmed_swing(sw, "high", 4).pos == 2


def test_first_of_equal_highs_wins_within_window():
    df = make_ohlc([10, 11, 12, 12, 11, 10])
    highs = [s for s in find_swings(df, 2) if s.kind == "high"]
    assert [s.pos for s in highs] == [2]


def test_structure_bos_then_choch():
    df = candles([
        (10.0, 10.5, 9.5, 10.0),
        (11.5, 12.5, 11.0, 12.0),   # swing high 12.5
        (12.0, 12.2, 10.8, 11.0),   # swing low 10.8
        (12.0, 13.5, 12.0, 13.0),   # close above 12.5 -> BOS up
        (13.0, 13.2, 11.9, 12.0),   # swing low 11.9
        (12.0, 14.5, 12.0, 14.0),   # close above 13.5 -> BOS up
        (14.0, 14.2, 12.9, 13.0),
        (13.0, 13.1, 9.0, 9.2),     # close below 11.9 -> CHoCH down
        (9.2, 11.0, 9.1, 10.8),
        (10.8, 11.5, 10.5, 10.6),
    ])
    st = analyze_structure(df, 1)
    assert st["trend"].iloc[2] == 0
    assert st["bos"].iloc[3] == 1 and st["trend"].iloc[3] == 1
    assert st["bos"].iloc[5] == 1
    assert st["choch"].iloc[7] == -1 and st["trend"].iloc[7] == -1
    assert st["choch"].iloc[:7].eq(0).all()
    assert st["bos"].iloc[7] == 0


def test_a_wick_alone_is_not_a_break():
    # Wick above the swing high but the close stays below it.
    df = make_ohlc([10, 12, 11, 11.5, 11.2, 11.3])
    df.loc[df.index[4], "high"] = 12.8
    st = analyze_structure(df, 1)
    assert st["bos"].eq(0).all() and st["trend"].eq(0).all()


def test_structure_is_causal_on_random_data():
    df = random_m1(600, seed=11)
    full = analyze_structure(df, 3)
    for m in (50, 120, 333, 599):
        part = analyze_structure(df.iloc[: m + 1], 3)
        pdt.assert_series_equal(part.iloc[-1], full.iloc[m], check_names=False)


def test_validation_and_closed_bars():
    df = make_ohlc([10, 11, 12, 11])
    validate_ohlc(df)
    bad = df.copy()
    bad.iloc[1, bad.columns.get_loc("high")] = 1.0
    with pytest.raises(ValueError):
        validate_ohlc(bad)
    nan = df.copy()
    nan.iloc[0, 0] = np.nan
    with pytest.raises(ValueError):
        validate_ohlc(nan)
    with pytest.raises(ValueError):
        validate_ohlc(df.tz_localize(None))
    with pytest.raises(ValueError):
        validate_ohlc(df.iloc[::-1])
    # M5 bars open at 00:00, 00:05, 00:10, 00:15. At 00:10 only the 00:00 and 00:05 bars are closed.
    now = pd.Timestamp("2026-12-07 00:10", tz="UTC").to_pydatetime()
    assert len(closed_bars(df, "M5", now)) == 2
    assert len(closed_bars(df, "M5", now.replace(minute=9))) == 1
