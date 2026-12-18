import pandas as pd
import pytest

from engine.analysis.ohlc import closed_bars


def make_frame():
    index = pd.date_range(
        "2026-12-10 10:00:00",
        periods=4,
        freq="5min",
        tz="UTC",
    )

    return pd.DataFrame(
        {
            "open": [100, 101, 102, 103],
            "high": [102, 103, 104, 105],
            "low": [99, 100, 101, 102],
            "close": [101, 102, 103, 104],
        },
        index=index,
    )


def test_only_fully_closed_bars_are_returned():
    df = make_frame()

    now = pd.Timestamp("2026-12-10 10:17:00", tz="UTC")

    result = closed_bars(df, "M5", now)

    assert list(result.index) == list(df.index[:3])


def test_bar_is_closed_at_exact_boundary():
    df = make_frame()

    now = pd.Timestamp("2026-12-10 10:15:00", tz="UTC")

    result = closed_bars(df, "M5", now)

    assert list(result.index) == list(df.index[:3])


def test_naive_datetime_is_rejected():
    df = make_frame()

    now = pd.Timestamp("2026-12-10 10:15:00")

    with pytest.raises(ValueError):
        closed_bars(df, "M5", now)


def test_unknown_timeframe_is_rejected():
    df = make_frame()

    now = pd.Timestamp("2026-12-10 10:15:00", tz="UTC")

    with pytest.raises(ValueError):
        closed_bars(df, "M3", now)