from datetime import datetime, timezone

import pandas as pd
import pytest

from engine.data.market_data import (
    _mt5_rates_to_utc,
    _mt5_request_time,
)


def epoch(value):
    return int(pd.Timestamp(value, tz="UTC").timestamp())


def test_rates_to_utc_winter_nicosia():
    raw = [epoch("2026-12-11 16:52:00")]
    result = _mt5_rates_to_utc(raw)

    assert result[0] == pd.Timestamp("2026-12-11 14:52:00", tz="UTC")


def test_rates_to_utc_summer_nicosia():
    raw = [epoch("2026-07-11 16:52:00")]
    result = _mt5_rates_to_utc(raw)

    assert result[0] == pd.Timestamp("2026-07-11 13:52:00", tz="UTC")


def test_rates_to_utc_rejects_nonexistent_spring_time():
    # Nicosia skips from 03:00 to 04:00 on this date.
    raw = [epoch("2026-03-29 03:30:00")]

    with pytest.raises(Exception):
        _mt5_rates_to_utc(raw)


def test_rates_to_utc_rejects_ambiguous_autumn_time():
    # Nicosia repeats the 03:00 hour on this date.
    raw = [epoch("2026-10-25 03:30:00")]

    with pytest.raises(Exception):
        _mt5_rates_to_utc(raw)


def test_request_time_winter():
    value = datetime(2026, 12, 11, 14, 52, tzinfo=timezone.utc)

    result = _mt5_request_time(value)

    assert result == datetime(2026, 12, 11, 16, 52, tzinfo=timezone.utc)


def test_request_time_summer():
    value = datetime(2026, 7, 11, 13, 52, tzinfo=timezone.utc)

    result = _mt5_request_time(value)

    assert result == datetime(2026, 7, 11, 16, 52, tzinfo=timezone.utc)


def test_request_time_autumn_repeated_hour_collision():
    first = datetime(2026, 10, 25, 0, 30, tzinfo=timezone.utc)
    second = datetime(2026, 10, 25, 1, 30, tzinfo=timezone.utc)

    assert _mt5_request_time(first) == _mt5_request_time(second)