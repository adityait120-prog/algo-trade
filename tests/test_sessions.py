from datetime import datetime, timezone

import pytest

from engine.analysis.sessions import active_sessions, parse_hhmm, validate_sessions
from engine.config import SessionWindow, StrategySettings


def utc(*a):
    return datetime(*a, tzinfo=timezone.utc)


def names(settings, now):
    return [s.name for s in active_sessions(settings, now)]


def test_parse_hhmm_is_strict():
    assert parse_hhmm("05:30").hour == 5
    for bad in ("5:30", "24:00", "12:60", "ab:cd", "12-30", "", "99:99"):
        with pytest.raises(ValueError):
            parse_hhmm(bad)


def test_fixed_ist_default_sessions_and_overlap():
    s = StrategySettings()
    # Mon 2026-12-07. Asian 05:30-13:30 IST = 00:00-08:00 UTC.
    assert names(s, utc(2026, 12, 7, 0, 0)) == ["asian"]
    assert names(s, utc(2026, 12, 7, 7, 59)) == ["asian"]
    assert names(s, utc(2026, 12, 7, 8, 0)) == ["london"]          # end is exclusive
    assert names(s, utc(2026, 12, 7, 13, 0)) == ["london", "newyork"]  # overlap
    assert names(s, utc(2026, 12, 7, 17, 0)) == ["newyork"]
    assert names(s, utc(2026, 12, 7, 22, 0)) == []                  # NY ends 03:30 IST = 22:00 UTC


def test_midnight_crossing_session_belongs_to_start_day():
    s = StrategySettings()
    # Fri 21:00 UTC = Sat 02:30 IST: NY started Friday, so it is allowed.
    assert names(s, utc(2026, 12, 11, 21, 0)) == ["newyork"]
    # Sun 21:00 UTC = Mon 02:30 IST: NY started Sunday (not a trading day).
    assert names(s, utc(2026, 12, 13, 21, 0)) == []


def test_weekend_and_disabled_sessions():
    s = StrategySettings()
    assert names(s, utc(2026, 12, 12, 10, 0)) == []  # Saturday
    s2 = StrategySettings(sessions=[SessionWindow(name="asian", start="05:30", end="13:30", enabled=False)])
    assert names(s2, utc(2026, 12, 7, 1, 0)) == []


def test_dst_aware_london_shifts_with_daylight_saving():
    w = SessionWindow(name="london", start="08:00", end="16:30", timezone="Europe/London")
    s = StrategySettings(session_mode="dst_aware", sessions=[w])
    assert names(s, utc(2026, 12, 9, 8, 0)) == ["london"]   # winter: 08:00 UTC
    assert names(s, utc(2026, 12, 9, 7, 30)) == []
    assert names(s, utc(2026, 7, 8, 7, 30)) == ["london"]   # summer: 08:30 BST
    assert names(s, utc(2026, 7, 8, 6, 59)) == []


def test_invalid_inputs_raise():
    s = StrategySettings()
    with pytest.raises(ValueError):
        active_sessions(s, datetime(2026, 12, 7, 1, 0))  # naive
    same = StrategySettings(sessions=[SessionWindow(name="asian", start="05:30", end="05:30")])
    with pytest.raises(ValueError):
        validate_sessions(same)
    bad_hour = StrategySettings(sessions=[SessionWindow(name="asian", start="99:99", end="13:30")])
    with pytest.raises(ValueError):
        validate_sessions(bad_hour)
    bad_tz = StrategySettings(
        session_mode="dst_aware",
        sessions=[SessionWindow(name="london", start="08:00", end="16:00", timezone="Mars/Base")])
    with pytest.raises(ValueError):
        validate_sessions(bad_tz)


def test_session_key_identifies_one_occurrence():
    s = StrategySettings()
    a = active_sessions(s, utc(2026, 12, 11, 14, 0))[-1]
    b = active_sessions(s, utc(2026, 12, 11, 21, 0))[-1]
    c = active_sessions(s, utc(2026, 12, 8, 14, 0))[-1]
    assert a.name == b.name == c.name == "newyork"
    assert a.key == b.key
    assert a.key != c.key
