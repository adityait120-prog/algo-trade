import pandas as pd
import pytest

from engine.analysis.signals import generate_signal
from engine.config import StrategySettings
from helpers import frames_from_m1, random_m1

S = StrategySettings()
SEEDS = (0, 2, 5, 6, 9)  # seeds known to produce signals with the default settings
M1_BARS = 3600           # Mon 2026-12-07 00:00 UTC onwards, 2.5 days


def at(ts):
    return pd.Timestamp(ts, tz="UTC").to_pydatetime()


@pytest.fixture(scope="module")
def data():
    return {seed: frames_from_m1(random_m1(M1_BARS, seed)) for seed in SEEDS}


@pytest.fixture(scope="module")
def scan(data):
    """(seed, now, decision) for every 10-minute point in Tue 16:00-22:00 UTC."""
    out = []
    for seed, fr in data.items():
        for now in pd.date_range("2026-12-08 16:00", "2026-12-08 22:00", freq="10min", tz="UTC"):
            out.append((seed, now.to_pydatetime(), generate_signal(fr, S, now.to_pydatetime())))
    return out


def test_signals_exist_in_both_directions_and_satisfy_invariants(scan):
    sigs = [(n, d.signal) for _, n, d in scan if d.signal]
    assert len(sigs) >= 3
    assert {s.direction for _, s in sigs} == {1, -1}
    m = S.management
    for now, s in sigs:
        dist = abs(s.reference_entry - s.stop)
        assert dist > 0
        if s.direction == 1:
            assert s.stop < s.reference_entry < s.target
        else:
            assert s.stop > s.reference_entry > s.target
        assert m.sl_min_atr * s.atr - 1e-9 <= dist <= m.sl_max_atr * s.atr + 1e-9
        assert abs(s.target - s.reference_entry) == pytest.approx(s.reward_risk * dist)
        assert s.reward_risk >= S.risk.min_reward_risk
        assert s.score >= S.signal.min_score and s.score_margin >= S.signal.min_score_margin
        assert s.sessions and s.reasons and "M1 timing confirmed" in s.reasons
        # Entry bar is closed at `now` and fresh (M5 bar, lag <= 2 bars).
        closed_at = s.bar_time + pd.Timedelta(minutes=5)
        assert closed_at <= pd.Timestamp(now)
        assert pd.Timestamp(now) - closed_at <= pd.Timedelta(minutes=10)


def test_rejections_always_carry_a_reason(scan):
    for _, _, d in scan:
        assert (d.signal is None) == bool(d.reasons)


def test_future_bars_never_influence_the_decision(data, scan):
    # Frames cut to bars that have *opened* by `now` (including a still-forming bar) must give
    # the same decision as frames that also contain the entire future.
    checked = 0
    for i, (seed, now, full_decision) in enumerate(scan):
        if i % 4 and not full_decision.signal:
            continue
        cut = {tf: df[df.index <= pd.Timestamp(now)] for tf, df in data[seed].items()}
        assert generate_signal(cut, S, now) == full_decision
        checked += 1
    assert checked >= 20


def test_decisions_are_deterministic(data, scan):
    seed, now, decision = next((s, n, d) for s, n, d in scan if d.signal)
    assert generate_signal(data[seed], S, now) == decision


def test_m1_timing_gate_blocks_a_counter_move(data, scan):
    seed, now, decision = next((s, n, d) for s, n, d in scan if d.signal)
    sig = decision.signal
    m1 = data[seed]["M1"].copy()
    last_closed = m1.index[m1.index <= pd.Timestamp(now) - pd.Timedelta(minutes=1)][-1]
    i = m1.index.get_loc(last_closed)
    prev_close = m1["close"].iloc[i - 1]
    d = sig.direction
    o, c = prev_close + 0.3 * d, prev_close - 0.3 * d   # candle against the trade
    m1.iloc[i, m1.columns.get_loc("open")] = o
    m1.iloc[i, m1.columns.get_loc("close")] = c
    m1.iloc[i, m1.columns.get_loc("high")] = max(o, c) + 0.05
    m1.iloc[i, m1.columns.get_loc("low")] = min(o, c) - 0.05
    frames = dict(data[seed])
    frames["M1"] = m1
    assert generate_signal(frames, S, now).signal is None


def test_outside_session_and_weekend_are_rejected(data):
    fr = data[0]
    sat = generate_signal(fr, S, at("2026-12-12 10:00"))
    assert sat.signal is None and "session" in sat.reasons[0]
    late = generate_signal(fr, S, at("2026-12-08 22:30"))
    assert late.signal is None and "session" in late.reasons[0]


def test_bad_inputs_fail_closed_without_raising(data):
    fr = data[0]
    now = at("2026-12-08 17:00")
    assert "clock" in generate_signal(fr, S, pd.Timestamp("2026-12-08 17:00").to_pydatetime()).reasons[0]
    assert "missing M1" in generate_signal({k: v for k, v in fr.items() if k != "M1"}, S, now).reasons[0]
    assert generate_signal(None, S, now).signal is None
    assert generate_signal({"M5": "not a frame"}, S, now).signal is None

    nan = dict(fr)
    broken = fr["M5"].copy()
    broken.iloc[10, 0] = float("nan")
    nan["M5"] = broken
    assert "invalid M5" in generate_signal(nan, S, now).reasons[0]

    short = {k: v.iloc[:30] for k, v in fr.items()}
    assert generate_signal(short, S, at("2026-12-07 00:30")).signal is None


def test_stale_data_is_rejected(data):
    fr = {k: v[v.index < pd.Timestamp("2026-12-08 12:00", tz="UTC")] for k, v in data[0].items()}
    d = generate_signal(fr, S, at("2026-12-08 13:00"))
    assert d.signal is None and "stale" in d.reasons[0]


def test_insufficient_history_is_rejected(data):
    fr = data[0]
    d = generate_signal(fr, S, at("2026-12-07 12:00"))  # only 12 closed H1 bars
    assert d.signal is None and "insufficient" in d.reasons[0]
