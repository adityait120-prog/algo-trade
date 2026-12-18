
from types import SimpleNamespace

import pandas as pd

import engine.backtesting.strategy_adapter as adapter
from engine.config import StrategySettings


def make_frames():
    def frame(start, periods, freq):
        index = pd.date_range(
            start, periods=periods, freq=freq, tz="UTC"
        )
        return pd.DataFrame(
            {
                "open": [100.0] * periods,
                "high": [101.0] * periods,
                "low": [99.0] * periods,
                "close": [100.0] * periods,
            },
            index=index,
        )

    return {
        "M1": frame("2026-12-07 00:00", 10, "1min"),
        "M5": frame("2026-12-07 00:00", 10, "5min"),
        "M15": frame("2026-12-07 00:00", 10, "15min"),
        "H1": frame("2026-12-07 00:00", 10, "1h"),
    }


def test_adapter_excludes_unclosed_higher_timeframe_bars(monkeypatch):
    captured = {}

    def fake_generate_signal(frames, settings, now, **kwargs):
        captured["frames"] = frames
        captured["now"] = now
        return SimpleNamespace(signal=None)

    monkeypatch.setattr(
        adapter, "generate_signal", fake_generate_signal
    )

    strategy = adapter.MultiTimeframeSignalStrategy(
        make_frames(), StrategySettings()
    )

    history = make_frames()["M1"].iloc[:2]
    strategy(history)

    now = pd.Timestamp("2026-12-07 00:02", tz="UTC")

    for tf, duration in {
        "M1": 1, "M5": 5, "M15": 15, "H1": 60
    }.items():
        bars = captured["frames"][tf]
        assert (bars.index + pd.Timedelta(minutes=duration) <= now).all()


def test_adapter_converts_signal_to_backtest_format(monkeypatch):
    signal = SimpleNamespace(
        direction=1,
        stop=95.0,
        target=110.0,
        bar_time=pd.Timestamp("2026-12-07 00:00", tz="UTC"),
    )

    monkeypatch.setattr(
        adapter,
        "generate_signal",
        lambda *args, **kwargs: SimpleNamespace(signal=signal),
    )

    strategy = adapter.MultiTimeframeSignalStrategy(
        make_frames(), StrategySettings(), volume=0.01
    )

    result = strategy(make_frames()["M1"].iloc[:2])

    assert result == {
        "direction": 1,
        "stop_loss": 95.0,
        "take_profit": 110.0,
        "volume": 0.01,
    }


def test_adapter_prevents_duplicate_signal(monkeypatch):
    signal = SimpleNamespace(
        direction=1,
        stop=95.0,
        target=110.0,
        bar_time=pd.Timestamp("2026-12-07 00:00", tz="UTC"),
    )

    monkeypatch.setattr(
        adapter,
        "generate_signal",
        lambda *args, **kwargs: SimpleNamespace(signal=signal),
    )

    strategy = adapter.MultiTimeframeSignalStrategy(
        make_frames(), StrategySettings()
    )

    history = make_frames()["M1"].iloc[:2]

    first = strategy(history)
    second = strategy(history.iloc[:])

    assert first is not None
    assert second is None
