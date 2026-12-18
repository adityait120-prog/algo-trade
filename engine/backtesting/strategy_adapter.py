
from __future__ import annotations

from typing import Mapping

import pandas as pd

from engine.analysis.signals import (
    generate_signal,
    MAX_BARS_ENTRY,
    MAX_BARS_OTHER,
)
from engine.config import TF_MINUTES, StrategySettings


class MultiTimeframeSignalStrategy:
    """Adapts the real multi-timeframe signal generator to the backtester."""

    def __init__(
        self,
        frames: Mapping[str, pd.DataFrame],
        settings: StrategySettings,
        max_bar_lag: float = 2.0,
        volume: float = 0.01,
    ):
        self.frames = dict(frames)
        self.settings = settings
        self.max_bar_lag = float(max_bar_lag)
        self.volume = float(volume)

        self.last_signal_bar_time = None

        self.required_timeframes = {
            settings.signal.entry_timeframe,
            settings.signal.timing_timeframe,
            *settings.signal.bias_timeframes,
        }

        missing = self.required_timeframes - self.frames.keys()
        if missing:
            raise ValueError(
                f"Missing strategy timeframes: {sorted(missing)}"
            )

        if "M1" not in self.required_timeframes:
            raise ValueError("M1 must be included in strategy timeframes")

    def __call__(self, m1_history: pd.DataFrame):
        if m1_history.empty:
            return None

        if not isinstance(m1_history.index, pd.DatetimeIndex):
            raise ValueError("M1 history must have a DatetimeIndex")

        if m1_history.index.tz is None:
            raise ValueError("M1 timestamps must be timezone-aware")

        # The current M1 candle is available only after its close.
        now = m1_history.index[-1] + pd.Timedelta(minutes=1)

        available = {}

        for timeframe in self.required_timeframes:
            duration = pd.Timedelta(
                minutes=TF_MINUTES[timeframe]
            )

            if timeframe == "M1":
                source = m1_history
            else:
                source = self.frames[timeframe]

            # Exclude every candle that has not closed by decision time.
            closed = source.loc[
                source.index + duration <= now
            ]

            max_bars = (
                MAX_BARS_ENTRY
                if timeframe == self.settings.signal.entry_timeframe
                else MAX_BARS_OTHER
            )

            available[timeframe] = closed.iloc[-max_bars:]

        decision = generate_signal(
            available,
            self.settings,
            now.to_pydatetime(),
            max_bar_lag=self.max_bar_lag,
        )

        signal = decision.signal

        if signal is None:
            return None

        # Prevent repeated entries from the same entry-timeframe candle.
        if signal.bar_time == self.last_signal_bar_time:
            return None

        self.last_signal_bar_time = signal.bar_time

        return {
            "direction": signal.direction,
            "stop_loss": signal.stop,
            "take_profit": signal.target,
            "volume": self.volume,
        }
