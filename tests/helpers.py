"""Synthetic market data helpers for tests (deterministic given a seed)."""

import numpy as np
import pandas as pd


def make_ohlc(closes, start="2026-12-07 00:00", freq="5min", wick=0.1):
    """Build a valid OHLC frame from closes: open = previous close, small symmetric wicks."""
    closes = np.asarray(closes, dtype=float)
    opens = np.concatenate([[closes[0]], closes[:-1]])
    idx = pd.date_range(start, periods=len(closes), freq=freq, tz="UTC")
    return pd.DataFrame(
        {"open": opens, "high": np.maximum(opens, closes) + wick,
         "low": np.minimum(opens, closes) - wick, "close": closes},
        index=idx,
    )


def candles(rows, start="2026-12-07 00:00", freq="5min"):
    """Build a frame from explicit (open, high, low, close) rows."""
    idx = pd.date_range(start, periods=len(rows), freq=freq, tz="UTC")
    return pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=idx, dtype=float)


def random_m1(n, seed, start="2026-12-07 00:00", price=2000.0, sigma=0.35):
    """Random-walk M1 bars with drifting trend segments."""
    rng = np.random.RandomState(seed)  # legacy generator: stream is frozen across NumPy versions
    drift = np.zeros(n)
    i = 0
    while i < n:
        seg = int(rng.randint(120, 400))
        drift[i:i + seg] = rng.choice([-0.06, 0.0, 0.06])
        i += seg
    rets = rng.normal(drift, sigma)
    closes = price + np.cumsum(rets)
    opens = np.concatenate([[price], closes[:-1]])
    up = np.abs(rng.normal(0, sigma * 0.5, n))
    dn = np.abs(rng.normal(0, sigma * 0.5, n))
    idx = pd.date_range(start, periods=n, freq="1min", tz="UTC")
    return pd.DataFrame(
        {"open": opens, "high": np.maximum(opens, closes) + up,
         "low": np.minimum(opens, closes) - dn, "close": closes}, index=idx)


def resample(m1, minutes):
    out = m1.resample(f"{minutes}min", label="left", closed="left").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last"})
    return out.dropna()


def frames_from_m1(m1):
    return {"M1": m1, "M5": resample(m1, 5), "M15": resample(m1, 15), "H1": resample(m1, 60)}
