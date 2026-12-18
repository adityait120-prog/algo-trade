"""OHLC frame validation and closed-bar slicing.

Conventions used across the engine:
- A frame is a ``pandas.DataFrame`` with float columns ``open, high, low, close`` and a
  strictly increasing, unique, timezone-aware ``DatetimeIndex``.
- The index holds each bar's **open** time (this is how MT5 reports bars).
- A bar is *closed* once ``open + timeframe <= now``. Signals may only use closed bars.
"""

from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd

from ..config import TF_MINUTES

REQUIRED_COLUMNS: tuple[str, ...] = ("open", "high", "low", "close")


def validate_ohlc(df: pd.DataFrame, name: str = "frame") -> None:
    """Raise ``ValueError`` unless ``df`` is a well-formed OHLC frame."""
    if not isinstance(df, pd.DataFrame):
        raise ValueError(f"{name}: expected a DataFrame")
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{name}: missing columns {missing}")
    idx = df.index
    if not isinstance(idx, pd.DatetimeIndex) or idx.tz is None:
        raise ValueError(f"{name}: index must be a timezone-aware DatetimeIndex")
    if not idx.is_monotonic_increasing or not idx.is_unique:
        raise ValueError(f"{name}: index must be strictly increasing and unique")
    try:
        vals = df[list(REQUIRED_COLUMNS)].to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name}: OHLC columns must be numeric") from exc
    if not np.isfinite(vals).all():
        raise ValueError(f"{name}: OHLC contains NaN or infinite values")
    o, h, l, c = vals.T
    if (l <= 0).any():
        raise ValueError(f"{name}: prices must be positive")
    if (h < l).any() or (h < np.maximum(o, c)).any() or (l > np.minimum(o, c)).any():
        raise ValueError(f"{name}: inconsistent OHLC (high/low do not bound open/close)")


def closed_bars(df: pd.DataFrame, timeframe: str, now: datetime) -> pd.DataFrame:
    """Return only bars that are fully closed at ``now`` (``open + timeframe <= now``)."""
    if timeframe not in TF_MINUTES:
        raise ValueError(f"unknown timeframe {timeframe!r}")
    ts = pd.Timestamp(now)
    if ts.tzinfo is None:
        raise ValueError("now must be timezone-aware")
    cutoff = ts - pd.Timedelta(minutes=TF_MINUTES[timeframe])
    return df[df.index <= cutoff]
