"""Market regime classification (causal, per bar).

- ``regime``: ``trend`` if ADX >= ``adx_trend_threshold``; ``range`` if ADX <=
  ``adx_range_threshold``; otherwise ``transition``; ``unknown`` while indicators warm up.
- ``trend_dir``: +1 if EMA fast > mid > slow, -1 if fast < mid < slow, else 0.
- ``high_vol``: ATR is more than ``high_vol_atr_ratio`` times its own rolling mean over
  ``atr_baseline_period`` bars (the mean includes the current bar).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import IndicatorParams
from .indicators import adx, atr, ema
from .ohlc import validate_ohlc


def classify_regime(df: pd.DataFrame, params: IndicatorParams, atr_baseline_period: int = 50) -> pd.DataFrame:
    validate_ohlc(df)
    if atr_baseline_period < 2:
        raise ValueError("atr_baseline_period must be >= 2")
    h, l, c = df["high"], df["low"], df["close"]
    a = atr(h, l, c, params.atr_period)
    dmi = adx(h, l, c, params.adx_period)
    fast, mid, slow = (ema(c, n) for n in (params.ema_fast, params.ema_mid, params.ema_slow))
    baseline = a.rolling(atr_baseline_period, min_periods=atr_baseline_period).mean()
    ratio = a / baseline.where(baseline > 0)

    adx_v = dmi["adx"]
    known = adx_v.notna() & fast.notna() & mid.notna() & slow.notna()
    regime = np.where(
        ~known, "unknown",
        np.where(adx_v >= params.adx_trend_threshold, "trend",
                 np.where(adx_v <= params.adx_range_threshold, "range", "transition")),
    )
    trend_dir = np.where((fast > mid) & (mid > slow), 1, np.where((fast < mid) & (mid < slow), -1, 0))
    high_vol = (ratio > params.high_vol_atr_ratio).fillna(False)
    return pd.DataFrame(
        {"adx": adx_v, "atr": a, "atr_ratio": ratio, "ema_fast": fast, "ema_mid": mid, "ema_slow": slow,
         "trend_dir": trend_dir.astype(np.int8), "regime": regime, "high_vol": high_vol.astype(bool)},
        index=df.index,
    )
