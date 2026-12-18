"""Causal technical indicators (Wilder smoothing where the original definitions use it).

Every function uses only data at or before each bar, so values can be precomputed for a
whole history and then read bar-by-bar in backtests without lookahead.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False, min_periods=n).mean()


def wilder(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    up = wilder(d.clip(lower=0), n)
    dn = wilder((-d).clip(lower=0), n)
    rs = up / dn.replace(0, np.nan)
    out = 100 - 100 / (1 + rs)
    out = out.where(dn != 0, 100.0)
    return out.where(~((up == 0) & (dn == 0)), 50.0).where(up.notna())


def true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    prev = close.shift()
    return pd.concat([high - low, (high - prev).abs(), (low - prev).abs()], axis=1).max(axis=1)


def atr(high: pd.Series, low: pd.Series, close: pd.Series, n: int = 14) -> pd.Series:
    return wilder(true_range(high, low, close), n)


def adx(high: pd.Series, low: pd.Series, close: pd.Series, n: int = 14) -> pd.DataFrame:
    up = high.diff()
    dn = -low.diff()
    plus_dm = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=high.index)
    minus_dm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=high.index)
    tr = wilder(true_range(high, low, close), n)
    pdi = (100 * wilder(plus_dm, n) / tr).where(tr != 0, 0.0)
    mdi = (100 * wilder(minus_dm, n) / tr).where(tr != 0, 0.0)
    denom = pdi + mdi
    dx = (100 * (pdi - mdi).abs() / denom.replace(0, np.nan)).where(denom != 0, 0.0)
    return pd.DataFrame({"adx": wilder(dx, n), "plus_di": pdi, "minus_di": mdi})


def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    line = ema(close, fast) - ema(close, slow)
    sig = line.ewm(span=signal, adjust=False, min_periods=signal).mean()
    return pd.DataFrame({"macd": line, "macd_signal": sig, "macd_hist": line - sig})


def roc(close: pd.Series, n: int = 10) -> pd.Series:
    return 100 * (close / close.shift(n).replace(0, np.nan) - 1)


def candle_anatomy(df: pd.DataFrame) -> pd.DataFrame:
    o, h, l, c = df["open"], df["high"], df["low"], df["close"]
    rng = (h - l).replace(0, np.nan)
    body = (c - o).abs()
    upper = h - np.maximum(o, c)
    lower = np.minimum(o, c) - l
    return pd.DataFrame(
        {
            "body": body,
            "body_ratio": (body / rng).fillna(0),
            "upper_wick_ratio": (upper / rng).fillna(0),
            "lower_wick_ratio": (lower / rng).fillna(0),
            "close_location": ((c - l) / rng).fillna(0.5),
            "direction": np.sign(c - o),
        },
        index=df.index,
    )
