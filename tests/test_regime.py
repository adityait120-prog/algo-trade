import numpy as np
import pandas as pd
import pandas.testing as pdt

from engine.analysis.regime import classify_regime
from engine.config import IndicatorParams
from helpers import make_ohlc, random_m1

P = IndicatorParams()


def test_strong_uptrend_is_classified_as_trend_up():
    rng = np.random.RandomState(1)
    closes = 2000 + np.arange(400) * 0.8 + rng.normal(0, 0.3, 400)
    r = classify_regime(make_ohlc(closes, wick=0.2), P)
    last = r.iloc[-1]
    assert last["regime"] == "trend" and last["trend_dir"] == 1
    assert last["adx"] >= P.adx_trend_threshold


def test_strong_downtrend_direction():
    rng = np.random.RandomState(2)
    closes = 2400 - np.arange(400) * 0.8 + rng.normal(0, 0.3, 400)
    last = classify_regime(make_ohlc(closes, wick=0.2), P).iloc[-1]
    assert last["regime"] == "trend" and last["trend_dir"] == -1


def test_oscillation_is_not_trend():
    closes = 2000 + np.sin(np.arange(400) * 0.6) * 2.0
    r = classify_regime(make_ohlc(closes, wick=0.2), P)
    assert r["regime"].iloc[-100:].isin(["range", "transition"]).all()
    assert (r["adx"].iloc[-100:] < P.adx_trend_threshold).all()


def test_warmup_is_unknown_and_never_flags_high_vol():
    r = classify_regime(make_ohlc(np.linspace(2000, 2010, 150)), P)
    assert (r["regime"].iloc[:P.ema_slow - 1] == "unknown").all()
    assert not r["high_vol"].iloc[:50].any()


def test_volatility_spike_sets_high_vol():
    rng = np.random.RandomState(3)
    calm = 2000 + np.cumsum(rng.normal(0, 0.2, 300))
    wild = calm[-1] + np.cumsum(rng.normal(0, 4.0, 15))
    r = classify_regime(make_ohlc(np.concatenate([calm, wild]), wick=0.1), P)
    assert not r["high_vol"].iloc[250]
    assert r["high_vol"].iloc[-1]


def test_regime_is_causal():
    df = random_m1(700, seed=4)
    full = classify_regime(df, P)
    for m in (260, 400, 699):
        part = classify_regime(df.iloc[: m + 1], P)
        pdt.assert_series_equal(part.iloc[-1].astype(object), full.iloc[m].astype(object), check_names=False)
