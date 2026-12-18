import pytest

from engine.analysis.scoring import ScoringContext, score_both, score_direction
from engine.analysis.smc import Sweep
from engine.config import ScoringWeights

W = ScoringWeights()
MTF = {"H1": 0.4, "M15": 0.3, "M5": 0.2, "M1": 0.1}


def bullish_ctx(**kw):
    base = dict(
        mtf_trends={"H1": 1, "M15": 1, "M5": 1, "M1": 1},
        recent_sweeps=(Sweep(10, 1, 100.0, 99.0, True),),
        zone_directions=frozenset({1}),
        macd_hist=0.5, rsi=55.0, roc=0.2,
        regime="trend", regime_trend_dir=1, high_vol=False, atr_ratio=1.0,
        active_session_count=2,
    )
    base.update(kw)
    return ScoringContext(**base)


def test_perfect_bullish_context_scores_100_long_and_low_short():
    s = score_both(bullish_ctx(), W, MTF)
    assert s[1].total == pytest.approx(100.0)
    assert all(v == pytest.approx(1.0) for v in s[1].components.values())
    assert s[-1].total < 25
    assert s[-1].components["structure"] == 0.0 and s[-1].components["regime"] == 0.0


def test_scores_are_mirrored_for_a_mirrored_context():
    bull = bullish_ctx()
    bear = ScoringContext(
        mtf_trends={k: -v for k, v in bull.mtf_trends.items()},
        recent_sweeps=(Sweep(10, -1, 100.0, 101.0, True),),
        zone_directions=frozenset({-1}), macd_hist=-0.5, rsi=45.0, roc=-0.2,
        regime="trend", regime_trend_dir=-1, atr_ratio=1.0, active_session_count=2)
    a, b = score_both(bull, W, MTF)[1], score_both(bear, W, MTF)[-1]
    assert a.total == pytest.approx(b.total)
    assert dict(a.components) == pytest.approx(dict(b.components))


def test_weights_are_normalised_and_bounds_hold():
    heavy = ScoringWeights(structure=1, levels_liquidity=1, momentum=1, regime=1, session_volatility=1)
    for ctx in (bullish_ctx(), bullish_ctx(mtf_trends={}, recent_sweeps=(), zone_directions=frozenset(),
                                          macd_hist=None, rsi=None, roc=None, regime="unknown",
                                          active_session_count=0, atr_ratio=None)):
        for d in (1, -1):
            for w in (W, heavy):
                t = score_direction(d, ctx, w, MTF).total
                assert 0.0 <= t <= 100.0 + 1e-9
    empty = bullish_ctx(mtf_trends={}, recent_sweeps=(), zone_directions=frozenset(), macd_hist=None,
                        rsi=None, roc=None, regime="unknown", active_session_count=0, atr_ratio=None)
    assert score_direction(1, empty, W, MTF).total == 0.0


def test_high_vol_halves_regime_and_unhealthy_atr_halves_session():
    base = score_direction(1, bullish_ctx(), W, MTF).components
    hv = score_direction(1, bullish_ctx(high_vol=True), W, MTF).components
    assert hv["regime"] == pytest.approx(base["regime"] * 0.5)
    dead = score_direction(1, bullish_ctx(atr_ratio=0.3), W, MTF).components
    assert dead["session_volatility"] == pytest.approx(0.5)
    assert score_direction(1, bullish_ctx(active_session_count=0), W, MTF).components["session_volatility"] == 0.0


def test_levels_components_and_rsi_band():
    only_sweep = bullish_ctx(zone_directions=frozenset(), recent_sweeps=(Sweep(1, 1, 1.0, 0.9, False),))
    assert score_direction(1, only_sweep, W, MTF).components["levels_liquidity"] == pytest.approx(0.5)
    wrong_way = bullish_ctx(recent_sweeps=(Sweep(1, -1, 1.0, 1.1, True),), zone_directions=frozenset())
    assert score_direction(1, wrong_way, W, MTF).components["levels_liquidity"] == 0.0
    assert score_direction(1, bullish_ctx(rsi=80.0), W, MTF).components["momentum"] == pytest.approx(0.7)
    assert score_direction(-1, bullish_ctx(rsi=40.0), W, MTF).components["momentum"] == pytest.approx(0.3)


def test_invalid_weights_and_direction():
    with pytest.raises(ValueError):
        score_direction(0, bullish_ctx(), W, MTF)
    zero = ScoringWeights(structure=0, levels_liquidity=0, momentum=0, regime=0, session_volatility=0)
    assert score_direction(1, bullish_ctx(), zero, MTF).total == 0.0
    neg = ScoringWeights(structure=-5)
    assert score_direction(1, bullish_ctx(), neg, MTF).total == 0.0
