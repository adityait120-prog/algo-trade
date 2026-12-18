
import pytest

from engine.risk.management import Position, tighten, manage_stop
from engine.config import ManagementParams


def make_position(direction=1):
    return Position(
        id="test",
        direction=direction,
        entry=100.0,
        stop_loss=95.0 if direction == 1 else 105.0,
        take_profit=110.0 if direction == 1 else 90.0,
        initial_risk=5.0,
        size=1.0,
    )


def test_buy_stop_only_moves_up():
    position = make_position(1)

    assert tighten(position, 97.0) is True
    assert position.stop_loss == 97.0

    assert tighten(position, 96.0) is False
    assert position.stop_loss == 97.0


def test_sell_stop_only_moves_down():
    position = make_position(-1)

    assert tighten(position, 103.0) is True
    assert position.stop_loss == 103.0

    assert tighten(position, 104.0) is False
    assert position.stop_loss == 103.0


def test_non_finite_stop_is_rejected():
    position = make_position(1)

    assert tighten(position, float("nan")) is False
    assert tighten(position, float("inf")) is False


def test_buy_break_even_includes_costs():
    position = make_position(1)
    params = ManagementParams(trailing_mode="none")

    events = manage_stop(
        position,
        bar_high=106.0,
        bar_low=104.0,
        bar_close=105.5,
        atr=1.0,
        last_swing_low=104.0,
        last_swing_high=106.0,
        p=params,
        cost_price=0.2,
        point=0.01,
    )

    assert "breakeven" in events
    assert position.stop_loss == pytest.approx(100.7)


def test_sell_break_even_includes_costs():
    position = make_position(-1)
    params = ManagementParams(trailing_mode="none")

    events = manage_stop(
        position,
        bar_high=96.0,
        bar_low=94.0,
        bar_close=94.5,
        atr=1.0,
        last_swing_low=94.0,
        last_swing_high=96.0,
        p=params,
        cost_price=0.2,
        point=0.01,
    )

    assert "breakeven" in events
    assert position.stop_loss == pytest.approx(99.3)


def test_trailing_stop_never_loosen_buy_stop():
    position = make_position(1)
    params = ManagementParams(
        trailing_mode="atr",
        trailing_start_r=1.0,
        trailing_atr_mult=1.5,
    )

    manage_stop(
        position, 110.0, 104.0, 109.0, 2.0,
        104.0, 110.0, params
    )

    previous_stop = position.stop_loss

    manage_stop(
        position, 108.0, 105.0, 106.0, 2.0,
        105.0, 108.0, params
    )

    assert position.stop_loss >= previous_stop


def test_trailing_stop_never_loosen_sell_stop():
    position = make_position(-1)
    params = ManagementParams(
        trailing_mode="atr",
        trailing_start_r=1.0,
        trailing_atr_mult=1.5,
    )

    manage_stop(
        position, 96.0, 90.0, 91.0, 2.0,
        90.0, 96.0, params
    )

    previous_stop = position.stop_loss

    manage_stop(
        position, 95.0, 92.0, 94.0, 2.0,
        92.0, 95.0, params
    )

    assert position.stop_loss <= previous_stop
