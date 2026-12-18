
import pytest

from engine.backtesting.broker import SimulatedBroker
from engine.backtesting.specs import XM_GOLD_SPEC

def make_broker(slippage_points=0):
    return SimulatedBroker(
        initial_balance=10000,
        symbol_spec=XM_GOLD_SPEC,
        spread_points=10,
        slippage_points=slippage_points,
        commission_per_lot=2.0,
    )


def test_sell_position_closes_at_take_profit():
    broker = make_broker()

    ticket = broker.open_market(-1, 1.0, 102, 98, 100)

    closed = broker.process_bar({
        "open": 99,
        "high": 100,
        "low": 97,
        "close": 98,
    })

    assert len(closed) == 1
    assert closed[0].ticket == ticket
    assert closed[0].exit_reason == "TAKE_PROFIT"


def test_buy_position_closes_at_stop_loss():
    broker = make_broker()

    ticket = broker.open_market(1, 1.0, 99, 103, 100)

    closed = broker.process_bar({
        "open": 100,
        "high": 101,
        "low": 98,
        "close": 99,
    })

    assert len(closed) == 1
    assert closed[0].ticket == ticket
    assert closed[0].exit_reason == "STOP_LOSS"


def test_buy_gap_through_stop_exits_at_open():
    broker = make_broker()
    ticket = broker.open_market(1, 1.0, 99, 103, 100)

    closed = broker.process_bar({
        "open": 97,
        "high": 100,
        "low": 96,
        "close": 98,
    })

    assert closed[0].ticket == ticket
    assert closed[0].exit_price == pytest.approx(97)


def test_nonzero_slippage_is_adverse():
    broker = make_broker(slippage_points=5)

    ticket = broker.open_market(1, 1.0, 99, 103, 100)

    assert broker.positions[ticket].entry_price == pytest.approx(100.15)

    trade = broker.close_position(ticket, exit_price=101)

    assert trade.exit_price == pytest.approx(100.95)


def test_zero_volume_is_rejected():
    broker = make_broker()

    with pytest.raises(ValueError):
        broker.open_market(1, 0, 99, 103, 100)


def test_non_finite_exit_price_is_rejected():
    broker = make_broker()
    ticket = broker.open_market(1, 1.0, 99, 103, 100)

    with pytest.raises(ValueError):
        broker.close_position(ticket, float("inf"))
