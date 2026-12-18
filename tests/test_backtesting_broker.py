
import pytest

from engine.backtesting.broker import SimulatedBroker
from engine.backtesting.specs import XM_GOLD_SPEC

def make_broker():
    return SimulatedBroker(
        initial_balance=10000,
        symbol_spec=XM_GOLD_SPEC,
        spread_points=10,
        slippage_points=0,
        commission_per_lot=2.0,
    )


def test_broker_opens_buy_position():
    broker = make_broker()

    ticket = broker.open_market(
        direction=1,
        volume=1.0,
        stop_loss=99,
        take_profit=103,
        bar_open=100,
    )

    assert ticket == 1
    assert len(broker.positions) == 1
    assert broker.positions[ticket].entry_price == pytest.approx(100.10)


def test_buy_position_closes_at_take_profit():
    broker = make_broker()

    ticket = broker.open_market(1, 1.0, 99, 103, 100)

    closed = broker.process_bar({
        "open": 101,
        "high": 104,
        "low": 100,
        "close": 103,
    })

    assert len(closed) == 1
    assert closed[0].ticket == ticket
    assert closed[0].exit_reason == "TAKE_PROFIT"
    assert ticket not in broker.positions


def test_stop_loss_wins_when_both_levels_are_hit():
    broker = make_broker()

    broker.open_market(1, 1.0, 99, 103, 100)

    closed = broker.process_bar({
        "open": 100,
        "high": 104,
        "low": 98,
        "close": 102,
    })

    assert len(closed) == 1
    assert closed[0].exit_reason == "STOP_LOSS"


def test_broker_opens_sell_position():
    broker = make_broker()

    ticket = broker.open_market(
        direction=-1,
        volume=1.0,
        stop_loss=102,
        take_profit=98,
        bar_open=100,
    )

    assert ticket in broker.positions
    assert broker.positions[ticket].entry_price == pytest.approx(100)


def test_invalid_direction_is_rejected():
    broker = make_broker()

    with pytest.raises(ValueError):
        broker.open_market(0, 1.0, 99, 103, 100)


def test_invalid_ohlc_is_rejected():
    broker = make_broker()

    with pytest.raises(ValueError):
        broker.process_bar({
            "open": 100,
            "high": 99,
            "low": 98,
            "close": 100,
        })


def test_equity_includes_floating_profit():
    broker = make_broker()

    broker.open_market(1, 1.0, 99, 103, 100)

    assert broker.equity(101) > broker.balance


def test_initial_commission_is_deducted():
    broker = make_broker()

    broker.open_market(1, 1.0, 99, 103, 100)

    assert broker.balance == pytest.approx(9998)

def test_net_profit_includes_entry_and_exit_commission():
    broker = make_broker()

    ticket = broker.open_market(
        direction=1,
        volume=1.0,
        stop_loss=99,
        take_profit=103,
        bar_open=100,
    )

    trade = broker.close_position(ticket, exit_price=101)

    assert trade.commission == pytest.approx(4.0)
    assert trade.net_profit == pytest.approx(
        trade.gross_profit - 4.0
    )
    assert broker.balance - broker.initial_balance == pytest.approx(
        trade.net_profit
    )


def test_buy_entry_uses_historical_spread():
    broker = make_broker()

    ticket = broker.open_market(
        direction=1,
        volume=1.0,
        stop_loss=99,
        take_profit=103,
        bar_open=100,
        spread_points=50,
    )

    assert broker.positions[ticket].entry_price == pytest.approx(100.50)


def test_sell_entry_uses_historical_spread():
    broker = make_broker()

    ticket = broker.open_market(
        direction=-1,
        volume=1.0,
        stop_loss=102,
        take_profit=98,
        bar_open=100,
        spread_points=50,
    )

    assert broker.positions[ticket].entry_price == pytest.approx(100)


def test_sell_exit_uses_historical_spread():
    broker = make_broker()

    ticket = broker.open_market(
        direction=-1,
        volume=1.0,
        stop_loss=102,
        take_profit=98,
        bar_open=100,
        spread_points=10,
    )

    closed = broker.process_bar({
        "open": 100,
        "high": 101,
        "low": 99,
        "close": 100,
        "spread_points": 150,
    })

    assert len(closed) == 1
    assert closed[0].ticket == ticket
    assert closed[0].exit_reason == "STOP_LOSS"


def test_floating_sell_profit_uses_current_historical_spread():
    broker = make_broker()

    broker.open_market(-1, 1.0, 102, 98, 100)

    floating = broker.unrealized_profit(
        bid_price=99,
        spread_points=50,
    )

    assert floating == pytest.approx(50.0)


def test_equity_uses_current_historical_spread():
    broker = make_broker()

    broker.open_market(-1, 1.0, 102, 98, 100)

    equity = broker.equity(
        bid_price=99,
        spread_points=50,
    )

    assert equity == pytest.approx(10048.0)


def test_configured_spread_is_used_as_fallback():
    broker = make_broker()

    broker.open_market(-1, 1.0, 102, 98, 100)

    floating = broker.unrealized_profit(bid_price=99)

    assert floating == pytest.approx(90.0)


@pytest.mark.parametrize("spread", [-1, float("inf"), float("nan")])
def test_invalid_historical_spread_is_rejected(spread):
    broker = make_broker()

    with pytest.raises(ValueError):
        broker.open_market(
            direction=1,
            volume=1.0,
            stop_loss=99,
            take_profit=103,
            bar_open=100,
            spread_points=spread,
        )

def test_buy_stop_can_only_move_up():
    broker = make_broker()
    ticket = broker.open_market(1, 1.0, 99, 103, 100)

    assert broker.modify_stop_loss(ticket, 100) is True
    assert broker.positions[ticket].stop_loss == 100


def test_buy_stop_cannot_move_down():
    broker = make_broker()
    ticket = broker.open_market(1, 1.0, 99, 103, 100)

    assert broker.modify_stop_loss(ticket, 98) is False
    assert broker.positions[ticket].stop_loss == 99


def test_sell_stop_can_only_move_down():
    broker = make_broker()
    ticket = broker.open_market(-1, 1.0, 102, 98, 100)

    assert broker.modify_stop_loss(ticket, 100) is True
    assert broker.positions[ticket].stop_loss == 100


def test_sell_stop_cannot_move_up():
    broker = make_broker()
    ticket = broker.open_market(-1, 1.0, 102, 98, 100)

    assert broker.modify_stop_loss(ticket, 103) is False
    assert broker.positions[ticket].stop_loss == 102


def test_stop_modification_rejects_invalid_price():
    broker = make_broker()
    ticket = broker.open_market(1, 1.0, 99, 103, 100)

    with pytest.raises(ValueError):
        broker.modify_stop_loss(ticket, float("nan"))


def test_stop_modification_rejects_unknown_ticket():
    broker = make_broker()

    with pytest.raises(ValueError):
        broker.modify_stop_loss(999, 100)