
import pandas as pd
import pytest

from engine.backtesting.broker import SimulatedBroker
from engine.backtesting.engine import BacktestingEngine
from engine.backtesting.specs import XM_GOLD_SPEC
from engine.config import StrategySettings

def make_broker():
    return SimulatedBroker(
        initial_balance=10000,
        symbol_spec=XM_GOLD_SPEC,
        spread_points=0,
        slippage_points=0,
        commission_per_lot=0,
    )


def make_data(rows):
    index = pd.date_range(
        "2026-12-07 00:00",
        periods=len(rows),
        freq="5min",
        tz="UTC",
    )
    return pd.DataFrame(
        rows,
        columns=["open", "high", "low", "close"],
        index=index,
        dtype=float,
    )


def test_process_bar_called_once_per_candle(monkeypatch):
    broker = make_broker()
    original_process_bar = broker.process_bar
    calls = []

    def tracked_process_bar(bar):
        calls.append(bar)
        return original_process_bar(bar)

    monkeypatch.setattr(broker, "process_bar", tracked_process_bar)

    data = make_data([
        (100, 101, 99, 100),
        (100, 102, 99, 101),
        (101, 103, 100, 102),
    ])

    engine = BacktestingEngine(
        broker,
        strategy=lambda history: None,
    )
    engine.run(data)

    assert len(calls) == len(data)


def test_pending_signal_opens_at_next_candle_open():
    broker = make_broker()
    data = make_data([
        (100, 101, 99, 100),
        (102, 103, 101, 102),
        (103, 104, 102, 103),
    ])

    def strategy(history):
        if len(history) == 1:
            return {
                "direction": 1,
                "stop_loss": 95,
                "take_profit": 110,
            }
        return None

    engine = BacktestingEngine(
        broker,
        strategy=strategy,
        close_at_end=False,
    )
    engine.run(data)

    assert len(broker.positions) == 1
    position = next(iter(broker.positions.values()))
    assert position.entry_price == pytest.approx(102)


def test_new_position_can_hit_stop_on_entry_candle():
    broker = make_broker()
    data = make_data([
        (100, 101, 99, 100),
        (100, 101, 94, 96),
        (96, 97, 95, 96),
    ])

    def strategy(history):
        if len(history) == 1:
            return {
                "direction": 1,
                "stop_loss": 95,
                "take_profit": 110,
            }
        return None

    engine = BacktestingEngine(broker, strategy=strategy)
    result = engine.run(data)

    assert result["summary"]["total_trades"] == 1
    assert result["trades"].iloc[0]["exit_reason"] == "STOP_LOSS"

def test_invalid_pending_order_is_recorded_and_backtest_continues():
    broker = make_broker()

    data = make_data([
        (100, 101, 99, 100),
        (111, 112, 110, 111),
        (112, 113, 111, 112),
    ])

    def strategy(history):
        if len(history) == 1:
            return {
                "direction": 1,
                "stop_loss": 95,
                "take_profit": 110,
            }
        return None

    engine = BacktestingEngine(
        broker,
        strategy=strategy,
        close_at_end=False,
    )

    result = engine.run(data)

    assert result["summary"]["total_trades"] == 0
    assert result["summary"]["open_positions"] == 0
    assert len(engine.signal_errors) == 1

def test_breakeven_stop_is_applied_from_next_candle():
    broker = make_broker()
    settings = StrategySettings()

    settings.indicators.atr_period = 2
    settings.management.breakeven_trigger_r = 1.0
    settings.management.breakeven_lock_r = 0.1
    settings.management.trailing_mode = "none"

    data = make_data([
        (100, 101, 99, 100),
        (100, 103, 99, 102),
        (102, 104, 101, 103),
        (103, 109, 103, 108),
        (108, 109, 100, 103),
    ])

    def strategy(history):
        if len(history) == 1:
            return {
                "direction": 1,
                "stop_loss": 97,
                "take_profit": 120,
            }
        return None

    engine = BacktestingEngine(
        broker,
        strategy=strategy,
        close_at_end=False,
        settings=settings,
    )

    engine.run(data)

    assert len(broker.positions) == 0
    assert len(broker.closed_trades) == 1
    assert broker.closed_trades[0].exit_reason == "STOP_LOSS"
    assert broker.closed_trades[0].exit_price == pytest.approx(100.3)

def test_max_open_positions_limit_is_enforced():
    broker = make_broker()
    settings = StrategySettings()
    settings.risk.max_open_positions = 1

    data = make_data([
        (100, 101, 99, 100),
        (100, 101, 99, 100),
        (100, 101, 99, 100),
    ])

    def strategy(history):
        return {
            "direction": 1,
            "stop_loss": 95,
            "take_profit": 120,
        }

    engine = BacktestingEngine(
        broker,
        strategy=strategy,
        close_at_end=False,
        settings=settings,
    )

    engine.run(data)

    assert len(broker.positions) == 1

def test_risk_sizing_buy_respects_budget_and_volume_step():
    broker = make_broker()
    settings = StrategySettings()

    engine = BacktestingEngine(
        broker,
        strategy=lambda history: None,
        settings=settings,
        risk_based_sizing=True,
    )

    row = pd.Series({
        "open": 100.0,
        "spread": 10.0,
    })

    volume = engine._calculate_risk_volume(
        direction=1,
        stop_loss=99.0,
        row=row,
    )

    assert volume == pytest.approx(0.454)
    assert volume * (1.1 / broker.tick_size * broker.tick_value
                     + 2 * broker.commission_per_lot) <= 50.0


def test_risk_sizing_sell_accounts_for_exit_spread():
    broker = make_broker()
    settings = StrategySettings()

    engine = BacktestingEngine(
        broker,
        strategy=lambda history: None,
        settings=settings,
        risk_based_sizing=True,
    )

    row = pd.Series({
        "open": 100.0,
        "spread": 10.0,
    })

    volume = engine._calculate_risk_volume(
        direction=-1,
        stop_loss=101.0,
        row=row,
    )

    assert volume == pytest.approx(0.454)
    assert volume * (1.1 / broker.tick_size * broker.tick_value
                     + 2 * broker.commission_per_lot) <= 50.0

def test_risk_based_sizing_is_used_when_opening_position():
    broker = make_broker()
    settings = StrategySettings()

    data = make_data([
        (100, 101, 99, 100),
        (102, 103, 101, 102),
        (103, 104, 102, 103),
    ])

    def strategy(history):
        if len(history) == 1:
            return {
                "direction": 1,
                "stop_loss": 95,
                "take_profit": 120,
            }
        return None

    engine = BacktestingEngine(
        broker,
        strategy=strategy,
        close_at_end=False,
        settings=settings,
        risk_based_sizing=True,
    )

    engine.run(data)

    assert len(broker.positions) == 1

    position = next(iter(broker.positions.values()))

    # $10,000 balance × 0.5% risk = $50.
    # $7 price risk × 100 ticks per price unit = $700 per lot.
    # $50 / $700 = 0.071428..., rounded DOWN to 0.071.
    assert position.volume == pytest.approx(0.071)

    assert position.volume >= broker.symbol_spec.volume_min
    assert position.volume <= broker.symbol_spec.volume_max

    step_units = (
        position.volume - broker.symbol_spec.volume_min
    ) / broker.symbol_spec.volume_step

    assert step_units == pytest.approx(round(step_units))


def test_risk_sizing_skips_volume_below_broker_minimum():
    broker = make_broker()
    settings = StrategySettings()
    settings.risk.risk_per_trade_pct = 0.001

    engine = BacktestingEngine(
        broker,
        strategy=lambda history: None,
        settings=settings,
        risk_based_sizing=True,
    )

    row = pd.Series({
        "open": 100.0,
        "spread": 10.0,
    })

    volume = engine._calculate_risk_volume(
        direction=1,
        stop_loss=99.0,
        row=row,
    )

    assert volume is None


def test_risk_sizing_caps_volume_at_broker_maximum():
    broker = make_broker()
    settings = StrategySettings()
    settings.risk.risk_per_trade_pct = 5.0

    engine = BacktestingEngine(
        broker,
        strategy=lambda history: None,
        settings=settings,
        risk_based_sizing=True,
    )

    row = pd.Series({
        "open": 100.0,
        "spread": 10.0,
    })

    volume = engine._calculate_risk_volume(
        direction=1,
        stop_loss=100.09,
        row=row,
    )

    assert volume == pytest.approx(
        broker.symbol_spec.volume_max
    )

