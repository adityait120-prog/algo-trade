
from datetime import datetime, timezone

import pytest

from engine.config import RiskParams
from engine.execution.mt5_executor import MT5Executor
from engine.risk.kill_switch import KillSwitch


@pytest.fixture
def valid_snapshot():
    now = datetime.now(timezone.utc)

    return {
        "observed_at": now,
        "broker_connected": True,
        "broker_data_verified": True,
        "news_clear": True,
        "kill_switch_engaged": False,
        "equity": 10000.0,
        "day_start_equity": 10000.0,
        "week_start_equity": 10000.0,
        "peak_equity": 10000.0,
        "open_positions": 0,
        "pending_orders": 0,
        "open_risk_money": 0.0,
        "session_entries": 0,
        "last_loss_at": None,
        "spread_points": 10.0,
        "point": 0.01,
        "atr": 10.0,
        "tick_size": 0.01,
        "tick_value_loss": 1.0,
        "volume_min": 0.01,
        "volume_max": 50.0,
        "volume_step": 0.001,
    }


@pytest.fixture
def valid_trade():
    return {
        "direction": 1,
        "entry": 2300.0,
        "stop": 2290.0,
        "target": 2320.0,
        "volume": 0.01,
        "commission_per_lot": 2.0,
        "slippage_points": 0.0,
    }


@pytest.fixture
def initialized_kill_switch(tmp_path):
    switch = KillSwitch(tmp_path / "kill_switch.db")
    switch.initialize()
    switch.reset("test setup")
    return switch


def test_valid_trade_passes_but_is_not_submitted(
    valid_snapshot, valid_trade, initialized_kill_switch
):
    executor = MT5Executor(
        risk_limits=RiskParams(),
        kill_switch=initialized_kill_switch,
    )

    result = executor.execute(
        valid_snapshot,
        valid_trade,
        now=datetime.now(timezone.utc),
    )

    assert result.accepted is True
    assert result.submitted is False
    assert result.dry_run is True
    assert result.risk_decision.allowed is True


def test_excessive_spread_is_rejected(
    valid_snapshot, valid_trade, initialized_kill_switch
):
    valid_snapshot["spread_points"] = 50.0

    executor = MT5Executor(
        risk_limits=RiskParams(),
        kill_switch=initialized_kill_switch,
    )

    result = executor.execute(
        valid_snapshot,
        valid_trade,
        now=datetime.now(timezone.utc),
    )

    assert result.accepted is False
    assert result.submitted is False
    assert result.dry_run is True
    assert "spread limit" in result.risk_decision.reasons


def test_engaged_kill_switch_blocks_trade(
    valid_snapshot, valid_trade, tmp_path
):
    switch = KillSwitch(tmp_path / "engaged.db")
    switch.initialize()

    executor = MT5Executor(
        risk_limits=RiskParams(),
        kill_switch=switch,
    )

    result = executor.execute(
        valid_snapshot,
        valid_trade,
        now=datetime.now(timezone.utc),
    )

    assert result.accepted is False
    assert result.submitted is False
    assert result.dry_run is True


def test_missing_kill_switch_storage_blocks_trade(
    valid_snapshot, valid_trade, tmp_path
):
    switch = KillSwitch(tmp_path / "missing.db")

    executor = MT5Executor(
        risk_limits=RiskParams(),
        kill_switch=switch,
    )

    result = executor.execute(
        valid_snapshot,
        valid_trade,
        now=datetime.now(timezone.utc),
    )

    assert result.accepted is False
    assert result.submitted is False
    assert result.dry_run is True
