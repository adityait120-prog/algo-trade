
import pytest

from engine.execution.position_sync import (
    PositionSynchronizer,
    PositionSyncError,
)


@pytest.fixture
def broker_positions():
    return [
        {
            "ticket": "1001",
            "symbol": "GOLD",
            "direction": 1,
            "volume": 0.01,
        }
    ]


@pytest.fixture
def local_positions():
    return [
        {
            "ticket": "1001",
            "symbol": "GOLD",
            "direction": 1,
            "volume": 0.01,
        }
    ]


def test_matching_positions_are_safe(broker_positions, local_positions):
    report = PositionSynchronizer().reconcile(
        broker_positions, local_positions
    )

    assert report.matched == ("1001",)
    assert report.safe_to_continue is True
    assert report.discrepancy_count == 0


def test_broker_only_position_is_detected(local_positions):
    broker = [
        {
            "ticket": "2001",
            "symbol": "GOLD",
            "direction": 1,
            "volume": 0.01,
        }
    ]

    report = PositionSynchronizer().reconcile(broker, local_positions)

    assert report.broker_only == ("2001",)
    assert report.safe_to_continue is False


def test_local_only_position_is_detected(broker_positions):
    local = [
        {
            "ticket": "3001",
            "symbol": "GOLD",
            "direction": -1,
            "volume": 0.01,
        }
    ]

    report = PositionSynchronizer().reconcile(broker_positions, local)

    assert report.local_only == ("3001",)
    assert report.safe_to_continue is False


def test_volume_mismatch_is_detected(broker_positions, local_positions):
    local_positions[0]["volume"] = 0.02

    report = PositionSynchronizer().reconcile(
        broker_positions, local_positions
    )

    assert len(report.mismatched) == 1
    assert "volume mismatch" in report.mismatched[0].reason
    assert report.safe_to_continue is False


def test_direction_mismatch_is_detected(broker_positions, local_positions):
    local_positions[0]["direction"] = -1

    report = PositionSynchronizer().reconcile(
        broker_positions, local_positions
    )

    assert "direction mismatch" in report.mismatched[0].reason
    assert report.safe_to_continue is False


def test_duplicate_ticket_is_rejected(broker_positions, local_positions):
    broker_positions.append(dict(broker_positions[0]))

    with pytest.raises(PositionSyncError, match="duplicate"):
        PositionSynchronizer().reconcile(
            broker_positions, local_positions
        )


def test_invalid_volume_is_rejected(broker_positions, local_positions):
    broker_positions[0]["volume"] = float("nan")

    with pytest.raises(PositionSyncError):
        PositionSynchronizer().reconcile(
            broker_positions, local_positions
        )


def test_invalid_direction_is_rejected(broker_positions, local_positions):
    broker_positions[0]["direction"] = 0

    with pytest.raises(PositionSyncError):
        PositionSynchronizer().reconcile(
            broker_positions, local_positions
        )
