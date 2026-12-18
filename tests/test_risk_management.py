
import pytest

from engine.risk.management import position_size


def test_position_size_normal():
    lots, error = position_size(100, 10, 1, 1, 0.01, 0.01, 50)

    assert lots == 10.0
    assert error is None


def test_position_size_insufficient_budget():
    lots, error = position_size(0.50, 100, 1, 1, 0.01, 0.01, 50)

    assert lots == 0.0
    assert error is not None


def test_position_size_respects_broker_maximum():
    lots, error = position_size(100, 10, 1, 1, 0.01, 0.01, 0.05)

    assert lots == 0.05
    assert error is None


def test_position_size_rounds_down_to_volume_step():
    lots, error = position_size(100, 10, 1, 1, 0.01, 0.03, 50)

    assert lots == 9.99
    assert error is None


@pytest.mark.parametrize(
    "values",
    [
        (0, 10, 1, 1, 0.01, 0.01, 50),
        (100, 0, 1, 1, 0.01, 0.01, 50),
        (100, 10, 0, 1, 0.01, 0.01, 50),
        (100, 10, 1, 0, 0.01, 0.01, 50),
        (100, 10, 1, 1, 0.01, 0, 50),
    ],
)
def test_position_size_rejects_invalid_inputs(values):
    lots, error = position_size(*values)

    assert lots == 0.0
    assert error is not None
