
"""Read-only reconciliation of local and broker-reported positions.

This module never opens, closes, modifies, or synchronizes orders.
It only compares position records and reports discrepancies.
"""

from dataclasses import dataclass
from math import isfinite
from typing import Iterable, Mapping


@dataclass(frozen=True)
class PositionDifference:
    ticket: str
    reason: str
    local_position: dict | None = None
    broker_position: dict | None = None


@dataclass(frozen=True)
class PositionSyncReport:
    matched: tuple[str, ...]
    broker_only: tuple[str, ...]
    local_only: tuple[str, ...]
    mismatched: tuple[PositionDifference, ...]
    safe_to_continue: bool

    @property
    def discrepancy_count(self) -> int:
        return (
            len(self.broker_only)
            + len(self.local_only)
            + len(self.mismatched)
        )


class PositionSyncError(ValueError):
    """Raised when position data is invalid or ambiguous."""


def _normalize_position(position: Mapping) -> dict:
    """Validate and normalize one position record."""

    if not isinstance(position, Mapping):
        raise PositionSyncError("position must be a mapping")

    ticket = position.get("ticket")
    symbol = position.get("symbol")
    direction = position.get("direction")
    volume = position.get("volume")

    if ticket is None or not str(ticket).strip():
        raise PositionSyncError("position ticket is missing")

    if not isinstance(symbol, str) or not symbol.strip():
        raise PositionSyncError("position symbol is missing")

    if type(direction) is not int or direction not in (-1, 1):
        raise PositionSyncError("position direction must be -1 or 1")

    if isinstance(volume, bool):
        raise PositionSyncError("position volume is invalid")

    try:
        volume = float(volume)
    except (TypeError, ValueError, OverflowError) as exc:
        raise PositionSyncError("position volume is invalid") from exc

    if not isfinite(volume) or volume <= 0:
        raise PositionSyncError("position volume must be positive and finite")

    return {
        "ticket": str(ticket).strip(),
        "symbol": symbol.strip(),
        "direction": direction,
        "volume": volume,
    }


def _index_positions(positions: Iterable[Mapping]) -> dict:
    """Build a ticket index and reject duplicate tickets."""

    if positions is None:
        raise PositionSyncError("position collection is missing")

    indexed = {}

    try:
        for position in positions:
            normalized = _normalize_position(position)
            ticket = normalized["ticket"]

            if ticket in indexed:
                raise PositionSyncError(
                    f"duplicate position ticket: {ticket}"
                )

            indexed[ticket] = normalized

    except TypeError as exc:
        raise PositionSyncError(
            "positions must be an iterable of mappings"
        ) from exc

    return indexed


class PositionSynchronizer:
    """Compare local position records against broker position records."""

    def __init__(self, *, volume_tolerance: float = 0.0000001):
        if (
            isinstance(volume_tolerance, bool)
            or not isinstance(volume_tolerance, (int, float))
            or not isfinite(volume_tolerance)
            or volume_tolerance < 0
        ):
            raise ValueError("volume_tolerance must be finite and nonnegative")

        self.volume_tolerance = float(volume_tolerance)

    def reconcile(
        self,
        broker_positions: Iterable[Mapping],
        local_positions: Iterable[Mapping],
    ) -> PositionSyncReport:
        """Compare positions without modifying either collection."""

        broker = _index_positions(broker_positions)
        local = _index_positions(local_positions)

        matched = []
        broker_only = []
        local_only = []
        mismatched = []

        all_tickets = sorted(set(broker) | set(local))

        for ticket in all_tickets:
            broker_position = broker.get(ticket)
            local_position = local.get(ticket)

            if broker_position is None:
                local_only.append(ticket)
                continue

            if local_position is None:
                broker_only.append(ticket)
                continue

            differences = []

            if broker_position["symbol"] != local_position["symbol"]:
                differences.append("symbol mismatch")

            if broker_position["direction"] != local_position["direction"]:
                differences.append("direction mismatch")

            if abs(
                broker_position["volume"] - local_position["volume"]
            ) > self.volume_tolerance:
                differences.append("volume mismatch")

            if differences:
                mismatched.append(
                    PositionDifference(
                        ticket=ticket,
                        reason=", ".join(differences),
                        local_position=local_position,
                        broker_position=broker_position,
                    )
                )
            else:
                matched.append(ticket)

        safe = not broker_only and not local_only and not mismatched

        return PositionSyncReport(
            matched=tuple(matched),
            broker_only=tuple(broker_only),
            local_only=tuple(local_only),
            mismatched=tuple(mismatched),
            safe_to_continue=safe,
        )
