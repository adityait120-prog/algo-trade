
"""Common interface and result models for trade execution."""

from dataclasses import dataclass
from typing import Mapping, Protocol

from ..risk.controls import RiskDecision


@dataclass(frozen=True)
class ExecutionResult:
    """Result of an execution attempt."""

    accepted: bool
    submitted: bool
    dry_run: bool
    message: str
    risk_decision: RiskDecision | None = None


class ExecutionInterface(Protocol):
    """Contract that execution implementations must follow."""

    def execute(
        self,
        snapshot: Mapping,
        trade: Mapping,
        *,
        now,
        max_snapshot_age_seconds: int = 30,
    ) -> ExecutionResult:
        """Validate a proposed trade and return its execution result."""
        ...
