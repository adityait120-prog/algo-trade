
"""Safety-first MT5 execution adapter.

IMPORTANT:
This implementation is permanently dry-run only.
It does not connect to MT5 or submit, modify, or close orders.
"""

from datetime import datetime
from threading import Lock
from typing import Mapping

from ..config import RiskParams
from ..risk.controls import assess_trade
from ..risk.kill_switch import KillSwitch
from .interface import ExecutionResult


class MT5Executor:
    """Validate proposed trades without submitting real orders."""

    def __init__(
        self,
        risk_limits: RiskParams,
        kill_switch: KillSwitch,
    ):
        if not isinstance(risk_limits, RiskParams):
            raise TypeError("risk_limits must be a RiskParams instance")

        if not isinstance(kill_switch, KillSwitch):
            raise TypeError("A valid KillSwitch instance is required")

        self.risk_limits = risk_limits
        self.kill_switch = kill_switch
        self._lock = Lock()

        # This executor cannot be switched into live-trading mode.
        self.dry_run = True

    def execute(
        self,
        snapshot: Mapping,
        trade: Mapping,
        *,
        now: datetime,
        max_snapshot_age_seconds: int = 30,
    ) -> ExecutionResult:
        """Run risk checks and simulate an execution decision.

        No MT5 connection or order submission occurs.
        """

        with self._lock:
            decision = assess_trade(
                snapshot=snapshot,
                trade=trade,
                limits=self.risk_limits,
                now=now,
                kill_switch=self.kill_switch,
                max_snapshot_age_seconds=max_snapshot_age_seconds,
            )

            if not decision.allowed:
                return ExecutionResult(
                    accepted=False,
                    submitted=False,
                    dry_run=True,
                    message="Trade rejected by risk controls: "
                            + "; ".join(decision.reasons),
                    risk_decision=decision,
                )

            return ExecutionResult(
                accepted=True,
                submitted=False,
                dry_run=True,
                message=(
                    "Trade passed risk checks. "
                    "Dry-run only: no MT5 order was submitted."
                ),
                risk_decision=decision,
            )
