"""Position sizing and per-position stop management, shared by backtests and demo execution.

Invariants:
- A BUY stop only ever moves up; a SELL stop only ever moves down.
- Break-even includes costs (spread + commission) so "break-even" is not a small loss.
- Pyramiding adds require fresh confirmation; they never average down or scale to recover.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from decimal import Decimal, DecimalException, ROUND_FLOOR

from ..config import ManagementParams


@dataclass
class Position:
    id: str
    direction: int
    entry: float
    stop_loss: float
    take_profit: float
    initial_risk: float  # price distance at entry
    size: float  # lots (live) or risk units (backtest)
    opened_index: int = 0
    opened_utc: str = ""
    strategy: str = ""
    session: str = ""
    regime: str = ""
    entry_number: int = 1
    remaining_fraction: float = 1.0
    partial_done: bool = False
    breakeven_done: bool = False
    trailing_active: bool = False
    max_favourable: float = 0.0
    realized_r: float = 0.0
    events: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    def r_multiple(self, price: float) -> float:
        if self.initial_risk <= 0:
            return 0.0
        return self.direction * (price - self.entry) / self.initial_risk

    def protected_r(self) -> float:
        """R locked in by the current stop (negative while the stop is below entry)."""
        return self.r_multiple(self.stop_loss)


def tighten(position: Position, candidate: float) -> bool:
    """Apply a new stop only if it tightens. Returns True when changed."""
    if not math.isfinite(candidate):
        return False
    if position.direction == 1 and candidate > position.stop_loss:
        position.stop_loss = candidate
        return True
    if position.direction == -1 and candidate < position.stop_loss:
        position.stop_loss = candidate
        return True
    return False


def manage_stop(position: Position, bar_high: float, bar_low: float, bar_close: float,
                atr: float, last_swing_low: float, last_swing_high: float,
                p: ManagementParams, cost_price: float = 0.0, point: float = 0.01) -> list[str]:
    """Update stop after a completed bar. Returns event labels.

    Called at bar close, so the new stop applies from the next bar. This is conservative:
    a stop raised intrabar on real ticks could only exit earlier at a better price.
    """
    events: list[str] = []
    d = position.direction
    if (d not in (-1, 1) or not all(math.isfinite(v) for v in
            (bar_high, bar_low, bar_close, position.entry, position.stop_loss,
             position.initial_risk, cost_price, point)) or position.initial_risk <= 0
            or cost_price < 0 or point <= 0 or bar_low > bar_high
            or not bar_low <= bar_close <= bar_high):
        return events
    fav_price = bar_high if d == 1 else bar_low
    position.max_favourable = max(position.max_favourable, position.r_multiple(fav_price))
    mfe = position.max_favourable

    if not position.breakeven_done and mfe >= p.breakeven_trigger_r:
        be = position.entry + d * (cost_price + p.breakeven_lock_r * position.initial_risk)
        if (bar_close - be) * d > 0:
            if tighten(position, be):
                events.append("breakeven")
            position.breakeven_done = (position.stop_loss - be) * d >= 0

    if p.trailing_mode != "none" and mfe >= p.trailing_start_r and math.isfinite(atr) and atr > 0:
        position.trailing_active = True
        if p.trailing_mode == "atr":
            cand = (bar_close - d * p.trailing_atr_mult * atr)
        elif p.trailing_mode == "fixed":
            cand = bar_close - d * p.trailing_fixed_points * point
        else:  # swing
            ref = last_swing_low if d == 1 else last_swing_high
            cand = ref - d * 0.1 * atr if math.isfinite(ref) else float("nan")
        # Never trail into the current bar's range on the wrong side of price.
        if d == 1:
            cand = min(cand, bar_close - 0.1 * atr)
        else:
            cand = max(cand, bar_close + 0.1 * atr)
        if tighten(position, cand):
            events.append(f"trail_{p.trailing_mode}")
    position.events.extend(events)
    return events


def position_size(risk_money: float, stop_distance: float, tick_size: float, tick_value: float,
                  volume_min: float, volume_step: float, volume_max: float) -> tuple[float, str | None]:
    """Calculate volume while respecting the risk budget and broker limits."""

    values = (risk_money, stop_distance, tick_size, tick_value,
              volume_min, volume_step, volume_max)

    try:
        valid = all(
            isinstance(v, (int, float))
            and not isinstance(v, bool)
            and math.isfinite(v)
            and v > 0
            for v in values
        )
    except (OverflowError, TypeError):
        valid = False

    if not valid or volume_min > volume_max:
        return 0.0, "invalid risk budget, symbol specification or stop distance"

    try:
        budget, distance, tick, value, minimum, step, maximum = (
            Decimal(str(v)) for v in values
        )

        loss_per_lot = distance / tick * value
        raw = budget / loss_per_lot

        if raw < minimum:
            return 0.0, "risk budget does not permit the broker minimum volume"

        steps = (raw / step).to_integral_value(rounding=ROUND_FLOOR)
        lots = min(steps * step, maximum)

        if lots < minimum:
            return 0.0, "risk budget does not permit the broker minimum volume"

        if lots * loss_per_lot > budget:
            return 0.0, "calculated volume exceeds risk budget"

        return float(lots), None

    except (DecimalException, OverflowError):
        return 0.0, "invalid risk budget or symbol specification"