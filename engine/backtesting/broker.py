
"""Historical-candle simulated broker.

Research/backtesting only. Never connects to MT5 or sends live orders.

Candle OHLC values are treated as Bid prices. Ask prices are derived
using the configured spread.
"""

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from math import isfinite
from typing import Optional

from engine.backtesting.specs import SymbolSpec


@dataclass
class Position:
    ticket: int
    direction: int
    volume: float
    entry_price: float
    stop_loss: float
    take_profit: float
    entry_commission: float
    entry_time: Optional[str] = None
    initial_stop_loss: Optional[float] = None
    initial_take_profit: Optional[float] = None


@dataclass
class ClosedTrade:
    ticket: int
    direction: int
    volume: float
    entry_price: float
    exit_price: float
    gross_profit: float
    commission: float
    net_profit: float
    exit_reason: str
    entry_time: Optional[str] = None
    exit_time: Optional[str] = None
    initial_stop_loss: Optional[float] = None
    final_stop_loss: Optional[float] = None
    take_profit: Optional[float] = None


class SimulatedBroker:
    """A simple broker simulator for historical candle backtesting."""

    def __init__(
        self,
        initial_balance: float,
        symbol_spec: SymbolSpec,
        spread_points: float = 0.0,
        slippage_points: float = 0.0,
        commission_per_lot: float = 0.0,
    ):
        if not isinstance(symbol_spec, SymbolSpec):
            raise TypeError("symbol_spec must be a SymbolSpec")

        values = (
            initial_balance,
            spread_points,
            slippage_points,
            commission_per_lot,
        )

        if not all(isfinite(v) for v in values):
            raise ValueError("Broker settings must be finite numbers")

        if any(v < 0 for v in values):
            raise ValueError("Broker settings cannot be negative")

        if initial_balance <= 0:
            raise ValueError("Initial balance must be positive")

        # Keep the selected contract specification attached to this broker.
        self.symbol_spec = symbol_spec

        self.tick_size = float(symbol_spec.tick_size)
        self.tick_value = float(symbol_spec.tick_value)
        self.point = float(symbol_spec.point)

        if (
            not all(isfinite(v) for v in (self.tick_size, self.tick_value, self.point))
            or self.tick_size <= 0
            or self.tick_value <= 0
            or self.point <= 0
        ):
            raise ValueError(
                "Symbol tick size, tick value and point must be positive finite numbers"
            )

        self.initial_balance = float(initial_balance)
        self.balance = float(initial_balance)

        self.spread_points = float(spread_points)
        self.slippage_points = float(slippage_points)
        self.commission_per_lot = float(commission_per_lot)

        self.positions = {}
        self.closed_trades = []
        self._next_ticket = 1

    @property
    def spread_price(self):
        return self.spread_points * self.point

    @property
    def slippage_price(self):
        return self.slippage_points * self.point

    def _validate_volume(self, volume):
        """Validate volume against the configured symbol's min/max/step."""
        try:
            value = Decimal(str(volume))
            minimum = Decimal(str(self.symbol_spec.volume_min))
            maximum = Decimal(str(self.symbol_spec.volume_max))
            step = Decimal(str(self.symbol_spec.volume_step))
        except (InvalidOperation, TypeError, ValueError):
            raise ValueError("Invalid volume")

        if not value.is_finite():
            raise ValueError("Volume must be finite")

        if not minimum <= value <= maximum:
            raise ValueError("Volume is outside broker limits")

        if (value - minimum) % step != 0:
            raise ValueError("Volume does not match broker volume step")

    def _commission(self, volume):
        return self.commission_per_lot * volume

    def _calculate_profit(self, direction, entry, exit_price, volume):
        price_change = (exit_price - entry) * direction
        ticks = price_change / self.tick_size
        return ticks * self.tick_value * volume

    def open_market(
        self,
        direction: int,
        volume: float,
        stop_loss: float,
        take_profit: float,
        bar_open: float,
        spread_points: Optional[float] = None,
        entry_time: Optional[str] = None,
    ) -> int:
        """Open at the next candle's opening price.

        If supplied, spread_points overrides the configured fallback spread
        for this entry only.
        """

        spread = self.spread_points if spread_points is None else spread_points
        if not isfinite(spread) or spread < 0:
            raise ValueError("Spread must be a non-negative finite number")
        spread_price = spread * self.point

        values = (volume, stop_loss, take_profit, bar_open)
        if not all(isfinite(v) for v in values):
            raise ValueError("Trade values must be finite numbers")

        if direction not in (-1, 1):
            raise ValueError("Direction must be 1 (BUY) or -1 (SELL)")

        self._validate_volume(volume)

        if bar_open <= 0:
            raise ValueError("Bar opening price must be positive")

        if stop_loss <= 0 or take_profit <= 0:
            raise ValueError("Stop-loss and take-profit must be positive")

        if direction == 1:
            # BUY enters at Ask: Bid open + spread + slippage.
            entry_price = (
                bar_open + spread_price + self.slippage_price
            )

            if not stop_loss < entry_price < take_profit:
                raise ValueError("BUY requires SL < executable entry < TP")

        else:
            # SELL enters at Bid: Bid open - slippage.
            entry_price = bar_open - self.slippage_price

            if not take_profit < entry_price < stop_loss:
                raise ValueError("SELL requires TP < executable entry < SL")

        commission = self._commission(volume)
        self.balance -= commission

        ticket = self._next_ticket
        self._next_ticket += 1

        self.positions[ticket] = Position(
            ticket=ticket,
            direction=direction,
            volume=float(volume),
            entry_price=entry_price,
            stop_loss=float(stop_loss),
            take_profit=float(take_profit),
            entry_commission=commission,
            entry_time=entry_time,
            initial_stop_loss=float(stop_loss),
            initial_take_profit=float(take_profit),
        )

        return ticket

    def modify_stop_loss(self, ticket: int, new_stop_loss: float) -> bool:
        """Tighten an open position's stop-loss without ever loosening it."""

        if ticket not in self.positions:
            raise ValueError("Position does not exist")

        if not isfinite(new_stop_loss) or new_stop_loss <= 0:
            raise ValueError("Stop-loss must be positive and finite")

        position = self.positions[ticket]

        if position.direction == 1:
            if new_stop_loss <= position.stop_loss:
                return False

            if new_stop_loss >= position.take_profit:
                raise ValueError("BUY stop-loss must remain below take-profit")

        else:
            if new_stop_loss >= position.stop_loss:
                return False

            if new_stop_loss <= position.take_profit:
                raise ValueError("SELL stop-loss must remain above take-profit")

        position.stop_loss = float(new_stop_loss)
        return True

    def close_position(
        self,
        ticket: int,
        exit_price: float,
        reason: str = "MANUAL",
        exit_time: Optional[str] = None,
    ) -> ClosedTrade:
        """Close at the supplied executable quote, less/plus slippage."""

        if ticket not in self.positions:
            raise ValueError("Position does not exist")

        if not isfinite(exit_price) or exit_price <= 0:
            raise ValueError("Exit price must be a positive finite number")

        position = self.positions.pop(ticket)

        if position.direction == 1:
            actual_exit = exit_price - self.slippage_price
        else:
            actual_exit = exit_price + self.slippage_price

        gross_profit = self._calculate_profit(
            position.direction,
            position.entry_price,
            actual_exit,
            position.volume,
        )

        exit_commission = self._commission(position.volume)
        total_commission = position.entry_commission + exit_commission

        # Entry commission was already deducted when the position opened.
        # Subtract both commissions from the reported trade profit.
        net_profit = gross_profit - total_commission

        # Only deduct exit commission here to avoid charging entry twice.
        self.balance += gross_profit - exit_commission

        trade = ClosedTrade(
            ticket=position.ticket,
            direction=position.direction,
            volume=position.volume,
            entry_price=position.entry_price,
            exit_price=actual_exit,
            gross_profit=gross_profit,
            commission=total_commission,
            net_profit=net_profit,
            exit_reason=reason,
            entry_time=position.entry_time,
            exit_time=exit_time,
            initial_stop_loss=position.initial_stop_loss,
            final_stop_loss=position.stop_loss,
            take_profit=position.take_profit,
        )

        self.closed_trades.append(trade)
        return trade

    def process_bar(self, bar: dict) -> list:
        """Check positions against a completed candle.

        If both SL and TP are touched in one candle, assume SL first.
        This is a conservative assumption when intrabar data is unavailable.
        """

        required = ("open", "high", "low", "close")

        if any(key not in bar for key in required):
            raise ValueError("Bar must contain open, high, low and close")

        try:
            open_price = float(bar["open"])
            high = float(bar["high"])
            low = float(bar["low"])
            close = float(bar["close"])
            spread = float(bar.get("spread_points", self.spread_points))
        except (TypeError, ValueError):
            raise ValueError("Candle values must be numeric")

        values = (open_price, high, low, close, spread)

        if not all(isfinite(v) for v in values):
            raise ValueError("Candle values must be finite")

        if (
            min(open_price, high, low, close) <= 0
            or spread < 0
            or high < max(open_price, close, low)
            or low > min(open_price, close, high)
        ):
            raise ValueError("Invalid OHLC candle or spread")

        spread_price = spread * self.point
        closed = []

        for ticket, position in list(self.positions.items()):

            if position.direction == 1:
                # BUY positions close using Bid prices.
                stop_hit = low <= position.stop_loss
                target_hit = high >= position.take_profit

                if stop_hit:
                    exit_price = (
                        open_price
                        if open_price < position.stop_loss
                        else position.stop_loss
                    )
                    reason = "STOP_LOSS"

                elif target_hit:
                    exit_price = (
                        open_price
                        if open_price > position.take_profit
                        else position.take_profit
                    )
                    reason = "TAKE_PROFIT"

                else:
                    continue

            else:
                # SELL positions close using Ask prices.
                ask_open = open_price + spread_price
                ask_high = high + spread_price
                ask_low = low + spread_price

                stop_hit = ask_high >= position.stop_loss
                target_hit = ask_low <= position.take_profit

                if stop_hit:
                    exit_price = (
                        ask_open
                        if ask_open > position.stop_loss
                        else position.stop_loss
                    )
                    reason = "STOP_LOSS"

                elif target_hit:
                    exit_price = (
                        ask_open
                        if ask_open < position.take_profit
                        else position.take_profit
                    )
                    reason = "TAKE_PROFIT"

                else:
                    continue

            trade = self.close_position(ticket, exit_price, reason, exit_time=bar.get("timestamp") )
            closed.append(trade)

        return closed

    def unrealized_profit(
        self,
        bid_price: float,
        spread_points: Optional[float] = None,
    ) -> float:
        """Calculate floating P/L using the current Bid price.

        If supplied, spread_points overrides the configured fallback spread
        for this mark-to-market calculation only.
        """

        spread = self.spread_points if spread_points is None else spread_points
        if not isfinite(spread) or spread < 0:
            raise ValueError("Spread must be a non-negative finite number")
        spread_price = spread * self.point

        if not isfinite(bid_price) or bid_price <= 0:
            raise ValueError("Bid price must be positive and finite")

        total = 0.0

        for position in self.positions.values():

            if position.direction == 1:
                exit_price = bid_price
            else:
                exit_price = bid_price + spread_price

            total += self._calculate_profit(
                position.direction,
                position.entry_price,
                exit_price,
                position.volume,
            )

        return total

    def equity(
        self,
        bid_price: float,
        spread_points: Optional[float] = None,
    ) -> float:
        return self.balance + self.unrealized_profit(
            bid_price,
            spread_points=spread_points,
        )

    def summary(self, bid_price: Optional[float] = None) -> dict:
        """Return a simple account summary."""

        floating = (
            self.unrealized_profit(bid_price)
            if bid_price is not None
            else None
        )

        return {
            "initial_balance": self.initial_balance,
            "balance": self.balance,
            "equity": (
                self.balance + floating
                if floating is not None
                else self.balance
            ),
            "floating_profit": floating,
            "open_positions": len(self.positions),
            "closed_trades": len(self.closed_trades),
            "total_net_profit": sum(
                trade.net_profit for trade in self.closed_trades
            ),
        }
