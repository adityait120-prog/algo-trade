
"""Historical-candle backtesting engine.

Research only. This module never connects to MT5 or submits live orders.

Signal timing:
- The strategy receives only candles available up to the current candle.
- A signal generated after candle i is executed at candle i+1 open.
- Existing positions are checked against each completed candle.
"""

from __future__ import annotations

from dataclasses import asdict
from math import isfinite
from typing import Callable, Optional

import pandas as pd

from engine.backtesting.broker import SimulatedBroker
from engine.analysis.indicators import atr as calculate_atr
from engine.config import StrategySettings
from engine.risk.management import Position as ManagedPosition
from engine.risk.management import manage_stop
from decimal import Decimal, ROUND_DOWN

class BacktestingEngine:
    """Run a strategy against historical OHLC candles."""

    REQUIRED_COLUMNS = ("open", "high", "low", "close")

    def __init__(
        self,
        broker: SimulatedBroker,
        strategy: Callable,
        volume: float = 0.01,
        close_at_end: bool = True,
        settings=None,
        risk_based_sizing: bool = False,
    ):
        if not isinstance(broker, SimulatedBroker):
            raise TypeError("broker must be a SimulatedBroker")

        if not callable(strategy):
            raise TypeError("strategy must be callable")

        if not isfinite(float(volume)) or float(volume) <= 0:
            raise ValueError("volume must be a positive finite number")

        if settings is not None and not isinstance(settings, StrategySettings):
            raise TypeError("settings must be a StrategySettings instance")

        self.broker = broker
        self.strategy = strategy
        self.volume = float(volume)
        self.close_at_end = bool(close_at_end)
        self.risk_based_sizing = bool(risk_based_sizing)
        self.settings = settings if settings is not None else StrategySettings()

        self.equity_curve = []
        self.signal_errors = []
        self.managed_positions = {}
        self.management_events = []

    @staticmethod
    def _validate_data(data: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(data, pd.DataFrame):
            raise TypeError("data must be a pandas DataFrame")

        if data.empty:
            raise ValueError("No historical candles supplied")

        missing = [
            col for col in BacktestingEngine.REQUIRED_COLUMNS
            if col not in data.columns
        ]

        if missing:
            raise ValueError(
                "Missing required candle columns: " + ", ".join(missing)
            )

        frame = data.copy()

        if not frame.index.is_monotonic_increasing:
            frame = frame.sort_index()

        if frame.index.has_duplicates:
            raise ValueError("Candle timestamps must be unique")

        for col in BacktestingEngine.REQUIRED_COLUMNS:
            frame[col] = pd.to_numeric(frame[col], errors="raise")

        if "spread" in frame.columns:
            frame["spread"] = pd.to_numeric(
                frame["spread"], errors="raise"
            )

        values = frame[list(BacktestingEngine.REQUIRED_COLUMNS)]

        if values.isna().any().any():
            raise ValueError("OHLC data contains missing values")

        if not values.map(lambda x: isfinite(float(x))).all().all():
            raise ValueError("OHLC data contains non-finite values")

        if (values <= 0).any().any():
            raise ValueError("OHLC prices must be positive")

        invalid = (
            (frame["high"] < frame["low"])
            | (frame["high"] < frame["open"])
            | (frame["high"] < frame["close"])
            | (frame["low"] > frame["open"])
            | (frame["low"] > frame["close"])
        )

        if invalid.any():
            raise ValueError("Invalid OHLC candle detected")

        if "spread" in frame.columns:
            if frame["spread"].isna().any():
                raise ValueError("Spread column contains missing values")

            if (
                not frame["spread"].map(
                    lambda x: isfinite(float(x)) and float(x) >= 0
                ).all()
            ):
                raise ValueError("Spread must be finite and non-negative")

        return frame

    @staticmethod
    def _bar_dict(row, timestamp=None) -> dict:
        bar = {
            "open": float(row["open"]),
            "high": float(row["high"]),
            "low": float(row["low"]),
            "close": float(row["close"]),
        }

        if "spread" in row.index:
            bar["spread_points"] = float(row["spread"])

        if timestamp is not None:
            bar["timestamp"] = str(timestamp)

        return bar

    def _spread(self, row) -> Optional[float]:
        if "spread" in row.index:
            return float(row["spread"])
        return None

    def _record_equity(self, timestamp, close_price, spread):
        equity = self.broker.equity(
            float(close_price),
            spread_points=spread,
        )

        self.equity_curve.append({
            "time": timestamp,
            "balance": float(self.broker.balance),
            "equity": float(equity),
            "open_positions": len(self.broker.positions),
        })

    def _calculate_risk_volume(self, direction, stop_loss, row):
        """Calculate broker-valid volume without exceeding planned risk."""

        risk_pct = self.settings.risk.risk_per_trade_pct
        risk_budget = self.broker.balance * risk_pct / 100.0

        if not isfinite(risk_budget) or risk_budget <= 0:
            raise ValueError("Invalid risk budget")

        spread_points = self._spread(row)
        if spread_points is None:
            spread_points = self.broker.spread_points

        spread_price = spread_points * self.broker.point
        slippage_price = self.broker.slippage_price
        bar_open = float(row["open"])

        if direction == 1:
            entry_price = (
                bar_open + spread_price + slippage_price
            )
            price_risk = (
                abs(entry_price - stop_loss) + slippage_price
            )

        elif direction == -1:
            entry_price = bar_open - slippage_price
            price_risk = (
                abs(stop_loss - entry_price)
                + spread_price
                + slippage_price
            )

        else:
            raise ValueError("Invalid trade direction")

        if not isfinite(price_risk) or price_risk <= 0:
            raise ValueError("Invalid stop-loss risk distance")

        tick_risk_per_lot = (
            price_risk / self.broker.tick_size
        ) * self.broker.tick_value

        commission_per_lot = (
            2.0 * self.broker.commission_per_lot
        )

        risk_per_lot = (
            tick_risk_per_lot + commission_per_lot
        )

        if not isfinite(risk_per_lot) or risk_per_lot <= 0:
            raise ValueError("Invalid risk per lot")

        raw_volume = risk_budget / risk_per_lot

        minimum = Decimal(str(self.broker.symbol_spec.volume_min))
        maximum = Decimal(str(self.broker.symbol_spec.volume_max))
        step = Decimal(str(self.broker.symbol_spec.volume_step))

        raw = Decimal(str(raw_volume))

        if raw < minimum:
            return None

        if raw > maximum:
            raw = maximum

        steps = ((raw - minimum) / step).to_integral_value(
            rounding=ROUND_DOWN
        )

        volume = minimum + steps * step

        if volume > maximum:
            volume = maximum

        return float(volume)

    def _execute_signal(self, signal: dict, row , timestamp=None) -> Optional[int]:
        """Execute a validated strategy signal at the next candle open."""

        if signal is None:
            return None

        if not isinstance(signal, dict):
            raise TypeError("Strategy must return a dict or None")

        direction = signal.get("direction")

        if direction is None or direction == 0:
            return None

        if direction not in (-1, 1):
            raise ValueError("Signal direction must be 1, -1, or 0")

        stop_loss = float(signal["stop_loss"])
        take_profit = float(signal["take_profit"])

        max_positions = self.settings.risk.max_open_positions

        if len(self.broker.positions) >= max_positions:
            return None

        if self.risk_based_sizing:
            trade_volume = self._calculate_risk_volume(
                direction=int(direction),
                stop_loss=stop_loss,
                row=row,
            )

            if trade_volume is None:
                return None
        else:
            trade_volume = float(signal.get("volume", self.volume))

        return self.broker.open_market(
            direction=int(direction),
            volume=trade_volume,
            stop_loss=stop_loss,
            take_profit=take_profit,
            bar_open=float(row["open"]),
            spread_points=self._spread(row),
            entry_time=str(timestamp) if timestamp is not None else None,
        )
    def _manage_open_positions(self, history, bar, index, timestamp):
        """Manage stops after a completed candle; changes apply next candle."""

        # Remove management state for positions already closed by the broker.
        open_tickets = set(self.broker.positions)
        for ticket in list(self.managed_positions):
            if ticket not in open_tickets:
                del self.managed_positions[ticket]

        # Calculate ATR using only candles completed up to this candle.
        atr_value = float("nan")
        atr_series = calculate_atr(
            history["high"],
            history["low"],
            history["close"],
            n=self.settings.indicators.atr_period,
        )

        if not atr_series.empty and pd.notna(atr_series.iloc[-1]):
            atr_value = float(atr_series.iloc[-1])

        for ticket, broker_position in list(self.broker.positions.items()):
            managed = self.managed_positions.get(ticket)

            # Create persistent management state once per broker ticket.
            if managed is None:
                initial_risk = abs(
                    broker_position.entry_price - broker_position.stop_loss
                )

                if initial_risk <= 0:
                    continue

                managed = ManagedPosition(
                    id=str(ticket),
                    direction=broker_position.direction,
                    entry=broker_position.entry_price,
                    stop_loss=broker_position.stop_loss,
                    take_profit=broker_position.take_profit,
                    initial_risk=initial_risk,
                    size=broker_position.volume,
                    opened_index=index,
                    opened_utc=timestamp.isoformat(),
                )

            # Convert round-trip commission and estimated exit slippage
            # into a price distance. Spread is not added a second time.
            volume = broker_position.volume
            commission_total = (
                2.0 * self.broker.commission_per_lot * volume
            )

            commission_price = (
                commission_total
                / (self.broker.tick_value * volume)
                * self.broker.tick_size
            )

            cost_price = commission_price + self.broker.slippage_price

            # Work on a copy so rejected broker modifications cannot leave
            # the internal management state out of sync with the broker.
            import copy
            candidate = copy.deepcopy(managed)

            events = manage_stop(
                position=candidate,
                bar_high=float(bar["high"]),
                bar_low=float(bar["low"]),
                bar_close=float(bar["close"]),
                atr=atr_value,
                last_swing_low=float("nan"),
                last_swing_high=float("nan"),
                p=self.settings.management,
                cost_price=cost_price,
                point=self.broker.point,
            )

            stop_changed = candidate.stop_loss != broker_position.stop_loss

            if stop_changed:
                try:
                    accepted = self.broker.modify_stop_loss(
                        ticket,
                        candidate.stop_loss,
                    )
                except ValueError as exc:
                    self.signal_errors.append({
                        "time": timestamp,
                        "ticket": ticket,
                        "error": f"Stop modification rejected: {exc}",
                    })
                    continue

                if not accepted:
                    continue

            self.managed_positions[ticket] = candidate

            if events:
                self.management_events.append({
                    "time": timestamp,
                    "ticket": ticket,
                    "events": events,
                    "stop_loss": candidate.stop_loss,
                })
    def run(self, data: pd.DataFrame) -> dict:
        """Run the backtest and return trades, equity and summary."""

        frame = self._validate_data(data)

        self.equity_curve = []
        self.signal_errors = []
        self.managed_positions = {}
        self.management_events = []

        pending_signal = None

        for index in range(len(frame)):
            timestamp = frame.index[index]
            row = frame.iloc[index]
            bar = self._bar_dict(row, timestamp)
            spread = self._spread(row)

           

                        # Execute the previous candle's signal at this candle's open.
            if pending_signal is not None:
                try:
                    self._execute_signal(pending_signal, row, timestamp)
                except ValueError as exc:
                    self.signal_errors.append({
                        "time": timestamp,
                        "error": str(exc),
                    })
                finally:
                    pending_signal = None

            # Process all positions exactly once against this candle.
            self.broker.process_bar(bar)
            # Manage stops after the candle closes.
            # Any modified stop applies from the next candle.
            history = frame.iloc[:index + 1]

            self._manage_open_positions(
                history=history,
                bar=bar,
                index=index,
                timestamp=timestamp,
            )

            self._record_equity(
                timestamp,
                row["close"],
                spread,
            )

            # Generate a signal using only data available up to this candle.
            if index < len(frame) - 1:
                history = frame.iloc[:index + 1]
                signal = self.strategy(history)

                if signal is not None:
                    pending_signal = signal

        # Close remaining positions using the last candle's close.
        if self.close_at_end and self.broker.positions:
            last = frame.iloc[-1]
            last_spread = self._spread(last)

            for ticket in list(self.broker.positions.keys()):
                position = self.broker.positions[ticket]

                if position.direction == 1:
                    exit_price = float(last["close"])
                else:
                    exit_price = (
                        float(last["close"])
                        + (last_spread if last_spread is not None
                           else self.broker.spread_points)
                        * self.broker.point
                    )

                self.broker.close_position(
                    ticket,
                    exit_price,
                    reason="END_OF_TEST",
                )

            self._record_equity(
                frame.index[-1],
                last["close"],
                last_spread,
            )

        trades = [
            asdict(trade)
            for trade in self.broker.closed_trades
        ]

        trade_frame = pd.DataFrame(trades)

        final_balance = float(self.broker.balance)

        if self.equity_curve:
            equity_frame = pd.DataFrame(self.equity_curve)
            peak = equity_frame["equity"].cummax()
            drawdown = peak - equity_frame["equity"]
            max_drawdown = float(drawdown.max())
        else:
            equity_frame = pd.DataFrame()
            max_drawdown = 0.0

        if not trade_frame.empty:
            profits = trade_frame["net_profit"]
            wins = int((profits > 0).sum())
            losses = int((profits < 0).sum())
            total_trades = len(trade_frame)
            gross_profit = float(profits[profits > 0].sum())
            gross_loss = float(abs(profits[profits < 0].sum()))
            profit_factor = (
                gross_profit / gross_loss
                if gross_loss > 0
                else None
            )
        else:
            wins = losses = total_trades = 0
            gross_profit = gross_loss = 0.0
            profit_factor = None

        summary = {
            "initial_balance": self.broker.initial_balance,
            "final_balance": final_balance,
            "net_profit": final_balance - self.broker.initial_balance,
            "return_percent": (
                (final_balance / self.broker.initial_balance - 1) * 100
            ),
            "total_trades": total_trades,
            "winning_trades": wins,
            "losing_trades": losses,
            "win_rate_percent": (
                wins / total_trades * 100 if total_trades else 0.0
            ),
            "gross_profit": gross_profit,
            "gross_loss": gross_loss,
            "profit_factor": profit_factor,
            "max_drawdown": max_drawdown,
            "open_positions": len(self.broker.positions),
        }

        return {
            "summary": summary,
            "trades": trade_frame,
            "equity_curve": equity_frame,
        }
