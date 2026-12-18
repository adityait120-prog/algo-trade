
from pathlib import Path
import argparse
import json
import sqlite3

from engine.analysis.signals import generate_signal
from engine.backtesting.broker import SimulatedBroker
from engine.backtesting.engine import BacktestingEngine
from engine.backtesting.specs import XM_GOLD_SPEC
from engine.backtesting.strategy_adapter import MultiTimeframeSignalStrategy
from engine.config import StrategySettings
from engine.data.market_data import CandleStore, SeriesIdentity


DATABASE = Path("data/market_data_history.sqlite3")
RESULTS_DIR = Path("backtest_results")

INITIAL_BALANCE = 5000.0
VOLUME = 0.01

TIMEFRAMES = ("M1", "M5", "M15", "H1")


def find_gold_identity(database):
    connection = sqlite3.connect(database)

    try:
        rows = connection.execute(
            "SELECT DISTINCT series FROM market_candles_v1"
        ).fetchall()
    finally:
        connection.close()

    matches = []

    for (raw_identity,) in rows:
        identity_data = json.loads(raw_identity)

        if (
            identity_data.get("kind") == "broker"
            and identity_data.get("provider") == "mt5"
            and identity_data.get("symbol") == "GOLD"
        ):
            matches.append(identity_data)

    if len(matches) != 1:
        raise RuntimeError(
            f"Expected exactly one GOLD broker series; found {len(matches)}"
        )

    return SeriesIdentity(**matches[0])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--limit-m1",
        type=int,
        default=5000,
        help="Number of most recent M1 candles to test; use 0 for all",
    )
    args = parser.parse_args()

    if args.limit_m1 < 0:
        raise ValueError("--limit-m1 cannot be negative")

    if not DATABASE.exists():
        raise FileNotFoundError(DATABASE)

    identity = find_gold_identity(DATABASE)
    store = CandleStore(DATABASE)

    try:
        frames = {
            timeframe: store.load(identity, timeframe)
            for timeframe in TIMEFRAMES
        }
    finally:
        store.close()

    for timeframe, frame in frames.items():
        if frame.empty:
            raise RuntimeError(f"No {timeframe} candles found")

    m1 = frames["M1"]

    if args.limit_m1:
        m1 = m1.iloc[-args.limit_m1:]

    if len(m1) < 300:
        raise RuntimeError("Not enough M1 history for a meaningful test")

    settings = StrategySettings()

    strategy = MultiTimeframeSignalStrategy(
        frames=frames,
        settings=settings,
        volume=VOLUME,
    )

    broker = SimulatedBroker(
        initial_balance=INITIAL_BALANCE,
        symbol_spec=XM_GOLD_SPEC,
        spread_points=0,
        slippage_points=0,
        commission_per_lot=0,
    )

    engine = BacktestingEngine(
        broker=broker,
        strategy=strategy,
        volume=VOLUME,
        close_at_end=True,
        settings=settings,
        risk_based_sizing=True,
    )

    print("Starting historical GOLD backtest")
    print(f"Initial balance: ${INITIAL_BALANCE:,.2f}")
    print(f"Symbol: {identity.symbol}")
    print(f"M1 candles: {len(m1):,}")
    print(f"Test start: {m1.index[0]}")
    print(f"Test end: {m1.index[-1]}")
    print("Spread: historical candle spread")
    print("Slippage: 0 points (preliminary assumption)")
    print("Commission: $0 (preliminary assumption)")
    print("Live trading: NOT USED")

    result = engine.run(m1)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    result["trades"].to_csv(
        RESULTS_DIR / "trades.csv",
        index=False,
    )

    result["equity_curve"].to_csv(
        RESULTS_DIR / "equity_curve.csv",
        index=False,
    )

    with open(
        RESULTS_DIR / "summary.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(result["summary"], file, indent=4)

    with open(
        RESULTS_DIR / "order_rejections.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            [
                {
                    "time": str(error["time"]),
                    "error": error["error"],
                }
                for error in engine.signal_errors
            ],
            file,
            indent=4,
        )

    print("\nBACKTEST SUMMARY")

    for key, value in result["summary"].items():
        print(f"{key}: {value}")

    print(f"\nRejected orders: {len(engine.signal_errors)}")
    print(f"Results saved in: {RESULTS_DIR.resolve()}")


if __name__ == "__main__":
    main()
