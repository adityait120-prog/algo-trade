from datetime import datetime, timezone, timedelta
from zoneinfo import ZoneInfo
import MetaTrader5 as mt5

SYMBOL = "GOLD"
SERVER_TZ = ZoneInfo("Europe/Nicosia")

if not mt5.initialize():
    raise RuntimeError(mt5.last_error())

try:
    now = datetime.now(timezone.utc)

    start = (now - timedelta(minutes=10)).astimezone(SERVER_TZ)
    end = now.astimezone(SERVER_TZ)

    # Encode broker-local wall time for the MT5 range request.
    start = start.replace(tzinfo=timezone.utc)
    end = end.replace(tzinfo=timezone.utc)

    positional = mt5.copy_rates_from_pos(
        SYMBOL, mt5.TIMEFRAME_M1, 0, 15
    )

    ranged = mt5.copy_rates_range(
        SYMBOL, mt5.TIMEFRAME_M1, start, end
    )

    print("UTC NOW:", now.isoformat())
    print("\nPOSITIONAL:")
    for r in positional:
        print(int(r["time"]), r["open"], r["high"],
              r["low"], r["close"])

    print("\nRANGE:")
    if ranged is not None:
        for r in ranged:
            print(int(r["time"]), r["open"], r["high"],
                  r["low"], r["close"])

    if positional is not None and ranged is not None:
        p = {int(r["time"]): r for r in positional}
        q = {int(r["time"]): r for r in ranged}

        common = sorted(set(p) & set(q))
        print("\nMATCHED TIMESTAMPS:", len(common))

        for t in common:
            print(
                datetime.fromtimestamp(t, timezone.utc).isoformat(),
                "POSITIONAL CLOSE:", p[t]["close"],
                "RANGE CLOSE:", q[t]["close"]
            )

finally:
    mt5.shutdown()