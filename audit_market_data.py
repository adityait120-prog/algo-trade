
import sqlite3
import pandas as pd

DB = "data/market_data_history.sqlite3"

con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)

timeframes = ["M1", "M5", "M15", "H1"]

for tf in timeframes:
    df = pd.read_sql_query("""
        SELECT time, open, high, low, close, tick_volume, spread
        FROM market_candles_v1
        WHERE timeframe = ?
        ORDER BY time
    """, con, params=(tf,))

    print("\n" + "=" * 45)
    print("TIMEFRAME:", tf)
    print("=" * 45)

    print("Total candles:", len(df))

    if df.empty:
        print("No data found")
        continue

    print("Duplicate timestamps:", df["time"].duplicated().sum())
    print("Unordered timestamps:", (df["time"].diff().dropna() <= 0).sum())

    invalid = (
        (df["high"] < df["low"]) |
        (df["high"] < df["open"]) |
        (df["high"] < df["close"]) |
        (df["low"] > df["open"]) |
        (df["low"] > df["close"]) |
        (df[["open", "high", "low", "close"]] <= 0).any(axis=1)
    )

    print("Invalid OHLC candles:", invalid.sum())
    print("Zero/negative volume:", (df["tick_volume"] < 0).sum())
    print("Negative spread:", (df["spread"] < 0).sum())

    print("First timestamp:", pd.to_datetime(df["time"].iloc[0], unit="s", utc=True))
    print("Last timestamp:", pd.to_datetime(df["time"].iloc[-1], unit="s", utc=True))

con.close()

print("\nAUDIT COMPLETE")
