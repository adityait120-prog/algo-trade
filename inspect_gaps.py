
import sqlite3

conn = sqlite3.connect("data/market_data_history.sqlite3")

print("DATABASE INTEGRITY:")
print(conn.execute("PRAGMA integrity_check").fetchone()[0])

print("\nTIMEFRAME COUNTS:")

for timeframe in ("M1", "M5", "M15", "H1"):
    total = conn.execute("""
        SELECT COUNT(*)
        FROM market_candles_v1
        WHERE timeframe = ?
    """, (timeframe,)).fetchone()[0]

    unique_times = conn.execute("""
        SELECT COUNT(DISTINCT time)
        FROM market_candles_v1
        WHERE timeframe = ?
    """, (timeframe,)).fetchone()[0]

    print(
        timeframe,
        "| Total:", total,
        "| Unique timestamps:", unique_times,
        "| Duplicate count:", total - unique_times
    )

conn.close()
