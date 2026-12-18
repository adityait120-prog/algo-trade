import sqlite3
from pathlib import Path

for path in sorted(Path("data").glob("*.sqlite3")):
    print("\nDATABASE:", path.name)

    con = sqlite3.connect(
        f"file:{path.resolve()}?mode=ro",
        uri=True
    )

    rows = con.execute("""
        SELECT timeframe, series, COUNT(*),
               MIN(time), MAX(time)
        FROM market_candles_v1
        GROUP BY timeframe, series
        ORDER BY timeframe
    """).fetchall()

    for timeframe, series, count, first, last in rows:
        print(
            "TIMEFRAME:", timeframe,
            "ROWS:", count,
            "FIRST:", first,
            "LAST:", last,
            "SERIES:", series
        )

    con.close()