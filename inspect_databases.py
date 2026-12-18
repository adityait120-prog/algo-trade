import sqlite3
from pathlib import Path

for path in sorted(Path("data").glob("*")):
    if path.suffix not in (".db", ".sqlite", ".sqlite3"):
        continue

    con = sqlite3.connect(
        f"file:{path.resolve()}?mode=ro",
        uri=True
    )

    tables = [
        row[0] for row in con.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        )
    ]

    print("\nDATABASE:", path.name)

    if "market_candles_v1" in tables:
        rows = con.execute("""
            SELECT timeframe,
                   COUNT(*),
                   datetime(MIN(time), 'unixepoch'),
                   datetime(MAX(time), 'unixepoch')
            FROM market_candles_v1
            GROUP BY timeframe
            ORDER BY timeframe
        """).fetchall()

        for row in rows:
            print(row)

    else:
        print("No candle table")

    con.close()