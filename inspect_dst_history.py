import sqlite3
from datetime import datetime, timezone

db = "data/market_data_history.sqlite3"
con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)

rows = con.execute("""
    SELECT time
    FROM market_candles_v1
    WHERE timeframe = 'M1'
    ORDER BY time
""").fetchall()

print("Gaps around DST transition:")

for a, b in zip(rows, rows[1:]):
    if 1792800000 <= a[0] <= 1793400000 and b[0] - a[0] > 60:
        print(
            datetime.fromtimestamp(a[0], timezone.utc).isoformat(),
            "->",
            datetime.fromtimestamp(b[0], timezone.utc).isoformat(),
            "Minutes:",
            (b[0] - a[0]) // 60
        )

con.close()