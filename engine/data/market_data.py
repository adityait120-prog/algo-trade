"""Explicitly selected, research-only market-data collection; never places orders.

MT5 history is limited to what the terminal has downloaded. Timestamps are UTC as
specified by MetaQuotes, not estimated from a potentially stale broker tick.
"""
from __future__ import annotations

import argparse
import json
import math
import sqlite3
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo
from pathlib import Path
from typing import Literal

import httpx
import numpy as np
import pandas as pd

from engine.config import EngineEnv, TF_MINUTES, TIMEFRAMES

COLUMNS = ("open", "high", "low", "close", "tick_volume", "real_volume", "spread")

# XM MT5 server clock (Nicosia): UTC+2 in winter, UTC+3 in summer.
MT5_SERVER_TZ = ZoneInfo("Europe/Nicosia")


def _mt5_request_time(value: datetime) -> datetime:
    """Encode UTC request time as the broker's server-local wall clock."""
    utc_value = _utc(value)
    server_time = utc_value.astimezone(MT5_SERVER_TZ)

    # MT5 API receives this wall-clock value encoded as a UTC datetime.
    return server_time.replace(tzinfo=timezone.utc)


def _mt5_rates_to_utc(values) -> pd.DatetimeIndex:
    """Convert MT5 server-local wall-clock timestamps back to UTC."""
    server_wall_times = pd.DatetimeIndex(
        pd.to_datetime(values, unit="s", utc=True, errors="raise")
    ).tz_localize(None)

    return (
        server_wall_times
        .tz_localize(
            MT5_SERVER_TZ,
            ambiguous="raise",
            nonexistent="raise",
        )
        .tz_convert("UTC")
    )

def _utc(value: datetime) -> datetime:
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("An explicitly timezone-aware datetime is required")
    return value.astimezone(timezone.utc)


def _window(timeframe: str, start: datetime, end: datetime) -> tuple[datetime, datetime]:
    if timeframe not in TIMEFRAMES:
        raise ValueError("Unsupported timeframe")
    start, end = _utc(start), _utc(end)
    if start >= end:
        raise ValueError("Start must be before end")
    return start, end


@dataclass(frozen=True)
class SeriesIdentity:
    kind: Literal["broker", "reference"]
    provider: str
    symbol: str
    server: str = ""
    account: str = ""

    def __post_init__(self) -> None:
        if self.kind == "broker":
            if self.provider != "mt5" or not all((self.symbol, self.server, self.account)):
                raise ValueError("Broker series requires an MT5 server, account and symbol")
        elif self.kind == "reference":
            if self.provider != "yahoo" or self.symbol != "GC=F" or self.server or self.account:
                raise ValueError("Invalid research reference series")
        else:
            raise ValueError("Invalid source kind")

    @property
    def key(self) -> str:
        return json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))


class MT5Provider:
    """An explicitly selected symbol from an already logged-in or configured terminal."""

    def __init__(self, symbol: str, env: EngineEnv | None = None, *, mt5=None):
        if not isinstance(symbol, str) or not symbol.strip() or symbol != symbol.strip():
            raise ValueError("Choose the exact broker symbol")
        self.symbol = symbol
        self.env = env or EngineEnv()
        if mt5 is None:
            try:
                import MetaTrader5 as mt5
            except ImportError as exc:
                raise RuntimeError("MT5 requires the MetaTrader5 package on its Windows terminal host") from exc
        self.mt5 = mt5
        self.connected = False
        self._bound_identity: SeriesIdentity | None = None

    def connect(self) -> SeriesIdentity:
        kwargs = {k: v for k, v in {"login": self.env.mt5_login, "password": self.env.mt5_password,
                                    "server": self.env.mt5_server}.items() if v is not None}
        ok = (self.mt5.initialize(self.env.mt5_path, **kwargs) if self.env.mt5_path
              else self.mt5.initialize(**kwargs))
        if not ok:
            raise RuntimeError(f"MT5 initialization failed: {self.mt5.last_error()}")
        try:
            if self.mt5.symbol_info(self.symbol) is None or not self.mt5.symbol_select(self.symbol, True):
                raise RuntimeError("The exact symbol is unavailable in this terminal")
            self.connected = True
            self._bound_identity = None
            self._bound_identity = self.identity()
            return self._bound_identity
        except Exception:
            self.close()
            raise

    def identity(self) -> SeriesIdentity:
        terminal = self.mt5.terminal_info() if self.connected else None
        account = self.mt5.account_info() if terminal is not None else None
        if (terminal is None or not terminal.connected or account is None or
                not account.server or not account.login):
            raise RuntimeError("MT5 terminal or broker account is unavailable")
        if self.env.mt5_server and account.server != self.env.mt5_server:
            raise RuntimeError("Connected MT5 server does not match configured server")
        if self.env.mt5_login and account.login != self.env.mt5_login:
            raise RuntimeError("Connected MT5 account does not match configured account")
        current = SeriesIdentity("broker", "mt5", self.symbol, str(account.server), str(account.login))
        if self._bound_identity is not None and current != self._bound_identity:
            raise RuntimeError("MT5 account changed; reconnect before collecting data")
        return current

    def fetch(self, timeframe: str, start: datetime, end: datetime) -> tuple[SeriesIdentity, pd.DataFrame]:
        start, end = _window(timeframe, start, end)
        before = self.identity()
        tf = getattr(self.mt5, "TIMEFRAME_" + timeframe)

        chunk_size = timedelta(days=30)
        cursor = start
        frames = []

        while cursor < end:
            chunk_end = min(cursor + chunk_size, end)

            request_start = _mt5_request_time(cursor)
            request_end = _mt5_request_time(chunk_end)

            rates = self.mt5.copy_rates_range(
            self.symbol, tf, request_start, request_end
            )

            if rates is None:
                raise RuntimeError(
                    f"MT5 candle request failed for {timeframe} "
                    f"({cursor.isoformat()} to {chunk_end.isoformat()}): "
                    f"{self.mt5.last_error()}"
                )

            if len(rates) > 0:
                frame = pd.DataFrame(rates)

                if "time" not in frame:
                    raise ValueError("MT5 response has no timestamp")

                frame.index = _mt5_rates_to_utc(frame.pop("time"))
                frames.append(frame)

            if self.identity() != before:
                raise RuntimeError(
                    "MT5 account changed during collection; data discarded"
                )

            cursor = chunk_end

        if not frames:
            raise RuntimeError(
                "MT5 returned no candles; terminal history may be unavailable"
            )

        combined = pd.concat(frames).sort_index()
        combined = combined[~combined.index.duplicated(keep="last")]

        if self.identity() != before:
            raise RuntimeError(
                "MT5 account changed during collection; data discarded"
            )

        return before, combined

    def close(self) -> None:
        self.mt5.shutdown()
        self.connected = False
        self._bound_identity = None


class ReferenceProvider:
    """Opt-in Yahoo GC=F research data; it is not a broker quote or executable price."""

    identity = SeriesIdentity("reference", "yahoo", "GC=F")
    _intervals = {"M1": "1m", "M5": "5m", "M15": "15m", "H1": "60m"}

    def __init__(self, *, client: httpx.Client | None = None):
        self.client = client or httpx.Client(timeout=15, headers={"User-Agent": "xmgold-research/1.0"})

    def fetch(self, timeframe: str, start: datetime, end: datetime) -> tuple[SeriesIdentity, pd.DataFrame]:
        start, end = _window(timeframe, start, end)
        response = self.client.get(
            "https://query1.finance.yahoo.com/v8/finance/chart/GC%3DF",
            params={"interval": self._intervals[timeframe], "period1": int(start.timestamp()),
                    "period2": int(end.timestamp()) + 1, "includePrePost": "true"},
        )
        response.raise_for_status()
        chart = response.json()["chart"]
        if chart.get("error") or not chart.get("result"):
            raise RuntimeError("Reference feed did not return history")
        result = chart["result"][0]
        if result.get("meta", {}).get("symbol") != "GC=F":
            raise RuntimeError("Reference feed returned an unexpected symbol")
        timestamps = result.get("timestamp") or []
        if not timestamps:
            raise RuntimeError("Reference feed returned no candles")
        quote = result["indicators"]["quote"][0]
        frame = pd.DataFrame({name: quote[name] for name in ("open", "high", "low", "close")},
                             index=pd.to_datetime(timestamps, unit="s", utc=True, errors="raise"))
        frame["tick_volume"] = np.nan
        frame["real_volume"] = quote.get("volume", [None] * len(frame))
        frame["spread"] = np.nan
        return self.identity, frame

    def close(self) -> None:
        self.client.close()


@dataclass(frozen=True)
class CollectionReport:
    source: SeriesIdentity
    timeframe: str
    stored_rows: int
    forming_rows_excluded: int
    last_bar_utc: str | None
    gaps: tuple[tuple[str, str, int], ...]
    coverage_starts_after_request: bool
    coverage_ends_before_request: bool
    last_completed_bar_age_seconds: float | None


def validate_candles(frame: pd.DataFrame, source: SeriesIdentity, timeframe: str,
                     start: datetime, end: datetime, now: datetime) -> tuple[pd.DataFrame, CollectionReport]:
    start, end = _window(timeframe, start, end)
    now = _utc(now)
    if not isinstance(frame.index, pd.DatetimeIndex) or frame.index.tz is None or frame.index.hasnans:
        raise ValueError("Candle timestamps must be valid and timezone-aware")
    if not set(COLUMNS).issubset(frame.columns):
        raise ValueError("Candle fields are missing")
    data = frame.loc[:, COLUMNS].copy()
    data.index = data.index.tz_convert("UTC")
    if data.index.has_duplicates:
        raise ValueError("Duplicate candle timestamps")
    if ((data.index < start) | (data.index > end)).any():
        raise ValueError("Candle timestamp outside requested interval")
    if (data.index > now).any():
        raise ValueError("Candle timestamp is in the future")
    data = data.sort_index()
    try:
        data = data.astype(float)
    except (ValueError, TypeError) as exc:
        raise ValueError("Non-numeric candle field") from exc
    prices = data[["open", "high", "low", "close"]]
    if not np.isfinite(prices.to_numpy()).all() or (prices <= 0).any().any():
        raise ValueError("Missing or invalid OHLC values")
    if ((data.high < data[["open", "close", "low"]].max(axis=1)) |
            (data.low > data[["open", "close", "high"]].min(axis=1))).any():
        raise ValueError("Inconsistent OHLC values")
    for col in ("tick_volume", "real_volume", "spread"):
        values = data[col]
        if source.kind == "broker" and values.isna().any():
            raise ValueError(f"Broker {col} is missing")
        if (values.dropna() < 0).any() or not np.isfinite(values.dropna()).all():
            raise ValueError(f"Invalid {col}")
    if source.kind == "reference" and (data.spread.notna().any() or data.tick_volume.notna().any()):
        raise ValueError("Reference data cannot claim broker spreads or tick volumes")
    delta = pd.Timedelta(minutes=TF_MINUTES[timeframe])
    complete = data.index + delta <= pd.Timestamp(now)
    forming = int((~complete).sum())
    data = data.loc[complete]
    gaps = []
    for left, right in zip(data.index[:-1], data.index[1:]):
        if right - left > delta:
            gaps.append((left.isoformat(), right.isoformat(), max(1, math.ceil((right - left) / delta) - 1)))
    last_close = data.index[-1] + delta if len(data) else None
    report = CollectionReport(
        source, timeframe, len(data), forming,
        data.index[-1].isoformat() if len(data) else None,
        tuple(gaps), bool(len(data) and data.index[0] > pd.Timestamp(start) + delta),
        bool(last_close is None or last_close < pd.Timestamp(end) - delta),
        (pd.Timestamp(now) - last_close).total_seconds() if last_close is not None else None,
    )
    return data, report


class CandleStore:
    """A single series is always selected by its complete identity and timeframe."""

    def __init__(self, path: Path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(path)
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("""CREATE TABLE IF NOT EXISTS market_candles_v1 (
            series TEXT NOT NULL, timeframe TEXT NOT NULL, time INTEGER NOT NULL,
            open REAL NOT NULL, high REAL NOT NULL, low REAL NOT NULL, close REAL NOT NULL,
            tick_volume REAL, real_volume REAL, spread REAL,
            PRIMARY KEY (series, timeframe, time))""")
        self.conn.commit()

    def save(self, source: SeriesIdentity, timeframe: str, frame: pd.DataFrame) -> None:
        rows = [(source.key, timeframe, int(ts.timestamp()),
                 *(None if pd.isna(value) else float(value) for value in row))
                for ts, row in zip(frame.index, frame.itertuples(index=False, name=None))]
        with self.conn:
            self.conn.executemany("INSERT OR REPLACE INTO market_candles_v1 VALUES (?,?,?,?,?,?,?,?,?,?)", rows)

    def load(self, source: SeriesIdentity, timeframe: str) -> pd.DataFrame:
        if timeframe not in TIMEFRAMES:
            raise ValueError("Unsupported timeframe")
        frame = pd.read_sql_query("SELECT time, open, high, low, close, tick_volume, real_volume, spread "
                                  "FROM market_candles_v1 WHERE series = ? AND timeframe = ? ORDER BY time",
                                  self.conn, params=(source.key, timeframe))
        frame.index = pd.to_datetime(frame.pop("time"), unit="s", utc=True)
        return frame

    def close(self) -> None:
        self.conn.close()


class Collector:
    def __init__(self, provider: MT5Provider | ReferenceProvider, store: CandleStore):
        if type(provider) not in (MT5Provider, ReferenceProvider):
            raise TypeError("Unsupported provider")
        self.provider = provider
        self.store = store

    def collect(self, timeframe: str, start: datetime, end: datetime, *, now: datetime | None = None) -> CollectionReport:
        now = _utc(now or datetime.now(timezone.utc))
        source, frame = self.provider.fetch(timeframe, start, end)
        if ((type(self.provider) is MT5Provider and source.kind != "broker") or
                (type(self.provider) is ReferenceProvider and source != ReferenceProvider.identity)):
            raise RuntimeError("Provider identity mismatch")
        clean, report = validate_candles(frame, source, timeframe, start, end, now)
        if clean.empty:
            raise RuntimeError("No completed candles available")
        self.store.save(source, timeframe, clean)
        return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect research-only market candles; never submits orders")
    parser.add_argument("--feed", required=True, choices=("mt5", "reference"))
    parser.add_argument("--symbol", help="Exact MT5 broker symbol (required with --feed mt5)")
    parser.add_argument("--days", type=int, default=1)
    parser.add_argument(
    "--database",
    type=Path,
    default=None,
    help="SQLite database path (defaults to the clean market-data database)",
)
    parser.add_argument("--interval", type=int, default=0, help="Repeat every N seconds; 0 collects once")
    args = parser.parse_args()
    if not 1 <= args.days <= 365 or args.interval < 0 or (args.feed == "mt5" and not args.symbol):
        parser.error("Choose an MT5 symbol, 1–365 days and a non-negative interval")
    env = EngineEnv()
    if args.feed == "reference" and env.reference_feed != "yahoo":
        parser.error("The reference feed is disabled; set XMG_REFERENCE_FEED=yahoo to opt in")
    provider = MT5Provider(args.symbol, env) if args.feed == "mt5" else ReferenceProvider()
    database_path = args.database or (env.data_dir / "market_data_clean.sqlite3")
    store = CandleStore(database_path)
    try:
        if isinstance(provider, MT5Provider):
            provider.connect()
        collector = Collector(provider, store)
        while True:
            end = datetime.now(timezone.utc)
            for timeframe in TIMEFRAMES:
                report = collector.collect(timeframe, end - timedelta(days=args.days), end, now=end)
                print(json.dumps({"feed": report.source.kind, "symbol": report.source.symbol,
                                  "timeframe": timeframe, "stored_rows": report.stored_rows,
                                  "last_bar_utc": report.last_bar_utc, "gaps": len(report.gaps),
                                  "coverage_starts_after_request": report.coverage_starts_after_request,
                                  "coverage_ends_before_request": report.coverage_ends_before_request,
                                  "last_completed_bar_age_seconds": report.last_completed_bar_age_seconds}))
            if not args.interval:
                break
            time.sleep(args.interval)
    finally:
        provider.close()
        store.close()


if __name__ == "__main__":
    main()
