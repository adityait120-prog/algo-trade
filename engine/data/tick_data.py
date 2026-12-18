"""MT5 quote snapshots and bounded tick-history batches for research only.

Batches preserve the terminal's order and multiplicity. Overlapping batches may
contain duplicates, and neither an empty response nor a successful call proves
that the broker supplied complete tick history.
"""
from __future__ import annotations

import argparse
import json
import math
import numbers
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from engine.config import EngineEnv
from engine.data.market_data import CandleStore, MT5Provider, SeriesIdentity, _utc

MAX_WINDOW_SECONDS = 300
MAX_SQLITE_INT = 2**63 - 1


@dataclass(frozen=True)
class BrokerTick:
    time_msc: int
    bid: float
    ask: float
    last: float
    volume: int
    flags: int
    volume_real: float


@dataclass(frozen=True)
class QuoteSnapshot:
    source: SeriesIdentity
    tick: BrokerTick
    point: float
    spread_points: float
    observed_at: datetime
    age_seconds_at_observation: float


@dataclass(frozen=True)
class TickBatch:
    source: SeriesIdentity
    start: datetime
    end: datetime
    observed_at: datetime
    ticks: tuple[BrokerTick, ...]


def _field(row, name: str):
    try:
        return row[name]
    except (TypeError, IndexError, KeyError, ValueError):
        try:
            return getattr(row, name)
        except AttributeError as exc:
            raise ValueError(f"MT5 tick is missing {name}") from exc


def _integer(value, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise ValueError(f"Invalid tick {name}")
    result = int(value)
    if not minimum <= result <= MAX_SQLITE_INT:
        raise ValueError(f"Invalid tick {name}")
    return result


def _number(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"Invalid tick {name}")
    result = float(value)
    if not math.isfinite(result) or result < 0:
        raise ValueError(f"Invalid tick {name}")
    return result


def _tick(row) -> BrokerTick:
    seconds = _integer(_field(row, "time"), "time", minimum=1)
    millis = _integer(_field(row, "time_msc"), "time_msc", minimum=1)
    if seconds != millis // 1000:
        raise ValueError("MT5 tick seconds and milliseconds disagree")
    return BrokerTick(
        time_msc=millis,
        bid=_number(_field(row, "bid"), "bid"),
        ask=_number(_field(row, "ask"), "ask"),
        last=_number(_field(row, "last"), "last"),
        volume=_integer(_field(row, "volume"), "volume"),
        flags=_integer(_field(row, "flags"), "flags"),
        volume_real=_number(_field(row, "volume_real"), "volume_real"),
    )


def _boundaries(start: datetime, end: datetime, now: datetime) -> tuple[datetime, datetime]:
    start, end, now = _utc(start), _utc(end), _utc(now)
    if start.microsecond or end.microsecond:
        raise ValueError("Tick batch boundaries must be aligned to whole UTC seconds")
    if start >= end or (end - start).total_seconds() > MAX_WINDOW_SECONDS:
        raise ValueError("Tick window must be positive and no longer than 300 seconds")
    if end > now:
        raise ValueError("Tick window cannot end in the future")
    return start, end


class TickCollector:
    def __init__(self, provider: MT5Provider, store: CandleStore):
        if type(provider) is not MT5Provider:
            raise TypeError("Quotes and ticks require the selected MT5 broker provider")
        self.provider = provider
        self.store = store
        self._init_tables()

    def _init_tables(self) -> None:
        with self.store.conn:
            self.store.conn.execute("""CREATE TABLE IF NOT EXISTS market_tick_batches_v1 (
                id TEXT PRIMARY KEY, series TEXT NOT NULL, start_s INTEGER NOT NULL,
                end_s INTEGER NOT NULL, observed_msc INTEGER NOT NULL, tick_count INTEGER NOT NULL)""")
            self.store.conn.execute("""CREATE TABLE IF NOT EXISTS market_ticks_v1 (
                batch_id TEXT NOT NULL, ordinal INTEGER NOT NULL, time_msc INTEGER NOT NULL,
                bid REAL NOT NULL, ask REAL NOT NULL, last REAL NOT NULL, volume INTEGER NOT NULL,
                flags INTEGER NOT NULL, volume_real REAL NOT NULL,
                PRIMARY KEY (batch_id, ordinal),
                FOREIGN KEY (batch_id) REFERENCES market_tick_batches_v1(id))""")
            self.store.conn.execute("""CREATE TABLE IF NOT EXISTS market_quote_snapshots_v1 (
                id TEXT PRIMARY KEY, series TEXT NOT NULL, observed_msc INTEGER NOT NULL,
                time_msc INTEGER NOT NULL, bid REAL NOT NULL, ask REAL NOT NULL, last REAL NOT NULL,
                volume INTEGER NOT NULL, flags INTEGER NOT NULL, volume_real REAL NOT NULL,
                point REAL NOT NULL, spread_points REAL NOT NULL)""")

    def fetch_ticks(self, start: datetime, end: datetime, *, now: datetime | None = None) -> TickBatch:
        start, end = _boundaries(start, end, now or datetime.now(timezone.utc))
        before = self.provider.identity()
        mt5 = self.provider.mt5
        result = mt5.copy_ticks_range(self.provider.symbol, start, end, mt5.COPY_TICKS_ALL)
        after = self.provider.identity()
        if after != before:
            raise RuntimeError("MT5 account changed during tick collection")
        if result is None:
            raise RuntimeError(f"MT5 tick request failed: {mt5.last_error()}")
        observed_at = _utc(now or datetime.now(timezone.utc))
        start_ms, end_ms = int(start.timestamp()) * 1000, int(end.timestamp()) * 1000
        selected = []
        previous = None
        for item in result:
            tick = _tick(item)
            if tick.time_msc < start_ms or tick.time_msc >= end_ms + 1000:
                raise ValueError("MT5 returned a tick outside the requested range")
            if previous is not None and tick.time_msc < previous:
                raise ValueError("MT5 returned ticks out of timestamp order")
            previous = tick.time_msc
            if tick.time_msc < end_ms:
                selected.append(tick)
        return TickBatch(before, start, end, observed_at, tuple(selected))

    def fetch_quote(self, *, max_age_seconds: float = 10, now: datetime | None = None) -> QuoteSnapshot:
        if (isinstance(max_age_seconds, bool) or not isinstance(max_age_seconds, numbers.Real) or
                not math.isfinite(max_age_seconds) or max_age_seconds <= 0):
            raise ValueError("Quote max age must be a positive finite number")
        before = self.provider.identity()
        mt5 = self.provider.mt5
        raw = mt5.symbol_info_tick(self.provider.symbol)
        info = mt5.symbol_info(self.provider.symbol)
        after = self.provider.identity()
        if after != before:
            raise RuntimeError("MT5 account changed during quote collection")
        if raw is None or info is None:
            raise RuntimeError(f"MT5 quote or symbol specification unavailable: {mt5.last_error()}")
        tick = _tick(raw)
        point = _number(_field(info, "point"), "point")
        if not point or not tick.bid or tick.ask < tick.bid:
            raise ValueError("MT5 quote has invalid bid, ask or point")
        observed = _utc(now or datetime.now(timezone.utc))
        age = observed.timestamp() - tick.time_msc / 1000
        if age < 0 or age > max_age_seconds:
            raise ValueError("MT5 quote is stale or its timestamp is in the future")
        spread = (tick.ask - tick.bid) / point
        if not math.isfinite(spread):
            raise ValueError("MT5 quote spread is invalid")
        return QuoteSnapshot(before, tick, point, spread, observed, age)

    def collect_ticks(self, start: datetime, end: datetime, *, now: datetime | None = None) -> tuple[str, TickBatch]:
        batch = self.fetch_ticks(start, end, now=now)
        batch_id = uuid.uuid4().hex
        rows = [(batch_id, i, t.time_msc, t.bid, t.ask, t.last, t.volume, t.flags, t.volume_real)
                for i, t in enumerate(batch.ticks)]
        with self.store.conn:
            self.store.conn.execute("INSERT INTO market_tick_batches_v1 VALUES (?,?,?,?,?,?)",
                                    (batch_id, batch.source.key, int(batch.start.timestamp()),
                                     int(batch.end.timestamp()), int(batch.observed_at.timestamp() * 1000), len(rows)))
            self.store.conn.executemany("INSERT INTO market_ticks_v1 VALUES (?,?,?,?,?,?,?,?,?)", rows)
        return batch_id, batch

    def collect_quote(self, *, max_age_seconds: float = 10, now: datetime | None = None) -> tuple[str, QuoteSnapshot]:
        quote = self.fetch_quote(max_age_seconds=max_age_seconds, now=now)
        quote_id = uuid.uuid4().hex
        tick = quote.tick
        with self.store.conn:
            self.store.conn.execute("INSERT INTO market_quote_snapshots_v1 VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (quote_id, quote.source.key, int(quote.observed_at.timestamp() * 1000), tick.time_msc,
                 tick.bid, tick.ask, tick.last, tick.volume, tick.flags, tick.volume_real,
                 quote.point, quote.spread_points))
        return quote_id, quote

    def load_quote(self, source: SeriesIdentity, quote_id: str) -> QuoteSnapshot:
        if source.kind != "broker":
            raise ValueError("Only broker quote data is available")
        row = self.store.conn.execute(
            "SELECT observed_msc, time_msc, bid, ask, last, volume, flags, volume_real, point, spread_points "
            "FROM market_quote_snapshots_v1 WHERE id = ? AND series = ?", (quote_id, source.key)
        ).fetchone()
        if row is None:
            raise LookupError("Quote not found for this broker series")
        observed = datetime.fromtimestamp(row[0] / 1000, timezone.utc)
        tick = BrokerTick(*row[1:8])
        return QuoteSnapshot(source, tick, row[8], row[9], observed, (row[0] - row[1]) / 1000)

    def load_tick_batch(self, source: SeriesIdentity, batch_id: str) -> TickBatch:
        if source.kind != "broker":
            raise ValueError("Only broker tick data is available")
        metadata = self.store.conn.execute(
            "SELECT start_s, end_s, observed_msc, tick_count FROM market_tick_batches_v1 WHERE id = ? AND series = ?",
            (batch_id, source.key),
        ).fetchone()
        if metadata is None:
            raise LookupError("Tick batch not found for this broker series")
        rows = self.store.conn.execute("SELECT time_msc, bid, ask, last, volume, flags, volume_real "
                                       "FROM market_ticks_v1 WHERE batch_id = ? ORDER BY ordinal",
                                       (batch_id,)).fetchall()
        if len(rows) != metadata[3]:
            raise RuntimeError("Stored tick batch is incomplete")
        return TickBatch(source, datetime.fromtimestamp(metadata[0], timezone.utc),
                         datetime.fromtimestamp(metadata[1], timezone.utc),
                         datetime.fromtimestamp(metadata[2] / 1000, timezone.utc),
                         tuple(BrokerTick(*row) for row in rows))

    def load_ticks(self, source: SeriesIdentity, batch_id: str) -> tuple[BrokerTick, ...]:
        return self.load_tick_batch(source, batch_id).ticks


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect MT5 broker quote and bounded tick batches for research")
    parser.add_argument("--symbol", required=True, help="Exact MT5 broker symbol")
    parser.add_argument("--window-seconds", type=int, default=60)
    parser.add_argument("--interval", type=int, default=0, help="Repeat every N seconds; 0 collects once")
    parser.add_argument("--quote-max-age", type=float, default=10)
    args = parser.parse_args()
    if (not 1 <= args.window_seconds <= MAX_WINDOW_SECONDS or args.interval < 0 or
            not math.isfinite(args.quote_max_age) or args.quote_max_age <= 0):
        parser.error("Window must be 1–300 seconds; interval non-negative and quote age positive")
    env = EngineEnv()
    provider = MT5Provider(args.symbol, env)
    store = CandleStore(env.data_dir / "market_data.sqlite3")
    try:
        provider.connect()
        collector = TickCollector(provider, store)
        previous_end = None
        while True:
            end = datetime.now(timezone.utc).replace(microsecond=0)
            start = end - timedelta(seconds=args.window_seconds)
            if previous_end is not None and end <= previous_end:
                raise RuntimeError("Tick collection clock did not advance")
            batch_id, batch = collector.collect_ticks(start, end)
            gap = None if previous_end is None else max(0, (start - previous_end).total_seconds())
            print(json.dumps({"type": "ticks", "feed": "broker", "symbol": batch.source.symbol,
                              "batch_id": batch_id, "start_utc": start.isoformat(), "end_utc_exclusive": end.isoformat(),
                              "tick_count": len(batch.ticks), "unrequested_gap_since_previous_window_seconds": gap,
                              "history_completeness": "unverified"}), flush=True)
            previous_end = end
            quote_id, quote = collector.collect_quote(max_age_seconds=args.quote_max_age)
            print(json.dumps({"type": "quote", "feed": "broker", "symbol": quote.source.symbol,
                              "quote_id": quote_id, "time_utc": datetime.fromtimestamp(quote.tick.time_msc / 1000, timezone.utc).isoformat(),
                              "bid": quote.tick.bid, "ask": quote.tick.ask, "spread_points": quote.spread_points,
                              "age_seconds_at_observation": quote.age_seconds_at_observation}), flush=True)
            if not args.interval:
                break
            time.sleep(args.interval)
    finally:
        provider.close()
        store.close()


if __name__ == "__main__":
    main()
