"""Persistent local kill-switch state; order execution must enforce it separately.

Use a durable local volume shared by the single execution process and its operator.
Reset is an internal operation, not an authenticated API; any future endpoint must
perform server-side authorization and record operator identity before calling it.
"""

from __future__ import annotations

import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path


@dataclass(frozen=True)
class KillSwitchState:
    engaged: bool
    reason: str
    updated_at: str | None = None


class KillSwitchError(RuntimeError):
    pass


class KillSwitch:
    def __init__(self, path: Path):
        self.path = Path(path).absolute()

    def initialize(self) -> None:
        """Create missing state in the engaged position; never reset existing state."""
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with closing(sqlite3.connect(self.path, timeout=0.2)) as conn, conn:
                conn.execute("PRAGMA synchronous=FULL")
                conn.execute("CREATE TABLE IF NOT EXISTS kill_switch ("
                             "id INTEGER PRIMARY KEY CHECK (id = 1), "
                             "engaged INTEGER NOT NULL CHECK (engaged IN (0, 1)), "
                             "reason TEXT NOT NULL, updated_at TEXT NOT NULL)")
                conn.execute("INSERT OR IGNORE INTO kill_switch VALUES (1, 1, ?, ?)",
                             ("initial safety halt", datetime.now(timezone.utc).isoformat()))
        except (OSError, sqlite3.Error) as exc:
            raise KillSwitchError("could not initialize kill-switch storage") from exc

    def status(self) -> KillSwitchState:
        """Unavailable, missing or malformed storage is treated as engaged."""
        try:
            with closing(sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True, timeout=0.2)) as conn:
                row = conn.execute("SELECT engaged, reason, updated_at FROM kill_switch WHERE id = 1").fetchone()
            if (row is None or type(row[0]) is not int or row[0] not in (0, 1)
                    or not isinstance(row[1], str) or not row[1] or not isinstance(row[2], str)):
                return KillSwitchState(True, "kill-switch state unavailable or invalid")
            return KillSwitchState(bool(row[0]), row[1], row[2])
        except (OSError, ValueError, sqlite3.Error):
            return KillSwitchState(True, "kill-switch state unavailable or invalid")

    def engage(self, reason: str) -> None:
        self._set(True, reason)

    def reset(self, reason: str) -> None:
        self._set(False, reason)

    def _set(self, engaged: bool, reason: str) -> None:
        if not isinstance(reason, str) or not reason.strip() or len(reason) > 256:
            raise ValueError("a nonempty reason of at most 256 characters is required")
        try:
            with closing(sqlite3.connect(self.path.as_uri() + "?mode=rw", uri=True, timeout=0.2)) as conn, conn:
                conn.execute("PRAGMA synchronous=FULL")
                cur = conn.execute("UPDATE kill_switch SET engaged = ?, reason = ?, updated_at = ? WHERE id = 1",
                                   (int(engaged), reason.strip(), datetime.now(timezone.utc).isoformat()))
                if cur.rowcount != 1:
                    raise KillSwitchError("kill-switch state is missing")
        except (OSError, ValueError, sqlite3.Error) as exc:
            raise KillSwitchError("could not update kill-switch state") from exc
