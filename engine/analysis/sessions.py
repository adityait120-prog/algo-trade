"""Trading-session windows.

Rules:
- ``session_mode="fixed_ist"``: every window's ``start``/``end`` is read as Asia/Kolkata
  wall-clock time (India has no DST, so the UTC span never changes).
- ``session_mode="dst_aware"``: each window is read in its own ``timezone`` (for example
  ``Europe/London`` or ``America/New_York``), so the UTC span shifts with daylight saving.
- ``end`` is exclusive. If ``start > end`` the window crosses midnight and belongs to the
  local date on which it **started**; ``trading_days`` is checked against that date.
- ``start == end`` is rejected as ambiguous.
- Windows may overlap; every active window is returned.

Time-zone names need the ``tzdata`` package on Windows.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from ..config import SessionWindow, StrategySettings

_IST = "Asia/Kolkata"


@dataclass(frozen=True)
class ActiveSession:
    name: str
    start_utc: datetime
    end_utc: datetime

    @property
    def key(self) -> str:
        """Stable identifier of one session occurrence (for per-session trade counting)."""
        return f"{self.name}:{self.start_utc.isoformat()}"


def parse_hhmm(value: str) -> time:
    """Parse ``HH:MM`` strictly (00:00 .. 23:59)."""
    if not isinstance(value, str) or len(value) != 5 or value[2] != ":":
        raise ValueError(f"invalid time {value!r}; expected HH:MM")
    hh, mm = value[:2], value[3:]
    if not (hh.isdigit() and mm.isdigit()):
        raise ValueError(f"invalid time {value!r}; expected HH:MM")
    h, m = int(hh), int(mm)
    if not (0 <= h <= 23 and 0 <= m <= 59):
        raise ValueError(f"invalid time {value!r}; hour 00-23 and minute 00-59")
    return time(h, m)


def _zone(name: str) -> ZoneInfo:
    try:
        return ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError, OSError) as exc:
        raise ValueError(f"unknown time zone {name!r} (is the tzdata package installed?)") from exc


def _window_zone(window: SessionWindow, mode: str) -> ZoneInfo:
    return _zone(_IST if mode == "fixed_ist" else window.timezone)


def validate_sessions(settings: StrategySettings) -> None:
    """Raise ``ValueError`` if any session is unusable. Call once at startup."""
    for w in settings.sessions:
        start, end = parse_hhmm(w.start), parse_hhmm(w.end)
        if start == end:
            raise ValueError(f"session {w.name}: start and end are identical")
        _window_zone(w, settings.session_mode)


def _occurrence(window: SessionWindow, mode: str, now_utc: datetime) -> tuple[date, datetime, datetime] | None:
    tz = _window_zone(window, mode)
    start, end = parse_hhmm(window.start), parse_hhmm(window.end)
    if start == end:
        raise ValueError(f"session {window.name}: start and end are identical")
    local = now_utc.astimezone(tz)
    t = local.time()
    crosses = start > end
    if not crosses:
        if not (start <= t < end):
            return None
        start_date = local.date()
    else:
        if t >= start:
            start_date = local.date()
        elif t < end:
            start_date = local.date() - timedelta(days=1)
        else:
            return None
    end_date = start_date + timedelta(days=1) if crosses else start_date
    start_local = datetime.combine(start_date, start, tzinfo=tz)
    end_local = datetime.combine(end_date, end, tzinfo=tz)
    return start_date, start_local.astimezone(timezone.utc), end_local.astimezone(timezone.utc)


def active_sessions(settings: StrategySettings, now: datetime) -> list[ActiveSession]:
    """Enabled sessions that are open at ``now`` on an allowed trading day."""
    if not isinstance(now, datetime) or now.utcoffset() is None:
        raise ValueError("now must be a timezone-aware datetime")
    now_utc = now.astimezone(timezone.utc)
    out: list[ActiveSession] = []
    for w in settings.sessions:
        if not w.enabled:
            continue
        occ = _occurrence(w, settings.session_mode, now_utc)
        if occ is None:
            continue
        start_date, start_utc, end_utc = occ
        if start_date.weekday() not in settings.trading_days:
            continue
        out.append(ActiveSession(w.name, start_utc, end_utc))
    return out
