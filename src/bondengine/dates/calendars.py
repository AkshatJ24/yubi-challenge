"""Holiday calendars loaded from structured data (never hardcoded market logic).

Calendar representation (PLAN.md Section 5.2):
- ``weekend``: frozenset of ISO weekday integers (0=Monday .. 6=Sunday), default ``{5, 6}``.
- ``holidays``: frozenset of ``datetime.date`` objects loaded from JSON/dict input.
- Multiple calendars combine via :class:`JointCalendar` (union of weekends and holidays).
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from bondengine.core.errors import CalendarError

_ALLOWED_DICT_KEYS: frozenset[str] = frozenset({"_comment", "name", "weekend", "holidays"})
_DEFAULT_WEEKEND: frozenset[int] = frozenset({5, 6})


def _parse_iso_date(raw: object) -> date:
    """Strictly parse a ``YYYY-MM-DD`` ISO date string into ``datetime.date``."""
    if not isinstance(raw, str) or len(raw) != 10 or raw[4] != "-" or raw[7] != "-":
        raise CalendarError(
            f"Holiday entry must be an ISO YYYY-MM-DD string, got {raw!r}",
            code="CALENDAR_INVALID_DATE",
        )
    try:
        return date.fromisoformat(raw)
    except ValueError as exc:
        raise CalendarError(
            f"Invalid calendar holiday date {raw!r}: {exc}",
            code="CALENDAR_INVALID_DATE",
        ) from exc


def _parse_weekend(raw: object) -> frozenset[int]:
    """Validate and convert a weekend specification into a frozenset of weekday ints."""
    if not isinstance(raw, list | tuple | set | frozenset):
        raise CalendarError(
            f"weekend must be a sequence of weekday integers (0..6), got {type(raw).__name__}",
            code="CALENDAR_INVALID_WEEKEND",
        )
    days: set[int] = set()
    for item in raw:
        if isinstance(item, bool) or not isinstance(item, int) or not (0 <= item <= 6):
            raise CalendarError(
                f"Weekend entry must be an integer in 0..6, got {item!r}",
                code="CALENDAR_INVALID_WEEKEND",
            )
        days.add(item)
    return frozenset(days)


@dataclass(frozen=True)
class Calendar:
    """Immutable business-day calendar backed by weekend weekdays and holiday dates."""

    name: str
    weekend: frozenset[int] = _DEFAULT_WEEKEND
    holidays: frozenset[date] = frozenset()

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise CalendarError(
                "Calendar name must be a non-empty string",
                code="CALENDAR_INVALID_NAME",
            )
        for wd in self.weekend:
            if isinstance(wd, bool) or not isinstance(wd, int) or not (0 <= wd <= 6):
                raise CalendarError(
                    f"Weekend weekday must be an integer in 0..6, got {wd!r}",
                    code="CALENDAR_INVALID_WEEKEND",
                )
        for hol in self.holidays:
            if not isinstance(hol, date):
                raise CalendarError(
                    f"Holiday must be a datetime.date, got {type(hol).__name__}",
                    code="CALENDAR_INVALID_DATE",
                )

    def is_business_day(self, d: date) -> bool:
        """Return ``True`` iff ``d`` is neither a weekend day nor a holiday."""
        return d.weekday() not in self.weekend and d not in self.holidays

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> Calendar:
        """Construct a :class:`Calendar` from a validated dictionary.

        Duplicate holiday dates are deduplicated deterministically; malformed
        dates, invalid weekday numbers, or unexpected keys raise :class:`CalendarError`.
        """
        if not isinstance(data, Mapping):
            raise CalendarError(
                f"Calendar data must be a mapping, got {type(data).__name__}",
                code="CALENDAR_INVALID_SCHEMA",
            )
        extra_keys = set(data.keys()) - _ALLOWED_DICT_KEYS
        if extra_keys:
            raise CalendarError(
                f"Unexpected keys in calendar definition: {sorted(extra_keys)}",
                code="CALENDAR_INVALID_SCHEMA",
            )
        raw_name = data.get("name")
        if not isinstance(raw_name, str) or not raw_name.strip():
            raise CalendarError(
                "Calendar definition requires a non-empty string 'name'",
                code="CALENDAR_INVALID_NAME",
            )
        raw_weekend = data.get("weekend")
        weekend = _DEFAULT_WEEKEND if raw_weekend is None else _parse_weekend(raw_weekend)

        raw_holidays = data.get("holidays", [])
        if not isinstance(raw_holidays, list | tuple):
            raise CalendarError(
                f"'holidays' must be a list of ISO date strings, got {type(raw_holidays).__name__}",
                code="CALENDAR_INVALID_SCHEMA",
            )
        parsed_holidays = frozenset(_parse_iso_date(entry) for entry in raw_holidays)
        return cls(name=raw_name.strip(), weekend=weekend, holidays=parsed_holidays)

    @classmethod
    def from_json_file(cls, path: str | Path) -> Calendar:
        """Load a :class:`Calendar` from a UTF-8 JSON file."""
        file_path = Path(path)
        try:
            text = file_path.read_text(encoding="utf-8")
        except OSError as exc:
            raise CalendarError(
                f"Failed to read calendar file {file_path}: {exc}",
                code="CALENDAR_IO_ERROR",
            ) from exc
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            raise CalendarError(
                f"Invalid JSON in calendar file {file_path}: {exc}",
                code="CALENDAR_INVALID_JSON",
            ) from exc
        if not isinstance(payload, Mapping):
            raise CalendarError(
                f"Calendar JSON root in {file_path} must be an object",
                code="CALENDAR_INVALID_SCHEMA",
            )
        return cls.from_dict(payload)

    @classmethod
    def from_json(cls, source: str | Path | Mapping[str, object]) -> Calendar:
        """Load a :class:`Calendar` from either a file path or a dictionary."""
        if isinstance(source, Mapping):
            return cls.from_dict(source)
        return cls.from_json_file(source)


class JointCalendar(Calendar):
    """Calendar formed by the union of weekends and holidays of one or more calendars."""

    def __init__(self, *calendars: Calendar) -> None:
        if not calendars:
            raise CalendarError(
                "JointCalendar requires at least one Calendar",
                code="CALENDAR_EMPTY_JOINT",
            )
        for cal in calendars:
            if not isinstance(cal, Calendar):
                raise CalendarError(
                    f"JointCalendar arguments must be Calendar instances, got {type(cal).__name__}",
                    code="CALENDAR_INVALID_SCHEMA",
                )
        combined_name = "+".join(sorted(c.name for c in calendars))
        combined_weekend = frozenset().union(*(c.weekend for c in calendars))
        combined_holidays = frozenset().union(*(c.holidays for c in calendars))
        super().__init__(
            name=combined_name,
            weekend=combined_weekend,
            holidays=combined_holidays,
        )


WEEKENDS_ONLY: Calendar = Calendar(
    name="WEEKENDS_ONLY",
    weekend=_DEFAULT_WEEKEND,
    holidays=frozenset(),
)
