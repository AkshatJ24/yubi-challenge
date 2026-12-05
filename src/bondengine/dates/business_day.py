"""Business-day adjustment and shifting rules (ISDA 2006 Definitions §4.12).

Conventions implemented:
- ``UNADJUSTED``: return the input date unchanged.
- ``FOLLOWING``: first business day on or after ``d``.
- ``MODIFIED_FOLLOWING``: ``FOLLOWING``, unless that crosses into a different
  calendar month, in which case ``PRECEDING`` from ``d``.
- ``PRECEDING``: first business day on or before ``d``.
- ``MODIFIED_PRECEDING``: ``PRECEDING``, unless that crosses into a different
  calendar month, in which case ``FOLLOWING`` from ``d``.

All searches are bounded by :data:`MAX_ADJUST_STEPS` (366 calendar days) to
prevent infinite loops on adversarial all-holiday calendars.
"""

from __future__ import annotations

from datetime import date, timedelta

from bondengine.core.enums import BDC
from bondengine.core.errors import CalendarError
from bondengine.dates.calendars import Calendar

MAX_ADJUST_STEPS: int = 366


def _step_to_business_day(d: date, step: int, calendar: Calendar) -> date:
    """Move from ``d`` in increments of ``step`` (+1 or -1) until a business day is found."""
    current = d
    delta = timedelta(days=step)
    for _ in range(MAX_ADJUST_STEPS + 1):
        if calendar.is_business_day(current):
            return current
        current += delta
    raise CalendarError(
        f"No business day found within {MAX_ADJUST_STEPS} days of {d.isoformat()} "
        f"under calendar {calendar.name!r}",
        code="NO_BUSINESS_DAY_FOUND",
    )


def adjust(d: date, bdc: BDC, calendar: Calendar) -> date:
    """Adjust ``d`` according to business-day convention ``bdc`` and ``calendar``."""
    if bdc == BDC.UNADJUSTED:
        return d
    if calendar.is_business_day(d):
        return d

    if bdc == BDC.FOLLOWING:
        return _step_to_business_day(d, 1, calendar)

    if bdc == BDC.PRECEDING:
        return _step_to_business_day(d, -1, calendar)

    if bdc == BDC.MODIFIED_FOLLOWING:
        candidate = _step_to_business_day(d, 1, calendar)
        if candidate.month != d.month or candidate.year != d.year:
            return _step_to_business_day(d, -1, calendar)
        return candidate

    if bdc == BDC.MODIFIED_PRECEDING:
        candidate = _step_to_business_day(d, -1, calendar)
        if candidate.month != d.month or candidate.year != d.year:
            return _step_to_business_day(d, 1, calendar)
        return candidate

    raise CalendarError(f"Unsupported business-day convention: {bdc!r}", code="INVALID_BDC")


def add_business_days(d: date, n: int, calendar: Calendar) -> date:
    """Shift ``d`` by ``n`` business days (positive forward, negative backward).

    When ``n == 0``, returns ``d`` unchanged. Raises :class:`CalendarError` if
    any single step cannot find a business day within :data:`MAX_ADJUST_STEPS` days.
    """
    if isinstance(n, bool) or not isinstance(n, int):
        raise CalendarError(
            f"Business-day offset n must be an integer, got {n!r}",
            code="INVALID_BUSINESS_DAY_OFFSET",
        )
    if n == 0:
        return d

    step = 1 if n > 0 else -1
    delta = timedelta(days=step)
    current = d
    remaining = abs(n)

    while remaining > 0:
        found = False
        for _ in range(MAX_ADJUST_STEPS):
            current += delta
            if calendar.is_business_day(current):
                found = True
                break
        if not found:
            raise CalendarError(
                f"No business day found within {MAX_ADJUST_STEPS} days while shifting "
                f"{d.isoformat()} by {n} business days under calendar {calendar.name!r}",
                code="NO_BUSINESS_DAY_FOUND",
            )
        remaining -= 1

    return current
