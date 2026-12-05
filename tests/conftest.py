"""Shared pytest fixtures and Decimal comparison helpers."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest

from bondengine.core.decimal_ctx import D, engine_context
from bondengine.dates.calendars import WEEKENDS_ONLY, Calendar


@pytest.fixture(scope="session")
def weekends_only_calendar() -> Calendar:
    """Standard Saturday/Sunday weekend-only calendar with no holidays."""
    return WEEKENDS_ONLY


@pytest.fixture(scope="session")
def india_sample_calendar_2026() -> Calendar:
    """Sample 2026 holiday calendar (test data only, never embedded in src/)."""
    return Calendar.from_dict(
        {
            "name": "IN_SAMPLE_2026",
            "weekend": [5, 6],
            "holidays": [
                "2026-01-26",  # Republic Day (Mon)
                "2026-01-30",  # Extra test holiday (Fri before Sat Jan 31)
                "2026-03-04",  # Sample spring holiday (Wed)
                "2026-04-03",  # Good Friday (Fri)
                "2026-05-01",  # Maharashtra Day (Fri)
                "2026-08-15",  # Independence Day (Sat)
                "2026-10-02",  # Gandhi Jayanti (Fri)
                "2026-11-09",  # Sample autumn holiday (Mon)
                "2026-12-25",  # Christmas (Fri)
            ],
        }
    )


@pytest.fixture(scope="session")
def all_holiday_calendar() -> Calendar:
    """Adversarial calendar where every weekday is marked as weekend (no business days)."""
    return Calendar(
        name="ALL_CLOSED",
        weekend=frozenset(range(7)),
        holidays=frozenset(),
    )


def assert_dec_equal(actual: Decimal, expected: Decimal | str | int) -> None:
    """Assert exact Decimal equality."""
    assert isinstance(actual, Decimal)
    assert actual == D(expected)


def assert_dec_close(
    actual: Decimal,
    expected: Decimal | str | int,
    tol: Decimal | str = "1e-30",
) -> None:
    """Assert two Decimals agree within ``tol`` inside the engine context."""
    assert isinstance(actual, Decimal)
    with engine_context():
        diff = abs(actual - D(expected))
        assert diff <= D(tol), f"Expected {expected}, got {actual} (|diff|={diff} > {tol})"


def sample_dates_2024_leap() -> tuple[date, date]:
    """Return a leap-year boundary pair spanning Feb 29, 2024."""
    return date(2024, 2, 28), date(2024, 3, 1)
