"""Unit and edge-case tests for holiday calendars and business-day adjustments.

Covers:
- I-13 (adjusted payment dates are business days; MODIFIED_FOLLOWING never crosses month)
- I-14 (invalid calendars and all-holiday adversarial calendars raise CalendarError)
- E-08 (holiday on pay date + MODIFIED_FOLLOWING month-crossing)
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest

from bondengine.core.enums import BDC
from bondengine.core.errors import CalendarError
from bondengine.dates.business_day import add_business_days, adjust
from bondengine.dates.calendars import Calendar, JointCalendar


def test_I13_E08_all_bdc_conventions_across_month_end_saturday(
    weekends_only_calendar: Calendar,
) -> None:
    """I-13/E-08: Saturday 2026-01-31 (next Monday is 2026-02-02) across all 5 conventions."""
    sat_month_end = date(2026, 1, 31)
    assert sat_month_end.weekday() == 5

    assert adjust(sat_month_end, BDC.UNADJUSTED, weekends_only_calendar) == date(2026, 1, 31)
    assert adjust(sat_month_end, BDC.FOLLOWING, weekends_only_calendar) == date(2026, 2, 2)

    mf = adjust(sat_month_end, BDC.MODIFIED_FOLLOWING, weekends_only_calendar)
    assert mf == date(2026, 1, 30)
    assert mf.month == sat_month_end.month
    assert weekends_only_calendar.is_business_day(mf)

    prec = adjust(sat_month_end, BDC.PRECEDING, weekends_only_calendar)
    assert prec == date(2026, 1, 30)
    assert weekends_only_calendar.is_business_day(prec)

    mp = adjust(sat_month_end, BDC.MODIFIED_PRECEDING, weekends_only_calendar)
    assert mp == date(2026, 1, 30)
    assert mp.month == sat_month_end.month


def test_I13_modified_preceding_does_not_cross_into_previous_month(
    weekends_only_calendar: Calendar,
) -> None:
    """I-13: Sunday 2026-02-01 rolls forward to Monday 2026-02-02 under MODIFIED_PRECEDING."""
    sun_month_start = date(2026, 2, 1)
    assert sun_month_start.weekday() == 6

    assert adjust(sun_month_start, BDC.PRECEDING, weekends_only_calendar) == date(2026, 1, 30)
    mp = adjust(sun_month_start, BDC.MODIFIED_PRECEDING, weekends_only_calendar)
    assert mp == date(2026, 2, 2)
    assert mp.month == sun_month_start.month
    assert weekends_only_calendar.is_business_day(mp)


def test_E08_holiday_on_month_end_friday_plus_weekend(
    india_sample_calendar_2026: Calendar,
) -> None:
    """E-08: Holiday on Fri 2026-01-30 + Sat 2026-01-31 forces MODIFIED_FOLLOWING back to Thu 29."""
    # Friday Jan 30 is a holiday in india_sample_calendar_2026; Jan 31 is Sat, Feb 1 is Sun
    mf_from_fri = adjust(date(2026, 1, 30), BDC.MODIFIED_FOLLOWING, india_sample_calendar_2026)
    mf_from_sat = adjust(date(2026, 1, 31), BDC.MODIFIED_FOLLOWING, india_sample_calendar_2026)
    assert mf_from_fri == date(2026, 1, 29)
    assert mf_from_sat == date(2026, 1, 29)
    assert india_sample_calendar_2026.is_business_day(mf_from_fri)

    # FOLLOWING still crosses into February
    assert adjust(date(2026, 1, 30), BDC.FOLLOWING, india_sample_calendar_2026) == date(2026, 2, 2)


def test_chain_of_consecutive_holidays_and_add_business_days() -> None:
    """Consecutive holidays are skipped properly in adjust() and add_business_days()."""
    cal = Calendar.from_dict(
        {
            "name": "LONG_BREAK",
            "weekend": [5, 6],
            "holidays": ["2026-03-02", "2026-03-03", "2026-03-04"],  # Mon, Tue, Wed
        }
    )
    assert adjust(date(2026, 3, 2), BDC.FOLLOWING, cal) == date(2026, 3, 5)
    assert adjust(date(2026, 3, 4), BDC.PRECEDING, cal) == date(2026, 2, 27)
    assert add_business_days(date(2026, 2, 27), 1, cal) == date(2026, 3, 5)
    assert add_business_days(date(2026, 3, 5), -1, cal) == date(2026, 2, 27)
    assert add_business_days(date(2026, 3, 2), 0, cal) == date(2026, 3, 2)


def test_all_holiday_calendar_adversarial_raises_I14(all_holiday_calendar: Calendar) -> None:
    """I-14: Adversarial calendar with zero business days terminates cleanly with CalendarError."""
    d = date(2026, 6, 15)
    # UNADJUSTED still returns the date unchanged
    assert adjust(d, BDC.UNADJUSTED, all_holiday_calendar) == d

    for bdc in (BDC.FOLLOWING, BDC.MODIFIED_FOLLOWING, BDC.PRECEDING, BDC.MODIFIED_PRECEDING):
        with pytest.raises(CalendarError) as exc_info:
            adjust(d, bdc, all_holiday_calendar)
        assert exc_info.value.code == "NO_BUSINESS_DAY_FOUND"

    with pytest.raises(CalendarError) as exc_shift:
        add_business_days(d, -5, all_holiday_calendar)
    assert exc_shift.value.code == "NO_BUSINESS_DAY_FOUND"


def test_calendar_json_loading_dedup_joint_and_validation(tmp_path: Path) -> None:
    """Calendar loads JSON files, dedupes duplicate dates, unions via JointCalendar, and validates."""
    cal_file = tmp_path / "hols.json"
    cal_file.write_text(
        json.dumps(
            {
                "name": "TEST_CAL",
                "weekend": [5, 6],
                "holidays": ["2026-01-26", "2026-01-26", "2026-12-25"],
            }
        ),
        encoding="utf-8",
    )
    cal1 = Calendar.from_json_file(cal_file)
    assert len(cal1.holidays) == 2
    assert not cal1.is_business_day(date(2026, 1, 26))

    cal2 = Calendar.from_dict({"name": "OTHER", "holidays": ["2026-07-04", "2026-07-06"]})
    joint = JointCalendar(cal1, cal2)
    assert joint.name == "OTHER+TEST_CAL"
    assert not joint.is_business_day(date(2026, 1, 26))
    assert not joint.is_business_day(date(2026, 7, 6))
    assert joint.is_business_day(date(2026, 7, 7))

    # Malformed date rejected
    with pytest.raises(CalendarError) as exc_date:
        Calendar.from_dict({"name": "BAD", "holidays": ["2026-02-30"]})
    assert exc_date.value.code == "CALENDAR_INVALID_DATE"

    # Extra key rejected
    with pytest.raises(CalendarError) as exc_key:
        Calendar.from_dict({"name": "BAD", "holidays": [], "unknown": 1})
    assert exc_key.value.code == "CALENDAR_INVALID_SCHEMA"

    # Empty JointCalendar rejected
    with pytest.raises(CalendarError) as exc_joint:
        JointCalendar()
    assert exc_joint.value.code == "CALENDAR_EMPTY_JOINT"
