"""Deterministic coupon schedule generation (PLAN.md Section 5.4).

Algorithm overview:
- Backward roll from ``maturity_date`` in whole-month steps (``12 // frequency``) for
  ``SHORT_FRONT`` / ``LONG_FRONT`` stubs; forward roll from ``issue_date`` for
  ``SHORT_BACK`` / ``LONG_BACK`` stubs; forward roll from ``first_coupon_date`` when
  explicitly provided (overriding front-stub rules).
- Day-of-month preservation: clamps to month-end on short months and restores to
  ``anchor_day`` on subsequent longer months (no 31 -> 30 -> 30 drift).
- EOM rule: when ``ts.eom`` is ``True`` and the anchor date is a month-end, all rolled
  dates snap to their respective month-ends (Feb 28/29, Apr 30, Aug 31, etc.).
- Accrual dates use unadjusted roll dates by default (``adjust_accrual=False``), while
  payment dates are adjusted via ``bdc`` and ``calendar``.
"""

from __future__ import annotations

import calendar as pycal
from datetime import date

from bondengine.core.enums import Stub
from bondengine.core.errors import InvalidTermSheet
from bondengine.core.models import Period, TermSheet
from bondengine.dates.business_day import adjust
from bondengine.dates.calendars import Calendar
from bondengine.schedule.cashflows import compute_period_amounts


def _last_day_of_month(year: int, month: int) -> int:
    """Return the last calendar day (28..31) of ``(year, month)``."""
    return pycal.monthrange(year, month)[1]


def _is_month_end(d: date) -> bool:
    """Return ``True`` iff ``d`` is the last calendar day of its month."""
    return d.day == _last_day_of_month(d.year, d.month)


def _add_months_clamped(d: date, months: int, anchor_day: int, eom: bool) -> date:
    """Step ``d`` by ``months`` preserving ``anchor_day`` without drift, honoring ``eom``."""
    total_months = (d.year * 12 + (d.month - 1)) + months
    new_year, new_month_0 = divmod(total_months, 12)
    new_month = new_month_0 + 1
    max_day = _last_day_of_month(new_year, new_month)
    day = max_day if eom else min(anchor_day, max_day)
    return date(new_year, new_month, day)


def _roll_dates_backward(
    issue_date: date,
    maturity_date: date,
    step_months: int,
    anchor_day: int,
    use_eom: bool,
) -> tuple[list[date], date]:
    """Roll strictly backward from ``maturity_date`` while dates exceed ``issue_date``.

    Returns ``(ascending_dates_after_issue, first_date_on_or_before_issue)``.
    """
    rolled: list[date] = [maturity_date]
    k = 1
    while True:
        prev = _add_months_clamped(maturity_date, -k * step_months, anchor_day, use_eom)
        if prev <= issue_date:
            rolled.reverse()
            return rolled, prev
        rolled.append(prev)
        k += 1


def _roll_dates_forward(
    start_date: date,
    maturity_date: date,
    step_months: int,
    anchor_day: int,
    use_eom: bool,
) -> tuple[list[date], date]:
    """Roll strictly forward from ``start_date`` while dates precede ``maturity_date``.

    Returns ``(ascending_dates_before_maturity, first_date_on_or_after_maturity)``.
    """
    rolled: list[date] = [start_date]
    k = 1
    while True:
        nxt = _add_months_clamped(start_date, k * step_months, anchor_day, use_eom)
        if nxt >= maturity_date:
            return rolled, nxt
        rolled.append(nxt)
        k += 1


def _apply_first_coupon_rule(
    ts: TermSheet,
    step_months: int,
) -> tuple[list[date], dict[int, Stub]]:
    """Build unadjusted roll dates when ``first_coupon_date`` is explicitly specified."""
    assert ts.first_coupon_date is not None
    fcd = ts.first_coupon_date
    anchor_day = fcd.day
    use_eom = ts.eom and _is_month_end(fcd)

    stub_flags: dict[int, Stub] = {}
    expected_prev = _add_months_clamped(fcd, -step_months, anchor_day, use_eom)
    if expected_prev != ts.issue_date:
        stub_flags[0] = Stub.LONG_FRONT if ts.issue_date < expected_prev else Stub.SHORT_FRONT

    if fcd == ts.maturity_date:
        return [ts.issue_date, ts.maturity_date], stub_flags

    forward_dates, nxt = _roll_dates_forward(
        fcd, ts.maturity_date, step_months, anchor_day, use_eom
    )
    if nxt == ts.maturity_date:
        return [ts.issue_date, *forward_dates, ts.maturity_date], stub_flags

    if ts.stub == Stub.SHORT_BACK:
        dates = [ts.issue_date, *forward_dates, ts.maturity_date]
        stub_flags[len(dates) - 2] = Stub.SHORT_BACK
        return dates, stub_flags

    if ts.stub == Stub.LONG_BACK:
        if len(forward_dates) < 2:
            raise InvalidTermSheet(
                "Cannot apply LONG_BACK stub when rolling from first_coupon_date "
                "yields fewer than two periods before maturity",
                code="INVALID_STUB_COMBINATION",
            )
        dates = [ts.issue_date, *forward_dates[:-1], ts.maturity_date]
        stub_flags[len(dates) - 2] = Stub.LONG_BACK
        return dates, stub_flags

    raise InvalidTermSheet(
        f"Rolling forward from first_coupon_date ({fcd.isoformat()}) misses maturity "
        f"({ts.maturity_date.isoformat()}); specify SHORT_BACK or LONG_BACK stub",
        code="FIRST_COUPON_OFF_GRID",
    )


def _apply_stub_rule(
    ts: TermSheet,
    step_months: int,
) -> tuple[list[date], dict[int, Stub]]:
    """Generate unadjusted schedule boundary dates and map any stub period index to its type."""
    if ts.first_coupon_date is not None:
        return _apply_first_coupon_rule(ts, step_months)

    if ts.stub in (Stub.SHORT_FRONT, Stub.LONG_FRONT):
        anchor_day = ts.maturity_date.day
        use_eom = ts.eom and _is_month_end(ts.maturity_date)
        after_issue, prev = _roll_dates_backward(
            ts.issue_date, ts.maturity_date, step_months, anchor_day, use_eom
        )
        if prev == ts.issue_date:
            return [ts.issue_date, *after_issue], {}
        if ts.stub == Stub.LONG_FRONT and len(after_issue) >= 2:
            return [ts.issue_date, *after_issue[1:]], {0: Stub.LONG_FRONT}
        return [ts.issue_date, *after_issue], {0: Stub.SHORT_FRONT}

    # Back-stub family: roll forward from issue_date
    anchor_day = ts.issue_date.day
    use_eom = ts.eom and _is_month_end(ts.issue_date)
    before_mat, nxt = _roll_dates_forward(
        ts.issue_date, ts.maturity_date, step_months, anchor_day, use_eom
    )
    if nxt == ts.maturity_date:
        return [*before_mat, ts.maturity_date], {}
    if ts.stub == Stub.LONG_BACK and len(before_mat) >= 2:
        dates = [*before_mat[:-1], ts.maturity_date]
        return dates, {len(dates) - 2: Stub.LONG_BACK}
    dates = [*before_mat, ts.maturity_date]
    return dates, {len(dates) - 2: Stub.SHORT_BACK}


def _attach_accrual_and_payment_dates(
    ts: TermSheet,
    unadjusted_dates: list[date],
    stub_flags: dict[int, Stub],
    calendar: Calendar,
) -> list[Period]:
    """Attach adjusted payment dates and accrual boundaries, validating schedule invariants."""
    periods: list[Period] = []
    for idx in range(len(unadjusted_dates) - 1):
        u_start = unadjusted_dates[idx]
        u_end = unadjusted_dates[idx + 1]
        pay_date = adjust(u_end, ts.bdc, calendar)

        if ts.adjust_accrual:
            a_start = adjust(u_start, ts.bdc, calendar)
            a_end = pay_date
        else:
            a_start = u_start
            a_end = u_end

        if a_end <= a_start:
            raise InvalidTermSheet(
                f"Period {idx} has non-positive accrual length: "
                f"{a_start.isoformat()} -> {a_end.isoformat()}",
                code="COLLAPSED_ACCRUAL_PERIOD",
            )
        if periods and pay_date <= periods[-1].pay_date:
            raise InvalidTermSheet(
                f"Business-day adjustment collapsed payment dates: "
                f"{periods[-1].pay_date.isoformat()} -> {pay_date.isoformat()}",
                code="COLLAPSED_PAYMENT_DATES",
            )
        if periods and a_start != periods[-1].accrual_end:
            raise InvalidTermSheet(
                f"Non-contiguous accrual boundary between period {idx - 1} and {idx}: "
                f"{periods[-1].accrual_end.isoformat()} != {a_start.isoformat()}",
                code="NON_CONTIGUOUS_SCHEDULE",
            )

        stub_type = stub_flags.get(idx)
        periods.append(
            Period(
                accrual_start=a_start,
                accrual_end=a_end,
                pay_date=pay_date,
                unadjusted_start=u_start,
                unadjusted_end=u_end,
                is_stub=stub_type is not None,
                stub_type=stub_type,
            )
        )

    adjusted_maturity = adjust(ts.maturity_date, ts.bdc, calendar)
    if periods[-1].pay_date < adjusted_maturity:
        raise InvalidTermSheet(
            f"Final payment date {periods[-1].pay_date.isoformat()} precedes "
            f"adjusted maturity {adjusted_maturity.isoformat()}",
            code="INVALID_MATURITY_PAYMENT",
        )
    return periods


def build_schedule(ts: TermSheet, calendar: Calendar) -> tuple[Period, ...]:
    """Generate the complete, amount-populated cash-flow schedule for ``ts``."""
    if ts.frequency == 0:
        unadjusted_dates = [ts.issue_date, ts.maturity_date]
        stub_flags: dict[int, Stub] = {}
    else:
        step_months = 12 // ts.frequency
        unadjusted_dates, stub_flags = _apply_stub_rule(ts, step_months)

    raw_periods = _attach_accrual_and_payment_dates(ts, unadjusted_dates, stub_flags, calendar)
    return compute_period_amounts(ts, raw_periods)
