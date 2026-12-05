"""Cash-flow amount computation, settlement period lookup, and ex-coupon filtering.

Conventions implemented (PLAN.md Sections 5.4 & 5.5):
- Coupon amounts:
  - ``ACT_ACT_ICMA`` (ICMA Rule 251): regular periods earn ``N * rate / freq`` exactly;
    short and long stubs are split into quasi-coupon notional periods stepping away from
    the regular grid (each full notional period adds ``1 / freq`` and the partial tail
    adds ``actual_days / (freq * notional_period_days)``).
  - All other day-count conventions: ``N * rate * year_fraction(accrual_start, accrual_end)``.
- Step-up coupons: a period uses the rate of the last ``coupon_schedule`` entry with
  ``effective_from <= accrual_start``, falling back to ``ts.coupon_rate`` if none precedes it.
  No mid-period rate splits occur.
- Amortization: each amortization date must match an unadjusted ``accrual_end`` in the
  schedule (raises :class:`InvalidTermSheet` with code ``AMORT_DATE_UNALIGNED`` otherwise).
  Amortization steps pay par; remaining par principal is paid at maturity so
  ``sum(principal_paid) == face`` (I-07). Any non-par ``redemption`` applies only at maturity
  via ``redemption_premium = principal_final * (redemption - 100) / 100``.
- Settlement & ex-coupon rules:
  - Period 1 is the first period with ``pay_date > settlement``.
  - On a regular unadjusted schedule where ``pay_date_k == accrual_end_k``,
    ``settlement == accrual_end_k`` means the seller received period ``k``'s payment, so
    period ``k + 1`` is current with zero accrued interest (E-03).
  - In the adjusted-payment gap ``accrual_end_k < settlement < pay_date_k``, period ``k``'s
    payment has not yet occurred, so period ``k`` remains current (clamped accrual ``a = 1``).
  - Ex-coupon window: calendar days before adjusted ``pay_date_1`` inclusive, i.e.,
    ``record_date_days > 0`` and ``0 < (pay_date_1 - settlement).days <= record_date_days``.
"""

from __future__ import annotations

import calendar as pycal
from collections.abc import Sequence
from datetime import date
from decimal import Decimal

from bondengine.core.decimal_ctx import engine_context
from bondengine.core.enums import DayCount, Stub
from bondengine.core.errors import (
    InvalidTermSheet,
    SettlementOnOrAfterMaturity,
    SettlementOutOfRange,
)
from bondengine.core.models import CashFlow, Period, TermSheet
from bondengine.dates.calendars import Calendar
from bondengine.dates.daycount import year_fraction

_ZERO = Decimal(0)
_ONE = Decimal(1)
_HUNDRED = Decimal(100)


def _last_day_of_month(year: int, month: int) -> int:
    """Return the last calendar day (28..31) of ``(year, month)``."""
    return pycal.monthrange(year, month)[1]


def _is_month_end(d: date) -> bool:
    """Return ``True`` iff ``d`` is the last calendar day of its month."""
    return d.day == _last_day_of_month(d.year, d.month)


def _step_months_clamped(d: date, months: int, anchor_day: int, use_eom: bool) -> date:
    """Add ``months`` (positive or negative) to ``d``, clamping without day-of-month drift."""
    total_months = (d.year * 12 + (d.month - 1)) + months
    new_year, new_month_0 = divmod(total_months, 12)
    new_month = new_month_0 + 1
    max_day = _last_day_of_month(new_year, new_month)
    day = max_day if use_eom else min(anchor_day, max_day)
    return date(new_year, new_month, day)


def _icma_notional_periods(
    ts: TermSheet,
    u_start: date,
    u_end: date,
    is_back: bool,
) -> list[tuple[date, date]]:
    """Return ordered ICMA Rule 251 notional quasi-coupon periods covering ``[u_start, u_end]``.

    Front stubs step backward from ``u_end`` on the regular grid anchor
    (``first_coupon_date`` or ``maturity_date``); back stubs step forward from
    ``u_start`` on the regular grid anchor (``first_coupon_date`` or ``issue_date``).
    """
    step_months = 12 // ts.frequency
    intervals: list[tuple[date, date]] = []
    k = 0

    if is_back:
        grid_anchor = ts.first_coupon_date if ts.first_coupon_date is not None else ts.issue_date
        anchor_day = grid_anchor.day
        use_eom = ts.eom and _is_month_end(grid_anchor)
        q_curr = u_start
        while q_curr < u_end:
            k += 1
            q_next = _step_months_clamped(u_start, k * step_months, anchor_day, use_eom)
            intervals.append((q_curr, q_next))
            q_curr = q_next
        return intervals

    grid_anchor = ts.first_coupon_date if ts.first_coupon_date is not None else ts.maturity_date
    anchor_day = grid_anchor.day
    use_eom = ts.eom and _is_month_end(grid_anchor)
    q_curr = u_end
    while q_curr > u_start:
        k += 1
        q_prev = _step_months_clamped(u_end, -k * step_months, anchor_day, use_eom)
        intervals.append((q_prev, q_curr))
        q_curr = q_prev
    return intervals


def icma_year_fraction_in_period(
    ts: TermSheet,
    period: Period,
    d1: date,
    d2: date,
) -> Decimal:
    """Compute ICMA Rule 251 year fraction for ``[d1, d2]`` inside ``period``.

    Convention source: ICMA Rule 251 (quasi-coupon notional period decomposition).
    Uses unadjusted period boundaries (falling back to ``accrual_start`` /
    ``accrual_end`` when ``None``) so ``adjust_accrual=True`` never shifts the
    regular quasi-coupon grid. Satisfies:
    - ``icma_year_fraction_in_period(ts, p, u_start, u_end) == _icma_period_year_fraction(ts, p)``
    - Additivity: ``Y(a, b) + Y(b, c) == Y(a, c)`` for ``u_start <= a <= b <= c <= u_end``.
    """
    freq = ts.frequency
    if isinstance(freq, bool) or freq <= 0:
        raise InvalidTermSheet(
            f"ACT_ACT_ICMA requires frequency > 0, got {freq!r}",
            code="ICMA_REQUIRES_FREQUENCY",
        )
    if d2 < d1:
        raise InvalidTermSheet(
            f"End date {d2.isoformat()} precedes start date {d1.isoformat()}",
            code="REVERSED_DATE_RANGE",
        )

    u_start = (
        period.unadjusted_start if period.unadjusted_start is not None else period.accrual_start
    )
    u_end = period.unadjusted_end if period.unadjusted_end is not None else period.accrual_end
    if u_end <= u_start:
        raise InvalidTermSheet(
            f"Invalid period bounds: {u_start.isoformat()} -> {u_end.isoformat()}",
            code="INVALID_ACCRUAL_PERIOD",
        )
    if d1 < u_start or d2 > u_end:
        raise InvalidTermSheet(
            f"Sub-interval [{d1.isoformat()}, {d2.isoformat()}] falls outside period "
            f"[{u_start.isoformat()}, {u_end.isoformat()}]",
            code="ACCRUAL_DATE_OUT_OF_PERIOD",
        )
    if d1 == d2:
        return _ZERO

    with engine_context():
        freq_dec = Decimal(freq)
        if not period.is_stub:
            if d1 == u_start and d2 == u_end:
                return _ONE / freq_dec
            return Decimal((d2 - d1).days) / (freq_dec * Decimal((u_end - u_start).days))

        is_back = period.stub_type in (Stub.SHORT_BACK, Stub.LONG_BACK)
        total = _ZERO
        for q_lo, q_hi in _icma_notional_periods(ts, u_start, u_end, is_back):
            lo = d1 if d1 > q_lo else q_lo
            hi = d2 if d2 < q_hi else q_hi
            if hi > lo:
                if lo == q_lo and hi == q_hi:
                    total += _ONE / freq_dec
                else:
                    num = Decimal((hi - lo).days)
                    den = freq_dec * Decimal((q_hi - q_lo).days)
                    total += num / den
        return total


def _icma_period_year_fraction(
    ts: TermSheet,
    period: Period,
) -> Decimal:
    """Compute ICMA Rule 251 year fraction for a regular or stub coupon period."""
    u_start = (
        period.unadjusted_start if period.unadjusted_start is not None else period.accrual_start
    )
    u_end = period.unadjusted_end if period.unadjusted_end is not None else period.accrual_end
    return icma_year_fraction_in_period(ts, period, u_start, u_end)

def _coupon_rate_for_period(ts: TermSheet, accrual_start: date) -> Decimal:
    """Return the applicable annual coupon rate for a period starting at ``accrual_start``."""
    rate = ts.coupon_rate
    for step in ts.coupon_schedule:
        if step.effective_from <= accrual_start:
            rate = step.rate
        else:
            break
    return rate


def _build_amortization_map(
    ts: TermSheet,
    periods: Sequence[Period],
) -> dict[date, Decimal]:
    """Validate amortization alignment against unadjusted ``accrual_end`` dates."""
    if not ts.amortization:
        return {}
    valid_unadj_ends = {
        p.unadjusted_end if p.unadjusted_end is not None else p.accrual_end
        for p in periods
    }
    amort_map: dict[date, Decimal] = {}
    for step in ts.amortization:
        if step.date not in valid_unadj_ends:
            raise InvalidTermSheet(
                f"Amortization date {step.date.isoformat()} does not match any unadjusted "
                f"accrual_end date in the schedule",
                code="AMORT_DATE_UNALIGNED",
            )
        amort_map[step.date] = step.pct_of_original
    return amort_map


def compute_period_amounts(
    ts: TermSheet,
    periods: Sequence[Period],
) -> tuple[Period, ...]:
    """Populate notional, coupon rate, coupon amount, principal, and redemption premium.

    Enforces I-07 (``sum(principal_paid) == ts.face`` exactly in Decimal) and evaluates
    step-up effective dates against each period's unadjusted start date (PLAN.md D3).
    """
    if not periods:
        raise InvalidTermSheet("Schedule must contain at least one period", code="EMPTY_SCHEDULE")

    amort_map = _build_amortization_map(ts, periods)
    populated: list[Period] = []

    with engine_context():
        notional = ts.face
        n_periods = len(periods)
        for idx, p in enumerate(periods):
            is_last = idx == n_periods - 1
            unadj_start = (
                p.unadjusted_start if p.unadjusted_start is not None else p.accrual_start
            )
            unadj_end = p.unadjusted_end if p.unadjusted_end is not None else p.accrual_end

            if ts.frequency == 0:
                rate = _ZERO
                coupon_amt = _ZERO
            else:
                rate = _coupon_rate_for_period(ts, unadj_start)
                if ts.day_count == DayCount.ACT_ACT_ICMA:
                    yf = _icma_period_year_fraction(ts, p)
                else:
                    yf = year_fraction(
                        ts.day_count,
                        p.accrual_start,
                        p.accrual_end,
                        maturity=ts.maturity_date,
                    )
                coupon_amt = notional * rate * yf

            if is_last:
                principal_paid = notional
                redemption_premium = principal_paid * (ts.redemption - _HUNDRED) / _HUNDRED
            else:
                pct = amort_map.get(unadj_end, _ZERO)
                principal_paid = ts.face * pct / _HUNDRED
                if principal_paid > notional:
                    principal_paid = notional
                redemption_premium = _ZERO

            populated.append(
                p.model_copy(
                    update={
                        "notional_start": notional,
                        "coupon_rate": rate,
                        "coupon_amount": coupon_amt,
                        "principal_paid": principal_paid,
                        "redemption_premium": redemption_premium,
                    }
                )
            )
            notional -= principal_paid

    return tuple(populated)


def current_period(
    periods: Sequence[Period],
    settlement: date,
) -> tuple[int, Period]:
    """Return ``(index, period)`` of the current period for ``settlement``.

    Settlement boundary rules:
    - ``settlement < periods[0].accrual_start`` -> raises :class:`SettlementOutOfRange`.
    - ``settlement >= maturity`` (where maturity is the final period's ``unadjusted_end``
      if present, else ``accrual_end``) -> raises :class:`SettlementOnOrAfterMaturity`.
    - Period 1 is the first period with ``pay_date > settlement``.
      - For standard unadjusted schedules (``pay_date_k == accrual_end_k``), settling
        directly on ``accrual_end_k`` excludes period ``k`` (the seller receives its
        coupon) and selects period ``k + 1`` with zero accrued interest (E-03).
      - When business-day adjustment pushes ``pay_date_k > accrual_end_k`` and
        ``accrual_end_k < settlement < pay_date_k``, period ``k`` has not yet paid,
        so period ``k`` remains current (clamped accrual fraction ``a = 1``).
    """
    if not periods:
        raise InvalidTermSheet("Schedule must contain at least one period", code="EMPTY_SCHEDULE")

    issue_bound = (
        periods[0].unadjusted_start
        if periods[0].unadjusted_start is not None
        else periods[0].accrual_start
    )
    maturity_bound = (
        periods[-1].unadjusted_end
        if periods[-1].unadjusted_end is not None
        else periods[-1].accrual_end
    )

    if settlement < issue_bound:
        raise SettlementOutOfRange(
            f"Settlement date {settlement.isoformat()} precedes issue date "
            f"{issue_bound.isoformat()}",
            code="SETTLEMENT_BEFORE_ISSUE",
        )
    if settlement >= maturity_bound:
        raise SettlementOnOrAfterMaturity(
            f"Settlement date {settlement.isoformat()} is on or after maturity date "
            f"{maturity_bound.isoformat()}",
            code="SETTLEMENT_ON_OR_AFTER_MATURITY",
        )

    for idx, period in enumerate(periods):
        if period.pay_date > settlement:
            return idx, period

    raise SettlementOnOrAfterMaturity(
        f"Settlement date {settlement.isoformat()} is on or after all payment dates",
        code="SETTLEMENT_ON_OR_AFTER_MATURITY",
    )


def is_ex_coupon(
    first_period: Period,
    settlement: date,
    record_date_days: int,
) -> bool:
    """Return ``True`` iff ``settlement`` falls in the inclusive calendar-day ex-coupon window.

    Ex-coupon iff ``record_date_days > 0`` and
    ``0 < (first_period.pay_date - settlement).days <= record_date_days``.
    """
    if record_date_days <= 0:
        return False
    days_to_pay = (first_period.pay_date - settlement).days
    return 0 < days_to_pay <= record_date_days


def cashflows_after(
    periods: Sequence[Period],
    settlement: date,
    record_date_days: int = 0,
    calendar: Calendar | None = None,
) -> tuple[CashFlow, ...]:
    """Return all future :class:`CashFlow` objects payable strictly after ``settlement``.

    If ``settlement`` is within ``record_date_days`` calendar days (inclusive) of the
    first remaining payment date, that first period's coupon is excluded (``coupon = 0``,
    ``is_ex_coupon = True``) while any principal/redemption payment on that date is retained.
    """
    if isinstance(record_date_days, bool) or record_date_days < 0:
        raise InvalidTermSheet(
            f"record_date_days must be a non-negative integer, got {record_date_days!r}",
            code="INVALID_RECORD_DATE_DAYS",
        )

    start_idx, first_period = current_period(periods, settlement)
    ex_first = is_ex_coupon(first_period, settlement, record_date_days)

    flows: list[CashFlow] = []
    with engine_context():
        for offset, period in enumerate(periods[start_idx:]):
            ex_flag = ex_first and offset == 0
            coupon = _ZERO if ex_flag else period.coupon_amount
            principal = period.principal_paid
            premium = period.redemption_premium
            total = coupon + principal + premium
            flows.append(
                CashFlow(
                    pay_date=period.pay_date,
                    accrual_start=period.accrual_start,
                    accrual_end=period.accrual_end,
                    coupon=coupon,
                    principal=principal,
                    redemption_premium=premium,
                    total=total,
                    notional_start=period.notional_start,
                    is_ex_coupon=ex_flag,
                )
            )
    return tuple(flows)
