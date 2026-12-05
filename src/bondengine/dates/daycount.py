"""Day-count and year-fraction conventions (ISDA 2006 §4.16 and ICMA Rule 251).

Conventions implemented:
- ``ACT_360`` (ISDA 2006 §4.16(e)): ``(d2 - d1) / 360``.
- ``ACT_365F`` (ISDA 2006 §4.16(d)): ``(d2 - d1) / 365``.
- ``ACT_ACT_ISDA`` (ISDA 2006 §4.16(b)): sum over calendar years of
  ``days_in_year_segment / (366 if leap else 365)``.
- ``ACT_ACT_ICMA`` (ICMA Rule 251 / ISDA 2006 §4.16(c)):
  ``(d2 - d1) / (freq * (ref_end - ref_start))``; equals ``1 / freq`` exactly
  over a full regular reference period.
- ``THIRTY_360_US`` (30U/360 US with end-of-February EOM rules, SIA/NASD):
  1. If ``d1`` is last day of Feb and ``d2`` is last day of Feb -> ``D2 = 30``.
  2. If ``d1`` is last day of Feb -> ``D1 = 30``.
  3. If ``D2 == 31`` and ``D1 in (30, 31)`` -> ``D2 = 30``.
  4. If ``D1 == 31`` -> ``D1 = 30``.
- ``THIRTY_E_360`` (Eurobond Basis, ISDA 2006 §4.16(g)):
  1. If ``D1 == 31`` -> ``D1 = 30``.
  2. If ``D2 == 31`` -> ``D2 = 30``.
- ``THIRTY_E_360_ISDA`` (ISDA 2006 §4.16(h)):
  1. If ``d1`` is last day of Feb or ``D1 == 31`` -> ``D1 = 30``.
  2. If (``d2`` is last day of Feb and ``d2 != maturity``) or ``D2 == 31`` -> ``D2 = 30``.
"""

from __future__ import annotations

from datetime import date
from decimal import Decimal

from bondengine.core.decimal_ctx import engine_context
from bondengine.core.enums import DayCount
from bondengine.core.errors import InvalidTermSheet

_ZERO = Decimal(0)
_ONE = Decimal(1)
_D360 = Decimal(360)
_D365 = Decimal(365)
_D366 = Decimal(366)


def _is_leap_year(year: int) -> bool:
    """Return ``True`` iff ``year`` is a Gregorian leap year."""
    return (year % 4 == 0 and year % 100 != 0) or (year % 400 == 0)


def _is_last_day_of_feb(d: date) -> bool:
    """Return ``True`` iff ``d`` is Feb 29 (leap year) or Feb 28 (non-leap year)."""
    if d.month != 2:
        return False
    return d.day == (29 if _is_leap_year(d.year) else 28)


def _validate_date_order(d1: date, d2: date) -> None:
    """Raise :class:`InvalidTermSheet` if ``d2 < d1``."""
    if d2 < d1:
        raise InvalidTermSheet(
            f"End date {d2.isoformat()} precedes start date {d1.isoformat()}",
            code="REVERSED_DATE_RANGE",
        )


def _thirty_360_us_components(d1: date, d2: date) -> tuple[int, int, int, int, int, int]:
    """Return adjusted ``(y1, m1, dd1, y2, m2, dd2)`` under 30U/360 US (Feb EOM)."""
    y1, m1, dd1 = d1.year, d1.month, d1.day
    y2, m2, dd2 = d2.year, d2.month, d2.day

    d1_feb_eom = _is_last_day_of_feb(d1)
    d2_feb_eom = _is_last_day_of_feb(d2)

    if d1_feb_eom and d2_feb_eom:
        dd2 = 30
    if d1_feb_eom:
        dd1 = 30
    if dd2 == 31 and dd1 in (30, 31):
        dd2 = 30
    if dd1 == 31:
        dd1 = 30
    return y1, m1, dd1, y2, m2, dd2


def _thirty_e_360_components(d1: date, d2: date) -> tuple[int, int, int, int, int, int]:
    """Return adjusted ``(y1, m1, dd1, y2, m2, dd2)`` under 30E/360 (Eurobond Basis)."""
    dd1 = 30 if d1.day == 31 else d1.day
    dd2 = 30 if d2.day == 31 else d2.day
    return d1.year, d1.month, dd1, d2.year, d2.month, dd2


def _thirty_e_360_isda_components(
    d1: date,
    d2: date,
    *,
    maturity: date | None = None,
) -> tuple[int, int, int, int, int, int]:
    """Return adjusted ``(y1, m1, dd1, y2, m2, dd2)`` under 30E/360 ISDA (§4.16(h))."""
    dd1 = 30 if (_is_last_day_of_feb(d1) or d1.day == 31) else d1.day
    if (_is_last_day_of_feb(d2) and d2 != maturity) or d2.day == 31:
        dd2 = 30
    else:
        dd2 = d2.day
    return d1.year, d1.month, dd1, d2.year, d2.month, dd2


def _thirty_360_components(
    conv: DayCount,
    d1: date,
    d2: date,
    *,
    maturity: date | None = None,
) -> tuple[int, int, int, int, int, int]:
    """Dispatch 30/360 day-of-month adjustment rules by convention."""
    if conv == DayCount.THIRTY_360_US:
        return _thirty_360_us_components(d1, d2)
    if conv == DayCount.THIRTY_E_360:
        return _thirty_e_360_components(d1, d2)
    if conv == DayCount.THIRTY_E_360_ISDA:
        return _thirty_e_360_isda_components(d1, d2, maturity=maturity)
    raise InvalidTermSheet(
        f"Convention {conv.value} is not a 30/360 family convention",
        code="INVALID_DAY_COUNT",
    )


def _act_act_isda_year_fraction(d1: date, d2: date) -> Decimal:
    """Compute ACT/ACT ISDA year fraction splitting across calendar-year boundaries."""
    if d1 == d2:
        return _ZERO
    with engine_context():
        total = _ZERO
        for year in range(d1.year, d2.year + 1):
            seg_start = d1 if year == d1.year else date(year, 1, 1)
            seg_end = d2 if year == d2.year else date(year + 1, 1, 1)
            seg_days = (seg_end - seg_start).days
            if seg_days > 0:
                denom = _D366 if _is_leap_year(year) else _D365
                total += Decimal(seg_days) / denom
        return total


def _validate_icma_args(
    ref_start: date | None,
    ref_end: date | None,
    freq: int | None,
) -> tuple[date, date, int]:
    """Validate mandatory reference period and frequency arguments for ACT/ACT ICMA."""
    if ref_start is None or ref_end is None:
        raise InvalidTermSheet(
            "ACT_ACT_ICMA requires ref_start and ref_end",
            code="ICMA_MISSING_REF_PERIOD",
        )
    if freq is None or isinstance(freq, bool) or not isinstance(freq, int) or freq <= 0:
        raise InvalidTermSheet(
            f"ACT_ACT_ICMA requires a positive integer frequency, got {freq!r}",
            code="ICMA_REQUIRES_FREQUENCY",
        )
    if ref_end <= ref_start:
        raise InvalidTermSheet(
            f"ACT_ACT_ICMA ref_end ({ref_end.isoformat()}) must be after "
            f"ref_start ({ref_start.isoformat()})",
            code="INVALID_REF_PERIOD",
        )
    return ref_start, ref_end, freq


def day_count(
    conv: DayCount,
    d1: date,
    d2: date,
    *,
    maturity: date | None = None,
) -> int:
    """Compute the integer day count between ``d1`` and ``d2`` under ``conv``.

    Raises :class:`InvalidTermSheet` (``REVERSED_DATE_RANGE``) if ``d2 < d1``.
    """
    _validate_date_order(d1, d2)
    if d1 == d2:
        return 0
    if conv in (
        DayCount.ACT_360,
        DayCount.ACT_365F,
        DayCount.ACT_ACT_ISDA,
        DayCount.ACT_ACT_ICMA,
    ):
        return (d2 - d1).days
    y1, m1, dd1, y2, m2, dd2 = _thirty_360_components(conv, d1, d2, maturity=maturity)
    return 360 * (y2 - y1) + 30 * (m2 - m1) + (dd2 - dd1)


def year_fraction(
    conv: DayCount,
    d1: date,
    d2: date,
    *,
    ref_start: date | None = None,
    ref_end: date | None = None,
    freq: int | None = None,
    maturity: date | None = None,
) -> Decimal:
    """Compute exact Decimal year fraction from ``d1`` to ``d2`` under ``conv``.

    For ``ACT_ACT_ICMA``, ``ref_start``, ``ref_end``, and positive ``freq`` are
    mandatory even when ``d1 == d2`` (raises :class:`InvalidTermSheet` otherwise).
    """
    _validate_date_order(d1, d2)

    if conv == DayCount.ACT_ACT_ICMA:
        rs, re, f = _validate_icma_args(ref_start, ref_end, freq)
        if d1 == d2:
            return _ZERO
        actual_days = (d2 - d1).days
        ref_days = (re - rs).days
        with engine_context():
            if actual_days == ref_days:
                return _ONE / Decimal(f)
            return Decimal(actual_days) / (Decimal(f) * Decimal(ref_days))

    if d1 == d2:
        return _ZERO

    with engine_context():
        if conv == DayCount.ACT_360:
            return Decimal((d2 - d1).days) / _D360
        if conv == DayCount.ACT_365F:
            return Decimal((d2 - d1).days) / _D365
        if conv == DayCount.ACT_ACT_ISDA:
            return _act_act_isda_year_fraction(d1, d2)
        days = day_count(conv, d1, d2, maturity=maturity)
        return Decimal(days) / _D360


def accrual_fraction(
    conv: DayCount,
    period_start: date,
    period_end: date,
    d: date,
    freq: int | None = None,
    *,
    maturity: date | None = None,
) -> Decimal:
    """Compute accrual fraction in ``[0, 1]`` for date ``d`` within ``[period_start, period_end]``.

    Formula (PLAN.md Section 5.3):
    - ``ACT_ACT_ICMA``: ``(d - period_start) / (period_end - period_start)``.
    - All other conventions: ``YF(period_start, d) / YF(period_start, period_end)``.
    """
    if period_end <= period_start:
        raise InvalidTermSheet(
            f"period_end ({period_end.isoformat()}) must be after "
            f"period_start ({period_start.isoformat()})",
            code="INVALID_ACCRUAL_PERIOD",
        )
    if d < period_start or d > period_end:
        raise InvalidTermSheet(
            f"Accrual date {d.isoformat()} lies outside "
            f"[{period_start.isoformat()}, {period_end.isoformat()}]",
            code="ACCRUAL_DATE_OUT_OF_PERIOD",
        )
    if conv == DayCount.ACT_ACT_ICMA:
        _validate_icma_args(period_start, period_end, freq)
        if d == period_start:
            return _ZERO
        if d == period_end:
            return _ONE
        with engine_context():
            return Decimal((d - period_start).days) / Decimal((period_end - period_start).days)

    if d == period_start:
        return _ZERO
    if d == period_end:
        return _ONE

    with engine_context():
        num = year_fraction(conv, period_start, d, maturity=maturity)
        den = year_fraction(conv, period_start, period_end, maturity=maturity)
        if den == _ZERO:
            raise InvalidTermSheet(
                f"Zero year fraction for accrual period "
                f"[{period_start.isoformat()}, {period_end.isoformat()}] under {conv.value}",
                code="ZERO_ACCRUAL_DENOMINATOR",
            )
        return num / den
