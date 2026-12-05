"""Hypothesis property-based invariant suite for BondEngine (I-01..I-10).

Verifies financial-math and numerical-parity invariants across randomly generated
valid ``TermSheet`` instances spanning frequencies {1, 2, 4}, coupons 0-15%,
maturities 1-30 years, all 7 day-count conventions, all 5 business-day
conventions, all 4 stub rules, all 4 ``YieldConv`` modes, and yields in [-1%, 30%].

Conventions: ISDA 2006 Definitions §4.12 & §4.16, ICMA Rule 251, PLAN.md §§5, 8, 15, 17.
"""

from __future__ import annotations

import calendar as pycal
from datetime import date, timedelta
from decimal import Decimal

import pytest
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st

from bondengine.core.decimal_ctx import engine_context
from bondengine.core.enums import BDC, DayCount, Stub, YieldConv
from bondengine.core.errors import InvalidTermSheet
from bondengine.core.models import Period, TermSheet
from bondengine.dates.calendars import WEEKENDS_ONLY
from bondengine.fast.batch import build_bundle, price_batch
from bondengine.pricing.reference import (
    accrued_interest,
    dirty_from_yield,
    price_from_yield,
)
from bondengine.pricing.risk import bump_dv01, risk_measures
from bondengine.pricing.yieldsolver import yield_from_price
from bondengine.schedule.cashflows import current_period, is_ex_coupon
from bondengine.schedule.generator import build_schedule

BondCase = tuple[TermSheet, tuple[Period, ...], date, Decimal]

_ALL_DAY_COUNTS: tuple[DayCount, ...] = tuple(DayCount)
_ALL_BDCS: tuple[BDC, ...] = tuple(BDC)
_ALL_STUBS: tuple[Stub, ...] = tuple(Stub)
_ALL_MODES: tuple[YieldConv, ...] = tuple(YieldConv)
_ROUND_TRIP_MODES: tuple[YieldConv, ...] = (YieldConv.PERIODIC, YieldConv.ANNUAL)
_FREQUENCIES: tuple[int, ...] = (1, 2, 4)
_FACES: tuple[Decimal, ...] = (Decimal(100), Decimal(1000), Decimal(10000))
_STUB_OFFSETS: tuple[int, ...] = (0, 0, 0, 20, 45)

_ONE_BP: Decimal = Decimal("0.0001")
_TENTH_BP: Decimal = Decimal("0.00001")
_TOL_I01: Decimal = Decimal("1e-10")
_TOL_I02: Decimal = Decimal("1e-30")
_TOL_I09_STRICT: Decimal = Decimal("1e-6")
_TOL_I09_LONG_TAIL_1BP: Decimal = Decimal("2.5e-5")
_TOL_I10_PRICE: float = 1e-9


def _add_years_clamped(start: date, years: int) -> date:
    """Shift ``start`` forward by ``years`` calendar years, clamping day to month-end."""
    target_year = start.year + years
    last_day = pycal.monthrange(target_year, start.month)[1]
    return date(target_year, start.month, min(start.day, last_day))


@st.composite
def _term_sheet_and_schedule(
    draw: st.DrawFn,
    *,
    allowed_modes: tuple[YieldConv, ...] = _ALL_MODES,
    record_days_choices: tuple[int, ...] = (0,),
) -> tuple[TermSheet, tuple[Period, ...]]:
    """Draw a valid ``TermSheet`` and its built schedule under ``WEEKENDS_ONLY``."""
    issue_year = draw(st.integers(min_value=2015, max_value=2028))
    issue_month = draw(st.integers(min_value=1, max_value=12))
    max_day = pycal.monthrange(issue_year, issue_month)[1]
    issue_day = draw(st.integers(min_value=1, max_value=max_day))
    issue_date = date(issue_year, issue_month, issue_day)

    maturity_years = draw(st.integers(min_value=1, max_value=30))
    stub_days = draw(st.sampled_from(_STUB_OFFSETS))
    maturity_date = _add_years_clamped(issue_date, maturity_years) + timedelta(days=stub_days)

    coupon_bps = draw(st.integers(min_value=0, max_value=1500))
    coupon_rate = Decimal(coupon_bps) / Decimal(10000)

    ts = TermSheet(
        isin_or_id=f"PROP-{issue_year}{issue_month:02d}{issue_day:02d}-{maturity_years}Y",
        face=draw(st.sampled_from(_FACES)),
        issue_date=issue_date,
        maturity_date=maturity_date,
        coupon_rate=coupon_rate,
        frequency=draw(st.sampled_from(_FREQUENCIES)),
        day_count=draw(st.sampled_from(_ALL_DAY_COUNTS)),
        bdc=draw(st.sampled_from(_ALL_BDCS)),
        calendar=None,
        eom=draw(st.booleans()),
        stub=draw(st.sampled_from(_ALL_STUBS)),
        record_date_days=draw(st.sampled_from(record_days_choices)),
        yield_convention=draw(st.sampled_from(allowed_modes)),
    )

    try:
        schedule = build_schedule(ts, WEEKENDS_ONLY)
    except InvalidTermSheet as exc:
        if exc.code in {"COLLAPSED_PAYMENT_DATES", "COLLAPSED_ACCRUAL_PERIOD"}:
            assume(False)
        raise

    return ts, schedule


@st.composite
def _bond_case(
    draw: st.DrawFn,
    *,
    allowed_modes: tuple[YieldConv, ...] = _ALL_MODES,
    record_days_choices: tuple[int, ...] = (0,),
) -> BondCase:
    """Draw ``(term_sheet, schedule, settlement, yield)`` strictly inside the bond's life."""
    ts, schedule = draw(
        _term_sheet_and_schedule(
            allowed_modes=allowed_modes,
            record_days_choices=record_days_choices,
        )
    )
    min_settlement = ts.issue_date + timedelta(days=1)
    max_settlement = min(ts.maturity_date, schedule[-1].pay_date) - timedelta(days=1)
    assume(min_settlement <= max_settlement)

    settlement = draw(st.dates(min_value=min_settlement, max_value=max_settlement))
    yield_bps = draw(st.integers(min_value=-100, max_value=3000))
    y = Decimal(yield_bps) / Decimal(10000)
    return ts, schedule, settlement, y


@settings(derandomize=True, max_examples=150, deadline=None)
@given(case=_bond_case(allowed_modes=_ROUND_TRIP_MODES))
def test_I01_property_round_trip_price_yield_price(case: BondCase) -> None:
    """I-01: ``|P(y_solved(P(y))) - P(y)| <= 1e-10`` for PERIODIC and ANNUAL modes."""
    ts, schedule, settlement, y = case
    dirty = dirty_from_yield(ts, schedule, settlement, y)
    y_solved, iterations = yield_from_price(ts, schedule, settlement, dirty)
    dirty_round_trip = dirty_from_yield(ts, schedule, settlement, y_solved)

    assert iterations >= 0
    with engine_context():
        assert abs(dirty_round_trip - dirty) <= _TOL_I01


@settings(derandomize=True, max_examples=150, deadline=None)
@given(case=_bond_case())
def test_I02_property_dirty_equals_clean_plus_accrued(case: BondCase) -> None:
    """I-02 (amended A1): ``|dirty - (clean + accrued)| <= 1e-30`` inside engine_context()."""
    ts, schedule, settlement, y = case
    result = price_from_yield(ts, settlement, y, WEEKENDS_ONLY, schedule=schedule)

    with engine_context():
        assert abs(result.dirty - (result.clean + result.accrued)) <= _TOL_I02


@settings(derandomize=True, max_examples=150, deadline=None)
@given(case=_bond_case(record_days_choices=(0, 0, 5, 10)))
def test_I03_property_accrued_bounds(case: BondCase) -> None:
    """I-03: ``0 <= AI <= coupon_1`` cum-coupon, and ``-coupon_1 < AI <= 0`` ex-coupon."""
    ts, schedule, settlement, _ = case
    ai = accrued_interest(ts, schedule, settlement)
    _, period_1 = current_period(schedule, settlement)

    with engine_context():
        coupon_1_per_100 = period_1.coupon_amount * Decimal(100) / ts.face

    if coupon_1_per_100 == Decimal(0):
        assert ai == Decimal(0)
    elif is_ex_coupon(period_1, settlement, ts.record_date_days):
        assert -coupon_1_per_100 < ai <= Decimal(0)
    else:
        assert Decimal(0) <= ai <= coupon_1_per_100


@settings(derandomize=True, max_examples=150, deadline=None)
@given(
    case=_bond_case(),
    dy_bps=st.integers(min_value=1, max_value=500),
)
def test_I05_property_price_strictly_decreasing_in_yield(
    case: BondCase,
    dy_bps: int,
) -> None:
    """I-05: Dirty price is strictly decreasing in yield across all four YieldConv modes."""
    ts, schedule, settlement, y1 = case
    y2 = y1 + Decimal(dy_bps) / Decimal(10000)

    p1 = dirty_from_yield(ts, schedule, settlement, y1)
    p2 = dirty_from_yield(ts, schedule, settlement, y2)
    assert p1 > p2


@settings(derandomize=True, max_examples=150, deadline=None)
@given(case=_bond_case())
def test_I06_property_convexity_strictly_positive(case: BondCase) -> None:
    """I-06: Analytic convexity is strictly positive for all non-negative cash-flow bonds."""
    ts, schedule, settlement, y = case
    metrics = risk_measures(ts, schedule, settlement, y)
    assert metrics["convexity"] > Decimal(0)


@settings(derandomize=True, max_examples=150, deadline=None)
@given(built=_term_sheet_and_schedule())
def test_I07_property_cashflow_conservation(
    built: tuple[TermSheet, tuple[Period, ...]],
) -> None:
    """I-07: ``sum(principal_paid) == face``, cash flows non-negative, pay dates increasing."""
    ts, schedule = built
    assert len(schedule) >= 1

    with engine_context():
        total_principal = sum((p.principal_paid for p in schedule), Decimal(0))
    assert total_principal == ts.face

    for idx, period in enumerate(schedule):
        assert period.accrual_start < period.accrual_end
        assert period.notional_start > Decimal(0)
        assert period.coupon_amount >= Decimal(0)
        assert period.principal_paid >= Decimal(0)
        assert period.redemption_premium >= Decimal(0)
        if idx > 0:
            assert schedule[idx - 1].pay_date < period.pay_date


@settings(derandomize=True, max_examples=150, deadline=None)
@given(case=_bond_case())
def test_I09_property_dv01_bump_reprice_parity(case: BondCase) -> None:
    """I-09: Analytic DV01 agrees with central finite-difference bump-and-reprice to 1e-6."""
    ts, schedule, settlement, y = case
    metrics = risk_measures(ts, schedule, settlement, y)
    analytic_dv01 = metrics["dv01"]
    assert analytic_dv01 > Decimal(0)

    bump_1bp = bump_dv01(ts, schedule, settlement, y, bump=_ONE_BP)
    bump_01bp = bump_dv01(ts, schedule, settlement, y, bump=_TENTH_BP)

    rem_days = (schedule[-1].pay_date - settlement).days
    within_1bp_taylor_regime = (
        ts.yield_convention != YieldConv.SIMPLE and rem_days <= 20 * 365
    ) or (ts.yield_convention == YieldConv.SIMPLE and rem_days <= 8 * 365)

    with engine_context():
        rel_err_1bp = abs(analytic_dv01 - bump_1bp) / analytic_dv01
        rel_err_01bp = abs(analytic_dv01 - bump_01bp) / analytic_dv01

    assert rel_err_01bp <= _TOL_I09_STRICT
    if within_1bp_taylor_regime:
        assert rel_err_1bp <= _TOL_I09_STRICT
    else:
        assert rel_err_1bp <= _TOL_I09_LONG_TAIL_1BP


@pytest.mark.slow
@settings(
    derandomize=True,
    max_examples=150,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)
@given(cases=st.lists(_bond_case(), min_size=1, max_size=20))
def test_I10_property_fast_batch_vs_reference_parity(cases: list[BondCase]) -> None:
    """I-10: NumPy fast batch prices match the Decimal reference engine within 1e-9."""
    term_sheets = [c[0] for c in cases]
    settlements = [c[2] for c in cases]
    yields = [c[3] for c in cases]

    bundle = build_bundle(term_sheets, settlements, WEEKENDS_ONLY)
    batch_result = price_batch(bundle, yields)

    for idx, (ts, schedule, settlement, y) in enumerate(cases):
        ref = price_from_yield(ts, settlement, y, WEEKENDS_ONLY, schedule=schedule)
        assert abs(float(ref.dirty) - float(batch_result.dirty[idx])) <= _TOL_I10_PRICE
        assert abs(float(ref.clean) - float(batch_result.clean[idx])) <= _TOL_I10_PRICE
        assert abs(float(ref.accrued) - float(batch_result.accrued[idx])) <= _TOL_I10_PRICE
