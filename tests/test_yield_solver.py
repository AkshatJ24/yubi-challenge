"""Tests for the safeguarded Newton-bisection yield solver.

Covers:
- I-01 (round-trip |price(yield(P)) - P| <= 1e-10 across comprehensive parameter grid)
- I-02 (dirty == clean + accrued when dispatched via high-level price())
- I-14 (invalid/unattainable prices raise YieldSolverError with stable codes)
- E-05 (final period simple-interest inversion)
- E-09 (zero-coupon f=0 and periodic zero-rate inversion)
- E-10, E-11, E-12 (negative, zero, and very high yields)
- E-16 (price <= 0 or unattainable price -> YieldSolverError)
- E-18 (ex-coupon clean/dirty yield inversion)
"""

from __future__ import annotations

import json
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path

import pytest
from tests.conftest import assert_dec_close

from bondengine.core.decimal_ctx import D, engine_context
from bondengine.core.enums import DayCount, YieldConv
from bondengine.core.errors import YieldSolverError
from bondengine.core.models import PriceRequest, TermSheet
from bondengine.dates.calendars import Calendar
from bondengine.pricing import (
    dirty_from_yield,
    price,
    price_from_yield,
    yield_from_clean,
    yield_from_price,
)
from bondengine.schedule.generator import build_schedule

_GOLDEN_PATH = Path(__file__).parent / "golden" / "golden_vectors.json"


def _build_grid_bond(
    coupon: str,
    maturity_days: int,
    frequency: int,
    day_count: DayCount,
    yield_conv: YieldConv = YieldConv.PERIODIC,
) -> TermSheet:
    issue = date(2024, 3, 15)
    maturity = issue + timedelta(days=maturity_days)
    return TermSheet(
        isin_or_id="GRID-BOND",
        face=Decimal(100),
        issue_date=issue,
        maturity_date=maturity,
        coupon_rate=D(coupon),
        frequency=frequency,
        day_count=day_count,
        yield_convention=yield_conv,
    )


@pytest.mark.parametrize("coupon", ["0", "0.005", "0.05", "0.12"])
@pytest.mark.parametrize("target_y", ["-0.005", "0", "0.05", "0.15", "0.30"])
@pytest.mark.parametrize("maturity_days", [95, 730, 3652, 10957])
def test_I01_round_trip_coupon_yield_maturity_grid(
    coupon: str,
    target_y: str,
    maturity_days: int,
    weekends_only_calendar: Calendar,
) -> None:
    """I-01: Round-trip yield -> price -> yield -> price agrees within 1e-10 across grid."""
    ts = _build_grid_bond(coupon, maturity_days, 2, DayCount.ACT_ACT_ICMA)
    sched = build_schedule(ts, weekends_only_calendar)
    settlement = date(2024, 4, 10)
    y_in = D(target_y)

    p_dirty = dirty_from_yield(ts, sched, settlement, y_in)
    y_solved, iters = yield_from_price(ts, sched, settlement, p_dirty)
    p_back = dirty_from_yield(ts, sched, settlement, y_solved)

    assert iters >= 1
    assert_dec_close(p_back, p_dirty, tol="1e-10")
    assert_dec_close(y_solved, y_in, tol="1e-10")


@pytest.mark.parametrize("frequency", [0, 1, 2, 4, 12])
@pytest.mark.parametrize("day_count", list(DayCount))
def test_I01_E09_round_trip_all_frequencies_and_daycounts(
    frequency: int,
    day_count: DayCount,
    weekends_only_calendar: Calendar,
) -> None:
    """I-01/E-09: Round-trip holds across all frequencies (0,1,2,4,12) and all 7 day counts."""
    if frequency == 0 and day_count == DayCount.ACT_ACT_ICMA:
        pytest.skip("ACT_ACT_ICMA validly rejects frequency=0")
    coupon = "0" if frequency == 0 else "0.0725"
    ts = _build_grid_bond(coupon, 1826, frequency, day_count)
    sched = build_schedule(ts, weekends_only_calendar)
    settlement = date(2025, 6, 20)
    y_in = D("0.0635")

    res_y = price_from_yield(ts, settlement, y_in, weekends_only_calendar, schedule=sched)
    y_from_c, iters = yield_from_clean(ts, sched, settlement, res_y.clean)
    res_back = price_from_yield(ts, settlement, y_from_c, weekends_only_calendar, schedule=sched)

    assert iters >= 1
    assert_dec_close(res_back.clean, res_y.clean, tol="1e-10")
    assert_dec_close(y_from_c, y_in, tol="1e-10")


@pytest.mark.parametrize("mode", list(YieldConv))
def test_I01_I02_round_trip_all_yield_modes_via_dispatcher(
    mode: YieldConv,
    weekends_only_calendar: Calendar,
) -> None:
    """I-01/I-02: High-level price() round-trips clean and dirty requests in all 4 modes."""
    ts = _build_grid_bond("0.065", 2191, 2, DayCount.ACT_365F, yield_conv=mode)
    s = date(2025, 8, 12)
    y_in = D("0.0525")

    res_y = price(PriceRequest(term_sheet=ts, settlement=s, yield_=y_in), weekends_only_calendar)
    res_c = price(
        PriceRequest(term_sheet=ts, settlement=s, clean_price=res_y.clean),
        weekends_only_calendar,
    )
    res_d = price(
        PriceRequest(term_sheet=ts, settlement=s, dirty_price=res_y.dirty),
        weekends_only_calendar,
    )

    with engine_context():
        assert abs(res_c.dirty - (res_c.clean + res_c.accrued)) <= Decimal("1e-30")
        assert abs(res_d.dirty - (res_d.clean + res_d.accrued)) <= Decimal("1e-30")
    assert_dec_close(res_c.ytm, y_in, tol="1e-10")
    assert_dec_close(res_d.ytm, y_in, tol="1e-10")


def test_E05_E10_E11_E12_E18_solver_extremes_and_ex_coupon(
    weekends_only_calendar: Calendar,
) -> None:
    """E-05/E-10/E-11/E-12/E-18: Solver handles last period, negative, zero, 1000%, ex-coupon."""
    ts = TermSheet.from_dict(
        {
            "id": "EXTREME-SOLVER",
            "issue_date": "2024-03-15",
            "maturity_date": "2026-03-15",
            "coupon_rate": "0.06",
            "frequency": 2,
            "day_count": "ACT_ACT_ICMA",
            "bdc": "UNADJUSTED",
            "record_date_days": 7,
        }
    )
    sched = build_schedule(ts, weekends_only_calendar)

    # E-10 (-0.80), E-11 (0.0), E-12 (10.0 = 1000%)
    for y_in in (D("-0.8"), D("0"), D("10")):
        p = dirty_from_yield(ts, sched, date(2024, 9, 15), y_in)
        y_solved, _ = yield_from_price(ts, sched, date(2024, 9, 15), p)
        assert_dec_close(y_solved, y_in, tol="1e-10")

    # E-05: 1 day before maturity (and E-18: inside 7-day record window!)
    s_last = date(2026, 3, 14)
    y_last = D("0.055")
    res_last = price_from_yield(ts, s_last, y_last, weekends_only_calendar, schedule=sched)
    y_solved_last, _ = yield_from_clean(ts, sched, s_last, res_last.clean)
    assert_dec_close(y_solved_last, y_last, tol="1e-10")


def test_E16_I14_unattainable_and_non_positive_prices_raise(
    weekends_only_calendar: Calendar,
) -> None:
    """E-16/I-14: Non-positive or unattainable target prices raise YieldSolverError."""
    ts = _build_grid_bond("0.06", 1826, 2, DayCount.ACT_ACT_ICMA)
    sched = build_schedule(ts, weekends_only_calendar)
    s = date(2025, 3, 15)

    for bad_p in (D("0"), D("-5")):
        with pytest.raises(YieldSolverError) as exc_np:
            yield_from_price(ts, sched, s, bad_p)
        assert exc_np.value.code == "YIELD_SOLVER_NON_POSITIVE_PRICE"

    # Price smaller than P(10000%) -> NO_BRACKET
    with pytest.raises(YieldSolverError) as exc_low:
        yield_from_price(ts, sched, s, D("1e-25"))
    assert exc_low.value.code == "YIELD_SOLVER_NO_BRACKET"

    # Enormous price unattainable even near lower asymptote -> NO_BRACKET
    with pytest.raises(YieldSolverError) as exc_hi:
        yield_from_price(ts, sched, s, D("1e120"))
    assert exc_hi.value.code == "YIELD_SOLVER_NO_BRACKET"


# UNVERIFIED: confirm with QuantLib/Excel
@pytest.mark.xfail(strict=False, reason="UNVERIFIED: confirm Excel YIELD example with QuantLib/Excel")
def test_golden_excel_doc_yield_unverified(weekends_only_calendar: Calendar) -> None:
    """Inverse YIELD of published Excel documentation vector (UNVERIFIED)."""
    data = json.loads(_GOLDEN_PATH.read_text(encoding="utf-8"))
    vec = data["excel_doc_unverified"][0]
    ts = TermSheet.from_dict(vec["term_sheet"])
    sched = build_schedule(ts, weekends_only_calendar)
    settlement = date.fromisoformat(vec["settlement"])
    y_solved, _ = yield_from_clean(ts, sched, settlement, D(vec["expected_clean"]))
    assert_dec_close(y_solved, vec["yield"], tol="1e-6")


def test_I01_E09_F2_zero_coupon_icma_and_non_100_face_round_trip(
    weekends_only_calendar: Calendar,
) -> None:
    """I-01/E-09/F2: frequency=0 with ACT_ACT_ICMA and face!=100 round-trips cleanly (no skip)."""
    ts = TermSheet.from_dict(
        {
            "id": "ZC-ICMA-F2",
            "face": "2500",
            "issue_date": "2024-03-15",
            "maturity_date": "2029-03-15",
            "coupon_rate": "0",
            "frequency": 0,
            "day_count": "ACT_ACT_ICMA",
            "bdc": "UNADJUSTED",
            "redemption": "105",
        }
    )
    sched = build_schedule(ts, weekends_only_calendar)
    s = date(2025, 6, 20)
    y_in = D("0.0635")

    res_y = price_from_yield(ts, s, y_in, weekends_only_calendar, schedule=sched)
    y_solved, iters = yield_from_clean(ts, sched, s, res_y.clean)
    res_c = price(PriceRequest(term_sheet=ts, settlement=s, clean_price=res_y.clean), weekends_only_calendar)
    res_d = price(PriceRequest(term_sheet=ts, settlement=s, dirty_price=res_y.dirty), weekends_only_calendar)

    assert iters >= 1
    assert res_y.cashflows[0].principal == Decimal(2500)
    assert res_y.cashflows[0].redemption_premium == Decimal(125)
    assert_dec_close(y_solved, y_in, tol="1e-10")
    assert_dec_close(res_c.dirty, res_y.dirty, tol="1e-10")
    assert_dec_close(res_d.clean, res_y.clean, tol="1e-10")
    assert_dec_close(res_c.dv01, res_y.dv01, tol="1e-10")

