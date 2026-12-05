"""Unit, edge-case, and property tests for models, schedule generation, and cash flows.

Covers:
- I-07 (cash-flow conservation: sum(principal_paid) == face; non-negative CFs; strictly
  increasing pay dates)
- I-13 (adjusted payment dates are business days; MODIFIED_FOLLOWING never crosses month)
- I-14 (invalid term sheets / collapsed dates / out-of-range settlement raise typed errors)
- E-01 (leap day Feb 29 roll and EOM handling)
- E-02 (EOM with 28/29/30/31 and Feb maturity; no 31st-day drift)
- E-03 (settlement on coupon date -> next period, AI = 0)
- E-04 (settlement on issue/accrual start date)
- E-07 (SHORT_FRONT, LONG_FRONT, SHORT_BACK, LONG_BACK stubs + explicit first_coupon_date)
- E-08 (holiday on pay date + MODIFIED_FOLLOWING month-crossing)
- E-09 (zero-coupon with frequency=0 and periodic zero-coupon structures)
- E-13 (coupon_rate == 0 with frequency > 0)
- E-14 (amortizing bond with 3 unequal steps conserving principal exactly)
- E-15 (step-up coupon crossing settlement)
- E-18 (record-date / ex-coupon window)
- E-22 (malformed JSON, unknown enum, extra keys, float rejection in TermSheet/PriceRequest)
"""

from __future__ import annotations

import calendar as pycal
from datetime import date, timedelta
from decimal import Decimal

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from bondengine.core.decimal_ctx import D, engine_context
from bondengine.core.enums import BDC, DayCount, Stub
from bondengine.core.errors import (
    InvalidTermSheet,
    SettlementOnOrAfterMaturity,
    SettlementOutOfRange,
)
from bondengine.core.models import (
    AmortizationStep,
    CouponStep,
    PriceRequest,
    TermSheet,
)
from bondengine.dates.calendars import WEEKENDS_ONLY, Calendar
from bondengine.schedule.cashflows import cashflows_after, current_period
from bondengine.schedule.generator import build_schedule


def _is_month_end(d: date) -> bool:
    return d.day == pycal.monthrange(d.year, d.month)[1]


def _make_ts(**overrides: object) -> TermSheet:
    base: dict[str, object] = {
        "id": "TEST-BOND-001",
        "face": "100",
        "issue_date": "2024-03-15",
        "maturity_date": "2029-03-15",
        "coupon_rate": "0.08",
        "frequency": 2,
        "day_count": "ACT_ACT_ICMA",
        "bdc": "MODIFIED_FOLLOWING",
        "eom": False,
        "stub": "SHORT_FRONT",
    }
    base.update(overrides)
    return TermSheet.from_dict(base)


def test_E22_term_sheet_validation_aliases_floats_and_extra_keys() -> None:
    """E-22: Strict Pydantic validation accepts aliases, rejects floats/extra keys/bad enums."""
    ts = _make_ts()
    dumped = ts.model_dump(by_alias=True)
    assert dumped["id"] == "TEST-BOND-001"
    assert "isin_or_id" not in dumped

    # Reject JSON/Python float for Decimal fields
    with pytest.raises(InvalidTermSheet) as exc_float:
        TermSheet.from_dict(
            {
                "id": "FLOAT-BAD",
                "issue_date": "2024-03-15",
                "maturity_date": "2029-03-15",
                "coupon_rate": 0.08,
                "frequency": 2,
                "day_count": "ACT_365F",
            }
        )
    assert "FLOAT_NOT_ALLOWED" in exc_float.value.message

    # Reject extra unknown keys
    with pytest.raises(InvalidTermSheet):
        TermSheet.from_dict(
            {
                "id": "EXTRA-BAD",
                "issue_date": "2024-03-15",
                "maturity_date": "2029-03-15",
                "coupon_rate": "0.08",
                "frequency": 2,
                "day_count": "ACT_365F",
                "unexpected_key": 123,
            }
        )

    # Reject unknown enum value
    with pytest.raises(InvalidTermSheet):
        _make_ts(day_count="UNKNOWN_DC")

    # Reject malformed JSON
    with pytest.raises(InvalidTermSheet):
        TermSheet.from_json("{not valid json")

    # PriceRequest alias & exactly-one-of validation
    req = PriceRequest.from_dict(
        {"term_sheet": dumped, "settlement": "2026-03-15", "yield": "0.075"}
    )
    assert req.yield_ == Decimal("0.075")
    assert req.model_dump(by_alias=True)["yield"] == Decimal("0.075")

    with pytest.raises(InvalidTermSheet) as exc_req:
        PriceRequest.from_dict(
            {
                "term_sheet": dumped,
                "settlement": "2026-03-15",
                "yield": "0.075",
                "clean_price": "101",
            }
        )
    assert exc_req.value.code == "INVALID_PRICE_REQUEST"


def test_term_sheet_cache_key_is_stable_and_hashable() -> None:
    """TermSheet.cache_key() produces identical hashable keys for equivalent term sheets."""
    ts1 = _make_ts()
    ts2 = _make_ts(id="DIFFERENT-ID")
    ts3 = _make_ts(coupon_rate="0.09")
    assert hash(ts1.cache_key()) == hash(ts2.cache_key())
    assert ts1.cache_key() == ts2.cache_key()
    assert ts1.cache_key() != ts3.cache_key()


def test_regular_5y_semiannual_schedule_and_I07(weekends_only_calendar: Calendar) -> None:
    """Verify hand-derived 5y semiannual schedule (2024-03-15 to 2029-03-15) and I-07."""
    ts = _make_ts(bdc="UNADJUSTED")
    periods = build_schedule(ts, weekends_only_calendar)
    assert len(periods) == 10
    expected_ends = [
        date(2024, 9, 15),
        date(2025, 3, 15),
        date(2025, 9, 15),
        date(2026, 3, 15),
        date(2026, 9, 15),
        date(2027, 3, 15),
        date(2027, 9, 15),
        date(2028, 3, 15),
        date(2028, 9, 15),
        date(2029, 3, 15),
    ]
    assert [p.accrual_end for p in periods] == expected_ends
    assert all(not p.is_stub for p in periods)
    assert all(p.coupon_amount == Decimal("4") for p in periods)
    assert sum((p.principal_paid for p in periods), Decimal(0)) == ts.face


def test_E01_E02_eom_feb_maturity_and_10y_aug31_eom(weekends_only_calendar: Calendar) -> None:
    """E-01/E-02: Leap-day Feb 29 issue -> Feb 28 maturity and 10y Aug 31 EOM stay on month-ends."""
    # (b) 2024-02-29 -> 2029-02-28 with eom=True
    ts_feb = _make_ts(
        issue_date="2024-02-29",
        maturity_date="2029-02-28",
        frequency=2,
        eom=True,
        bdc="UNADJUSTED",
    )
    periods_feb = build_schedule(ts_feb, weekends_only_calendar)
    assert len(periods_feb) == 10
    assert all(_is_month_end(p.accrual_start) and _is_month_end(p.accrual_end) for p in periods_feb)
    assert periods_feb[0].accrual_start == date(2024, 2, 29)
    assert periods_feb[7].accrual_end == date(2028, 2, 29)  # leap year restored
    assert periods_feb[-1].accrual_end == date(2029, 2, 28)
    assert all(not p.is_stub for p in periods_feb)

    # 10y semiannual maturing 2034-08-31 with eom=True -> all roll dates at month-ends
    ts_10y = _make_ts(
        issue_date="2024-08-31",
        maturity_date="2034-08-31",
        frequency=2,
        eom=True,
        bdc="UNADJUSTED",
    )
    periods_10y = build_schedule(ts_10y, weekends_only_calendar)
    assert len(periods_10y) == 20
    assert all(_is_month_end(p.accrual_start) and _is_month_end(p.accrual_end) for p in periods_10y)
    # Leap years 2028 and 2032 hit Feb 29; non-leap years hit Feb 28; Aug always hits 31
    feb_ends = [p.accrual_end for p in periods_10y if p.accrual_end.month == 2]
    assert date(2028, 2, 29) in feb_ends
    assert date(2032, 2, 29) in feb_ends
    assert date(2025, 2, 28) in feb_ends
    assert all(p.accrual_end.day == 31 for p in periods_10y if p.accrual_end.month == 8)


def test_E02_5y_31st_day_maturity_does_not_drift(weekends_only_calendar: Calendar) -> None:
    """E-02: 5y quarterly bond maturing on 31st clamps to 30/28/29 and restores to 31 without drift."""
    ts = _make_ts(
        issue_date="2024-01-31",
        maturity_date="2029-01-31",
        frequency=4,
        eom=False,
        bdc="UNADJUSTED",
    )
    periods = build_schedule(ts, weekends_only_calendar)
    assert len(periods) == 20
    for p in periods:
        d = p.accrual_end
        if d.month in (1, 7, 10):
            assert d.day == 31
        elif d.month == 4:
            assert d.day == 30


def test_E07_short_long_front_and_back_stubs_and_icma_rule_251(
    weekends_only_calendar: Calendar,
) -> None:
    """E-07: SHORT_FRONT, LONG_FRONT, SHORT_BACK, LONG_BACK schedules and ICMA Rule 251 coupons."""
    # Hand-derived (c): 2024-01-10 -> 2026-03-15 semiannual
    ts_sf = _make_ts(
        issue_date="2024-01-10",
        maturity_date="2026-03-15",
        frequency=2,
        stub="SHORT_FRONT",
        bdc="UNADJUSTED",
    )
    p_sf = build_schedule(ts_sf, weekends_only_calendar)
    assert [p.accrual_end for p in p_sf] == [
        date(2024, 3, 15),
        date(2024, 9, 15),
        date(2025, 3, 15),
        date(2025, 9, 15),
        date(2026, 3, 15),
    ]
    assert p_sf[0].is_stub and p_sf[0].stub_type is Stub.SHORT_FRONT
    # ICMA short front: quasi-prev of 2024-03-15 is 2023-09-15 (182 days); actual = 65 days
    with engine_context():
        expected_sf_cpn = Decimal(100) * Decimal("0.08") * (Decimal(65) / (Decimal(2) * Decimal(182)))
    assert p_sf[0].coupon_amount == expected_sf_cpn

    ts_lf = _make_ts(
        issue_date="2024-01-10",
        maturity_date="2026-03-15",
        frequency=2,
        stub="LONG_FRONT",
        bdc="UNADJUSTED",
    )
    p_lf = build_schedule(ts_lf, weekends_only_calendar)
    assert [p.accrual_end for p in p_lf] == [
        date(2024, 9, 15),
        date(2025, 3, 15),
        date(2025, 9, 15),
        date(2026, 3, 15),
    ]
    assert p_lf[0].is_stub and p_lf[0].stub_type is Stub.LONG_FRONT
    # ICMA Rule 251 long front: full notional [2024-03-15, 2024-09-15] (1/2) + partial 65/(2*182)
    with engine_context():
        expected_lf_cpn = Decimal(100) * Decimal("0.08") * (
            Decimal("0.5") + Decimal(65) / (Decimal(2) * Decimal(182))
        )
    assert p_lf[0].coupon_amount == expected_lf_cpn

    # SHORT_BACK and LONG_BACK: 2024-03-15 -> 2026-05-10
    ts_sb = _make_ts(
        issue_date="2024-03-15",
        maturity_date="2026-05-10",
        frequency=2,
        stub="SHORT_BACK",
        bdc="UNADJUSTED",
    )
    p_sb = build_schedule(ts_sb, weekends_only_calendar)
    assert p_sb[-1].accrual_start == date(2026, 3, 15)
    assert p_sb[-1].accrual_end == date(2026, 5, 10)
    assert p_sb[-1].stub_type is Stub.SHORT_BACK

    ts_lb = _make_ts(
        issue_date="2024-03-15",
        maturity_date="2026-05-10",
        frequency=2,
        stub="LONG_BACK",
        bdc="UNADJUSTED",
    )
    p_lb = build_schedule(ts_lb, weekends_only_calendar)
    assert p_lb[-1].accrual_start == date(2025, 9, 15)
    assert p_lb[-1].accrual_end == date(2026, 5, 10)
    assert p_lb[-1].stub_type is Stub.LONG_BACK


def test_E07_first_coupon_date_overrides_front_stub_and_validates_grid(
    weekends_only_calendar: Calendar,
) -> None:
    """first_coupon_date rolls forward; misses maturity unless *_BACK stub is specified."""
    ts_ok = _make_ts(
        issue_date="2024-01-10",
        first_coupon_date="2024-09-15",
        maturity_date="2026-03-15",
        frequency=2,
        stub="SHORT_FRONT",  # ignored because first_coupon_date determines front stub
        bdc="UNADJUSTED",
    )
    periods = build_schedule(ts_ok, weekends_only_calendar)
    assert periods[0].accrual_end == date(2024, 9, 15)
    assert periods[0].stub_type is Stub.LONG_FRONT

    ts_off_grid = _make_ts(
        issue_date="2024-01-10",
        first_coupon_date="2024-09-15",
        maturity_date="2026-05-10",
        frequency=2,
        stub="SHORT_FRONT",
    )
    with pytest.raises(InvalidTermSheet) as exc_grid:
        build_schedule(ts_off_grid, weekends_only_calendar)
    assert exc_grid.value.code == "FIRST_COUPON_OFF_GRID"


def test_E09_E13_zero_coupon_and_zero_rate_periodic(weekends_only_calendar: Calendar) -> None:
    """E-09/E-13/F2: frequency=0 builds single CF (accepts ICMA, rejects rate>0); E-13 builds grid."""
    ts_zero = _make_ts(
        coupon_rate="0",
        frequency=0,
        day_count="ACT_365F",
        redemption="105",
    )
    p_zero = build_schedule(ts_zero, weekends_only_calendar)
    assert len(p_zero) == 1
    assert p_zero[0].coupon_amount == Decimal(0)
    assert p_zero[0].principal_paid == Decimal(100)
    assert p_zero[0].redemption_premium == Decimal(5)

    # F2: zero-coupon term sheet carrying ACT_ACT_ICMA is accepted at validation and schedule build
    ts_zero_icma = _make_ts(coupon_rate="0", frequency=0, day_count="ACT_ACT_ICMA")
    p_zero_icma = build_schedule(ts_zero_icma, weekends_only_calendar)
    assert len(p_zero_icma) == 1
    assert p_zero_icma[0].coupon_amount == Decimal(0)
    assert p_zero_icma[0].principal_paid == Decimal(100)

    with pytest.raises(InvalidTermSheet) as exc_rate:
        _make_ts(coupon_rate="0.05", frequency=0, day_count="ACT_365F")
    assert exc_rate.value.code == "INVALID_ZERO_COUPON"

    # E-13: coupon_rate == 0 with frequency == 2 builds full 10-period schedule with 0 coupons
    ts_e13 = _make_ts(coupon_rate="0", frequency=2, day_count="ACT_365F")
    p_e13 = build_schedule(ts_e13, weekends_only_calendar)
    assert len(p_e13) == 10
    assert all(p.coupon_amount == Decimal(0) for p in p_e13)
    assert sum((p.principal_paid for p in p_e13), Decimal(0)) == Decimal(100)


def test_E14_I07_amortizing_three_unequal_steps_conserves_principal(
    weekends_only_calendar: Calendar,
) -> None:
    """E-14/I-07: 3 unequal amortization steps conserve face exactly and scale coupons."""
    ts = _make_ts(
        face="1000",
        issue_date="2024-03-15",
        maturity_date="2027-03-15",
        coupon_rate="0.10",
        frequency=2,
        day_count="ACT_ACT_ICMA",
        bdc="UNADJUSTED",
        amortization=[
            AmortizationStep(date=date(2025, 3, 15), pct_of_original=D("15.5")),
            AmortizationStep(date=date(2026, 3, 15), pct_of_original=D("27.25")),
            AmortizationStep(date=date(2026, 9, 15), pct_of_original=D("19.75")),
        ],
    )
    periods = build_schedule(ts, weekends_only_calendar)
    assert len(periods) == 6
    assert sum((p.principal_paid for p in periods), Decimal(0)) == Decimal("1000")
    assert periods[1].principal_paid == Decimal("155")
    assert periods[2].notional_start == Decimal("845")
    assert periods[2].coupon_amount == Decimal("42.25")
    assert periods[3].principal_paid == Decimal("272.5")
    assert periods[4].principal_paid == Decimal("197.5")
    assert periods[5].principal_paid == Decimal("375")

    # Unaligned amortization date raises AMORT_DATE_UNALIGNED
    ts_bad = _make_ts(
        issue_date="2024-03-15",
        maturity_date="2027-03-15",
        frequency=2,
        amortization=[AmortizationStep(date=date(2025, 3, 16), pct_of_original=D("20"))],
    )
    with pytest.raises(InvalidTermSheet) as exc_unaligned:
        build_schedule(ts_bad, weekends_only_calendar)
    assert exc_unaligned.value.code == "AMORT_DATE_UNALIGNED"


def test_E15_step_up_crossing_settlement_and_E03_E04_E18(
    weekends_only_calendar: Calendar,
) -> None:
    """E-15/E-03/E-04/E-18: Step-up coupon applies cleanly; settlement & ex-coupon boundaries work."""
    ts = _make_ts(
        issue_date="2024-03-15",
        maturity_date="2027-03-15",
        coupon_rate="0.06",
        frequency=2,
        day_count="ACT_ACT_ICMA",
        bdc="UNADJUSTED",
        coupon_schedule=[
            CouponStep(effective_from=date(2025, 5, 1), rate=D("0.08")),
            CouponStep(effective_from=date(2026, 3, 15), rate=D("0.10")),
        ],
    )
    periods = build_schedule(ts, weekends_only_calendar)
    # Period 2 starts 2025-03-15 (< 2025-05-01) -> still 6%; period 3 starts 2025-09-15 -> 8%
    assert [p.coupon_rate for p in periods] == [
        D("0.06"),
        D("0.06"),
        D("0.06"),
        D("0.08"),
        D("0.10"),
        D("0.10"),
    ]

    # E-04: settlement == issue_date -> period 0
    idx0, p0 = current_period(periods, date(2024, 3, 15))
    assert idx0 == 0 and p0.accrual_start == date(2024, 3, 15)

    # E-03: settlement == coupon date 2025-09-15 -> period 3 (stepped up to 8%)
    idx3, p3 = current_period(periods, date(2025, 9, 15))
    assert idx3 == 3 and p3.coupon_rate == D("0.08")

    # E-18: record_date_days = 7 calendar days before pay_date 2026-03-15
    cfs_ex = cashflows_after(periods, date(2026, 3, 8), record_date_days=7)
    assert cfs_ex[0].pay_date == date(2026, 3, 15)
    assert cfs_ex[0].is_ex_coupon is True
    assert cfs_ex[0].coupon == Decimal(0)
    assert cfs_ex[1].coupon == Decimal("5")

    cfs_cum = cashflows_after(periods, date(2026, 3, 7), record_date_days=7)
    assert cfs_cum[0].is_ex_coupon is False
    assert cfs_cum[0].coupon == Decimal("4")

    # Settlement before issue / on maturity raises typed errors
    with pytest.raises(SettlementOutOfRange):
        current_period(periods, date(2024, 3, 14))
    with pytest.raises(SettlementOnOrAfterMaturity):
        current_period(periods, date(2027, 3, 15))


def test_E08_I13_holiday_month_crossing_and_collapsed_pay_dates(
    india_sample_calendar_2026: Calendar,
) -> None:
    """E-08/I-13: Month-end holiday respects MODIFIED_FOLLOWING; collapsed dates raise."""
    ts = _make_ts(
        issue_date="2025-07-31",
        maturity_date="2026-07-31",
        frequency=2,
        eom=True,
        bdc="MODIFIED_FOLLOWING",
    )
    periods = build_schedule(ts, india_sample_calendar_2026)
    # 2026-01-31 is Sat, 2026-01-30 is holiday -> MODIFIED_FOLLOWING lands on Thu 2026-01-29
    assert periods[0].accrual_end == date(2026, 1, 31)
    assert periods[0].pay_date == date(2026, 1, 29)
    assert india_sample_calendar_2026.is_business_day(periods[0].pay_date)

    # Adversarial collapsed payment dates: 2-day back stub on weekend with PRECEDING
    ts_collapse = _make_ts(
        issue_date="2025-03-14",
        maturity_date="2026-03-15",  # Sun -> PRECEDING Fri Mar 13; Mar 14 Sat -> Fri Mar 13
        frequency=1,
        stub="SHORT_BACK",
        bdc="PRECEDING",
    )
    with pytest.raises(InvalidTermSheet) as exc_col:
        build_schedule(ts_collapse, WEEKENDS_ONLY)
    assert exc_col.value.code == "COLLAPSED_PAYMENT_DATES"


@settings(derandomize=True, max_examples=120)
@given(
    issue=st.dates(min_value=date(2000, 1, 1), max_value=date(2030, 12, 31)),
    years=st.integers(min_value=1, max_value=40),
    extra_days=st.integers(min_value=0, max_value=180),
    frequency=st.sampled_from([0, 1, 2, 4, 12]),
    stub=st.sampled_from(list(Stub)),
    eom=st.booleans(),
    bdc=st.sampled_from(list(BDC)),
)
def test_I07_I13_property_random_term_sheets(
    issue: date,
    years: int,
    extra_days: int,
    frequency: int,
    stub: Stub,
    eom: bool,
    bdc: BDC,
) -> None:
    """Property (I-07, I-13): Random valid schedules conserve face, are contiguous, and valid BDs."""
    maturity = issue + timedelta(days=365 * years + extra_days)
    dc = DayCount.ACT_365F if frequency == 0 else DayCount.ACT_ACT_ICMA
    rate = Decimal(0) if frequency == 0 else Decimal("0.065")
    ts = TermSheet(
        isin_or_id="PROP-BOND",
        face=Decimal(100),
        issue_date=issue,
        maturity_date=maturity,
        coupon_rate=rate,
        frequency=frequency,
        day_count=dc,
        bdc=bdc,
        eom=eom,
        stub=stub,
    )
    try:
        periods = build_schedule(ts, WEEKENDS_ONLY)
    except InvalidTermSheet as exc:
        # Short back/front stubs of 1-2 days over a weekend can legitimately collapse pay dates
        assert exc.code == "COLLAPSED_PAYMENT_DATES"
        return

    assert len(periods) >= 1
    assert sum((p.principal_paid for p in periods), Decimal(0)) == ts.face

    for idx, p in enumerate(periods):
        assert p.coupon_amount >= Decimal(0)
        assert p.principal_paid >= Decimal(0)
        assert p.accrual_end > p.accrual_start
        if idx > 0:
            assert p.accrual_start == periods[idx - 1].accrual_end
            assert p.pay_date > periods[idx - 1].pay_date
        if bdc != BDC.UNADJUSTED:
            assert WEEKENDS_ONLY.is_business_day(p.pay_date)
        if bdc == BDC.MODIFIED_FOLLOWING and p.unadjusted_end is not None:
            assert p.pay_date.month == p.unadjusted_end.month


def test_E07_A1_icma_stub_adjust_accrual_uses_unadjusted_grid(
    weekends_only_calendar: Calendar,
) -> None:
    """E-07/A1: ICMA Rule 251 stub uses unadjusted dates when adjust_accrual=True and False."""
    common: dict[str, object] = {
        "issue_date": "2025-11-15",
        "maturity_date": "2026-07-31",
        "coupon_rate": "0.08",
        "frequency": 2,
        "day_count": "ACT_ACT_ICMA",
        "stub": "SHORT_FRONT",
        "bdc": "FOLLOWING",
        "eom": False,
    }
    with engine_context():
        expected_stub_coupon = Decimal(77) / (Decimal(2) * Decimal(184)) * Decimal(8)

    # adjust_accrual=True: accrual dates shift to Monday, but ICMA stub stays on unadjusted grid
    ts_adj = _make_ts(id="A1-ADJ", adjust_accrual=True, **common)
    p_adj = build_schedule(ts_adj, weekends_only_calendar)
    assert len(p_adj) == 2
    assert p_adj[0].accrual_start == date(2025, 11, 17)
    assert p_adj[0].accrual_end == date(2026, 2, 2)
    assert p_adj[0].unadjusted_start == date(2025, 11, 15)
    assert p_adj[0].unadjusted_end == date(2026, 1, 31)
    assert p_adj[0].coupon_amount == expected_stub_coupon
    assert p_adj[1].coupon_amount == Decimal(4)

    # adjust_accrual=False (default): unadjusted behaviour is identical and unchanged
    ts_unadj = _make_ts(id="A1-UNADJ", adjust_accrual=False, **common)
    p_unadj = build_schedule(ts_unadj, weekends_only_calendar)
    assert len(p_unadj) == 2
    assert p_unadj[0].accrual_start == date(2025, 11, 15)
    assert p_unadj[0].accrual_end == date(2026, 1, 31)
    assert p_unadj[0].pay_date == date(2026, 2, 2)
    assert p_unadj[0].coupon_amount == expected_stub_coupon
    assert p_unadj[1].coupon_amount == Decimal(4)


def test_E15_A2_step_up_adjust_accrual_uses_unadjusted_start(
    weekends_only_calendar: Calendar,
) -> None:
    """E-15/A2: Step-up lookup compares effective_from against unadjusted_start (D3)."""
    common: dict[str, object] = {
        "issue_date": "2025-01-31",
        "maturity_date": "2027-01-31",
        "coupon_rate": "0.06",
        "frequency": 2,
        "day_count": "ACT_ACT_ICMA",
        "bdc": "MODIFIED_FOLLOWING",
        "eom": False,
        "coupon_schedule": [CouponStep(effective_from=date(2026, 1, 31), rate=D("0.10"))],
    }

    # adjust_accrual=True: period 2 adjusts start 2026-01-31 (Sat) -> 2026-01-30 (Fri), still 10%
    ts_adj = _make_ts(id="A2-ADJ", adjust_accrual=True, **common)
    p_adj = build_schedule(ts_adj, weekends_only_calendar)
    assert len(p_adj) == 4
    assert p_adj[2].accrual_start == date(2026, 1, 30)
    assert p_adj[2].unadjusted_start == date(2026, 1, 31)
    assert p_adj[2].coupon_rate == D("0.10")
    assert p_adj[2].coupon_amount == Decimal("5")
    assert [p.coupon_amount for p in p_adj] == [Decimal("3"), Decimal("3"), Decimal("5"), Decimal("5")]

    # adjust_accrual=False (default): unadjusted behaviour unchanged
    ts_unadj = _make_ts(id="A2-UNADJ", adjust_accrual=False, **common)
    p_unadj = build_schedule(ts_unadj, weekends_only_calendar)
    assert len(p_unadj) == 4
    assert p_unadj[2].accrual_start == date(2026, 1, 31)
    assert p_unadj[2].coupon_rate == D("0.10")
    assert p_unadj[2].coupon_amount == Decimal("5")
    assert [p.coupon_amount for p in p_unadj] == [
        Decimal("3"),
        Decimal("3"),
        Decimal("5"),
        Decimal("5"),
    ]


def test_E14_B1_I14_amortization_fully_repaid_before_maturity_raises(
    weekends_only_calendar: Calendar,
) -> None:
    """E-14/B1/I-14: Pre-maturity amortization summing to >= 100 raises typed error."""
    # Exact 100% before maturity (repro)
    with pytest.raises(InvalidTermSheet) as exc_eq:
        _make_ts(
            id="B1-REPRO",
            issue_date="2024-03-15",
            maturity_date="2028-03-15",
            frequency=1,
            redemption="105",
            amortization=[
                AmortizationStep(date=date(2025, 3, 15), pct_of_original=D("50")),
                AmortizationStep(date=date(2026, 3, 15), pct_of_original=D("50")),
            ],
        )
    assert exc_eq.value.code == "AMORT_FULLY_REPAID_BEFORE_MATURITY"

    # > 100% before maturity
    with pytest.raises(InvalidTermSheet) as exc_gt:
        _make_ts(
            id="B1-OVER",
            issue_date="2024-03-15",
            maturity_date="2028-03-15",
            frequency=1,
            amortization=[
                AmortizationStep(date=date(2025, 3, 15), pct_of_original=D("60")),
                AmortizationStep(date=date(2026, 3, 15), pct_of_original=D("50")),
            ],
        )
    assert exc_gt.value.code == "AMORT_FULLY_REPAID_BEFORE_MATURITY"

    # Valid < 100% pre-maturity amortization still leaves positive maturity notional and premium
    ts_ok = _make_ts(
        id="B1-OK",
        issue_date="2024-03-15",
        maturity_date="2028-03-15",
        frequency=1,
        bdc="UNADJUSTED",
        redemption="105",
        amortization=[
            AmortizationStep(date=date(2025, 3, 15), pct_of_original=D("40")),
            AmortizationStep(date=date(2026, 3, 15), pct_of_original=D("50")),
        ],
    )
    periods = build_schedule(ts_ok, weekends_only_calendar)
    assert sum((p.principal_paid for p in periods), Decimal(0)) == Decimal(100)
    assert periods[-1].principal_paid == Decimal(10)
    assert periods[-1].redemption_premium == Decimal("0.5")


def test_E14_B2_I14_amortization_maturity_step_mismatch_raises(
    weekends_only_calendar: Calendar,
) -> None:
    """E-14/B2/I-14: Explicit maturity amortization step must equal 100 - sum(earlier) exactly."""
    # Under-specified maturity step (repro: 30 + 50 != 100)
    with pytest.raises(InvalidTermSheet) as exc_low:
        _make_ts(
            id="B2-REPRO-LOW",
            issue_date="2024-03-15",
            maturity_date="2026-03-15",
            frequency=2,
            amortization=[
                AmortizationStep(date=date(2025, 3, 15), pct_of_original=D("30")),
                AmortizationStep(date=date(2026, 3, 15), pct_of_original=D("50")),
            ],
        )
    assert exc_low.value.code == "AMORT_MATURITY_STEP_MISMATCH"

    # Over-specified maturity step (30 + 80 != 100)
    with pytest.raises(InvalidTermSheet) as exc_high:
        _make_ts(
            id="B2-OVER",
            issue_date="2024-03-15",
            maturity_date="2026-03-15",
            frequency=2,
            amortization=[
                AmortizationStep(date=date(2025, 3, 15), pct_of_original=D("30")),
                AmortizationStep(date=date(2026, 3, 15), pct_of_original=D("80")),
            ],
        )
    assert exc_high.value.code == "AMORT_MATURITY_STEP_MISMATCH"

    # Exact maturity step (30 + 70 == 100) is accepted and conserves face
    ts_exact = _make_ts(
        id="B2-EXACT",
        issue_date="2024-03-15",
        maturity_date="2026-03-15",
        frequency=2,
        bdc="UNADJUSTED",
        amortization=[
            AmortizationStep(date=date(2025, 3, 15), pct_of_original=D("30")),
            AmortizationStep(date=date(2026, 3, 15), pct_of_original=D("70")),
        ],
    )
    periods = build_schedule(ts_exact, weekends_only_calendar)
    assert periods[1].principal_paid == Decimal(30)
    assert periods[-1].principal_paid == Decimal(70)
    assert sum((p.principal_paid for p in periods), Decimal(0)) == Decimal(100)

