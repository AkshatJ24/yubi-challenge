"""Unit, edge-case, golden-vector, and property tests for the reference pricing engine.

Covers:
- I-02 (dirty == clean + accrued exact Decimal identity)
- I-03 (accrued bounds: 0 <= AI <= coupon_1, or -coupon_1 < AI <= 0 when ex-coupon)
- I-04 (par bond: y == coupon_rate on coupon date -> clean == 100)
- I-05 (monotonicity: price strictly decreasing in yield over [-f + eps, 10])
- I-14 (no silent failure: invalid yield / settlement on maturity raise typed errors)
- E-03 (settlement on coupon date -> accrued == 0)
- E-05 (settlement 1 day before maturity -> N=1 simple-interest path)
- E-06 (settlement on or after maturity -> SettlementOnOrAfterMaturity)
- E-09 (zero-coupon with f=0 and periodic zero-coupon structures)
- E-10, E-11, E-12 (negative yield down to -f+eps, yield == 0, very high yield 1000%)
- E-13 (coupon_rate == 0 with frequency > 0)
- E-15 (step-up coupon across settlement)
- E-18 (record-date / ex-coupon negative accrued)
- E-21 (18+ digit Decimal precision preserved)
"""

from __future__ import annotations

import json
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from tests.conftest import assert_dec_close

from bondengine.core.decimal_ctx import D, engine_context
from bondengine.core.enums import BDC, DayCount, Stub, YieldConv
from bondengine.core.errors import (
    InvalidTermSheet,
    SettlementOnOrAfterMaturity,
    YieldSolverError,
)
from bondengine.core.models import CouponStep, PriceRequest, TermSheet
from bondengine.dates.calendars import WEEKENDS_ONLY, Calendar
from bondengine.pricing import (
    PRESET_CONFIDENCE,
    PRESETS,
    accrued_interest,
    apply_preset,
    dirty_from_yield,
    discount_factor,
    price,
    price_from_yield,
)
from bondengine.pricing.reference import extract_pricing_terms
from bondengine.pricing.risk import bump_dv01, risk_measures
from bondengine.pricing.yieldsolver import yield_from_price
from bondengine.schedule.cashflows import icma_year_fraction_in_period
from bondengine.schedule.generator import build_schedule

_GOLDEN_PATH = Path(__file__).parent / "golden" / "golden_vectors.json"


def _load_golden() -> dict[str, list[dict[str, object]]]:
    return json.loads(_GOLDEN_PATH.read_text(encoding="utf-8"))  # type: ignore[no-any-return]


def _make_bond(**overrides: object) -> TermSheet:
    base: dict[str, object] = {
        "id": "REF-BOND-001",
        "face": "100",
        "issue_date": "2024-03-15",
        "maturity_date": "2029-03-15",
        "coupon_rate": "0.06",
        "frequency": 2,
        "day_count": "ACT_ACT_ICMA",
        "bdc": "UNADJUSTED",
        "eom": False,
        "stub": "SHORT_FRONT",
        "redemption": "100",
        "yield_convention": "PERIODIC",
    }
    base.update(overrides)
    return TermSheet.from_dict(base)


def test_presets_load_and_allow_overrides() -> None:
    """All named convention presets exist with confidence metadata and accept overrides."""
    expected_names = {
        "US_TREASURY",
        "US_CORP",
        "EUR_GOVT",
        "UK_GILT",
        "IN_GSEC",
        "IN_CORP_ACT365_ANNUAL",
    }
    assert set(PRESETS.keys()) == expected_names
    assert set(PRESET_CONFIDENCE.keys()) == expected_names

    ts = apply_preset(
        "US_TREASURY",
        {
            "id": "UST-5Y",
            "issue_date": "2024-03-15",
            "maturity_date": "2029-03-15",
            "coupon_rate": "0.045",
            "eom": False,  # override preset default True
        },
    )
    assert ts.day_count is DayCount.ACT_ACT_ICMA
    assert ts.frequency == 2
    assert ts.eom is False

    with pytest.raises(InvalidTermSheet) as exc_info:
        apply_preset("NO_SUCH_PRESET", {})
    assert exc_info.value.code == "UNKNOWN_PRESET"


def test_golden_hand_derived_vectors(weekends_only_calendar: Calendar) -> None:
    """Hand-calculated golden vectors match the reference engine to 1e-10."""
    data = _load_golden()
    for vec in data["hand_derived"]:
        ts = TermSheet.from_dict(vec["term_sheet"])  # type: ignore[arg-type]
        settlement = date.fromisoformat(str(vec["settlement"]))
        y = D(str(vec["yield"]))
        tol = str(vec["tolerance"])
        res = price_from_yield(ts, settlement, y, weekends_only_calendar)

        with engine_context():
            assert abs(res.dirty - (res.clean + res.accrued)) <= Decimal("1e-30")  # I-02
        if "expected_clean" in vec:
            assert_dec_close(res.clean, str(vec["expected_clean"]), tol=tol)
        if "expected_dirty" in vec:
            assert_dec_close(res.dirty, str(vec["expected_dirty"]), tol=tol)
        if "expected_accrued" in vec:
            assert_dec_close(res.accrued, str(vec["expected_accrued"]), tol=tol)


# UNVERIFIED: confirm with QuantLib/Excel
@pytest.mark.xfail(strict=False, reason="UNVERIFIED: confirm Excel doc example with QuantLib/Excel")
def test_golden_excel_doc_price_unverified(weekends_only_calendar: Calendar) -> None:
    """Published Excel PRICE documentation vector (marked UNVERIFIED until confirmed)."""
    vec = _load_golden()["excel_doc_unverified"][0]
    ts = TermSheet.from_dict(vec["term_sheet"])  # type: ignore[arg-type]
    settlement = date.fromisoformat(str(vec["settlement"]))
    y = D(str(vec["yield"]))
    res = price_from_yield(ts, settlement, y, weekends_only_calendar)
    assert_dec_close(res.clean, str(vec["expected_clean"]), tol=str(vec["tolerance"]))


@pytest.mark.parametrize(
    ("day_count", "frequency"),
    [
        (DayCount.ACT_ACT_ICMA, 1),
        (DayCount.ACT_ACT_ICMA, 2),
        (DayCount.ACT_ACT_ICMA, 4),
        (DayCount.THIRTY_360_US, 2),
        (DayCount.THIRTY_E_360, 2),
    ],
)
def test_I04_I02_E03_par_bond_on_coupon_date_prices_at_100(
    day_count: DayCount,
    frequency: int,
    weekends_only_calendar: Calendar,
) -> None:
    """I-04/I-02/E-03: Regular bond with y == coupon_rate on coupon date yields clean == 100."""
    ts = _make_bond(
        day_count=day_count.value,
        frequency=frequency,
        coupon_rate="0.06",
    )
    res = price_from_yield(ts, date(2026, 3, 15), D("0.06"), weekends_only_calendar)
    assert res.accrued == Decimal(0)
    with engine_context():
        assert abs(res.dirty - (res.clean + res.accrued)) <= Decimal("1e-30")
    assert_dec_close(res.clean, "100", tol="1e-28")


def test_E05_last_period_simple_interest_exact_rational(
    weekends_only_calendar: Calendar,
) -> None:
    """E-05: 1 day before maturity uses exact simple-interest money-market formula."""
    ts = _make_bond(
        issue_date="2025-03-15",
        maturity_date="2026-03-15",
        coupon_rate="0.06",
        frequency=2,
        day_count="ACT_ACT_ICMA",
    )
    res = price_from_yield(ts, date(2026, 3, 14), D("0.05"), weekends_only_calendar)
    with engine_context():
        expected_dirty = Decimal(745720) / Decimal(7241)
        expected_ai = Decimal(540) / Decimal(181)
        expected_clean = expected_dirty - expected_ai
    assert_dec_close(res.dirty, expected_dirty, tol="1e-30")
    assert_dec_close(res.accrued, expected_ai, tol="1e-30")
    assert_dec_close(res.clean, expected_clean, tol="1e-30")
    with engine_context():
        assert abs(res.dirty - (res.clean + res.accrued)) <= Decimal("1e-30")


def test_E06_settlement_on_or_after_maturity_raises_I14(
    weekends_only_calendar: Calendar,
) -> None:
    """E-06/I-14: Settlement on or after maturity raises SettlementOnOrAfterMaturity."""
    ts = _make_bond()
    for bad_s in (date(2029, 3, 15), date(2029, 3, 16)):
        with pytest.raises(SettlementOnOrAfterMaturity):
            price_from_yield(ts, bad_s, D("0.05"), weekends_only_calendar)


def test_E09_E13_zero_coupon_and_periodic_zero_rate(
    weekends_only_calendar: Calendar,
) -> None:
    """E-09/E-13: f=0 uses ANNUAL ACT/365F; f>0 with rate=0 matches R/(1+y/f)^{f*t} on grid."""
    # f = 0 zero-coupon
    ts_z0 = _make_bond(
        coupon_rate="0",
        frequency=0,
        day_count="ACT_365F",
        redemption="105",
    )
    s = date(2025, 3, 15)
    y = D("0.07")
    res0 = price_from_yield(ts_z0, s, y, weekends_only_calendar)
    with engine_context():
        t_act = Decimal((date(2029, 3, 15) - s).days) / Decimal(365)
        expected_p0 = Decimal(105) / ((Decimal(1) + y) ** t_act)
    assert res0.accrued == Decimal(0)
    assert_dec_close(res0.dirty, expected_p0, tol="1e-28")

    # E-09 / E-13: f in {1, 2, 4, 12} with coupon_rate == 0 on regular coupon date
    for freq in (1, 2, 4, 12):
        ts_zf = _make_bond(
            coupon_rate="0",
            frequency=freq,
            day_count="ACT_ACT_ICMA",
            redemption="100",
        )
        res_f = price_from_yield(ts_zf, s, y, weekends_only_calendar)
        n_periods = 4 * freq
        with engine_context():
            expected_pf = Decimal(100) / ((Decimal(1) + y / Decimal(freq)) ** n_periods)
        assert_dec_close(res_f.dirty, expected_pf, tol="1e-28")


def test_E10_E11_E12_extreme_and_invalid_yields(
    weekends_only_calendar: Calendar,
) -> None:
    """E-10/E-11/E-12: Negative yields, y == 0 exact, 1000% yield, and y/f <= -1 error."""
    ts = _make_bond(coupon_rate="0.06", frequency=2)
    sched = build_schedule(ts, weekends_only_calendar)
    s = date(2026, 3, 15)  # 6 remaining semiannual periods

    # E-11: y == 0 exactly equals sum of undiscounted cash flows = 6*3 + 100 = 118
    p_zero = dirty_from_yield(ts, sched, s, Decimal(0))
    assert p_zero == Decimal(118)

    # E-10: negative yield near lower bound (-f + eps = -1.9)
    p_neg = dirty_from_yield(ts, sched, s, D("-1.5"))
    assert p_neg > p_zero

    # E-12: very high yield (1000% = 10.0)
    p_high = dirty_from_yield(ts, sched, s, D("10"))
    assert Decimal(0) < p_high < p_zero

    # Domain violation y/f <= -1 raises YieldSolverError(INVALID_YIELD), not Decimal error
    for bad_y in (D("-2"), D("-2.5")):
        with pytest.raises(YieldSolverError) as exc_info:
            dirty_from_yield(ts, sched, s, bad_y)
        assert exc_info.value.code == "INVALID_YIELD"

    with pytest.raises(YieldSolverError) as exc_df:
        discount_factor(D("-1"), Decimal(1), 1, YieldConv.ANNUAL)
    assert exc_df.value.code == "INVALID_YIELD"


def test_I03_E18_record_date_ex_coupon_accrued_and_price(
    weekends_only_calendar: Calendar,
) -> None:
    """I-03/E-18: Ex-coupon settlement produces negative accrued and drops period-1 coupon."""
    ts = _make_bond(
        issue_date="2024-03-15",
        maturity_date="2027-03-15",
        coupon_rate="0.08",
        frequency=2,
        record_date_days=7,
    )
    sched = build_schedule(ts, weekends_only_calendar)
    # 5 days before 2026-03-15 -> inside 7-day record window
    s_ex = date(2026, 3, 10)
    res_ex = price_from_yield(ts, s_ex, D("0.07"), weekends_only_calendar)
    assert Decimal(-4) < res_ex.accrued <= Decimal(0)
    assert res_ex.cashflows[0].is_ex_coupon is True
    assert res_ex.cashflows[0].coupon == Decimal(0)
    with engine_context():
        assert abs(res_ex.dirty - (res_ex.clean + res_ex.accrued)) <= Decimal("1e-30")

    # 8 days before 2026-03-15 -> cum-coupon
    s_cum = date(2026, 3, 7)
    ai_cum = accrued_interest(ts, sched, s_cum)
    assert Decimal(0) <= ai_cum <= Decimal(4)


def test_E15_E21_step_up_and_high_precision_decimal_input(
    weekends_only_calendar: Calendar,
) -> None:
    """E-15/E-21: Step-up changes cash flows across settlement; 20-digit yield preserved."""
    ts = _make_bond(
        issue_date="2024-03-15",
        maturity_date="2028-03-15",
        coupon_rate="0.05",
        frequency=2,
        coupon_schedule=[CouponStep(effective_from=date(2026, 3, 15), rate=D("0.09"))],
    )
    y_hi_prec = D("0.061234567890123456789")
    req = PriceRequest(term_sheet=ts, settlement=date(2026, 3, 15), yield_=y_hi_prec)
    res = price(req, weekends_only_calendar)
    assert res.ytm == y_hi_prec
    assert res.cashflows[0].coupon == Decimal("4.5")
    with engine_context():
        assert abs(res.dirty - (res.clean + res.accrued)) <= Decimal("1e-30")


def test_all_four_yield_conventions_produce_distinct_positive_prices(
    weekends_only_calendar: Calendar,
) -> None:
    """PERIODIC, ANNUAL, CONTINUOUS, and SIMPLE all price cleanly and respect I-02."""
    s = date(2025, 6, 15)
    y = D("0.06")
    prices: dict[YieldConv, Decimal] = {}
    for mode in YieldConv:
        ts = _make_bond(yield_convention=mode.value)
        res = price_from_yield(ts, s, y, weekends_only_calendar)
        assert res.dirty > Decimal(0)
        with engine_context():
            assert abs(res.dirty - (res.clean + res.accrued)) <= Decimal("1e-30")
        prices[mode] = res.dirty
    # At positive yield, continuous discounting is strongest -> lowest price
    assert prices[YieldConv.CONTINUOUS] < prices[YieldConv.PERIODIC] < prices[YieldConv.ANNUAL]


@settings(derandomize=True, max_examples=100)
@given(
    coupon_bps=st.integers(min_value=0, max_value=1500),
    y1_bps=st.integers(min_value=-9000, max_value=50000),
    delta_bps=st.integers(min_value=1, max_value=50000),
    freq=st.sampled_from([1, 2, 4, 12]),
    settle_offset=st.integers(min_value=0, max_value=1000),
)
def test_I05_property_price_strictly_decreasing_in_yield(
    coupon_bps: int,
    y1_bps: int,
    delta_bps: int,
    freq: int,
    settle_offset: int,
) -> None:
    """I-05: Dirty price is strictly decreasing in yield across [-f + eps, 10]."""
    y1 = Decimal(y1_bps) / Decimal(10000)
    y2 = y1 + Decimal(delta_bps) / Decimal(10000)
    # Keep within valid domain (-freq + 0.05, 10]
    if y1 <= -Decimal(freq) + Decimal("0.05") or y2 > Decimal(10):
        return
    ts = _make_bond(
        issue_date="2024-03-15",
        maturity_date="2029-03-15",
        coupon_rate=str(Decimal(coupon_bps) / Decimal(10000)),
        frequency=freq,
    )
    sched = build_schedule(ts, WEEKENDS_ONLY)
    s = date(2024, 3, 15) + timedelta(days=settle_offset)
    p1 = dirty_from_yield(ts, sched, s, y1)
    p2 = dirty_from_yield(ts, sched, s, y2)
    assert p1 > p2


def test_E10_E11_E12_exact_closed_form_extremes_and_all_yield_modes(
    weekends_only_calendar: Calendar,
) -> None:
    """E-10/E-11/E-12: Exact rational prices at y=-1.5, 0, 10 and across all 4 YieldConv modes."""
    # 6 remaining semiannual periods (3, 3, 3, 3, 3, 103) at s=2026-03-15
    ts_6p = TermSheet.from_dict(
        {
            "id": "EXACT-EXTREME",
            "face": "1000",  # non-100 face to test per-100 normalization simultaneously
            "issue_date": "2024-03-15",
            "maturity_date": "2029-03-15",
            "coupon_rate": "0.06",
            "frequency": 2,
            "day_count": "ACT_ACT_ICMA",
            "bdc": "UNADJUSTED",
        }
    )
    sched_6p = build_schedule(ts_6p, weekends_only_calendar)
    s_6p = date(2026, 3, 15)

    # y = -1.5 => 1 + y/2 = 1/4 => P = 3*(4+16+64+256+1024+4096) + 100*4096 = 425980
    assert dirty_from_yield(ts_6p, sched_6p, s_6p, D("-1.5")) == Decimal(425980)
    # y = 0 => P = 118 exactly
    assert dirty_from_yield(ts_6p, sched_6p, s_6p, Decimal(0)) == Decimal(118)
    # y = 10 => 1 + y/2 = 6 => P = 28093 / 46656 exactly
    with engine_context():
        expected_p10 = Decimal(28093) / Decimal(46656)
    assert_dec_close(dirty_from_yield(ts_6p, sched_6p, s_6p, D("10")), expected_p10, tol="1e-30")

    # 2y annual ACT_365F (non-leap 2025->2027 => t1=1, t2=2 exactly), c=6%, y=5%
    results: dict[YieldConv, Decimal] = {}
    for mode in YieldConv:
        ts_m = TermSheet.from_dict(
            {
                "id": f"MODE-{mode.value}",
                "face": "500",
                "issue_date": "2025-03-15",
                "maturity_date": "2027-03-15",
                "coupon_rate": "0.06",
                "frequency": 1,
                "day_count": "ACT_365F",
                "bdc": "UNADJUSTED",
                "yield_convention": mode.value,
            }
        )
        res = price_from_yield(ts_m, date(2025, 3, 15), D("0.05"), weekends_only_calendar)
        results[mode] = res.dirty

    with engine_context():
        exp_ann = Decimal(44920) / Decimal(441)
        exp_simp = Decimal(7860) / Decimal(77)
        exp_cont = Decimal(6) * D("-0.05").exp() + Decimal(106) * D("-0.10").exp()
    assert_dec_close(results[YieldConv.PERIODIC], exp_ann, tol="1e-30")
    assert_dec_close(results[YieldConv.ANNUAL], exp_ann, tol="1e-30")
    assert_dec_close(results[YieldConv.SIMPLE], exp_simp, tol="1e-30")
    assert_dec_close(results[YieldConv.CONTINUOUS], exp_cont, tol="1e-30")
    assert results[YieldConv.CONTINUOUS] < results[YieldConv.ANNUAL] < results[YieldConv.SIMPLE]


@settings(derandomize=True, max_examples=120)
@given(
    mode=st.sampled_from(list(YieldConv)),
    freq=st.sampled_from([0, 1, 2, 4, 12]),
    is_final_period=st.booleans(),
    frac_lo=st.floats(min_value=0.02, max_value=0.85, allow_nan=False, allow_infinity=False),
    frac_span=st.floats(min_value=0.01, max_value=0.14, allow_nan=False, allow_infinity=False),
)
def test_I05_property_strict_monotonicity_all_modes_and_full_domain(
    mode: YieldConv,
    freq: int,
    is_final_period: bool,
    frac_lo: float,
    frac_span: float,
) -> None:
    """I-05: Strict monotonicity over full valid domain across all 4 modes, f=0, and N=1."""
    issue = date(2024, 3, 15)
    maturity = date(2024, 9, 15) if is_final_period else date(2029, 3, 15)
    settlement = date(2024, 6, 15)
    coupon = "0" if freq == 0 else "0.07"
    dc = DayCount.ACT_365F if freq == 0 else DayCount.ACT_ACT_ICMA

    ts = TermSheet(
        isin_or_id="MONO-PROP",
        face=Decimal(100),
        issue_date=issue,
        maturity_date=maturity,
        coupon_rate=D(coupon),
        frequency=freq,
        day_count=dc,
        yield_convention=mode,
    )
    sched = build_schedule(ts, WEEKENDS_ONLY)
    eff_mode = YieldConv.ANNUAL if (freq == 0 and mode == YieldConv.PERIODIC) else mode
    if eff_mode == YieldConv.PERIODIC:
        lo_bound = Decimal(-freq) + Decimal("0.05")
    elif eff_mode == YieldConv.ANNUAL:
        lo_bound = Decimal("-0.95")
    elif eff_mode == YieldConv.SIMPLE:
        t_max = Decimal((maturity - settlement).days) / Decimal(365)
        lo_bound = (-Decimal(1) / t_max) + Decimal("0.05")
    else:
        lo_bound = Decimal("-2")
    hi_bound = Decimal(10)

    # Convert strategy floats to exact decimal strings before entering Decimal math
    f1 = D(f"{frac_lo:.6f}")
    f2 = D(f"{frac_lo + frac_span:.6f}")
    with engine_context():
        y1 = lo_bound + f1 * (hi_bound - lo_bound)
        y2 = lo_bound + f2 * (hi_bound - lo_bound)

    assert dirty_from_yield(ts, sched, settlement, y1) > dirty_from_yield(ts, sched, settlement, y2)


def test_E07_T1_short_back_stub_icma_simple_interest_exact(
    weekends_only_calendar: Calendar,
) -> None:
    """E-07/T1: Short back stub par bond prices to exact 100.0 (not 97.3244)."""
    ts = _make_bond(
        id="T1-SHORT-BACK",
        issue_date="2024-03-15",
        maturity_date="2024-05-10",
        coupon_rate="0.08",
        frequency=2,
        day_count="ACT_ACT_ICMA",
        stub="SHORT_BACK",
        bdc="UNADJUSTED",
    )
    sched = build_schedule(ts, weekends_only_calendar)
    s = date(2024, 3, 15)
    y = D("0.08")
    terms = extract_pricing_terms(ts, sched, s)
    res = price_from_yield(ts, s, y, weekends_only_calendar, schedule=sched)

    with engine_context():
        yf = Decimal(56) / (Decimal(2) * Decimal(184))
        w = Decimal(2) * yf
        t_rem_expected = w / Decimal(2)
        coupon_expected = Decimal(100) * y * yf
        dirty_expected = (Decimal(100) + coupon_expected) / (Decimal(1) + w * y / Decimal(2))

    assert terms.effective_mode is YieldConv.SIMPLE
    assert_dec_close(terms.taus[0], t_rem_expected, tol="1e-30")
    assert res.accrued == Decimal(0)
    assert_dec_close(res.dirty, dirty_expected, tol="1e-30")
    assert_dec_close(res.dirty, Decimal(100), tol="1e-30")
    assert_dec_close(res.clean, Decimal(100), tol="1e-30")


def test_E07_T2_long_front_stub_icma_accrued_and_dirty_exact(
    weekends_only_calendar: Calendar,
) -> None:
    """E-07/T2: Long front stub accrued is exact 10/7 (not 1.4171) and w == 1 at quasi boundary."""
    ts = _make_bond(
        id="T2-LONG-FRONT",
        issue_date="2024-01-10",
        maturity_date="2026-03-15",
        coupon_rate="0.08",
        frequency=2,
        day_count="ACT_ACT_ICMA",
        stub="LONG_FRONT",
        bdc="UNADJUSTED",
    )
    sched = build_schedule(ts, weekends_only_calendar)
    s = date(2024, 3, 15)
    y = D("0.08")
    terms = extract_pricing_terms(ts, sched, s)
    res = price_from_yield(ts, s, y, weekends_only_calendar, schedule=sched)

    # Verify helper exactness and additivity on the stub period
    p0 = sched[0]
    y_part1 = icma_year_fraction_in_period(ts, p0, date(2024, 1, 10), s)
    y_part2 = icma_year_fraction_in_period(ts, p0, s, date(2024, 9, 15))
    y_full = icma_year_fraction_in_period(ts, p0, date(2024, 1, 10), date(2024, 9, 15))
    with engine_context():
        assert abs((y_part1 + y_part2) - y_full) <= Decimal("1e-32")
        expected_ai = Decimal(10) / Decimal(7)
        expected_dirty = Decimal(9225) / Decimal(91)
        expected_clean = Decimal(9095) / Decimal(91)

    assert terms.taus == (Decimal(1), Decimal(2), Decimal(3), Decimal(4))
    assert_dec_close(res.accrued, expected_ai, tol="1e-30")
    assert_dec_close(res.dirty, expected_dirty, tol="1e-30")
    assert_dec_close(res.clean, expected_clean, tol="1e-30")


def test_E07_T3_T4_stub_boundaries_long_back_compounding_and_regular_regression(
    weekends_only_calendar: Calendar,
) -> None:
    """E-07/T3/T4: Stub start/end boundaries, N=1 w>1 compounding, and regular period parity."""
    # T4a: Long front stub at start (AI=0, w=247/182) and 1 day before end (w=1/184)
    ts_lf = _make_bond(
        id="T4-LF",
        issue_date="2024-01-10",
        maturity_date="2026-03-15",
        coupon_rate="0.08",
        frequency=2,
        day_count="ACT_ACT_ICMA",
        stub="LONG_FRONT",
        bdc="UNADJUSTED",
    )
    sched_lf = build_schedule(ts_lf, weekends_only_calendar)
    terms_start = extract_pricing_terms(ts_lf, sched_lf, date(2024, 1, 10))
    terms_end_m1 = extract_pricing_terms(ts_lf, sched_lf, date(2024, 9, 14))
    with engine_context():
        assert terms_start.accrued == Decimal(0)
        assert_dec_close(terms_start.taus[0], Decimal(247) / Decimal(182), tol="1e-30")
        assert_dec_close(terms_end_m1.taus[0], Decimal(1) / Decimal(184), tol="1e-30")

    # T4b: Long back stub N=1 uses PERIODIC compounding when w > 1, SIMPLE when w <= 1
    ts_lb = _make_bond(
        id="T4-LB",
        issue_date="2024-03-15",
        maturity_date="2025-05-10",
        coupon_rate="0.08",
        frequency=2,
        day_count="ACT_ACT_ICMA",
        stub="LONG_BACK",
        bdc="UNADJUSTED",
    )
    sched_lb = build_schedule(ts_lb, weekends_only_calendar)
    s_lb_start = date(2024, 9, 15)  # start of final LONG_BACK stub, N=1, w = 30/23 > 1
    terms_lb_start = extract_pricing_terms(ts_lb, sched_lb, s_lb_start)
    assert len(terms_lb_start.cfs_per_100) == 1
    assert terms_lb_start.effective_mode is YieldConv.PERIODIC
    assert terms_lb_start.accrued == Decimal(0)
    with engine_context():
        w_lb = Decimal(30) / Decimal(23)
        assert_dec_close(terms_lb_start.taus[0], w_lb, tol="1e-30")
        cf_lb = Decimal(100) + Decimal(100) * Decimal("0.08") * (Decimal(15) / Decimal(23))
        expected_lb_dirty = cf_lb / (Decimal("1.04") ** w_lb)
    res_lb = price_from_yield(ts_lb, s_lb_start, D("0.08"), weekends_only_calendar, schedule=sched_lb)
    assert_dec_close(res_lb.dirty, expected_lb_dirty, tol="1e-30")

    # 1 day before maturity on the same LONG_BACK stub: w = 1/184 <= 1 -> SIMPLE
    terms_lb_end = extract_pricing_terms(ts_lb, sched_lb, date(2025, 5, 9))
    assert terms_lb_end.effective_mode is YieldConv.SIMPLE
    with engine_context():
        assert_dec_close(terms_lb_end.taus[0], Decimal(1) / Decimal(368), tol="1e-30")

    # T3: Regular-period bond retains exact w = 1 - a and bit-identical accrued/dirty
    ts_reg = _make_bond(
        id="T3-REG",
        issue_date="2024-03-15",
        maturity_date="2026-03-15",
        coupon_rate="0.06",
        frequency=2,
        day_count="ACT_ACT_ICMA",
        bdc="UNADJUSTED",
    )
    sched_reg = build_schedule(ts_reg, weekends_only_calendar)
    terms_reg = extract_pricing_terms(ts_reg, sched_reg, date(2024, 5, 15))
    with engine_context():
        expected_w = Decimal(1) - Decimal(61) / Decimal(184)
        expected_w1 = expected_w + Decimal(1)
    assert terms_reg.taus[0] == expected_w
    assert terms_reg.taus[1] == expected_w1


@settings(derandomize=True, max_examples=80, deadline=None)
@given(
    stub=st.sampled_from(list(Stub)),
    day_count=st.sampled_from(
        [DayCount.ACT_ACT_ICMA, DayCount.THIRTY_360_US, DayCount.ACT_365F]
    ),
    frequency=st.sampled_from([1, 2, 4]),
    yield_conv=st.sampled_from(list(YieldConv)),
    coupon_bps=st.integers(min_value=100, max_value=1000),
    yield_bps=st.integers(min_value=0, max_value=1500),
    issue_year=st.integers(min_value=2021, max_value=2025),
    issue_month=st.integers(min_value=1, max_value=12),
    issue_day=st.integers(min_value=1, max_value=25),
    years=st.integers(min_value=1, max_value=6),
    stub_extra_days=st.integers(min_value=15, max_value=75),
)
def test_I01_I02_I05_I09_E07_property_random_stub_bonds_and_continuity(
    stub: Stub,
    day_count: DayCount,
    frequency: int,
    yield_conv: YieldConv,
    coupon_bps: int,
    yield_bps: int,
    issue_year: int,
    issue_month: int,
    issue_day: int,
    years: int,
    stub_extra_days: int,
) -> None:
    """I-01/I-02/I-05/I-09/E-07: Stub bonds satisfy all invariants and 1-day dirty continuity."""
    issue = date(issue_year, issue_month, issue_day)
    maturity = date(issue_year + years, issue_month, issue_day) + timedelta(days=stub_extra_days)
    with engine_context():
        y = Decimal(yield_bps) / Decimal(10000)
        coupon_rate = Decimal(coupon_bps) / Decimal(10000)
        y_hi = y + D("0.01")

    ts = TermSheet(
        isin_or_id="STUB-PROP",
        face=Decimal(100),
        issue_date=issue,
        maturity_date=maturity,
        coupon_rate=coupon_rate,
        frequency=frequency,
        day_count=day_count,
        bdc=BDC.UNADJUSTED,
        eom=False,
        stub=stub,
        yield_convention=yield_conv,
    )
    sched = build_schedule(ts, WEEKENDS_ONLY)
    stub_period = sched[0] if stub in (Stub.SHORT_FRONT, Stub.LONG_FRONT) else sched[-1]
    assert stub_period.is_stub is True

    s0 = stub_period.accrual_start
    s1 = s0 + timedelta(days=1)

    res0 = price_from_yield(ts, s0, y, WEEKENDS_ONLY, schedule=sched)
    res1 = price_from_yield(ts, s1, y, WEEKENDS_ONLY, schedule=sched)

    # Continuity: dirty(stub_start) vs dirty(stub_start + 1 day) must differ by < 0.05 per 100
    with engine_context():
        assert abs(res1.dirty - res0.dirty) < Decimal("0.05")

    # I-02: dirty == clean + accrued
    with engine_context():
        assert abs(res0.dirty - (res0.clean + res0.accrued)) <= Decimal("1e-30")
        assert abs(res1.dirty - (res1.clean + res1.accrued)) <= Decimal("1e-30")

    # I-01: price -> yield -> price round-trip at stub_start + 1 day (non-zero accrued)
    y_solved, _ = yield_from_price(ts, sched, s1, res1.dirty)
    p_back = dirty_from_yield(ts, sched, s1, y_solved)
    assert_dec_close(y_solved, y, tol="1e-10")
    assert_dec_close(p_back, res1.dirty, tol="1e-10")

    # I-05: strictly decreasing in yield
    p_higher_y = dirty_from_yield(ts, sched, s1, y_hi)
    assert res1.dirty > p_higher_y

    # I-09: analytic DV01 matches 1bp bump-and-reprice across all four YieldConv modes
    analytic = risk_measures(ts, sched, s1, y)["dv01"]
    fd = bump_dv01(ts, sched, s1, y)
    with engine_context():
        rel_err = abs(analytic - fd) / max(analytic, Decimal("1e-12"))
    assert rel_err <= Decimal("1e-6")

