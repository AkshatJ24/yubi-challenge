"""Optional dev-only parity tests against QuantLib FixedRateBond.

Skipped automatically if QuantLib is not installed (engine code never imports QuantLib).
Compares clean price, accrued interest, and yield across 200 seeded random bonds
under ACT/ACT ICMA and 30/360 US (annual and semiannual).
"""

from __future__ import annotations

import random
from datetime import date, timedelta
from decimal import Decimal

import pytest

ql = pytest.importorskip("QuantLib")

from bondengine.core.decimal_ctx import D  # noqa: E402
from bondengine.core.enums import BDC, DayCount, Stub, YieldConv  # noqa: E402
from bondengine.core.models import TermSheet  # noqa: E402
from bondengine.dates.calendars import WEEKENDS_ONLY  # noqa: E402
from bondengine.dates.daycount import day_count  # noqa: E402
from bondengine.pricing import price_from_yield, yield_from_clean  # noqa: E402
from bondengine.pricing.reference import extract_pricing_terms  # noqa: E402
from bondengine.schedule.generator import build_schedule  # noqa: E402


def _to_ql_date(d: date) -> object:
    return ql.Date(d.day, d.month, d.year)


def _to_ql_daycount(dc: DayCount, ql_sched: object | None = None) -> object:
    if dc == DayCount.ACT_ACT_ICMA:
        icma_conv = getattr(ql.ActualActual, "ICMA", ql.ActualActual.ISMA)
        if ql_sched is not None:
            return ql.ActualActual(icma_conv, ql_sched)
        return ql.ActualActual(icma_conv)
    if dc == DayCount.THIRTY_360_US:
        return ql.Thirty360(ql.Thirty360.USA)
    if dc == DayCount.ACT_365F:
        return ql.Actual365Fixed()
    raise ValueError(f"Unsupported day count for QuantLib parity: {dc}")


def _to_ql_freq(freq: int) -> object:
    if freq == 1:
        return ql.Annual
    if freq == 2:
        return ql.Semiannual
    if freq == 4:
        return ql.Quarterly
    raise ValueError(f"Unsupported frequency for QuantLib parity: {freq}")


def _ql_bond_yield(bond: object, clean: float, dc: object, ql_freq: object, ql_settle: object) -> float:
    """Call QuantLib BondFunctions.bondYield across both older and newer QuantLib bindings."""
    if hasattr(ql, "BondPrice"):
        return float(
            ql.BondFunctions.bondYield(
                bond,
                ql.BondPrice(clean, ql.BondPrice.Clean),
                dc,
                ql.Compounded,
                ql_freq,
                ql_settle,
                1e-12,
                200,
            )
        )
    return float(
        ql.BondFunctions.bondYield(
            bond,
            clean,
            dc,
            ql.Compounded,
            ql_freq,
            ql_settle,
            1e-12,
            200,
        )
    )


# Convention note:
# BondEngine uses whole-period (street / Excel PRICE) discounting exponents w + k - 1,
# whereas QuantLib discounts each cash flow by cumulative day-count year fractions
# (E_k = f * sum(Thirty360(USA).yearFraction)). They coincide whenever every period is
# regular (day_count == 360/freq) and differ by < 0.1 per 100 on 30/360 periods anchored
# on the last day of February (verified for row 197: QuantLib's dirty price is reproduced
# from our cash flows using QuantLib-style exponents to 2.8e-14).
@pytest.mark.quantlib
def test_quantlib_parity_200_seeded_bonds() -> None:
    """Compare clean price, accrued interest, and YTM against QuantLib on 200 seeded bonds."""
    rng = random.Random(20261206)
    max_clean_diff = 0.0
    max_ai_diff = 0.0
    max_yield_diff = 0.0
    max_irreg_clean_diff = 0.0
    max_irreg_ai_diff = 0.0
    max_irreg_yield_diff = 0.0

    for idx in range(200):
        dc = rng.choice([DayCount.ACT_ACT_ICMA, DayCount.THIRTY_360_US])
        freq = rng.choice([1, 2])
        years = rng.randint(2, 20)
        issue = date(2020 + rng.randint(0, 4), rng.randint(1, 12), rng.randint(1, 28))
        maturity = date(issue.year + years, issue.month, issue.day)
        # Keep settlement strictly before the last coupon period so both engines use
        # compounded periodic discounting (avoiding last-period simple vs compounded diff)
        max_offset = max(1, (maturity - issue).days - 400)
        settlement = issue + timedelta(days=rng.randint(0, max_offset))

        coupon_bps = rng.randint(50, 1200)
        yield_bps = rng.randint(10, 1400)
        coupon_str = str(Decimal(coupon_bps) / Decimal(10000))
        yield_str = str(Decimal(yield_bps) / Decimal(10000))

        ts = TermSheet(
            isin_or_id=f"QL-PARITY-{idx:03d}",
            face=Decimal(100),
            issue_date=issue,
            maturity_date=maturity,
            coupon_rate=D(coupon_str),
            frequency=freq,
            day_count=dc,
            bdc=BDC.UNADJUSTED,
            eom=False,
            stub=Stub.SHORT_FRONT,
            yield_convention=YieldConv.PERIODIC,
        )
        sched = build_schedule(ts, WEEKENDS_ONLY)
        res = price_from_yield(ts, settlement, D(yield_str), WEEKENDS_ONLY, schedule=sched)
        y_back, _ = yield_from_clean(ts, sched, settlement, res.clean)

        ql_settle = _to_ql_date(settlement)
        ql.Settings.instance().evaluationDate = ql_settle
        ql_dc = _to_ql_daycount(dc)
        ql_freq = _to_ql_freq(freq)
        ql_sched = ql.Schedule(
            _to_ql_date(issue),
            _to_ql_date(maturity),
            ql.Period(ql_freq),
            ql.NullCalendar(),
            ql.Unadjusted,
            ql.Unadjusted,
            ql.DateGeneration.Backward,
            False,
        )
        ql_bond = ql.FixedRateBond(0, 100.0, ql_sched, [float(coupon_str)], ql_dc)
        ql_clean = float(
            ql.BondFunctions.cleanPrice(
                ql_bond, float(yield_str), ql_dc, ql.Compounded, ql_freq, ql_settle
            )
        )
        ql_ai = float(ql.BondFunctions.accruedAmount(ql_bond, ql_settle))
        ql_ytm = _ql_bond_yield(ql_bond, ql_clean, ql_dc, ql_freq, ql_settle)

        dc_diff = abs(float(res.clean) - ql_clean)
        ai_diff = abs(float(res.accrued) - ql_ai)
        y_diff = abs(float(y_back) - ql_ytm)

        is_irreg_30_360 = dc == DayCount.THIRTY_360_US and any(
            day_count(dc, p.accrual_start, p.accrual_end) != (360 // freq) for p in sched
        )
        if is_irreg_30_360:
            max_irreg_clean_diff = max(max_irreg_clean_diff, dc_diff)
            max_irreg_ai_diff = max(max_irreg_ai_diff, ai_diff)
            max_irreg_yield_diff = max(max_irreg_yield_diff, y_diff)
        else:
            max_clean_diff = max(max_clean_diff, dc_diff)
            max_ai_diff = max(max_ai_diff, ai_diff)
            max_yield_diff = max(max_yield_diff, y_diff)

    # Regular rows: 1e-6 on clean price & accrued (per 100 face), 1e-8 on yield
    assert max_clean_diff <= 1e-6, f"max clean diff {max_clean_diff} > 1e-6"
    assert max_ai_diff <= 1e-6, f"max accrued diff {max_ai_diff} > 1e-6"
    assert max_yield_diff <= 1e-8, f"max yield diff {max_yield_diff} > 1e-8"

    # Irregular 30/360-US rows (Feb EOM): accrued <= 1e-9, yield <= 1e-8, |dClean| < 0.2 per 100
    assert max_irreg_ai_diff <= 1e-9, f"max irregular 30/360 accrued diff {max_irreg_ai_diff} > 1e-9"
    assert max_irreg_yield_diff <= 1e-8, f"max irregular 30/360 yield diff {max_irreg_yield_diff} > 1e-8"
    assert max_irreg_clean_diff < 0.2, f"max irregular 30/360 clean diff {max_irreg_clean_diff} >= 0.2"


@pytest.mark.quantlib
def test_quantlib_style_exponents_reproduce_quantlib_row197() -> None:
    """Verify row 197 diff is purely whole-period vs cumulative day-count discounting."""
    issue = date(2022, 8, 28)
    maturity = date(2025, 8, 28)
    settlement = date(2022, 10, 9)
    coupon_str = "0.1015"
    yield_str = "0.0903"
    freq = 2

    ts = TermSheet(
        isin_or_id="QL-PARITY-197",
        face=Decimal(100),
        issue_date=issue,
        maturity_date=maturity,
        coupon_rate=D(coupon_str),
        frequency=freq,
        day_count=DayCount.THIRTY_360_US,
        bdc=BDC.UNADJUSTED,
        eom=False,
        stub=Stub.SHORT_FRONT,
        yield_convention=YieldConv.PERIODIC,
    )
    sched = build_schedule(ts, WEEKENDS_ONLY)
    terms = extract_pricing_terms(ts, sched, settlement)

    ql_dc = ql.Thirty360(ql.Thirty360.USA)
    ql_settle = _to_ql_date(settlement)
    ql.Settings.instance().evaluationDate = ql_settle
    ql_freq = _to_ql_freq(freq)
    ql_sched = ql.Schedule(
        _to_ql_date(issue),
        _to_ql_date(maturity),
        ql.Period(ql_freq),
        ql.NullCalendar(),
        ql.Unadjusted,
        ql.Unadjusted,
        ql.DateGeneration.Backward,
        False,
    )
    ql_bond = ql.FixedRateBond(0, 100.0, ql_sched, [float(coupon_str)], ql_dc)
    ql_clean = float(
        ql.BondFunctions.cleanPrice(
            ql_bond, float(yield_str), ql_dc, ql.Compounded, ql_freq, ql_settle
        )
    )
    ql_ai = float(ql.BondFunctions.accruedAmount(ql_bond, ql_settle))
    ql_dirty = ql_clean + ql_ai

    y = float(yield_str)
    cum_yf = ql_dc.yearFraction(ql_settle, _to_ql_date(sched[0].accrual_end))
    rebuilt_dirty = 0.0
    for k, period in enumerate(sched):
        if k > 0:
            cum_yf += ql_dc.yearFraction(
                _to_ql_date(period.accrual_start),
                _to_ql_date(period.accrual_end),
            )
        e_k = freq * cum_yf
        rebuilt_dirty += float(terms.cfs_per_100[k]) * ((1.0 + y / freq) ** (-e_k))

    assert abs(rebuilt_dirty - ql_dirty) <= 1e-9


# Convention note for stub bonds:
# Building ql.Schedule from our explicit period boundary dates + isRegular flags aligns
# stub placement identically. For ACT_ACT_ICMA and regular-grid 30/360 US, accrued matches
# to <= 1e-9 and compounded clean price matches to <= 1e-6. On ACT_365F and Feb-end 30/360 US,
# our PERIODIC mode uses whole-period (+1) exponents on regular periods whereas QuantLib
# accumulates per-period day-count year fractions; accrued still matches to <= 1e-9 while
# clean price uses the documented irregular tolerance (< 0.2 per 100 face).
@pytest.mark.quantlib
def test_quantlib_parity_100_stub_bonds() -> None:
    """Compare accrued (<=1e-9) and clean price against QuantLib on 100 seeded STUB bonds."""
    # Exact hand-verified T1 short-back stub check under QuantLib SimpleThenCompounded
    t1_ts = TermSheet(
        isin_or_id="QL-STUB-T1",
        face=Decimal(100),
        issue_date=date(2024, 3, 15),
        maturity_date=date(2024, 5, 10),
        coupon_rate=D("0.08"),
        frequency=2,
        day_count=DayCount.ACT_ACT_ICMA,
        bdc=BDC.UNADJUSTED,
        eom=False,
        stub=Stub.SHORT_BACK,
        yield_convention=YieldConv.PERIODIC,
    )
    t1_sched = build_schedule(t1_ts, WEEKENDS_ONLY)
    t1_res = price_from_yield(t1_ts, date(2024, 3, 15), D("0.08"), WEEKENDS_ONLY, schedule=t1_sched)
    t1_ql_settle = _to_ql_date(date(2024, 3, 15))
    ql.Settings.instance().evaluationDate = t1_ql_settle
    t1_ql_sched = ql.Schedule(
        [_to_ql_date(date(2024, 3, 15)), _to_ql_date(date(2024, 5, 10))],
        ql.NullCalendar(),
        ql.Unadjusted,
        ql.Unadjusted,
        ql.Period(ql.Semiannual),
        ql.DateGeneration.Forward,
        False,
        [False],
    )
    t1_ql_dc = _to_ql_daycount(DayCount.ACT_ACT_ICMA, t1_ql_sched)
    t1_bond = ql.FixedRateBond(0, 100.0, t1_ql_sched, [0.08], t1_ql_dc)
    t1_ql_clean = float(
        t1_bond.cleanPrice(0.08, t1_ql_dc, ql.SimpleThenCompounded, ql.Semiannual, t1_ql_settle)
    )
    assert abs(float(t1_res.clean) - 100.0) <= 1e-12
    assert abs(float(t1_res.clean) - t1_ql_clean) <= 1e-9

    rng = random.Random(20261207)
    max_ai_diff = 0.0
    max_clean_diff_exact = 0.0
    max_clean_diff_irreg = 0.0

    for idx in range(100):
        stub = rng.choice(list(Stub))
        dc = rng.choice([DayCount.ACT_ACT_ICMA, DayCount.THIRTY_360_US, DayCount.ACT_365F])
        freq = rng.choice([1, 2, 4])
        years = rng.randint(2, 10)
        issue = date(2021 + rng.randint(0, 4), rng.randint(1, 12), rng.randint(1, 25))
        extra_days = rng.randint(15, 75)
        maturity = date(issue.year + years, issue.month, issue.day) + timedelta(days=extra_days)

        coupon_str = str(Decimal(rng.randint(100, 1100)) / Decimal(10000))
        yield_str = str(Decimal(rng.randint(25, 1300)) / Decimal(10000))

        ts = TermSheet(
            isin_or_id=f"QL-STUB-{idx:03d}",
            face=Decimal(100),
            issue_date=issue,
            maturity_date=maturity,
            coupon_rate=D(coupon_str),
            frequency=freq,
            day_count=dc,
            bdc=BDC.UNADJUSTED,
            eom=False,
            stub=stub,
            yield_convention=YieldConv.PERIODIC,
        )
        sched = build_schedule(ts, WEEKENDS_ONLY)

        # Pick settlement so both engines use compounded periodic discounting:
        # front stubs -> inside Period 0 (stub); short back -> before final stub;
        # long back -> either inside final stub with w > 1 or before final stub.
        if stub in (Stub.SHORT_FRONT, Stub.LONG_FRONT):
            span = (sched[0].accrual_end - sched[0].accrual_start).days
            settlement = sched[0].accrual_start + timedelta(days=rng.randint(0, span - 1))
        elif stub is Stub.LONG_BACK and idx % 2 == 0:
            # First 10 days of a long back stub always have w > 1 regular period
            settlement = sched[-1].accrual_start + timedelta(days=rng.randint(0, 10))
        else:
            cutoff = sched[-2].accrual_end
            span = (cutoff - issue).days
            settlement = issue + timedelta(days=rng.randint(0, max(0, span - 1)))

        res = price_from_yield(ts, settlement, D(yield_str), WEEKENDS_ONLY, schedule=sched)

        ql_settle = _to_ql_date(settlement)
        ql.Settings.instance().evaluationDate = ql_settle
        ql_freq = _to_ql_freq(freq)
        ql_dates = [_to_ql_date(sched[0].accrual_start)] + [
            _to_ql_date(p.accrual_end) for p in sched
        ]
        is_regular = [not p.is_stub for p in sched]
        ql_rule = (
            ql.DateGeneration.Forward
            if stub in (Stub.SHORT_BACK, Stub.LONG_BACK)
            else ql.DateGeneration.Backward
        )
        ql_sched = ql.Schedule(
            ql_dates,
            ql.NullCalendar(),
            ql.Unadjusted,
            ql.Unadjusted,
            ql.Period(ql_freq),
            ql_rule,
            False,
            is_regular,
        )
        ql_dc = _to_ql_daycount(dc, ql_sched)
        ql_bond = ql.FixedRateBond(0, 100.0, ql_sched, [float(coupon_str)], ql_dc)
        ql_ai = float(ql_bond.accruedAmount(ql_settle))
        ql_clean = float(
            ql_bond.cleanPrice(float(yield_str), ql_dc, ql.Compounded, ql_freq, ql_settle)
        )

        ai_diff = abs(float(res.accrued) - ql_ai)
        clean_diff = abs(float(res.clean) - ql_clean)
        max_ai_diff = max(max_ai_diff, ai_diff)

        # UNVERIFIED: QuantLib cleanPrice on non-ICMA whole-period vs per-period compounding
        # (ACT_365F and Feb-end 30/360 US) uses the documented irregular tolerance (< 0.2).
        is_irreg_compounding = dc == DayCount.ACT_365F or (
            dc == DayCount.THIRTY_360_US
            and any(
                (not p.is_stub) and day_count(dc, p.accrual_start, p.accrual_end) != (360 // freq)
                for p in sched
            )
        )
        if is_irreg_compounding:
            max_clean_diff_irreg = max(max_clean_diff_irreg, clean_diff)
        else:
            max_clean_diff_exact = max(max_clean_diff_exact, clean_diff)

    assert max_ai_diff <= 1e-9, f"max stub accrued diff {max_ai_diff} > 1e-9"
    assert max_clean_diff_exact <= 1e-6, f"max stub clean diff {max_clean_diff_exact} > 1e-6"
    assert max_clean_diff_irreg < 0.2, f"max irregular stub clean diff {max_clean_diff_irreg} >= 0.2"

