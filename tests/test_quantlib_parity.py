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
from bondengine.pricing import price_from_yield, yield_from_clean  # noqa: E402
from bondengine.schedule.generator import build_schedule  # noqa: E402


def _to_ql_date(d: date) -> object:
    return ql.Date(d.day, d.month, d.year)


def _to_ql_daycount(dc: DayCount) -> object:
    if dc == DayCount.ACT_ACT_ICMA:
        return ql.ActualActual(ql.ActualActual.ISMA)
    if dc == DayCount.THIRTY_360_US:
        return ql.Thirty360(ql.Thirty360.USA)
    raise ValueError(f"Unsupported day count for QuantLib parity: {dc}")


def _to_ql_freq(freq: int) -> object:
    return ql.Annual if freq == 1 else ql.Semiannual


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


@pytest.mark.quantlib
def test_quantlib_parity_200_seeded_bonds() -> None:
    """Compare clean price, accrued interest, and YTM against QuantLib on 200 seeded bonds."""
    rng = random.Random(20261206)
    max_clean_diff = 0.0
    max_ai_diff = 0.0
    max_yield_diff = 0.0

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

        max_clean_diff = max(max_clean_diff, abs(float(res.clean) - ql_clean))
        max_ai_diff = max(max_ai_diff, abs(float(res.accrued) - ql_ai))
        max_yield_diff = max(max_yield_diff, abs(float(y_back) - ql_ytm))

    # Tolerance: 1e-6 on clean price & accrued (per 100 face), 1e-8 on yield
    assert max_clean_diff <= 1e-6, f"max clean diff {max_clean_diff} > 1e-6"
    assert max_ai_diff <= 1e-6, f"max accrued diff {max_ai_diff} > 1e-6"
    assert max_yield_diff <= 1e-8, f"max yield diff {max_yield_diff} > 1e-8"
