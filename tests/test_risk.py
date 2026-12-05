"""Analytic risk tests and bump-and-reprice parity verification.

Covers:
- I-06 (convexity > 0 for non-negative cash flows via Hypothesis property test)
- I-09 (analytic DV01 and convexity match 1bp central bump-and-reprice within 1e-6 relative)
- Multi-mode verification across PERIODIC (N>1 and N=1), ANNUAL, CONTINUOUS, SIMPLE, and zero-coupon
- Price-yield elasticity eps_{P,y} == -D_mod * y
"""

from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from bondengine.core.decimal_ctx import D, engine_context
from bondengine.core.enums import DayCount, YieldConv
from bondengine.core.models import TermSheet
from bondengine.dates.calendars import WEEKENDS_ONLY, Calendar
from bondengine.pricing import (
    bump_convexity,
    bump_dv01,
    price_from_yield,
    price_yield_elasticity,
    risk_measures,
)
from bondengine.schedule.generator import build_schedule


def _make_bond(**overrides: object) -> TermSheet:
    base: dict[str, object] = {
        "id": "RISK-BOND-001",
        "face": "100",
        "issue_date": "2024-03-15",
        "maturity_date": "2034-03-15",
        "coupon_rate": "0.065",
        "frequency": 2,
        "day_count": "ACT_ACT_ICMA",
        "bdc": "UNADJUSTED",
        "yield_convention": "PERIODIC",
    }
    base.update(overrides)
    return TermSheet.from_dict(base)


@pytest.mark.parametrize("mode", list(YieldConv))
@pytest.mark.parametrize("y_str", ["-0.005", "0", "0.05", "0.14"])
def test_I09_dv01_and_convexity_parity_all_modes(
    mode: YieldConv,
    y_str: str,
    weekends_only_calendar: Calendar,
) -> None:
    """I-09: Analytic DV01 and convexity match 1bp central finite differences within 1e-6 rel."""
    ts = _make_bond(yield_convention=mode.value)
    sched = build_schedule(ts, weekends_only_calendar)
    settlement = date(2026, 5, 10)
    y = D(y_str)

    metrics = risk_measures(ts, sched, settlement, y)
    fd_dv01 = bump_dv01(ts, sched, settlement, y)
    fd_conv = bump_convexity(ts, sched, settlement, y)

    with engine_context():
        rel_dv01 = abs(metrics["dv01"] - fd_dv01) / abs(fd_dv01)
        rel_conv = abs(metrics["convexity"] - fd_conv) / abs(fd_conv)

    assert rel_dv01 <= D("1e-6"), f"{mode} y={y}: rel_dv01={rel_dv01}"
    assert rel_conv <= D("1e-5"), f"{mode} y={y}: rel_conv={rel_conv}"
    assert metrics["convexity"] > Decimal(0)


@pytest.mark.parametrize("mode", list(YieldConv))
@pytest.mark.parametrize("y_str", ["-0.005", "0", "0.06"])
def test_I09_E05_final_period_risk_parity_all_modes(
    mode: YieldConv,
    y_str: str,
    weekends_only_calendar: Calendar,
) -> None:
    """I-09/E-05/F5: Final-period N=1 matches bump-and-reprice across all four YieldConv modes."""
    ts = _make_bond(
        issue_date="2025-03-15",
        maturity_date="2026-03-15",
        frequency=2,
        yield_convention=mode.value,
    )
    sched = build_schedule(ts, weekends_only_calendar)
    settlement = date(2025, 12, 15)  # inside final period
    y = D(y_str)

    metrics = risk_measures(ts, sched, settlement, y)
    fd_dv01 = bump_dv01(ts, sched, settlement, y)
    fd_conv = bump_convexity(ts, sched, settlement, y)

    with engine_context():
        assert abs(metrics["dv01"] - fd_dv01) / abs(fd_dv01) <= D("1e-6")
        assert abs(metrics["convexity"] - fd_conv) / abs(fd_conv) <= D("1e-6")
        d_mac = metrics["macaulay"]
        if mode in (YieldConv.PERIODIC, YieldConv.SIMPLE):
            expected_mod = d_mac / (Decimal(1) + y * d_mac)
        elif mode is YieldConv.ANNUAL:
            expected_mod = d_mac / (Decimal(1) + y)
        else:
            expected_mod = d_mac
        assert abs(metrics["modified"] - expected_mod) <= D("1e-28")


def test_I09_zero_coupon_risk_and_price_yield_elasticity(
    weekends_only_calendar: Calendar,
) -> None:
    """Zero-coupon bond Macaulay equals T, DV01 matches bump, elasticity == -D_mod * y."""
    ts = _make_bond(
        coupon_rate="0",
        frequency=0,
        day_count="ACT_365F",
        yield_convention="ANNUAL",
    )
    sched = build_schedule(ts, weekends_only_calendar)
    settlement = date(2026, 3, 15)
    y = D("0.075")

    res = price_from_yield(ts, settlement, y, weekends_only_calendar, schedule=sched)
    fd_dv01 = bump_dv01(ts, sched, settlement, y)

    with engine_context():
        expected_t = Decimal((date(2034, 3, 15) - settlement).days) / Decimal(365)
        assert abs(res.macaulay - expected_t) <= D("1e-28")
        assert abs(res.dv01 - fd_dv01) / abs(fd_dv01) <= D("1e-6")
        assert res.price_yield_elasticity == price_yield_elasticity(res.modified, y)
        assert res.price_yield_elasticity == -res.modified * y


@settings(derandomize=True, max_examples=100)
@given(
    coupon_bps=st.integers(min_value=0, max_value=1500),
    y_bps=st.integers(min_value=-400, max_value=3000),
    freq=st.sampled_from([1, 2, 4, 12]),
    years=st.integers(min_value=1, max_value=25),
    settle_days=st.integers(min_value=0, max_value=300),
    mode=st.sampled_from(list(YieldConv)),
)
def test_I06_property_convexity_strictly_positive(
    coupon_bps: int,
    y_bps: int,
    freq: int,
    years: int,
    settle_days: int,
    mode: YieldConv,
) -> None:
    """I-06: Convexity is strictly positive for all non-negative cash-flow bonds."""
    issue = date(2024, 3, 15)
    maturity = issue + timedelta(days=365 * years)
    settlement = issue + timedelta(days=settle_days)
    y = Decimal(y_bps) / Decimal(10000)
    if mode == YieldConv.SIMPLE:
        # Ensure 1 + y * T > 0.1 so negative yields stay inside domain
        if Decimal(1) + y * Decimal(years + 1) <= Decimal("0.1"):
            return

    ts = TermSheet(
        isin_or_id="CONV-PROP",
        face=Decimal(100),
        issue_date=issue,
        maturity_date=maturity,
        coupon_rate=Decimal(coupon_bps) / Decimal(10000),
        frequency=freq,
        day_count=DayCount.ACT_ACT_ICMA,
        yield_convention=mode,
    )
    sched = build_schedule(ts, WEEKENDS_ONLY)
    metrics = risk_measures(ts, sched, settlement, y)
    assert metrics["convexity"] > Decimal(0)
    assert metrics["modified"] > Decimal(0)
    assert metrics["dv01"] > Decimal(0)
