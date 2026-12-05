"""Unit, edge-case, and property tests for day-count conventions and core primitives.

Covers:
- I-08 (ACT/ACT ICMA regularity: full regular period == 1/freq exactly)
- I-14 (no silent failure: typed BondEngineError on invalid inputs)
- E-01 (leap day Feb 29 accrual & roll)
- E-17 (30/360 end-of-Feb rules: US vs E vs ISDA)
- E-21 (high-precision Decimal inputs with 18+ digits)
- E-22 (unknown enum values rejected with InvalidTermSheet)
"""

from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from tests.conftest import assert_dec_close

from bondengine.core.decimal_ctx import D, engine_context, quantize_output
from bondengine.core.enums import BDC, DayCount, Stub, YieldConv
from bondengine.core.errors import InvalidTermSheet, NumericTypeError
from bondengine.dates.daycount import (
    _thirty_360_components,
    accrual_fraction,
    day_count,
    year_fraction,
)


def test_core_decimal_rejects_float_and_preserves_high_precision_E21() -> None:
    """Floats raise NumericTypeError; 24-digit strings survive without precision loss."""
    with pytest.raises(NumericTypeError) as exc_info:
        D(0.1)  # type: ignore[arg-type]
    assert exc_info.value.code == "FLOAT_NOT_ALLOWED"
    assert exc_info.value.to_dict()["error"]["code"] == "FLOAT_NOT_ALLOWED"

    with pytest.raises(NumericTypeError):
        D(True)  # type: ignore[arg-type]

    with pytest.raises(NumericTypeError):
        D("NaN")

    high_prec = D("123456.123456789012345678901234")
    assert str(high_prec) == "123456.123456789012345678901234"
    assert quantize_output(D("-0.00000000001"), places=10) == Decimal("0.0000000000")
    assert format(quantize_output(D("-0.00000000001"), places=10), "f") == "0.0000000000"


def test_core_enum_parse_case_insensitive_and_rejects_unknown_E22() -> None:
    """Enums parse case-insensitively and raise InvalidTermSheet on invalid strings."""
    assert DayCount.parse("act_365f") is DayCount.ACT_365F
    assert BDC.parse("  modified_following ") is BDC.MODIFIED_FOLLOWING
    assert Stub.parse("LONG_BACK") is Stub.LONG_BACK
    assert YieldConv.parse("continuous") is YieldConv.CONTINUOUS

    with pytest.raises(InvalidTermSheet) as exc_info:
        DayCount.parse("ACT/365L")
    assert exc_info.value.code == "UNKNOWN_ENUM_VALUE"


@pytest.mark.parametrize("conv", list(DayCount))
def test_same_day_is_zero_for_all_conventions(conv: DayCount) -> None:
    """Zero elapsed days yields 0 day count and 0 year fraction for every convention."""
    d = date(2024, 6, 15)
    assert day_count(conv, d, d) == 0
    if conv == DayCount.ACT_ACT_ICMA:
        yf = year_fraction(conv, d, d, ref_start=date(2024, 3, 15), ref_end=date(2024, 9, 15), freq=2)
    else:
        yf = year_fraction(conv, d, d)
    assert yf == Decimal(0)


@pytest.mark.parametrize("conv", list(DayCount))
def test_reversed_dates_raise_typed_error_I14(conv: DayCount) -> None:
    """Reversed date ranges (d2 < d1) raise InvalidTermSheet with code REVERSED_DATE_RANGE."""
    d1 = date(2024, 6, 15)
    d2 = date(2024, 6, 14)
    with pytest.raises(InvalidTermSheet) as exc_dc:
        day_count(conv, d1, d2)
    assert exc_dc.value.code == "REVERSED_DATE_RANGE"

    with pytest.raises(InvalidTermSheet) as exc_yf:
        year_fraction(conv, d1, d2, ref_start=d2, ref_end=d1, freq=2)
    assert exc_yf.value.code == "REVERSED_DATE_RANGE"


def test_I08_icma_regularity_full_period_exact() -> None:
    """I-08: ACT/ACT ICMA year fraction over a full regular period equals 1/freq exactly."""
    periods = [
        (date(2024, 3, 15), date(2024, 9, 15), 2, Decimal("0.5")),
        (date(2023, 9, 15), date(2024, 3, 15), 2, Decimal("0.5")),
        (date(2024, 1, 15), date(2024, 4, 15), 4, Decimal("0.25")),
        (date(2024, 3, 15), date(2025, 3, 15), 1, Decimal("1")),
    ]
    for start, end, freq, expected in periods:
        yf = year_fraction(
            DayCount.ACT_ACT_ICMA,
            start,
            end,
            ref_start=start,
            ref_end=end,
            freq=freq,
        )
        assert yf == expected

    # Monthly (freq=12): exact 1/12 in engine context
    with engine_context():
        expected_monthly = Decimal(1) / Decimal(12)
    yf_m = year_fraction(
        DayCount.ACT_ACT_ICMA,
        date(2024, 2, 15),
        date(2024, 3, 15),
        ref_start=date(2024, 2, 15),
        ref_end=date(2024, 3, 15),
        freq=12,
    )
    assert yf_m == expected_monthly


def test_icma_missing_required_args_raises_I14() -> None:
    """ACT/ACT ICMA requires ref_start, ref_end, and positive freq (no silent fallback)."""
    d1, d2 = date(2024, 3, 15), date(2024, 6, 15)
    with pytest.raises(InvalidTermSheet) as exc_ref:
        year_fraction(DayCount.ACT_ACT_ICMA, d1, d2, freq=2)
    assert exc_ref.value.code == "ICMA_MISSING_REF_PERIOD"

    with pytest.raises(InvalidTermSheet) as exc_freq:
        year_fraction(DayCount.ACT_ACT_ICMA, d1, d2, ref_start=d1, ref_end=date(2024, 9, 15))
    assert exc_freq.value.code == "ICMA_REQUIRES_FREQUENCY"

    with pytest.raises(InvalidTermSheet) as exc_zero_freq:
        year_fraction(
            DayCount.ACT_ACT_ICMA,
            d1,
            d2,
            ref_start=d1,
            ref_end=date(2024, 9, 15),
            freq=0,
        )
    assert exc_zero_freq.value.code == "ICMA_REQUIRES_FREQUENCY"


def test_E01_act_act_isda_leap_year_boundaries() -> None:
    """E-01: ACT/ACT ISDA splits across leap and non-leap calendar years accurately."""
    # Hand-verified: 2023-11-15 -> 2024-05-15 = 47/365 + 135/366
    with engine_context():
        expected = Decimal(47) / Decimal(365) + Decimal(135) / Decimal(366)
    actual = year_fraction(DayCount.ACT_ACT_ISDA, date(2023, 11, 15), date(2024, 5, 15))
    assert actual == expected

    # Single day across year boundary 2023-12-31 -> 2024-01-01 lies entirely in 2023 (non-leap)
    with engine_context():
        expected_nye = Decimal(1) / Decimal(365)
    assert year_fraction(DayCount.ACT_ACT_ISDA, date(2023, 12, 31), date(2024, 1, 1)) == expected_nye

    # Single day across leap-year end 2024-12-31 -> 2025-01-01 lies entirely in 2024 (leap)
    with engine_context():
        expected_leap_nye = Decimal(1) / Decimal(366)
    assert (
        year_fraction(DayCount.ACT_ACT_ISDA, date(2024, 12, 31), date(2025, 1, 1))
        == expected_leap_nye
    )

    # Full leap year 2024-01-01 -> 2025-01-01 == 366/366 == 1
    assert year_fraction(DayCount.ACT_ACT_ISDA, date(2024, 1, 1), date(2025, 1, 1)) == Decimal(1)


def test_E17_thirty_360_us_e_isda_end_of_feb_and_31st_rules() -> None:
    """E-17: Compare 30/360 US, 30E/360, and 30E/360 ISDA on Feb 28/29 and 30/31 pairs."""
    # Hand-verified 1: 2024-01-31 -> 2024-03-31 under 30/360 US = 60 days = 1/6
    assert day_count(DayCount.THIRTY_360_US, date(2024, 1, 31), date(2024, 3, 31)) == 60
    with engine_context():
        assert year_fraction(
            DayCount.THIRTY_360_US, date(2024, 1, 31), date(2024, 3, 31)
        ) == Decimal(60) / Decimal(360)

    # Hand-verified 2: 2024-02-29 -> 2024-03-31 under 30E/360 = 31 days = 31/360
    assert day_count(DayCount.THIRTY_E_360, date(2024, 2, 29), date(2024, 3, 31)) == 31
    with engine_context():
        assert year_fraction(
            DayCount.THIRTY_E_360, date(2024, 2, 29), date(2024, 3, 31)
        ) == Decimal(31) / Decimal(360)

    # Same pair under 30/360 US: d1 is Feb EOM -> D1=30, then D2=31 with D1=30 -> D2=30 -> 30 days
    assert _thirty_360_components(
        DayCount.THIRTY_360_US, date(2024, 2, 29), date(2024, 3, 31)
    ) == (2024, 2, 30, 2024, 3, 30)
    assert day_count(DayCount.THIRTY_360_US, date(2024, 2, 29), date(2024, 3, 31)) == 30

    # Non-leap Feb EOM to non-leap Feb EOM: 2023-02-28 -> 2025-02-28
    # 30/360 US: both Feb EOM -> D1=30, D2=30 -> 720 days (2.0 exactly)
    assert day_count(DayCount.THIRTY_360_US, date(2023, 2, 28), date(2025, 2, 28)) == 720
    # 30E/360: no Feb EOM adjustment -> D1=28, D2=28 -> 720 days
    assert day_count(DayCount.THIRTY_E_360, date(2023, 2, 28), date(2025, 2, 28)) == 720

    # 30E/360 ISDA maturity exception on Feb EOM:
    # 2023-08-31 -> 2024-02-29: D1=30; if maturity==2024-02-29 then D2 stays 29 (179 days),
    # otherwise D2 becomes 30 (180 days).
    assert (
        day_count(
            DayCount.THIRTY_E_360_ISDA,
            date(2023, 8, 31),
            date(2024, 2, 29),
            maturity=date(2024, 2, 29),
        )
        == 179
    )
    assert (
        day_count(
            DayCount.THIRTY_E_360_ISDA,
            date(2023, 8, 31),
            date(2024, 2, 29),
            maturity=date(2025, 2, 28),
        )
        == 180
    )

    # 30/360 US vs 30E/360 when D1=29 (non-Feb) and D2=31: 2024-01-29 -> 2024-03-31
    # 30/360 US: D1=29 (not 30/31) so D2 stays 31 -> 60 + 2 = 62 days
    # 30E/360: D2 always clamped 31 -> 30 -> 60 + 1 = 61 days
    assert day_count(DayCount.THIRTY_360_US, date(2024, 1, 29), date(2024, 3, 31)) == 62
    assert day_count(DayCount.THIRTY_E_360, date(2024, 1, 29), date(2024, 3, 31)) == 61


def test_all_conventions_on_common_pair() -> None:
    """Verify all 7 conventions produce exact expected values on 2024-02-29 -> 2024-08-31."""
    d1, d2 = date(2024, 2, 29), date(2024, 8, 31)
    # Actual days: Mar 31 + Apr 30 + May 31 + Jun 30 + Jul 31 + Aug 31 = 184
    assert (d2 - d1).days == 184

    with engine_context():
        assert year_fraction(DayCount.ACT_360, d1, d2) == Decimal(184) / Decimal(360)
        assert year_fraction(DayCount.ACT_365F, d1, d2) == Decimal(184) / Decimal(365)
        assert year_fraction(DayCount.ACT_ACT_ISDA, d1, d2) == Decimal(184) / Decimal(366)
        assert (
            year_fraction(DayCount.ACT_ACT_ICMA, d1, d2, ref_start=d1, ref_end=d2, freq=2)
            == Decimal("0.5")
        )
        assert year_fraction(DayCount.THIRTY_360_US, d1, d2) == Decimal(180) / Decimal(360)
        assert year_fraction(DayCount.THIRTY_E_360, d1, d2) == Decimal(181) / Decimal(360)
        assert year_fraction(DayCount.THIRTY_E_360_ISDA, d1, d2) == Decimal(180) / Decimal(360)


def test_accrual_fraction_bounds_and_icma_vs_non_icma() -> None:
    """Accrual fraction is 0 at start, 1 at end, in [0,1] inside, and rejects outside dates."""
    start, end = date(2024, 3, 15), date(2024, 9, 15)
    mid = date(2024, 6, 15)

    for conv in DayCount:
        assert accrual_fraction(conv, start, end, start, freq=2) == Decimal(0)
        assert accrual_fraction(conv, start, end, end, freq=2) == Decimal(1)
        mid_af = accrual_fraction(conv, start, end, mid, freq=2)
        assert Decimal(0) < mid_af < Decimal(1)

    # ICMA exact ratio: (2024-06-15 - 2024-03-15) = 92 days / 184 days = 0.5 exactly
    assert accrual_fraction(DayCount.ACT_ACT_ICMA, start, end, mid, freq=2) == Decimal("0.5")

    with pytest.raises(InvalidTermSheet) as exc_out:
        accrual_fraction(DayCount.ACT_365F, start, end, date(2024, 9, 16), freq=2)
    assert exc_out.value.code == "ACCRUAL_DATE_OUT_OF_PERIOD"


@settings(derandomize=True, max_examples=150)
@given(
    start=st.dates(min_value=date(1990, 1, 1), max_value=date(2040, 12, 31)),
    span1=st.integers(min_value=0, max_value=1500),
    span2=st.integers(min_value=0, max_value=1500),
    conv=st.sampled_from([DayCount.ACT_360, DayCount.ACT_365F]),
)
def test_property_act360_act365f_additive_and_non_negative(
    start: date,
    span1: int,
    span2: int,
    conv: DayCount,
) -> None:
    """Property: ACT/360 and ACT/365F are non-negative and additive across split dates."""
    a = start
    b = start + timedelta(days=span1)
    c = b + timedelta(days=span2)

    yf_ab = year_fraction(conv, a, b)
    yf_bc = year_fraction(conv, b, c)
    yf_ac = year_fraction(conv, a, c)

    assert yf_ab >= Decimal(0)
    assert yf_bc >= Decimal(0)
    assert yf_ac >= Decimal(0)
    assert day_count(conv, a, c) == day_count(conv, a, b) + day_count(conv, b, c)

    with engine_context():
        assert_dec_close(yf_ac, yf_ab + yf_bc, tol="1e-32")


@settings(derandomize=True, max_examples=100)
@given(
    start=st.dates(min_value=date(1990, 1, 1), max_value=date(2040, 12, 31)),
    span=st.integers(min_value=0, max_value=2000),
    conv=st.sampled_from(
        [
            DayCount.ACT_360,
            DayCount.ACT_365F,
            DayCount.ACT_ACT_ISDA,
            DayCount.THIRTY_360_US,
            DayCount.THIRTY_E_360,
            DayCount.THIRTY_E_360_ISDA,
        ]
    ),
)
def test_property_all_non_icma_year_fractions_non_negative(
    start: date,
    span: int,
    conv: DayCount,
) -> None:
    """Property: year_fraction is non-negative for all ordered date pairs."""
    end = start + timedelta(days=span)
    assert year_fraction(conv, start, end) >= Decimal(0)
