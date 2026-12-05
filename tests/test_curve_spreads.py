"""Unit, edge-case, and round-trip tests for zero curves, spreads, and market loaders.

Covers:
- Interpolation exactness at pillars (LOG_LINEAR_DF and LINEAR_ZERO)
- Monotone discount factors for non-negative rates
- Flat curve exactness: df(t) == exp(-r * t) to 30 digits
- Forward rate consistency: df(t2) / df(t1) == exp(-f * (t2 - t1))
- I-14 (all invalid curves/files/spreads raise typed BondEngineError)
- E-20 (unsorted/duplicate pillars, short-end and long-end flat-forward extrapolation)
- E-22 (malformed JSON/CSV market files, wrong headers, NaN, duplicate tenors, float money)
- Z-spread round-trip recovery within 1e-12, z == 0 recovery, sign checks, parallel shifts
- G-spread and I-spread arithmetic
"""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest
from tests.conftest import assert_dec_close

from bondengine.core.decimal_ctx import D, engine_context
from bondengine.core.errors import CurveError, YieldSolverError
from bondengine.core.models import TermSheet
from bondengine.dates.calendars import Calendar
from bondengine.market import (
    CurveInterpMethod,
    ZeroCurve,
    g_spread,
    i_spread,
    load_curve,
    load_quotes,
    pv_curve,
    z_spread,
)
from bondengine.schedule.generator import build_schedule

_SAMPLE_CURVE_PATH = (
    Path(__file__).resolve().parents[1] / "src" / "bondengine" / "data" / "sample_curve.json"
)


def _make_sample_bond(**overrides: object) -> TermSheet:
    base: dict[str, object] = {
        "id": "CURVE-BOND-001",
        "face": "100",
        "issue_date": "2025-03-15",
        "maturity_date": "2027-03-15",
        "coupon_rate": "0.06",
        "frequency": 1,
        "day_count": "ACT_365F",
        "bdc": "UNADJUSTED",
        "eom": False,
        "stub": "SHORT_FRONT",
        "redemption": "100",
        "yield_convention": "PERIODIC",
    }
    base.update(overrides)
    return TermSheet.from_dict(base)


@pytest.mark.parametrize("method", list(CurveInterpMethod))
def test_interpolation_exact_at_pillars_and_t_zero(method: CurveInterpMethod) -> None:
    """Discount factors hit exact pillar values exp(-r_i * t_i) and df(0) == 1."""
    pillars = [
        ("0.5", "0.060"),
        ("1", "0.065"),
        ("3", "0.072"),
        ("10", "0.078"),
    ]
    curve = ZeroCurve.from_pillars(pillars, date(2026, 12, 7), interpolation=method)
    assert curve.df("0") == Decimal(1)

    with engine_context():
        for t_str, r_str in pillars:
            expected_df = (-D(r_str) * D(t_str)).exp()
            assert_dec_close(curve.df(t_str), expected_df, tol="1e-32")
            assert_dec_close(curve.zero_rate(t_str), r_str, tol="1e-30")


def test_hand_verified_loglinear_mid_pillar_and_linear_zero() -> None:
    """Hand-verified mid-pillar df at t=2 between (1, 6%) and (3, 8%): exp(-0.15)."""
    pillars = [("1", "0.06"), ("3", "0.08")]
    c_log = ZeroCurve.from_pillars(
        pillars, date(2026, 12, 7), interpolation=CurveInterpMethod.LOG_LINEAR_DF
    )
    c_lin = ZeroCurve.from_pillars(
        pillars, date(2026, 12, 7), interpolation=CurveInterpMethod.LINEAR_ZERO
    )

    assert_dec_close(c_log.df("2"), "0.8607079764", tol="1e-10")
    assert_dec_close(c_log.zero_rate("2"), "0.075", tol="1e-30")
    assert_dec_close(c_lin.df("2"), "0.8693582354", tol="1e-10")
    assert_dec_close(c_lin.zero_rate("2"), "0.07", tol="1e-30")


@pytest.mark.parametrize("method", list(CurveInterpMethod))
def test_flat_curve_exact_to_30_digits_and_monotone_df(method: CurveInterpMethod) -> None:
    """Flat curve satisfies df(t) == exp(-r*t) to 30 digits and df decreases with t."""
    r = D("0.0625")
    curve = ZeroCurve.from_pillars(
        [("0.5", r), ("2", r), ("5", r), ("10", r)],
        date(2026, 12, 7),
        interpolation=method,
    )
    grid = ["0", "0.1", "0.5", "1.25", "3.7", "10", "25"]
    prev_df = Decimal(2)
    with engine_context():
        for t_str in grid:
            t_val = D(t_str)
            actual = curve.df(t_val)
            expected = (-r * t_val).exp()
            assert_dec_close(actual, expected, tol="1e-30")
            assert actual < prev_df
            prev_df = actual


@pytest.mark.parametrize("method", list(CurveInterpMethod))
def test_forward_rate_consistency_and_E20_extrapolation(method: CurveInterpMethod) -> None:
    """Forward rates satisfy df(t2)/df(t1) == exp(-f*(t2-t1)) and tails are flat-forward."""
    curve = ZeroCurve.from_pillars(
        [("1", "0.05"), ("3", "0.07"), ("5", "0.08")],
        date(2026, 12, 7),
        interpolation=method,
    )
    intervals = [("0", "0.5"), ("0.25", "0.75"), ("1", "2.5"), ("2.5", "4.5"), ("5", "12")]
    with engine_context():
        for t1, t2 in intervals:
            f = curve.forward_rate(t1, t2)
            lhs = curve.df(t2) / curve.df(t1)
            rhs = (-f * (D(t2) - D(t1))).exp()
            assert_dec_close(lhs, rhs, tol="1e-30")

        # Short-end flat forward (0 < t < t_1): forward equals r_1 = 0.05
        assert_dec_close(curve.forward_rate("0.2", "0.8"), "0.05", tol="1e-30")
        # Long-end flat forward (t > t_n): forward equals final segment (5*0.08 - 3*0.07)/(5-3)=0.095
        assert_dec_close(curve.forward_rate("6", "15"), "0.095", tol="1e-30")


def test_E20_I14_curve_validation_rejects_unsorted_duplicate_and_bad_rates() -> None:
    """E-20/I-14: Fewer than 2 pillars, unsorted, duplicate, non-positive, or rate <= -1 raise."""
    vd = date(2026, 12, 7)

    with pytest.raises(CurveError) as exc_few:
        ZeroCurve.from_pillars([("1", "0.05")], vd)
    assert exc_few.value.code == "CURVE_TOO_FEW_PILLARS"

    with pytest.raises(CurveError) as exc_dup:
        ZeroCurve.from_pillars([("1", "0.05"), ("1", "0.06")], vd)
    assert exc_dup.value.code == "CURVE_DUPLICATE_PILLAR"
    assert "1" in exc_dup.value.message

    with pytest.raises(CurveError) as exc_unsorted:
        ZeroCurve.from_pillars([("2", "0.05"), ("1", "0.04")], vd)
    assert exc_unsorted.value.code == "CURVE_UNSORTED_PILLARS"

    with pytest.raises(CurveError) as exc_rate:
        ZeroCurve.from_pillars([("1", "-1"), ("2", "0.05")], vd)
    assert exc_rate.value.code == "CURVE_INVALID_RATE"

    curve = ZeroCurve.from_pillars([("1", "0.05"), ("2", "0.06")], vd)
    with pytest.raises(CurveError) as exc_neg:
        curve.df("-0.1")
    assert exc_neg.value.code == "CURVE_NEGATIVE_TIME"


def test_hand_verified_two_cf_pv_and_z_spread_round_trip(
    weekends_only_calendar: Calendar,
) -> None:
    """Hand-verified 2-CF PV at z=0 and z=50bp, plus Z-spread round-trip and sign checks."""
    ts = _make_sample_bond()
    sched = build_schedule(ts, weekends_only_calendar)
    settlement = date(2025, 3, 15)
    flat_5pct = ZeroCurve.from_pillars([("1", "0.05"), ("5", "0.05")], settlement)

    pv0 = pv_curve(ts, sched, settlement, flat_5pct)
    assert_dec_close(pv0, "101.6201428588", tol="1e-10")

    # Priced exactly at curve -> z == 0
    z0_res = z_spread(ts, sched, settlement, flat_5pct, pv0)
    assert z0_res.z_spread == Decimal(0)
    assert z0_res.solver_iterations == 1

    # Hand-verified PV at z = 50bp -> recovers 0.005 within 1e-12
    z50_res = z_spread(ts, sched, settlement, flat_5pct, D("100.637329229153"))
    assert_dec_close(z50_res.z_spread, "0.005", tol="1e-10")

    # Exact round-trip on non-flat synthetic curve with known positive and negative Z-spreads
    synth = load_curve(_SAMPLE_CURVE_PATH)
    ts_long = _make_sample_bond(
        issue_date="2026-12-07",
        maturity_date="2034-12-07",
        coupon_rate="0.075",
        frequency=2,
    )
    sched_long = build_schedule(ts_long, weekends_only_calendar)
    for known_z in (D("-0.0125"), D("0"), D("0.0175"), D("0.085")):
        shifted_curve = synth.bumped(known_z * Decimal(10000))
        target_pv = pv_curve(ts_long, sched_long, date(2026, 12, 7), shifted_curve)
        recovered = z_spread(ts_long, sched_long, date(2026, 12, 7), synth, target_pv)
        assert_dec_close(recovered.z_spread, known_z, tol="1e-12")

    # Sign test: cheaper bond -> strictly positive Z-spread; richer bond -> strictly negative
    at_curve = pv_curve(ts_long, sched_long, date(2026, 12, 7), synth)
    assert z_spread(ts_long, sched_long, date(2026, 12, 7), synth, at_curve - D("2")).z_spread > 0
    assert z_spread(ts_long, sched_long, date(2026, 12, 7), synth, at_curve + D("2")).z_spread < 0

    # Non-positive price raises YieldSolverError
    with pytest.raises(YieldSolverError) as exc_np:
        z_spread(ts, sched, settlement, flat_5pct, D("0"))
    assert exc_np.value.code == "Z_SPREAD_NON_POSITIVE_PRICE"


def test_parallel_shift_consistency_and_g_i_spread() -> None:
    """Parallel curve bump shifts zero_rate by exact bp; G-spread/I-spread arithmetic holds."""
    curve = load_curve(_SAMPLE_CURVE_PATH)
    assert len(curve.pillars) == 14

    bumped = curve.bumped("25")
    with engine_context():
        for p_orig, p_bump in zip(curve.pillars, bumped.pillars, strict=True):
            assert p_bump.zero_rate - p_orig.zero_rate == D("0.0025")
        # For a flat curve at r, par yield for frequency f equals f * (exp(r/f) - 1)
        flat = ZeroCurve.from_pillars([("1", "0.06"), ("10", "0.06")], date(2026, 12, 7))
        expected_par_semi = Decimal(2) * ((D("0.06") / Decimal(2)).exp() - Decimal(1))
        assert_dec_close(flat.par_yield("5", freq=2), expected_par_semi, tol="1e-30")

    g_res = g_spread(D("0.085"), curve, D("5"), freq=2)
    i_res = i_spread(D("0.085"), bumped, D("5"), freq=2)
    with engine_context():
        assert g_res.g_spread == D("0.085") - g_res.benchmark_par_yield
        assert i_res.i_spread == D("0.085") - i_res.benchmark_swap_yield
        assert i_res.i_spread < g_res.g_spread  # higher benchmark curve -> tighter spread


def test_E22_loader_csv_bom_and_malformed_file_errors(tmp_path: Path) -> None:
    """E-22/I-14: Loaders handle UTF-8 BOM and reject truncated JSON, bad headers, NaN, duplicates."""
    # Valid CSV with UTF-8 BOM
    csv_ok = tmp_path / "curve_ok.csv"
    csv_ok.write_bytes(
        "\ufefflabel,tenor_years,zero_rate\n1Y,1,0.06\n5Y,5,0.07\n".encode()
    )
    loaded = load_curve(csv_ok, valuation_date=date(2026, 12, 7))
    assert len(loaded.pillars) == 2
    assert loaded.pillars[0].label == "1Y"

    # Truncated JSON
    bad_json = tmp_path / "trunc.json"
    bad_json.write_text('{"valuation_date": "2026-12-07", "pillars": [', encoding="utf-8")
    with pytest.raises(CurveError) as exc_trunc:
        load_curve(bad_json)
    assert exc_trunc.value.code == "MARKET_INVALID_JSON"

    # JSON with NaN rate
    nan_json = tmp_path / "nan.json"
    nan_json.write_text(
        '{"valuation_date":"2026-12-07","pillars":'
        '[{"tenor_years":1,"zero_rate":NaN},{"tenor_years":2,"zero_rate":0.07}]}',
        encoding="utf-8",
    )
    with pytest.raises(CurveError) as exc_nan:
        load_curve(nan_json)
    assert exc_nan.value.code == "MARKET_NON_FINITE_NUMBER"

    # CSV wrong header
    bad_hdr = tmp_path / "bad_hdr.csv"
    bad_hdr.write_text("maturity,rate\n1,0.06\n2,0.07\n", encoding="utf-8")
    with pytest.raises(CurveError) as exc_hdr:
        load_curve(bad_hdr, valuation_date=date(2026, 12, 7))
    assert exc_hdr.value.code == "MARKET_INVALID_CSV_HEADER"
    assert "line 1" in exc_hdr.value.message

    # CSV duplicate tenor
    dup_csv = tmp_path / "dup.csv"
    dup_csv.write_text("tenor_years,zero_rate\n1,0.06\n1,0.065\n", encoding="utf-8")
    with pytest.raises(CurveError) as exc_dup:
        load_curve(dup_csv, valuation_date=date(2026, 12, 7))
    assert exc_dup.value.code == "CURVE_DUPLICATE_PILLAR"

    # Quotes loader: valid CSV + JSON float money rejection
    quotes_csv = tmp_path / "quotes.csv"
    quotes_csv.write_text(
        "id,settlement,clean_price,dirty_price,yield\n"
        "BOND-1,2026-12-07,101.25,,\n"
        "BOND-2,2026-12-07,,,0.0725\n",
        encoding="utf-8",
    )
    quotes = load_quotes(quotes_csv)
    assert len(quotes) == 2
    assert quotes[0].clean_price == Decimal("101.25")
    assert quotes[1].yield_ == Decimal("0.0725")

    quotes_float_json = tmp_path / "quotes_float.json"
    quotes_float_json.write_text(
        '[{"id":"BOND-1","settlement":"2026-12-07","clean_price":101.25}]',
        encoding="utf-8",
    )
    with pytest.raises(CurveError) as exc_flt:
        load_quotes(quotes_float_json)
    assert exc_flt.value.code == "MARKET_INVALID_NUMBER"
    assert "Float" in exc_flt.value.message
