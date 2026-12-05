"""Parity, chunk-invariance, edge-case, determinism, and concurrency tests for fast/batch.py.

Covers:
- I-10 (fast/reference parity: |dPrice| <= 1e-9 and |dYield| <= 1e-12 on 10,000 random bonds)
- I-11 (determinism of repeated calls, chunk-size bitwise invariance, thread safety)
- I-14 (overflow guard via np.errstate, status codes on non-convergent / invalid target rows)
- Mixed-length bundles (K from 1 to 80), N=1 simple-interest row inside a batch, empty batch,
  single-bond batch == single-call reference output, and quick benchmark smoke test.
"""

from __future__ import annotations

import random
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from decimal import Decimal

import numpy as np
import pytest

from bondengine.core.decimal_ctx import D
from bondengine.core.enums import BDC, DayCount, Stub, YieldConv
from bondengine.core.errors import InvalidTermSheet, YieldSolverError
from bondengine.core.models import TermSheet
from bondengine.dates.calendars import WEEKENDS_ONLY
from bondengine.fast import (
    STATUS_MAX_ITER,
    STATUS_NO_BRACKET,
    STATUS_NON_POSITIVE_PRICE,
    STATUS_OK,
    build_bundle,
    clear_schedule_cache,
    dirty_batch,
    price_batch,
    risk_batch,
    run_benchmarks,
    yield_batch,
)
from bondengine.pricing import dirty_from_yield, price_from_yield
from bondengine.schedule.generator import build_schedule


def _generate_parity_corpus(
    n_bonds: int,
    seed: int = 20261206,
) -> tuple[list[TermSheet], list[date], np.ndarray[tuple[int], np.dtype[np.float64]]]:
    """Generate ``n_bonds`` valid diverse bonds across day-counts, frequencies, stubs, and BDCs."""
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    day_counts = tuple(DayCount)
    bdcs = tuple(BDC)
    stubs = tuple(Stub)
    modes = tuple(YieldConv)

    term_sheets: list[TermSheet] = []
    settlements: list[date] = []
    yields = np.empty(n_bonds, dtype=np.float64)

    while len(term_sheets) < n_bonds:
        freq = rng.choice((0, 1, 2, 4, 12))
        dc = rng.choice(day_counts)
        if freq == 0 and dc == DayCount.ACT_ACT_ICMA:
            dc = DayCount.ACT_365F

        years = rng.randint(1, 20 if freq <= 4 else 6)
        extra_days = rng.randint(0, 150) if freq > 0 else 0
        issue = date(2020 + rng.randint(0, 4), rng.randint(1, 12), rng.randint(1, 28))
        maturity = issue + timedelta(days=365 * years + extra_days)
        span_days = (maturity - issue).days

        coupon_bps = 0 if freq == 0 else rng.randint(0, 1200)
        mode = rng.choice(modes)
        # Keep SIMPLE mode yields strictly inside 1 + y*T > 0.05
        y_lo = -0.01
        if mode == YieldConv.SIMPLE:
            t_max = span_days / 365.0 + 0.25
            y_lo = max(-0.01, -0.5 / t_max)
        y_val = round(float(np_rng.uniform(y_lo, 0.25)), 6)

        ts = TermSheet(
            isin_or_id=f"PARITY-{len(term_sheets):05d}",
            face=Decimal(100),
            issue_date=issue,
            maturity_date=maturity,
            coupon_rate=Decimal(coupon_bps) / Decimal(10000),
            frequency=freq,
            day_count=dc,
            bdc=rng.choice(bdcs),
            eom=rng.choice((False, True)),
            stub=rng.choice(stubs),
            yield_convention=mode,
        )
        try:
            sched = build_schedule(ts, WEEKENDS_ONLY)
        except InvalidTermSheet:
            # Skip rare 1-day weekend stub collisions under PRECEDING
            continue

        # Under PRECEDING / MODIFIED_PRECEDING, a weekend maturity rolls pay_date back to Friday.
        # Settlement must precede both maturity_date (PLAN §5.5) and final pay_date (D7).
        last_valid_settle = min(maturity, sched[-1].pay_date) - timedelta(days=1)
        if last_valid_settle < issue:
            continue
        settle = issue + timedelta(days=rng.randint(0, (last_valid_settle - issue).days))

        idx = len(term_sheets)
        term_sheets.append(ts)
        settlements.append(settle)
        yields[idx] = y_val

    return term_sheets, settlements, yields


@pytest.mark.slow
def test_I10_parity_10000_seeded_random_bonds() -> None:
    """I-10: Fast batch matches Decimal oracle within 1e-9 price and 1e-12 yield on 10,000 bonds."""
    clear_schedule_cache()
    n_bonds = 10_000
    term_sheets, settlements, yields = _generate_parity_corpus(n_bonds, seed=20261206)
    bundle = build_bundle(term_sheets, settlements, WEEKENDS_ONLY, use_cache=False)

    fast_prices = price_batch(bundle, yields)
    ref_dirty = np.empty(n_bonds, dtype=np.float64)
    for idx in range(n_bonds):
        sched = build_schedule(term_sheets[idx], WEEKENDS_ONLY)
        y_dec = D(repr(float(yields[idx])))
        ref_dirty[idx] = float(dirty_from_yield(term_sheets[idx], sched, settlements[idx], y_dec))

    max_price_err = float(np.max(np.abs(fast_prices.dirty - ref_dirty)))
    assert max_price_err <= 1e-9, f"max |dPrice| = {max_price_err:.3e} > 1e-9"

    y_solved = yield_batch(bundle, ref_dirty)
    assert bool(np.all(y_solved.status == STATUS_OK))
    max_yield_err = float(np.max(np.abs(y_solved.yields - yields)))
    assert max_yield_err <= 1e-12, f"max |dYield| = {max_yield_err:.3e} > 1e-12"


def test_chunked_vs_unchunked_bit_identical_and_mixed_lengths_and_N1() -> None:
    """Chunked results are bit-identical to unchunked across mixed K (1..80) including N=1."""
    bonds = [
        # K = 1 (final-period simple interest path)
        TermSheet.from_dict(
            {
                "id": "K1-FINAL",
                "issue_date": "2025-03-15",
                "maturity_date": "2026-03-15",
                "coupon_rate": "0.06",
                "frequency": 2,
                "day_count": "ACT_ACT_ICMA",
                "bdc": "UNADJUSTED",
            }
        ),
        # K = 4
        TermSheet.from_dict(
            {
                "id": "K4-SHORT",
                "issue_date": "2024-03-15",
                "maturity_date": "2028-03-15",
                "coupon_rate": "0.055",
                "frequency": 2,
                "day_count": "THIRTY_360_US",
                "bdc": "UNADJUSTED",
            }
        ),
        # K = 80 (40-year semiannual)
        TermSheet.from_dict(
            {
                "id": "K80-LONG",
                "issue_date": "2024-03-15",
                "maturity_date": "2064-03-15",
                "coupon_rate": "0.0725",
                "frequency": 2,
                "day_count": "ACT_ACT_ICMA",
                "bdc": "UNADJUSTED",
            }
        ),
        # Zero-coupon f=0 (K=1 ANNUAL)
        TermSheet.from_dict(
            {
                "id": "K1-ZERO",
                "issue_date": "2024-03-15",
                "maturity_date": "2034-03-15",
                "coupon_rate": "0",
                "frequency": 0,
                "day_count": "ACT_365F",
                "bdc": "UNADJUSTED",
            }
        ),
    ]
    # Replicate to 37 rows to test uneven chunk boundaries
    term_sheets = (bonds * 10)[:37]
    settlements = [
        date(2026, 2, 1) if ts.isin_or_id == "K1-FINAL" else date(2026, 3, 15)
        for ts in term_sheets
    ]
    bundle = build_bundle(term_sheets, settlements, WEEKENDS_ONLY)
    assert bundle.k_max == 76  # 38y remaining * 2 = 76; check K>=75 & K=1 mixed
    assert int(np.sum(bundle.mask[0])) == 1
    assert int(np.sum(bundle.mask[2])) == 76

    rng = np.random.default_rng(42)
    y_vec = rng.uniform(0.01, 0.12, size=len(term_sheets))

    p_full = price_batch(bundle, y_vec, chunk_size=1000)
    r_full = risk_batch(bundle, y_vec, chunk_size=1000)
    y_full = yield_batch(bundle, p_full.dirty, chunk_size=1000)

    for c_size in (1, 5, 13, 37):
        p_c = price_batch(bundle, y_vec, chunk_size=c_size)
        r_c = risk_batch(bundle, y_vec, chunk_size=c_size)
        y_c = yield_batch(bundle, p_full.dirty, chunk_size=c_size)

        assert np.array_equal(p_c.dirty, p_full.dirty)
        assert np.array_equal(p_c.clean, p_full.clean)
        assert np.array_equal(r_c.modified, r_full.modified)
        assert np.array_equal(r_c.convexity, r_full.convexity)
        assert np.array_equal(r_c.dv01, r_full.dv01)
        assert np.array_equal(y_c.yields, y_full.yields)
        assert np.array_equal(y_c.iterations, y_full.iterations)
        assert np.array_equal(y_c.status, y_full.status)

    # Verify N=1 row matches reference engine exactly within 1e-12
    ref_n1 = price_from_yield(
        term_sheets[0], settlements[0], D(repr(float(y_vec[0]))), WEEKENDS_ONLY
    )
    assert abs(p_full.dirty[0] - float(ref_n1.dirty)) <= 1e-12
    assert abs(r_full.dv01[0] - float(ref_n1.dv01)) <= 1e-12


def test_non_convergent_rows_return_status_codes_not_exceptions() -> None:
    """yield_batch marks invalid/unattainable/max-iter rows with NaN + status codes."""
    ts = TermSheet.from_dict(
        {
            "id": "STATUS-BOND",
            "issue_date": "2024-03-15",
            "maturity_date": "2029-03-15",
            "coupon_rate": "0.06",
            "frequency": 2,
            "day_count": "ACT_ACT_ICMA",
            "bdc": "UNADJUSTED",
        }
    )
    bundle = build_bundle([ts, ts, ts, ts], date(2025, 3, 15), WEEKENDS_ONLY)
    targets = np.array([100.0, -5.0, 1e-200, 1e200], dtype=np.float64)

    res = yield_batch(bundle, targets)
    assert res.status[0] == STATUS_OK and np.isfinite(res.yields[0])
    assert res.status[1] == STATUS_NON_POSITIVE_PRICE and np.isnan(res.yields[1])
    assert res.status[2] == STATUS_NO_BRACKET and np.isnan(res.yields[2])
    assert res.status[3] == STATUS_NO_BRACKET and np.isnan(res.yields[3])

    # max_iter=1 triggers STATUS_MAX_ITER for a non-trivial target
    res_max = yield_batch(bundle.slice_rows(0, 1), np.array([85.0]), max_iter=1)
    assert res_max.status[0] == STATUS_MAX_ITER
    assert np.isnan(res_max.yields[0])


def test_empty_batch_single_bond_and_overflow_guard_I14() -> None:
    """Empty batch returns empty arrays; batch of 1 matches single call; huge yields guarded."""
    empty = build_bundle([], [], WEEKENDS_ONLY)
    assert empty.batch_size == 0
    assert dirty_batch(empty, []).shape == (0,)
    assert price_batch(empty, []).clean.shape == (0,)
    assert yield_batch(empty, []).yields.shape == (0,)
    assert risk_batch(empty, []).dv01.shape == (0,)

    ts = TermSheet.from_dict(
        {
            "id": "SINGLE-BOND",
            "issue_date": "2024-03-15",
            "maturity_date": "2034-03-15",
            "coupon_rate": "0.065",
            "frequency": 2,
            "day_count": "ACT_ACT_ICMA",
            "bdc": "UNADJUSTED",
        }
    )
    s = date(2026, 6, 10)
    y = D("0.0725")
    ref = price_from_yield(ts, s, y, WEEKENDS_ONLY)
    b1 = build_bundle([ts], [s], WEEKENDS_ONLY)
    p1 = price_batch(b1, [y])
    r1 = risk_batch(b1, [y])

    assert abs(p1.clean[0] - float(ref.clean)) <= 1e-12
    assert abs(p1.dirty[0] - float(ref.dirty)) <= 1e-12
    assert abs(r1.macaulay[0] - float(ref.macaulay)) <= 1e-12
    assert abs(r1.modified[0] - float(ref.modified)) <= 1e-12
    assert abs(r1.convexity[0] - float(ref.convexity)) <= 1e-12
    assert abs(r1.dv01[0] - float(ref.dv01)) <= 1e-12

    # Domain violation and huge yield underflow/overflow guarded cleanly
    with pytest.raises(YieldSolverError):
        dirty_batch(b1, [-2.5])
    with pytest.raises(YieldSolverError):
        dirty_batch(b1, [1e100])


def test_I11_determinism_and_thread_safety_8_threads() -> None:
    """I-11: Repeated calls and 8 concurrent threads on a shared Bundle are bit-identical."""
    term_sheets, settlements, yields = _generate_parity_corpus(200, seed=12345)
    bundle = build_bundle(term_sheets, settlements, WEEKENDS_ONLY)

    expected = price_batch(bundle, yields)
    again = price_batch(bundle, yields)
    assert np.array_equal(expected.clean, again.clean)
    assert np.array_equal(expected.dirty, again.dirty)

    def _worker(_: int) -> tuple[np.ndarray[tuple[int], np.dtype[np.float64]], ...]:
        res = price_batch(bundle, yields)
        return res.clean, res.dirty, res.accrued

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(_worker, range(8)))

    for clean_i, dirty_i, acc_i in results:
        assert np.array_equal(clean_i, expected.clean)
        assert np.array_equal(dirty_i, expected.dirty)
        assert np.array_equal(acc_i, expected.accrued)


def test_bench_quick_smoke() -> None:
    """run_benchmarks(quick=True) runs end-to-end and passes parity."""
    report = run_benchmarks(seed=20261206, quick=True, print_table=False)
    assert report["parity"]["passed"] is True
    assert report["environment"]["seed"] == 20261206
    assert len(report["fast_throughput"]) > 0
