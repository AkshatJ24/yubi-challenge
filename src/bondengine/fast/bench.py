"""Deterministic benchmark suite for reference and vectorized bond engines (PLAN.md §10).

Reports:
- Environment metadata (Python, NumPy, OS/platform, processor, CPU count, seed).
- Reference engine single-bond price and yield latency (p50/p95/p99 in microseconds).
- Fast engine batch throughput (prices/s and yields/s) over ``B in {1e3, 1e4, 1e5, 1e6}``
  and ``Kmax in {10, 40, 80}``.
- Measured speedup vs. reference on a 2,000-bond subset plus clearly labelled
  extrapolated figures for larger batches.
- Schedule build throughput with cold vs. warm LRU cache.
- Parity report (I-10): max and mean absolute errors in price and yield vs. reference.
- Peak Python heap memory via ``tracemalloc`` for the ``B = 100,000`` batch case.

All non-timing outputs (generated term sheets, settlement dates, yields, and parity
errors) are strictly deterministic for a given ``seed``.
"""

from __future__ import annotations

import json
import os
import platform
import random
import sys
import time
import tracemalloc
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from bondengine.core.decimal_ctx import D
from bondengine.core.enums import BDC, DayCount, Stub, YieldConv
from bondengine.core.models import TermSheet
from bondengine.dates.calendars import WEEKENDS_ONLY
from bondengine.fast.batch import (
    STATUS_OK,
    Bundle,
    build_bundle,
    cached_build_schedule,
    clear_schedule_cache,
    dirty_batch,
    price_batch,
    yield_batch,
)
from bondengine.pricing.reference import dirty_from_yield
from bondengine.pricing.yieldsolver import yield_from_price
from bondengine.schedule.generator import build_schedule

_DAY_COUNTS: tuple[DayCount, ...] = tuple(DayCount)
_BDCS: tuple[BDC, ...] = tuple(BDC)
_STUBS: tuple[Stub, ...] = tuple(Stub)
_COUPON_FREQS: tuple[int, ...] = (1, 2, 4, 12)


def _canonical_json_fallback(obj: Any) -> str:
    """Serialize benchmark JSON canonically (delegating to api.serialization when present)."""
    try:
        from bondengine.api.serialization import canonical_json

        return canonical_json(obj)
    except ImportError:
        return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def _generate_seeded_bonds(
    count: int,
    seed: int,
    *,
    fixed_kmax: int | None = None,
) -> tuple[list[TermSheet], list[date], NDArray[np.float64]]:
    """Deterministically generate ``count`` valid term sheets, settlements, and yields."""
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    term_sheets: list[TermSheet] = []
    settlements: list[date] = []

    for idx in range(count):
        if fixed_kmax is not None:
            freq = 2
            years = max(1, fixed_kmax // freq)
            issue = date(2024, 3, 15)
            maturity = date(issue.year + years, issue.month, issue.day)
            settle = issue + timedelta(days=rng.randint(0, 120))
            dc = rng.choice((DayCount.ACT_ACT_ICMA, DayCount.THIRTY_360_US, DayCount.ACT_365F))
            bdc = BDC.MODIFIED_FOLLOWING
            stub = Stub.SHORT_FRONT
            eom = False
        else:
            freq = rng.choice(_COUPON_FREQS)
            years = rng.randint(1, 20 if freq <= 4 else 6)
            issue = date(2020 + rng.randint(0, 4), rng.randint(1, 12), rng.randint(1, 28))
            maturity = date(issue.year + years, issue.month, issue.day)
            span_days = (maturity - issue).days
            settle = issue + timedelta(days=rng.randint(0, max(1, span_days - 40)))
            dc = rng.choice(_DAY_COUNTS)
            bdc = rng.choice(_BDCS)
            stub = rng.choice(_STUBS)
            eom = rng.choice((False, True))

        coupon_bps = rng.randint(0, 1200)
        ts = TermSheet(
            isin_or_id=f"BENCH-{idx:06d}",
            face=Decimal(100),
            issue_date=issue,
            maturity_date=maturity,
            coupon_rate=Decimal(coupon_bps) / Decimal(10000),
            frequency=freq,
            day_count=dc,
            bdc=bdc,
            eom=eom,
            stub=stub,
            yield_convention=YieldConv.PERIODIC,
        )
        term_sheets.append(ts)
        settlements.append(settle)

    yields = np.round(np_rng.uniform(-0.005, 0.18, size=count), 6).astype(np.float64)
    return term_sheets, settlements, yields


def _tile_bundle(base: Bundle, target_b: int) -> Bundle:
    """Deterministically tile a seeded base :class:`Bundle` to ``target_b`` rows."""
    if base.batch_size == target_b:
        return base
    reps = (target_b + base.batch_size - 1) // base.batch_size
    return Bundle(
        cf=np.tile(base.cf, (reps, 1))[:target_b],
        tau=np.tile(base.tau, (reps, 1))[:target_b],
        mask=np.tile(base.mask, (reps, 1))[:target_b],
        accrued=np.tile(base.accrued, reps)[:target_b],
        freq=np.tile(base.freq, reps)[:target_b],
        mode=np.tile(base.mode, reps)[:target_b],
        orig_mode=np.tile(base.orig_mode, reps)[:target_b],
        orig_freq=np.tile(base.orig_freq, reps)[:target_b],
        indices=np.arange(target_b, dtype=np.int64),
    )


def _environment_block(seed: int, n_ref: int, n_parity: int) -> dict[str, Any]:
    """Collect reproducible host environment metadata."""
    return {
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "platform": platform.platform(),
        "os": platform.system(),
        "machine": platform.machine(),
        "processor": platform.processor() or platform.machine(),
        "cpu_count": os.cpu_count() or 1,
        "seed": seed,
        "reference_n": n_ref,
        "parity_n": n_parity,
    }


def _bench_reference_latency(
    term_sheets: list[TermSheet],
    settlements: list[date],
    yields: NDArray[np.float64],
) -> dict[str, Any]:
    """Measure p50/p95/p99 single-bond reference latency after warm-up."""
    n = len(term_sheets)
    schedules = [build_schedule(ts, WEEKENDS_ONLY) for ts in term_sheets]
    y_decs = [D(repr(float(y))) for y in yields]

    # Warm-up 25 calls
    for idx in range(min(25, n)):
        p = dirty_from_yield(term_sheets[idx], schedules[idx], settlements[idx], y_decs[idx])
        yield_from_price(term_sheets[idx], schedules[idx], settlements[idx], p)

    price_ns = np.empty(n, dtype=np.int64)
    yield_ns = np.empty(n, dtype=np.int64)
    dirty_targets: list[Decimal] = []

    t_price_start = time.perf_counter_ns()
    for idx in range(n):
        t0 = time.perf_counter_ns()
        p_val = dirty_from_yield(term_sheets[idx], schedules[idx], settlements[idx], y_decs[idx])
        price_ns[idx] = time.perf_counter_ns() - t0
        dirty_targets.append(p_val)
    total_price_s = (time.perf_counter_ns() - t_price_start) / 1e9

    t_yield_start = time.perf_counter_ns()
    for idx in range(n):
        t0 = time.perf_counter_ns()
        yield_from_price(term_sheets[idx], schedules[idx], settlements[idx], dirty_targets[idx])
        yield_ns[idx] = time.perf_counter_ns() - t0
    total_yield_s = (time.perf_counter_ns() - t_yield_start) / 1e9

    def _stats(samples_ns: NDArray[np.int64], total_s: float) -> dict[str, float]:
        p50, p95, p99 = np.percentile(samples_ns, [50, 95, 99])
        return {
            "p50_us": round(float(p50) / 1e3, 3),
            "p95_us": round(float(p95) / 1e3, 3),
            "p99_us": round(float(p99) / 1e3, 3),
            "throughput_per_s": round(n / max(total_s, 1e-12), 2),
        }

    return {
        "n": n,
        "price": _stats(price_ns, total_price_s),
        "yield": _stats(yield_ns, total_yield_s),
    }


def _bench_schedule_cache(term_sheets: list[TermSheet]) -> dict[str, Any]:
    """Measure schedule build throughput with cold cache vs. warm LRU cache."""
    n = len(term_sheets)
    clear_schedule_cache()

    t0 = time.perf_counter_ns()
    for ts in term_sheets:
        cached_build_schedule(ts, WEEKENDS_ONLY, use_cache=True)
    cold_s = (time.perf_counter_ns() - t0) / 1e9

    t1 = time.perf_counter_ns()
    for ts in term_sheets:
        cached_build_schedule(ts, WEEKENDS_ONLY, use_cache=True)
    warm_s = (time.perf_counter_ns() - t1) / 1e9

    info = _cache_info_dict()
    return {
        "n": n,
        "cold_schedules_per_s": round(n / max(cold_s, 1e-12), 2),
        "warm_schedules_per_s": round(n / max(warm_s, 1e-12), 2),
        "cache_speedup": round(cold_s / max(warm_s, 1e-12), 2),
        "cache_info": info,
    }


def _cache_info_dict() -> dict[str, int]:
    from bondengine.fast.batch import schedule_cache_info

    info = schedule_cache_info()
    return {
        "hits": info.hits,
        "misses": info.misses,
        "maxsize": info.maxsize or 0,
        "currsize": info.currsize,
    }


def _bench_fast_sweep(
    seed: int,
    batch_sizes: tuple[int, ...],
    k_values: tuple[int, ...],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run vectorized kernel throughput sweep across ``(B, Kmax)`` and measure 1e5 peak RAM."""
    rows: list[dict[str, Any]] = []
    memory_1e5: dict[str, Any] = {}
    np_rng = np.random.default_rng(seed + 99)

    for k_val in k_values:
        base_n = 500
        base_ts, base_s, _ = _generate_seeded_bonds(base_n, seed + k_val, fixed_kmax=k_val)
        base_bundle = build_bundle(base_ts, base_s, WEEKENDS_ONLY)

        for b_size in batch_sizes:
            bundle = _tile_bundle(base_bundle, b_size)
            y_vec = np.round(np_rng.uniform(0.01, 0.14, size=b_size), 6).astype(np.float64)

            # Warm-up
            dirty_ref = dirty_batch(bundle, y_vec)

            measure_mem = b_size == 100_000 and k_val == 40
            if measure_mem:
                tracemalloc.start()

            t0 = time.perf_counter_ns()
            _ = price_batch(bundle, y_vec)
            price_s = (time.perf_counter_ns() - t0) / 1e9

            t1 = time.perf_counter_ns()
            y_res = yield_batch(bundle, dirty_ref)
            yield_s = (time.perf_counter_ns() - t1) / 1e9

            if measure_mem:
                current_bytes, peak_bytes = tracemalloc.get_traced_memory()
                tracemalloc.stop()
                memory_1e5 = {
                    "batch_size": b_size,
                    "k_max": bundle.k_max,
                    "current_mb": round(current_bytes / (1024 * 1024), 3),
                    "peak_mb": round(peak_bytes / (1024 * 1024), 3),
                }

            ok_count = int(np.sum(y_res.status == STATUS_OK))
            rows.append(
                {
                    "B": b_size,
                    "Kmax": bundle.k_max,
                    "prices_per_s": round(b_size / max(price_s, 1e-12), 2),
                    "yields_per_s": round(b_size / max(yield_s, 1e-12), 2),
                    "price_ms": round(price_s * 1e3, 3),
                    "yield_ms": round(yield_s * 1e3, 3),
                    "converged": ok_count,
                }
            )

    return rows, memory_1e5


def _bench_parity(n_bonds: int, seed: int) -> dict[str, Any]:
    """Compute exact deterministic parity report (I-10) against the Decimal reference engine."""
    term_sheets, settlements, yields = _generate_seeded_bonds(n_bonds, seed + 777)
    bundle = build_bundle(term_sheets, settlements, WEEKENDS_ONLY, use_cache=False)

    fast_dirty = dirty_batch(bundle, yields)
    ref_dirty = np.empty(n_bonds, dtype=np.float64)
    for idx in range(n_bonds):
        sched = build_schedule(term_sheets[idx], WEEKENDS_ONLY)
        y_dec = D(repr(float(yields[idx])))
        ref_dirty[idx] = float(dirty_from_yield(term_sheets[idx], sched, settlements[idx], y_dec))

    y_solved = yield_batch(bundle, ref_dirty)
    price_err = np.abs(fast_dirty - ref_dirty)
    yield_err = np.abs(y_solved.yields - yields)

    return {
        "n": n_bonds,
        "all_converged": bool(np.all(y_solved.status == STATUS_OK)),
        "max_abs_price_err": float(np.max(price_err)),
        "mean_abs_price_err": float(np.mean(price_err)),
        "max_abs_yield_err": float(np.max(yield_err)),
        "mean_abs_yield_err": float(np.mean(yield_err)),
        "price_tol": 1e-9,
        "yield_tol": 1e-12,
        "passed": bool(
            np.all(y_solved.status == STATUS_OK)
            and float(np.max(price_err)) <= 1e-9
            and float(np.max(yield_err)) <= 1e-12
        ),
    }


def format_benchmark_table(report: dict[str, Any]) -> str:
    """Format a human-readable ASCII summary table of benchmark metrics."""
    env = report["environment"]
    ref = report["reference_latency"]
    spd = report["speedup_vs_reference"]
    par = report["parity"]
    sch = report["schedule_cache"]

    lines = [
        "=== BondEngine Benchmark Report ===",
        (
            f"Python {env['python_version']} | NumPy {env['numpy_version']} | "
            f"{env['os']} ({env['processor']}) | CPUs={env['cpu_count']} | seed={env['seed']}"
        ),
        "",
        f"Reference Latency (N={ref['n']}):",
        (
            f"  Price: p50={ref['price']['p50_us']:.1f} us, "
            f"p95={ref['price']['p95_us']:.1f} us, p99={ref['price']['p99_us']:.1f} us "
            f"({ref['price']['throughput_per_s']:.1f}/s)"
        ),
        (
            f"  Yield: p50={ref['yield']['p50_us']:.1f} us, "
            f"p95={ref['yield']['p95_us']:.1f} us, p99={ref['yield']['p99_us']:.1f} us "
            f"({ref['yield']['throughput_per_s']:.1f}/s)"
        ),
        "",
        "Fast Batch Throughput (tiled from seeded schedules):",
        f"  {'B':>9} | {'Kmax':>4} | {'Prices/s':>14} | {'Yields/s':>14} | {'Price ms':>9} | {'Yield ms':>9}",
        "  " + "-" * 72,
    ]
    for row in report["fast_throughput"]:
        lines.append(
            f"  {row['B']:>9d} | {row['Kmax']:>4d} | {row['prices_per_s']:>14,.1f} | "
            f"{row['yields_per_s']:>14,.1f} | {row['price_ms']:>9.2f} | {row['yield_ms']:>9.2f}"
        )
    lines.extend(
        [
            "",
            (
                f"Speedup (measured on N={spd['measured_n']}): "
                f"price={spd['measured_price_speedup']}x, yield={spd['measured_yield_speedup']}x | "
                f"extrapolated_peak_price={spd['extrapolated_peak_price_speedup']}x (extrapolated)"
            ),
            (
                f"Schedule Cache (N={sch['n']}): cold={sch['cold_schedules_per_s']:.1f}/s, "
                f"warm={sch['warm_schedules_per_s']:.1f}/s ({sch['cache_speedup']}x)"
            ),
            (
                f"Parity (I-10, N={par['n']}): max|dP|={par['max_abs_price_err']:.3e}, "
                f"max|dy|={par['max_abs_yield_err']:.3e}, passed={par['passed']}"
            ),
        ]
    )
    mem = report.get("memory_1e5") or {}
    if mem:
        lines.append(
            f"Memory (B={mem['batch_size']}, K={mem['k_max']}): "
            f"peak={mem['peak_mb']:.2f} MB (tracemalloc)"
        )
    return "\n".join(lines)


def run_benchmarks(
    seed: int = 20261206,
    quick: bool = False,
    *,
    output_json_path: str | Path | None = None,
    print_table: bool = True,
) -> dict[str, Any]:
    """Execute the full (or quick) benchmark suite, print summary table, and return report dict."""
    n_ref = 300 if quick else 2000
    n_parity = 1000 if quick else 10000
    batch_sizes = (1_000, 10_000, 100_000) if quick else (1_000, 10_000, 100_000, 1_000_000)
    k_values = (10, 40) if quick else (10, 40, 80)

    ref_ts, ref_settles, ref_yields = _generate_seeded_bonds(n_ref, seed)
    ref_latency = _bench_reference_latency(ref_ts, ref_settles, ref_yields)
    sched_bench = _bench_schedule_cache(ref_ts)

    # Measured speedup on the exact same N-bond subset (ref_ts)
    sub_bundle = build_bundle(ref_ts, ref_settles, WEEKENDS_ONLY)
    sub_dirty = dirty_batch(sub_bundle, ref_yields)

    t0 = time.perf_counter_ns()
    _ = price_batch(sub_bundle, ref_yields)
    fast_sub_price_s = (time.perf_counter_ns() - t0) / 1e9

    t1 = time.perf_counter_ns()
    _ = yield_batch(sub_bundle, sub_dirty)
    fast_sub_yield_s = (time.perf_counter_ns() - t1) / 1e9

    fast_rows, memory_1e5 = _bench_fast_sweep(seed, batch_sizes, k_values)
    parity = _bench_parity(n_parity, seed)

    fast_sub_price_tps = n_ref / max(fast_sub_price_s, 1e-12)
    fast_sub_yield_tps = n_ref / max(fast_sub_yield_s, 1e-12)
    peak_fast_price_tps = max(r["prices_per_s"] for r in fast_rows)
    peak_fast_yield_tps = max(r["yields_per_s"] for r in fast_rows)

    report: dict[str, Any] = {
        "environment": _environment_block(seed, n_ref, n_parity),
        "reference_latency": ref_latency,
        "fast_throughput": fast_rows,
        "speedup_vs_reference": {
            "measured_n": n_ref,
            "measured_price_speedup": round(
                fast_sub_price_tps / max(ref_latency["price"]["throughput_per_s"], 1e-12),
                2,
            ),
            "measured_yield_speedup": round(
                fast_sub_yield_tps / max(ref_latency["yield"]["throughput_per_s"], 1e-12),
                2,
            ),
            "extrapolated_peak_price_speedup": round(
                peak_fast_price_tps / max(ref_latency["price"]["throughput_per_s"], 1e-12),
                2,
            ),
            "extrapolated_peak_yield_speedup": round(
                peak_fast_yield_tps / max(ref_latency["yield"]["throughput_per_s"], 1e-12),
                2,
            ),
            "extrapolated_note": (
                "extrapolated peak speedup compares max tiled batch throughput against "
                "measured reference throughput"
            ),
        },
        "schedule_cache": sched_bench,
        "parity": parity,
        "memory_1e5": memory_1e5,
    }

    if print_table:
        sys.stdout.write(format_benchmark_table(report) + "\n")
    if output_json_path is not None:
        Path(output_json_path).write_text(_canonical_json_fallback(report), encoding="utf-8")

    return report
