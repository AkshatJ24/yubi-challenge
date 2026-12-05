"""Deterministic command-line interface for bondengine (PLAN.md §6, §7).

Subcommands:
    price, yield, schedule, curve, elasticity, batch, bench, demo, serve

Exit codes:
    0 — success
    2 — invalid input / typed :class:`BondEngineError` (emits canonical JSON error envelope)
    1 — unexpected internal error
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections.abc import Mapping, Sequence
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any, NoReturn

import numpy as np

from bondengine.api.serialization import attach_hash, canonical_json, result_hash, to_jsonable
from bondengine.core.decimal_ctx import D, engine_context
from bondengine.core.errors import (
    BondEngineError,
    DemandCurveError,
    InvalidTermSheet,
    YieldSolverError,
)
from bondengine.core.models import Period, PriceRequest, PriceResult, TermSheet
from bondengine.dates.calendars import WEEKENDS_ONLY, Calendar
from bondengine.demand import (
    Bid,
    DemandLadder,
    arc_elasticity,
    clear_discriminatory,
    clear_uniform_price,
    loglog_elasticity,
    revenue_max_price,
)
from bondengine.fast import (
    STATUS_MAX_ITER,
    STATUS_NO_BRACKET,
    STATUS_NON_POSITIVE_PRICE,
    STATUS_OK,
    build_bundle,
    price_batch,
    risk_batch,
    run_benchmarks,
    yield_batch,
)
from bondengine.market import g_spread, load_curve, pv_curve, z_spread
from bondengine.pricing import apply_preset, bump_dv01, price_from_yield
from bondengine.pricing import price as price_bond
from bondengine.schedule.generator import build_schedule

DATA_DIR: Path = Path(__file__).resolve().parent.parent / "data"


class _StrictArgumentParser(argparse.ArgumentParser):
    """ArgumentParser subclass converting CLI usage errors into typed ``InvalidTermSheet``."""

    def error(self, message: str) -> NoReturn:
        raise InvalidTermSheet(f"CLI argument error: {message}", code="CLI_INVALID_ARGUMENTS")


def _configure_deterministic_stdio() -> None:
    """Force UTF-8 + LF line endings on real stdio streams for cross-OS byte determinism (I-11)."""
    for stream in (sys.stdout, sys.stderr):
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            try:
                reconf(encoding="utf-8", newline="\n")
            except (OSError, ValueError):
                pass


def _reject_nan(token: str) -> Any:
    raise InvalidTermSheet(
        f"Non-finite JSON numeric constant {token!r} is not allowed",
        code="NON_FINITE_JSON",
    )


def _read_text_source(path_or_dash: str) -> str:
    if path_or_dash == "-":
        return sys.stdin.read()
    p = Path(path_or_dash)
    try:
        return p.read_text(encoding="utf-8-sig")
    except OSError as exc:
        raise InvalidTermSheet(
            f"Failed to read input file {p}: {exc}",
            code="CLI_IO_ERROR",
        ) from exc


def _load_json_source(path_or_dash: str) -> Any:
    text = _read_text_source(path_or_dash)
    try:
        return json.loads(text, parse_constant=_reject_nan)
    except BondEngineError:
        raise
    except json.JSONDecodeError as exc:
        raise InvalidTermSheet(
            f"Malformed JSON in {path_or_dash} at line {exc.lineno}, col {exc.colno}: {exc.msg}",
            code="INVALID_JSON",
        ) from exc


def _parse_iso_date(raw: str, label: str) -> date:
    cleaned = raw.strip()
    if len(cleaned) != 10 or cleaned[4] != "-" or cleaned[7] != "-":
        raise InvalidTermSheet(
            f"{label} must be ISO YYYY-MM-DD, got {raw!r}",
            code="INVALID_DATE",
        )
    try:
        return date.fromisoformat(cleaned)
    except ValueError as exc:
        raise InvalidTermSheet(f"Invalid {label} {raw!r}: {exc}", code="INVALID_DATE") from exc


def _load_calendar(calendar_path: str | None, ts: TermSheet | None = None) -> Calendar:
    if calendar_path is not None:
        return Calendar.from_json_file(calendar_path)
    if ts is not None and ts.calendar == "IN_SAMPLE":
        sample_cal = DATA_DIR / "holidays_sample.json"
        if sample_cal.is_file():
            return Calendar.from_json_file(sample_cal)
    return WEEKENDS_ONLY


def _load_term_sheet(path_or_dash: str, preset: str | None = None) -> TermSheet:
    raw = _load_json_source(path_or_dash)
    if not isinstance(raw, Mapping):
        raise InvalidTermSheet("Term sheet JSON must be an object", code="INVALID_TERM_SHEET")
    if "term_sheet" in raw and isinstance(raw["term_sheet"], Mapping):
        raw = raw["term_sheet"]
    if preset is not None:
        return apply_preset(preset, raw)
    return TermSheet.from_dict(raw)


def _format_price_table(ts_id: str, settlement: date, res: PriceResult, digest: str) -> str:
    lines = [
        f"Bond: {ts_id} | Settlement: {settlement.isoformat()}",
        f"  Clean: {res.clean:.6f} | Dirty: {res.dirty:.6f} | Accrued: {res.accrued:.6f}",
        f"  YTM:   {res.ytm:.6f} | MacDur: {res.macaulay:.6f} | ModDur: {res.modified:.6f}",
        (
            f"  Conv:  {res.convexity:.6f} | DV01: {res.dv01:.6f} | "
            f"Eps_Py: {res.price_yield_elasticity:.6f}"
        ),
        f"  Iters: {res.solver_iterations} | Remaining CFs: {len(res.cashflows)}",
        f"  Hash:  {digest}",
    ]
    return "\n".join(lines)


def _format_schedule_table(ts_id: str, periods: Sequence[Period]) -> str:
    header = (
        f"Schedule for {ts_id} ({len(periods)} periods)\n"
        f"{'#':>3} | {'Start':10} | {'End':10} | {'PayDate':10} | "
        f"{'Notional':>10} | {'Rate':>8} | {'Coupon':>10} | {'Principal':>10}"
    )
    rows = [header, "-" * len(header.splitlines()[-1])]
    for idx, p in enumerate(periods, start=1):
        rows.append(
            f"{idx:>3d} | {p.accrual_start.isoformat()} | {p.accrual_end.isoformat()} | "
            f"{p.pay_date.isoformat()} | {p.notional_start:>10.4f} | {p.coupon_rate:>8.5f} | "
            f"{p.coupon_amount:>10.4f} | {p.principal_paid:>10.4f}"
        )
    return "\n".join(rows)


def _cmd_price(args: argparse.Namespace) -> int:
    raw = _load_json_source(args.input)
    if not isinstance(raw, Mapping):
        raise InvalidTermSheet("Input JSON must be an object", code="INVALID_TERM_SHEET")

    if (
        "term_sheet" in raw
        and args.settlement is None
        and all(getattr(args, f, None) is None for f in ("yield_val", "clean", "dirty"))
    ):
        req = PriceRequest.from_dict(raw)
        ts = req.term_sheet
    else:
        ts_raw = raw["term_sheet"] if isinstance(raw.get("term_sheet"), Mapping) else raw
        ts = apply_preset(args.preset, ts_raw) if args.preset else TermSheet.from_dict(ts_raw)
        if args.settlement is None:
            raise InvalidTermSheet("--settlement is required", code="INVALID_PRICE_REQUEST")
        settlement = _parse_iso_date(args.settlement, "settlement")
        req_dict: dict[str, Any] = {
            "term_sheet": ts.model_dump(mode="python", by_alias=True),
            "settlement": settlement.isoformat(),
        }
        if args.yield_val is not None:
            req_dict["yield"] = args.yield_val
        if args.clean is not None:
            req_dict["clean_price"] = args.clean
        if args.dirty is not None:
            req_dict["dirty_price"] = args.dirty
        req = PriceRequest.from_dict(req_dict)

    cal = _load_calendar(args.calendar, ts)
    res = price_bond(req, cal)
    envelope = attach_hash(res)

    if args.format == "table":
        sys.stdout.write(
            _format_price_table(ts.isin_or_id, req.settlement, res, envelope["result_hash"]) + "\n"
        )
    else:
        sys.stdout.write(canonical_json(envelope) + "\n")
    return 0


def _cmd_schedule(args: argparse.Namespace) -> int:
    ts = _load_term_sheet(args.input, preset=args.preset)
    cal = _load_calendar(args.calendar, ts)
    periods = build_schedule(ts, cal)
    payload = {"id": ts.isin_or_id, "periods": periods}
    envelope = attach_hash(payload)
    if args.format == "table":
        sys.stdout.write(_format_schedule_table(ts.isin_or_id, periods) + "\n")
    else:
        sys.stdout.write(canonical_json(envelope) + "\n")
    return 0


def _cmd_curve(args: argparse.Namespace) -> int:
    ts = _load_term_sheet(args.bond, preset=args.preset)
    cal = _load_calendar(args.calendar, ts)
    settlement = _parse_iso_date(args.settlement, "settlement")
    curve = load_curve(args.curve, valuation_date=settlement)
    sched = build_schedule(ts, cal)

    pv = pv_curve(ts, sched, settlement, curve)
    req_dict: dict[str, Any] = {
        "term_sheet": ts.model_dump(mode="python", by_alias=True),
        "settlement": settlement.isoformat(),
    }
    if args.yield_val is not None:
        req_dict["yield"] = args.yield_val
    elif args.clean is not None:
        req_dict["clean_price"] = args.clean
    elif args.dirty is not None:
        req_dict["dirty_price"] = args.dirty
    else:
        req_dict["dirty_price"] = str(pv)

    priced = price_bond(PriceRequest.from_dict(req_dict), cal)
    z_res = z_spread(ts, sched, settlement, curve, priced.dirty)
    bench_freq = args.freq if args.freq is not None else (ts.frequency if ts.frequency > 0 else 2)
    g_res = g_spread(priced.ytm, curve, ts.maturity_date, freq=bench_freq)

    envelope = attach_hash(
        {
            "id": ts.isin_or_id,
            "settlement": settlement,
            "curve_name": curve.name,
            "curve_pv": pv,
            "dirty_price": priced.dirty,
            "clean_price": priced.clean,
            "ytm": priced.ytm,
            "z_spread": z_res.z_spread,
            "z_solver_iterations": z_res.solver_iterations,
            "g_spread": g_res.g_spread,
            "benchmark_par_yield": g_res.benchmark_par_yield,
        }
    )
    sys.stdout.write(canonical_json(envelope) + "\n")
    return 0


def _extract_orderbook_payload(raw: Any) -> tuple[list[dict[str, Any]], bool, Decimal | None]:
    if isinstance(raw, list):
        raw_levels: list[Any] = raw
        cumulative = False
        default_size: Decimal | None = None
    elif isinstance(raw, Mapping):
        levels_obj = raw.get("levels")
        if not isinstance(levels_obj, list):
            raise DemandCurveError(
                "Order book JSON requires a 'levels' array",
                code="DEMAND_INVALID_SCHEMA",
            )
        raw_levels = levels_obj
        cumulative = bool(raw.get("cumulative", False))
        default_size = D(raw["target_size"]) if raw.get("target_size") is not None else None
    else:
        raise DemandCurveError(
            "Order book JSON must be an object or array",
            code="DEMAND_INVALID_SCHEMA",
        )

    validated: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_levels):
        if not isinstance(item, Mapping):
            raise DemandCurveError(
                f"Order book level at index {idx} must be a JSON object",
                code="DEMAND_INVALID_SCHEMA",
            )
        validated.append(dict(item))
    return validated, cumulative, default_size


def _cmd_elasticity(args: argparse.Namespace) -> int:
    raw = _load_json_source(args.input)
    raw_levels, cumulative, default_size = _extract_orderbook_payload(raw)

    ts: TermSheet | None = None
    settlement: date | None = None
    cal = WEEKENDS_ONLY
    if args.bond is not None:
        ts = _load_term_sheet(args.bond, preset=args.preset)
        cal = _load_calendar(args.calendar, ts)
        if args.settlement is None:
            raise DemandCurveError(
                "--settlement is required with --bond",
                code="DEMAND_MISSING_YIELD_CONTEXT",
            )
        settlement = _parse_iso_date(args.settlement, "settlement")

    ladder_inputs = [
        {k: v for k, v in lvl.items() if k in ("price", "yield", "quantity")}
        for lvl in raw_levels
    ]
    ladder = DemandLadder.from_levels(
        ladder_inputs,
        cumulative=cumulative,
        term_sheet=ts,
        settlement=settlement,
        calendar=cal,
    )

    out: dict[str, Any] = {
        "levels_count": len(ladder.points),
        "dropped_zero_levels": ladder.dropped,
        "cumulative_ladder": ladder.points,
        "arc_elasticity": arc_elasticity(ladder) if len(ladder.points) >= 2 else [],
        "loglog_elasticity": loglog_elasticity(ladder) if len(ladder.points) >= 3 else None,
        "revenue_max": revenue_max_price(ladder) if len(ladder.points) >= 2 else None,
    }

    size_val = D(args.auction_size) if args.auction_size is not None else default_size
    if size_val is not None and not cumulative:
        bids: list[Bid] = []
        for idx, lvl in enumerate(raw_levels):
            qty = D(lvl["quantity"])
            if qty <= Decimal(0):
                continue
            if "price" in lvl and lvl["price"] is not None:
                px = D(lvl["price"])
            elif ts is not None and settlement is not None and "yield" in lvl:
                req = PriceRequest(term_sheet=ts, settlement=settlement, yield_=D(lvl["yield"]))
                px = price_bond(req, cal).clean
            else:
                raise DemandCurveError(
                    "Bid requires 'price' or ('yield' + --bond)",
                    code="DEMAND_INVALID_SCHEMA",
                )
            bidder = str(lvl.get("bidder_id", f"BID-{idx:04d}"))
            bids.append(Bid(bidder_id=bidder, price=px, quantity=qty))
        quantum = D(args.quantum) if args.quantum is not None else Decimal("1e-10")
        out["uniform_auction"] = clear_uniform_price(bids, size_val, quantum=quantum)
        out["discriminatory_auction"] = clear_discriminatory(bids, size_val, quantum=quantum)

    sys.stdout.write(canonical_json(attach_hash(out)) + "\n")
    return 0


def _status_to_error(status_code: int, row_index: int) -> YieldSolverError:
    if status_code == STATUS_NON_POSITIVE_PRICE:
        return YieldSolverError(
            f"Row {row_index}: target dirty price must be positive",
            code="YIELD_SOLVER_NON_POSITIVE_PRICE",
        )
    if status_code == STATUS_NO_BRACKET:
        return YieldSolverError(
            f"Row {row_index}: target price is outside attainable yield range",
            code="YIELD_SOLVER_NO_BRACKET",
        )
    if status_code == STATUS_MAX_ITER:
        return YieldSolverError(
            f"Row {row_index}: yield solver did not converge",
            code="YIELD_SOLVER_MAX_ITER",
        )
    return YieldSolverError(f"Row {row_index}: batch numeric failure", code="BATCH_NUMERIC_ERROR")


def execute_batch_requests(
    requests: Sequence[PriceRequest],
    calendar_override: Calendar | None = None,
) -> list[dict[str, Any]]:
    """Execute a batch of :class:`PriceRequest` items using the fast NumPy engine in input order.

    Returns a list of envelope dicts (each with ``result_hash``) preserving exact input order.
    """
    n = len(requests)
    if n == 0:
        return []

    term_sheets = [r.term_sheet for r in requests]
    settlements = [r.settlement for r in requests]
    calendars = [
        calendar_override if calendar_override is not None else _load_calendar(None, r.term_sheet)
        for r in requests
    ]

    bundle = build_bundle(term_sheets, settlements, calendars)
    yield_rows = [i for i, r in enumerate(requests) if r.yield_ is not None]
    price_rows = [i for i, r in enumerate(requests) if r.yield_ is None]

    ytm_arr = np.empty(n, dtype=np.float64)
    iters_arr = np.zeros(n, dtype=np.int32)
    clean_override: dict[int, Decimal] = {}
    dirty_override: dict[int, Decimal] = {}

    for idx in yield_rows:
        y_val = requests[idx].yield_
        assert y_val is not None
        ytm_arr[idx] = float(y_val)

    if price_rows:
        sub_bundle = build_bundle(
            [term_sheets[i] for i in price_rows],
            [settlements[i] for i in price_rows],
            [calendars[i] for i in price_rows],
        )
        dirty_targets = np.empty(len(price_rows), dtype=np.float64)
        for pos, idx in enumerate(price_rows):
            req = requests[idx]
            if req.dirty_price is not None:
                dirty_targets[pos] = float(req.dirty_price)
                dirty_override[idx] = req.dirty_price
            else:
                assert req.clean_price is not None
                dirty_targets[pos] = float(req.clean_price) + float(sub_bundle.accrued[pos])
                clean_override[idx] = req.clean_price

        y_solved = yield_batch(sub_bundle, dirty_targets)
        for pos, idx in enumerate(price_rows):
            st = int(y_solved.status[pos])
            if st == STATUS_OK:
                ytm_arr[idx] = float(y_solved.yields[pos])
                iters_arr[idx] = int(y_solved.iterations[pos])
            elif st == STATUS_MAX_ITER:
                # Automatic fallback to reference engine if float64 stalled
                ref_res = price_bond(requests[idx], calendars[idx])
                ytm_arr[idx] = float(ref_res.ytm)
                iters_arr[idx] = ref_res.solver_iterations
            else:
                raise _status_to_error(st, idx)

    p_res = price_batch(bundle, ytm_arr)
    r_res = risk_batch(bundle, ytm_arr)

    results: list[dict[str, Any]] = []
    with engine_context():
        for idx, req in enumerate(requests):
            acc = D(repr(float(p_res.accrued[idx])))
            if idx in clean_override:
                cln = clean_override[idx]
                drt = cln + acc
            elif idx in dirty_override:
                drt = dirty_override[idx]
                cln = drt - acc
            else:
                drt = D(repr(float(p_res.dirty[idx])))
                cln = drt - acc

            row_payload = {
                "id": req.term_sheet.isin_or_id,
                "settlement": req.settlement,
                "clean": cln,
                "dirty": drt,
                "accrued": acc,
                "ytm": D(repr(float(ytm_arr[idx]))) if req.yield_ is None else req.yield_,
                "macaulay": D(repr(float(r_res.macaulay[idx]))),
                "modified": D(repr(float(r_res.modified[idx]))),
                "convexity": D(repr(float(r_res.convexity[idx]))),
                "dv01": D(repr(float(r_res.dv01[idx]))),
                "price_yield_elasticity": D(repr(float(r_res.price_yield_elasticity[idx]))),
                "solver_iterations": int(iters_arr[idx]),
            }
            results.append(attach_hash(row_payload))
    return results


def _load_batch_requests(path_or_dash: str) -> list[PriceRequest]:
    text = _read_text_source(path_or_dash).strip()
    if not text:
        return []
    if text.startswith("["):
        arr = _load_json_source(path_or_dash)
        if not isinstance(arr, list):
            raise InvalidTermSheet(
                "Batch JSON must be an array or JSON-lines",
                code="INVALID_BATCH",
            )
        return [PriceRequest.from_dict(item) for item in arr]

    requests: list[PriceRequest] = []
    for line_no, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            item = json.loads(stripped, parse_constant=_reject_nan)
        except json.JSONDecodeError as exc:
            raise InvalidTermSheet(
                f"Malformed JSON-lines at line {line_no}: {exc.msg}",
                code="INVALID_JSON",
            ) from exc
        if not isinstance(item, Mapping):
            raise InvalidTermSheet(
                f"Batch line {line_no} must be a JSON object",
                code="INVALID_BATCH",
            )
        requests.append(PriceRequest.from_dict(item))
    return requests


def _cmd_batch(args: argparse.Namespace) -> int:
    requests = _load_batch_requests(args.input)
    cal_override = Calendar.from_json_file(args.calendar) if args.calendar else None
    rows = execute_batch_requests(requests, calendar_override=cal_override)

    for row in rows:
        sys.stdout.write(canonical_json(row) + "\n")

    if args.verify and args.verify > 0 and requests:
        rng = random.Random(20261206)
        sample_k = min(args.verify, len(requests))
        chosen = sorted(rng.sample(range(len(requests)), sample_k))
        max_price_dev = Decimal(0)
        max_yield_dev = Decimal(0)
        with engine_context():
            for idx in chosen:
                cal = (
                    cal_override
                    if cal_override is not None
                    else _load_calendar(None, requests[idx].term_sheet)
                )
                ref = price_bond(requests[idx], cal)
                max_price_dev = max(max_price_dev, abs(D(rows[idx]["dirty"]) - ref.dirty))
                max_yield_dev = max(max_yield_dev, abs(D(rows[idx]["ytm"]) - ref.ytm))
        verify_msg = canonical_json(
            {
                "verify_sample_size": sample_k,
                "max_dirty_deviation": max_price_dev,
                "max_ytm_deviation": max_yield_dev,
            }
        )
        sys.stderr.write(verify_msg + "\n")
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    report = run_benchmarks(seed=args.seed, quick=args.quick, print_table=not args.json_only)
    if args.json_only:
        sys.stdout.write(canonical_json(report) + "\n")
    return 0


def _run_demo_deterministic_pass() -> dict[str, Any]:
    """Execute all deterministic demo sections (instruments, curve, orderbook, invariants)."""
    inst_data = json.loads((DATA_DIR / "sample_instruments.json").read_text(encoding="utf-8"))
    cal_in = Calendar.from_json_file(DATA_DIR / "holidays_sample.json")
    curve = load_curve(DATA_DIR / "sample_curve.json")
    ob_data = json.loads((DATA_DIR / "sample_orderbook.json").read_text(encoding="utf-8"))

    priced_rows: list[dict[str, Any]] = []
    requests: list[PriceRequest] = []
    max_i01 = Decimal(0)
    i02_ok = True
    max_i09 = Decimal(0)

    for entry in inst_data["instruments"]:
        req_dict: dict[str, Any] = {
            "term_sheet": entry["term_sheet"],
            "settlement": entry["settlement"],
        }
        for key in ("yield", "clean_price", "dirty_price"):
            if key in entry:
                req_dict[key] = entry[key]
        req = PriceRequest.from_dict(req_dict)
        requests.append(req)
        cal = cal_in if req.term_sheet.calendar == "IN_SAMPLE" else WEEKENDS_ONLY
        sched = build_schedule(req.term_sheet, cal)
        res = price_bond(req, cal)

        # Inline I-01 & I-02 & I-09 checks
        back = price_from_yield(req.term_sheet, req.settlement, res.ytm, cal, schedule=sched)
        with engine_context():
            max_i01 = max(max_i01, abs(back.dirty - res.dirty))
            if res.dirty != res.clean + res.accrued:
                i02_ok = False
            fd_dv01 = bump_dv01(req.term_sheet, sched, req.settlement, res.ytm)
            if fd_dv01 != Decimal(0):
                max_i09 = max(max_i09, abs(res.dv01 - fd_dv01) / abs(fd_dv01))

        priced_rows.append(
            {
                "id": req.term_sheet.isin_or_id,
                "periods": len(sched),
                "clean": res.clean,
                "dirty": res.dirty,
                "accrued": res.accrued,
                "ytm": res.ytm,
                "modified": res.modified,
                "dv01": res.dv01,
                "elasticity": res.price_yield_elasticity,
            }
        )

    # Curve PV + Z-spread + G-spread on first 3 bonds
    curve_rows: list[dict[str, Any]] = []
    for req in requests[:3]:
        cal = cal_in if req.term_sheet.calendar == "IN_SAMPLE" else WEEKENDS_ONLY
        sched = build_schedule(req.term_sheet, cal)
        res = price_bond(req, cal)
        pv = pv_curve(req.term_sheet, sched, req.settlement, curve)
        z_res = z_spread(req.term_sheet, sched, req.settlement, curve, res.dirty)
        g_res = g_spread(res.ytm, curve, req.term_sheet.maturity_date, freq=2)
        curve_rows.append(
            {
                "id": req.term_sheet.isin_or_id,
                "curve_pv": pv,
                "z_spread": z_res.z_spread,
                "g_spread": g_res.g_spread,
            }
        )

    # Demand ladder + auction on sample_orderbook.json
    ladder = DemandLadder.from_levels(
        [{"price": x["price"], "quantity": x["quantity"]} for x in ob_data["levels"]],
        cumulative=bool(ob_data.get("cumulative", False)),
    )
    fit = loglog_elasticity(ladder)
    rev = revenue_max_price(ladder)
    bids = [Bid(x["bidder_id"], D(x["price"]), D(x["quantity"])) for x in ob_data["levels"]]
    auction = clear_uniform_price(bids, D(ob_data["target_size"]))

    # Inline I-04 par bond check
    par_ts = TermSheet.from_dict(
        {
            "id": "DEMO-PAR",
            "issue_date": "2024-03-15",
            "maturity_date": "2029-03-15",
            "coupon_rate": "0.06",
            "frequency": 2,
            "day_count": "ACT_ACT_ICMA",
            "bdc": "UNADJUSTED",
        }
    )
    par_res = price_from_yield(par_ts, date(2026, 3, 15), D("0.06"), WEEKENDS_ONLY)
    with engine_context():
        i04_resid = abs(par_res.clean - Decimal(100))

    # Inline I-10 fast/reference parity on the 12 sample instruments
    batch_rows = execute_batch_requests(requests)
    max_i10 = Decimal(0)
    with engine_context():
        for ref_row, fast_row in zip(priced_rows, batch_rows, strict=True):
            max_i10 = max(max_i10, abs(ref_row["dirty"] - D(fast_row["dirty"])))

    invariants = {
        "I-01": {"passed": max_i01 <= D("1e-10"), "residual": max_i01},
        "I-02": {"passed": i02_ok, "residual": Decimal(0) if i02_ok else Decimal(1)},
        "I-04": {"passed": i04_resid <= D("1e-12"), "residual": i04_resid},
        "I-09": {"passed": max_i09 <= D("1e-6"), "residual": max_i09},
        "I-10": {"passed": max_i10 <= D("1e-9"), "residual": max_i10},
    }

    return {
        "instruments": priced_rows,
        "curve_analytics": curve_rows,
        "demand": {
            "loglog_epsilon": fit.epsilon,
            "loglog_r_squared": fit.r_squared,
            "revenue_max_price": rev.price,
            "auction_cutoff_price": auction.cutoff_price,
            "auction_bid_to_cover": auction.bid_to_cover,
            "auction_total_allocated": auction.total_allocated,
        },
        "invariants": invariants,
    }


def _cmd_demo(_args: argparse.Namespace) -> int:
    run1 = _run_demo_deterministic_pass()
    run2 = _run_demo_deterministic_pass()
    hash1 = result_hash(run1)
    hash2 = result_hash(run2)
    i11_passed = hash1 == hash2

    sys.stdout.write("=== BondEngine End-to-End Demo ===\n\n")
    sys.stdout.write(
        f"{'ID':22} | {'Per':>3} | {'Clean':>10} | {'Dirty':>10} | {'Accrued':>9} | "
        f"{'YTM':>8} | {'ModDur':>7} | {'DV01':>8}\n"
    )
    sys.stdout.write("-" * 96 + "\n")
    for row in run1["instruments"]:
        sys.stdout.write(
            f"{row['id']:22} | {row['periods']:>3d} | {row['clean']:>10.4f} | "
            f"{row['dirty']:>10.4f} | {row['accrued']:>9.4f} | {row['ytm']:>8.5f} | "
            f"{row['modified']:>7.4f} | {row['dv01']:>8.5f}\n"
        )

    sys.stdout.write("\nCurve Valuation & Spreads (sample_curve.json):\n")
    for row in run1["curve_analytics"]:
        sys.stdout.write(
            f"  {row['id']:22} | CurvePV={row['curve_pv']:.4f} | "
            f"Z-Spread={row['z_spread'] * Decimal(10000):.2f}bp | "
            f"G-Spread={row['g_spread'] * Decimal(10000):.2f}bp\n"
        )

    dem = run1["demand"]
    sys.stdout.write(
        "\nPrimary-Market Elasticity & Uniform Auction (sample_orderbook.json):\n"
        f"  Log-Log Elasticity: {dem['loglog_epsilon']:.4f} "
        f"(R^2={dem['loglog_r_squared']:.4f}) | "
        f"Rev-Max Price: {dem['revenue_max_price']:.4f}\n"
        f"  Auction Cutoff: {dem['auction_cutoff_price']:.4f} | "
        f"Bid-to-Cover: {dem['auction_bid_to_cover']:.2f}x | "
        f"Allocated: {dem['auction_total_allocated']:.2f}\n\n"
    )

    bench_report = run_benchmarks(seed=20261206, quick=True, print_table=True)
    parity_ok = bool(bench_report["parity"]["passed"])
    if not parity_ok:
        run1["invariants"]["I-10"]["passed"] = False

    sys.stdout.write("\nInline Invariant Verification:\n")
    all_passed = i11_passed and parity_ok
    for inv_id, info in run1["invariants"].items():
        status_str = "PASS" if info["passed"] else "FAIL"
        all_passed = all_passed and bool(info["passed"])
        sys.stdout.write(f"  {inv_id}: {status_str} (residual={info['residual']:.3e})\n")
    sys.stdout.write(f"  I-11: {'PASS' if i11_passed else 'FAIL'} (hash_match={i11_passed})\n")
    sys.stdout.write(f"\nDemo Determinism Hash (Run 1): {hash1}\n")
    sys.stdout.write(f"Demo Determinism Hash (Run 2): {hash2}\n")

    return 0 if all_passed else 1


def _cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from bondengine.api.server import create_app

    app = create_app(max_batch_size=args.max_batch_size)
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser."""
    parser = _StrictArgumentParser(
        prog="bondengine",
        description="High-Precision Bond Pricing Engine",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    for cmd_name in ("price", "yield"):
        p_price = sub.add_parser(cmd_name, help="Price a bond or solve yield")
        p_price.add_argument("input", help="Term sheet / request JSON path or '-' for stdin")
        p_price.add_argument("--settlement", default=None, help="Settlement date YYYY-MM-DD")
        p_price.add_argument("--yield", dest="yield_val", default=None, help="Annual yield decimal")
        p_price.add_argument("--clean", default=None, help="Clean price per 100 face")
        p_price.add_argument("--dirty", default=None, help="Dirty price per 100 face")
        p_price.add_argument("--calendar", default=None, help="Holiday calendar JSON path")
        p_price.add_argument("--preset", default=None, help="Market convention preset name")
        p_price.add_argument("--format", choices=("json", "table"), default="json")
        p_price.set_defaults(handler=_cmd_price)

    p_sched = sub.add_parser("schedule", help="Generate bond cash-flow schedule")
    p_sched.add_argument("input", help="Term sheet JSON path or '-' for stdin")
    p_sched.add_argument("--calendar", default=None)
    p_sched.add_argument("--preset", default=None)
    p_sched.add_argument("--format", choices=("json", "table"), default="json")
    p_sched.set_defaults(handler=_cmd_schedule)

    p_curve = sub.add_parser("curve", help="Curve PV, Z-spread, and G-spread")
    p_curve.add_argument("--bond", required=True, help="Term sheet JSON path")
    p_curve.add_argument("--curve", required=True, help="Zero curve JSON or CSV path")
    p_curve.add_argument("--settlement", required=True, help="Settlement date YYYY-MM-DD")
    p_curve.add_argument("--yield", dest="yield_val", default=None)
    p_curve.add_argument("--clean", default=None)
    p_curve.add_argument("--dirty", default=None)
    p_curve.add_argument("--calendar", default=None)
    p_curve.add_argument("--preset", default=None)
    p_curve.add_argument("--freq", type=int, default=None, help="Benchmark par-yield frequency")
    p_curve.set_defaults(handler=_cmd_curve)

    p_elas = sub.add_parser("elasticity", help="Demand elasticity and auction clearing")
    p_elas.add_argument("input", help="Orderbook/ladder JSON path or '-' for stdin")
    p_elas.add_argument(
        "--auction-size",
        default=None,
        help="Target issue size for auction clearing",
    )
    p_elas.add_argument(
        "--quantum",
        default=None,
        help="Auction allocation quantum (default 1e-10)",
    )
    p_elas.add_argument("--bond", default=None, help="Term sheet JSON path for yield ladders")
    p_elas.add_argument("--settlement", default=None, help="Settlement date for yield ladders")
    p_elas.add_argument("--calendar", default=None)
    p_elas.add_argument("--preset", default=None)
    p_elas.set_defaults(handler=_cmd_elasticity)

    p_batch = sub.add_parser("batch", help="High-throughput batch pricing (JSON array or JSONL)")
    p_batch.add_argument("input", help="JSON array / JSON-lines file path or '-' for stdin")
    p_batch.add_argument("--calendar", default=None)
    p_batch.add_argument("--verify", type=int, default=0, help="Verify N random rows vs reference")
    p_batch.set_defaults(handler=_cmd_batch)

    p_bench = sub.add_parser("bench", help="Run deterministic benchmark and parity suite")
    p_bench.add_argument("--quick", action="store_true", help="Run fast subset of benchmarks")
    p_bench.add_argument("--seed", type=int, default=20261206)
    p_bench.add_argument("--json-only", action="store_true")
    p_bench.set_defaults(handler=_cmd_bench)

    p_demo = sub.add_parser("demo", help="Run full end-to-end sample portfolio demo")
    p_demo.set_defaults(handler=_cmd_demo)

    p_serve = sub.add_parser("serve", help="Launch FastAPI REST server via uvicorn")
    p_serve.add_argument("--host", default="0.0.0.0")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.add_argument("--max-batch-size", type=int, default=100_000)
    p_serve.set_defaults(handler=_cmd_serve)

    return parser


def _emit_error(err: BondEngineError) -> int:
    payload = canonical_json(to_jsonable(err.to_dict()))
    sys.stdout.write(payload + "\n")
    sys.stderr.write(payload + "\n")
    return 2


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint returning process exit code (0=ok, 2=invalid input, 1=unexpected)."""
    _configure_deterministic_stdio()
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
        handler = args.handler
        return int(handler(args))
    except BondEngineError as exc:
        return _emit_error(exc)
    except SystemExit as exc:
        code = exc.code
        return int(code) if isinstance(code, int) else 1
    except Exception as exc:
        err_json = canonical_json({"error": {"code": "INTERNAL_ERROR", "message": str(exc)}})
        sys.stderr.write(err_json + "\n")
        return 1
