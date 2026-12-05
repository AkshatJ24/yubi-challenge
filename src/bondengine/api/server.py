"""FastAPI REST service exposing deterministic bond pricing, curves, and demand analytics.

Concurrency Architecture Note:
All endpoints are defined as synchronous pure functions (``def``) rather than ``async def``.
Because fixed-income valuation, Decimal root-finding, and NumPy array kernels are CPU-bound
rather than I/O-bound, production deployments should scale horizontally by sharding across
multiple OS worker processes (e.g., ``uvicorn --workers N``), not by increasing Python
threads within a single GIL-bound process.
"""

from __future__ import annotations

import datetime as dt
import json
from collections.abc import Awaitable, Callable
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from pydantic import AliasChoices, BaseModel, ConfigDict, Field

from bondengine import __version__
from bondengine.api.cli import DATA_DIR, execute_batch_requests
from bondengine.api.serialization import attach_hash, canonical_json, to_jsonable
from bondengine.core.decimal_ctx import D
from bondengine.core.enums import BDC, DayCount, Stub, YieldConv
from bondengine.core.errors import BondEngineError, CurveError, DemandCurveError, InvalidTermSheet
from bondengine.core.models import PriceRequest, StrictDecimal, TermSheet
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
from bondengine.market import CurveInterpMethod, ZeroCurve, g_spread, pv_curve, z_spread
from bondengine.pricing import PRESET_CONFIDENCE, PRESETS
from bondengine.pricing import price as price_bond
from bondengine.schedule.generator import build_schedule

UI_INDEX_PATH: Path = Path(__file__).resolve().parent / "ui" / "index.html"
DEFAULT_MAX_BODY_BYTES: int = 10 * 1024 * 1024  # 10 MB
DEFAULT_MAX_BATCH_SIZE: int = 100_000


class _CanonicalJSONResponse(Response):
    """HTTP response emitting exact byte-identical canonical JSON."""

    media_type = "application/json"

    def render(self, content: Any) -> bytes:
        return canonical_json(content).encode("utf-8")


class ScheduleRequest(BaseModel):
    """Request body for ``POST /schedule``."""

    model_config = ConfigDict(frozen=True, extra="forbid", populate_by_name=True)

    term_sheet: TermSheet
    calendar: dict[str, Any] | None = None


class BatchPriceRequest(BaseModel):
    """Request body for ``POST /price/batch``."""

    model_config = ConfigDict(frozen=True, extra="forbid", populate_by_name=True)

    requests: list[PriceRequest]


class CurvePillarPayload(BaseModel):
    """Single zero-curve pillar accepted by ``POST /curve/spreads``."""

    model_config = ConfigDict(frozen=True, extra="forbid", populate_by_name=True)

    tenor_years: StrictDecimal | None = None
    date: dt.date | None = None
    zero_rate: StrictDecimal


class CurveSpreadsRequest(BaseModel):
    """Request body for ``POST /curve/spreads``."""

    model_config = ConfigDict(frozen=True, extra="forbid", populate_by_name=True)

    term_sheet: TermSheet
    settlement: date
    pillars: list[CurvePillarPayload]
    interpolation: str = "LOG_LINEAR_DF"
    dirty_price: StrictDecimal | None = None
    clean_price: StrictDecimal | None = None
    yield_: StrictDecimal | None = Field(
        default=None,
        validation_alias=AliasChoices("yield", "yield_"),
        serialization_alias="yield",
    )
    benchmark_frequency: int | None = None


class ElasticityRequest(BaseModel):
    """Request body for ``POST /elasticity``."""

    model_config = ConfigDict(frozen=True, extra="forbid", populate_by_name=True)

    levels: list[dict[str, Any]]
    cumulative: bool = False
    term_sheet: TermSheet | None = None
    settlement: date | None = None


class AuctionBidPayload(BaseModel):
    """Single auction bid accepted by ``POST /auction``."""

    model_config = ConfigDict(frozen=True, extra="forbid", populate_by_name=True)

    bidder_id: str | None = None
    price: StrictDecimal
    quantity: StrictDecimal


class AuctionRequest(BaseModel):
    """Request body for ``POST /auction``."""

    model_config = ConfigDict(frozen=True, extra="forbid", populate_by_name=True)

    bids: list[AuctionBidPayload]
    size: StrictDecimal
    quantum: StrictDecimal = Decimal("1e-10")
    discriminatory: bool = False


def _resolve_calendar(ts: TermSheet, cal_dict: dict[str, Any] | None = None) -> Calendar:
    if cal_dict is not None:
        return Calendar.from_dict(cal_dict)
    if ts.calendar == "IN_SAMPLE":
        sample_path = DATA_DIR / "holidays_sample.json"
        if sample_path.is_file():
            return Calendar.from_json_file(sample_path)
    return WEEKENDS_ONLY


def _format_request_validation_error(exc: RequestValidationError) -> dict[str, dict[str, str]]:
    parts: list[str] = []
    for err in exc.errors():
        loc = ".".join(str(x) for x in err.get("loc", ()))
        msg = str(err.get("msg", "validation error"))
        parts.append(f"{loc}: {msg}" if loc else msg)
    return {"error": {"code": "INVALID_REQUEST", "message": "; ".join(parts)}}


def create_app(
    *,
    max_body_bytes: int = DEFAULT_MAX_BODY_BYTES,
    max_batch_size: int = DEFAULT_MAX_BATCH_SIZE,
) -> FastAPI:
    """Create and configure the deterministic BondEngine FastAPI application."""
    app = FastAPI(
        title="BondEngine API",
        version=__version__,
        description="Deterministic high-precision fixed-income pricing and analytics service",
    )

    @app.middleware("http")
    async def _enforce_body_size_limit(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        content_len = request.headers.get("content-length")
        if content_len is not None and content_len.isdigit() and int(content_len) > max_body_bytes:
            return JSONResponse(
                status_code=413,
                content={
                    "error": {
                        "code": "REQUEST_BODY_TOO_LARGE",
                        "message": f"Request body exceeds limit of {max_body_bytes} bytes",
                    }
                },
            )
        body = await request.body()
        if len(body) > max_body_bytes:
            return JSONResponse(
                status_code=413,
                content={
                    "error": {
                        "code": "REQUEST_BODY_TOO_LARGE",
                        "message": f"Request body exceeds limit of {max_body_bytes} bytes",
                    }
                },
            )
        return await call_next(request)

    @app.exception_handler(BondEngineError)
    async def _handle_bond_engine_error(_request: Request, exc: BondEngineError) -> Response:
        return _CanonicalJSONResponse(status_code=422, content=exc.to_dict())

    @app.exception_handler(RequestValidationError)
    async def _handle_validation_error(_request: Request, exc: RequestValidationError) -> Response:
        return _CanonicalJSONResponse(
            status_code=422,
            content=_format_request_validation_error(exc),
        )

    @app.get("/health")
    def health() -> Response:
        return _CanonicalJSONResponse(content={"status": "ok", "version": __version__})

    @app.get("/conventions")
    def conventions() -> Response:
        payload = {
            "day_counts": [e.value for e in DayCount],
            "business_day_conventions": [e.value for e in BDC],
            "stubs": [e.value for e in Stub],
            "yield_conventions": [e.value for e in YieldConv],
            "curve_interpolations": [e.value for e in CurveInterpMethod],
            "presets": {name: dict(vals) for name, vals in sorted(PRESETS.items())},
            "preset_confidence": dict(sorted(PRESET_CONFIDENCE.items())),
        }
        return _CanonicalJSONResponse(content=payload)

    @app.post("/price")
    def post_price(req: PriceRequest) -> Response:
        cal = _resolve_calendar(req.term_sheet)
        res = price_bond(req, cal)
        return _CanonicalJSONResponse(content=attach_hash(res))

    @app.post("/price/batch")
    def post_price_batch(req: BatchPriceRequest) -> Response:
        if len(req.requests) > max_batch_size:
            raise InvalidTermSheet(
                f"Batch size {len(req.requests)} exceeds limit of {max_batch_size}",
                code="BATCH_SIZE_LIMIT_EXCEEDED",
            )
        rows = execute_batch_requests(req.requests)
        return _CanonicalJSONResponse(content=attach_hash({"count": len(rows), "results": rows}))

    @app.post("/schedule")
    def post_schedule(req: ScheduleRequest) -> Response:
        cal = _resolve_calendar(req.term_sheet, req.calendar)
        periods = build_schedule(req.term_sheet, cal)
        return _CanonicalJSONResponse(
            content=attach_hash({"id": req.term_sheet.isin_or_id, "periods": periods})
        )

    @app.post("/curve/spreads")
    def post_curve_spreads(req: CurveSpreadsRequest) -> Response:
        raw_pillars: list[tuple[date | Decimal, Decimal]] = []
        for idx, p in enumerate(req.pillars):
            if (p.tenor_years is None) == (p.date is None):
                raise CurveError(
                    f"pillars[{idx}] must specify exactly one of 'tenor_years' or 'date'",
                    code="CURVE_INVALID_PILLARS",
                )
            x_val: date | Decimal = p.date if p.date is not None else p.tenor_years  # type: ignore[assignment]
            raw_pillars.append((x_val, p.zero_rate))

        curve = ZeroCurve.from_pillars(
            raw_pillars,
            valuation_date=req.settlement,
            interpolation=req.interpolation,
        )
        cal = _resolve_calendar(req.term_sheet)
        sched = build_schedule(req.term_sheet, cal)
        pv = pv_curve(req.term_sheet, sched, req.settlement, curve)

        price_req_dict: dict[str, Any] = {
            "term_sheet": req.term_sheet.model_dump(mode="python", by_alias=True),
            "settlement": req.settlement.isoformat(),
        }
        provided = sum(x is not None for x in (req.yield_, req.clean_price, req.dirty_price))
        if provided > 1:
            raise InvalidTermSheet(
                "Specify at most one of yield_, clean_price, or dirty_price",
                code="INVALID_PRICE_REQUEST",
            )
        if req.yield_ is not None:
            price_req_dict["yield"] = str(req.yield_)
        elif req.clean_price is not None:
            price_req_dict["clean_price"] = str(req.clean_price)
        elif req.dirty_price is not None:
            price_req_dict["dirty_price"] = str(req.dirty_price)
        else:
            price_req_dict["dirty_price"] = str(pv)

        priced = price_bond(PriceRequest.from_dict(price_req_dict), cal)
        z_res = z_spread(req.term_sheet, sched, req.settlement, curve, priced.dirty)
        b_freq = (
            req.benchmark_frequency
            if req.benchmark_frequency is not None
            else (req.term_sheet.frequency if req.term_sheet.frequency > 0 else 2)
        )
        g_res = g_spread(priced.ytm, curve, req.term_sheet.maturity_date, freq=b_freq)
        payload = {
            "id": req.term_sheet.isin_or_id,
            "settlement": req.settlement,
            "curve_pv": pv,
            "dirty_price": priced.dirty,
            "clean_price": priced.clean,
            "ytm": priced.ytm,
            "z_spread": z_res.z_spread,
            "z_solver_iterations": z_res.solver_iterations,
            "g_spread": g_res.g_spread,
            "benchmark_par_yield": g_res.benchmark_par_yield,
        }
        return _CanonicalJSONResponse(content=attach_hash(payload))

    @app.post("/elasticity")
    def post_elasticity(req: ElasticityRequest) -> Response:
        cal = _resolve_calendar(req.term_sheet) if req.term_sheet is not None else WEEKENDS_ONLY
        ladder = DemandLadder.from_levels(
            req.levels,
            cumulative=req.cumulative,
            term_sheet=req.term_sheet,
            settlement=req.settlement,
            calendar=cal,
        )
        if len(ladder.points) < 2:
            raise DemandCurveError(
                "Elasticity analysis requires at least 2 distinct price levels",
                code="DEMAND_TOO_FEW_POINTS",
            )
        payload = {
            "levels_count": len(ladder.points),
            "dropped_zero_levels": ladder.dropped,
            "cumulative_ladder": ladder.points,
            "arc_elasticity": arc_elasticity(ladder),
            "loglog_elasticity": loglog_elasticity(ladder) if len(ladder.points) >= 3 else None,
            "revenue_max": revenue_max_price(ladder),
        }
        return _CanonicalJSONResponse(content=attach_hash(payload))

    @app.post("/auction")
    def post_auction(req: AuctionRequest) -> Response:
        bids = [Bid(b.bidder_id, b.price, b.quantity) for b in req.bids]
        res = (
            clear_discriminatory(bids, req.size, quantum=req.quantum)
            if req.discriminatory
            else clear_uniform_price(bids, req.size, quantum=req.quantum)
        )
        return _CanonicalJSONResponse(content=attach_hash(to_jsonable(res)))

    if UI_INDEX_PATH.is_file():

        @app.get("/", include_in_schema=False)
        def serve_ui() -> FileResponse:
            return FileResponse(UI_INDEX_PATH, media_type="text/html")

    # Sanity-check json import is referenced for mypy/ruff cleanliness
    _ = json.dumps
    _ = D
    if UI_INDEX_PATH.is_file():

        @app.get("/", include_in_schema=False)
        def serve_ui() -> FileResponse:
            return FileResponse(UI_INDEX_PATH, media_type="text/html")

    return app
