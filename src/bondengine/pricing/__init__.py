"""Reference Decimal pricing, yield solving, analytic risk, and market presets."""

from __future__ import annotations

from bondengine.core.decimal_ctx import engine_context
from bondengine.core.errors import InvalidTermSheet
from bondengine.core.models import PriceRequest, PriceResult
from bondengine.dates.calendars import Calendar
from bondengine.pricing.presets import PRESET_CONFIDENCE, PRESETS, apply_preset, get_preset
from bondengine.pricing.reference import (
    PricingTerms,
    accrued_interest,
    dirty_from_yield,
    discount_factor,
    evaluate_price_and_derivatives,
    extract_pricing_terms,
    price_from_yield,
)
from bondengine.pricing.risk import (
    bump_convexity,
    bump_dv01,
    price_yield_elasticity,
    risk_measures,
    risk_measures_from_terms,
)
from bondengine.pricing.yieldsolver import yield_from_clean, yield_from_price
from bondengine.schedule.generator import build_schedule


def price(request: PriceRequest, calendar: Calendar) -> PriceResult:
    """High-level deterministic pricing dispatcher for yield, clean, or dirty price requests.

    Builds the schedule once and guarantees ``dirty == clean + accrued`` exactly (I-02).
    """
    ts = request.term_sheet
    sched = build_schedule(ts, calendar)

    if request.yield_ is not None:
        return price_from_yield(
            ts,
            request.settlement,
            request.yield_,
            calendar,
            schedule=sched,
            solver_iterations=0,
        )

    if request.clean_price is not None:
        ytm, iters = yield_from_clean(ts, sched, request.settlement, request.clean_price)
        res = price_from_yield(
            ts,
            request.settlement,
            ytm,
            calendar,
            schedule=sched,
            solver_iterations=iters,
        )
        with engine_context():
            return res.model_copy(
                update={
                    "clean": request.clean_price,
                    "dirty": request.clean_price + res.accrued,
                }
            )

    if request.dirty_price is not None:
        ytm, iters = yield_from_price(ts, sched, request.settlement, request.dirty_price)
        res = price_from_yield(
            ts,
            request.settlement,
            ytm,
            calendar,
            schedule=sched,
            solver_iterations=iters,
        )
        with engine_context():
            return res.model_copy(
                update={
                    "dirty": request.dirty_price,
                    "clean": request.dirty_price - res.accrued,
                }
            )

    raise InvalidTermSheet(
        "PriceRequest must specify one of yield, clean_price, or dirty_price",
        code="INVALID_PRICE_REQUEST",
    )


__all__ = [
    "PRESETS",
    "PRESET_CONFIDENCE",
    "PricingTerms",
    "accrued_interest",
    "apply_preset",
    "bump_convexity",
    "bump_dv01",
    "dirty_from_yield",
    "discount_factor",
    "evaluate_price_and_derivatives",
    "extract_pricing_terms",
    "get_preset",
    "price",
    "price_from_yield",
    "price_yield_elasticity",
    "risk_measures",
    "risk_measures_from_terms",
    "yield_from_clean",
    "yield_from_price",
]
