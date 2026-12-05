"""Analytic fixed-income risk measures and finite-difference bump verifiers.

Conventions implemented (PLAN.md Section 5.7 & multi-mode generalization):
- Macaulay duration: ``D_mac = (sum t_k * PV_k) / P_dirty`` (years).
- Modified duration: ``D_mod = -P'(y) / P_dirty`` across all compounding modes
  (equals ``D_mac / (1 + y/f)`` for PERIODIC N>1, ``D_mac / (1 + y)`` for ANNUAL,
  ``D_mac`` for CONTINUOUS, and ``sum(CF_k * t_k / (1 + y*t_k)^2) / P_dirty`` for
  SIMPLE / PERIODIC N=1).
- Convexity: ``C = P''(y) / P_dirty``.
- DV01: ``D_mod * P_dirty * 0.0001`` (price change per 1bp yield move, per 100 face).
- Price-yield elasticity: ``eps_{P,y} = -D_mod * y`` (dirty price basis).
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date
from decimal import Decimal

from bondengine.core.decimal_ctx import D, engine_context
from bondengine.core.errors import YieldSolverError
from bondengine.core.models import Period, TermSheet
from bondengine.pricing.reference import (
    PricingTerms,
    dirty_from_yield,
    evaluate_price_and_derivatives,
    extract_pricing_terms,
)

_ZERO = Decimal(0)
_TWO = Decimal(2)
_ONE_BP = Decimal("0.0001")


def _normalize_zero(x: Decimal) -> Decimal:
    return _ZERO if x == _ZERO else x


def price_yield_elasticity(modified_duration: Decimal, y: Decimal) -> Decimal:
    """Compute bond price elasticity with respect to yield: ``-D_mod * y``."""
    with engine_context():
        return _normalize_zero(-D(modified_duration) * D(y))


def risk_measures_from_terms(terms: PricingTerms, y: Decimal) -> dict[str, Decimal]:
    """Compute ``macaulay``, ``modified``, ``convexity``, and ``dv01`` from pre-built terms."""
    y_dec = D(y)
    with engine_context():
        dirty, mac_num, dp_dy, d2p_dy2 = evaluate_price_and_derivatives(terms, y_dec)
        if dirty <= _ZERO:
            raise YieldSolverError(
                f"Dirty price must be positive to compute risk measures, got {dirty}",
                code="YIELD_SOLVER_NON_POSITIVE_PRICE",
            )
        macaulay = _normalize_zero(mac_num / dirty)
        modified = _normalize_zero(-dp_dy / dirty)
        convexity = _normalize_zero(d2p_dy2 / dirty)
        dv01 = _normalize_zero(modified * dirty * _ONE_BP)
    return {
        "macaulay": macaulay,
        "modified": modified,
        "convexity": convexity,
        "dv01": dv01,
    }


def risk_measures(
    ts: TermSheet,
    schedule: Sequence[Period],
    settlement: date,
    y: Decimal,
) -> dict[str, Decimal]:
    """Compute analytic risk measures (``macaulay``, ``modified``, ``convexity``, ``dv01``)."""
    terms = extract_pricing_terms(ts, schedule, settlement)
    return risk_measures_from_terms(terms, y)


def bump_dv01(
    ts: TermSheet,
    schedule: Sequence[Period],
    settlement: date,
    y: Decimal,
    bump: Decimal = _ONE_BP,
) -> Decimal:
    """Compute central finite-difference DV01 via yield bump-and-reprice (default 1bp)."""
    y_dec = D(y)
    h = D(bump)
    if h <= _ZERO:
        raise YieldSolverError(f"Bump size must be positive, got {h}", code="INVALID_YIELD")
    with engine_context():
        p_down = dirty_from_yield(ts, schedule, settlement, y_dec - h)
        p_up = dirty_from_yield(ts, schedule, settlement, y_dec + h)
        return _normalize_zero(((p_down - p_up) / (_TWO * h)) * _ONE_BP)


def bump_convexity(
    ts: TermSheet,
    schedule: Sequence[Period],
    settlement: date,
    y: Decimal,
    bump: Decimal = _ONE_BP,
) -> Decimal:
    """Compute central second-difference convexity via yield bump-and-reprice (default 1bp)."""
    y_dec = D(y)
    h = D(bump)
    if h <= _ZERO:
        raise YieldSolverError(f"Bump size must be positive, got {h}", code="INVALID_YIELD")
    with engine_context():
        p_down = dirty_from_yield(ts, schedule, settlement, y_dec - h)
        p_mid = dirty_from_yield(ts, schedule, settlement, y_dec)
        p_up = dirty_from_yield(ts, schedule, settlement, y_dec + h)
        if p_mid <= _ZERO:
            raise YieldSolverError(
                f"Dirty price must be positive to compute convexity, got {p_mid}",
                code="YIELD_SOLVER_NON_POSITIVE_PRICE",
            )
        return _normalize_zero((p_up - _TWO * p_mid + p_down) / (h * h * p_mid))
