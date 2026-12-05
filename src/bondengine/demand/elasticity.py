"""Demand elasticity analytics and revenue-maximizing pricing (PLAN.md §5.9).

Domain interpretation:
Computes descriptive price elasticity of demand from a primary-market / RFQ
cumulative order book (:class:`DemandLadder`), not a causal demand curve estimate.
Also exposes the bond's own price elasticity with respect to yield
(``eps_{P,y} = -D_mod * y``) via :func:`bondengine.pricing.risk.price_yield_elasticity`.

Formulas implemented:
- Arc (midpoint) elasticity between adjacent levels ``(P_1, Q_1)`` and ``(P_2, Q_2)``:
  ``E_arc = ((Q_2 - Q_1) / ((Q_1 + Q_2) / 2)) / ((P_2 - P_1) / ((P_1 + P_2) / 2))``.
- Constant elasticity (log-log OLS): closed-form Decimal regression of
  ``ln(Q_i) = a + eps * ln(P_i)`` over ``n >= 3`` points with all ``P_i, Q_i > 0``:
  ``eps = S_xy / S_xx``, ``R^2 = 1 - SSE / S_yy``, ``SE(eps) = sqrt(SSE / ((n - 2) * S_xx))``.
- Point elasticity at ``P`` on a linear segment ``Q = a + b*P``: ``E = b * (P / Q)``.
- Revenue-maximizing price: on each linear segment ``Q = a + b*P`` with ``b < 0``,
  revenue ``R(P) = P * (a + b*P)`` achieves its unconstrained maximum at ``P* = -a / (2*b)``
  (where ``|E| = 1``). Interior segment optima and ladder knots/endpoints are compared
  deterministically (ties broken by higher price).
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

from bondengine.core.decimal_ctx import D, engine_context
from bondengine.core.errors import DemandCurveError, NumericTypeError
from bondengine.demand.curve import DemandLadder
from bondengine.pricing.risk import price_yield_elasticity

_ZERO = Decimal(0)
_ONE = Decimal(1)
_TWO = Decimal(2)
_HALF = Decimal("0.5")


def _normalize_zero(x: Decimal) -> Decimal:
    return _ZERO if x == _ZERO else x


@dataclass(frozen=True)
class ElasticityFit:
    """Closed-form log-log OLS constant-elasticity regression summary."""

    epsilon: Decimal
    intercept: Decimal
    standard_error: Decimal
    r_squared: Decimal
    n: int


@dataclass(frozen=True)
class RevenuePoint:
    """Revenue-maximizing price point on the piecewise-linear demand curve."""

    price: Decimal
    quantity: Decimal
    revenue: Decimal
    elasticity: Decimal
    boundary: bool


def arc_elasticity(ladder: DemandLadder) -> tuple[Decimal, ...]:
    """Compute midpoint arc elasticity between every adjacent pair of levels in ``ladder``."""
    pts = ladder.points
    if len(pts) < 2:
        raise DemandCurveError(
            f"Arc elasticity requires at least 2 distinct price levels, got {len(pts)}",
            code="DEMAND_TOO_FEW_POINTS",
        )
    results: list[Decimal] = []
    with engine_context():
        for idx in range(len(pts) - 1):
            p1, q1 = pts[idx].price, pts[idx].quantity
            p2, q2 = pts[idx + 1].price, pts[idx + 1].quantity
            sum_q = q1 + q2
            sum_p = p1 + p2
            if sum_q == _ZERO or sum_p == _ZERO or p2 == p1:
                raise DemandCurveError(
                    f"Degenerate arc segment between ({p1}, {q1}) and ({p2}, {q2})",
                    code="DEMAND_DEGENERATE_SEGMENT",
                )
            pct_q = (q2 - q1) / (sum_q * _HALF)
            pct_p = (p2 - p1) / (sum_p * _HALF)
            results.append(_normalize_zero(pct_q / pct_p))
    return tuple(results)


def loglog_elasticity(ladder: DemandLadder) -> ElasticityFit:
    """Fit ``ln(Q) = intercept + epsilon * ln(P)`` via closed-form Decimal OLS."""
    pts = ladder.points
    n = len(pts)
    if n < 3:
        raise DemandCurveError(
            f"Log-log OLS elasticity requires at least 3 distinct price levels, got {n}",
            code="DEMAND_TOO_FEW_POINTS",
        )
    for pt in pts:
        if pt.price <= _ZERO or pt.quantity <= _ZERO:
            raise DemandCurveError(
                f"Log-log OLS requires strictly positive price and quantity, "
                f"got ({pt.price}, {pt.quantity})",
                code="DEMAND_NON_POSITIVE_LOG_INPUT",
            )

    with engine_context():
        xs = [pt.price.ln() for pt in pts]
        ys = [pt.quantity.ln() for pt in pts]
        n_dec = Decimal(n)
        x_bar = sum(xs, _ZERO) / n_dec
        y_bar = sum(ys, _ZERO) / n_dec

        s_xx = sum(((x - x_bar) * (x - x_bar) for x in xs), _ZERO)
        if s_xx <= _ZERO:
            raise DemandCurveError(
                "Log-log OLS requires non-constant prices (S_xx == 0)",
                code="DEMAND_CONSTANT_PRICE",
            )

        s_xy = sum(((x - x_bar) * (y - y_bar) for x, y in zip(xs, ys, strict=True)), _ZERO)
        s_yy = sum(((y - y_bar) * (y - y_bar) for y in ys), _ZERO)

        epsilon = _normalize_zero(s_xy / s_xx)
        intercept = _normalize_zero(y_bar - epsilon * x_bar)

        sse = sum(
            ((y - (intercept + epsilon * x)) ** 2 for x, y in zip(xs, ys, strict=True)),
            _ZERO,
        )

        if s_yy == _ZERO or sse <= _ZERO:
            r_squared = _ONE
            se = _ZERO
        else:
            raw_r2 = _ONE - sse / s_yy
            r_squared = min(_ONE, max(_ZERO, raw_r2))
            variance = sse / (Decimal(n - 2) * s_xx)
            se = _ZERO if variance <= _ZERO else variance.sqrt()

    return ElasticityFit(
        epsilon=epsilon,
        intercept=intercept,
        standard_error=_normalize_zero(se),
        r_squared=_normalize_zero(r_squared),
        n=n,
    )


def point_elasticity_at(ladder: DemandLadder, query_price: Decimal | int | str) -> Decimal:
    """Compute local piecewise-linear point elasticity ``E = (dQ/dP) * (P / Q)`` at ``query_price``."""
    try:
        px = D(query_price)
    except NumericTypeError as exc:
        raise DemandCurveError(
            f"Invalid query price: {exc.message}",
            code="DEMAND_INVALID_NUMBER",
        ) from exc

    if px <= _ZERO:
        raise DemandCurveError(
            f"Query price must be > 0, got {px}",
            code="DEMAND_NON_POSITIVE_PRICE",
        )
    pts = ladder.points
    if len(pts) < 2:
        raise DemandCurveError(
            f"Point elasticity requires at least 2 distinct price levels, got {len(pts)}",
            code="DEMAND_TOO_FEW_POINTS",
        )

    q_val = ladder.quantity_at(px)
    if q_val <= _ZERO:
        raise DemandCurveError(
            f"Cannot compute point elasticity where quantity is zero (price={px})",
            code="DEMAND_ZERO_QUANTITY_AT_PRICE",
        )

    if px > pts[0].price or px < pts[-1].price:
        return _ZERO

    with engine_context():
        seg_idx = len(pts) - 2
        for idx in range(len(pts) - 1):
            if pts[idx + 1].price < px <= pts[idx].price:
                seg_idx = idx
                break
        p_hi, p_lo = pts[seg_idx], pts[seg_idx + 1]
        slope = (p_lo.quantity - p_hi.quantity) / (p_lo.price - p_hi.price)
        return _normalize_zero(slope * (px / q_val))


def revenue_max_price(ladder: DemandLadder) -> RevenuePoint:
    """Find the revenue-maximizing price ``P`` on the piecewise-linear demand curve.

    Scans every linear segment ``Q = a + b*P`` for an interior ``|E| = 1`` optimum
    ``P* = -a / (2*b)`` and compares all interior candidates and ladder knots/endpoints.
    Ties in revenue are broken deterministically in favor of the higher price.
    ``boundary=True`` iff the winning point lies on an outer boundary (``P_max`` or ``P_min``)
    rather than an interior optimum.
    """
    pts = ladder.points
    if len(pts) < 2:
        raise DemandCurveError(
            f"Revenue maximization requires at least 2 distinct price levels, got {len(pts)}",
            code="DEMAND_TOO_FEW_POINTS",
        )

    candidates: list[RevenuePoint] = []
    with engine_context():
        for idx in range(len(pts) - 1):
            p_hi, q_hi = pts[idx].price, pts[idx].quantity
            p_lo, q_lo = pts[idx + 1].price, pts[idx + 1].quantity
            slope = (q_lo - q_hi) / (p_lo - p_hi)
            if slope < _ZERO:
                intercept = q_hi - slope * p_hi
                p_star = -intercept / (_TWO * slope)
                if p_lo < p_star < p_hi:
                    q_star = intercept + slope * p_star
                    candidates.append(
                        RevenuePoint(
                            price=p_star,
                            quantity=q_star,
                            revenue=p_star * q_star,
                            elasticity=Decimal(-1),
                            boundary=False,
                        )
                    )

        for idx, pt in enumerate(pts):
            is_outer_boundary = idx == 0 or idx == len(pts) - 1
            seg_idx = idx if idx < len(pts) - 1 else len(pts) - 2
            pt_hi, pt_lo = pts[seg_idx], pts[seg_idx + 1]
            slope = (pt_lo.quantity - pt_hi.quantity) / (pt_lo.price - pt_hi.price)
            elas = _ZERO if pt.quantity == _ZERO else _normalize_zero(slope * (pt.price / pt.quantity))
            candidates.append(
                RevenuePoint(
                    price=pt.price,
                    quantity=pt.quantity,
                    revenue=pt.price * pt.quantity,
                    elasticity=elas,
                    boundary=is_outer_boundary,
                )
            )

    return max(candidates, key=lambda c: (c.revenue, c.price, not c.boundary))


__all__ = [
    "ElasticityFit",
    "RevenuePoint",
    "arc_elasticity",
    "loglog_elasticity",
    "point_elasticity_at",
    "price_yield_elasticity",
    "revenue_max_price",
]
