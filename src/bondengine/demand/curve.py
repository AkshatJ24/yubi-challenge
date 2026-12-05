"""Immutable primary-market demand ladder and piecewise-linear demand curve (PLAN.md §5.9).

Domain interpretation:
Models the primary-market / RFQ book-building view of a bond issue where investors
submit bids as ``(price, quantity)`` or ``(yield, quantity)``. Yield bids are converted
to clean prices exclusively via :func:`bondengine.pricing.price` so pricing conventions
have a single source of truth. Demand quantities are descriptive of the supplied book,
not a causal estimate.

Normalization & extrapolation policy:
- Stored internally as cumulative demand sorted by ``price`` DESCENDING (higher price
  corresponds to lower yield and weakly lower cumulative demand).
- Per-level inputs (``cumulative=False``): zero-quantity levels are dropped and counted
  in ``dropped``; equal-price levels are merged by summing quantities before cumulation.
- Cumulative inputs (``cumulative=True``): exact duplicate ``(price, quantity)`` rows
  are deduplicated; duplicate prices with conflicting cumulative quantities or decreasing
  cumulative quantities as price falls raise :class:`DemandCurveError`.
- :meth:`DemandLadder.quantity_at`: piecewise-linear interpolation between adjacent
  price levels, with flat extrapolation beyond ``[P_min, P_max]`` (returns ``Q(P_max)``
  above ``P_max`` and ``Q(P_min)`` below ``P_min``; never negative).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import Any

from bondengine.core.decimal_ctx import D, engine_context
from bondengine.core.errors import DemandCurveError, NumericTypeError
from bondengine.core.models import PriceRequest, TermSheet
from bondengine.dates.calendars import WEEKENDS_ONLY, Calendar
from bondengine.pricing import price as price_bond

_ZERO = Decimal(0)


def _coerce_demand_decimal(value: Any, field: str) -> Decimal:
    """Convert a strict input to finite Decimal, mapping failures to :class:`DemandCurveError`."""
    try:
        return D(value)
    except NumericTypeError as exc:
        raise DemandCurveError(
            f"Invalid {field}: {exc.message}",
            code="DEMAND_INVALID_NUMBER",
        ) from exc


@dataclass(frozen=True)
class DemandPoint:
    """Single validated ``(price, quantity)`` point on a demand ladder."""

    price: Decimal
    quantity: Decimal

    def __post_init__(self) -> None:
        p = _coerce_demand_decimal(self.price, "price")
        q = _coerce_demand_decimal(self.quantity, "quantity")
        if p <= _ZERO:
            raise DemandCurveError(
                f"Demand price must be > 0, got {p}",
                code="DEMAND_NON_POSITIVE_PRICE",
            )
        if q < _ZERO:
            raise DemandCurveError(
                f"Demand quantity must be >= 0, got {q}",
                code="DEMAND_NEGATIVE_QUANTITY",
            )
        object.__setattr__(self, "price", p)
        object.__setattr__(self, "quantity", q)


def _extract_raw_level(
    entry: DemandPoint | Mapping[str, Any],
    idx: int,
    *,
    term_sheet: TermSheet | None,
    settlement: date | None,
    calendar: Calendar,
) -> tuple[Decimal, Decimal]:
    """Extract ``(price, quantity)`` from a ``DemandPoint`` or dict (price or yield level)."""
    if isinstance(entry, DemandPoint):
        return entry.price, entry.quantity
    if not isinstance(entry, Mapping):
        raise DemandCurveError(
            f"Ladder level[{idx}] must be a DemandPoint or mapping, got {type(entry).__name__}",
            code="DEMAND_INVALID_SCHEMA",
        )

    allowed = frozenset({"price", "yield", "quantity"})
    extra = set(entry.keys()) - allowed
    if extra:
        raise DemandCurveError(
            f"Ladder level[{idx}] has unexpected keys: {sorted(extra)}",
            code="DEMAND_INVALID_SCHEMA",
        )

    has_price = entry.get("price") is not None
    has_yield = entry.get("yield") is not None
    if has_price == has_yield:
        raise DemandCurveError(
            f"Ladder level[{idx}] must specify exactly one of 'price' or 'yield'",
            code="DEMAND_INVALID_SCHEMA",
        )
    if entry.get("quantity") is None:
        raise DemandCurveError(
            f"Ladder level[{idx}] is missing required 'quantity'",
            code="DEMAND_INVALID_SCHEMA",
        )

    qty = _coerce_demand_decimal(entry["quantity"], f"level[{idx}].quantity")
    if qty < _ZERO:
        raise DemandCurveError(
            f"Ladder level[{idx}] quantity must be >= 0, got {qty}",
            code="DEMAND_NEGATIVE_QUANTITY",
        )

    if has_price:
        px = _coerce_demand_decimal(entry["price"], f"level[{idx}].price")
        if px <= _ZERO:
            raise DemandCurveError(
                f"Ladder level[{idx}] price must be > 0, got {px}",
                code="DEMAND_NON_POSITIVE_PRICE",
            )
        return px, qty

    if term_sheet is None or settlement is None:
        raise DemandCurveError(
            "Yield-based demand ladders require both term_sheet and settlement",
            code="DEMAND_MISSING_YIELD_CONTEXT",
        )
    y_val = _coerce_demand_decimal(entry["yield"], f"level[{idx}].yield")
    req = PriceRequest(term_sheet=term_sheet, settlement=settlement, yield_=y_val)
    res = price_bond(req, calendar)
    if res.clean <= _ZERO:
        raise DemandCurveError(
            f"Yield {y_val} at level[{idx}] converted to non-positive clean price {res.clean}",
            code="DEMAND_NON_POSITIVE_PRICE",
        )
    return res.clean, qty


def _normalize_per_level(pairs: list[tuple[Decimal, Decimal]]) -> tuple[tuple[DemandPoint, ...], int]:
    """Drop zero-quantity levels, merge equal prices by sum, and build cumulative ladder."""
    dropped = 0
    by_price: dict[Decimal, Decimal] = {}
    with engine_context():
        for px, qty in pairs:
            if qty == _ZERO:
                dropped += 1
                continue
            by_price[px] = by_price.get(px, _ZERO) + qty

        if not by_price:
            raise DemandCurveError(
                "Demand ladder has no positive-quantity levels",
                code="DEMAND_ZERO_TOTAL_QUANTITY",
            )

        cumulative_points: list[DemandPoint] = []
        running = _ZERO
        for px in sorted(by_price.keys(), reverse=True):
            running += by_price[px]
            cumulative_points.append(DemandPoint(price=px, quantity=running))

    return tuple(cumulative_points), dropped


def _normalize_cumulative(
    pairs: list[tuple[Decimal, Decimal]],
) -> tuple[tuple[DemandPoint, ...], int]:
    """Validate cumulative levels, dedupe exact duplicate prices, and check monotonicity."""
    by_price: dict[Decimal, Decimal] = {}
    for px, qty in pairs:
        if px in by_price:
            if by_price[px] != qty:
                raise DemandCurveError(
                    f"Conflicting cumulative quantities at price {px}: {by_price[px]} vs {qty}",
                    code="DEMAND_CONFLICTING_DUPLICATE_PRICE",
                )
            continue
        by_price[px] = qty

    sorted_prices = sorted(by_price.keys(), reverse=True)
    points: list[DemandPoint] = []
    prev_q: Decimal | None = None
    for px in sorted_prices:
        q = by_price[px]
        if prev_q is not None and q < prev_q:
            raise DemandCurveError(
                f"Cumulative demand decreased as price fell at price {px}: {prev_q} -> {q}",
                code="NON_MONOTONE_CUMULATIVE",
            )
        prev_q = q
        points.append(DemandPoint(price=px, quantity=q))

    if not points or points[-1].quantity == _ZERO:
        raise DemandCurveError(
            "Demand ladder has zero total cumulative quantity",
            code="DEMAND_ZERO_TOTAL_QUANTITY",
        )
    return tuple(points), 0


@dataclass(frozen=True)
class DemandLadder:
    """Immutable, normalized cumulative demand curve sorted by price DESCENDING."""

    points: tuple[DemandPoint, ...]
    dropped: int = 0
    source_cumulative: bool = False

    def __post_init__(self) -> None:
        if not self.points:
            raise DemandCurveError(
                "DemandLadder requires at least one DemandPoint",
                code="DEMAND_EMPTY_LADDER",
            )
        for idx in range(1, len(self.points)):
            prev = self.points[idx - 1]
            curr = self.points[idx]
            if curr.price >= prev.price:
                raise DemandCurveError(
                    f"DemandLadder prices must be strictly descending: "
                    f"{prev.price} -> {curr.price}",
                    code="DEMAND_UNSORTED_PRICES",
                )
            if curr.quantity < prev.quantity:
                raise DemandCurveError(
                    f"DemandLadder cumulative quantities must be non-decreasing: "
                    f"{prev.quantity} -> {curr.quantity}",
                    code="NON_MONOTONE_CUMULATIVE",
                )

    @classmethod
    def from_levels(
        cls,
        levels: Sequence[DemandPoint | Mapping[str, Any]],
        *,
        cumulative: bool = False,
        term_sheet: TermSheet | None = None,
        settlement: date | None = None,
        calendar: Calendar = WEEKENDS_ONLY,
    ) -> DemandLadder:
        """Build a validated cumulative :class:`DemandLadder` from price or yield levels."""
        if not levels:
            raise DemandCurveError(
                "Demand ladder input must not be empty",
                code="DEMAND_EMPTY_LADDER",
            )
        pairs = [
            _extract_raw_level(
                entry,
                idx,
                term_sheet=term_sheet,
                settlement=settlement,
                calendar=calendar,
            )
            for idx, entry in enumerate(levels)
        ]
        if cumulative:
            pts, dropped = _normalize_cumulative(pairs)
        else:
            pts, dropped = _normalize_per_level(pairs)
        return cls(points=pts, dropped=dropped, source_cumulative=cumulative)

    def quantity_at(self, query_price: Decimal | int | str) -> Decimal:
        """Evaluate cumulative quantity demanded at ``query_price`` via piecewise-linear interpolation.

        Extrapolation policy: flat outside ``[P_min, P_max]`` (returns ``points[0].quantity``
        for ``query_price >= P_max`` and ``points[-1].quantity`` for ``query_price <= P_min``),
        which guarantees non-negativity and monotonicity everywhere.
        """
        px = _coerce_demand_decimal(query_price, "price")
        if px <= _ZERO:
            raise DemandCurveError(
                f"Query price must be > 0, got {px}",
                code="DEMAND_NON_POSITIVE_PRICE",
            )
        if px >= self.points[0].price:
            return self.points[0].quantity
        if px <= self.points[-1].price:
            return self.points[-1].quantity

        with engine_context():
            for idx in range(len(self.points) - 1):
                p_hi = self.points[idx]
                p_lo = self.points[idx + 1]
                if p_lo.price <= px <= p_hi.price:
                    if px == p_hi.price:
                        return p_hi.quantity
                    if px == p_lo.price:
                        return p_lo.quantity
                    weight = (p_hi.price - px) / (p_hi.price - p_lo.price)
                    return p_hi.quantity + weight * (p_lo.quantity - p_hi.quantity)

        return self.points[-1].quantity
