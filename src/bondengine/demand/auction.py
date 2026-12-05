"""Deterministic uniform-price and discriminatory bond auction clearing (PLAN.md §5.9).

Clearing guarantees (I-12):
- Bids are sorted deterministically by ``(-price, bidder_id, -quantity)`` so shuffling
  the input bid list never alters allocations, cut-off price, or summary metrics.
- Uniform-price auction: all bids strictly above cut-off are filled in full; bids at
  the cut-off price are allocated pro-rata using largest-remainder rounding at the
  configurable ``lot`` quantum (default ``Decimal(1)``), with ties broken deterministically
  by ``(bidder_id ASC, quantity DESC)``.
- Exact conservation: when ``sum(bid.quantity) >= size``, ``sum(allocations) == size``
  holds with exact Decimal equality and every ``allocation <= bid.quantity``.
- Undersubscribed auctions (``sum(bid.quantity) < size``): all bids are filled in full,
  ``cut_off_price`` equals the lowest bid price, ``fully_subscribed=False``,
  ``undersubscribed=True``, and ``bid_to_cover < 1``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from decimal import ROUND_FLOOR, Decimal

from bondengine.core.decimal_ctx import D, engine_context
from bondengine.core.errors import DemandCurveError, NumericTypeError
from bondengine.core.models import TermSheet
from bondengine.dates.calendars import WEEKENDS_ONLY, Calendar
from bondengine.pricing.yieldsolver import yield_from_clean
from bondengine.schedule.generator import build_schedule

_ZERO = Decimal(0)
_ONE = Decimal(1)


def _coerce_auction_decimal(value: Decimal | int | str, field: str) -> Decimal:
    """Convert strict numeric input to finite Decimal, wrapping errors as ``DemandCurveError``."""
    try:
        return D(value)
    except NumericTypeError as exc:
        raise DemandCurveError(
            f"Invalid auction {field}: {exc.message}",
            code="AUCTION_INVALID_NUMBER",
        ) from exc


DEFAULT_QUANTUM: Decimal = Decimal("1e-10")


@dataclass(frozen=True)
class Bid:
    """Single primary-market auction bid (missing or empty bidder_id normalizes to '')."""

    bidder_id: str | None
    price: Decimal
    quantity: Decimal

    def __post_init__(self) -> None:
        norm_id = _norm_bid_id(self.bidder_id)
        px = _coerce_auction_decimal(self.price, "price")
        qty = _coerce_auction_decimal(self.quantity, "quantity")
        if px <= _ZERO:
            raise DemandCurveError(
                f"Bid price must be > 0, got {px}",
                code="AUCTION_NON_POSITIVE_PRICE",
            )
        if qty <= _ZERO:
            raise DemandCurveError(
                f"Bid quantity must be > 0, got {qty}",
                code="AUCTION_NON_POSITIVE_QUANTITY",
            )
        object.__setattr__(self, "bidder_id", norm_id)
        object.__setattr__(self, "price", px)
        object.__setattr__(self, "quantity", qty)

@dataclass(frozen=True)
class Allocation:
    """Deterministic fill record for a single bid."""

    bidder_id: str
    bid_price: Decimal
    clearing_price: Decimal
    bid_quantity: Decimal
    allocated_quantity: Decimal
    fill_ratio: Decimal


@dataclass(frozen=True)
class AuctionResult:
    """Complete deterministic auction clearing output."""

    auction_type: str
    target_size: Decimal
    total_allocated: Decimal
    total_demand: Decimal
    cutoff_price: Decimal
    weighted_average_price: Decimal
    bid_to_cover: Decimal
    fully_subscribed: bool
    undersubscribed: bool
    allocations: tuple[Allocation, ...]


def _sort_bids_deterministic(bids: Sequence[Bid]) -> list[tuple[int, Bid]]:
    """Sort ``(input_index, bid)`` by price DESC, bid_id ASC, quantity DESC, input_index ASC."""
    return sorted(
        enumerate(bids),
        key=lambda pair: (-pair[1].price, _norm_bid_id(pair[1].bidder_id), -pair[1].quantity, pair[0]),
    )

def _allocate_pro_rata_largest_remainder(
    marginal_entries: Sequence[tuple[int, Bid]],
    remaining: Decimal,
    quantum: Decimal,
) -> list[Decimal]:
    """Allocate ``remaining`` across marginal bids via largest-remainder with cap-and-redistribute.

    Tie-break key (D8/F1): largest fractional remainder DESC, ``bid_id`` ASC,
    ``quantity`` DESC, then original ``input_index`` ASC. Any bid whose remaining room
    is smaller than ``quantum`` is capped at its bid quantity and the excess stays in
    ``leftover`` to be redistributed in the same loop (F4).
    """
    with engine_context():
        total_marginal = sum((bid.quantity for _, bid in marginal_entries), _ZERO)
        n = len(marginal_entries)
        exact_shares = [remaining * bid.quantity / total_marginal for _, bid in marginal_entries]

        allocs: list[Decimal] = []
        remainders: list[Decimal] = []
        for idx, share in enumerate(exact_shares):
            bid_qty = marginal_entries[idx][1].quantity
            n_quanta = (share / quantum).to_integral_value(rounding=ROUND_FLOOR)
            base_alloc = min(n_quanta * quantum, bid_qty)
            allocs.append(base_alloc)
            remainders.append(share - base_alloc)

        leftover = remaining - sum(allocs, _ZERO)

        order = sorted(
            range(n),
            key=lambda i: (
                -remainders[i],
                _norm_bid_id(marginal_entries[i][1].bidder_id),
                -marginal_entries[i][1].quantity,
                marginal_entries[i][0],
            ),
        )

        while leftover > _ZERO:
            distributed = _ZERO
            for idx in order:
                if leftover <= _ZERO:
                    break
                bid_qty = marginal_entries[idx][1].quantity
                room = bid_qty - allocs[idx]
                if room <= _ZERO:
                    continue
                step = min(quantum, leftover, room)
                allocs[idx] += step
                leftover -= step
                distributed += step
            if distributed == _ZERO:
                break

        return allocs

def _clear_auction(
    bids: Sequence[Bid],
    size: Decimal | int | str,
    *,
    quantum: Decimal | int | str,
    discriminatory: bool,
) -> AuctionResult:
    """Shared deterministic clearing engine for uniform-price and discriminatory auctions."""
    if not bids:
        raise DemandCurveError("Auction requires at least one bid", code="AUCTION_EMPTY_BIDS")
    target_size = _coerce_auction_decimal(size, "size")
    quantum_dec = _coerce_auction_decimal(quantum, "quantum")
    if target_size <= _ZERO:
        raise DemandCurveError(
            f"Auction target size must be > 0, got {target_size}",
            code="AUCTION_NON_POSITIVE_SIZE",
        )
    if quantum_dec <= _ZERO:
        raise DemandCurveError(
            f"Auction quantum must be > 0, got {quantum_dec}",
            code="AUCTION_NON_POSITIVE_LOT",
        )

    ordered = _sort_bids_deterministic(bids)
    auction_type = "DISCRIMINATORY" if discriminatory else "UNIFORM_PRICE"

    with engine_context():
        total_demand = sum((b.quantity for _, b in ordered), _ZERO)
        bid_to_cover = total_demand / target_size

        if total_demand < target_size:
            cutoff = ordered[-1][1].price
            allocs = tuple(
                Allocation(
                    bidder_id=_norm_bid_id(b.bidder_id),
                    bid_price=b.price,
                    clearing_price=b.price if discriminatory else cutoff,
                    bid_quantity=b.quantity,
                    allocated_quantity=b.quantity,
                    fill_ratio=_ONE,
                )
                for _, b in ordered
            )
            wap = (
                sum((a.clearing_price * a.allocated_quantity for a in allocs), _ZERO) / total_demand
                if discriminatory
                else cutoff
            )
            return AuctionResult(
                auction_type=auction_type,
                target_size=target_size,
                total_allocated=total_demand,
                total_demand=total_demand,
                cutoff_price=cutoff,
                weighted_average_price=wap,
                bid_to_cover=bid_to_cover,
                fully_subscribed=False,
                undersubscribed=True,
                allocations=allocs,
            )

        groups: list[tuple[Decimal, list[tuple[int, Bid]]]] = []
        for entry in ordered:
            px = entry[1].price
            if not groups or groups[-1][0] != px:
                groups.append((px, [entry]))
            else:
                groups[-1][1].append(entry)

        cumulative = _ZERO
        cutoff_idx = 0
        for g_idx, (_, grp) in enumerate(groups):
            cumulative += sum((b.quantity for _, b in grp), _ZERO)
            if cumulative >= target_size:
                cutoff_idx = g_idx
                break

        cutoff_price = groups[cutoff_idx][0]
        filled_above = sum(
            (b.quantity for _, grp in groups[:cutoff_idx] for _, b in grp),
            _ZERO,
        )
        remaining = target_size - filled_above
        marginal_group = groups[cutoff_idx][1]
        marginal_allocs = _allocate_pro_rata_largest_remainder(
            marginal_group, remaining, quantum_dec
        )

        alloc_records: list[Allocation] = []
        for g_idx, (_, grp) in enumerate(groups):
            if g_idx < cutoff_idx:
                for _, b in grp:
                    alloc_records.append(
                        Allocation(
                            bidder_id=_norm_bid_id(b.bidder_id),
                            bid_price=b.price,
                            clearing_price=b.price if discriminatory else cutoff_price,
                            bid_quantity=b.quantity,
                            allocated_quantity=b.quantity,
                            fill_ratio=_ONE,
                        )
                    )
            elif g_idx == cutoff_idx:
                for (_, b), alloc_q in zip(grp, marginal_allocs, strict=True):
                    alloc_records.append(
                        Allocation(
                            bidder_id=_norm_bid_id(b.bidder_id),
                            bid_price=b.price,
                            clearing_price=b.price if discriminatory else cutoff_price,
                            bid_quantity=b.quantity,
                            allocated_quantity=alloc_q,
                            fill_ratio=alloc_q / b.quantity,
                        )
                    )
            else:
                for _, b in grp:
                    alloc_records.append(
                        Allocation(
                            bidder_id=_norm_bid_id(b.bidder_id),
                            bid_price=b.price,
                            clearing_price=b.price if discriminatory else cutoff_price,
                            bid_quantity=b.quantity,
                            allocated_quantity=_ZERO,
                            fill_ratio=_ZERO,
                        )
                    )

        total_alloc = sum((a.allocated_quantity for a in alloc_records), _ZERO)
        wap = (
            sum((a.clearing_price * a.allocated_quantity for a in alloc_records), _ZERO)
            / total_alloc
            if discriminatory
            else cutoff_price
        )
        return AuctionResult(
            auction_type=auction_type,
            target_size=target_size,
            total_allocated=total_alloc,
            total_demand=total_demand,
            cutoff_price=cutoff_price,
            weighted_average_price=wap,
            bid_to_cover=bid_to_cover,
            fully_subscribed=True,
            undersubscribed=False,
            allocations=tuple(alloc_records),
        )

def clear_uniform_price(
    bids: Sequence[Bid],
    size: Decimal | int | str,
    *,
    quantum: Decimal | int | str = DEFAULT_QUANTUM,
    lot: Decimal | int | str | None = None,
) -> AuctionResult:
    """Clear a uniform-price auction for target issue ``size`` (default quantum ``1e-10``)."""
    eff_quantum = lot if lot is not None else quantum
    return _clear_auction(bids, size, quantum=eff_quantum, discriminatory=False)

def clear_discriminatory(
    bids: Sequence[Bid],
    size: Decimal | int | str,
    *,
    quantum: Decimal | int | str = DEFAULT_QUANTUM,
    lot: Decimal | int | str | None = None,
) -> AuctionResult:
    """Clear a discriminatory (pay-as-bid) auction (default quantum ``1e-10``)."""
    eff_quantum = lot if lot is not None else quantum
    return _clear_auction(bids, size, quantum=eff_quantum, discriminatory=True)

def implied_cutoff_yield(
    ts: TermSheet,
    settlement: date,
    cutoff_clean_price: Decimal | int | str,
    *,
    calendar: Calendar = WEEKENDS_ONLY,
) -> Decimal:
    """Solve for the bond's implied yield at the auction ``cutoff_clean_price``."""
    clean_px = _coerce_auction_decimal(cutoff_clean_price, "cutoff_clean_price")
    sched = build_schedule(ts, calendar)
    ytm, _ = yield_from_clean(ts, sched, settlement, clean_px)
    return ytm

def _norm_bid_id(raw: str | None) -> str:
    """Normalize optional or empty bidder_id to a stripped string (missing id -> '')."""
    if raw is None:
        return ""
    if not isinstance(raw, str):
        raise DemandCurveError(
            f"Bid bidder_id must be a string or None, got {type(raw).__name__}",
            code="AUCTION_INVALID_BIDDER",
        )
    return raw.strip()
