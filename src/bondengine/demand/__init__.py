"""Primary-market book-building demand curve, elasticity, and auction clearing.

Domain interpretation (PLAN.md Section 5.9):
This package models primary-market / RFQ book-building for fixed-income issuance,
where investors submit bids expressed as ``(price, quantity)`` or ``(yield, quantity)``.
Demand elasticity measures the percentage change in cumulative quantity demanded per
percentage change in price and is strictly descriptive of the supplied order book
(not a causal structural estimate). We also expose the bond's own price elasticity
with respect to yield (``eps_{P,y} = -D_mod * y``).
"""

from __future__ import annotations

from bondengine.demand.auction import (
    Allocation,
    AuctionResult,
    Bid,
    clear_discriminatory,
    clear_uniform_price,
    implied_cutoff_yield,
)
from bondengine.demand.curve import DemandLadder, DemandPoint
from bondengine.demand.elasticity import (
    ElasticityFit,
    RevenuePoint,
    arc_elasticity,
    loglog_elasticity,
    point_elasticity_at,
    price_yield_elasticity,
    revenue_max_price,
)

__all__ = [
    "Allocation",
    "AuctionResult",
    "Bid",
    "DemandLadder",
    "DemandPoint",
    "ElasticityFit",
    "RevenuePoint",
    "arc_elasticity",
    "clear_discriminatory",
    "clear_uniform_price",
    "implied_cutoff_yield",
    "loglog_elasticity",
    "point_elasticity_at",
    "price_yield_elasticity",
    "revenue_max_price",
]
