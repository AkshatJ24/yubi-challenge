"""Unit, edge-case, and property tests for primary-market demand, elasticity, and auctions.

Covers:
- I-12 (monotone ladder -> arc elasticities <= 0; auction sum(alloc) == size exactly;
  alloc_i <= qty_i; strictly better bids filled first; cutoff <= every fully-filled bid;
  permutation invariance under bid shuffling)
- I-14 (invalid ladders, non-monotone cumulative curves, bad bids raise DemandCurveError)
- E-19 (ties, duplicate prices, single point, zero quantities, non-monotone cumulative,
  undersubscribed auction)
- E-22 (malformed ladder dicts, unknown keys, float rejection, invalid prices/quantities)
"""

from __future__ import annotations

import random
from collections import Counter
from datetime import date, datetime
from decimal import Decimal

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from tests.conftest import assert_dec_close

from bondengine.api.serialization import canonical_json
from bondengine.core.decimal_ctx import D, engine_context
from bondengine.core.errors import DemandCurveError, InvalidTermSheet
from bondengine.core.models import PriceRequest, TermSheet
from bondengine.dates.calendars import Calendar
from bondengine.demand import (
    Bid,
    DemandLadder,
    DemandPoint,
    arc_elasticity,
    clear_discriminatory,
    clear_uniform_price,
    implied_cutoff_yield,
    loglog_elasticity,
    point_elasticity_at,
    price_yield_elasticity,
    revenue_max_price,
)
from bondengine.demand.auction import DEFAULT_QUANTUM, Allocation, AuctionResult
from bondengine.pricing import price as price_bond


def _sample_bond() -> TermSheet:
    return TermSheet.from_dict(
        {
            "id": "DEMAND-BOND-001",
            "face": "100",
            "issue_date": "2024-03-15",
            "maturity_date": "2029-03-15",
            "coupon_rate": "0.075",
            "frequency": 2,
            "day_count": "ACT_ACT_ICMA",
            "bdc": "UNADJUSTED",
            "yield_convention": "PERIODIC",
        }
    )


def test_arc_elasticity_hand_verified() -> None:
    """Hand-verified midpoint arc elasticity for (100, 1000) -> (99, 1100) equals -199/21."""
    ladder = DemandLadder.from_levels(
        [
            {"price": "100", "quantity": "1000"},
            {"price": "99", "quantity": "1100"},
        ],
        cumulative=True,
    )
    arcs = arc_elasticity(ladder)
    assert len(arcs) == 1
    with engine_context():
        expected = -Decimal(199) / Decimal(21)
    assert_dec_close(arcs[0], expected, tol="1e-30")
    assert_dec_close(arcs[0], "-9.4761904762", tol="1e-10")


def test_loglog_elasticity_constant_and_hand_verified_four_point() -> None:
    """Constant elasticity Q = A * P^(-2) yields eps = -2, R^2 = 1 to 1e-20; 4-pt OLS exact."""
    # Exact constant-elasticity ladder: Q = 160,000,000 * P^(-2)
    const_ladder = DemandLadder.from_levels(
        [
            {"price": "100", "quantity": "16000"},
            {"price": "80", "quantity": "25000"},
            {"price": "50", "quantity": "64000"},
            {"price": "40", "quantity": "100000"},
        ],
        cumulative=True,
    )
    fit_exact = loglog_elasticity(const_ladder)
    assert fit_exact.n == 4
    assert_dec_close(fit_exact.epsilon, "-2", tol="1e-20")
    assert_dec_close(fit_exact.r_squared, "1", tol="1e-20")
    assert_dec_close(fit_exact.standard_error, "0", tol="1e-20")

    # Hand-verified non-collinear 4-point ladder using powers of 2 so ln(2) cancels exactly:
    # P = [128, 64, 32, 16], Q = [16, 64, 128, 512] -> eps = -1.6, R^2 = 64/65, SE = sqrt(0.02)
    ols_ladder = DemandLadder.from_levels(
        [
            {"price": "128", "quantity": "16"},
            {"price": "64", "quantity": "64"},
            {"price": "32", "quantity": "128"},
            {"price": "16", "quantity": "512"},
        ],
        cumulative=True,
    )
    fit_ols = loglog_elasticity(ols_ladder)
    assert fit_ols.n == 4
    with engine_context():
        expected_r2 = Decimal(64) / Decimal(65)
        expected_se = Decimal("0.02").sqrt()
    assert_dec_close(fit_ols.epsilon, "-1.6", tol="1e-28")
    assert_dec_close(fit_ols.r_squared, expected_r2, tol="1e-28")
    assert_dec_close(fit_ols.standard_error, expected_se, tol="1e-28")


def test_revenue_max_linear_interior_and_boundary_cases() -> None:
    """Linear Q = 1000 - 5P maximizes revenue at P=100; inelastic ladder hits boundary flag."""
    linear_ladder = DemandLadder.from_levels(
        [
            {"price": "160", "quantity": "200"},
            {"price": "120", "quantity": "400"},
            {"price": "80", "quantity": "600"},
            {"price": "40", "quantity": "800"},
        ],
        cumulative=True,
    )
    rev = revenue_max_price(linear_ladder)
    assert rev.boundary is False
    assert rev.price == Decimal(100)
    assert rev.quantity == Decimal(500)
    assert rev.revenue == Decimal(50000)
    assert rev.elasticity == Decimal(-1)

    # Check point elasticity at P=100 equals -1 and quantity_at flat extrapolation works
    assert point_elasticity_at(linear_ladder, "100") == Decimal(-1)
    assert linear_ladder.quantity_at("200") == Decimal(200)
    assert linear_ladder.quantity_at("10") == Decimal(800)
    assert point_elasticity_at(linear_ladder, "200") == Decimal(0)

    # Inelastic ladder where no interior |E| = 1 point exists -> boundary=True at P_max=100
    inelastic_ladder = DemandLadder.from_levels(
        [
            {"price": "100", "quantity": "950"},
            {"price": "90", "quantity": "970"},
            {"price": "80", "quantity": "990"},
        ],
        cumulative=True,
    )
    rev_bnd = revenue_max_price(inelastic_ladder)
    assert rev_bnd.boundary is True
    assert rev_bnd.price == Decimal(100)
    assert rev_bnd.revenue == Decimal(95000)


def test_yield_based_ladder_conversion_and_implied_cutoff_yield(
    weekends_only_calendar: Calendar,
) -> None:
    """Yield bids convert via engine price(); auction cutoff clean price round-trips to yield."""
    ts = _sample_bond()
    settlement = date(2026, 3, 15)
    yield_levels = [
        {"yield": "0.070", "quantity": "300"},
        {"yield": "0.075", "quantity": "400"},
        {"yield": "0.080", "quantity": "500"},
    ]
    ladder = DemandLadder.from_levels(
        yield_levels,
        cumulative=False,
        term_sheet=ts,
        settlement=settlement,
        calendar=weekends_only_calendar,
    )
    assert len(ladder.points) == 3
    # Lowest yield (7.0%) -> highest price -> smallest cumulative demand (300)
    p_70 = price_bond(
        PriceRequest(term_sheet=ts, settlement=settlement, yield_=D("0.070")),
        weekends_only_calendar,
    )
    p_75 = price_bond(
        PriceRequest(term_sheet=ts, settlement=settlement, yield_=D("0.075")),
        weekends_only_calendar,
    )
    assert ladder.points[0].price == p_70.clean
    assert ladder.points[0].quantity == Decimal(300)
    assert ladder.points[1].price == p_75.clean
    assert ladder.points[1].quantity == Decimal(700)

    # Round-trip cutoff clean price back to implied cutoff yield
    cutoff_y = implied_cutoff_yield(ts, settlement, ladder.points[1].price, calendar=weekends_only_calendar)
    assert_dec_close(cutoff_y, "0.075", tol="1e-10")

    # Bond's own price-yield elasticity == -D_mod * y
    assert p_75.price_yield_elasticity == price_yield_elasticity(p_75.modified, D("0.075"))


def test_five_bid_auction_hand_verified_uniform_and_discriminatory() -> None:
    """Hand-verified 5-bid auction clearing (size=1000, lot=1) with pro-rata at margin."""
    bids = [
        Bid("B5", D("99.50"), D("350")),
        Bid("B3", D("100.00"), D("200")),
        Bid("B1", D("101.00"), D("300")),
        Bid("B4", D("100.00"), D("250")),
        Bid("B2", D("100.50"), D("400")),
    ]
    u_res = clear_uniform_price(bids, "1000", lot="1")
    assert u_res.fully_subscribed is True
    assert u_res.undersubscribed is False
    assert u_res.cutoff_price == D("100.00")
    assert u_res.weighted_average_price == D("100.00")
    assert u_res.total_allocated == Decimal(1000)
    assert u_res.total_demand == Decimal(1500)
    assert u_res.bid_to_cover == Decimal("1.5")

    by_bidder = {a.bidder_id: a.allocated_quantity for a in u_res.allocations}
    assert by_bidder == {
        "B1": Decimal(300),
        "B2": Decimal(400),
        "B3": Decimal(133),
        "B4": Decimal(167),
        "B5": Decimal(0),
    }

    d_res = clear_discriminatory(bids, "1000", lot="1")
    assert d_res.cutoff_price == D("100.00")
    assert d_res.weighted_average_price == D("100.50")
    assert d_res.total_allocated == Decimal(1000)


def test_E19_undersubscribed_auction() -> None:
    """E-19: Undersubscribed auction fills all bids, sets lowest bid as cutoff, flags properly."""
    bids = [
        Bid("B1", D("101"), D("200")),
        Bid("B2", D("99.5"), D("300")),
    ]
    res = clear_uniform_price(bids, "1000")
    assert res.fully_subscribed is False
    assert res.undersubscribed is True
    assert res.cutoff_price == D("99.5")
    assert res.total_allocated == Decimal(500)
    assert res.bid_to_cover == Decimal("0.5")
    assert all(a.allocated_quantity == a.bid_quantity for a in res.allocations)


def test_E19_E22_I14_edge_cases_and_error_handling() -> None:
    """E-19/E-22/I-14: Ties, zero quantities, single point, non-monotone, malformed inputs."""
    # Per-level: equal prices merged by sum, zero-quantity levels dropped & counted
    merged = DemandLadder.from_levels(
        [
            {"price": "100", "quantity": "100"},
            {"price": "100", "quantity": "150"},
            {"price": "99", "quantity": "0"},
            {"price": "98", "quantity": "200"},
        ],
        cumulative=False,
    )
    assert merged.dropped == 1
    assert merged.points == (
        DemandPoint(D("100"), D("250")),
        DemandPoint(D("98"), D("450")),
    )

    # Cumulative: exact duplicate rows deduped; conflicting duplicate prices raise
    deduped = DemandLadder.from_levels(
        [
            {"price": "100", "quantity": "250"},
            {"price": "100", "quantity": "250"},
            {"price": "98", "quantity": "450"},
        ],
        cumulative=True,
    )
    assert len(deduped.points) == 2

    with pytest.raises(DemandCurveError) as exc_conflict:
        DemandLadder.from_levels(
            [
                {"price": "100", "quantity": "250"},
                {"price": "100", "quantity": "300"},
            ],
            cumulative=True,
        )
    assert exc_conflict.value.code == "DEMAND_CONFLICTING_DUPLICATE_PRICE"

    # Non-monotone cumulative demand raises NON_MONOTONE_CUMULATIVE
    with pytest.raises(DemandCurveError) as exc_nonmono:
        DemandLadder.from_levels(
            [
                {"price": "100", "quantity": "500"},
                {"price": "99", "quantity": "400"},
            ],
            cumulative=True,
        )
    assert exc_nonmono.value.code == "NON_MONOTONE_CUMULATIVE"

    # Single point raises on arc_elasticity, loglog_elasticity, and revenue_max_price
    single = DemandLadder.from_levels([{"price": "100", "quantity": "500"}], cumulative=True)
    for fn in (arc_elasticity, loglog_elasticity, revenue_max_price):
        with pytest.raises(DemandCurveError) as exc_few:
            fn(single)
        assert exc_few.value.code == "DEMAND_TOO_FEW_POINTS"

    # Zero quantity in cumulative ladder fails log-log (ln 0 forbidden)
    with_zero = DemandLadder.from_levels(
        [
            {"price": "102", "quantity": "0"},
            {"price": "100", "quantity": "200"},
            {"price": "98", "quantity": "500"},
        ],
        cumulative=True,
    )
    with pytest.raises(DemandCurveError) as exc_log0:
        loglog_elasticity(with_zero)
    assert exc_log0.value.code == "DEMAND_NON_POSITIVE_LOG_INPUT"

    # All-zero per-level ladder raises
    with pytest.raises(DemandCurveError) as exc_all0:
        DemandLadder.from_levels(
            [{"price": "100", "quantity": "0"}, {"price": "99", "quantity": "0"}],
            cumulative=False,
        )
    assert exc_all0.value.code == "DEMAND_ZERO_TOTAL_QUANTITY"

    # E-22: non-positive price, negative quantity, float, extra keys, missing yield context
    with pytest.raises(DemandCurveError):
        DemandLadder.from_levels([{"price": "0", "quantity": "100"}])
    with pytest.raises(DemandCurveError):
        DemandLadder.from_levels([{"price": "100", "quantity": "-10"}])
    with pytest.raises(DemandCurveError):
        DemandLadder.from_levels([{"price": 100.0, "quantity": "100"}])
    with pytest.raises(DemandCurveError):
        DemandLadder.from_levels([{"price": "100", "quantity": "100", "extra": "x"}])
    with pytest.raises(DemandCurveError) as exc_ctx:
        DemandLadder.from_levels([{"yield": "0.07", "quantity": "100"}])
    assert exc_ctx.value.code == "DEMAND_MISSING_YIELD_CONTEXT"


@settings(derandomize=True, max_examples=100)
@given(
    raw_levels=st.lists(
        st.tuples(
            st.integers(min_value=5000, max_value=15000),  # price in cents
            st.integers(min_value=1, max_value=10000),     # positive quantity
        ),
        min_size=2,
        max_size=12,
    ),
)
def test_I12_property_monotone_ladder_non_positive_arc_elasticity(
    raw_levels: list[tuple[int, int]],
) -> None:
    """I-12: Any normalized per-level demand ladder with >= 2 prices has all arc elasticities <= 0."""
    levels = [
        {"price": str(Decimal(p_cents) / Decimal(100)), "quantity": str(q)}
        for p_cents, q in raw_levels
    ]
    ladder = DemandLadder.from_levels(levels, cumulative=False)
    if len(ladder.points) < 2:
        return
    arcs = arc_elasticity(ladder)
    assert all(e <= Decimal(0) for e in arcs)


@settings(derandomize=True, max_examples=100)
@given(
    raw_bids=st.lists(
        st.tuples(
            st.integers(min_value=9000, max_value=11000),  # price in cents
            st.integers(min_value=1, max_value=500),       # quantity
        ),
        min_size=1,
        max_size=15,
    ),
    size=st.integers(min_value=1, max_value=2000),
    shuffle_seed=st.integers(min_value=0, max_value=100000),
)
def test_I12_property_auction_conservation_priority_and_permutation_invariance(
    raw_bids: list[tuple[int, int]],
    size: int,
    shuffle_seed: int,
) -> None:
    """I-12: Exact allocation conservation, price priority, cap bounds, and shuffle invariance."""
    bids = [
        Bid(
            bidder_id=f"BIDDER-{idx:02d}",
            price=Decimal(p_cents) / Decimal(100),
            quantity=Decimal(qty),
        )
        for idx, (p_cents, qty) in enumerate(raw_bids)
    ]
    res = clear_uniform_price(bids, Decimal(size), lot=Decimal(1))

    total_demand = sum((b.quantity for b in bids), Decimal(0))
    total_alloc = sum((a.allocated_quantity for a in res.allocations), Decimal(0))
    assert total_alloc == res.total_allocated

    if total_demand >= Decimal(size):
        assert res.fully_subscribed is True
        assert res.undersubscribed is False
        assert total_alloc == Decimal(size)
    else:
        assert res.fully_subscribed is False
        assert res.undersubscribed is True
        assert total_alloc == total_demand

    for alloc in res.allocations:
        assert Decimal(0) <= alloc.allocated_quantity <= alloc.bid_quantity
        if alloc.bid_price > res.cutoff_price:
            assert alloc.allocated_quantity == alloc.bid_quantity
        if alloc.bid_price < res.cutoff_price:
            assert alloc.allocated_quantity == Decimal(0)
        if alloc.allocated_quantity == alloc.bid_quantity and res.fully_subscribed:
            assert res.cutoff_price <= alloc.bid_price

    # Permutation invariance: shuffling input order yields identical result
    shuffled = list(bids)
    random.Random(shuffle_seed).shuffle(shuffled)
    res_shuffled = clear_uniform_price(shuffled, Decimal(size), lot=Decimal(1))
    assert res_shuffled == res


def test_D8_F1_F4_I12_default_quantum_tie_breaks_missing_ids_and_cap_redistribute() -> None:
    """D8/F1/F4/I-12: Default quantum 1e-10, missing/dup bidder_ids, tie-break order, F4 cap."""
    # 1. Default quantum 1e-10: 3 equal marginal bids of 100 for remaining=100
    # exact_share = 33.333333333333... -> floor = 33.3333333333; leftover = 1e-10 -> 1 winner
    # Tie-break order: remainder DESC (tied) -> bid_id ASC ("" < "A" < "B")
    bids_def = [
        Bid("B", D("100"), D("100")),
        Bid(None, D("100"), D("100")),
        Bid("A", D("100"), D("100")),
    ]
    res_def = clear_uniform_price(bids_def, "100")
    assert res_def.total_allocated == Decimal(100)
    assert Decimal("1e-10") == DEFAULT_QUANTUM
    by_id = {a.bidder_id: a.allocated_quantity for a in res_def.allocations}
    assert by_id == {
        "": Decimal("33.3333333334"),
        "A": Decimal("33.3333333333"),
        "B": Decimal("33.3333333333"),
    }

    # 2. Same bid_id tie-break falls through to quantity DESC, then input_index ASC
    bids_dup = [
        Bid("", D("100"), D("100")),
        Bid(None, D("100"), D("100")),
        Bid("  ", D("100"), D("100")),
    ]
    res_dup = clear_uniform_price(bids_dup, "100", lot="1")
    assert res_dup.total_allocated == Decimal(100)
    assert Counter((a.bidder_id, a.allocated_quantity) for a in res_dup.allocations) == Counter(
        {("", Decimal(34)): 1, ("", Decimal(33)): 2}
    )

    # 3. F4 cap-and-redistribute: non-multiple-of-quantum bid caps at bid_qty, excess redistributed
    bids_f4 = [
        Bid("B1", D("100"), D("0.6")),
        Bid("B2", D("100"), D("9.5")),
    ]
    res_f4 = clear_uniform_price(bids_f4, "10", quantum="1")
    assert res_f4.total_allocated == Decimal(10)
    f4_map = {a.bidder_id: a.allocated_quantity for a in res_f4.allocations}
    assert f4_map == {"B1": Decimal("0.6"), "B2": Decimal("9.4")}
    assert all(a.allocated_quantity <= a.bid_quantity for a in res_f4.allocations)

    # 4. Discriminatory clearing_price and fill_ratio verification
    bids_disc = [
        Bid("B1", D("101"), D("300")),
        Bid("B2", D("100"), D("400")),
        Bid("B3", D("99"), D("300")),
    ]
    d_res = clear_discriminatory(bids_disc, "500", lot="1")
    assert d_res.total_allocated == Decimal(500)
    assert [(a.bidder_id, a.clearing_price, a.allocated_quantity, a.fill_ratio) for a in d_res.allocations] == [
        ("B1", D("101"), Decimal(300), Decimal(1)),
        ("B2", D("100"), Decimal(200), Decimal("0.5")),
        ("B3", D("99"), Decimal(0), Decimal(0)),
    ]


@settings(derandomize=True, max_examples=120)
@given(
    raw_bids=st.lists(
        st.tuples(
            st.sampled_from([None, "", "A", "B", "C", "DUP"]),
            st.integers(min_value=9950, max_value=10050),
            st.integers(min_value=1, max_value=2500),
        ),
        min_size=1,
        max_size=16,
    ),
    size_tenths=st.integers(min_value=1, max_value=15000),
    quantum_str=st.sampled_from(["1e-10", "1", "0.25"]),
    discriminatory=st.booleans(),
    shuffle_seed=st.integers(min_value=0, max_value=100000),
)
def test_I12_F1_F4_property_auction_full_invariants_and_multiset_permutation(
    raw_bids: list[tuple[str | None, int, int]],
    size_tenths: int,
    quantum_str: str,
    discriminatory: bool,
    shuffle_seed: int,
) -> None:
    """I-12/F1/F4: Full conservation, cap, priority, WAP, fill_ratio, and shuffle invariance."""
    with engine_context():
        bids = [
            Bid(
                bidder_id=bid_id,
                price=Decimal(p_cents) / Decimal(100),
                quantity=Decimal(q_tenths) / Decimal(10),
            )
            for bid_id, p_cents, q_tenths in raw_bids
        ]
        size = Decimal(size_tenths) / Decimal(10)
    quantum = D(quantum_str)
    clear_fn = clear_discriminatory if discriminatory else clear_uniform_price

    res = clear_fn(bids, size, quantum=quantum)
    with engine_context():
        total_demand = sum((b.quantity for b in bids), Decimal(0))
        total_alloc = sum((a.allocated_quantity for a in res.allocations), Decimal(0))
    assert total_alloc == res.total_allocated

    if total_demand >= size:
        assert res.fully_subscribed is True and res.undersubscribed is False
        assert total_alloc == size
    else:
        assert res.fully_subscribed is False and res.undersubscribed is True
        assert total_alloc == total_demand

    with engine_context():
        for a in res.allocations:
            assert Decimal(0) <= a.allocated_quantity <= a.bid_quantity
            assert a.fill_ratio == a.allocated_quantity / a.bid_quantity
            if a.bid_price > res.cutoff_price:
                assert a.allocated_quantity == a.bid_quantity
            if a.bid_price < res.cutoff_price:
                assert a.allocated_quantity == Decimal(0)
            if discriminatory:
                assert a.clearing_price == a.bid_price
            else:
                assert a.clearing_price == res.cutoff_price
        if discriminatory:
            expected_wap = (
                sum((a.clearing_price * a.allocated_quantity for a in res.allocations), Decimal(0))
                / total_alloc
            )
            assert res.weighted_average_price == expected_wap
            assert res.cutoff_price <= res.weighted_average_price <= max(b.price for b in bids)
        else:
            assert res.weighted_average_price == res.cutoff_price

    # F1 permutation invariance: compare allocation multiset keyed by (bidder_id, price, qty, alloc)
    shuffled = list(bids)
    random.Random(shuffle_seed).shuffle(shuffled)
    res_shuf = clear_fn(shuffled, size, quantum=quantum)
    assert res_shuf.cutoff_price == res.cutoff_price
    assert res_shuf.total_allocated == res.total_allocated
    assert res_shuf.weighted_average_price == res.weighted_average_price
    assert Counter(
        (a.bidder_id, a.bid_price, a.bid_quantity, a.allocated_quantity) for a in res_shuf.allocations
    ) == Counter(
        (a.bidder_id, a.bid_price, a.bid_quantity, a.allocated_quantity) for a in res.allocations
    )


@settings(derandomize=True, max_examples=100)
@given(
    raw_levels=st.lists(
        st.tuples(
            st.integers(min_value=5000, max_value=15000),
            st.integers(min_value=1, max_value=10000),
        ),
        min_size=2,
        max_size=12,
    ),
)
def test_I12_property_arc_elasticity_exact_midpoint_and_strict_sign(
    raw_levels: list[tuple[int, int]],
) -> None:
    """I-12: Arc elasticities match exact midpoint formula and are strictly < 0 on positive bids."""
    with engine_context():
        levels = [
            {"price": str(Decimal(p_cents) / Decimal(100)), "quantity": str(q)}
            for p_cents, q in raw_levels
        ]
    ladder = DemandLadder.from_levels(levels, cumulative=False)
    if len(ladder.points) < 2:
        return
    arcs = arc_elasticity(ladder)
    assert len(arcs) == len(ladder.points) - 1
    with engine_context():
        for i, e in enumerate(arcs):
            p1, q1 = ladder.points[i].price, ladder.points[i].quantity
            p2, q2 = ladder.points[i + 1].price, ladder.points[i + 1].quantity
            expected = ((q2 - q1) / (p2 - p1)) * ((p1 + p2) / (q1 + q2))
            assert e < Decimal(0)
            assert_dec_close(e, expected, tol="1e-30")


def test_E19_I14_auction_empty_generator_and_non_bid_elements_raise() -> None:
    """E-19/I-14: Empty generator raises AUCTION_EMPTY_BIDS; dict bid raises AUCTION_INVALID_BID."""
    empty_gen = (b for b in [])
    with pytest.raises(DemandCurveError) as exc_empty:
        clear_uniform_price(empty_gen, "100")  # type: ignore[arg-type]
    assert exc_empty.value.code == "AUCTION_EMPTY_BIDS"

    raw_dict_bids = [{"bidder_id": "B1", "price": "100", "quantity": "10"}]
    with pytest.raises(DemandCurveError) as exc_dict:
        clear_uniform_price(raw_dict_bids, "10")  # type: ignore[arg-type]
    assert exc_dict.value.code == "AUCTION_INVALID_BID"

    with pytest.raises(DemandCurveError) as exc_disc:
        clear_discriminatory(raw_dict_bids, "10")  # type: ignore[arg-type]
    assert exc_disc.value.code == "AUCTION_INVALID_BID"


def test_E19_I14_auction_quantum_too_fine_guards_all_three_repros() -> None:
    """E-19/I-14: Extreme quantity/quantum ratios raise AUCTION_QUANTUM_TOO_FINE."""
    # Repro 1: size=1e59, three bids of 1e59, quantum=1e-10 (previously infinite loop)
    bids_1e59 = [Bid(f"B{i}", D("100"), D("1e59")) for i in range(3)]
    with pytest.raises(DemandCurveError) as exc_1:
        clear_uniform_price(bids_1e59, D("1e59"), quantum=D("1e-10"))
    assert exc_1.value.code == "AUCTION_QUANTUM_TOO_FINE"
    assert "TOO FINE" in exc_1.value.message.upper()

    # Repro 2: size=2, three bids of 1, quantum=1e-34 (previously over-allocated by 1e-34)
    bids_1 = [Bid(f"B{i}", D("100"), D("1")) for i in range(3)]
    with pytest.raises(DemandCurveError) as exc_2:
        clear_uniform_price(bids_1, D("2"), quantum=D("1e-34"))
    assert exc_2.value.code == "AUCTION_QUANTUM_TOO_FINE"
    assert "TOO FINE" in exc_2.value.message.upper()

    # Repro 3: 1e33 whale + 1000 retail bids of 0.4, size=1e33+100 (previously absorbed retail)
    bids_whale = [Bid("WHALE", D("101"), D("1e33"))] + [
        Bid(f"R{i:04d}", D("100"), D("0.4")) for i in range(1000)
    ]
    with engine_context():
        size_whale = D("1e33") + D("100")
    with pytest.raises(DemandCurveError) as exc_3:
        clear_uniform_price(bids_whale, size_whale)
    assert exc_3.value.code == "AUCTION_QUANTUM_TOO_FINE"
    assert "TOO FINE" in exc_3.value.message.upper()


def test_E19_I14_auction_numeric_overflow_wrapped_as_typed_error() -> None:
    """E-19/I-14: decimal.Overflow in clearing/pro-rata raises AUCTION_NUMERIC_OVERFLOW."""
    bids_big = [
        Bid("B1", D("1e500000"), D("1e500000")),
        Bid("B2", D("1e500000"), D("1e500000")),
    ]
    with pytest.raises(DemandCurveError) as exc_ovf:
        clear_uniform_price(bids_big, D("1e500000"), quantum=D("1e500000"))
    assert exc_ovf.value.code == "AUCTION_NUMERIC_OVERFLOW"

    # Undersubscribed discriminatory WAP overflow (clearing_price * allocated_quantity = 1e1000000)
    with pytest.raises(DemandCurveError) as exc_wap:
        clear_discriminatory(bids_big, D("3e500000"), quantum=D("1e500000"))
    assert exc_wap.value.code == "AUCTION_NUMERIC_OVERFLOW"

    # Total demand summation overflow at default quantum
    bids_emax = [
        Bid("B1", D("100"), D("1e999999")),
        Bid("B2", D("100"), D("1e999999")),
    ]
    with pytest.raises(DemandCurveError) as exc_sum:
        clear_uniform_price(bids_emax, D("1e999999"))
    assert exc_sum.value.code == "AUCTION_NUMERIC_OVERFLOW"


def test_E19_I14_auction_validates_both_quantum_and_lot() -> None:
    """E-19/I-14: Invalid quantum with valid lot raises AUCTION_NON_POSITIVE_LOT in both modes."""
    bids = [Bid("B1", D("100"), D("10"))]

    for fn in (clear_uniform_price, clear_discriminatory):
        with pytest.raises(DemandCurveError) as exc_neg_q:
            fn(bids, "10", quantum="-5", lot="1")
        assert exc_neg_q.value.code == "AUCTION_NON_POSITIVE_LOT"

        with pytest.raises(DemandCurveError) as exc_zero_q:
            fn(bids, "10", quantum="0", lot="1")
        assert exc_zero_q.value.code == "AUCTION_NON_POSITIVE_LOT"

        with pytest.raises(DemandCurveError) as exc_neg_lot:
            fn(bids, "10", quantum="1e-10", lot="-1")
        assert exc_neg_lot.value.code == "AUCTION_NON_POSITIVE_LOT"


def test_E22_I14_implied_cutoff_yield_rejects_datetime_settlement(
    weekends_only_calendar: Calendar,
) -> None:
    """E-22/I-14: implied_cutoff_yield rejects datetime.datetime with INVALID_SETTLEMENT_TYPE."""
    ts = _sample_bond()
    bad_dt = datetime(2026, 3, 15, 10, 30)
    with pytest.raises(InvalidTermSheet) as exc_dt:
        implied_cutoff_yield(ts, bad_dt, D("100"), calendar=weekends_only_calendar)
    assert exc_dt.value.code == "INVALID_SETTLEMENT_TYPE"


def test_I12_auction_default_quantum_1e20_quantity_exact_conservation() -> None:
    """I-12: Default quantum 1e-10 with 1e20 quantity clears and conserves size exactly."""
    assert Decimal("1e-10") == DEFAULT_QUANTUM

    # Single bid of 1e20 for size 1e20
    single_res = clear_uniform_price([Bid("B1", D("100"), D("1e20"))], D("1e20"))
    assert single_res.total_allocated == D("1e20")
    with engine_context():
        assert sum((a.allocated_quantity for a in single_res.allocations), Decimal(0)) == D("1e20")

    # Pro-rata 1e20 total demand with non-divisible split (7e19 across 3 equal bids of 3e19)
    bids_pro_rata = [
        Bid("B1", D("101"), D("1e19")),
        Bid("B2", D("100"), D("3e19")),
        Bid("B3", D("100"), D("3e19")),
        Bid("B4", D("100"), D("3e19")),
    ]
    res = clear_uniform_price(bids_pro_rata, D("8e19"))
    assert res.fully_subscribed is True
    assert res.total_demand == D("1e20")
    assert res.total_allocated == D("8e19")
    with engine_context():
        assert sum((a.allocated_quantity for a in res.allocations), Decimal(0)) == D("8e19")
    by_id = {a.bidder_id: a.allocated_quantity for a in res.allocations}
    assert by_id == {
        "B1": Decimal("10000000000000000000"),
        "B2": Decimal("23333333333333333333.3333333334"),
        "B3": Decimal("23333333333333333333.3333333333"),
        "B4": Decimal("23333333333333333333.3333333333"),
    }


def test_I11_I12_normal_auctions_regression_bit_identical() -> None:
    """I-11/I-12: Existing 5-bid and undersubscribed auctions return bit-identical outputs."""
    bids_five = [
        Bid("B5", D("99.50"), D("350")),
        Bid("B3", D("100.00"), D("200")),
        Bid("B1", D("101.00"), D("300")),
        Bid("B4", D("100.00"), D("250")),
        Bid("B2", D("100.50"), D("400")),
    ]
    u_res = clear_uniform_price(bids_five, "1000", lot="1")
    with engine_context():
        expected_u = AuctionResult(
            auction_type="UNIFORM_PRICE",
            target_size=D("1000"),
            total_allocated=D("1000"),
            total_demand=D("1500"),
            cutoff_price=D("100.00"),
            weighted_average_price=D("100.00"),
            bid_to_cover=D("1.5"),
            fully_subscribed=True,
            undersubscribed=False,
            allocations=(
                Allocation("B1", D("101.00"), D("100.00"), D("300"), D("300"), D("1")),
                Allocation("B2", D("100.50"), D("100.00"), D("400"), D("400"), D("1")),
                Allocation(
                    "B3", D("100.00"), D("100.00"), D("200"), D("133"), D("133") / D("200")
                ),
                Allocation(
                    "B4", D("100.00"), D("100.00"), D("250"), D("167"), D("167") / D("250")
                ),
                Allocation("B5", D("99.50"), D("100.00"), D("350"), D("0"), D("0")),
            ),
        )
    assert u_res == expected_u
    assert canonical_json(u_res) == canonical_json(expected_u)

    d_res = clear_discriminatory(bids_five, "1000", lot="1")
    with engine_context():
        expected_d = AuctionResult(
            auction_type="DISCRIMINATORY",
            target_size=D("1000"),
            total_allocated=D("1000"),
            total_demand=D("1500"),
            cutoff_price=D("100.00"),
            weighted_average_price=D("100.50"),
            bid_to_cover=D("1.5"),
            fully_subscribed=True,
            undersubscribed=False,
            allocations=(
                Allocation("B1", D("101.00"), D("101.00"), D("300"), D("300"), D("1")),
                Allocation("B2", D("100.50"), D("100.50"), D("400"), D("400"), D("1")),
                Allocation(
                    "B3", D("100.00"), D("100.00"), D("200"), D("133"), D("133") / D("200")
                ),
                Allocation(
                    "B4", D("100.00"), D("100.00"), D("250"), D("167"), D("167") / D("250")
                ),
                Allocation("B5", D("99.50"), D("99.50"), D("350"), D("0"), D("0")),
            ),
        )
    assert d_res == expected_d
    assert canonical_json(d_res) == canonical_json(expected_d)

    bids_under = [
        Bid("B1", D("101"), D("200")),
        Bid("B2", D("99.5"), D("300")),
    ]
    under_res = clear_uniform_price(bids_under, "1000")
    expected_under = AuctionResult(
        auction_type="UNIFORM_PRICE",
        target_size=D("1000"),
        total_allocated=D("500"),
        total_demand=D("500"),
        cutoff_price=D("99.5"),
        weighted_average_price=D("99.5"),
        bid_to_cover=D("0.5"),
        fully_subscribed=False,
        undersubscribed=True,
        allocations=(
            Allocation("B1", D("101"), D("99.5"), D("200"), D("200"), D("1")),
            Allocation("B2", D("99.5"), D("99.5"), D("300"), D("300"), D("1")),
        ),
    )
    assert under_res == expected_under
    assert canonical_json(under_res) == canonical_json(expected_under)

