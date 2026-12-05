"""Deterministic safeguarded Newton-bisection yield solver (PLAN.md Section 5.6).

Solves ``P_dirty(y) - P_target = 0`` for yield ``y`` using exact Decimal arithmetic:
1. Rejects non-positive target prices (``YIELD_SOLVER_NON_POSITIVE_PRICE``).
2. Detects a sign-changing bracket ``[y_lo, y_hi]`` with ``P(y_lo) >= target >= P(y_hi)``
   via geometric expansion up to ``Y_MAX = 100`` (10,000%) and asymptotic approach
   toward the mode's lower yield boundary (raising ``YIELD_SOLVER_NO_BRACKET`` if
   unattainable).
3. Runs safeguarded Newton using the analytic derivative ``dP/dy = -D_mod * P_dirty``,
   falling back to bisection whenever a Newton step leaves ``(y_lo, y_hi)`` or fails
   to shrink the bracket reliably.
4. Terminates when ``|P(y) - target| < 1e-12`` or ``(y_hi - y_lo) < 1e-18`` (max 200
   iterations, raising ``YIELD_SOLVER_MAX_ITER`` otherwise).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import date
from decimal import Decimal

from bondengine.core.decimal_ctx import D, engine_context
from bondengine.core.enums import YieldConv
from bondengine.core.errors import YieldSolverError
from bondengine.core.models import Period, TermSheet
from bondengine.pricing.reference import (
    PricingTerms,
    accrued_interest,
    evaluate_price_and_derivatives,
    extract_pricing_terms,
)

_ZERO = Decimal(0)
_ONE = Decimal(1)
_TWO = Decimal(2)
_HALF = Decimal("0.5")

Y_MAX: Decimal = Decimal("100")
TOL_PRICE: Decimal = Decimal("1e-12")
TOL_BRACKET: Decimal = Decimal("1e-18")
MAX_ITERATIONS: int = 200
_MIN_ASYMPTOTE_GAP: Decimal = Decimal("1e-12")
_MAX_CONT_EXPONENT: Decimal = Decimal("500")


def _lower_asymptote(terms: PricingTerms) -> Decimal | None:
    """Return finite strict lower yield bound ``y_inf`` (or ``None`` for CONTINUOUS)."""
    max_tau = max(terms.taus)
    if terms.effective_mode == YieldConv.PERIODIC:
        return -Decimal(terms.effective_freq)
    if terms.effective_mode == YieldConv.ANNUAL:
        return -_ONE
    if terms.effective_mode == YieldConv.SIMPLE:
        simple_inf = -_ONE / max_tau
        if terms.original_mode == YieldConv.PERIODIC and terms.original_freq > 0:
            return max(-Decimal(terms.original_freq), simple_inf)
        return simple_inf
    return None


def _bracket_positive_yield(
    terms: PricingTerms,
    target: Decimal,
) -> tuple[Decimal, Decimal]:
    """Expand ``y_hi`` geometrically above 0 until ``P(y_hi) <= target``."""
    y_lo = _ZERO
    y_hi = Decimal("0.1")
    while True:
        p_hi, _, _, _ = evaluate_price_and_derivatives(terms, y_hi)
        if p_hi <= target:
            return y_lo, y_hi
        if y_hi >= Y_MAX:
            raise YieldSolverError(
                f"Target dirty price {target} is below minimum attainable price "
                f"{p_hi} at yield {Y_MAX}",
                code="YIELD_SOLVER_NO_BRACKET",
            )
        y_lo = y_hi
        y_hi = min(y_hi * _TWO, Y_MAX)


def _bracket_negative_yield(
    terms: PricingTerms,
    target: Decimal,
) -> tuple[Decimal, Decimal]:
    """Search below 0 until ``P(y_lo) >= target``."""
    y_hi = _ZERO
    y_inf = _lower_asymptote(terms)

    if y_inf is None:
        max_tau = max(terms.taus)
        y_floor = -min(Y_MAX, _MAX_CONT_EXPONENT / max_tau)
        y_lo = max(Decimal("-0.1"), y_floor)
        while True:
            p_lo, _, _, _ = evaluate_price_and_derivatives(terms, y_lo)
            if p_lo >= target:
                return y_lo, y_hi
            if y_lo <= y_floor:
                raise YieldSolverError(
                    f"Target dirty price {target} exceeds maximum attainable price "
                    f"{p_lo} at yield {y_floor}",
                    code="YIELD_SOLVER_NO_BRACKET",
                )
            y_hi = y_lo
            y_lo = max(y_lo * _TWO, y_floor)

    gap = -y_inf * Decimal("0.9")
    for _ in range(50):
        y_lo = y_inf + gap
        try:
            p_lo, _, _, _ = evaluate_price_and_derivatives(terms, y_lo)
        except YieldSolverError:
            gap = gap * _TWO
            continue
        if p_lo >= target:
            return y_lo, y_hi
        if gap <= _MIN_ASYMPTOTE_GAP:
            break
        y_hi = y_lo
        gap = max(gap * _HALF, _MIN_ASYMPTOTE_GAP)

    raise YieldSolverError(
        f"Target dirty price {target} exceeds attainable price near lower yield bound {y_inf}",
        code="YIELD_SOLVER_NO_BRACKET",
    )


def _find_bracket(
    terms: PricingTerms,
    target: Decimal,
) -> tuple[Decimal, Decimal, Decimal | None]:
    """Return ``(y_lo, y_hi, exact_y_if_found)`` for ``P(y) == target``."""
    if max(terms.taus) == _ZERO:
        raise YieldSolverError(
            "Cannot solve for yield when all remaining time exponents are zero",
            code="YIELD_SOLVER_NO_BRACKET",
        )
    p0, _, _, _ = evaluate_price_and_derivatives(terms, _ZERO)
    if abs(p0 - target) < TOL_PRICE:
        return _ZERO, _ZERO, _ZERO
    if p0 > target:
        y_lo, y_hi = _bracket_positive_yield(terms, target)
        return y_lo, y_hi, None
    y_lo, y_hi = _bracket_negative_yield(terms, target)
    return y_lo, y_hi, None


def _solve_safeguarded_newton(
    terms: PricingTerms,
    target: Decimal,
    y_lo: Decimal,
    y_hi: Decimal,
) -> tuple[Decimal, int]:
    """Run safeguarded Newton-bisection inside ``[y_lo, y_hi]`` for bond yield."""

    def _eval(y: Decimal) -> tuple[Decimal, Decimal]:
        p_val, _, dp_dy, _ = evaluate_price_and_derivatives(terms, y)
        return p_val, dp_dy

    return solve_decreasing_safeguarded_newton(_eval, target, y_lo, y_hi)

def yield_from_price(
    ts: TermSheet,
    schedule: Sequence[Period],
    settlement: date,
    dirty_target: Decimal,
    *,
    is_clean: bool = False,
) -> tuple[Decimal, int]:
    """Solve for yield given a dirty (or clean if ``is_clean=True``) target price per 100 face."""
    target_input = D(dirty_target)
    terms = extract_pricing_terms(ts, schedule, settlement)

    with engine_context():
        target_dirty = target_input + terms.accrued if is_clean else target_input
        if target_dirty <= _ZERO:
            raise YieldSolverError(
                f"Target dirty price must be positive, got {target_dirty}",
                code="YIELD_SOLVER_NON_POSITIVE_PRICE",
            )
        y_lo, y_hi, exact = _find_bracket(terms, target_dirty)
        if exact is not None:
            return exact, 1
        return _solve_safeguarded_newton(terms, target_dirty, y_lo, y_hi)


def yield_from_clean(
    ts: TermSheet,
    schedule: Sequence[Period],
    settlement: date,
    clean: Decimal,
) -> tuple[Decimal, int]:
    """Solve for yield given a clean target price per 100 face."""
    ai = accrued_interest(ts, schedule, settlement)
    with engine_context():
        dirty_target = D(clean) + ai
    return yield_from_price(ts, schedule, settlement, dirty_target)

def solve_decreasing_safeguarded_newton(
    eval_fn: Callable[[Decimal], tuple[Decimal, Decimal]],
    target: Decimal,
    x_lo: Decimal,
    x_hi: Decimal,
    *,
    tol_f: Decimal = TOL_PRICE,
    tol_x: Decimal = TOL_BRACKET,
    max_iter: int = MAX_ITERATIONS,
    error_cls: type[YieldSolverError] = YieldSolverError,
    max_iter_code: str = "YIELD_SOLVER_MAX_ITER",
) -> tuple[Decimal, int]:
    """Solve ``f(x) == target`` for a strictly decreasing differentiable function on ``[x_lo, x_hi]``.

    ``eval_fn(x)`` must return ``(f(x), f'(x))`` with ``f(x_lo) >= target >= f(x_hi)``.
    Falls back to bisection whenever a Newton step exits ``(x_lo, x_hi)`` or bracket
    contraction stalls for two consecutive iterations.
    """
    x = (x_lo + x_hi) * _HALF
    prev_width = x_hi - x_lo
    stagnant_steps = 0

    for iteration in range(1, max_iter + 1):
        f_val, df_dx = eval_fn(x)
        diff = f_val - target
        if abs(diff) < tol_f:
            return (_ZERO if x == _ZERO else x), iteration

        if diff > _ZERO:
            x_lo = x
        else:
            x_hi = x

        width = x_hi - x_lo
        if width < tol_x:
            mid = (x_lo + x_hi) * _HALF
            return (_ZERO if mid == _ZERO else mid), iteration

        if width > prev_width * Decimal("0.75"):
            stagnant_steps += 1
        else:
            stagnant_steps = 0
        prev_width = width

        use_bisection = stagnant_steps >= 2 or df_dx == _ZERO
        if not use_bisection:
            candidate = x - diff / df_dx
            if x_lo < candidate < x_hi:
                x = candidate
            else:
                x = (x_lo + x_hi) * _HALF
        else:
            x = (x_lo + x_hi) * _HALF
            stagnant_steps = 0

    raise error_cls(
        f"Solver failed to converge within {max_iter} iterations "
        f"(last bracket [{x_lo}, {x_hi}])",
        code=max_iter_code,
    )
