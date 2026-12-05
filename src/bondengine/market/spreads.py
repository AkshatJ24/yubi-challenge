"""Curve-based present value, Z-spread, G-spread, and I-spread analytics (PLAN.md §5.8).

Formulas implemented:
- Curve PV (dirty, per 100 face):
  ``PV_curve = sum_{k=1..N} CF_k * df(t_k)`` with ``t_k = YF_ACT365F(settlement, pay_k)``.
- Z-spread (zero-volatility continuous spread ``z`` over the zero curve):
  solves ``sum_{k=1..N} CF_k * df(t_k) * exp(-z * t_k) == P_dirty`` using the
  shared safeguarded Newton-bisection solver from ``pricing/yieldsolver.py``.
- G-spread: ``ytm - govt_curve.par_yield(maturity_t, freq)`` (par-yield benchmark
  approximation documented in PLAN.md §5.8).
- I-spread: ``ytm - swap_curve.par_yield(maturity_t, freq)``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, InvalidOperation, Overflow

from bondengine.core.decimal_ctx import D, engine_context
from bondengine.core.enums import DayCount
from bondengine.core.errors import CurveError, YieldSolverError
from bondengine.core.models import Period, TermSheet
from bondengine.dates.daycount import year_fraction
from bondengine.market.curve import ZeroCurve
from bondengine.pricing.reference import extract_pricing_terms
from bondengine.pricing.yieldsolver import solve_decreasing_safeguarded_newton

_ZERO = Decimal(0)
_TWO = Decimal(2)
_Z_MAX: Decimal = Decimal("100")
_MAX_EXP_ARG: Decimal = Decimal("500")
_Z_TOL_PRICE: Decimal = Decimal("1e-14")
_Z_TOL_BRACKET: Decimal = Decimal("1e-20")
_Z_MAX_ITER: int = 200


@dataclass(frozen=True)
class ZSpreadResult:
    """Typed result of a Z-spread solve."""

    z_spread: Decimal
    solver_iterations: int
    curve_pv: Decimal
    target_dirty: Decimal


@dataclass(frozen=True)
class GSpreadResult:
    """Typed result of a G-spread computation against a government benchmark curve."""

    g_spread: Decimal
    bond_ytm: Decimal
    benchmark_par_yield: Decimal
    maturity_years: Decimal
    benchmark_frequency: int


@dataclass(frozen=True)
class ISpreadResult:
    """Typed result of an I-spread computation against a swap benchmark curve."""

    i_spread: Decimal
    bond_ytm: Decimal
    benchmark_swap_yield: Decimal
    maturity_years: Decimal
    benchmark_frequency: int


def _curve_cashflow_vectors(
    ts: TermSheet,
    schedule: Sequence[Period],
    settlement: date,
    curve: ZeroCurve,
) -> tuple[tuple[Decimal, ...], tuple[Decimal, ...]]:
    """Return ``(discounted_cfs_per_100, times_act365f)`` where ``dcf_k = CF_k * df(t_k)``."""
    terms = extract_pricing_terms(ts, schedule, settlement)
    dcfs: list[Decimal] = []
    times: list[Decimal] = []
    with engine_context():
        for cf_100, cf in zip(terms.cfs_per_100, terms.cashflows, strict=True):
            t_k = year_fraction(DayCount.ACT_365F, settlement, cf.pay_date)
            df_k = curve.df(t_k)
            dcfs.append(cf_100 * df_k)
            times.append(t_k)
    return tuple(dcfs), tuple(times)


def _eval_z_pv_and_deriv(
    dcfs: Sequence[Decimal],
    times: Sequence[Decimal],
    z: Decimal,
) -> tuple[Decimal, Decimal]:
    """Evaluate ``(PV(z), dPV/dz)`` for ``PV(z) = sum dcf_k * exp(-z * t_k)``."""
    pv = _ZERO
    dpv_dz = _ZERO
    for dcf, t_k in zip(dcfs, times, strict=True):
        arg = -z * t_k
        if arg > _MAX_EXP_ARG:
            raise YieldSolverError(
                f"Z-spread {z} causes exponential overflow at t={t_k}",
                code="Z_SPREAD_NO_BRACKET",
            )
        try:
            factor = arg.exp()
        except (Overflow, InvalidOperation) as exc:
            raise YieldSolverError(
                f"Numeric overflow evaluating Z-spread factor exp({arg})",
                code="Z_SPREAD_NO_BRACKET",
            ) from exc
        term = dcf * factor
        pv += term
        dpv_dz -= t_k * term
    return pv, dpv_dz


def pv_curve(
    ts: TermSheet,
    schedule: Sequence[Period],
    settlement: date,
    curve: ZeroCurve,
) -> Decimal:
    """Compute dirty present value per 100 face discounted off ``curve``."""
    dcfs, _ = _curve_cashflow_vectors(ts, schedule, settlement, curve)
    with engine_context():
        return sum(dcfs, _ZERO)


def z_spread(
    ts: TermSheet,
    schedule: Sequence[Period],
    settlement: date,
    curve: ZeroCurve,
    dirty_price: Decimal,
) -> ZSpreadResult:
    """Solve for the continuous Z-spread ``z`` reconciling ``curve`` to ``dirty_price``."""
    target = D(dirty_price)
    if target <= _ZERO:
        raise YieldSolverError(
            f"Target dirty price must be positive for Z-spread, got {target}",
            code="Z_SPREAD_NON_POSITIVE_PRICE",
        )

    dcfs, times = _curve_cashflow_vectors(ts, schedule, settlement, curve)
    if not times or max(times) == _ZERO:
        raise YieldSolverError(
            "Cannot solve for Z-spread when all cash-flow times are zero",
            code="Z_SPREAD_NO_BRACKET",
        )

    with engine_context():
        pv0 = sum(dcfs, _ZERO)
        if abs(pv0 - target) < _Z_TOL_PRICE:
            return ZSpreadResult(
                z_spread=_ZERO,
                solver_iterations=1,
                curve_pv=pv0,
                target_dirty=target,
            )

        max_t = max(times)
        z_floor = -min(_Z_MAX, _MAX_EXP_ARG / max_t)

        if pv0 > target:
            z_lo = _ZERO
            z_hi = Decimal("0.05")
            while True:
                p_hi, _ = _eval_z_pv_and_deriv(dcfs, times, z_hi)
                if p_hi <= target:
                    break
                if z_hi >= _Z_MAX:
                    raise YieldSolverError(
                        f"Target dirty price {target} is below minimum attainable PV {p_hi} "
                        f"at z={_Z_MAX}",
                        code="Z_SPREAD_NO_BRACKET",
                    )
                z_lo = z_hi
                z_hi = min(z_hi * _TWO, _Z_MAX)
        else:
            z_hi = _ZERO
            z_lo = max(Decimal("-0.05"), z_floor)
            while True:
                p_lo, _ = _eval_z_pv_and_deriv(dcfs, times, z_lo)
                if p_lo >= target:
                    break
                if z_lo <= z_floor:
                    raise YieldSolverError(
                        f"Target dirty price {target} exceeds maximum attainable PV {p_lo} "
                        f"at z={z_floor}",
                        code="Z_SPREAD_NO_BRACKET",
                    )
                z_hi = z_lo
                z_lo = max(z_lo * _TWO, z_floor)

        z_val, iters = solve_decreasing_safeguarded_newton(
            lambda z: _eval_z_pv_and_deriv(dcfs, times, z),
            target,
            z_lo,
            z_hi,
            tol_f=_Z_TOL_PRICE,
            tol_x=_Z_TOL_BRACKET,
            max_iter=_Z_MAX_ITER,
            error_cls=YieldSolverError,
            max_iter_code="Z_SPREAD_MAX_ITER",
        )
        return ZSpreadResult(
            z_spread=z_val,
            solver_iterations=iters,
            curve_pv=pv0,
            target_dirty=target,
        )


def g_spread(
    ytm: Decimal,
    govt_curve: ZeroCurve,
    maturity_t: Decimal | int | str | date,
    *,
    freq: int = 2,
) -> GSpreadResult:
    """Compute G-spread: ``ytm - interpolated govt par yield at maturity_t``.

    Approximation note (PLAN.md §5.8): computes the government benchmark yield as the
    par yield implied by ``govt_curve`` at ``maturity_t`` under coupon frequency ``freq``.
    """
    ytm_dec = D(ytm)
    if isinstance(maturity_t, date):
        if maturity_t <= govt_curve.valuation_date:
            raise CurveError(
                f"Maturity date {maturity_t.isoformat()} must be after curve valuation_date "
                f"{govt_curve.valuation_date.isoformat()}",
                code="CURVE_NON_POSITIVE_TIME",
            )
        t_years = year_fraction(govt_curve.day_count, govt_curve.valuation_date, maturity_t)
    else:
        t_years = D(maturity_t)
    bench = govt_curve.par_yield(t_years, freq=freq)
    with engine_context():
        spread = ytm_dec - bench
    return GSpreadResult(
        g_spread=_ZERO if spread == _ZERO else spread,
        bond_ytm=ytm_dec,
        benchmark_par_yield=bench,
        maturity_years=t_years,
        benchmark_frequency=freq,
    )


def i_spread(
    ytm: Decimal,
    swap_curve: ZeroCurve,
    maturity_t: Decimal | int | str | date,
    *,
    freq: int = 2,
) -> ISpreadResult:
    """Compute I-spread: ``ytm - interpolated swap par rate at maturity_t``."""
    ytm_dec = D(ytm)
    if isinstance(maturity_t, date):
        if maturity_t <= swap_curve.valuation_date:
            raise CurveError(
                f"Maturity date {maturity_t.isoformat()} must be after curve valuation_date "
                f"{swap_curve.valuation_date.isoformat()}",
                code="CURVE_NON_POSITIVE_TIME",
            )
        t_years = year_fraction(swap_curve.day_count, swap_curve.valuation_date, maturity_t)
    else:
        t_years = D(maturity_t)
    bench = swap_curve.par_yield(t_years, freq=freq)
    with engine_context():
        spread = ytm_dec - bench
    return ISpreadResult(
        i_spread=_ZERO if spread == _ZERO else spread,
        bond_ytm=ytm_dec,
        benchmark_swap_yield=bench,
        maturity_years=t_years,
        benchmark_frequency=freq,
    )
