"""Pure-Decimal reference bond pricing engine (correctness oracle).

Conventions implemented (PLAN.md Section 5.5):
- Quoting basis: clean, dirty, and accrued prices are computed per 100 face;
  displayed cash flows in :class:`PriceResult` retain ``ts.face`` scaling.
- ``PERIODIC`` (street/ISMA periodic compounding, ``N > 1``):
  ``P_dirty = sum_{k=1..N} CF_k / (1 + y/f)^{w + k - 1}`` with ``w = 1 - a``.
- ``PERIODIC`` final period (``N == 1``): simple-interest money-market form
  ``P_dirty = CF_1 / (1 + y * (w / f))``.
- ``ANNUAL``: ``df(y, t_k) = (1 + y)^{-t_k}`` with ``t_k = ACT/365F(s, pay_k)``.
- ``CONTINUOUS``: ``df(y, t_k) = exp(-y * t_k)`` with ``t_k = ACT/365F(s, pay_k)``.
- ``SIMPLE``: ``df(y, t_k) = 1 / (1 + y * t_k)`` with ``t_k = ACT/365F(s, pay_k)``.
- Zero-coupon (``frequency == 0``): single cash flow at maturity priced with
  ``t = ACT/365F(s, maturity_date)`` under ``ANNUAL`` (when ``yield_convention``
  is ``PERIODIC`` or ``ANNUAL``), or under the requested ``CONTINUOUS``/``SIMPLE`` mode.
- Record-date / ex-coupon: if ``0 < (pay_date_1 - s).days <= record_date_days``,
  period 1's coupon is excluded and ``AI = -coupon_1 * (1 - a)``.
- Integer exponents use exact Decimal integer exponentiation; fractional exponents
  use Decimal power inside :func:`engine_context`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, InvalidOperation, Overflow

from bondengine.core.decimal_ctx import D, engine_context
from bondengine.core.enums import DayCount, YieldConv
from bondengine.core.errors import YieldSolverError
from bondengine.core.models import CashFlow, Period, PriceResult, TermSheet
from bondengine.dates.calendars import Calendar
from bondengine.dates.daycount import accrual_fraction, year_fraction
from bondengine.schedule.cashflows import (
    cashflows_after,
    current_period,
    icma_year_fraction_in_period,
    is_ex_coupon,
)
from bondengine.schedule.generator import build_schedule

_ZERO = Decimal(0)
_ONE = Decimal(1)
_TWO = Decimal(2)
_HUNDRED = Decimal(100)


@dataclass(frozen=True)
class PricingTerms:
    """Normalized per-100-face cash-flow vector and discounting exponents."""

    cfs_per_100: tuple[Decimal, ...]
    taus: tuple[Decimal, ...]
    effective_mode: YieldConv
    effective_freq: int
    cashflows: tuple[CashFlow, ...]
    accrued: Decimal
    original_mode: YieldConv
    original_freq: int


def _normalize_zero(x: Decimal) -> Decimal:
    """Convert signed ``-0`` to canonical positive ``Decimal(0)``."""
    return _ZERO if x == _ZERO else x


def _pow_neg(base: Decimal, exponent: Decimal) -> Decimal:
    """Compute ``base ** (-exponent)`` using exact integer powers when integral."""
    if exponent == _ZERO:
        return _ONE
    try:
        if exponent == exponent.to_integral_value():
            n = int(exponent)
            if n > 0:
                return _ONE / (base ** n)
            return base ** (-n)
        return base ** (-exponent)
    except (Overflow, InvalidOperation) as exc:
        raise YieldSolverError(
            f"Numeric overflow/invalid operation evaluating power ({base})**(-{exponent})",
            code="INVALID_YIELD",
        ) from exc


def _clamped_accrual_fraction(
    ts: TermSheet,
    first_period: Period,
    settlement: date,
) -> Decimal:
    """Compute period-1 accrual fraction clamped to ``[0, 1]``.

    - ``ACT_ACT_ICMA`` stubs (ICMA Rule 251): ``a = Y(start, s) / Y(start, end)``
      using quasi-coupon year fractions on unadjusted period bounds.
    - Regular periods and non-ICMA conventions: ``accrual_fraction(...)`` unchanged.
    """
    if ts.day_count == DayCount.ACT_ACT_ICMA and first_period.is_stub:
        u_start = (
            first_period.unadjusted_start
            if first_period.unadjusted_start is not None
            else first_period.accrual_start
        )
        u_end = (
            first_period.unadjusted_end
            if first_period.unadjusted_end is not None
            else first_period.accrual_end
        )
        if settlement <= u_start:
            return _ZERO
        if settlement >= u_end:
            return _ONE
        yf_accrued = icma_year_fraction_in_period(ts, first_period, u_start, settlement)
        yf_total = icma_year_fraction_in_period(ts, first_period, u_start, u_end)
        return yf_accrued / yf_total

    if settlement <= first_period.accrual_start:
        return _ZERO
    if settlement >= first_period.accrual_end:
        return _ONE
    return accrual_fraction(
        ts.day_count,
        first_period.accrual_start,
        first_period.accrual_end,
        settlement,
        freq=ts.frequency,
        maturity=ts.maturity_date,
    )


def discount_factor(
    y: Decimal,
    tau: Decimal,
    f: int,
    mode: YieldConv,
) -> Decimal:
    """Compute exact Decimal discount factor for yield ``y`` and exponent ``tau``.

    Units of ``tau``:
    - ``YieldConv.PERIODIC``: coupon periods (``w + k - 1``); requires ``f > 0`` and ``y / f > -1``.
    - ``YieldConv.ANNUAL``: years (``t_k``); requires ``y > -1``.
    - ``YieldConv.CONTINUOUS``: years (``t_k``).
    - ``YieldConv.SIMPLE``: years (``t_k``); requires ``1 + y * tau > 0``.
    """
    y_dec = D(y)
    tau_dec = D(tau)

    with engine_context():
        if mode == YieldConv.PERIODIC:
            if isinstance(f, bool) or f <= 0:
                raise YieldSolverError(
                    f"PERIODIC discounting requires positive frequency, got {f!r}",
                    code="INVALID_YIELD",
                )
            base = _ONE + y_dec / Decimal(f)
            if base <= _ZERO:
                raise YieldSolverError(
                    f"Yield {y_dec} violates domain y/f > -1 for frequency {f}",
                    code="INVALID_YIELD",
                )
            if y_dec == _ZERO or tau_dec == _ZERO:
                return _ONE
            return _pow_neg(base, tau_dec)

        if mode == YieldConv.ANNUAL:
            base = _ONE + y_dec
            if base <= _ZERO:
                raise YieldSolverError(
                    f"Yield {y_dec} violates domain y > -1 for ANNUAL compounding",
                    code="INVALID_YIELD",
                )
            if y_dec == _ZERO or tau_dec == _ZERO:
                return _ONE
            return _pow_neg(base, tau_dec)

        if mode == YieldConv.CONTINUOUS:
            if y_dec == _ZERO or tau_dec == _ZERO:
                return _ONE
            try:
                return (-y_dec * tau_dec).exp()
            except (Overflow, InvalidOperation) as exc:
                raise YieldSolverError(
                    f"Numeric overflow evaluating continuous discount factor for y={y_dec}",
                    code="INVALID_YIELD",
                ) from exc

        if mode == YieldConv.SIMPLE:
            denom = _ONE + y_dec * tau_dec
            if denom <= _ZERO:
                raise YieldSolverError(
                    f"Yield {y_dec} violates domain 1 + y*t > 0 for SIMPLE compounding (t={tau_dec})",
                    code="INVALID_YIELD",
                )
            if y_dec == _ZERO or tau_dec == _ZERO:
                return _ONE
            return _ONE / denom

        raise YieldSolverError(f"Unsupported yield convention: {mode!r}", code="INVALID_YIELD")


def accrued_interest(
    ts: TermSheet,
    schedule: Sequence[Period],
    settlement: date,
) -> Decimal:
    """Compute unrounded accrued interest per 100 face (negative when ex-coupon)."""
    _, first_period = current_period(schedule, settlement)
    if ts.frequency == 0:
        return _ZERO

    with engine_context():
        scale = _HUNDRED / ts.face
        coupon_1 = first_period.coupon_amount * scale
        a = _clamped_accrual_fraction(ts, first_period, settlement)
        if is_ex_coupon(first_period, settlement, ts.record_date_days):
            return _normalize_zero(-coupon_1 * (_ONE - a))
        return _normalize_zero(coupon_1 * a)


def _period_length_in_periods(ts: TermSheet, period: Period) -> Decimal:
    """Return length of ``period`` in units of regular coupon periods (``1`` if regular)."""
    if not period.is_stub:
        return _ONE
    if ts.day_count == DayCount.ACT_ACT_ICMA:
        u_start = (
            period.unadjusted_start if period.unadjusted_start is not None else period.accrual_start
        )
        u_end = period.unadjusted_end if period.unadjusted_end is not None else period.accrual_end
        return Decimal(ts.frequency) * icma_year_fraction_in_period(ts, period, u_start, u_end)
    yf = year_fraction(
        ts.day_count,
        period.accrual_start,
        period.accrual_end,
        maturity=ts.maturity_date,
    )
    return Decimal(ts.frequency) * yf


def _remaining_periodic_weight(
    ts: TermSheet,
    first_period: Period,
    settlement: date,
) -> Decimal:
    """Return remaining Period-1 discount weight ``w`` in units of regular coupon periods.

    - Regular periods: ``w = 1 - a`` (exact street/ISMA periodic convention).
    - Stub periods: ``w = f * YF(settlement, period_end)`` via ICMA Rule 251 quasi-coupon
      arithmetic for ``ACT_ACT_ICMA`` (on unadjusted bounds) and ``year_fraction`` otherwise.
    """
    if not first_period.is_stub:
        return _ONE - _clamped_accrual_fraction(ts, first_period, settlement)

    if ts.day_count == DayCount.ACT_ACT_ICMA:
        u_start = (
            first_period.unadjusted_start
            if first_period.unadjusted_start is not None
            else first_period.accrual_start
        )
        u_end = (
            first_period.unadjusted_end
            if first_period.unadjusted_end is not None
            else first_period.accrual_end
        )
        if settlement >= u_end:
            return _ZERO
        eff_start = u_start if settlement <= u_start else settlement
        yf_rem = icma_year_fraction_in_period(ts, first_period, eff_start, u_end)
        return Decimal(ts.frequency) * yf_rem

    p_start = first_period.accrual_start
    p_end = first_period.accrual_end
    if settlement >= p_end:
        return _ZERO
    eff_start = p_start if settlement <= p_start else settlement
    yf_rem = year_fraction(
        ts.day_count,
        eff_start,
        p_end,
        maturity=ts.maturity_date,
    )
    return Decimal(ts.frequency) * yf_rem


def extract_pricing_terms(
    ts: TermSheet,
    schedule: Sequence[Period],
    settlement: date,
) -> PricingTerms:
    """Build normalized per-100-face cash flows, exponents, and effective yield mode.

    In ``PERIODIC`` mode:
    - Regular Period 1 uses ``w = 1 - a``; stub Period 1 uses ``w = f * YF(s, end_1)``.
    - Subsequent regular periods add ``1``; a trailing back-stub adds ``f * YF_stub``.
    - Final period (``N == 1``): uses ``SIMPLE`` (``CF / (1 + w * y / f)``) iff ``w <= 1``,
      and ``PERIODIC`` compounding (``CF / (1 + y / f)^w``) when ``w > 1`` (long back stub,
      matching QuantLib ``SimpleThenCompounded``).
    """
    start_idx, first_period = current_period(schedule, settlement)
    cfs = cashflows_after(schedule, settlement, ts.record_date_days)
    ai = accrued_interest(ts, schedule, settlement)

    with engine_context():
        scale = _HUNDRED / ts.face
        cfs_100 = tuple(cf.total * scale for cf in cfs)

        if ts.frequency == 0:
            t_mat = year_fraction(DayCount.ACT_365F, settlement, ts.maturity_date)
            eff_mode = (
                YieldConv.ANNUAL
                if ts.yield_convention in (YieldConv.PERIODIC, YieldConv.ANNUAL)
                else ts.yield_convention
            )
            return PricingTerms(
                cfs_per_100=cfs_100,
                taus=(t_mat,),
                effective_mode=eff_mode,
                effective_freq=1,
                cashflows=cfs,
                accrued=ai,
                original_mode=ts.yield_convention,
                original_freq=0,
            )

        if ts.yield_convention == YieldConv.PERIODIC:
            w = _remaining_periodic_weight(ts, first_period, settlement)
            if len(cfs) == 1 and w <= _ONE:
                t_rem = w / Decimal(ts.frequency)
                return PricingTerms(
                    cfs_per_100=cfs_100,
                    taus=(t_rem,),
                    effective_mode=YieldConv.SIMPLE,
                    effective_freq=ts.frequency,
                    cashflows=cfs,
                    accrued=ai,
                    original_mode=YieldConv.PERIODIC,
                    original_freq=ts.frequency,
                )
            tau_list: list[Decimal] = [w]
            running_tau = w
            for period in schedule[start_idx + 1 :]:
                running_tau += _period_length_in_periods(ts, period)
                tau_list.append(running_tau)
            return PricingTerms(
                cfs_per_100=cfs_100,
                taus=tuple(tau_list),
                effective_mode=YieldConv.PERIODIC,
                effective_freq=ts.frequency,
                cashflows=cfs,
                accrued=ai,
                original_mode=YieldConv.PERIODIC,
                original_freq=ts.frequency,
            )

        taus = tuple(
            year_fraction(DayCount.ACT_365F, settlement, cf.pay_date) for cf in cfs
        )
        return PricingTerms(
            cfs_per_100=cfs_100,
            taus=taus,
            effective_mode=ts.yield_convention,
            effective_freq=1,
            cashflows=cfs,
            accrued=ai,
            original_mode=ts.yield_convention,
            original_freq=ts.frequency,
        )


def _validate_original_periodic_domain(terms: PricingTerms, y_dec: Decimal) -> None:
    """Enforce ``y / f > -1`` whenever the bond's yield convention is PERIODIC."""
    if terms.original_mode == YieldConv.PERIODIC and terms.original_freq > 0:
        if _ONE + y_dec / Decimal(terms.original_freq) <= _ZERO:
            raise YieldSolverError(
                f"Yield {y_dec} violates domain y/f > -1 for frequency {terms.original_freq}",
                code="INVALID_YIELD",
            )


def evaluate_price_and_derivatives(
    terms: PricingTerms,
    y: Decimal,
) -> tuple[Decimal, Decimal, Decimal, Decimal]:
    """Evaluate ``(dirty_price, mac_numerator, dP_dy, d2P_dy2)`` in exact Decimal.

    Uses the exact cash-flow and ``tau`` arrays from :class:`PricingTerms` so
    pricing, yield solving, and analytic risk measures are mutually consistent.
    """
    y_dec = D(y)
    mode = terms.effective_mode
    f = terms.effective_freq

    with engine_context():
        _validate_original_periodic_domain(terms, y_dec)
        p_dirty = _ZERO
        mac_num = _ZERO
        dp_dy = _ZERO
        d2p_dy2 = _ZERO

        if mode == YieldConv.PERIODIC:
            f_dec = Decimal(f)
            one_plus = _ONE + y_dec / f_dec
            for cf, tau in zip(terms.cfs_per_100, terms.taus, strict=True):
                pv = cf * discount_factor(y_dec, tau, f, mode)
                t_years = tau / f_dec
                p_dirty += pv
                mac_num += t_years * pv
                d2p_dy2 += pv * tau * (tau + _ONE)
            dp_dy = -mac_num / one_plus
            d2p_dy2 = d2p_dy2 / (one_plus * one_plus * f_dec * f_dec)
            return p_dirty, mac_num, dp_dy, d2p_dy2

        if mode == YieldConv.ANNUAL:
            one_plus = _ONE + y_dec
            for cf, t_years in zip(terms.cfs_per_100, terms.taus, strict=True):
                pv = cf * discount_factor(y_dec, t_years, 1, mode)
                p_dirty += pv
                mac_num += t_years * pv
                d2p_dy2 += pv * t_years * (t_years + _ONE)
            dp_dy = -mac_num / one_plus
            d2p_dy2 = d2p_dy2 / (one_plus * one_plus)
            return p_dirty, mac_num, dp_dy, d2p_dy2

        if mode == YieldConv.CONTINUOUS:
            for cf, t_years in zip(terms.cfs_per_100, terms.taus, strict=True):
                pv = cf * discount_factor(y_dec, t_years, 1, mode)
                p_dirty += pv
                mac_num += t_years * pv
                d2p_dy2 += pv * t_years * t_years
            dp_dy = -mac_num
            return p_dirty, mac_num, dp_dy, d2p_dy2

        if mode == YieldConv.SIMPLE:
            for cf, t_years in zip(terms.cfs_per_100, terms.taus, strict=True):
                df = discount_factor(y_dec, t_years, 1, mode)
                pv = cf * df
                p_dirty += pv
                mac_num += t_years * pv
                dp_dy -= pv * t_years * df
                d2p_dy2 += _TWO * pv * t_years * t_years * df * df
            return p_dirty, mac_num, dp_dy, d2p_dy2

        raise YieldSolverError(f"Unsupported yield convention: {mode!r}", code="INVALID_YIELD")


def dirty_from_yield(
    ts: TermSheet,
    schedule: Sequence[Period],
    settlement: date,
    y: Decimal,
) -> Decimal:
    """Compute exact Decimal dirty price per 100 face for yield ``y``."""
    terms = extract_pricing_terms(ts, schedule, settlement)
    dirty, _, _, _ = evaluate_price_and_derivatives(terms, y)
    return dirty


def price_from_yield(
    ts: TermSheet,
    settlement: date,
    y: Decimal,
    calendar: Calendar,
    *,
    schedule: Sequence[Period] | None = None,
    solver_iterations: int = 0,
) -> PriceResult:
    """Price ``ts`` from yield ``y``, returning clean/dirty/accrued, risk, and cash flows."""
    from bondengine.pricing.risk import price_yield_elasticity, risk_measures_from_terms

    y_dec = D(y)
    sched = tuple(schedule) if schedule is not None else build_schedule(ts, calendar)
    terms = extract_pricing_terms(ts, sched, settlement)
    with engine_context():
        dirty, _, _, _ = evaluate_price_and_derivatives(terms, y_dec)
        clean = dirty - terms.accrued
        risk = risk_measures_from_terms(terms, y_dec)
        elasticity = price_yield_elasticity(risk["modified"], y_dec)

    return PriceResult(
        clean=clean,
        dirty=dirty,
        accrued=terms.accrued,
        ytm=y_dec,
        macaulay=risk["macaulay"],
        modified=risk["modified"],
        convexity=risk["convexity"],
        dv01=risk["dv01"],
        price_yield_elasticity=elasticity,
        solver_iterations=solver_iterations,
        cashflows=terms.cashflows,
    )
