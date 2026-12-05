"""Continuously compounded immutable zero-rate curve (PLAN.md Section 5.8).

Conventions implemented:
- Zero rates ``r(t)`` are continuously compounded under the curve's day-count
  convention (default ``ACT_365F``): ``df(t) = exp(-r(t) * t)``.
- Forward rate over ``[t1, t2]`` (``0 <= t1 < t2``):
  ``f(t1, t2) = -ln(df(t2) / df(t1)) / (t2 - t1)``.
- Par yield at maturity ``T > 0`` with coupon frequency ``f in {1, 2, 4, 12}``:
  ``c_par(T, f) = (1 - df(T)) / sum_{k=1..N} dt_k * df(t_k)`` where ``t_k`` steps
  backward from ``T`` in increments of ``1 / f`` down to the first positive cash-flow
  time ``t_1 in (0, 1/f]`` and ``dt_k = t_k - t_{k-1}`` (``t_0 = 0``).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, InvalidOperation

from bondengine.core.decimal_ctx import D, engine_context
from bondengine.core.enums import DayCount
from bondengine.core.errors import CurveError, NumericTypeError
from bondengine.dates.daycount import year_fraction
from bondengine.market.interpolation import (
    CurveInterpMethod,
    LinearZeroInterpolator,
    LogLinearDFInterpolator,
    make_interpolator,
)

_ZERO = Decimal(0)
_ONE = Decimal(1)
_MIN_ZERO_RATE = Decimal("-1")
_ONE_BP = Decimal("0.0001")
_VALID_PAR_FREQS: frozenset[int] = frozenset({1, 2, 4, 12})


@dataclass(frozen=True)
class CurvePillar:
    """Single validated zero-curve pillar."""

    tenor_years: Decimal
    zero_rate: Decimal
    pillar_date: date | None = None
    label: str | None = None


def _coerce_curve_decimal(value: Decimal | int | str, field: str) -> Decimal:
    """Convert a strict curve input to finite Decimal, mapping errors to :class:`CurveError`."""
    try:
        return D(value)
    except NumericTypeError as exc:
        raise CurveError(f"Invalid {field}: {exc.message}", code="CURVE_INVALID_NUMBER") from exc


@dataclass(frozen=True)
class ZeroCurve:
    """Immutable continuously compounded zero-rate curve."""

    valuation_date: date
    pillars: tuple[CurvePillar, ...]
    interpolation: CurveInterpMethod
    day_count: DayCount
    name: str
    _interpolator: LogLinearDFInterpolator | LinearZeroInterpolator

    @classmethod
    def from_pillars(
        cls,
        pillars: Sequence[tuple[date | Decimal | int | str, Decimal | int | str] | CurvePillar],
        valuation_date: date,
        interpolation: CurveInterpMethod | str = CurveInterpMethod.LOG_LINEAR_DF,
        day_count: DayCount | str = DayCount.ACT_365F,
        *,
        name: str = "ZERO_CURVE",
    ) -> ZeroCurve:
        """Construct and validate a :class:`ZeroCurve` from ``(date|tenor, zero_rate)`` pillars.

        Validation rules (I-14, E-20):
        - At least 2 pillars required.
        - Pillar times must be strictly positive and strictly increasing (duplicates and
          unsorted pillars raise :class:`CurveError` naming the offending values).
        - Zero rates must be finite and strictly greater than ``-1`` (-100%).
        """
        interp_enum = CurveInterpMethod.parse(interpolation)
        dc_enum = DayCount.parse(day_count) if isinstance(day_count, str) else day_count
        if dc_enum == DayCount.ACT_ACT_ICMA:
            raise CurveError(
                "ZeroCurve day_count cannot be ACT_ACT_ICMA (no coupon reference period)",
                code="CURVE_INVALID_DAY_COUNT",
            )
        if len(pillars) < 2:
            raise CurveError(
                f"ZeroCurve requires at least 2 pillars, got {len(pillars)}",
                code="CURVE_TOO_FEW_PILLARS",
            )

        parsed_pillars: list[CurvePillar] = []
        times: list[Decimal] = []
        rates: list[Decimal] = []

        for idx, item in enumerate(pillars):
            if isinstance(item, CurvePillar):
                t_val = _coerce_curve_decimal(item.tenor_years, f"pillar[{idx}].tenor_years")
                r_val = _coerce_curve_decimal(item.zero_rate, f"pillar[{idx}].zero_rate")
                p_date = item.pillar_date
                label = item.label
            else:
                if len(item) != 2:
                    raise CurveError(
                        f"Pillar[{idx}] must be a 2-tuple (date|tenor, zero_rate)",
                        code="CURVE_INVALID_PILLARS",
                    )
                raw_x, raw_r = item
                r_val = _coerce_curve_decimal(raw_r, f"pillar[{idx}].zero_rate")
                label = None
                if isinstance(raw_x, date):
                    if raw_x <= valuation_date:
                        raise CurveError(
                            f"Pillar[{idx}] date {raw_x.isoformat()} must be strictly after "
                            f"valuation_date {valuation_date.isoformat()}",
                            code="CURVE_NON_POSITIVE_TIME",
                        )
                    t_val = year_fraction(dc_enum, valuation_date, raw_x)
                    p_date = raw_x
                else:
                    t_val = _coerce_curve_decimal(raw_x, f"pillar[{idx}].tenor_years")
                    p_date = None

            if t_val <= _ZERO:
                raise CurveError(
                    f"Pillar[{idx}] time {t_val} must be strictly positive",
                    code="CURVE_NON_POSITIVE_TIME",
                )
            if r_val <= _MIN_ZERO_RATE:
                raise CurveError(
                    f"Pillar[{idx}] zero rate {r_val} must be > -1",
                    code="CURVE_INVALID_RATE",
                )
            if times and t_val <= times[-1]:
                code = (
                    "CURVE_DUPLICATE_PILLAR" if t_val == times[-1] else "CURVE_UNSORTED_PILLARS"
                )
                raise CurveError(
                    f"Pillar times must be strictly increasing at index {idx}: "
                    f"previous={times[-1]}, current={t_val}",
                    code=code,
                )

            times.append(t_val)
            rates.append(r_val)
            parsed_pillars.append(
                CurvePillar(
                    tenor_years=t_val,
                    zero_rate=r_val,
                    pillar_date=p_date,
                    label=label,
                )
            )

        interpolator = make_interpolator(interp_enum, times, rates)
        return cls(
            valuation_date=valuation_date,
            pillars=tuple(parsed_pillars),
            interpolation=interp_enum,
            day_count=dc_enum,
            name=name,
            _interpolator=interpolator,
        )

    def df(self, t: Decimal | int | str) -> Decimal:
        """Return discount factor ``df(t)`` for time ``t >= 0`` in years."""
        t_dec = _coerce_curve_decimal(t, "t")
        return self._interpolator(t_dec)

    def df_date(self, d: date) -> Decimal:
        """Return discount factor for calendar date ``d >= valuation_date``."""
        if d < self.valuation_date:
            raise CurveError(
                f"Date {d.isoformat()} precedes curve valuation_date "
                f"{self.valuation_date.isoformat()}",
                code="CURVE_NEGATIVE_TIME",
            )
        if d == self.valuation_date:
            return _ONE
        t_val = year_fraction(self.day_count, self.valuation_date, d)
        return self.df(t_val)

    def zero_rate(self, t: Decimal | int | str) -> Decimal:
        """Return continuously compounded zero rate ``r(t) = -ln(df(t)) / t`` for ``t >= 0``."""
        t_dec = _coerce_curve_decimal(t, "t")
        if t_dec < _ZERO:
            raise CurveError(f"Curve time t must be >= 0, got {t_dec}", code="CURVE_NEGATIVE_TIME")
        if t_dec == _ZERO:
            return self.pillars[0].zero_rate
        with engine_context():
            df_val = self.df(t_dec)
            try:
                return -(df_val.ln()) / t_dec
            except InvalidOperation as exc:
                raise CurveError(
                    f"Cannot compute zero_rate from discount factor {df_val} at t={t_dec}",
                    code="CURVE_NUMERIC_ERROR",
                ) from exc

    def forward_rate(self, t1: Decimal | int | str, t2: Decimal | int | str) -> Decimal:
        """Return continuously compounded forward rate over ``[t1, t2]`` with ``0 <= t1 < t2``."""
        t1_dec = _coerce_curve_decimal(t1, "t1")
        t2_dec = _coerce_curve_decimal(t2, "t2")
        if t1_dec < _ZERO or t2_dec <= t1_dec:
            raise CurveError(
                f"Forward interval must satisfy 0 <= t1 < t2, got [{t1_dec}, {t2_dec}]",
                code="CURVE_INVALID_FORWARD_INTERVAL",
            )
        with engine_context():
            df1 = self.df(t1_dec)
            df2 = self.df(t2_dec)
            return -((df2 / df1).ln()) / (t2_dec - t1_dec)

    def par_yield(self, maturity: Decimal | int | str | date, freq: int = 2) -> Decimal:
        """Compute implied par coupon yield at ``maturity`` for coupon frequency ``freq``."""
        if isinstance(freq, bool) or freq not in _VALID_PAR_FREQS:
            raise CurveError(
                f"Par yield frequency must be in {sorted(_VALID_PAR_FREQS)}, got {freq!r}",
                code="CURVE_INVALID_FREQUENCY",
            )
        if isinstance(maturity, date):
            if maturity <= self.valuation_date:
                raise CurveError(
                    f"Par yield maturity {maturity.isoformat()} must be after "
                    f"valuation_date {self.valuation_date.isoformat()}",
                    code="CURVE_NON_POSITIVE_TIME",
                )
            t_mat = year_fraction(self.day_count, self.valuation_date, maturity)
        else:
            t_mat = _coerce_curve_decimal(maturity, "maturity")
            if t_mat <= _ZERO:
                raise CurveError(
                    f"Par yield maturity must be > 0, got {t_mat}",
                    code="CURVE_NON_POSITIVE_TIME",
                )

        with engine_context():
            step = _ONE / Decimal(freq)
            # Build payment times backward from t_mat in increments of 1/freq
            rev_times: list[Decimal] = [t_mat]
            k = 1
            while True:
                prev_t = t_mat - Decimal(k) * step
                if prev_t <= _ZERO:
                    break
                rev_times.append(prev_t)
                k += 1
            pay_times = list(reversed(rev_times))

            annuity = _ZERO
            prev = _ZERO
            for pay_t in pay_times:
                dt = pay_t - prev
                annuity += dt * self.df(pay_t)
                prev = pay_t

            df_mat = self.df(t_mat)
            if annuity <= _ZERO:
                raise CurveError(
                    f"Non-positive par-yield annuity ({annuity}) at maturity {t_mat}",
                    code="CURVE_NUMERIC_ERROR",
                )
            return (_ONE - df_mat) / annuity

    def bumped(self, bp: Decimal | int | str) -> ZeroCurve:
        """Return a new :class:`ZeroCurve` with all pillar zero rates shifted by ``bp`` bps."""
        bp_dec = _coerce_curve_decimal(bp, "bp")
        with engine_context():
            shift = bp_dec * _ONE_BP
            shifted_pillars = tuple(
                CurvePillar(
                    tenor_years=p.tenor_years,
                    zero_rate=p.zero_rate + shift,
                    pillar_date=p.pillar_date,
                    label=p.label,
                )
                for p in self.pillars
            )
        return ZeroCurve.from_pillars(
            shifted_pillars,
            valuation_date=self.valuation_date,
            interpolation=self.interpolation,
            day_count=self.day_count,
            name=f"{self.name}_BUMP_{bp_dec}BP",
        )
