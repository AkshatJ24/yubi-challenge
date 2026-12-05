"""Pure-Decimal discount-factor and zero-rate curve interpolators (PLAN.md Section 5.8).

Mathematical conventions (continuously compounded zero rates ``r_i`` at times ``t_i > 0``
with discount factors ``df_i = exp(-r_i * t_i)`` and ``ln_df_i = -r_i * t_i``):
- ``t == 0``: ``df(0) = 1`` exactly.
- ``t < 0``: raises :class:`CurveError` (code ``CURVE_NEGATIVE_TIME``).
- Short-end flat-forward extrapolation (``0 < t < t_1``):
  forward rate held constant at ``f_0 = r_1 = -ln(df_1) / t_1``, so
  ``ln df(t) = -r_1 * t`` and ``df(t) = exp(-r_1 * t)``.
- Long-end flat-forward extrapolation (``t > t_n``):
  forward rate held constant at the final segment forward rate
  ``f_last = -(ln_df_n - ln_df_{n-1}) / (t_n - t_{n-1}) = (r_n * t_n - r_{n-1} * t_{n-1}) / (t_n - t_{n-1})``,
  so ``ln df(t) = ln_df_n - f_last * (t - t_n)`` and ``df(t) = exp(ln df(t))``.
- Interior interpolation (``t_i <= t <= t_{i+1}``):
  - ``LOG_LINEAR_DF``: linear in ``ln df(t)`` (equivalently piecewise-constant forward rate):
    ``ln df(t) = ln_df_i + ((t - t_i) / (t_{i+1} - t_i)) * (ln_df_{i+1} - ln_df_i)``.
  - ``LINEAR_ZERO``: linear in continuously compounded zero rate ``r(t)``:
    ``r(t) = r_i + ((t - t_i) / (t_{i+1} - t_i)) * (r_{i+1} - r_i)``, ``df(t) = exp(-r(t) * t)``.
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, Overflow
from enum import Enum
from typing import Protocol

from bondengine.core.decimal_ctx import D, engine_context
from bondengine.core.errors import CurveError

_ZERO = Decimal(0)
_ONE = Decimal(1)


class CurveInterpMethod(str, Enum):
    """Supported zero-curve interpolation methods."""

    LOG_LINEAR_DF = "LOG_LINEAR_DF"
    LINEAR_ZERO = "LINEAR_ZERO"

    @classmethod
    def parse(cls, value: str | CurveInterpMethod) -> CurveInterpMethod:
        """Case-insensitively parse an interpolation method name."""
        if isinstance(value, cls):
            return value
        if not isinstance(value, str):
            raise CurveError(
                f"Expected string for CurveInterpMethod, got {type(value).__name__}",
                code="CURVE_UNKNOWN_INTERPOLATION",
            )
        norm = value.strip().upper()
        for member in cls:
            if member.value == norm or member.name == norm:
                return member
        allowed = ", ".join(m.value for m in cls)
        raise CurveError(
            f"Unknown curve interpolation method {value!r}; allowed: {allowed}",
            code="CURVE_UNKNOWN_INTERPOLATION",
        )


class CurveInterpolator(Protocol):
    """Immutable callable protocol returning discount factor ``df(t)`` for ``t >= 0``."""

    def __call__(self, t: Decimal) -> Decimal:
        """Evaluate discount factor ``df(t)`` in exact Decimal arithmetic."""
        ...


def _validate_pillar_grid(times: Sequence[Decimal], values: Sequence[Decimal]) -> None:
    """Ensure pillar arrays have >= 2 strictly increasing positive times and equal lengths."""
    if len(times) != len(values):
        raise CurveError(
            f"Pillar times length ({len(times)}) does not match values length ({len(values)})",
            code="CURVE_INVALID_PILLARS",
        )
    if len(times) < 2:
        raise CurveError(
            f"Curve requires at least 2 pillars, got {len(times)}",
            code="CURVE_TOO_FEW_PILLARS",
        )
    for idx, t_val in enumerate(times):
        if t_val <= _ZERO:
            raise CurveError(
                f"Pillar {idx} has non-positive time {t_val}; pillar times must be > 0",
                code="CURVE_NON_POSITIVE_TIME",
            )
        if idx > 0 and t_val <= times[idx - 1]:
            code = "CURVE_DUPLICATE_PILLAR" if t_val == times[idx - 1] else "CURVE_UNSORTED_PILLARS"
            raise CurveError(
                f"Pillar times must be strictly increasing: {times[idx - 1]} -> {t_val}",
                code=code,
            )


def _safe_exp(x: Decimal) -> Decimal:
    """Compute ``exp(x)`` inside the engine context, converting traps to :class:`CurveError`."""
    try:
        return x.exp()
    except (Overflow, InvalidOperation) as exc:
        raise CurveError(
            f"Numeric overflow/invalid operation evaluating exp({x})",
            code="CURVE_NUMERIC_ERROR",
        ) from exc


def _last_segment_forward(times: Sequence[Decimal], rates: Sequence[Decimal]) -> Decimal:
    """Compute final segment flat forward rate ``(r_n*t_n - r_{n-1}*t_{n-1}) / (t_n - t_{n-1})``."""
    return (rates[-1] * times[-1] - rates[-2] * times[-2]) / (times[-1] - times[-2])


def interp_loglinear_df(
    times: Sequence[Decimal],
    rates: Sequence[Decimal],
    t: Decimal,
) -> Decimal:
    """Evaluate discount factor ``df(t)`` via log-linear DF interpolation and flat-forward tails.

    ``rates`` are continuously compounded zero rates at ``times``, so ``ln df_i = -r_i * t_i``.
    """
    t_dec = D(t)
    if t_dec < _ZERO:
        raise CurveError(f"Curve time t must be >= 0, got {t_dec}", code="CURVE_NEGATIVE_TIME")
    _validate_pillar_grid(times, rates)
    if t_dec == _ZERO:
        return _ONE

    with engine_context():
        if t_dec <= times[0]:
            return _safe_exp(-rates[0] * t_dec)
        if t_dec >= times[-1]:
            f_last = _last_segment_forward(times, rates)
            ln_df_last = -rates[-1] * times[-1]
            return _safe_exp(ln_df_last - f_last * (t_dec - times[-1]))

        idx = bisect_right(times, t_dec) - 1
        t0, t1 = times[idx], times[idx + 1]
        if t_dec == t0:
            return _safe_exp(-rates[idx] * t0)
        ln_df0 = -rates[idx] * t0
        ln_df1 = -rates[idx + 1] * t1
        weight = (t_dec - t0) / (t1 - t0)
        ln_df = ln_df0 + weight * (ln_df1 - ln_df0)
        return _safe_exp(ln_df)


def interp_linear_zero(
    times: Sequence[Decimal],
    rates: Sequence[Decimal],
    t: Decimal,
) -> Decimal:
    """Evaluate discount factor ``df(t)`` via linear zero-rate interpolation and flat-forward tails.

    For ``t_1 <= t <= t_n``, interpolates ``r(t)`` linearly and returns ``exp(-r(t) * t)``.
    Beyond ``[t_1, t_n]``, extrapolates with flat forward rates (``r_1`` at the short end
    and ``f_last`` at the long end) to keep discount factors continuous and well-behaved.
    """
    t_dec = D(t)
    if t_dec < _ZERO:
        raise CurveError(f"Curve time t must be >= 0, got {t_dec}", code="CURVE_NEGATIVE_TIME")
    _validate_pillar_grid(times, rates)
    if t_dec == _ZERO:
        return _ONE

    with engine_context():
        if t_dec <= times[0]:
            return _safe_exp(-rates[0] * t_dec)
        if t_dec >= times[-1]:
            f_last = _last_segment_forward(times, rates)
            ln_df_last = -rates[-1] * times[-1]
            return _safe_exp(ln_df_last - f_last * (t_dec - times[-1]))

        idx = bisect_right(times, t_dec) - 1
        t0, t1 = times[idx], times[idx + 1]
        if t_dec == t0:
            return _safe_exp(-rates[idx] * t0)
        weight = (t_dec - t0) / (t1 - t0)
        r_t = rates[idx] + weight * (rates[idx + 1] - rates[idx])
        return _safe_exp(-r_t * t_dec)


@dataclass(frozen=True)
class LogLinearDFInterpolator:
    """Immutable callable discount-factor interpolator (log-linear DF, flat-forward tails)."""

    times: tuple[Decimal, ...]
    rates: tuple[Decimal, ...]

    def __post_init__(self) -> None:
        _validate_pillar_grid(self.times, self.rates)

    def __call__(self, t: Decimal) -> Decimal:
        return interp_loglinear_df(self.times, self.rates, t)


@dataclass(frozen=True)
class LinearZeroInterpolator:
    """Immutable callable discount-factor interpolator (linear zero rate, flat-forward tails)."""

    times: tuple[Decimal, ...]
    rates: tuple[Decimal, ...]

    def __post_init__(self) -> None:
        _validate_pillar_grid(self.times, self.rates)

    def __call__(self, t: Decimal) -> Decimal:
        return interp_linear_zero(self.times, self.rates, t)


def make_interpolator(
    method: CurveInterpMethod | str,
    times: Sequence[Decimal],
    rates: Sequence[Decimal],
) -> LogLinearDFInterpolator | LinearZeroInterpolator:
    """Instantiate the requested immutable curve interpolator."""
    parsed = CurveInterpMethod.parse(method)
    t_tuple = tuple(D(x) for x in times)
    r_tuple = tuple(D(x) for x in rates)
    if parsed == CurveInterpMethod.LOG_LINEAR_DF:
        return LogLinearDFInterpolator(times=t_tuple, rates=r_tuple)
    return LinearZeroInterpolator(times=t_tuple, rates=r_tuple)
