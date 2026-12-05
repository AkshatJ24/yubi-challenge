"""Fixed-precision Decimal arithmetic context and safe conversion helpers.

Numeric policy (PLAN.md Section 5.1):
- Precision: 34 significant digits (IEEE 754 decimal128 equivalent).
- Rounding: ``ROUND_HALF_EVEN`` (banker's rounding).
- Traps enabled: ``InvalidOperation``, ``DivisionByZero``, ``Overflow``.
- Floats are strictly rejected on the reference Decimal code path.
- Output rounding occurs only at the serialization boundary via :func:`quantize_output`.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from decimal import (
    ROUND_HALF_EVEN,
    Context,
    Decimal,
    DivisionByZero,
    InvalidOperation,
    Overflow,
    localcontext,
)

from bondengine.core.errors import NumericTypeError

ENGINE_PRECISION: int = 34

ENGINE_CONTEXT: Context = Context(
    prec=ENGINE_PRECISION,
    rounding=ROUND_HALF_EVEN,
    traps=[InvalidOperation, DivisionByZero, Overflow],
)


@contextmanager
def engine_context() -> Iterator[Context]:
    """Run Decimal operations inside a fresh copy of :data:`ENGINE_CONTEXT`."""
    with localcontext(ENGINE_CONTEXT) as ctx:
        yield ctx


def D(x: Decimal | int | str) -> Decimal:  # noqa: N802
    """Convert ``str``, ``int``, or ``Decimal`` to a finite ``Decimal``.

    Explicitly rejects ``float``, ``bool``, and non-finite values (NaN/Inf)
    by raising :class:`NumericTypeError`.
    """
    if isinstance(x, bool):
        raise NumericTypeError(
            "Boolean values cannot be converted to Decimal",
            code="INVALID_DECIMAL_INPUT",
        )
    if isinstance(x, float):
        raise NumericTypeError(
            "Float inputs are forbidden on the reference Decimal path; pass str, int, or Decimal",
            code="FLOAT_NOT_ALLOWED",
        )
    if isinstance(x, Decimal):
        if not x.is_finite():
            raise NumericTypeError(
                f"Non-finite Decimal value is not allowed: {x}",
                code="NON_FINITE_DECIMAL",
            )
        return x
    if isinstance(x, int):
        return Decimal(x)
    if isinstance(x, str):
        cleaned = x.strip()
        if not cleaned:
            raise NumericTypeError(
                "Empty string cannot be converted to Decimal",
                code="INVALID_DECIMAL_INPUT",
            )
        try:
            with engine_context():
                val = Decimal(cleaned)
        except InvalidOperation as exc:
            raise NumericTypeError(
                f"Invalid Decimal string: {x!r}",
                code="INVALID_DECIMAL_INPUT",
            ) from exc
        if not val.is_finite():
            raise NumericTypeError(
                f"Non-finite Decimal string is not allowed: {x!r}",
                code="NON_FINITE_DECIMAL",
            )
        return val
    raise NumericTypeError(
        f"Unsupported type for Decimal conversion: {type(x).__name__}",
        code="INVALID_DECIMAL_INPUT",
    )


def quantize_output(x: Decimal, places: int = 10) -> Decimal:
    """Quantize a finite Decimal to ``places`` decimal places using ``ROUND_HALF_EVEN``.

    Normalizes signed zero (``-0.0000000000``) to positive zero for canonical
    byte-identical JSON serialization.
    """
    if isinstance(places, bool) or not isinstance(places, int) or places < 0:
        raise NumericTypeError(
            f"places must be a non-negative integer, got {places!r}",
            code="INVALID_DECIMAL_INPUT",
        )
    val = D(x)
    with engine_context():
        quantum = Decimal(10) ** (-places)
        result = val.quantize(quantum, rounding=ROUND_HALF_EVEN)
        if result == 0:
            return Decimal(0).quantize(quantum, rounding=ROUND_HALF_EVEN)
        return result
