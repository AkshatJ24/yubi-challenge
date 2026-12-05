"""Core primitives: fixed Decimal context, typed error hierarchy, and domain enums."""

from __future__ import annotations

from bondengine.core.decimal_ctx import (
    ENGINE_CONTEXT,
    ENGINE_PRECISION,
    D,
    engine_context,
    quantize_output,
)
from bondengine.core.enums import BDC, DayCount, Stub, YieldConv
from bondengine.core.errors import (
    BondEngineError,
    CalendarError,
    CurveError,
    DemandCurveError,
    InvalidTermSheet,
    NumericTypeError,
    SettlementOnOrAfterMaturity,
    SettlementOutOfRange,
    YieldSolverError,
)

__all__ = [
    "BDC",
    "ENGINE_CONTEXT",
    "ENGINE_PRECISION",
    "BondEngineError",
    "CalendarError",
    "CurveError",
    "D",
    "DayCount",
    "DemandCurveError",
    "InvalidTermSheet",
    "NumericTypeError",
    "SettlementOnOrAfterMaturity",
    "SettlementOutOfRange",
    "Stub",
    "YieldConv",
    "YieldSolverError",
    "engine_context",
    "quantize_output",
]
