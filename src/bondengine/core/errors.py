"""Typed exception hierarchy with stable machine-readable error codes.

All domain and validation errors subclass :class:`BondEngineError` so callers
and API/CLI layers can emit deterministic error envelopes without silent failures.
"""

from __future__ import annotations


class BondEngineError(Exception):
    """Base exception for all deterministic bond engine errors."""

    default_code: str = "BOND_ENGINE_ERROR"

    def __init__(self, code: str, message: str) -> None:
        self.code: str = code
        self.message: str = message
        super().__init__(f"[{code}] {message}")

    def to_dict(self) -> dict[str, dict[str, str]]:
        """Serialize error into the canonical API/CLI error envelope."""
        return {"error": {"code": self.code, "message": self.message}}


class InvalidTermSheet(BondEngineError):
    """Raised when a bond term sheet or convention parameter is invalid."""

    default_code: str = "INVALID_TERM_SHEET"

    def __init__(self, message: str, *, code: str | None = None) -> None:
        super().__init__(code if code is not None else self.default_code, message)


class SettlementOutOfRange(BondEngineError):
    """Raised when settlement precedes issue date or violates valid bounds."""

    default_code: str = "SETTLEMENT_OUT_OF_RANGE"

    def __init__(self, message: str, *, code: str | None = None) -> None:
        super().__init__(code if code is not None else self.default_code, message)


class SettlementOnOrAfterMaturity(BondEngineError):
    """Raised when settlement is on or after the bond's maturity date."""

    default_code: str = "SETTLEMENT_ON_OR_AFTER_MATURITY"

    def __init__(self, message: str, *, code: str | None = None) -> None:
        super().__init__(code if code is not None else self.default_code, message)


class YieldSolverError(BondEngineError):
    """Raised when the yield or spread solver cannot bracket or converge."""

    default_code: str = "YIELD_SOLVER_ERROR"

    def __init__(self, message: str, *, code: str | None = None) -> None:
        super().__init__(code if code is not None else self.default_code, message)


class CurveError(BondEngineError):
    """Raised when a discount/zero curve or market data input is invalid."""

    default_code: str = "CURVE_ERROR"

    def __init__(self, message: str, *, code: str | None = None) -> None:
        super().__init__(code if code is not None else self.default_code, message)


class DemandCurveError(BondEngineError):
    """Raised when a primary-market demand ladder or auction input is invalid."""

    default_code: str = "DEMAND_CURVE_ERROR"

    def __init__(self, message: str, *, code: str | None = None) -> None:
        super().__init__(code if code is not None else self.default_code, message)


class CalendarError(BondEngineError):
    """Raised when calendar data is malformed or no business day exists."""

    default_code: str = "CALENDAR_ERROR"

    def __init__(self, message: str, *, code: str | None = None) -> None:
        super().__init__(code if code is not None else self.default_code, message)


class NumericTypeError(BondEngineError):
    """Raised when a float, non-finite value, or unsupported type enters Decimal math."""

    default_code: str = "FLOAT_NOT_ALLOWED"

    def __init__(self, message: str, *, code: str | None = None) -> None:
        super().__init__(code if code is not None else self.default_code, message)
