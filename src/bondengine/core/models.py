"""Strict Pydantic v2 domain models for bond term sheets, schedules, and pricing I/O.

Design contract (PLAN.md Sections 6 & 7):
- All models are immutable (``frozen=True``) and reject unknown keys (``extra="forbid"``).
- All ``Decimal`` fields reject JSON/Python ``float`` inputs via :func:`_validate_strict_decimal`
  to prevent binary floating-point precision loss on term-sheet parameters.
- JSON aliases: ``TermSheet.isin_or_id`` accepts ``"id"`` or ``"isin_or_id"`` and serializes
  as ``"id"``; ``PriceRequest.yield_`` accepts ``"yield"`` or ``"yield_"`` and serializes as
  ``"yield"``; ``CouponStep.effective_from`` accepts ``"from"`` or ``"effective_from"`` and
  serializes as ``"from"``. Always dump with ``by_alias=True``.
- Schema validation failures map to :class:`InvalidTermSheet` with field paths included.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Mapping
from datetime import date
from decimal import Decimal
from typing import Annotated, Any, TypeVar

from pydantic import (
    AliasChoices,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    ValidationError,
    model_validator,
)

from bondengine.core.decimal_ctx import D, engine_context
from bondengine.core.enums import BDC, DayCount, Stub, YieldConv
from bondengine.core.errors import BondEngineError, InvalidTermSheet, NumericTypeError

MAX_COUPON_RATE: Decimal = Decimal("1")
VALID_FREQUENCIES: frozenset[int] = frozenset({0, 1, 2, 4, 12})

_ModelT = TypeVar("_ModelT", bound=BaseModel)


def _validate_strict_decimal(value: Any) -> Decimal:
    """Parse ``Decimal`` strictly from ``str``, ``int``, or ``Decimal``; reject ``float``."""
    try:
        return D(value)
    except NumericTypeError as exc:
        raise ValueError(f"[{exc.code}] {exc.message}") from exc


def _parse_enum_validator(enum_cls: type[DayCount | BDC | Stub | YieldConv]) -> Any:
    """Build a Pydantic ``BeforeValidator`` for case-insensitive strict enum parsing."""

    def _validator(value: Any) -> Any:
        try:
            return enum_cls.parse(value)
        except InvalidTermSheet as exc:
            raise ValueError(f"[{exc.code}] {exc.message}") from exc

    return BeforeValidator(_validator)


StrictDecimal = Annotated[Decimal, BeforeValidator(_validate_strict_decimal)]
StrictDayCount = Annotated[DayCount, _parse_enum_validator(DayCount)]
StrictBDC = Annotated[BDC, _parse_enum_validator(BDC)]
StrictStub = Annotated[Stub, _parse_enum_validator(Stub)]
StrictYieldConv = Annotated[YieldConv, _parse_enum_validator(YieldConv)]


def _format_validation_error(exc: ValidationError) -> str:
    """Format a Pydantic ``ValidationError`` deterministically with dotted field paths."""
    parts: list[str] = []
    for err in exc.errors(include_url=False):
        loc = ".".join(str(seg) for seg in err.get("loc", ()))
        msg = str(err.get("msg", "validation error"))
        parts.append(f"{loc}: {msg}" if loc else msg)
    return "; ".join(parts)


def parse_model_strict(model_cls: type[_ModelT], data: Mapping[str, Any]) -> _ModelT:
    """Validate a mapping into ``model_cls``, mapping Pydantic errors to ``InvalidTermSheet``."""
    try:
        return model_cls.model_validate(data)
    except BondEngineError:
        raise
    except ValidationError as exc:
        raise InvalidTermSheet(
            _format_validation_error(exc),
            code="INVALID_TERM_SHEET",
        ) from exc


def parse_model_json_strict(model_cls: type[_ModelT], raw_json: str) -> _ModelT:
    """Validate a JSON string into ``model_cls``, mapping errors to ``InvalidTermSheet``."""
    try:
        return model_cls.model_validate_json(raw_json)
    except BondEngineError:
        raise
    except ValidationError as exc:
        raise InvalidTermSheet(
            _format_validation_error(exc),
            code="INVALID_TERM_SHEET",
        ) from exc


class AmortizationStep(BaseModel):
    """Scheduled par principal amortization step expressed as percent of original face."""

    model_config = ConfigDict(frozen=True, extra="forbid", populate_by_name=True)

    date: dt.date
    pct_of_original: StrictDecimal

    @model_validator(mode="after")
    def _validate_pct(self) -> AmortizationStep:
        if self.pct_of_original <= Decimal(0):
            raise InvalidTermSheet(
                f"amortization.pct_of_original must be > 0, got {self.pct_of_original}",
                code="INVALID_AMORTIZATION",
            )
        if self.pct_of_original > Decimal(100):
            raise InvalidTermSheet(
                f"amortization.pct_of_original must be <= 100, got {self.pct_of_original}",
                code="INVALID_AMORTIZATION",
            )
        return self


class CouponStep(BaseModel):
    """Step-up coupon rate effective for accrual periods with ``accrual_start >= from``."""

    model_config = ConfigDict(frozen=True, extra="forbid", populate_by_name=True)

    effective_from: date = Field(
        validation_alias=AliasChoices("from", "effective_from"),
        serialization_alias="from",
    )
    rate: StrictDecimal

    @model_validator(mode="after")
    def _validate_rate(self) -> CouponStep:
        if self.rate < Decimal(0) or self.rate >= MAX_COUPON_RATE:
            raise InvalidTermSheet(
                f"coupon_schedule.rate must satisfy 0 <= rate < {MAX_COUPON_RATE}, got {self.rate}",
                code="INVALID_COUPON_SCHEDULE",
            )
        return self


class TermSheet(BaseModel):
    """Immutable fixed-income bond term sheet with strict financial validation."""

    model_config = ConfigDict(frozen=True, extra="forbid", populate_by_name=True)

    isin_or_id: str = Field(
        validation_alias=AliasChoices("id", "isin_or_id"),
        serialization_alias="id",
    )
    face: StrictDecimal = Decimal(100)
    issue_date: date
    maturity_date: date
    coupon_rate: StrictDecimal
    frequency: int
    day_count: StrictDayCount
    bdc: StrictBDC = BDC.MODIFIED_FOLLOWING
    calendar: str | None = None
    eom: bool = False
    stub: StrictStub = Stub.SHORT_FRONT
    first_coupon_date: date | None = None
    amortization: tuple[AmortizationStep, ...] = ()
    coupon_schedule: tuple[CouponStep, ...] = ()
    redemption: StrictDecimal = Decimal(100)
    record_date_days: int = 0
    yield_convention: StrictYieldConv = YieldConv.PERIODIC
    adjust_accrual: bool = False

    @model_validator(mode="after")
    def _validate_term_sheet(self) -> TermSheet:
        self._validate_core_fields()
        self._validate_zero_coupon_rules()
        self._validate_first_coupon()
        self._validate_amortization()
        self._validate_coupon_schedule()
        return self

    def _validate_core_fields(self) -> None:
        if not self.isin_or_id.strip():
            raise InvalidTermSheet("id must be a non-empty string", code="INVALID_ID")
        if self.face <= Decimal(0):
            raise InvalidTermSheet(f"face must be > 0, got {self.face}", code="INVALID_FACE")
        if self.redemption <= Decimal(0):
            raise InvalidTermSheet(
                f"redemption must be > 0, got {self.redemption}",
                code="INVALID_REDEMPTION",
            )
        if self.maturity_date <= self.issue_date:
            raise InvalidTermSheet(
                f"maturity_date ({self.maturity_date.isoformat()}) must be after "
                f"issue_date ({self.issue_date.isoformat()})",
                code="INVALID_DATE_RANGE",
            )
        if isinstance(self.frequency, bool) or self.frequency not in VALID_FREQUENCIES:
            raise InvalidTermSheet(
                f"frequency must be in {sorted(VALID_FREQUENCIES)}, got {self.frequency!r}",
                code="INVALID_FREQUENCY",
            )
        if self.coupon_rate < Decimal(0) or self.coupon_rate >= MAX_COUPON_RATE:
            raise InvalidTermSheet(
                f"coupon_rate must satisfy 0 <= rate < {MAX_COUPON_RATE}, got {self.coupon_rate}",
                code="INVALID_COUPON_RATE",
            )
        if isinstance(self.record_date_days, bool) or self.record_date_days < 0:
            raise InvalidTermSheet(
                f"record_date_days must be >= 0, got {self.record_date_days!r}",
                code="INVALID_RECORD_DATE_DAYS",
            )

    def _validate_zero_coupon_rules(self) -> None:
        if self.frequency != 0:
            return
        if self.coupon_rate != Decimal(0):
            raise InvalidTermSheet(
                f"Zero-coupon bond (frequency=0) requires coupon_rate == 0, got {self.coupon_rate}",
                code="INVALID_ZERO_COUPON",
            )
        if self.amortization:
            raise InvalidTermSheet(
                "Zero-coupon bond (frequency=0) cannot have an amortization schedule",
                code="INVALID_ZERO_COUPON",
            )
        if self.coupon_schedule:
            raise InvalidTermSheet(
                "Zero-coupon bond (frequency=0) cannot have a coupon_schedule",
                code="INVALID_ZERO_COUPON",
            )
        if self.first_coupon_date is not None:
            raise InvalidTermSheet(
                "Zero-coupon bond (frequency=0) cannot specify first_coupon_date",
                code="INVALID_ZERO_COUPON",
            )

    def _validate_first_coupon(self) -> None:
        if self.first_coupon_date is None:
            return
        if not (self.issue_date < self.first_coupon_date <= self.maturity_date):
            raise InvalidTermSheet(
                f"first_coupon_date ({self.first_coupon_date.isoformat()}) must lie in "
                f"({self.issue_date.isoformat()}, {self.maturity_date.isoformat()}]",
                code="INVALID_FIRST_COUPON_DATE",
            )

    def _validate_amortization(self) -> None:
        """Validate amortization bounds, strict ordering, pre-maturity sum, and maturity step."""
        if not self.amortization:
            return
        prev_date: date | None = None
        with engine_context():
            pre_maturity_pct = Decimal(0)
            maturity_step: AmortizationStep | None = None
            for step in self.amortization:
                if not (self.issue_date < step.date <= self.maturity_date):
                    raise InvalidTermSheet(
                        f"amortization date {step.date.isoformat()} must lie in "
                        f"({self.issue_date.isoformat()}, {self.maturity_date.isoformat()}]",
                        code="INVALID_AMORTIZATION",
                    )
                if prev_date is not None and step.date <= prev_date:
                    raise InvalidTermSheet(
                        f"amortization dates must be strictly increasing: "
                        f"{prev_date.isoformat()} -> {step.date.isoformat()}",
                        code="INVALID_AMORTIZATION",
                    )
                prev_date = step.date
                if step.date == self.maturity_date:
                    maturity_step = step
                else:
                    pre_maturity_pct += step.pct_of_original

            if pre_maturity_pct >= Decimal(100):
                raise InvalidTermSheet(
                    f"Sum of pre-maturity amortization percentages ({pre_maturity_pct}) "
                    f"must be strictly less than 100",
                    code="AMORT_FULLY_REPAID_BEFORE_MATURITY",
                )
            if maturity_step is not None:
                expected_maturity_pct = Decimal(100) - pre_maturity_pct
                if maturity_step.pct_of_original != expected_maturity_pct:
                    raise InvalidTermSheet(
                        f"Maturity amortization step ({maturity_step.pct_of_original}) must "
                        f"equal remaining principal percentage ({expected_maturity_pct})",
                        code="AMORT_MATURITY_STEP_MISMATCH",
                    )

    def _validate_coupon_schedule(self) -> None:
        if not self.coupon_schedule:
            return
        prev_date: date | None = None
        for step in self.coupon_schedule:
            if prev_date is not None and step.effective_from <= prev_date:
                raise InvalidTermSheet(
                    f"coupon_schedule dates must be strictly increasing: "
                    f"{prev_date.isoformat()} -> {step.effective_from.isoformat()}",
                    code="INVALID_COUPON_SCHEDULE",
                )
            prev_date = step.effective_from

    def cache_key(self) -> tuple[Any, ...]:
        """Return a stable, hashable tuple of all schedule-relevant fields for memoization."""
        return (
            self.face,
            self.issue_date,
            self.maturity_date,
            self.coupon_rate,
            self.frequency,
            self.day_count,
            self.bdc,
            self.calendar,
            self.eom,
            self.stub,
            self.first_coupon_date,
            self.redemption,
            self.adjust_accrual,
            tuple((step.date, step.pct_of_original) for step in self.amortization),
            tuple((step.effective_from, step.rate) for step in self.coupon_schedule),
        )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TermSheet:
        """Validate a dictionary into a :class:`TermSheet`."""
        return parse_model_strict(cls, data)

    @classmethod
    def from_json(cls, raw_json: str) -> TermSheet:
        """Validate a JSON string into a :class:`TermSheet`."""
        return parse_model_json_strict(cls, raw_json)


class Period(BaseModel):
    """Single accrual and payment period in a bond's cash-flow schedule."""

    model_config = ConfigDict(frozen=True, extra="forbid", populate_by_name=True)

    accrual_start: date
    accrual_end: date
    pay_date: date
    notional_start: StrictDecimal = Decimal(0)
    coupon_rate: StrictDecimal = Decimal(0)
    principal_paid: StrictDecimal = Decimal(0)
    coupon_amount: StrictDecimal = Decimal(0)
    redemption_premium: StrictDecimal = Decimal(0)
    unadjusted_start: date | None = None
    unadjusted_end: date | None = None
    is_stub: bool = False
    stub_type: StrictStub | None = None


class CashFlow(BaseModel):
    """Future cash flow observed from a settlement date."""

    model_config = ConfigDict(frozen=True, extra="forbid", populate_by_name=True)

    pay_date: date
    accrual_start: date
    accrual_end: date
    coupon: StrictDecimal
    principal: StrictDecimal
    redemption_premium: StrictDecimal = Decimal(0)
    total: StrictDecimal
    notional_start: StrictDecimal
    is_ex_coupon: bool = False


class PriceRequest(BaseModel):
    """Pricing or yield-solving request with exactly one market input specified."""

    model_config = ConfigDict(frozen=True, extra="forbid", populate_by_name=True)

    term_sheet: TermSheet
    settlement: date
    yield_: StrictDecimal | None = Field(
        default=None,
        validation_alias=AliasChoices("yield", "yield_"),
        serialization_alias="yield",
    )
    clean_price: StrictDecimal | None = None
    dirty_price: StrictDecimal | None = None

    @model_validator(mode="after")
    def _validate_exactly_one_input(self) -> PriceRequest:
        provided = sum(
            x is not None for x in (self.yield_, self.clean_price, self.dirty_price)
        )
        if provided != 1:
            raise InvalidTermSheet(
                "PriceRequest requires exactly one of 'yield', 'clean_price', or 'dirty_price'",
                code="INVALID_PRICE_REQUEST",
            )
        return self

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PriceRequest:
        """Validate a dictionary into a :class:`PriceRequest`."""
        return parse_model_strict(cls, data)

    @classmethod
    def from_json(cls, raw_json: str) -> PriceRequest:
        """Validate a JSON string into a :class:`PriceRequest`."""
        return parse_model_json_strict(cls, raw_json)


class PriceResult(BaseModel):
    """Deterministic pricing and risk result (all price/risk metrics quoted per 100 face)."""

    model_config = ConfigDict(frozen=True, extra="forbid", populate_by_name=True)

    clean: StrictDecimal
    dirty: StrictDecimal
    accrued: StrictDecimal
    ytm: StrictDecimal
    macaulay: StrictDecimal
    modified: StrictDecimal
    convexity: StrictDecimal
    dv01: StrictDecimal
    price_yield_elasticity: StrictDecimal
    solver_iterations: int
    cashflows: tuple[CashFlow, ...]
