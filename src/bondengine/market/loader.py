"""Strict CSV and JSON market data loaders for zero curves and bond quotes (PLAN.md §7).

Validation guarantees:
- UTF-8 BOM tolerance via ``utf-8-sig`` decoding.
- Rejects JSON ``NaN`` / ``Infinity`` / ``-Infinity`` constants via ``parse_constant``.
- Reports exact CSV row numbers or JSON item indices in :class:`CurveError` messages.
- Numeric coercion policy:
  - Curve pillar rates/tenors may be supplied as strings, ints, or JSON floats; floats
    are converted via ``Decimal(repr(x))`` rather than ``Decimal(x)`` because Python's
    ``repr(float)`` yields the shortest decimal string that round-trips to the IEEE 754
    value (e.g., ``Decimal(repr(0.07)) == Decimal('0.07')``), avoiding binary-float noise
    like ``0.07000000000000000666...``.
  - Money/price fields in quotes (``clean_price``, ``dirty_price``) strictly reject JSON
    floats (only ``str``/``int`` accepted) to preserve exact decimal quoting precision.
"""

from __future__ import annotations

import csv
import io
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from bondengine.core.decimal_ctx import D
from bondengine.core.enums import DayCount
from bondengine.core.errors import CurveError, NumericTypeError
from bondengine.market.curve import CurvePillar, ZeroCurve
from bondengine.market.interpolation import CurveInterpMethod

_CURVE_JSON_KEYS: frozenset[str] = frozenset(
    {"_comment", "name", "valuation_date", "interpolation", "day_count", "pillars"}
)
_PILLAR_JSON_KEYS: frozenset[str] = frozenset({"label", "tenor_years", "date", "zero_rate"})
_QUOTE_JSON_KEYS: frozenset[str] = frozenset(
    {"id", "settlement", "clean_price", "dirty_price", "yield"}
)
_CSV_CURVE_TENOR_HEADERS: frozenset[str] = frozenset({"tenor_years", "zero_rate"})
_CSV_CURVE_DATE_HEADERS: frozenset[str] = frozenset({"date", "zero_rate"})
_CSV_CURVE_ALLOWED: frozenset[str] = frozenset({"label", "tenor_years", "date", "zero_rate"})
_CSV_QUOTE_ALLOWED: frozenset[str] = frozenset(
    {"id", "settlement", "clean_price", "dirty_price", "yield"}
)


@dataclass(frozen=True)
class MarketQuote:
    """Validated market quote for a bond identified by ``instrument_id``."""

    instrument_id: str
    settlement: date
    clean_price: Decimal | None = None
    dirty_price: Decimal | None = None
    yield_: Decimal | None = None


def _reject_json_constant(token: str) -> Any:
    """Reject non-standard JSON numeric constants (NaN, Infinity, -Infinity)."""
    raise CurveError(
        f"Non-finite JSON numeric constant {token!r} is not allowed",
        code="MARKET_NON_FINITE_NUMBER",
    )


def _read_text_utf8_bom(path: str | Path) -> str:
    """Read a text file with UTF-8 BOM tolerance, wrapping OS errors in :class:`CurveError`."""
    file_path = Path(path)
    try:
        return file_path.read_text(encoding="utf-8-sig")
    except OSError as exc:
        raise CurveError(
            f"Failed to read market data file {file_path}: {exc}",
            code="MARKET_IO_ERROR",
        ) from exc


def _parse_json_strict(text: str, source_name: str) -> Any:
    """Parse JSON while forbidding NaN/Infinity constants."""
    try:
        return json.loads(text, parse_constant=_reject_json_constant)
    except CurveError:
        raise
    except json.JSONDecodeError as exc:
        raise CurveError(
            f"Malformed JSON in {source_name} at line {exc.lineno}, col {exc.colno}: {exc.msg}",
            code="MARKET_INVALID_JSON",
        ) from exc


def _parse_iso_date(raw: Any, context: str) -> date:
    """Strictly parse an ISO ``YYYY-MM-DD`` date string."""
    if not isinstance(raw, str) or len(raw.strip()) != 10:
        raise CurveError(
            f"{context}: expected ISO YYYY-MM-DD date string, got {raw!r}",
            code="MARKET_INVALID_DATE",
        )
    cleaned = raw.strip()
    if cleaned[4] != "-" or cleaned[7] != "-":
        raise CurveError(
            f"{context}: expected ISO YYYY-MM-DD date string, got {raw!r}",
            code="MARKET_INVALID_DATE",
        )
    try:
        return date.fromisoformat(cleaned)
    except ValueError as exc:
        raise CurveError(
            f"{context}: invalid date {raw!r}: {exc}",
            code="MARKET_INVALID_DATE",
        ) from exc


def _parse_rate_decimal(raw: Any, context: str) -> Decimal:
    """Parse a curve rate or tenor from str, int, or finite float (via ``Decimal(repr(x))``)."""
    if isinstance(raw, bool):
        raise CurveError(f"{context}: boolean is not a valid number", code="MARKET_INVALID_NUMBER")
    if isinstance(raw, float):
        if not math.isfinite(raw):
            raise CurveError(
                f"{context}: non-finite float {raw!r} is not allowed",
                code="MARKET_NON_FINITE_NUMBER",
            )
        return D(repr(raw))
    try:
        return D(raw)
    except NumericTypeError as exc:
        raise CurveError(f"{context}: {exc.message}", code="MARKET_INVALID_NUMBER") from exc


def _parse_money_decimal(raw: Any, context: str) -> Decimal:
    """Parse a money/price field strictly from str/int/Decimal (rejects JSON floats)."""
    try:
        return D(raw)
    except NumericTypeError as exc:
        raise CurveError(f"{context}: {exc.message}", code="MARKET_INVALID_NUMBER") from exc


def _parse_pillar_mapping(
    entry: Mapping[str, Any],
    context: str,
    valuation_date: date,
    day_count: DayCount,
) -> CurvePillar:
    """Validate and convert a single pillar dict into a :class:`CurvePillar`."""
    extra = set(entry.keys()) - _PILLAR_JSON_KEYS
    if extra:
        raise CurveError(
            f"{context}: unexpected pillar keys {sorted(extra)}",
            code="MARKET_INVALID_SCHEMA",
        )
    has_tenor = entry.get("tenor_years") not in (None, "")
    has_date = entry.get("date") not in (None, "")
    if has_tenor == has_date:
        raise CurveError(
            f"{context}: specify exactly one of 'tenor_years' or 'date'",
            code="MARKET_INVALID_SCHEMA",
        )
    if "zero_rate" not in entry or entry["zero_rate"] in (None, ""):
        raise CurveError(f"{context}: missing required 'zero_rate'", code="MARKET_INVALID_SCHEMA")

    zero_rate = _parse_rate_decimal(entry["zero_rate"], f"{context}.zero_rate")
    raw_label = entry.get("label")
    label = str(raw_label).strip() if raw_label not in (None, "") else None

    if has_date:
        p_date = _parse_iso_date(entry["date"], f"{context}.date")
        if p_date <= valuation_date:
            raise CurveError(
                f"{context}: pillar date {p_date.isoformat()} must be after "
                f"valuation_date {valuation_date.isoformat()}",
                code="CURVE_NON_POSITIVE_TIME",
            )
        from bondengine.dates.daycount import year_fraction

        tenor = year_fraction(day_count, valuation_date, p_date)
        return CurvePillar(tenor_years=tenor, zero_rate=zero_rate, pillar_date=p_date, label=label)

    tenor = _parse_rate_decimal(entry["tenor_years"], f"{context}.tenor_years")
    return CurvePillar(tenor_years=tenor, zero_rate=zero_rate, pillar_date=None, label=label)


def _load_curve_json(text: str, source_name: str) -> ZeroCurve:
    """Parse a JSON zero curve definition."""
    payload = _parse_json_strict(text, source_name)
    if not isinstance(payload, Mapping):
        raise CurveError(
            f"{source_name}: curve JSON root must be an object",
            code="MARKET_INVALID_SCHEMA",
        )
    extra = set(payload.keys()) - _CURVE_JSON_KEYS
    if extra:
        raise CurveError(
            f"{source_name}: unexpected keys {sorted(extra)}",
            code="MARKET_INVALID_SCHEMA",
        )
    val_date = _parse_iso_date(payload.get("valuation_date"), f"{source_name}.valuation_date")
    interp = CurveInterpMethod.parse(str(payload.get("interpolation", "LOG_LINEAR_DF")))
    dc = DayCount.parse(str(payload.get("day_count", "ACT_365F")))
    name = str(payload.get("name", Path(source_name).stem)).strip() or "ZERO_CURVE"

    raw_pillars = payload.get("pillars")
    if not isinstance(raw_pillars, list):
        raise CurveError(
            f"{source_name}: 'pillars' must be a JSON array",
            code="MARKET_INVALID_SCHEMA",
        )

    pillars: list[CurvePillar] = []
    for idx, item in enumerate(raw_pillars):
        if not isinstance(item, Mapping):
            raise CurveError(
                f"{source_name}.pillars[{idx}]: each pillar must be an object",
                code="MARKET_INVALID_SCHEMA",
            )
        pillars.append(_parse_pillar_mapping(item, f"{source_name}.pillars[{idx}]", val_date, dc))

    return ZeroCurve.from_pillars(
        pillars,
        valuation_date=val_date,
        interpolation=interp,
        day_count=dc,
        name=name,
    )


def _load_curve_csv(
    text: str,
    source_name: str,
    valuation_date: date | None,
    interpolation: CurveInterpMethod | str,
    day_count: DayCount | str,
) -> ZeroCurve:
    """Parse a CSV zero curve file with strict header and line-number validation."""
    if valuation_date is None:
        raise CurveError(
            f"{source_name}: CSV curve loading requires an explicit valuation_date",
            code="MARKET_MISSING_VALUATION_DATE",
        )
    dc_enum = DayCount.parse(day_count) if isinstance(day_count, str) else day_count
    reader = csv.DictReader(io.StringIO(text))
    if reader.fieldnames is None:
        raise CurveError(f"{source_name}: empty CSV file", code="MARKET_INVALID_CSV")
    headers = {h.strip() for h in reader.fieldnames if h is not None}
    if not headers.issubset(_CSV_CURVE_ALLOWED) or not (
        _CSV_CURVE_TENOR_HEADERS.issubset(headers) or _CSV_CURVE_DATE_HEADERS.issubset(headers)
    ):
        raise CurveError(
            f"{source_name} line 1: invalid CSV curve headers {sorted(headers)}; "
            "require ('tenor_years' or 'date') and 'zero_rate'",
            code="MARKET_INVALID_CSV_HEADER",
        )

    pillars: list[CurvePillar] = []
    for row_num, row in enumerate(reader, start=2):
        if None in row:
            raise CurveError(
                f"{source_name} line {row_num}: extra columns beyond header",
                code="MARKET_INVALID_CSV",
            )
        cleaned = {k.strip(): (v.strip() if isinstance(v, str) else v) for k, v in row.items()}
        if all(v in (None, "") for v in cleaned.values()):
            continue
        pillars.append(
            _parse_pillar_mapping(cleaned, f"{source_name} line {row_num}", valuation_date, dc_enum)
        )

    return ZeroCurve.from_pillars(
        pillars,
        valuation_date=valuation_date,
        interpolation=interpolation,
        day_count=dc_enum,
        name=Path(source_name).stem,
    )


def load_curve(
    path: str | Path,
    *,
    valuation_date: date | None = None,
    interpolation: CurveInterpMethod | str = CurveInterpMethod.LOG_LINEAR_DF,
    day_count: DayCount | str = DayCount.ACT_365F,
) -> ZeroCurve:
    """Load and validate a :class:`ZeroCurve` from a ``.json`` or ``.csv`` file."""
    file_path = Path(path)
    text = _read_text_utf8_bom(file_path)
    suffix = file_path.suffix.lower()
    if suffix == ".json":
        return _load_curve_json(text, str(file_path))
    if suffix == ".csv":
        return _load_curve_csv(text, str(file_path), valuation_date, interpolation, day_count)
    raise CurveError(
        f"Unsupported curve file extension {suffix!r} for {file_path}; use .json or .csv",
        code="MARKET_UNSUPPORTED_FORMAT",
    )


def _parse_quote_mapping(entry: Mapping[str, Any], context: str) -> MarketQuote:
    """Validate a single quote record (exactly one of clean_price, dirty_price, yield)."""
    extra = set(entry.keys()) - _QUOTE_JSON_KEYS
    if extra:
        raise CurveError(
            f"{context}: unexpected quote keys {sorted(extra)}",
            code="MARKET_INVALID_SCHEMA",
        )
    raw_id = entry.get("id")
    if not isinstance(raw_id, str) or not raw_id.strip():
        raise CurveError(f"{context}: missing non-empty 'id'", code="MARKET_INVALID_SCHEMA")
    settlement = _parse_iso_date(entry.get("settlement"), f"{context}.settlement")

    raw_clean = entry.get("clean_price")
    raw_dirty = entry.get("dirty_price")
    raw_yield = entry.get("yield")

    clean_val = (
        None
        if raw_clean in (None, "")
        else _parse_money_decimal(raw_clean, f"{context}.clean_price")
    )
    dirty_val = (
        None
        if raw_dirty in (None, "")
        else _parse_money_decimal(raw_dirty, f"{context}.dirty_price")
    )
    yield_val = (
        None if raw_yield in (None, "") else _parse_rate_decimal(raw_yield, f"{context}.yield")
    )

    count = sum(v is not None for v in (clean_val, dirty_val, yield_val))
    if count != 1:
        raise CurveError(
            f"{context}: specify exactly one of 'clean_price', 'dirty_price', or 'yield'",
            code="MARKET_INVALID_QUOTE",
        )
    return MarketQuote(
        instrument_id=raw_id.strip(),
        settlement=settlement,
        clean_price=clean_val,
        dirty_price=dirty_val,
        yield_=yield_val,
    )


def load_quotes(path: str | Path) -> tuple[MarketQuote, ...]:
    """Load and validate bond market quotes from a ``.json`` or ``.csv`` file."""
    file_path = Path(path)
    text = _read_text_utf8_bom(file_path)
    suffix = file_path.suffix.lower()

    if suffix == ".json":
        payload = _parse_json_strict(text, str(file_path))
        items = payload.get("quotes") if isinstance(payload, Mapping) else payload
        if not isinstance(items, list):
            raise CurveError(
                f"{file_path}: expected JSON array of quotes or object with 'quotes' array",
                code="MARKET_INVALID_SCHEMA",
            )
        quotes: list[MarketQuote] = []
        for idx, item in enumerate(items):
            if not isinstance(item, Mapping):
                raise CurveError(
                    f"{file_path}[{idx}]: quote entry must be an object",
                    code="MARKET_INVALID_SCHEMA",
                )
            quotes.append(_parse_quote_mapping(item, f"{file_path}[{idx}]"))
        return tuple(quotes)

    if suffix == ".csv":
        reader = csv.DictReader(io.StringIO(text))
        if reader.fieldnames is None:
            raise CurveError(f"{file_path}: empty CSV file", code="MARKET_INVALID_CSV")
        headers = {h.strip() for h in reader.fieldnames if h is not None}
        if not {"id", "settlement"}.issubset(headers) or not headers.issubset(_CSV_QUOTE_ALLOWED):
            raise CurveError(
                f"{file_path} line 1: invalid CSV quote headers {sorted(headers)}",
                code="MARKET_INVALID_CSV_HEADER",
            )
        quotes_csv: list[MarketQuote] = []
        for row_num, row in enumerate(reader, start=2):
            if None in row:
                raise CurveError(
                    f"{file_path} line {row_num}: extra columns beyond header",
                    code="MARKET_INVALID_CSV",
                )
            cleaned = {k.strip(): (v.strip() if isinstance(v, str) else v) for k, v in row.items()}
            if all(v in (None, "") for v in cleaned.values()):
                continue
            try:
                quotes_csv.append(_parse_quote_mapping(cleaned, f"{file_path} line {row_num}"))
            except InvalidOperation as exc:
                raise CurveError(
                    f"{file_path} line {row_num}: invalid decimal value: {exc}",
                    code="MARKET_INVALID_NUMBER",
                ) from exc
        return tuple(quotes_csv)

    raise CurveError(
        f"Unsupported quotes file extension {suffix!r} for {file_path}; use .json or .csv",
        code="MARKET_UNSUPPORTED_FORMAT",
    )
