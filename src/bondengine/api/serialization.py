"""Deterministic canonical JSON serialization and SHA-256 hashing (PLAN.md §6, §7, I-11).

Guarantees:
- Sorted keys, compact separators ``(",", ":")``, ``ensure_ascii=True``, ``allow_nan=False``.
- ``Decimal`` values quantized at the output boundary to fixed 10 decimal places via
  :func:`bondengine.core.decimal_ctx.quantize_output` (``ROUND_HALF_EVEN``), rendered in
  non-scientific fixed notation (``-0`` normalized to ``"0.0000000000"``).
- ``datetime.date`` rendered as ISO ``YYYY-MM-DD``; ``Enum`` by ``.value``; ``tuple`` as
  JSON arrays; ``set``/``frozenset`` as deterministically sorted JSON arrays; NumPy
  ``float64`` via ``repr(float(x))`` (rejecting NaN/Inf) and NumPy ints via ``int(x)``.
- Pydantic v2 models dumped with ``by_alias=True`` (D1).
- ``result_hash`` always excludes any top-level ``"result_hash"`` key before hashing so
  envelopes never attempt to hash themselves.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from collections.abc import Mapping
from datetime import date, datetime
from decimal import Decimal
from enum import Enum
from typing import Any

import numpy as np
from pydantic import BaseModel

from bondengine.core.decimal_ctx import quantize_output
from bondengine.core.errors import NumericTypeError

OUTPUT_DECIMAL_PLACES: int = 10


def _format_decimal_fixed(value: Decimal, places: int = OUTPUT_DECIMAL_PLACES) -> str:
    """Quantize a finite ``Decimal`` to ``places`` dp and format in fixed (non-scientific) form."""
    q = quantize_output(value, places=places)
    text = f"{q:f}"
    return text[1:] if text.startswith("-0.") and set(text[3:]) == {"0"} else text


def _format_float_checked(value: float) -> float:
    """Validate finiteness of a Python float before JSON emission."""
    if not math.isfinite(value):
        raise NumericTypeError(
            f"Non-finite float value {value!r} cannot be canonically serialized",
            code="NON_FINITE_FLOAT",
        )
    return 0.0 if value == 0.0 else value


def _format_numpy_float(value: np.floating[Any]) -> str:
    """Render a finite NumPy float deterministically via ``repr(float(x))``."""
    py_val = float(value)
    if not math.isfinite(py_val):
        raise NumericTypeError(
            f"Non-finite NumPy float {py_val!r} cannot be canonically serialized",
            code="NON_FINITE_FLOAT",
        )
    return repr(0.0 if py_val == 0.0 else py_val)


def to_jsonable(obj: Any, *, decimal_places: int = OUTPUT_DECIMAL_PLACES) -> Any:
    """Recursively convert domain models, dataclasses, Decimals, dates, and NumPy types."""
    if obj is None or isinstance(obj, bool | int | str):
        return obj
    if isinstance(obj, Decimal):
        return _format_decimal_fixed(obj, places=decimal_places)
    if isinstance(obj, float):
        return _format_float_checked(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return _format_numpy_float(obj)
    if isinstance(obj, np.ndarray):
        return [to_jsonable(item, decimal_places=decimal_places) for item in obj.tolist()]
    if isinstance(obj, Enum):
        return to_jsonable(obj.value, decimal_places=decimal_places)
    if isinstance(obj, datetime):
        return obj.isoformat()
    if isinstance(obj, date):
        return obj.isoformat()
    if isinstance(obj, BaseModel):
        dumped = obj.model_dump(mode="python", by_alias=True)
        return to_jsonable(dumped, decimal_places=decimal_places)
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {
            field.name: to_jsonable(getattr(obj, field.name), decimal_places=decimal_places)
            for field in dataclasses.fields(obj)
        }
    if isinstance(obj, Mapping):
        return {
            str(k): to_jsonable(v, decimal_places=decimal_places)
            for k, v in sorted(obj.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(obj, list | tuple):
        return [to_jsonable(item, decimal_places=decimal_places) for item in obj]
    if isinstance(obj, set | frozenset):
        converted = [to_jsonable(item, decimal_places=decimal_places) for item in obj]
        return sorted(converted, key=lambda item: json.dumps(item, sort_keys=True, ensure_ascii=True))
    raise NumericTypeError(
        f"Unsupported type for canonical serialization: {type(obj).__name__}",
        code="UNSERIALIZABLE_TYPE",
    )


def canonical_json(obj: Any, *, decimal_places: int = OUTPUT_DECIMAL_PLACES) -> str:
    """Serialize ``obj`` to deterministic, byte-identical canonical JSON text."""
    jsonable = to_jsonable(obj, decimal_places=decimal_places)
    return json.dumps(
        jsonable,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )


def result_hash(obj: Any, *, decimal_places: int = OUTPUT_DECIMAL_PLACES) -> str:
    """Compute SHA-256 hex digest of ``canonical_json(obj)`` excluding any ``result_hash`` key."""
    jsonable = to_jsonable(obj, decimal_places=decimal_places)
    if isinstance(jsonable, dict) and "result_hash" in jsonable:
        jsonable = {k: v for k, v in jsonable.items() if k != "result_hash"}
    payload = json.dumps(
        jsonable,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def attach_hash(
    payload: Mapping[str, Any] | BaseModel,
    *,
    decimal_places: int = OUTPUT_DECIMAL_PLACES,
) -> dict[str, Any]:
    """Convert ``payload`` to a JSONable dict and attach envelope-level ``result_hash``."""
    jsonable = to_jsonable(payload, decimal_places=decimal_places)
    if not isinstance(jsonable, dict):
        raise NumericTypeError(
            f"attach_hash requires a mapping or model payload, got {type(jsonable).__name__}",
            code="UNSERIALIZABLE_TYPE",
        )
    without_hash = {k: v for k, v in jsonable.items() if k != "result_hash"}
    digest = result_hash(without_hash, decimal_places=decimal_places)
    out = dict(without_hash)
    out["result_hash"] = digest
    return out
