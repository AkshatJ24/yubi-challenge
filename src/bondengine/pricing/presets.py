"""Market convention presets as pure data (overridable by explicit term-sheet fields).

Each preset provides default day-count, frequency, business-day convention, EOM,
stub, accrual-adjustment, record-date, and yield-compounding parameters for a
benchmark bond market. Explicit fields supplied by a caller always override preset
defaults.

Confidence flags (see ASSUMPTIONS for nuances):
- ``US_TREASURY``: ``confidence: high`` — ACT/ACT ICMA, semiannual, EOM=True,
  unadjusted accrual, FOLLOWING payment adjustment, PERIODIC compounding.
- ``US_CORP``: ``confidence: high`` — 30/360 US (30U/360), semiannual,
  MODIFIED_FOLLOWING, EOM=False, PERIODIC compounding.
- ``EUR_GOVT``: ``confidence: high`` — ACT/ACT ICMA, annual, EOM=True,
  FOLLOWING payment adjustment, unadjusted accrual, PERIODIC compounding.
- ``UK_GILT``: ``confidence: medium`` — ACT/ACT ICMA, semiannual, FOLLOWING,
  EOM=False, PERIODIC compounding (note: UK Gilts trade 7 business days
  ex-dividend; ``record_date_days`` is left at ``0`` here because the engine's
  record-date window uses calendar days and callers should opt in explicitly).
- ``IN_GSEC``: ``confidence: medium`` — 30E/360 (RBI/FIMMDA Eurobond 30/360
  basis), semiannual, MODIFIED_FOLLOWING, EOM=False, PERIODIC compounding
  (note: RBI uses FOLLOWING for coupons and PRECEDING for maturity; single-BDC
  term sheets approximate this with MODIFIED_FOLLOWING).
- ``IN_CORP_ACT365_ANNUAL``: ``confidence: high`` — ACT/365F, annual,
  MODIFIED_FOLLOWING, EOM=False, PERIODIC compounding.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

from bondengine.core.enums import BDC, DayCount, Stub, YieldConv
from bondengine.core.errors import InvalidTermSheet
from bondengine.core.models import TermSheet

PRESET_CONFIDENCE: Mapping[str, str] = MappingProxyType(
    {
        "US_TREASURY": "high",
        "US_CORP": "high",
        "EUR_GOVT": "high",
        "UK_GILT": "medium",
        "IN_GSEC": "medium",
        "IN_CORP_ACT365_ANNUAL": "high",
    }
)

PRESETS: Mapping[str, Mapping[str, Any]] = MappingProxyType(
    {
        "US_TREASURY": MappingProxyType(
            {
                "day_count": DayCount.ACT_ACT_ICMA.value,
                "frequency": 2,
                "bdc": BDC.FOLLOWING.value,
                "eom": True,
                "stub": Stub.SHORT_FRONT.value,
                "record_date_days": 0,
                "yield_convention": YieldConv.PERIODIC.value,
                "adjust_accrual": False,
            }
        ),
        "US_CORP": MappingProxyType(
            {
                "day_count": DayCount.THIRTY_360_US.value,
                "frequency": 2,
                "bdc": BDC.MODIFIED_FOLLOWING.value,
                "eom": False,
                "stub": Stub.SHORT_FRONT.value,
                "record_date_days": 0,
                "yield_convention": YieldConv.PERIODIC.value,
                "adjust_accrual": False,
            }
        ),
        "EUR_GOVT": MappingProxyType(
            {
                "day_count": DayCount.ACT_ACT_ICMA.value,
                "frequency": 1,
                "bdc": BDC.FOLLOWING.value,
                "eom": True,
                "stub": Stub.SHORT_FRONT.value,
                "record_date_days": 0,
                "yield_convention": YieldConv.PERIODIC.value,
                "adjust_accrual": False,
            }
        ),
        "UK_GILT": MappingProxyType(
            {
                "day_count": DayCount.ACT_ACT_ICMA.value,
                "frequency": 2,
                "bdc": BDC.FOLLOWING.value,
                "eom": False,
                "stub": Stub.SHORT_FRONT.value,
                "record_date_days": 0,
                "yield_convention": YieldConv.PERIODIC.value,
                "adjust_accrual": False,
            }
        ),
        "IN_GSEC": MappingProxyType(
            {
                "day_count": DayCount.THIRTY_E_360.value,
                "frequency": 2,
                "bdc": BDC.MODIFIED_FOLLOWING.value,
                "eom": False,
                "stub": Stub.SHORT_FRONT.value,
                "record_date_days": 0,
                "yield_convention": YieldConv.PERIODIC.value,
                "adjust_accrual": False,
            }
        ),
        "IN_CORP_ACT365_ANNUAL": MappingProxyType(
            {
                "day_count": DayCount.ACT_365F.value,
                "frequency": 1,
                "bdc": BDC.MODIFIED_FOLLOWING.value,
                "eom": False,
                "stub": Stub.SHORT_FRONT.value,
                "record_date_days": 0,
                "yield_convention": YieldConv.PERIODIC.value,
                "adjust_accrual": False,
            }
        ),
    }
)


def get_preset(name: str) -> dict[str, Any]:
    """Return a mutable copy of the named preset dictionary.

    Raises :class:`InvalidTermSheet` (code ``UNKNOWN_PRESET``) if ``name`` is unknown.
    """
    if not isinstance(name, str) or not name.strip():
        raise InvalidTermSheet("Preset name must be a non-empty string", code="UNKNOWN_PRESET")
    key = name.strip().upper()
    if key not in PRESETS:
        allowed = ", ".join(sorted(PRESETS.keys()))
        raise InvalidTermSheet(
            f"Unknown preset {name!r}; allowed presets: {allowed}",
            code="UNKNOWN_PRESET",
        )
    return dict(PRESETS[key])


def apply_preset(name: str, overrides: Mapping[str, Any]) -> TermSheet:
    """Merge ``overrides`` over preset ``name`` and validate into a :class:`TermSheet`."""
    merged = get_preset(name)
    merged.update(overrides)
    return TermSheet.from_dict(merged)
