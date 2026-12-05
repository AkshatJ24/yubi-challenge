"""Domain enumerations with strict case-insensitive parsing.

All enums inherit from ``(str, Enum)`` so their values serialize cleanly to
canonical JSON strings and reject unknown inputs with :class:`InvalidTermSheet`.
"""

from __future__ import annotations

from enum import Enum
from typing import Self

from bondengine.core.errors import InvalidTermSheet


class _ParseableStrEnum(str, Enum):
    """Mixin base for string enums supporting strict case-insensitive parsing."""

    @classmethod
    def parse(cls, value: str | Self) -> Self:
        """Parse an enum member or case-insensitive string value.

        Raises :class:`InvalidTermSheet` (code ``UNKNOWN_ENUM_VALUE``) on any
        unrecognized or non-string input.
        """
        if isinstance(value, cls):
            return value
        if not isinstance(value, str):
            raise InvalidTermSheet(
                f"Expected string for {cls.__name__}, got {type(value).__name__}",
                code="UNKNOWN_ENUM_VALUE",
            )
        normalized = value.strip().upper()
        for member in cls:
            if member.value == normalized or member.name == normalized:
                return member
        allowed = ", ".join(m.value for m in cls)
        raise InvalidTermSheet(
            f"Unknown {cls.__name__} value {value!r}; allowed: {allowed}",
            code="UNKNOWN_ENUM_VALUE",
        )


class DayCount(_ParseableStrEnum):
    """Day-count conventions (ISDA 2006 Definitions §4.16 and ICMA Rule 251)."""

    ACT_360 = "ACT_360"
    ACT_365F = "ACT_365F"
    ACT_ACT_ISDA = "ACT_ACT_ISDA"
    ACT_ACT_ICMA = "ACT_ACT_ICMA"
    THIRTY_360_US = "THIRTY_360_US"
    THIRTY_E_360 = "THIRTY_E_360"
    THIRTY_E_360_ISDA = "THIRTY_E_360_ISDA"


class BDC(_ParseableStrEnum):
    """Business-day adjustment conventions (ISDA 2006 Definitions §4.12)."""

    UNADJUSTED = "UNADJUSTED"
    FOLLOWING = "FOLLOWING"
    MODIFIED_FOLLOWING = "MODIFIED_FOLLOWING"
    PRECEDING = "PRECEDING"
    MODIFIED_PRECEDING = "MODIFIED_PRECEDING"


class Stub(_ParseableStrEnum):
    """Coupon schedule stub placement and length rules."""

    SHORT_FRONT = "SHORT_FRONT"
    LONG_FRONT = "LONG_FRONT"
    SHORT_BACK = "SHORT_BACK"
    LONG_BACK = "LONG_BACK"


class YieldConv(_ParseableStrEnum):
    """Yield compounding conventions for bond pricing and risk analytics."""

    PERIODIC = "PERIODIC"
    ANNUAL = "ANNUAL"
    CONTINUOUS = "CONTINUOUS"
    SIMPLE = "SIMPLE"
