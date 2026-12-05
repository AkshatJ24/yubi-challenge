"""Vectorized NumPy float64 batch pricing, yield solving, and risk engine (PLAN.md §1, §5.5-5.7).

Memory Layout & Algorithmic Complexity
======================================
A :class:`Bundle` stores ``B`` bonds padded to ``K = max_i(len(cfs_i))`` cash flows
in immutable C-contiguous NumPy arrays:

- ``cf``        : ``float64[B, K]`` — per-100-face cash-flow amounts (0.0 where masked out).
- ``tau``       : ``float64[B, K]`` — discounting exponents (coupon periods ``w + k - 1`` for
  ``PERIODIC``, years ``t_k`` for ``ANNUAL``/``CONTINUOUS``/``SIMPLE``, 0.0 where masked out).
- ``mask``      : ``bool[B, K]``    — ``True`` for active cash flows, ``False`` for padding.
- ``accrued``   : ``float64[B]``    — per-100-face accrued interest (negative if ex-coupon).
- ``freq``      : ``int32[B]``      — effective compounding frequency (``f`` or ``1``).
- ``mode``      : ``int8[B]``       — effective yield convention code
  (``0=PERIODIC, 1=ANNUAL, 2=CONTINUOUS, 3=SIMPLE``; note ``N=1 PERIODIC`` lowers to
  ``MODE_SIMPLE`` with ``tau = w/f`` while retaining ``orig_mode=MODE_PERIODIC``).
- ``orig_mode`` : ``int8[B]``       — original bond yield convention code for domain checks.
- ``orig_freq`` : ``int32[B]``      — original bond coupon frequency for ``y / f > -1`` checks.
- ``indices``   : ``int64[B]``      — deterministic original input row indices ``0..B-1``.

Footprint: ``B * (17 * K + 26)`` bytes (~68 MB for ``B = 100,000, K = 40``).
Chunked execution (default ``chunk_size = 65536``) bounds working temporaries to
``O(chunk_size * K)`` bytes.

Complexity:
- ``dirty_batch`` / ``price_batch`` / ``risk_batch``: ``O(B * K)`` FLOPs, single pass.
- ``yield_batch``: ``O(B * K)`` FLOPs per iteration; typically 5-8 iterations via quadratic
  Newton convergence and ``O(log(1 / tol))`` worst case with vectorized bisection fallback.

Numeric & Determinism Guarantees:
- Decimal -> float64 conversion uses Python's ``float(Decimal)``, which performs IEEE 754
  correctly rounded (round-half-to-even) conversion (<= 0.5 ULP relative error per entry).
- Per-bond sums use ``np.add.reduce(..., axis=1)`` along the fixed ``K`` axis so summation
  order per bond is invariant to ``chunk_size`` (chunked == unchunked bit-for-bit).
- All array math executes under ``np.errstate(all="raise")``; overflow/invalid/divzero
  never pass silently.
- ``yield_batch`` is the sole location where ``NaN`` outputs are permitted: failed rows
  return ``np.nan`` paired with a deterministic non-zero status code in ``status`` so
  callers / API handlers can map failures to typed :class:`YieldSolverError` objects.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from functools import _CacheInfo, lru_cache
from typing import Any

import numpy as np
from numpy.typing import NDArray

from bondengine.core.enums import YieldConv
from bondengine.core.errors import InvalidTermSheet, YieldSolverError
from bondengine.core.models import AmortizationStep, CouponStep, Period, TermSheet
from bondengine.dates.calendars import WEEKENDS_ONLY, Calendar
from bondengine.pricing.reference import extract_pricing_terms
from bondengine.schedule.generator import build_schedule

MODE_PERIODIC: int = 0
MODE_ANNUAL: int = 1
MODE_CONTINUOUS: int = 2
MODE_SIMPLE: int = 3

_YIELD_CONV_TO_CODE: dict[YieldConv, int] = {
    YieldConv.PERIODIC: MODE_PERIODIC,
    YieldConv.ANNUAL: MODE_ANNUAL,
    YieldConv.CONTINUOUS: MODE_CONTINUOUS,
    YieldConv.SIMPLE: MODE_SIMPLE,
}

STATUS_OK: int = 0
STATUS_NON_POSITIVE_PRICE: int = 1
STATUS_NO_BRACKET: int = 2
STATUS_MAX_ITER: int = 3
STATUS_NUMERIC_ERROR: int = 4

DEFAULT_CHUNK_SIZE: int = 65536
_SCHEDULE_CACHE_MAXSIZE: int = 16384
_ONE_BP: float = 1e-4
_Y_MAX: float = 100.0
_MAX_SAFE_EXP: float = 500.0
_TOL_PRICE: float = 1e-13
_TOL_STEP: float = 1e-14


@lru_cache(maxsize=_SCHEDULE_CACHE_MAXSIZE)
def _build_schedule_from_cache_key(
    cache_key: tuple[Any, ...],
    calendar: Calendar,
) -> tuple[Period, ...]:
    """Build a schedule deterministically from a ``TermSheet.cache_key()`` tuple."""
    amort = tuple(AmortizationStep(date=d, pct_of_original=p) for d, p in cache_key[13])
    csched = tuple(CouponStep(effective_from=d, rate=r) for d, r in cache_key[14])
    ts = TermSheet(
        isin_or_id="__CACHED__",
        face=cache_key[0],
        issue_date=cache_key[1],
        maturity_date=cache_key[2],
        coupon_rate=cache_key[3],
        frequency=cache_key[4],
        day_count=cache_key[5],
        bdc=cache_key[6],
        calendar=cache_key[7],
        eom=cache_key[8],
        stub=cache_key[9],
        first_coupon_date=cache_key[10],
        redemption=cache_key[11],
        adjust_accrual=cache_key[12],
        amortization=amort,
        coupon_schedule=csched,
    )
    return build_schedule(ts, calendar)


def cached_build_schedule(
    ts: TermSheet,
    calendar: Calendar = WEEKENDS_ONLY,
    *,
    use_cache: bool = True,
) -> tuple[Period, ...]:
    """Build a schedule with bounded deterministic LRU memoization on ``ts.cache_key()``."""
    if not use_cache:
        return build_schedule(ts, calendar)
    return _build_schedule_from_cache_key(ts.cache_key(), calendar)


def clear_schedule_cache() -> None:
    """Clear the bounded schedule LRU cache."""
    _build_schedule_from_cache_key.cache_clear()


def schedule_cache_info() -> _CacheInfo:
    """Return hits, misses, maxsize, and currsize of the schedule LRU cache."""
    return _build_schedule_from_cache_key.cache_info()


def _freeze_array(arr: NDArray[Any]) -> NDArray[Any]:
    """Ensure C-contiguous read-only array for safe concurrent reads."""
    out = np.ascontiguousarray(arr)
    out.setflags(write=False)
    return out


@dataclass(frozen=True)
class Bundle:
    """Immutable, padded columnar representation of a bond batch for NumPy valuation."""

    cf: NDArray[np.float64]
    tau: NDArray[np.float64]
    mask: NDArray[np.bool_]
    accrued: NDArray[np.float64]
    freq: NDArray[np.int32]
    mode: NDArray[np.int8]
    orig_mode: NDArray[np.int8]
    orig_freq: NDArray[np.int32]
    indices: NDArray[np.int64]

    def __post_init__(self) -> None:
        if self.cf.ndim != 2 or self.tau.ndim != 2 or self.mask.ndim != 2:
            raise InvalidTermSheet(
                "Bundle 2D arrays (cf, tau, mask) must have shape (B, K)",
                code="INVALID_BUNDLE",
            )
        b_size, k_max = self.cf.shape
        if self.tau.shape != (b_size, k_max) or self.mask.shape != (b_size, k_max):
            raise InvalidTermSheet(
                "Bundle 2D arrays must share identical (B, K) shapes",
                code="INVALID_BUNDLE",
            )
        for name, arr, expected_dtype in (
            ("cf", self.cf, np.float64),
            ("tau", self.tau, np.float64),
            ("mask", self.mask, np.bool_),
            ("accrued", self.accrued, np.float64),
            ("freq", self.freq, np.int32),
            ("mode", self.mode, np.int8),
            ("orig_mode", self.orig_mode, np.int8),
            ("orig_freq", self.orig_freq, np.int32),
            ("indices", self.indices, np.int64),
        ):
            if arr.dtype != expected_dtype:
                raise InvalidTermSheet(
                    f"Bundle.{name} must have dtype {expected_dtype}, got {arr.dtype}",
                    code="INVALID_BUNDLE",
                )
        for name, arr_1d in (
            ("accrued", self.accrued),
            ("freq", self.freq),
            ("mode", self.mode),
            ("orig_mode", self.orig_mode),
            ("orig_freq", self.orig_freq),
            ("indices", self.indices),
        ):
            if arr_1d.shape != (b_size,):
                raise InvalidTermSheet(
                    f"Bundle.{name} must have shape ({b_size},), got {arr_1d.shape}",
                    code="INVALID_BUNDLE",
                )
        if b_size > 0:
            if not (
                bool(np.all(np.isfinite(self.cf)))
                and bool(np.all(np.isfinite(self.tau)))
                and bool(np.all(np.isfinite(self.accrued)))
            ):
                raise InvalidTermSheet(
                    "Bundle numeric arrays must contain only finite values",
                    code="INVALID_BUNDLE",
                )
        object.__setattr__(self, "cf", _freeze_array(self.cf))
        object.__setattr__(self, "tau", _freeze_array(self.tau))
        object.__setattr__(self, "mask", _freeze_array(self.mask))
        object.__setattr__(self, "accrued", _freeze_array(self.accrued))
        object.__setattr__(self, "freq", _freeze_array(self.freq))
        object.__setattr__(self, "mode", _freeze_array(self.mode))
        object.__setattr__(self, "orig_mode", _freeze_array(self.orig_mode))
        object.__setattr__(self, "orig_freq", _freeze_array(self.orig_freq))
        object.__setattr__(self, "indices", _freeze_array(self.indices))

    @property
    def batch_size(self) -> int:
        """Number of bonds ``B`` in this bundle."""
        return int(self.cf.shape[0])

    @property
    def k_max(self) -> int:
        """Padded cash-flow column width ``K``."""
        return int(self.cf.shape[1])

    def slice_rows(self, start: int, stop: int) -> Bundle:
        """Return a zero-copy read-only row slice ``[start:stop]``."""
        return Bundle(
            cf=self.cf[start:stop],
            tau=self.tau[start:stop],
            mask=self.mask[start:stop],
            accrued=self.accrued[start:stop],
            freq=self.freq[start:stop],
            mode=self.mode[start:stop],
            orig_mode=self.orig_mode[start:stop],
            orig_freq=self.orig_freq[start:stop],
            indices=self.indices[start:stop],
        )


@dataclass(frozen=True)
class BatchPriceResult:
    """Vectorized clean, dirty, and accrued prices per 100 face."""

    clean: NDArray[np.float64]
    dirty: NDArray[np.float64]
    accrued: NDArray[np.float64]


@dataclass(frozen=True)
class BatchYieldResult:
    """Vectorized yield solver outputs with per-row iteration counts and status codes."""

    yields: NDArray[np.float64]
    iterations: NDArray[np.int32]
    status: NDArray[np.int8]


@dataclass(frozen=True)
class BatchRiskResult:
    """Vectorized analytic duration, convexity, DV01, and price-yield elasticity."""

    macaulay: NDArray[np.float64]
    modified: NDArray[np.float64]
    convexity: NDArray[np.float64]
    dv01: NDArray[np.float64]
    price_yield_elasticity: NDArray[np.float64]


def _empty_bundle() -> Bundle:
    return Bundle(
        cf=np.empty((0, 0), dtype=np.float64),
        tau=np.empty((0, 0), dtype=np.float64),
        mask=np.empty((0, 0), dtype=np.bool_),
        accrued=np.empty((0,), dtype=np.float64),
        freq=np.empty((0,), dtype=np.int32),
        mode=np.empty((0,), dtype=np.int8),
        orig_mode=np.empty((0,), dtype=np.int8),
        orig_freq=np.empty((0,), dtype=np.int32),
        indices=np.empty((0,), dtype=np.int64),
    )


def build_bundle(
    term_sheets: Sequence[TermSheet],
    settlements: date | Sequence[date],
    calendars: Calendar | Sequence[Calendar] | None = None,
    *,
    use_cache: bool = True,
) -> Bundle:
    """Build a padded columnar :class:`Bundle` from term sheets, settlements, and calendars.

    Preserves exact input order in ``Bundle.indices``. Converts Decimal cash flows,
    exponents, and accrued interest to ``float64`` via correctly rounded ``float(Decimal)``.
    """
    b_size = len(term_sheets)
    if b_size == 0:
        return _empty_bundle()

    if isinstance(settlements, date):
        settle_list: Sequence[date] = [settlements] * b_size
    else:
        if len(settlements) != b_size:
            raise InvalidTermSheet(
                f"settlements length ({len(settlements)}) != term_sheets length ({b_size})",
                code="INVALID_BUNDLE",
            )
        settle_list = settlements

    if calendars is None:
        cal_list: Sequence[Calendar] = [WEEKENDS_ONLY] * b_size
    elif isinstance(calendars, Calendar):
        cal_list = [calendars] * b_size
    else:
        if len(calendars) != b_size:
            raise InvalidTermSheet(
                f"calendars length ({len(calendars)}) != term_sheets length ({b_size})",
                code="INVALID_BUNDLE",
            )
        cal_list = calendars

    terms_list = []
    k_max = 0
    for ts, settle, cal in zip(term_sheets, settle_list, cal_list, strict=True):
        sched = cached_build_schedule(ts, cal, use_cache=use_cache)
        terms = extract_pricing_terms(ts, sched, settle)
        terms_list.append(terms)
        if len(terms.cfs_per_100) > k_max:
            k_max = len(terms.cfs_per_100)

    cf = np.zeros((b_size, k_max), dtype=np.float64)
    tau = np.zeros((b_size, k_max), dtype=np.float64)
    mask = np.zeros((b_size, k_max), dtype=np.bool_)
    accrued = np.empty(b_size, dtype=np.float64)
    freq = np.empty(b_size, dtype=np.int32)
    mode = np.empty(b_size, dtype=np.int8)
    orig_mode = np.empty(b_size, dtype=np.int8)
    orig_freq = np.empty(b_size, dtype=np.int32)

    for row, terms in enumerate(terms_list):
        n_cf = len(terms.cfs_per_100)
        for col in range(n_cf):
            cf[row, col] = float(terms.cfs_per_100[col])
            tau[row, col] = float(terms.taus[col])
            mask[row, col] = True
        accrued[row] = float(terms.accrued)
        freq[row] = terms.effective_freq
        mode[row] = _YIELD_CONV_TO_CODE[terms.effective_mode]
        orig_mode[row] = _YIELD_CONV_TO_CODE[terms.original_mode]
        orig_freq[row] = terms.original_freq

    return Bundle(
        cf=cf,
        tau=tau,
        mask=mask,
        accrued=accrued,
        freq=freq,
        mode=mode,
        orig_mode=orig_mode,
        orig_freq=orig_freq,
        indices=np.arange(b_size, dtype=np.int64),
    )


def _validate_chunk_size(chunk_size: int) -> int:
    if isinstance(chunk_size, bool) or chunk_size <= 0:
        raise InvalidTermSheet(
            f"chunk_size must be a positive integer, got {chunk_size!r}",
            code="INVALID_CHUNK_SIZE",
        )
    return chunk_size


def _coerce_1d_float64(values: NDArray[Any] | Sequence[float] | Sequence[Decimal], b_size: int, name: str) -> NDArray[np.float64]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.shape != (b_size,):
        raise InvalidTermSheet(
            f"{name} must have shape ({b_size},), got {arr.shape}",
            code="INVALID_BATCH_INPUT",
        )
    return np.ascontiguousarray(arr)


def _check_yield_domain_strict(
    y: NDArray[np.float64],
    tau: NDArray[np.float64],
    mode: NDArray[np.int8],
    freq: NDArray[np.int32],
    orig_mode: NDArray[np.int8],
    orig_freq: NDArray[np.int32],
) -> None:
    """Validate yield finiteness and mathematical domain bounds before array evaluation."""
    if not bool(np.all(np.isfinite(y))):
        raise YieldSolverError(
            "Batch yield array contains NaN or infinite values",
            code="INVALID_YIELD",
        )
    orig_per = (orig_mode == MODE_PERIODIC) & (orig_freq > 0)
    if bool(np.any(orig_per)):
        if bool(np.any(1.0 + y[orig_per] / orig_freq[orig_per] <= 0.0)):
            raise YieldSolverError(
                "One or more yields violate PERIODIC domain y / f > -1",
                code="INVALID_YIELD",
            )
    is_ann = mode == MODE_ANNUAL
    if bool(np.any(is_ann)) and bool(np.any(1.0 + y[is_ann] <= 0.0)):
        raise YieldSolverError(
            "One or more yields violate ANNUAL domain y > -1",
            code="INVALID_YIELD",
        )
    is_simp = mode == MODE_SIMPLE
    if bool(np.any(is_simp)):
        if bool(np.any(1.0 + y[is_simp, None] * tau[is_simp] <= 0.0)):
            raise YieldSolverError(
                "One or more yields violate SIMPLE domain 1 + y * t > 0",
                code="INVALID_YIELD",
            )
    is_per = mode == MODE_PERIODIC
    if bool(np.any(is_per)) and bool(np.any(1.0 + y[is_per] / freq[is_per] <= 0.0)):
        raise YieldSolverError(
            "One or more yields violate PERIODIC domain y / f > -1",
            code="INVALID_YIELD",
        )


def _eval_chunk_price_and_derivs(
    cf: NDArray[np.float64],
    tau: NDArray[np.float64],
    mask: NDArray[np.bool_],
    freq: NDArray[np.int32],
    mode: NDArray[np.int8],
    y: NDArray[np.float64],
    *,
    need_second_deriv: bool = False,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """Evaluate ``(dirty, mac_num, dP_dy, d2P_dy2)`` for one chunk under ``np.errstate(all='raise')``."""
    m = cf.shape[0]
    dirty = np.empty(m, dtype=np.float64)
    mac_num = np.empty(m, dtype=np.float64)
    dp_dy = np.empty(m, dtype=np.float64)
    d2p_dy2 = np.zeros(m, dtype=np.float64)

    with np.errstate(all="raise"):
        per_idx = np.flatnonzero(mode == MODE_PERIODIC)
        if per_idx.size > 0:
            y_s = y[per_idx]
            f_s = freq[per_idx].astype(np.float64)
            tau_s = tau[per_idx]
            cf_s = cf[per_idx]
            rate = y_s / f_s
            one_plus = 1.0 + rate
            df = np.where(mask[per_idx], np.exp(-tau_s * np.log1p(rate)[:, None]), 0.0)
            pv = cf_s * df
            p_val = np.add.reduce(pv, axis=1)
            t_yrs = tau_s / f_s[:, None]
            m_num = np.add.reduce(t_yrs * pv, axis=1)
            dirty[per_idx] = p_val
            mac_num[per_idx] = m_num
            dp_dy[per_idx] = -m_num / one_plus
            if need_second_deriv:
                c_num = np.add.reduce(pv * tau_s * (tau_s + 1.0), axis=1)
                d2p_dy2[per_idx] = c_num / (one_plus * one_plus * f_s * f_s)

        ann_idx = np.flatnonzero(mode == MODE_ANNUAL)
        if ann_idx.size > 0:
            y_s = y[ann_idx]
            tau_s = tau[ann_idx]
            cf_s = cf[ann_idx]
            one_plus = 1.0 + y_s
            df = np.where(mask[ann_idx], np.exp(-tau_s * np.log1p(y_s)[:, None]), 0.0)
            pv = cf_s * df
            p_val = np.add.reduce(pv, axis=1)
            m_num = np.add.reduce(tau_s * pv, axis=1)
            dirty[ann_idx] = p_val
            mac_num[ann_idx] = m_num
            dp_dy[ann_idx] = -m_num / one_plus
            if need_second_deriv:
                c_num = np.add.reduce(pv * tau_s * (tau_s + 1.0), axis=1)
                d2p_dy2[ann_idx] = c_num / (one_plus * one_plus)

        cont_idx = np.flatnonzero(mode == MODE_CONTINUOUS)
        if cont_idx.size > 0:
            y_s = y[cont_idx]
            tau_s = tau[cont_idx]
            cf_s = cf[cont_idx]
            df = np.where(mask[cont_idx], np.exp(-y_s[:, None] * tau_s), 0.0)
            pv = cf_s * df
            p_val = np.add.reduce(pv, axis=1)
            m_num = np.add.reduce(tau_s * pv, axis=1)
            dirty[cont_idx] = p_val
            mac_num[cont_idx] = m_num
            dp_dy[cont_idx] = -m_num
            if need_second_deriv:
                d2p_dy2[cont_idx] = np.add.reduce(pv * tau_s * tau_s, axis=1)

        simp_idx = np.flatnonzero(mode == MODE_SIMPLE)
        if simp_idx.size > 0:
            y_s = y[simp_idx]
            tau_s = tau[simp_idx]
            cf_s = cf[simp_idx]
            denom = np.where(mask[simp_idx], 1.0 + y_s[:, None] * tau_s, 1.0)
            df = np.where(mask[simp_idx], 1.0 / denom, 0.0)
            pv = cf_s * df
            p_val = np.add.reduce(pv, axis=1)
            m_num = np.add.reduce(tau_s * pv, axis=1)
            dirty[simp_idx] = p_val
            mac_num[simp_idx] = m_num
            dp_dy[simp_idx] = -np.add.reduce(pv * tau_s * df, axis=1)
            if need_second_deriv:
                d2p_dy2[simp_idx] = 2.0 * np.add.reduce(pv * tau_s * tau_s * df * df, axis=1)

    return dirty, mac_num, dp_dy, d2p_dy2


def dirty_batch(
    bundle: Bundle,
    yields: NDArray[Any] | Sequence[float] | Sequence[Decimal],
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> NDArray[np.float64]:
    """Compute vectorized dirty prices per 100 face for all bonds in ``bundle``."""
    c_size = _validate_chunk_size(chunk_size)
    b_size = bundle.batch_size
    y_arr = _coerce_1d_float64(yields, b_size, "yields")
    if b_size == 0:
        return np.empty(0, dtype=np.float64)

    out = np.empty(b_size, dtype=np.float64)
    for start in range(0, b_size, c_size):
        stop = min(start + c_size, b_size)
        y_c = y_arr[start:stop]
        _check_yield_domain_strict(
            y_c,
            bundle.tau[start:stop],
            bundle.mode[start:stop],
            bundle.freq[start:stop],
            bundle.orig_mode[start:stop],
            bundle.orig_freq[start:stop],
        )
        try:
            dirty_c, _, _, _ = _eval_chunk_price_and_derivs(
                bundle.cf[start:stop],
                bundle.tau[start:stop],
                bundle.mask[start:stop],
                bundle.freq[start:stop],
                bundle.mode[start:stop],
                y_c,
                need_second_deriv=False,
            )
        except FloatingPointError as exc:
            raise YieldSolverError(
                f"Numeric overflow/underflow in dirty_batch chunk [{start}:{stop}]: {exc}",
                code="BATCH_NUMERIC_ERROR",
            ) from exc
        out[start:stop] = dirty_c
    return out


def price_batch(
    bundle: Bundle,
    yields: NDArray[Any] | Sequence[float] | Sequence[Decimal],
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> BatchPriceResult:
    """Compute vectorized clean, dirty, and accrued prices per 100 face."""
    dirty = dirty_batch(bundle, yields, chunk_size=chunk_size)
    accrued = bundle.accrued.copy()
    with np.errstate(all="raise"):
        clean = dirty - accrued
    return BatchPriceResult(clean=clean, dirty=dirty, accrued=accrued)


def risk_batch(
    bundle: Bundle,
    yields: NDArray[Any] | Sequence[float] | Sequence[Decimal],
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> BatchRiskResult:
    """Compute vectorized Macaulay, modified duration, convexity, DV01, and yield elasticity."""
    c_size = _validate_chunk_size(chunk_size)
    b_size = bundle.batch_size
    y_arr = _coerce_1d_float64(yields, b_size, "yields")
    if b_size == 0:
        empty = np.empty(0, dtype=np.float64)
        return BatchRiskResult(
            macaulay=empty.copy(),
            modified=empty.copy(),
            convexity=empty.copy(),
            dv01=empty.copy(),
            price_yield_elasticity=empty.copy(),
        )

    macaulay = np.empty(b_size, dtype=np.float64)
    modified = np.empty(b_size, dtype=np.float64)
    convexity = np.empty(b_size, dtype=np.float64)
    dv01 = np.empty(b_size, dtype=np.float64)
    elasticity = np.empty(b_size, dtype=np.float64)

    for start in range(0, b_size, c_size):
        stop = min(start + c_size, b_size)
        y_c = y_arr[start:stop]
        _check_yield_domain_strict(
            y_c,
            bundle.tau[start:stop],
            bundle.mode[start:stop],
            bundle.freq[start:stop],
            bundle.orig_mode[start:stop],
            bundle.orig_freq[start:stop],
        )
        try:
            dirty_c, mac_c, dp_c, d2p_c = _eval_chunk_price_and_derivs(
                bundle.cf[start:stop],
                bundle.tau[start:stop],
                bundle.mask[start:stop],
                bundle.freq[start:stop],
                bundle.mode[start:stop],
                y_c,
                need_second_deriv=True,
            )
            if bool(np.any(dirty_c <= 0.0)):
                raise YieldSolverError(
                    "Non-positive dirty price encountered in risk_batch",
                    code="YIELD_SOLVER_NON_POSITIVE_PRICE",
                )
            with np.errstate(all="raise"):
                mac = mac_c / dirty_c
                mod = -dp_c / dirty_c
                conv = d2p_c / dirty_c
                dv = mod * dirty_c * _ONE_BP
                elas = -mod * y_c
        except FloatingPointError as exc:
            raise YieldSolverError(
                f"Numeric overflow/underflow in risk_batch chunk [{start}:{stop}]: {exc}",
                code="BATCH_NUMERIC_ERROR",
            ) from exc

        macaulay[start:stop] = mac
        modified[start:stop] = mod
        convexity[start:stop] = conv
        dv01[start:stop] = dv
        elasticity[start:stop] = elas

    return BatchRiskResult(
        macaulay=macaulay,
        modified=modified,
        convexity=convexity,
        dv01=dv01,
        price_yield_elasticity=elasticity,
    )


def _compute_safe_yield_bounds(
    max_tau: NDArray[np.float64],
    freq: NDArray[np.int32],
    mode: NDArray[np.int8],
    orig_mode: NDArray[np.int8],
    orig_freq: NDArray[np.int32],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute per-row finite float64-safe ``(y_floor, y_cap)`` bounds avoiding exp overflow."""
    m = max_tau.shape[0]
    safe_tau = np.maximum(max_tau, 1e-12)
    f_flt = freq.astype(np.float64)
    of_flt = np.maximum(orig_freq, 1).astype(np.float64)

    y_cap = np.full(m, _Y_MAX, dtype=np.float64)
    y_floor = np.full(m, -_Y_MAX, dtype=np.float64)

    with np.errstate(all="raise"):
        ratio = np.minimum(_MAX_SAFE_EXP / safe_tau, 500.0)

        per = mode == MODE_PERIODIC
        if bool(np.any(per)):
            y_cap[per] = np.minimum(_Y_MAX, f_flt[per] * np.expm1(np.minimum(ratio[per], 20.0)))
            y_floor[per] = f_flt[per] * np.expm1(-ratio[per])

        ann = mode == MODE_ANNUAL
        if bool(np.any(ann)):
            y_cap[ann] = np.minimum(_Y_MAX, np.expm1(np.minimum(ratio[ann], 20.0)))
            y_floor[ann] = np.expm1(-ratio[ann])

        cont = mode == MODE_CONTINUOUS
        if bool(np.any(cont)):
            bound = np.minimum(_Y_MAX, ratio[cont])
            y_cap[cont] = bound
            y_floor[cont] = -bound

        simp = mode == MODE_SIMPLE
        if bool(np.any(simp)):
            y_cap[simp] = _Y_MAX
            simp_floor = -(1.0 - 1e-12) / safe_tau[simp]
            orig_per_s = orig_mode[simp] == MODE_PERIODIC
            per_floor = -of_flt[simp] * (1.0 - 1e-12)
            y_floor[simp] = np.where(orig_per_s, np.maximum(simp_floor, per_floor), simp_floor)

    return y_floor, y_cap


def _bracket_chunk_yields(
    cf: NDArray[np.float64],
    tau: NDArray[np.float64],
    mask: NDArray[np.bool_],
    freq: NDArray[np.int32],
    mode: NDArray[np.int8],
    target: NDArray[np.float64],
    p0: NDArray[np.float64],
    y_floor: NDArray[np.float64],
    y_cap: NDArray[np.float64],
    active: NDArray[np.bool_],
    status: NDArray[np.int8],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Vectorized geometric bracketing for active rows in a chunk."""
    m = target.shape[0]
    y_lo = np.zeros(m, dtype=np.float64)
    y_hi = np.zeros(m, dtype=np.float64)

    pos_need = active & (p0 > target)
    y_hi[pos_need] = np.minimum(0.1, y_cap[pos_need])
    for _ in range(16):
        idx = np.flatnonzero(pos_need)
        if idx.size == 0:
            break
        p_hi, _, _, _ = _eval_chunk_price_and_derivs(
            cf[idx], tau[idx], mask[idx], freq[idx], mode[idx], y_hi[idx]
        )
        done = p_hi <= target[idx]
        hit_cap = (~done) & (y_hi[idx] >= y_cap[idx])
        cont = (~done) & (~hit_cap)

        pos_need[idx[done]] = False
        if bool(np.any(hit_cap)):
            fail_idx = idx[hit_cap]
            status[fail_idx] = STATUS_NO_BRACKET
            active[fail_idx] = False
            pos_need[fail_idx] = False
        if bool(np.any(cont)):
            c_idx = idx[cont]
            y_lo[c_idx] = y_hi[c_idx]
            y_hi[c_idx] = np.minimum(y_hi[c_idx] * 2.0, y_cap[c_idx])

    neg_need = active & (p0 < target)
    y_lo[neg_need] = np.maximum(-0.1, y_floor[neg_need])
    for _ in range(45):
        idx = np.flatnonzero(neg_need)
        if idx.size == 0:
            break
        p_lo, _, _, _ = _eval_chunk_price_and_derivs(
            cf[idx], tau[idx], mask[idx], freq[idx], mode[idx], y_lo[idx]
        )
        done = p_lo >= target[idx]
        hit_flr = (~done) & (y_lo[idx] <= y_floor[idx] + 1e-15 * np.maximum(1.0, np.abs(y_floor[idx])))
        cont = (~done) & (~hit_flr)

        neg_need[idx[done]] = False
        if bool(np.any(hit_flr)):
            fail_idx = idx[hit_flr]
            status[fail_idx] = STATUS_NO_BRACKET
            active[fail_idx] = False
            neg_need[fail_idx] = False
        if bool(np.any(cont)):
            c_idx = idx[cont]
            y_hi[c_idx] = y_lo[c_idx]
            step_mid = 0.5 * (y_lo[c_idx] + y_floor[c_idx])
            step_dbl = np.maximum(y_lo[c_idx] * 2.0, y_floor[c_idx])
            y_lo[c_idx] = np.where(step_dbl > y_floor[c_idx], step_dbl, step_mid)

    still_unbracketed = pos_need | neg_need
    if bool(np.any(still_unbracketed)):
        status[still_unbracketed] = STATUS_NO_BRACKET
        active[still_unbracketed] = False

    return y_lo, y_hi


def _solve_yield_chunk(
    cf: NDArray[np.float64],
    tau: NDArray[np.float64],
    mask: NDArray[np.bool_],
    freq: NDArray[np.int32],
    mode: NDArray[np.int8],
    orig_mode: NDArray[np.int8],
    orig_freq: NDArray[np.int32],
    target: NDArray[np.float64],
    max_iter: int,
) -> tuple[NDArray[np.float64], NDArray[np.int32], NDArray[np.int8]]:
    """Vectorized safeguarded Newton-bisection yield solver on one chunk."""
    m = target.shape[0]
    y_out = np.full(m, np.nan, dtype=np.float64)
    iters = np.zeros(m, dtype=np.int32)
    status = np.full(m, STATUS_OK, dtype=np.int8)

    bad_target = (~np.isfinite(target)) | (target <= 0.0)
    status[bad_target] = STATUS_NON_POSITIVE_PRICE

    max_tau = np.max(tau, axis=1) if tau.shape[1] > 0 else np.zeros(m, dtype=np.float64)
    p0 = np.add.reduce(cf, axis=1) if cf.shape[1] > 0 else np.zeros(m, dtype=np.float64)
    degenerate = (~bad_target) & ((max_tau <= 0.0) | (p0 <= 0.0))
    status[degenerate] = STATUS_NO_BRACKET

    active = (~bad_target) & (~degenerate)
    at_zero = active & (np.abs(p0 - target) <= _TOL_PRICE * np.maximum(1.0, target))
    if bool(np.any(at_zero)):
        y_out[at_zero] = 0.0
        iters[at_zero] = 1
        active[at_zero] = False

    if not bool(np.any(active)):
        return y_out, iters, status

    y_floor, y_cap = _compute_safe_yield_bounds(max_tau, freq, mode, orig_mode, orig_freq)
    y_lo, y_hi = _bracket_chunk_yields(
        cf, tau, mask, freq, mode, target, p0, y_floor, y_cap, active, status
    )

    y_cur = 0.5 * (y_lo + y_hi)
    prev_width = y_hi - y_lo
    stagnant = np.zeros(m, dtype=np.int32)

    for it in range(1, max_iter + 1):
        idx = np.flatnonzero(active)
        if idx.size == 0:
            break
        try:
            p_val, _, dp_dy, _ = _eval_chunk_price_and_derivs(
                cf[idx], tau[idx], mask[idx], freq[idx], mode[idx], y_cur[idx]
            )
            with np.errstate(all="raise"):
                diff = p_val - target[idx]
                abs_diff = np.abs(diff)
                abs_dp = np.abs(dp_dy)
                safe_dp = np.where(abs_dp > 0.0, dp_dy, -1.0)
                newton_step = np.where(abs_dp > 0.0, diff / safe_dp, np.inf)

                y_lo_s = np.where(diff > 0.0, y_cur[idx], y_lo[idx])
                y_hi_s = np.where(diff > 0.0, y_hi[idx], y_cur[idx])
                width = y_hi_s - y_lo_s
                y_scale = np.maximum(1.0, np.abs(y_cur[idx]))

                price_ok = (abs_diff <= _TOL_PRICE * np.maximum(1.0, target[idx])) & (
                    np.abs(newton_step) <= _TOL_STEP * y_scale
                )
                bracket_ok = width <= _TOL_STEP * y_scale
                converged = price_ok | bracket_ok
        except FloatingPointError:
            status[idx] = STATUS_NUMERIC_ERROR
            active[idx] = False
            break

        y_lo[idx] = y_lo_s
        y_hi[idx] = y_hi_s

        if bool(np.any(converged)):
            c_idx = idx[converged]
            y_fin = np.where(
                price_ok[converged],
                y_cur[c_idx],
                0.5 * (y_lo_s[converged] + y_hi_s[converged]),
            )
            y_out[c_idx] = np.where(y_fin == 0.0, 0.0, y_fin)
            iters[c_idx] = it
            active[c_idx] = False

        rem = ~converged
        if bool(np.any(rem)):
            r_idx = idx[rem]
            w_r = width[rem]
            stag_r = np.where(w_r > 0.75 * prev_width[r_idx], stagnant[r_idx] + 1, 0)
            prev_width[r_idx] = w_r

            mid_r = 0.5 * (y_lo_s[rem] + y_hi_s[rem])
            cand_r = y_cur[r_idx] - newton_step[rem]
            use_newton = (
                (stag_r < 2)
                & (abs_dp[rem] > 0.0)
                & (cand_r > y_lo_s[rem])
                & (cand_r < y_hi_s[rem])
            )
            y_cur[r_idx] = np.where(use_newton, cand_r, mid_r)
            stagnant[r_idx] = np.where(use_newton, stag_r, 0)

    if bool(np.any(active)):
        status[active] = STATUS_MAX_ITER
        iters[active] = max_iter

    return y_out, iters, status


def yield_batch(
    bundle: Bundle,
    dirty_target: NDArray[Any] | Sequence[float] | Sequence[Decimal],
    *,
    max_iter: int = 100,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> BatchYieldResult:
    """Solve yields for all bonds in ``bundle`` using vectorized safeguarded Newton-bisection.

    Rows that fail validation, bracketing, or convergence return ``NaN`` paired with a
    non-zero status code in ``BatchYieldResult.status`` (never silently returning NaN
    without status).
    """
    c_size = _validate_chunk_size(chunk_size)
    if isinstance(max_iter, bool) or max_iter <= 0:
        raise InvalidTermSheet(
            f"max_iter must be a positive integer, got {max_iter!r}",
            code="INVALID_MAX_ITER",
        )
    b_size = bundle.batch_size
    target_arr = _coerce_1d_float64(dirty_target, b_size, "dirty_target")
    if b_size == 0:
        return BatchYieldResult(
            yields=np.empty(0, dtype=np.float64),
            iterations=np.empty(0, dtype=np.int32),
            status=np.empty(0, dtype=np.int8),
        )

    yields = np.empty(b_size, dtype=np.float64)
    iterations = np.empty(b_size, dtype=np.int32)
    status = np.empty(b_size, dtype=np.int8)

    for start in range(0, b_size, c_size):
        stop = min(start + c_size, b_size)
        y_c, it_c, st_c = _solve_yield_chunk(
            bundle.cf[start:stop],
            bundle.tau[start:stop],
            bundle.mask[start:stop],
            bundle.freq[start:stop],
            bundle.mode[start:stop],
            bundle.orig_mode[start:stop],
            bundle.orig_freq[start:stop],
            target_arr[start:stop],
            max_iter=max_iter,
        )
        yields[start:stop] = y_c
        iterations[start:stop] = it_c
        status[start:stop] = st_c

    return BatchYieldResult(yields=yields, iterations=iterations, status=status)
