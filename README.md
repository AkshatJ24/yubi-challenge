# BondEngine: High-Precision Bond Pricing Engine

Yubi challenge submission: **High-Precision Bond Pricing Engine**. A deterministic, high-throughput engine for fixed-income valuation. It handles term-sheet conventions, day-count fractions, cash-flow schedules, market data (yield, price, zero curve) and price elasticity of demand from an order book.

Two engines share one specification:

- **Reference engine** (`decimal.Decimal`, 34 digits, `ROUND_HALF_EVEN`): the correctness oracle.
- **Fast engine** (NumPy `float64`, vectorized, chunked): the throughput path, tested for parity against the oracle.

Identical input produces byte-identical canonical JSON, stamped with a SHA-256 `result_hash`.

## Run (one command)

```bash
make run
```

Equivalent raw Docker command (use this on Windows or if `make` is missing):

```bash
docker build -t yubi-bond . && docker run --rm yubi-bond
```

Expected: a cold build takes about one minute, the demo about ten seconds, so well under three minutes in total. The demo prints, in order:

1. Cash-flow schedules and a price/risk table for the sample bonds.
2. Curve valuation: PV, Z-spread, G-spread.
3. Order-book elasticity and uniform-price auction clearing.
4. A quick benchmark.
5. An invariant table (I-01, I-02, I-04, I-09, I-10, I-11) with PASS/FAIL and the numeric residual.
6. The determinism hash, printed twice (two independent runs) and equal.

The process exits non-zero if any invariant fails.

## Tests

```bash
make test
```

Raw equivalent:

```bash
docker build --build-arg WITH_DEV=1 -t yubi-bond-test .
docker run --rm yubi-bond-test python -m pytest -q -p no:cacheprovider --maxfail=5 --cov=bondengine --cov-report=term
```

The suite covers unit tests, edge cases, hypothesis property tests, fast/reference parity, determinism across processes and `PYTHONHASHSEED` values, CLI/API behavior, and a repository-structure check. A QuantLib cross-check (`tests/test_quantlib_parity.py`) runs when QuantLib is installed and is skipped otherwise.

## Architecture

```
 term sheet (JSON) + calendar + settlement + market input
                    |
                    v
          validation (pydantic v2, typed errors)
                    |
                    v
   schedule generation  -->  cash flows (accrual on unadjusted dates,
   (stubs, EOM, BDC)         payments adjusted, amortization, step-up)
                    |
        +-----------+-----------+
        v                       v
 reference engine          fast engine
 (Decimal, 34 digits)      (NumPy, padded cash-flow matrices,
  price, yield, risk        vectorized Newton + bisection fallback)
        |                       |
        +-----------+-----------+
                    v
        risk (D_mac, D_mod, convexity, DV01)
        curve valuation (PV, Z-spread, G-spread)
                    |
                    v
   demand ladder -> arc / log-log elasticity -> revenue-max price
   bids          -> uniform-price / discriminatory auction clearing
                    |
                    v
      canonical JSON  ->  SHA-256 result_hash  (CLI / REST)
```

## Module map (`src/bondengine/`)

| Package | Role |
|---|---|
| `core` | Decimal context, typed errors, enums, pydantic models |
| `dates` | Calendars, business-day adjustment, day-count conventions |
| `schedule` | Schedule generation, per-period amounts, cash flows after settlement |
| `pricing` | Reference pricing, yield solver, risk measures, convention presets |
| `market` | Zero curves, interpolation, Z/G-spread, market-data loaders |
| `demand` | Demand ladder, elasticity, auction clearing |
| `fast` | Vectorized batch pricing/yield/risk, benchmark harness |
| `api` | Canonical JSON serialization, CLI, FastAPI server |
| `data` | Synthetic sample instruments, curve, order book, holidays |

## CLI and REST

```bash
python -m bondengine demo
python -m bondengine bench --quick
python -m bondengine --help
python -m bondengine price --help
python -m bondengine elasticity --help
python -m bondengine batch --help
python -m bondengine serve        # REST API on port 8000
```

REST endpoints: `POST /price`, `POST /price/batch`, `POST /schedule`, `POST /curve/spreads`, `POST /elasticity`, `POST /auction`, `GET /health`, `GET /conventions`. Typed engine errors return HTTP 422 with a stable JSON error envelope. CLI exit codes: 0 success, 2 invalid input, 1 unexpected error.

Sample inputs live in `src/bondengine/data/`: `sample_instruments.json`, `sample_curve.json`, `sample_orderbook.json`, `holidays_sample.json`. All are synthetic.

## Invariants and where they are tested

| ID | Statement | Test file |
|---|---|---|
| I-01 | price(yield(price)) round trip within 1e-10 | `test_yield_solver.py`, `test_invariants_property.py` |
| I-02 | dirty = clean + accrued (within 1e-30) | `test_pricing_reference.py`, `test_invariants_property.py` |
| I-03 | accrued interest bounds | `test_pricing_reference.py` |
| I-04 | par bond on a coupon date prices at 100 | `test_pricing_reference.py` |
| I-05 | price strictly decreasing in yield | `test_invariants_property.py` |
| I-06 | convexity positive | `test_risk.py`, `test_invariants_property.py` |
| I-07 | principal conserved, pay dates strictly increasing | `test_schedule.py` |
| I-08 | ACT/ACT ICMA full regular period = 1/frequency | `test_daycount.py` |
| I-09 | analytic DV01/convexity vs bump-and-reprice, all yield modes | `test_risk.py` |
| I-10 | fast engine vs reference parity | `test_fast_parity.py` |
| I-11 | determinism across runs, processes, hash seeds | `test_determinism.py` |
| I-12 | elasticity sign; auction allocations sum exactly to size | `test_demand_elasticity.py` |
| I-13 | adjusted payment dates are business days | `test_business_day.py`, `test_schedule.py` |
| I-14 | invalid input raises a typed error, never NaN/None | `test_api_cli.py`, `test_curve_spreads.py` |

## Conventions supported

- Day counts: ACT/360, ACT/365F, ACT/ACT ISDA, ACT/ACT ICMA, 30/360 US, 30E/360, 30E/360 ISDA.
- Business-day conventions: Unadjusted, Following, Modified Following, Preceding, Modified Preceding.
- Frequencies: annual, semiannual, quarterly, monthly, zero-coupon.
- Stubs: short or long, front or back; explicit first coupon date; EOM rule.
- Structures: fixed-rate bullet, zero-coupon, step-up, amortizing; ex-coupon record date.
- Yield conventions: periodic, annual, continuous, simple (the last coupon period uses simple interest).

## Numerical policy

- Reference math is Decimal only, never built from floats, inside a fixed context (precision 34, `ROUND_HALF_EVEN`, traps on invalid operations). Outputs are quantized to 10 decimal places at the boundary only.
- Discounting uses whole coupon periods with a fractional first period (street convention, same as Excel `PRICE`). QuantLib discounts by cumulative day-count year fractions. The two agree when every period is regular and differ by under 0.1 per 100 on 30/360 periods starting on the last day of February. This was verified by reproducing QuantLib's price from our cash flows with its exponents.
- Prices, accrued interest and DV01 are per 100 face.

## Determinism and reproducibility

- Pinned lockfiles (`requirements.lock`, `requirements-dev.lock`, every line `==`), a digest-pinned base image, `PYTHONHASHSEED=0` in the container.
- No wall-clock or randomness in results; benchmark data uses fixed seeds.
- Output is canonical JSON (sorted keys, fixed-point decimals) hashed with SHA-256.

## Benchmarks

Run `python -m bondengine bench` for latency percentiles, batch throughput by size and number of cash flows, schedule-cache speedup, memory and parity statistics. Measured results and environment are reported in `SUBMISSION.md`.

## Known limitations

- No callable or floating-rate bonds.
- Inside the ex-coupon window only the coupon is excluded; scheduled principal is still delivered.
- Elasticity describes the supplied order book. It is not a causal estimate.
- Calendars are input data, not built in; the sample holiday file is synthetic.
- Yield solving is the main throughput bottleneck at scale (see `SUBMISSION.md`).

```

Equivalent raw Docker command (use this on Windows or if `make` is missing):

```bash
docker build -t yubi-bond . && docker run --rm yubi-bond
```

Expected: a cold build takes about one minute, the demo about ten seconds, so well under three minutes in total. The demo prints, in order:

1. Cash-flow schedules and a price/risk table for the sample bonds.
2. Curve valuation: PV, Z-spread, G-spread.
3. Order-book elasticity and uniform-price auction clearing.
4. A quick benchmark.
5. An invariant table (I-01, I-02, I-04, I-09, I-10, I-11) with PASS/FAIL and the numeric residual.
6. The determinism hash, printed twice (two independent runs) and equal.

The process exits non-zero if any invariant fails.

## Tests

```bash
make test
```

Raw equivalent:

```bash
docker build --build-arg WITH_DEV=1 -t yubi-bond-test .
docker run --rm yubi-bond-test python -m pytest -q -p no:cacheprovider --maxfail=5 --cov=bondengine --cov-report=term
```

The suite covers unit tests, edge cases, hypothesis property tests, fast/reference parity, determinism across processes and `PYTHONHASHSEED` values, CLI/API behavior, and a repository-structure check. A QuantLib cross-check (`tests/test_quantlib_parity.py`) runs when QuantLib is installed and is skipped otherwise.

## Architecture

```
 term sheet (JSON) + calendar + settlement + market input
                    |
                    v
          validation (pydantic v2, typed errors)
                    |
                    v
   schedule generation  -->  cash flows (accrual on unadjusted dates,
   (stubs, EOM, BDC)         payments adjusted, amortization, step-up)
                    |
        +-----------+-----------+
        v                       v
 reference engine          fast engine
 (Decimal, 34 digits)      (NumPy, padded cash-flow matrices,
  price, yield, risk        vectorized Newton + bisection fallback)
        |                       |
        +-----------+-----------+
                    v
        risk (D_mac, D_mod, convexity, DV01)
        curve valuation (PV, Z-spread, G-spread)
                    |
                    v
   demand ladder -> arc / log-log elasticity -> revenue-max price
   bids          -> uniform-price / discriminatory auction clearing
                    |
                    v
      canonical JSON  ->  SHA-256 result_hash  (CLI / REST)
```

## Module map (`src/bondengine/`)

| Package | Role |
|---|---|
| `core` | Decimal context, typed errors, enums, pydantic models |
| `dates` | Calendars, business-day adjustment, day-count conventions |
| `schedule` | Schedule generation, per-period amounts, cash flows after settlement |
| `pricing` | Reference pricing, yield solver, risk measures, convention presets |
| `market` | Zero curves, interpolation, Z/G-spread, market-data loaders |
| `demand` | Demand ladder, elasticity, auction clearing |
| `fast` | Vectorized batch pricing/yield/risk, benchmark harness |
| `api` | Canonical JSON serialization, CLI, FastAPI server |
| `data` | Synthetic sample instruments, curve, order book, holidays |

## CLI and REST

```bash
python -m bondengine demo
python -m bondengine bench --quick
python -m bondengine --help
python -m bondengine price --help
python -m bondengine elasticity --help
python -m bondengine batch --help
python -m bondengine serve        # REST API on port 8000
```

REST endpoints: `POST /price`, `POST /price/batch`, `POST /schedule`, `POST /curve/spreads`, `POST /elasticity`, `POST /auction`, `GET /health`, `GET /conventions`. Typed engine errors return HTTP 422 with a stable JSON error envelope. CLI exit codes: 0 success, 2 invalid input, 1 unexpected error.

Sample inputs live in `src/bondengine/data/`: `sample_instruments.json`, `sample_curve.json`, `sample_orderbook.json`, `holidays_sample.json`. All are synthetic.

## Invariants and where they are tested

| ID | Statement | Test file |
|---|---|---|
| I-01 | price(yield(price)) round trip within 1e-10 | `test_yield_solver.py`, `test_invariants_property.py` |
| I-02 | dirty = clean + accrued (within 1e-30) | `test_pricing_reference.py`, `test_invariants_property.py` |
| I-03 | accrued interest bounds | `test_pricing_reference.py` |
| I-04 | par bond on a coupon date prices at 100 | `test_pricing_reference.py` |
| I-05 | price strictly decreasing in yield | `test_invariants_property.py` |
| I-06 | convexity positive | `test_risk.py`, `test_invariants_property.py` |
| I-07 | principal conserved, pay dates strictly increasing | `test_schedule.py` |
| I-08 | ACT/ACT ICMA full regular period = 1/frequency | `test_daycount.py` |
| I-09 | analytic DV01/convexity vs bump-and-reprice, all yield modes | `test_risk.py` |
| I-10 | fast engine vs reference parity | `test_fast_parity.py` |
| I-11 | determinism across runs, processes, hash seeds | `test_determinism.py` |
| I-12 | elasticity sign; auction allocations sum exactly to size | `test_demand_elasticity.py` |
| I-13 | adjusted payment dates are business days | `test_business_day.py`, `test_schedule.py` |
| I-14 | invalid input raises a typed error, never NaN/None | `test_api_cli.py`, `test_curve_spreads.py` |

## Conventions supported

- Day counts: ACT/360, ACT/365F, ACT/ACT ISDA, ACT/ACT ICMA, 30/360 US, 30E/360, 30E/360 ISDA.
- Business-day conventions: Unadjusted, Following, Modified Following, Preceding, Modified Preceding.
- Frequencies: annual, semiannual, quarterly, monthly, zero-coupon.
- Stubs: short or long, front or back; explicit first coupon date; EOM rule.
- Structures: fixed-rate bullet, zero-coupon, step-up, amortizing; ex-coupon record date.
- Yield conventions: periodic, annual, continuous, simple (the last coupon period uses simple interest).

## Numerical policy

- Reference math is Decimal only, never built from floats, inside a fixed context (precision 34, `ROUND_HALF_EVEN`, traps on invalid operations). Outputs are quantized to 10 decimal places at the boundary only.
- Discounting uses whole coupon periods with a fractional first period (street convention, same as Excel `PRICE`). QuantLib discounts by cumulative day-count year fractions. The two agree when every period is regular and differ by under 0.1 per 100 on 30/360 periods starting on the last day of February. This was verified by reproducing QuantLib's price from our cash flows with its exponents.
- Prices, accrued interest and DV01 are per 100 face.

## Determinism and reproducibility

- Pinned lockfiles (`requirements.lock`, `requirements-dev.lock`, every line `==`), a digest-pinned base image, `PYTHONHASHSEED=0` in the container.
- No wall-clock or randomness in results; benchmark data uses fixed seeds.
- Output is canonical JSON (sorted keys, fixed-point decimals) hashed with SHA-256.

## Benchmarks

Run `python -m bondengine bench` for latency percentiles, batch throughput by size and number of cash flows, schedule-cache speedup, memory and parity statistics. Measured results and environment are reported in `SUBMISSION.md`.

## Known limitations

- No callable or floating-rate bonds.
- Inside the ex-coupon window only the coupon is excluded; scheduled principal is still delivered.
- Elasticity describes the supplied order book. It is not a causal estimate.
- Calendars are input data, not built in; the sample holiday file is synthetic.
- Yield solving is the main throughput bottleneck at scale (see `SUBMISSION.md`).