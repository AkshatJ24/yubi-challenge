Submission Header: Problem 1 - High-Precision Bond Pricing Engine

Candidate Name: Akshat Jha

Institution & Roll Identifier: VIT Bhopal University | 23BAI10181

GitHub Repository Link: https://github.com/AkshatJ24/yubi-challenge

Target Commit Hash: 176922099dc4929ee1547d12909c82ba1c3a885c (code frozen; the submitted commit only adds this line)

## 1. Problem Definition
BondEngine is a deterministic, high-throughput fixed-income pricing engine. Given a JSON term sheet, holiday calendar, settlement date, and market input (yield, price, zero curve, or order book), it outputs schedules, accrued interest, prices, yields, risk (duration, convexity, DV01), Z/G-spreads, demand elasticity, and auction clearing across bullet, zero-coupon, step-up, and amortizing bonds (7 day-counts, 5 BDCs, frequencies 0/1/2/4/12, stubs, EOM, ex-coupon) as canonical JSON with SHA-256 `result_hash`.

## 2. Solution Approach with usecase
Two engines share one spec: a 34-digit `Decimal` (`ROUND_HALF_EVEN`) oracle and a vectorized NumPy `float64` batch engine verified for parity. Use case: primary-market book-building and desk valuation (`IN-CORP-001`, `IN_GSEC`, `US_TREASURY`)—computing prices, Z/G-spreads, DV01, order-book elasticity, revenue-maximizing price, uniform/discriminatory auction clearing, and deterministic million-bond repricing.

## 3. User Interface Design
CLI (`python -m bondengine {demo|bench|price|elasticity|batch|serve}`; exits 0/2/1 for success/invalid/error) and FastAPI REST API on port 8000 (`POST /price`, `/price/batch`, `/schedule`, `/curve/spreads`, `/elasticity`, `/auction`, `GET /health`, `/conventions`; HTTP 422 envelope). A single-file web UI is served at `GET /`. `make run` (or `docker build -t yubi-bond . && docker run --rm yubi-bond`) runs the demo under three minutes.

## 4. System Architecture & Technical Approach
Pipeline: `core` (Pydantic v2, Decimal context, typed errors) -> `dates` -> `schedule` (unadjusted accrual, adjusted pay dates) -> `pricing` (reference, Newton+bisection, risk) / `fast` (padded `(B,Kmax)` NumPy matrices) -> `market` (zero curves, Z/G-spreads) -> `demand` -> `api` (canonical JSON, SHA-256).

Formulas (per 100 face):
- Dirty price: $P_{dirty}=\sum_{k=1}^{N}CF_k(1+y/f)^{-\tau_k}$, $\tau_1=w$ ($1-a$ regular; $f\cdot YF(s,end_1)$ stub), $\tau_k=\tau_{k-1}+1$ ($+f\cdot YF_{stub}$ back); $P_{clean}=P_{dirty}-AI$.
- Accrued: $AI=c_1a$ (ex-coupon $-c_1(1-a)$), $c_1$: first coupon.
- ICMA 251 stub: unadjusted regular-grid notional periods, $1/f$/period + $days/(f\cdot notionalDays)$.
- Final period ($N=1,w\le1$): $P_{dirty}=CF_1/(1+wy/f)$ ($w>1$ compound).
- Risk: $D_{mod}=-P'/P$ (periodic $D_{mac}/(1+y/f)$); $C=\sum_k PV_k\tau_k(\tau_k+1)/\left((1+y/f)^2f^2P_{dirty}\right)$; $DV01=D_{mod}P_{dirty}10^{-4}$.
- Elasticity: arc $E=\dfrac{(Q_2-Q_1)/\bar Q}{(P_2-P_1)/\bar P}$ ($\bar Q,\bar P$ midpoints); log-log OLS $\ln Q=\alpha+\varepsilon\ln P$.
- Uniform auction: sort price desc (`bid_id` asc, qty desc, index asc), fill to $S$, pro-rata $rem\cdot Q_i/\sum Q_{cut}$ floored to $10^{-10}$, largest-remainder cap/redistribute ($\sum alloc=S$).

34-digit `Decimal` (trapped overflow/invalid ops, 10 dp boundary quantization) eliminates binary drift; NumPy `float64` delivers vectorized throughput within `1e-13` parity.

## 5. Invariants, Concurrency & Edge Conditions
Invariants: **I-01** `price(yield(P))<=1e-10`; **I-02** `dirty=clean+accrued` (<=1e-30); **I-03** accrued bounds; **I-04** par=100; **I-05** price decreases in yield; **I-06** convexity>0; **I-07** principal conserved, dates increasing; **I-08** ICMA=1/f; **I-09** DV01/convexity vs 1bp bump; **I-10** fast/ref parity; **I-11** cross-run/seed determinism; **I-12** elasticity<=0, auction sum; **I-13** business-day pay dates; **I-14** typed errors, no NaN/None.

Frozen models, local Decimal contexts, pinned lockfiles and `PYTHONHASHSEED=0` keep results deterministic; an 8-thread test confirms identical batch output. Edge cases: Feb 29, EOM, stubs, holiday month-crossing, 30/360 Feb, 1-day/maturity settlement, zero/step-up/amortizing/ex-coupon bonds, curve/ladder/JSON errors.

## 6. Empirical Benchmarks & Performance Metrics
Env: `Python 3.12.10 | NumPy 2.5.5 | Windows (Intel64 Family 6 Model 154 Stepping 3, GenuineIntel) | CPUs=16 | seed=20261206`
- Reference (N=2000): Price p50=516.8 us, p95=2196.4 us, p99=3250.1 us (1322.1/s); Yield p50=10370.1 us, p95=61342.7 us, p99=96809.7 us (55.1/s).
- Fast Throughput (Prices/s; Yields/s; B=1k/10k/100k/1M):
  - K=10: 3,766,478.3/3,366,436.6/2,736,142.8/2,494,433.7; 146,875.2/163,347.2/112,961.8/110,957.9
  - K=40: 2,073,398.3/1,060,051.9/993,920.2/922,158.0; 68,538.2/41,258.2/38,768.8/38,349.0
  - K=80: 907,605.7/540,397.4/571,855.7/521,532.3; 26,491.3/19,720.7/19,748.1/16,553.4
- Speedup: measured (N=2000) price=372.44x, yield=514.77x; extrapolated peak price=2848.95x (extrapolated).
- Schedule Cache (N=2000): cold=3094.8/s, warm=1085776.3/s (350.84x).
- Parity (I-10, N=10000): max|dP|=5.684e-14, max|dy|=1.010e-14, passed=True.
- Memory (B=100000, K=40): peak=186.73 MB (tracemalloc).

## 7. Trade-Off Analysis & Scalability Limits
Trade-offs: custom Newton+bisection avoids SciPy; external calendars decouple data; dual Decimal/float64 balances precision and speed. At 10x scale, yield solving is slowest (55.1/s reference; 60410.61ms for 1M K=80 yields), plus schedule/bundle build; remediations: float warm start plus one Decimal polish, process-pool sharding, schedule cache, columnar ingestion. Limitations: whole-period discounting differs from QuantLib on 30/360 periods starting on the last day of February (verified, under 0.1 per 100); ex-coupon excludes coupon, not scheduled principal; ex-coupon window is calendar days, not business days; price-space auction clearing (not yield-space), no reserve price or non-competitive tenders; elasticity is descriptive, not causal; no callable or floating-rate bonds.

## 8. AI Assistance Audit Log
Tools: Gemini Neon web app (generation, review); Antigravity IDE with Gemini Hydrogen (refinement, patching, test running). Three verified flaws:
1. Stub exponent & ICMA accrual (P10-14/15/29): `w=1-a` treated stubs as regular periods, mispricing a 56-day par stub (97.3244 vs 100.0000) and long-stub accrued (1.4170969593 vs 1.4285714286); confirmed against QuantLib, fixed via Rule 251 `w=f*YF(s,end_1)`.
2. `adjust_accrual=True` dates (P10-1/2): `cashflows.py` used shifted dates in ICMA stubs (1.9870967742 vs 1.6739130435) and step-ups (6% vs 10%); fixed to unadjusted dates (`4cf7dfe`).
3. Test `Decimal` math outside `engine_context()` (P10-29/39): AI-written tests summed 34-digit Decimals at the 28-digit default precision (three separate times), failing I-02, stub and `1e20` auction assertions; fixed by evaluating inside `engine_context()`.