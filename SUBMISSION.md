Submission Header: Problem 1 - High-Precision Bond Pricing Engine
Candidate Name: Akshat Jha
Institution & Roll Identifier: VIT Bhopal University | 23BAI10181
GitHub Repository Link: https://github.com/AkshatJ24/yubi-challenge
Target Commit Hash: see submission email (frozen commit; this file is part of it)

## 1. Problem Definition

BondEngine is a deterministic, high-throughput fixed-income engine for unseen bonds (bullet, zero-coupon, step-up, amortizing), computing schedules, prices, yields, risk, curve spreads, and demand elasticity across 7 day-counts, 5 BDCs, JSON calendars, stubs, EOM, ex-coupon windows, and 4 yield modes (<3 min)[cite: 1, 5].

## 2. Solution Approach with usecase

Workflow: term sheet + calendar JSON -> settlement + yield/price/curve -> schedule, accrued, clean/dirty, YTM, risk, PV/Z/G/I-spreads -> order book elasticity + auction clearing[cite: 1, 5].

Trade-offs:
- **Decimal oracle + float64 batch:** 34-digit Decimal avoids binary drift; vectorized NumPy hits <=1e-9 parity.
- **Unadjusted accruals:** Pay dates shift per BDC/calendar; accrual bounds stay unadjusted per convention.
- **Safeguarded Newton-bisection:** Analytic derivatives converge quadratically; bisection guarantees extreme-yield termination.
- **Canonical JSON hashing:** Sorted keys, 10-dp strings, and SHA-256 result_hash ensure byte-identity[cite: 1, 2, 5].

## 3. User Interface Design

Python library, 9-command CLI (price/yield/schedule/curve/elasticity/batch/bench/demo/serve), FastAPI (/schedule, /price, /price/batch, /curve/spreads, /elasticity, /auction, optional zero-CDN UI at /). Pydantic v2 (extra="forbid") rejects money floats, emits 10-dp Decimals + result_hash, returns {"error":{"code","message"}} (CLI exit 2)[cite: 1, 2, 5].

## 4. System Architecture & Technical Approach

Formulas (notional-100, w=1-a, a in [0,1]):
- Pricing: P_dirty=sum(CF_k/(1+y/f)^(w+k-1)) (PERIODIC,N>1); N=1 CF_1/(1+y*w/f); ANNUAL (1+y)^(-t); CONTINUOUS exp(-y*t); SIMPLE 1/(1+y*t); AI=coupon_1*a (ex-coupon -coupon_1*(1-a)); P_clean=P_dirty-AI.
- Risk (t_k=(w+k-1)/f, tau_k=w+k-1): D_mac=sum(t_k*PV_k)/P_dirty; D_mod=-P'/P=D_mac/(1+y/f); C=P''/P=sum(PV_k*tau_k*(tau_k+1))/((1+y/f)^2*f^2*P_dirty); DV01=D_mod*P_dirty*0.0001.
- Spreads/elasticity: Z-spread solves sum(CF_k*df(t_k)*exp(-z*t_k))=P_dirty; E_arc=((Q2-Q1)/((Q1+Q2)/2))/((P2-P1)/((P1+P2)/2)); OLS ln(Q)=a+eps*ln(P); eps_{P,y}=-D_mod*y (stated bids, local elasticity, <=0)[cite: 1, 5].

Structures:
- Frozen models + cache_key() back a 16,384-entry LRU schedule cache.
- Padded columnar Bundle(cf,tau,mask) (B,Kmax) runs 65,536-row chunked np.add.reduce(axis=1) under errstate(all="raise") for SIMD speed, chunk-invariant bit-identity.
- Largest-remainder Decimal allocation (1e-10 quantum; remainder DESC, bidder_id ASC, quantity DESC, index ASC) enforces conservation[cite: 1, 2, 5].

## 5. Invariants, Concurrency & Edge Conditions

Invariants: I-01 round-trip <=1e-10; I-02 |dirty-(clean+accrued)|<=1e-30 (engine_context); I-03 accrued in [0,coupon_1] (ex-coupon (-coupon_1,0]); I-04 par coupon-date clean==100; I-05 price decreasing in yield; I-06 convexity>0; I-07 sum(principal)==face, CFs>=0, increasing pay dates; I-08 ICMA regular YF==1/freq; I-09 DV01 vs 1bp <=1e-6 rel; I-10 fast/ref |dP|<=1e-9, |dy|<=1e-12 (N=10k); I-11 byte-identical hash across runs/PYTHONHASHSEED/subprocesses/batch; I-12 arc elasticity<=0, exact auction conservation/priority; I-13 business-day pay dates, no MODIFIED_FOLLOWING month-cross; I-14 typed BondEngineError on bad input[cite: 1, 5].

Concurrency: pure functions, immutable models, localcontext(ENGINE_CONTEXT), lock-safe lru_cache (8-thread tested)[cite: 1, 2].

Edges: dates (E-01 leap, E-02 EOM, E-08 holiday month-cross, E-17 30/360 Feb); schedules (E-03/04 coupon/issue, E-05/06 N=1 simple/maturity error, E-07 stubs, E-09/13 zero/0%-periodic, E-14/15 amortizing/step-up, E-18 ex-coupon); numerics/inputs (E-10/11/12/16 negative/0/1000%/unattainable yields, E-19 ladder ties/non-monotone, E-20 curve pillars/extrapolation, E-21/22 18-digit Decimals, malformed JSON)[cite: 1, 5].

## 6. Empirical Benchmarks & Performance Metrics

Env: Windows, Intel64 Family 6 Model 154 Stepping 3 (GenuineIntel), 16 CPUs, Python 3.12.10, NumPy 2.5.5, seed=20261206; Ref N=2000, Parity N=10000, B={1e3,1e4,1e5,1e6}, Kmax={10,40,80}[cite: 4].

Baselines: reference times single Decimal calls post-warmup; fast sweep tiles 500 seeded schedules/Kmax to B rows with fresh yields; schedule caching timed separately[cite: 2, 4].

- Ref (N=2000): Price p50=489.1us, p95=2145.9us, p99=2986.7us (1382.7/s); Yield p50=7494.2us, p95=46690.9us, p99=66216.5us (75.1/s).
- Speedup (N=2000): price 363.99x, yield 311.29x (extrapolated peak 2004.61x); Cache: cold 3236.0/s, warm 1,182,942.0/s (365.56x).
- Parity (I-10,N=10000): max|dP|=5.684e-14, max|dy|=1.010e-14 (pass); Memory (B=100k,K=40): 186.73MB peak (tracemalloc)[cite: 4].

B | K=10 P/s(Y/s) | K=40 P/s(Y/s) | K=80 P/s(Y/s)
--- | --- | --- | ---
1000 | 2,659,574.5 (103,311.1) | 1,438,848.9 (49,511.8) | 477,600.5 (27,362.8)
10000 | 2,771,695.5 (113,788.9) | 1,050,596.7 (37,153.2) | 511,344.2 (19,274.9)
100000 | 2,223,180.7 (103,083.0) | 923,388.3 (34,023.7) | 554,651.5 (19,184.2)
1000000 | 2,579,361.1 (108,153.8) | 896,019.1 (38,641.0) | 515,087.0 (18,766.3)[cite: 4]

## 7. Trade-Off Analysis & Scalability Limits

10x bottlenecks (10M rows, 1M unique bonds): cold schedules (3236.0/s, ~309s/1M), dense (B,Kmax) padding, memory (186.73MB at B=100k,K=40 -> ~1.87GB/1M), 10MB FastAPI limit, single-threaded K=80 yields (53286.97ms/1M)[cite: 1, 2, 4].

Remediation: 16-core process-pool sharding, Kmax bucketing, Arrow/Parquet streaming, persistent schedule cache, Rust/Numba kernel behind Bundle[cite: 4, 5].

## 8. AI Assistance Audit Log

Tools: Gemini Neon (web) for bulk generation; Antigravity IDE (Gemini Hydrogen) for refinement[cite: 3, 5].
- AUD-02 (Neon): _icma_period_year_fraction stepped from stub endpoints, drifting 31st-day non-EOM bonds (138/368 vs 139/368); anchored on first_coupon_date/maturity_date.
- AUD-01 (Hydrogen): apply_patches.py stripped return total in cashflows.py (returning None); restored, mypy --strict verified.
- AUD-04 (Neon): I-02 added 34-digit Decimals outside engine_context() (28-digit default); moved inside context.
- AUD-05/07/08/11: Fixed CurvePillarPayload.date shadowing (dt.date), restored pydantic_core/typing_extensions in requirements.lock, fixed setuptools-free Dockerfile, isolated QuantLib row-197 THIRTY_360_US cumulative-fraction divergence (0.0885 vs 2.842e-14)[cite: 3].