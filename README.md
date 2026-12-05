# BondEngine — High-Precision Bond Pricing Engine

A deterministic, dual-path fixed-income pricing, risk, curve-spread, and primary-market demand analytics engine written in Python 3.12. A 34-digit `decimal.Decimal` reference oracle guarantees exact ICMA/ISDA convention math without binary floating-point drift, while a vectorized NumPy float64 batch engine delivers high throughput verified to `<= 1e-9` price parity and `<= 1e-12` yield parity against the oracle.

---

## Single Run Command

```bash
make run