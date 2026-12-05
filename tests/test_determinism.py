"""Determinism and canonical serialization tests (PLAN.md I-11).

Covers:
- Golden byte-stability test for canonical_json() and result_hash()
- In-process repeated calls and subprocess execution across PYTHONHASHSEED in {0, 1, 12345}
- Row-by-row parity between batch execution and single-call reference price()
- Shuffled batch input reordered back to original indices yields byte-identical JSON & hashes
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import subprocess
import sys
from datetime import date
from decimal import Decimal
from pathlib import Path

import numpy as np

from bondengine.api.cli import DATA_DIR, execute_batch_requests
from bondengine.api.serialization import attach_hash, canonical_json, result_hash
from bondengine.core.decimal_ctx import D
from bondengine.core.enums import DayCount
from bondengine.core.models import PriceRequest
from bondengine.dates.calendars import WEEKENDS_ONLY, Calendar
from bondengine.pricing import price as price_bond


def test_I11_canonical_json_golden_bytes_and_hash_exclusion() -> None:
    """Golden byte-stability test: identical structure always produces exact expected bytes."""
    payload = {
        "z": Decimal("-0.00000000001"),
        "a": date(2026, 12, 7),
        "b": DayCount.ACT_365F,
        "c": Decimal("100.5"),
    }
    expected_str = '{"a":"2026-12-07","b":"ACT_365F","c":"100.5000000000","z":"0.0000000000"}'
    actual_str = canonical_json(payload)
    assert actual_str == expected_str

    expected_hash = hashlib.sha256(expected_str.encode("utf-8")).hexdigest()
    assert result_hash(payload) == expected_hash

    envelope = attach_hash(payload)
    assert envelope["result_hash"] == expected_hash
    # Re-hashing an envelope ignores its own result_hash key
    assert result_hash(envelope) == expected_hash

    # NumPy scalar determinism
    np_payload = {"f": np.float64(0.125), "i": np.int64(42), "neg_zero": np.float64(-0.0)}
    assert canonical_json(np_payload) == '{"f":0.125,"i":42,"neg_zero":0.0}'


def _load_sample_requests() -> list[PriceRequest]:
    raw = json.loads((DATA_DIR / "sample_instruments.json").read_text(encoding="utf-8"))
    reqs: list[PriceRequest] = []
    for entry in raw["instruments"]:
        req_dict: dict[str, object] = {
            "term_sheet": entry["term_sheet"],
            "settlement": entry["settlement"],
        }
        for key in ("yield", "clean_price", "dirty_price"):
            if key in entry:
                req_dict[key] = entry[key]
        reqs.append(PriceRequest.from_dict(req_dict))
    return reqs


def test_I11_price_and_batch_subprocess_determinism_across_hash_seeds(tmp_path: Path) -> None:
    """I-11: price and batch CLI outputs are byte-identical across PYTHONHASHSEED 0, 1, 12345."""
    reqs = _load_sample_requests()
    single_file = tmp_path / "single.json"
    single_file.write_text(
        json.dumps(reqs[0].model_dump(mode="json", by_alias=True)),
        encoding="utf-8",
    )

    batch_file = tmp_path / "batch.jsonl"
    batch_lines = [json.dumps(r.model_dump(mode="json", by_alias=True)) for r in reqs]
    batch_file.write_text("\n".join(batch_lines) + "\n", encoding="utf-8")

    price_outputs: list[bytes] = []
    batch_outputs: list[bytes] = []

    for seed in ("0", "1", "12345"):
        env = dict(os.environ)
        env["PYTHONHASHSEED"] = seed

        p_proc = subprocess.run(
            [sys.executable, "-m", "bondengine", "price", str(single_file)],
            capture_output=True,
            check=True,
            env=env,
        )
        price_outputs.append(p_proc.stdout)

        b_proc = subprocess.run(
            [sys.executable, "-m", "bondengine", "batch", str(batch_file)],
            capture_output=True,
            check=True,
            env=env,
        )
        batch_outputs.append(b_proc.stdout)

    assert price_outputs[0] == price_outputs[1] == price_outputs[2]
    assert batch_outputs[0] == batch_outputs[1] == batch_outputs[2]

    # Verify in-process two-run hash identity as well
    r1 = attach_hash(price_bond(reqs[0], WEEKENDS_ONLY))
    r2 = attach_hash(price_bond(reqs[0], WEEKENDS_ONLY))
    assert canonical_json(r1) == canonical_json(r2)
    assert r1["result_hash"] == r2["result_hash"]
    assert canonical_json(r1).encode("utf-8") + b"\n" == price_outputs[0]

    # Batch run twice in-process
    b1 = execute_batch_requests(reqs)
    b2 = execute_batch_requests(reqs)
    assert canonical_json(b1) == canonical_json(b2)


def test_I11_batch_matches_single_call_and_preserves_order_under_shuffle() -> None:
    """I-11: Batch matches single-call reference row by row and is invariant to input shuffling."""
    reqs = _load_sample_requests()
    cal_in = Calendar.from_json_file(DATA_DIR / "holidays_sample.json")
    batch_rows = execute_batch_requests(reqs)
    assert len(batch_rows) == len(reqs)

    for req, row in zip(reqs, batch_rows, strict=True):
        cal = cal_in if req.term_sheet.calendar == "IN_SAMPLE" else WEEKENDS_ONLY
        single = price_bond(req, cal)
        assert row["id"] == req.term_sheet.isin_or_id
        for field_name, ref_val in (
            ("clean", single.clean),
            ("dirty", single.dirty),
            ("accrued", single.accrued),
            ("ytm", single.ytm),
            ("macaulay", single.macaulay),
            ("modified", single.modified),
            ("convexity", single.convexity),
            ("dv01", single.dv01),
            ("price_yield_elasticity", single.price_yield_elasticity),
        ):
            diff = abs(D(row[field_name]) - ref_val)
            assert diff <= D("1e-9"), (
                f"{req.term_sheet.isin_or_id}.{field_name}: "
                f"batch={row[field_name]} vs ref={ref_val}"
            )

    # Shuffled-input-with-reordering test: output order tracks input order & hashes match exactly
    indices = list(range(len(reqs)))
    random.Random(20261206).shuffle(indices)
    shuffled_reqs = [reqs[i] for i in indices]
    shuffled_rows = execute_batch_requests(shuffled_reqs)

    reordered: list[dict[str, object] | None] = [None] * len(reqs)
    for pos, orig_idx in enumerate(indices):
        reordered[orig_idx] = shuffled_rows[pos]

    for orig_row, restored_row in zip(batch_rows, reordered, strict=True):
        assert restored_row is not None
        assert canonical_json(orig_row) == canonical_json(restored_row)
        assert orig_row["result_hash"] == restored_row["result_hash"]
