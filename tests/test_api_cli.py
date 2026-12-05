"""CLI and FastAPI integration tests covering error envelopes, exit codes, demo, and endpoints.

Covers:
- I-14 (all invalid inputs produce typed JSON error envelopes, exit code 2 / HTTP 422, no tracebacks)
- E-22 (malformed JSON, unknown enum, extra keys, float money fields, settlement after maturity)
- `demo` end-to-end exit code 0 with all inline invariants passing
- Every FastAPI endpoint: /health, /conventions, /price, /price/batch, /schedule,
  /curve/spreads, /elasticity, /auction, plus oversize batch rejection and / UI check
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from bondengine.api.cli import DATA_DIR
from bondengine.api.cli import main as cli_main
from bondengine.api.server import create_app


def _valid_term_sheet_dict() -> dict[str, object]:
    return {
        "id": "API-BOND-001",
        "face": "100",
        "issue_date": "2024-03-15",
        "maturity_date": "2029-03-15",
        "coupon_rate": "0.075",
        "frequency": 2,
        "day_count": "ACT_ACT_ICMA",
        "bdc": "MODIFIED_FOLLOWING",
        "eom": False,
        "stub": "SHORT_FRONT",
        "yield_convention": "PERIODIC",
    }


def test_cli_price_schedule_curve_elasticity_batch_ok(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Core CLI subcommands succeed with exit code 0 and emit valid JSON with result_hash."""
    ts_file = tmp_path / "ts.json"
    ts_file.write_text(json.dumps(_valid_term_sheet_dict()), encoding="utf-8")

    # price
    rc = cli_main(["price", str(ts_file), "--settlement", "2026-12-07", "--yield", "0.072"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert "result_hash" in out and len(out["result_hash"]) == 64

    # schedule
    rc = cli_main(["schedule", str(ts_file)])
    assert rc == 0
    sched_out = json.loads(capsys.readouterr().out)
    assert len(sched_out["periods"]) == 10

    # curve
    rc = cli_main(
        [
            "curve",
            "--bond",
            str(ts_file),
            "--curve",
            str(DATA_DIR / "sample_curve.json"),
            "--settlement",
            "2026-12-07",
            "--yield",
            "0.072",
        ]
    )
    assert rc == 0
    curve_out = json.loads(capsys.readouterr().out)
    assert "z_spread" in curve_out and "g_spread" in curve_out

    # elasticity + auction
    rc = cli_main(["elasticity", str(DATA_DIR / "sample_orderbook.json")])
    assert rc == 0
    elas_out = json.loads(capsys.readouterr().out)
    assert "uniform_auction" in elas_out and "loglog_elasticity" in elas_out

    # batch with --verify
    batch_file = tmp_path / "batch.jsonl"
    req_obj = {
        "term_sheet": _valid_term_sheet_dict(),
        "settlement": "2026-12-07",
        "yield": "0.072",
    }
    batch_file.write_text(json.dumps(req_obj) + "\n" + json.dumps(req_obj) + "\n", encoding="utf-8")
    rc = cli_main(["batch", str(batch_file), "--verify", "2"])
    assert rc == 0
    captured = capsys.readouterr()
    lines = [json.loads(line) for line in captured.out.strip().splitlines()]
    assert len(lines) == 2
    assert lines[0]["result_hash"] == lines[1]["result_hash"]
    verify_info = json.loads(captured.err.strip())
    assert verify_info["verify_sample_size"] == 2


def test_E22_I14_cli_error_exit_codes_and_no_tracebacks(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """E-22/I-14: Malformed JSON, unknown enum, extra keys, floats, post-maturity -> exit 2."""
    cases = [
        ("bad_json.json", "{not valid json", ["--settlement", "2026-12-07", "--yield", "0.07"]),
        (
            "bad_enum.json",
            json.dumps({**_valid_term_sheet_dict(), "day_count": "BAD_CONV"}),
            ["--settlement", "2026-12-07", "--yield", "0.07"],
        ),
        (
            "extra_key.json",
            json.dumps({**_valid_term_sheet_dict(), "mystery": "nope"}),
            ["--settlement", "2026-12-07", "--yield", "0.07"],
        ),
        (
            "float_money.json",
            json.dumps({**_valid_term_sheet_dict(), "coupon_rate": 0.075}),
            ["--settlement", "2026-12-07", "--yield", "0.07"],
        ),
        (
            "after_mat.json",
            json.dumps(_valid_term_sheet_dict()),
            ["--settlement", "2030-01-01", "--yield", "0.07"],
        ),
    ]
    for filename, content, extra_args in cases:
        fpath = tmp_path / filename
        fpath.write_text(content, encoding="utf-8")
        rc = cli_main(["price", str(fpath), *extra_args])
        captured = capsys.readouterr()
        assert rc == 2, f"{filename}: expected exit code 2, got {rc}"
        assert "Traceback" not in captured.out
        assert "Traceback" not in captured.err
        err_out = json.loads(captured.out)
        err_err = json.loads(captured.err)
        assert "error" in err_out and "code" in err_out["error"]
        assert err_out == err_err


def test_cli_demo_end_to_end_passes_all_invariants(capsys: pytest.CaptureFixture[str]) -> None:
    """demo subcommand runs end-to-end on bundled sample data and returns exit code 0."""
    rc = cli_main(["demo"])
    out = capsys.readouterr().out
    assert rc == 0
    for inv in ("I-01: PASS", "I-02: PASS", "I-04: PASS", "I-09: PASS", "I-10: PASS", "I-11: PASS"):
        assert inv in out


def test_fastapi_endpoints_validation_and_limits() -> None:
    """All FastAPI REST endpoints work, return canonical hashes, and enforce limits + 422 errors."""
    app = create_app(max_batch_size=3, max_body_bytes=1024 * 1024)
    client = TestClient(app)

    # /health and /conventions and /
    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_conv = client.get("/conventions")
    assert r_conv.status_code == 200
    assert "ACT_ACT_ICMA" in r_conv.json()["day_counts"]
    assert "US_TREASURY" in r_conv.json()["presets"]

    r_ui = client.get("/")
    assert r_ui.status_code == 200
    assert "BondEngine" in r_ui.text

    ts = _valid_term_sheet_dict()
    price_req = {"term_sheet": ts, "settlement": "2026-12-07", "yield": "0.0725"}

    # POST /price
    r_price = client.post("/price", json=price_req)
    assert r_price.status_code == 200
    p_data = r_price.json()
    assert "result_hash" in p_data and "price_yield_elasticity" in p_data

    # POST /schedule
    r_sched = client.post("/schedule", json={"term_sheet": ts})
    assert r_sched.status_code == 200
    assert len(r_sched.json()["periods"]) == 10

    # POST /price/batch (valid)
    r_batch = client.post("/price/batch", json={"requests": [price_req, price_req]})
    assert r_batch.status_code == 200
    assert r_batch.json()["count"] == 2

    # POST /price/batch (oversize batch rejected with 422 JSON envelope)
    r_over = client.post("/price/batch", json={"requests": [price_req] * 4})
    assert r_over.status_code == 422
    assert r_over.json()["error"]["code"] == "BATCH_SIZE_LIMIT_EXCEEDED"

    # POST /curve/spreads
    r_curve = client.post(
        "/curve/spreads",
        json={
            "term_sheet": ts,
            "settlement": "2026-12-07",
            "yield": "0.0725",
            "pillars": [
                {"tenor_years": "1", "zero_rate": "0.065"},
                {"tenor_years": "5", "zero_rate": "0.071"},
            ],
        },
    )
    assert r_curve.status_code == 200
    assert "z_spread" in r_curve.json() and "g_spread" in r_curve.json()

    # POST /elasticity
    r_elas = client.post(
        "/elasticity",
        json={
            "levels": [
                {"price": "101", "quantity": "100"},
                {"price": "100", "quantity": "200"},
                {"price": "99", "quantity": "350"},
            ],
            "cumulative": False,
        },
    )
    assert r_elas.status_code == 200
    assert r_elas.json()["loglog_elasticity"]["n"] == 3

    # POST /auction
    r_auc = client.post(
        "/auction",
        json={
            "bids": [
                {"bidder_id": "A", "price": "101", "quantity": "300"},
                {"bidder_id": "B", "price": "100", "quantity": "400"},
            ],
            "size": "500",
        },
    )
    assert r_auc.status_code == 200
    assert r_auc.json()["total_allocated"] == "500.0000000000"

    # Typed domain error -> HTTP 422 canonical error envelope
    r_err = client.post(
        "/price",
        json={"term_sheet": ts, "settlement": "2030-01-01", "yield": "0.07"},
    )
    assert r_err.status_code == 422
    assert r_err.json()["error"]["code"] == "SETTLEMENT_ON_OR_AFTER_MATURITY"

    # Schema validation error (float money) -> HTTP 422 canonical error envelope
    r_flt = client.post(
        "/price",
        json={"term_sheet": {**ts, "coupon_rate": 0.075}, "settlement": "2026-12-07", "yield": "0.07"},
    )
    assert r_flt.status_code == 422
    assert "error" in r_flt.json()
