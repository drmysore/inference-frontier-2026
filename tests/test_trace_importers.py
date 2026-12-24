"""Unit and integration tests for Mooncake & Azure public trace format importers."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import time

import pytest
import torch

from inference_frontier.pd_scheduler import ServingResult
from inference_frontier.trace_importers import (
    MOONCAKE_BLOCK_SIZE,
    compute_mooncake_prefix_reuse,
    decode_mooncake_prefix_hash,
    detect_trace_format,
    encode_mooncake_prefix_hash,
    generate_synthetic_azure_csv,
    generate_synthetic_mooncake_jsonl,
    load_azure_trace,
    load_imported_trace,
    load_mooncake_trace,
    replay_mooncake_blocks,
    run_benchmark,
)
from inference_frontier.traces import (
    TraceRecord,
    load_trace,
    replay_pd_serving,
    save_trace,
    summarize_trace,
)


@pytest.fixture(autouse=True)
def _single_thread_torch() -> None:
    torch.set_num_threads(1)


# ---------------------------------------------------------------------------
# Format detection & unified importer
# ---------------------------------------------------------------------------


def test_detect_trace_format_all_schemas_independent_of_suffix(tmp_path: Path) -> None:
    mc = tmp_path / "m.data"
    mc.write_text(
        '\ufeff\n{"timestamp": 10, "input_length": 600, "output_length": 12, "hash_ids": [1, 2]}\n',
        encoding="utf-8",
    )
    assert detect_trace_format(mc) == "mooncake_jsonl"

    az = tmp_path / "a.txt"
    az.write_text(
        "\nTIMESTAMP,ContextTokens,GeneratedTokens\n2024-05-10 00:00:00+00:00,512,16\n",
        encoding="utf-8-sig",
    )
    assert detect_trace_format(az) == "azure_csv"

    canonical_recs = [TraceRecord(0.0, "s0", "p0", 128, 16, [[0, 1]])]
    cj = tmp_path / "c_json.log"
    save_trace(canonical_recs, cj, fmt="jsonl")
    assert detect_trace_format(cj) == "canonical_jsonl"
    assert load_imported_trace(cj) == canonical_recs

    cc = tmp_path / "c_csv.raw"
    save_trace(canonical_recs, cc, fmt="csv")
    assert detect_trace_format(cc) == "canonical_csv"
    assert load_imported_trace(cc) == load_trace(cc, fmt="csv")


def test_detect_trace_format_errors(tmp_path: Path) -> None:
    empty = tmp_path / "empty.txt"
    empty.write_text("   \n\n", encoding="utf-8")
    with pytest.raises(ValueError, match="empty file"):
        detect_trace_format(empty)

    bad_json = tmp_path / "bad.jsonl"
    bad_json.write_text("{not-json}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="malformed JSON"):
        detect_trace_format(bad_json)

    unknown_json = tmp_path / "unknown.data"
    unknown_json.write_text('{"foo": 1, "bar": 2}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="unrecognized JSONL schema"):
        detect_trace_format(unknown_json)

    json_list = tmp_path / "list.jsonl"
    json_list.write_text("[1, 2, 3]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="expected JSON object"):
        detect_trace_format(json_list)

    unknown_csv = tmp_path / "unknown.csv"
    unknown_csv.write_text("time,in,out\n1,2,3\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unrecognized CSV header"):
        detect_trace_format(unknown_csv)

    with pytest.raises(ValueError, match="Unsupported import format"):
        load_imported_trace(unknown_csv, fmt="parquet")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Mooncake FAST'25 JSONL importer
# ---------------------------------------------------------------------------


def test_mooncake_prefix_hash_codec() -> None:
    assert encode_mooncake_prefix_hash([]) == ""
    assert decode_mooncake_prefix_hash("") == ()
    encoded = encode_mooncake_prefix_hash([46, 47, 2353])
    assert encoded == "mc:46,47,2353"
    assert decode_mooncake_prefix_hash(encoded) == (46, 47, 2353)

    with pytest.raises(ValueError, match="integer"):
        encode_mooncake_prefix_hash([True])  # type: ignore[list-item]
    with pytest.raises(ValueError, match=">= 0"):
        encode_mooncake_prefix_hash([-1])
    for bad in ("46,47", "mc:", "mc:1,,2", "mc:1,-2", "mc:1, 2", "mc:abc"):
        with pytest.raises(ValueError):
            decode_mooncake_prefix_hash(bad)


def test_load_mooncake_trace_valid_modes_and_normalization(tmp_path: Path) -> None:
    path = tmp_path / "mc.jsonl"
    rows = [
        {
            "timestamp": 27482,
            "input_length": 6955,
            "output_length": 52,
            "hash_ids": [46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 2353, 2354],
        },
        {
            "timestamp": 30535,
            "input_length": 6472,
            "output_length": 26,
            "hash_ids": [46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 2366],
            "session_id": "sess-custom",
        },
    ]
    path.write_text("\n" + "\n".join(json.dumps(r) for r in rows) + "\n\n", encoding="utf-8")

    full = load_mooncake_trace(path, validate_block_count=True)
    assert len(full) == 2
    assert full[0].timestamp_ms == 27482.0
    assert full[0].session_id == "mooncake-req-000000"
    assert full[1].session_id == "sess-custom"
    assert full[0].prompt_tokens == 6955
    assert full[0].output_tokens == 52
    assert decode_mooncake_prefix_hash(full[0].prefix_hash) == tuple(rows[0]["hash_ids"])

    norm = load_mooncake_trace(path, normalize_timestamps=True, prefix_mode="leading", prefix_blocks=12)
    assert norm[0].timestamp_ms == 0.0
    assert norm[1].timestamp_ms == pytest.approx(3053.0)
    assert norm[0].prefix_hash == norm[1].prefix_hash
    assert decode_mooncake_prefix_hash(norm[0].prefix_hash) == tuple(range(46, 58))

    # Leading-block replay via traces.replay_pd_serving yields exact 12 * 512 = 6144 hit on req 2.
    res_lead = replay_pd_serving(
        norm,
        mode="disagg_kv_aware",
        num_prefill_workers=1,
        num_decode_workers=1,
        shared_prefix_tokens=12 * MOONCAKE_BLOCK_SIZE,
        max_cache_tokens=32768,
    )
    assert res_lead.prefix_hit_rate == pytest.approx(6144 / (6955 + 6472), abs=1e-9)

    # Full opaque prefix_hash diverges at the tail, yielding 0% hit in replay_pd_serving
    # while replay_mooncake_blocks recovers the exact 12-block prefix hit.
    res_full = replay_pd_serving(
        full, mode="disagg_kv_aware", num_prefill_workers=1, num_decode_workers=1, max_cache_tokens=32768
    )
    res_blocks = replay_mooncake_blocks(
        full, mode="disagg_kv_aware", num_prefill_workers=1, num_decode_workers=1, max_cache_tokens=32768
    )
    assert res_full.prefix_hit_rate == 0.0
    assert res_blocks.prefix_hit_rate == pytest.approx(6144 / (6955 + 6472), abs=1e-9)

    reuse = compute_mooncake_prefix_reuse(full)
    assert reuse["matched_prefix_tokens"] == 6144
    assert reuse["prefix_hit_rate"] == pytest.approx(6144 / (6955 + 6472), abs=1e-9)
    assert reuse["shared_prefix_req_frac"] == pytest.approx(0.5)


def test_load_mooncake_trace_malformed_and_zero_tokens(tmp_path: Path) -> None:
    cases = [
        ("{bad\n", "malformed JSON"),
        ("[1,2]\n", "expected JSON object"),
        ('{"timestamp": NaN, "input_length": 10, "output_length": 1, "hash_ids": [1]}\n', "malformed JSON"),
        ('{"timestamp": 0, "input_length": 10, "output_length": 1}\n', "missing required Mooncake field"),
        ('{"timestamp": -1, "input_length": 10, "output_length": 1, "hash_ids": [1]}\n', "timestamp must be >= 0"),
        ('{"timestamp": true, "input_length": 10, "output_length": 1, "hash_ids": [1]}\n', "timestamp must be a number"),
        ('{"timestamp": 0, "input_length": 10.5, "output_length": 1, "hash_ids": [1]}\n', "input_length must be an integer"),
        ('{"timestamp": 0, "input_length": 10, "output_length": 1, "hash_ids": "1"}\n', "hash_ids must be a list"),
        ('{"timestamp": 0, "input_length": 10, "output_length": 1, "hash_ids": [true]}\n', "hash_ids\\[0\\] must be an integer"),
        ('{"timestamp": 0, "input_length": 10, "output_length": 1, "hash_ids": [-3]}\n', "hash_ids\\[0\\] must be >= 0"),
        ('{"timestamp": 0, "input_length": 10, "output_length": 1, "hash_ids": [1], "session_id": ""}\n', "session_id must be non-empty"),
        ('{"timestamp": 0, "input_length": 0, "output_length": 1, "hash_ids": []}\n', "input_length must be >= 1"),
        ('{"timestamp": 0, "input_length": 10, "output_length": 0, "hash_ids": [1]}\n', "output_length must be >= 1"),
    ]
    for idx, (content, pattern) in enumerate(cases):
        bad = tmp_path / f"mc_bad_{idx}.jsonl"
        bad.write_text(content, encoding="utf-8")
        with pytest.raises(ValueError, match=pattern):
            load_mooncake_trace(bad)

    mismatch = tmp_path / "mc_mismatch.jsonl"
    mismatch.write_text('{"timestamp": 0, "input_length": 1025, "output_length": 4, "hash_ids": [1, 2]}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="expected 3 block hash"):
        load_mooncake_trace(mismatch, validate_block_count=True)

    # zero_token_policy='skip' drops zero-token rows but still rejects malformed hash_ids on them.
    mixed = tmp_path / "mc_zero.jsonl"
    mixed.write_text(
        '{"timestamp": 0, "input_length": 100, "output_length": 0, "hash_ids": [1]}\n'
        '{"timestamp": 5, "input_length": 100, "output_length": 4, "hash_ids": [1]}\n',
        encoding="utf-8",
    )
    recs = load_mooncake_trace(mixed, zero_token_policy="skip")
    assert len(recs) == 1
    assert recs[0].timestamp_ms == 5.0

    bad_zero = tmp_path / "mc_bad_zero.jsonl"
    bad_zero.write_text('{"timestamp": 0, "input_length": 100, "output_length": 0, "hash_ids": "oops"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="hash_ids must be a list"):
        load_mooncake_trace(bad_zero, zero_token_policy="skip")

    with pytest.raises(ValueError, match="prefix_mode"):
        load_mooncake_trace(mixed, prefix_mode="middle")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="prefix_blocks"):
        load_mooncake_trace(mixed, prefix_blocks=0)
    with pytest.raises(ValueError, match="block_size"):
        load_mooncake_trace(mixed, block_size=False)  # type: ignore[arg-type]


def test_compute_mooncake_prefix_reuse_edge_cases() -> None:
    assert compute_mooncake_prefix_reuse([])["prefix_hit_rate"] == 0.0
    # Request 2 shares blocks [1, 2] with request 1, but partial trailing block is capped to prompt_tokens.
    recs = [
        TraceRecord(0.0, "s0", "mc:1,2", 1024, 8),
        TraceRecord(5.0, "s1", "mc:1,2", 600, 8),
    ]
    reuse = compute_mooncake_prefix_reuse(recs, block_size=512)
    assert reuse["matched_prefix_tokens"] == 600
    assert reuse["total_prompt_tokens"] == 1624


# ---------------------------------------------------------------------------
# Azure LLM Inference CSV importer
# ---------------------------------------------------------------------------


def test_load_azure_trace_3col_timestamps_and_reordering(tmp_path: Path) -> None:
    path = tmp_path / "az.csv"
    path.write_text(
        "TIMESTAMP,ContextTokens,GeneratedTokens,ExtraIgnored\n"
        "2023-11-16 18:15:00.5000000+00:00,1500,13,meta-a\n"
        "2023-11-16 20:15:00+02:00,1020,129,meta-b\n"
        "2023-11-16T18:15:01.250Z,800,64,meta-c\n",
        encoding="utf-8",
    )
    recs = load_azure_trace(path)
    assert len(recs) == 3
    # Row 2 (20:15+02:00 == 18:15:00Z) is earliest and rebases to 0.0 ms.
    assert recs[1].timestamp_ms == pytest.approx(0.0)
    assert recs[0].timestamp_ms == pytest.approx(500.0)
    assert recs[2].timestamp_ms == pytest.approx(1250.0)
    assert recs[0].session_id != recs[1].session_id
    assert all(r.prefix_hash == "" for r in recs)

    # All-naive timestamps are allowed consistently.
    naive = tmp_path / "az_naive.csv"
    naive.write_text(
        "TIMESTAMP,ContextTokens,GeneratedTokens\n"
        "2023-11-16 18:15:00.0000000,100,10\n"
        "2023-11-16 18:15:00.1255000,200,20\n",
        encoding="utf-8",
    )
    naive_recs = load_azure_trace(naive)
    assert naive_recs[0].timestamp_ms == pytest.approx(0.0)
    assert naive_recs[1].timestamp_ms == pytest.approx(125.5)

    # Header-only CSV returns empty list.
    empty = tmp_path / "az_empty.csv"
    empty.write_text("TIMESTAMP,ContextTokens,GeneratedTokens\n", encoding="utf-8")
    assert load_azure_trace(empty) == []


def test_load_azure_trace_optional_columns_and_zero_policy(tmp_path: Path) -> None:
    path = tmp_path / "az_opt.csv"
    path.write_text(
        "TIMESTAMP,ContextTokens,GeneratedTokens,ConversationId,PrefixHash\n"
        "2024-05-10 00:00:00+00:00,1000,50,conv-1,sys-a\n"
        "2024-05-10 00:00:00.200+00:00,1200,0,conv-2,sys-a\n"
        "2024-05-10 00:00:00.400+00:00,900,30,conv-1,\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="GeneratedTokens must be >= 1"):
        load_azure_trace(path)

    recs = load_azure_trace(path, zero_token_policy="skip")
    assert len(recs) == 2
    assert recs[0].session_id == "conv-1"
    assert recs[0].prefix_hash == "sys-a"
    assert recs[1].prefix_hash == ""

    # session_as_prefix maps session column to prefix_hash only when explicitly requested.
    sess_only = tmp_path / "az_sess.csv"
    sess_only.write_text(
        "TIMESTAMP,ContextTokens,GeneratedTokens,SessionId\n"
        "2024-05-10 00:00:00+00:00,512,16,s1\n"
        "2024-05-10 00:00:00.100+00:00,512,16,s1\n",
        encoding="utf-8",
    )
    assert load_azure_trace(sess_only)[0].prefix_hash == ""
    assert load_azure_trace(sess_only, session_as_prefix=True)[0].prefix_hash == "sess:s1"


def test_load_azure_trace_malformed_rows(tmp_path: Path) -> None:
    hdr = "TIMESTAMP,ContextTokens,GeneratedTokens\n"
    cases = [
        ("", "empty or missing header"),
        ("TIMESTAMP,ContextTokens\n2024-05-10 00:00:00+00:00,10\n", "missing required Azure CSV column"),
        ("TIMESTAMP,TIMESTAMP,ContextTokens,GeneratedTokens\n", "duplicate CSV header"),
        ("TIMESTAMP,ContextTokens,GeneratedTokens,SessionId,session_id\n", "ambiguous optional session"),
        (hdr + "2024-05-10 00:00:00+00:00,10,5,extra\n", "unexpected extra CSV column"),
        (hdr + "2024-05-10,10,5\n", "date and time components"),
        (hdr + "not-a-timestamp,10,5\n", "malformed ISO-8601"),
        (hdr + ",10,5\n", "TIMESTAMP is missing or empty"),
        (hdr + "2024-05-10 00:00:00+00:00,10.5,5\n", "ContextTokens must be an integer"),
        (hdr + "2024-05-10 00:00:00+00:00,-1,5\n", "ContextTokens must be >= 0"),
        (hdr + "2024-05-10 00:00:00+00:00,10,\n", "GeneratedTokens is missing or empty"),
        (hdr + "2024-05-10 00:00:00,10,5\n2024-05-10 00:00:01+00:00,10,5\n", "mixed timezone-aware and naive"),
        ("TIMESTAMP,ContextTokens,GeneratedTokens,SessionId\n2024-05-10 00:00:00+00:00,10,5,\n", "SessionId is missing or empty"),
    ]
    for idx, (content, pattern) in enumerate(cases):
        bad = tmp_path / f"az_bad_{idx}.csv"
        bad.write_text(content, encoding="utf-8")
        with pytest.raises(ValueError, match=pattern):
            load_azure_trace(bad)


# ---------------------------------------------------------------------------
# Synthetic schema-faithful fixtures & benchmark
# ---------------------------------------------------------------------------


def test_synthetic_mooncake_fixture_schema_and_determinism(tmp_path: Path) -> None:
    p1 = generate_synthetic_mooncake_jsonl(tmp_path / "m1.jsonl", num_requests=256, workload="toolagent", seed=7)
    p2 = generate_synthetic_mooncake_jsonl(tmp_path / "m2.jsonl", num_requests=256, workload="toolagent", seed=7)
    assert p1.read_text(encoding="utf-8") == p2.read_text(encoding="utf-8")
    assert detect_trace_format(p1) == "mooncake_jsonl"

    lines = [json.loads(line) for line in p1.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 256
    for row in lines:
        assert set(row.keys()) == {"timestamp", "input_length", "output_length", "hash_ids"}
        assert len(row["hash_ids"]) == math.ceil(row["input_length"] / MOONCAKE_BLOCK_SIZE)

    recs = load_mooncake_trace(p1, validate_block_count=True)
    stats = summarize_trace(recs)
    assert stats["iat_cv"] > 1.2
    assert compute_mooncake_prefix_reuse(recs)["prefix_hit_rate"] > 0.2

    empty = generate_synthetic_mooncake_jsonl(tmp_path / "m_empty.jsonl", num_requests=0)
    assert load_mooncake_trace(empty) == []


def test_synthetic_azure_fixture_schema_monotonicity_and_profiles(tmp_path: Path) -> None:
    code_p = generate_synthetic_azure_csv(tmp_path / "az_code.csv", num_requests=256, workload="code", seed=5)
    conv_p = generate_synthetic_azure_csv(tmp_path / "az_conv.csv", num_requests=256, workload="conversation", seed=5)
    opt_p = generate_synthetic_azure_csv(
        tmp_path / "az_opt.csv", num_requests=256, workload="conversation", include_optional_columns=True, seed=5
    )

    assert detect_trace_format(code_p) == "azure_csv"
    assert detect_trace_format(opt_p) == "azure_csv"

    with code_p.open("r", encoding="utf-8", newline="") as fh:
        assert next(csv.reader(fh)) == ["TIMESTAMP", "ContextTokens", "GeneratedTokens"]
    with opt_p.open("r", encoding="utf-8", newline="") as fh:
        assert next(csv.reader(fh)) == ["TIMESTAMP", "ContextTokens", "GeneratedTokens", "SessionId", "PrefixHash"]

    code_recs = load_azure_trace(code_p)
    conv_recs = load_azure_trace(conv_p)
    opt_recs = load_azure_trace(opt_p)

    # Timestamps must be monotonically non-decreasing in file order.
    for recs in (code_recs, conv_recs, opt_recs):
        assert all(a.timestamp_ms <= b.timestamp_ms for a, b in zip(recs, recs[1:]))

    code_stats = summarize_trace(code_recs)
    conv_stats = summarize_trace(conv_recs)
    assert code_stats["iat_cv"] > 1.2
    assert conv_stats["output_p50"] > code_stats["output_p50"] * 3.0
    assert code_stats["shared_prefix_req_frac"] == 0.0
    assert summarize_trace(opt_recs)["shared_prefix_req_frac"] > 0.5
    assert [
        (r.timestamp_ms, r.prompt_tokens, r.output_tokens) for r in conv_recs
    ] == [(r.timestamp_ms, r.prompt_tokens, r.output_tokens) for r in opt_recs]

    res = replay_pd_serving(conv_recs, mode="disagg_kv_aware", num_prefill_workers=2, num_decode_workers=2)
    assert isinstance(res, ServingResult)
    assert res.prefix_hit_rate == 0.0

    empty = generate_synthetic_azure_csv(tmp_path / "az_empty.csv", num_requests=0)
    assert load_azure_trace(empty) == []


def test_run_benchmark_markdown_output() -> None:
    t0 = time.perf_counter()
    report = run_benchmark()
    elapsed = time.perf_counter() - t0
    assert elapsed < 30.0
    assert "analytical simulation on synthetic schema-faithful fixtures, not hardware measurement" in report
    assert "\n## " not in report and not report.startswith("## ")
    assert report.startswith("### ")
    assert "mooncake_jsonl" in report
    assert "azure_csv" in report
    assert "IAT CV" in report
    assert "TTFT p50" in report
    assert "TTFT p99" in report
    assert "colocated_rr" in report
    assert "disagg_kv_aware" in report
