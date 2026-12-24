"""Unit and integration tests for JSONL/CSV trace loading, bursty generation, and replay adapters."""

from __future__ import annotations

from pathlib import Path
import time

import numpy as np
import pytest
import torch

from inference_frontier.moe_tiering import (
    TierConfig,
    TieringResult,
    generate_uniform_moe_trace,
    simulate_moe_tiering,
)
from inference_frontier.pd_scheduler import Request, ServingResult, simulate_serving
from inference_frontier.traces import (
    TraceRecord,
    generate_bursty_trace,
    load_trace,
    replay_moe_tiering,
    replay_pd_serving,
    run_benchmark,
    save_trace,
    summarize_trace,
)


@pytest.fixture(autouse=True)
def _single_thread_torch() -> None:
    torch.set_num_threads(1)


# ---------------------------------------------------------------------------
# TraceRecord validation
# ---------------------------------------------------------------------------


def test_trace_record_validation() -> None:
    rec = TraceRecord(
        timestamp_ms=0.0,
        session_id="s0",
        prefix_hash="p0",
        prompt_tokens=128,
        output_tokens=16,
        expert_ids=[[0, 1], [2, 3]],
    )
    assert rec.timestamp_ms == 0.0
    assert rec.expert_ids == [[0, 1], [2, 3]]

    with pytest.raises(ValueError, match="timestamp_ms"):
        TraceRecord(-1.0, "s0", "p0", 16, 4)
    with pytest.raises(ValueError, match="finite"):
        TraceRecord(float("nan"), "s0", "p0", 16, 4)
    with pytest.raises(ValueError, match="timestamp_ms"):
        TraceRecord(True, "s0", "p0", 16, 4)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="session_id"):
        TraceRecord(0.0, "", "p0", 16, 4)
    with pytest.raises(ValueError, match="prompt_tokens"):
        TraceRecord(0.0, "s0", "p0", 0, 4)
    with pytest.raises(ValueError, match="output_tokens"):
        TraceRecord(0.0, "s0", "p0", 16, False)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="expert_ids\\[0\\]"):
        TraceRecord(0.0, "s0", "p0", 16, 4, expert_ids=[1, 2])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="must be >= 0"):
        TraceRecord(0.0, "s0", "p0", 16, 4, expert_ids=[[-1, 2]])
    with pytest.raises(ValueError, match="integer"):
        TraceRecord(0.0, "s0", "p0", 16, 4, expert_ids=[[True, 2]])


# ---------------------------------------------------------------------------
# JSONL & CSV persistence
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ext", [".jsonl", ".csv"])
def test_save_and_load_roundtrip(tmp_path: Path, ext: str) -> None:
    records = [
        TraceRecord(0.0, "tenant-a", "sys-1", 512, 32, [[0, 3], [1, 4]]),
        TraceRecord(12.5, "tenant-b", "", 256, 8, None),
        TraceRecord(40.25, "tenant-c", "sys-1", 1024, 64, []),
    ]
    path = tmp_path / "nested" / f"sample{ext}"
    out = save_trace(records, path)
    assert out == path
    loaded = load_trace(path)
    assert loaded == records

    # Empty trace round-trip.
    empty_path = tmp_path / f"empty{ext}"
    save_trace([], empty_path)
    assert load_trace(empty_path) == []


def test_load_optional_expert_ids_and_blank_lines(tmp_path: Path) -> None:
    jsonl_path = tmp_path / "no_experts.jsonl"
    jsonl_path.write_text(
        '\n{"timestamp_ms": 0, "session_id": "s1", "prefix_hash": "h1", "prompt_tokens": 100, "output_tokens": 10}\n\n'
        '{"timestamp_ms": 5.5, "session_id": "s2", "prefix_hash": "", "prompt_tokens": 200, "output_tokens": 20}\n',
        encoding="utf-8",
    )
    recs = load_trace(jsonl_path)
    assert len(recs) == 2
    assert recs[0].expert_ids is None
    assert recs[1].prefix_hash == ""

    csv_path = tmp_path / "no_experts.csv"
    csv_path.write_text(
        "timestamp_ms,session_id,prefix_hash,prompt_tokens,output_tokens\n"
        "0.0,s1,h1,100,10\n"
        "5.5,s2,,200,20\n",
        encoding="utf-8",
    )
    assert load_trace(csv_path) == recs

    # Explicit fmt overrides unknown suffix; auto rejects unknown suffix.
    raw_path = tmp_path / "trace.data"
    raw_path.write_text(jsonl_path.read_text(encoding="utf-8"), encoding="utf-8")
    assert load_trace(raw_path, fmt="jsonl") == recs
    with pytest.raises(ValueError, match="Cannot infer trace format"):
        load_trace(raw_path)


def test_load_jsonl_malformed_rows(tmp_path: Path) -> None:
    cases = [
        ("{not json}\n", "malformed JSON"),
        ("[1, 2, 3]\n", "expected JSON object"),
        (
            '{"timestamp_ms": NaN, "session_id": "s", "prefix_hash": "p", "prompt_tokens": 8, "output_tokens": 2}\n',
            "malformed JSON",
        ),
        (
            '{"timestamp_ms": 0, "session_id": "s", "prompt_tokens": 8, "output_tokens": 2}\n',
            "missing required field",
        ),
        (
            '{"timestamp_ms": 0, "session_id": "s", "prefix_hash": "p", "prompt_tokens": 8.5, "output_tokens": 2}\n',
            "prompt_tokens must be an integer",
        ),
        (
            '{"timestamp_ms": 0, "session_id": "s", "prefix_hash": "p", "prompt_tokens": 8, "output_tokens": 0}\n',
            "output_tokens must be >= 1",
        ),
        (
            '{"timestamp_ms": 0, "session_id": "s", "prefix_hash": "p", "prompt_tokens": 8, "output_tokens": 2, "expert_ids": [1, 2]}\n',
            "expert_ids\\[0\\]",
        ),
    ]
    for idx, (content, pattern) in enumerate(cases):
        bad = tmp_path / f"bad_{idx}.jsonl"
        bad.write_text(content, encoding="utf-8")
        with pytest.raises(ValueError, match=pattern):
            load_trace(bad)


def test_load_csv_malformed_rows(tmp_path: Path) -> None:
    header = "timestamp_ms,session_id,prefix_hash,prompt_tokens,output_tokens,expert_ids\n"
    cases = [
        ("", "empty or missing header"),
        ("timestamp_ms,session_id\n0,s\n", "missing required CSV column"),
        (header + "0,s,p,10,5,,extra\n", "unexpected extra CSV column"),
        (header + "0,s,p,10\n", "output_tokens is missing or empty"),
        (header + "0,,p,10,5,\n", "session_id must be non-empty"),
        (header + "0,s,p,10.5,5,\n", "prompt_tokens must be an integer"),
        (header + "-2,s,p,10,5,\n", "timestamp_ms must be finite and >= 0.0"),
        (header + '0,s,p,10,5,"[bad"\n', "malformed expert_ids JSON"),
        (header + '0,s,p,10,5,"[1,2]"\n', "expert_ids\\[0\\]"),
    ]
    for idx, (content, pattern) in enumerate(cases):
        bad = tmp_path / f"bad_{idx}.csv"
        bad.write_text(content, encoding="utf-8")
        with pytest.raises(ValueError, match=pattern):
            load_trace(bad)


# ---------------------------------------------------------------------------
# Bursty synthetic generator
# ---------------------------------------------------------------------------


def test_generate_bursty_trace_properties_and_determinism() -> None:
    t1 = generate_bursty_trace(num_requests=256, arrival_process="mmbp", expert_tokens_per_request=4, seed=7)
    t2 = generate_bursty_trace(num_requests=256, arrival_process="mmbp", expert_tokens_per_request=4, seed=7)
    assert t1 == t2

    poisson = generate_bursty_trace(
        num_requests=512,
        arrival_process="poisson",
        mean_arrival_rate_rps=20.0,
        include_expert_ids=False,
        seed=11,
    )
    mmbp = generate_bursty_trace(
        num_requests=512,
        arrival_process="mmbp",
        mean_arrival_rate_rps=20.0,
        burst_rate_multiplier=6.0,
        burst_mean_stay_reqs=16.0,
        idle_mean_stay_reqs=8.0,
        include_expert_ids=False,
        seed=11,
    )

    p_stats = summarize_trace(poisson)
    m_stats = summarize_trace(mmbp)

    assert p_stats["iat_cv"] == pytest.approx(1.0, abs=0.25)
    assert m_stats["iat_cv"] > p_stats["iat_cv"] + 0.25
    assert m_stats["iat_cv"] > 1.25
    assert m_stats["iat_mean_ms"] == pytest.approx(50.0, rel=0.25)

    # Heavy-tailed right skew and cross-tenant shared system prompts.
    assert m_stats["prompt_p95"] > m_stats["prompt_p50"] * 1.5
    assert m_stats["output_p95"] > m_stats["output_p50"] * 2.0
    assert m_stats["shared_prefix_req_frac"] > 0.6

    prefix_to_tenants: dict[str, set[str]] = {}
    for rec in mmbp:
        prefix_to_tenants.setdefault(rec.prefix_hash, set()).add(rec.session_id)
    assert any(len(tenants) >= 3 for tenants in prefix_to_tenants.values())

    # Temporal Markov burstiness in expert IDs vs. uniform random baseline.
    bursty_experts = [step for rec in t1 for step in (rec.expert_ids or [])]
    uniform_experts = generate_uniform_moe_trace(num_tokens=len(bursty_experts), num_experts=384, active_k=6, seed=7)

    def _mean_adj_overlap(steps: list[list[int]]) -> float:
        overlaps = [len(set(a) & set(b)) for a, b in zip(steps, steps[1:])]
        return float(np.mean(overlaps))

    assert _mean_adj_overlap(bursty_experts) > _mean_adj_overlap(uniform_experts) + 0.5


def test_generate_bursty_trace_validation_and_empty() -> None:
    assert generate_bursty_trace(num_requests=0) == []
    with pytest.raises(ValueError, match="arrival_process"):
        generate_bursty_trace(arrival_process="burst")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="burst_rate_multiplier"):
        generate_bursty_trace(burst_rate_multiplier=0.5)
    with pytest.raises(ValueError, match="num_shared_prefixes"):
        generate_bursty_trace(num_shared_prefixes=0, shared_prefix_prob=0.5)
    with pytest.raises(ValueError, match="regime_stay_prob"):
        generate_bursty_trace(regime_stay_prob=1.5)


# ---------------------------------------------------------------------------
# Replay adapters & benchmark
# ---------------------------------------------------------------------------


def test_replay_pd_serving_matches_direct_simulator() -> None:
    records = [
        TraceRecord(20.0, "t1", "sys-a", 1024, 32),
        TraceRecord(0.0, "t0", "sys-a", 1024, 32),
        TraceRecord(40.0, "t2", "sys-b", 1024, 32),
        TraceRecord(60.0, "t3", "sys-a", 1024, 32),
    ]
    ordered = sorted(records, key=lambda r: r.timestamp_ms)
    direct_reqs = [
        Request(
            req_id=i,
            arrival_ms=r.timestamp_ms,
            prompt_tokens=r.prompt_tokens,
            output_tokens=r.output_tokens,
            shared_prefix_id=r.prefix_hash,
        )
        for i, r in enumerate(ordered)
    ]

    for mode in ("colocated_rr", "disagg_kv_aware"):
        replayed = replay_pd_serving(records, mode=mode, num_prefill_workers=2, num_decode_workers=2)
        direct = simulate_serving(direct_reqs, mode=mode, num_prefill_workers=2, num_decode_workers=2)
        assert isinstance(replayed, ServingResult)
        assert replayed == direct

    # Empty trace.
    empty = replay_pd_serving([], mode="disagg_kv_aware")
    assert empty.num_requests == 0
    assert empty.throughput_tok_s == 0.0

    # Fixed shared_prefix_tokens produces exact system-prompt reuse across varying lengths.
    varied = [
        TraceRecord(0.0, "t0", "sys-shared", 1000, 16),
        TraceRecord(5.0, "t1", "sys-shared", 2000, 16),
    ]
    res_fixed = replay_pd_serving(
        varied, mode="disagg_kv_aware", num_prefill_workers=1, num_decode_workers=1, shared_prefix_tokens=500
    )
    assert res_fixed.prefix_hit_rate == pytest.approx(500 / 3000, abs=1e-9)

    # Empty prefix_hash yields zero prefix reuse.
    unshared = [
        TraceRecord(0.0, "t0", "", 512, 16),
        TraceRecord(5.0, "t1", "", 512, 16),
    ]
    assert replay_pd_serving(unshared, mode="disagg_kv_aware", num_prefill_workers=1, num_decode_workers=1).prefix_hit_rate == 0.0

    with pytest.raises(ValueError, match="shared_prefix_tokens"):
        replay_pd_serving(unshared, shared_prefix_tokens=-1)


@pytest.mark.parametrize("policy", ["lru", "lfu", "frequency_prefetch"])
def test_replay_moe_tiering_matches_direct_simulator(policy: str) -> None:
    cfg = TierConfig(num_experts=64, active_k=4, gpu_slots=8, ram_slots=16)
    rec_late = TraceRecord(10.0, "t1", "p1", 64, 2, [[10, 11, 12, 13], [10, 11, 12, 14]])
    rec_early = TraceRecord(0.0, "t0", "p0", 64, 2, [[0, 1, 2, 3], [0, 1, 2, 4]])

    replayed = replay_moe_tiering([rec_late, rec_early], config=cfg, policy=policy)
    direct = simulate_moe_tiering(
        [[0, 1, 2, 3], [0, 1, 2, 4], [10, 11, 12, 13], [10, 11, 12, 14]],
        config=cfg,
        policy=policy,
    )
    assert isinstance(replayed, TieringResult)
    assert replayed == direct


def test_replay_moe_tiering_empty_and_missing_experts() -> None:
    cfg = TierConfig(num_experts=32, active_k=2, gpu_slots=4, ram_slots=8)
    empty = replay_moe_tiering([], config=cfg, policy="lru")
    assert empty.num_tokens == 0
    assert empty.tokens_per_sec == 0.0

    with pytest.raises(ValueError, match="missing expert_ids"):
        replay_moe_tiering([TraceRecord(0.0, "t0", "p0", 32, 4, None)], config=cfg, policy="lru")


def test_run_benchmark_markdown_output() -> None:
    t0 = time.perf_counter()
    report = run_benchmark()
    elapsed = time.perf_counter() - t0
    assert elapsed < 30.0
    assert "analytical simulation, not hardware measurement" in report
    assert "colocated_rr" in report
    assert "disagg_kv_aware" in report
    assert "lru" in report
    assert "lfu" in report
    assert "frequency_prefetch" in report
