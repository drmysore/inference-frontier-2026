"""Unit and integration tests for the chunked prefill & SLO admission simulator."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch

from inference_frontier.hw_sim import HARDWARE_PRESETS, MODEL_PRESETS
from inference_frontier.slo_scheduler import (
    SchedulerConfig,
    SLORequest,
    build_gpu_profile,
    estimate_iteration_ms,
    generate_bursty_workload,
    run_benchmark,
    simulate_slo_scheduling,
)


@pytest.fixture(autouse=True)
def _single_thread_torch() -> None:
    torch.set_num_threads(1)


@dataclass(frozen=True)
class _DummyTraceRecord:
    timestamp_ms: float
    session_id: str
    prefix_hash: str
    prompt_tokens: int
    output_tokens: int


def test_gpu_profile_reuses_hw_sim_presets() -> None:
    profile = build_gpu_profile(hw="h200", model="qwen3_32b", precision="fp8")
    assert profile.hw == HARDWARE_PRESETS["h200"]
    assert profile.model == MODEL_PRESETS["qwen3_32b"]
    assert profile.fits_in_hbm is True
    assert profile.weights_gb == pytest.approx(32.8, abs=1e-9)
    assert profile.max_kv_tokens > 500_000

    # H200 lacks native FP4 Tensor Cores; compute falls back to FP8.
    fp4_profile = build_gpu_profile(hw="h200", model="qwen3_32b", precision="fp4")
    assert fp4_profile.native_compute_supported is False
    assert fp4_profile.compute_precision_used == "fp8"


def test_iteration_cost_models_kv_reread_and_chunk_size() -> None:
    profile = build_gpu_profile(hw="h200", model="qwen3_32b", precision="fp8")
    t_dec = estimate_iteration_ms(profile, [], [1024] * 16)
    t_256 = estimate_iteration_ms(profile, [(256, 0)], [1024] * 16)
    t_512 = estimate_iteration_ms(profile, [(512, 0)], [1024] * 16)
    t_1024 = estimate_iteration_ms(profile, [(1024, 0)], [1024] * 16)
    t_4096 = estimate_iteration_ms(profile, [(4096, 0)], [1024] * 16)
    assert t_dec < t_256 < t_512 < t_1024 < t_4096
    assert t_4096 > 200.0

    # Same 512-token chunk costs strictly more when attending over a 4096-token prior KV.
    t_512_prior = estimate_iteration_ms(profile, [(512, 4096)], [1024] * 16)
    assert t_512_prior > t_512


def test_accepts_duck_typed_trace_records() -> None:
    records = [
        _DummyTraceRecord(0.0, "s0", "p0", 256, 16),
        SimpleNamespace(
            timestamp_ms=10.0,
            session_id="s1",
            prefix_hash="p1",
            prompt_tokens=128,
            output_tokens=8,
            priority=1,
            slo_ttft_ms=500.0,
            slo_tpot_ms=50.0,
        ),
    ]
    for policy in ("fcfs_unchunked", "sarathi_chunked", "slo_admit_chunked"):
        res = simulate_slo_scheduling(records, policy=policy, token_budget=256)
        assert res.total_requests == 2
        assert res.completed_requests + res.shed_requests == 2
        assert res.simulation_tag == "analytical_discrete_event_simulation"


def test_edge_cases_and_validation() -> None:
    empty = simulate_slo_scheduling([], policy="slo_admit_chunked")
    assert empty.total_requests == 0
    assert empty.goodput_req_s == 0.0
    assert empty.shed_pct == 0.0

    single = [SLORequest(100.0, "s0", "p0", prompt_tokens=1, output_tokens=1)]
    res = simulate_slo_scheduling(single, policy="fcfs_unchunked")
    assert res.completed_requests == 1
    assert res.good_requests == 1
    assert res.tpot_p50_ms == 0.0
    assert res.tpot_p99_ms == 0.0

    # Oversized prompt that exceeds KV capacity is shed cleanly without looping.
    tiny_kv = SchedulerConfig(kv_cache_capacity_tokens=512)
    oversized = [SLORequest(0.0, "s0", "p0", prompt_tokens=1024, output_tokens=32)]
    res_ov = simulate_slo_scheduling(oversized, policy="slo_admit_chunked", config=tiny_kv)
    assert res_ov.shed_requests == 1
    assert res_ov.completed_requests == 0

    with pytest.raises(ValueError):
        simulate_slo_scheduling(single, policy="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        simulate_slo_scheduling(single, policy="sarathi_chunked", token_budget=0)
    with pytest.raises(ValueError):
        simulate_slo_scheduling([SLORequest(0.0, "s0", "p0", prompt_tokens=0, output_tokens=4)])
    with pytest.raises(ValueError):
        simulate_slo_scheduling(
            single,
            config=SchedulerConfig(hw_key="consumer_rtx_12gb_nvme", model_key="llama3_70b", precision="bf16"),
        )


def test_chunking_eliminates_decode_stall_from_long_prompt() -> None:
    # Two short decodes start at t=0; a 6144-token prompt arrives mid-decode at t=50ms.
    wl = [
        SLORequest(0.0, "s0", "p0", prompt_tokens=128, output_tokens=40, priority=1, slo_ttft_ms=600.0, slo_tpot_ms=45.0),
        SLORequest(0.0, "s1", "p1", prompt_tokens=128, output_tokens=40, priority=1, slo_ttft_ms=600.0, slo_tpot_ms=45.0),
        SLORequest(50.0, "s2", "p2", prompt_tokens=6144, output_tokens=20, priority=0, slo_ttft_ms=1500.0, slo_tpot_ms=45.0),
    ]
    fcfs = simulate_slo_scheduling(wl, policy="fcfs_unchunked")
    s256 = simulate_slo_scheduling(wl, policy="sarathi_chunked", token_budget=256)
    s512 = simulate_slo_scheduling(wl, policy="sarathi_chunked", token_budget=512)
    s1024 = simulate_slo_scheduling(wl, policy="sarathi_chunked", token_budget=1024)

    assert fcfs.tpot_p99_ms > 200.0
    assert s256.tpot_p99_ms < s512.tpot_p99_ms < s1024.tpot_p99_ms < fcfs.tpot_p99_ms
    assert s512.tpot_p99_ms < 45.0
    assert s1024.tpot_p99_ms > 45.0


def test_overload_invariants_and_admission_beats_sarathi_and_fcfs() -> None:
    cfg = SchedulerConfig()
    wl = generate_bursty_workload(load_level="overload", duration_ms=15_000.0, seed=2026)

    fcfs = simulate_slo_scheduling(wl, policy="fcfs_unchunked", config=cfg)
    sarathi = simulate_slo_scheduling(wl, policy="sarathi_chunked", config=cfg, token_budget=512)
    slo = simulate_slo_scheduling(wl, policy="slo_admit_chunked", config=cfg, token_budget=512)

    for res in (fcfs, sarathi, slo):
        assert res.completed_requests + res.shed_requests == res.total_requests
        assert res.shed_early_requests + res.shed_expired_requests == res.shed_requests
        assert res.good_requests <= min(res.ttft_met_requests, res.tpot_met_requests) <= res.completed_requests
        assert 0.0 <= res.goodput_req_s <= res.total_req_s

    assert slo.shed_requests > 0
    assert slo.goodput_req_s > sarathi.goodput_req_s * 3.0
    assert sarathi.goodput_req_s > fcfs.goodput_req_s * 3.0
    assert slo.high_prio_goodput_pct == 100.0
    assert sarathi.tpot_met_requests == sarathi.total_requests
    assert slo.peak_kv_tokens < fcfs.peak_kv_tokens


def test_uniform_priority_early_shedding_prevents_collapse() -> None:
    cfg = SchedulerConfig()
    base = generate_bursty_workload(load_level="overload", duration_ms=15_000.0, seed=2026)
    uniform_wl = [
        SLORequest(
            timestamp_ms=r.timestamp_ms,
            session_id=r.session_id,
            prefix_hash=r.prefix_hash,
            prompt_tokens=r.prompt_tokens,
            output_tokens=r.output_tokens,
            priority=0,
            slo_ttft_ms=1200.0,
            slo_tpot_ms=45.0,
        )
        for r in base
    ]
    sarathi = simulate_slo_scheduling(uniform_wl, policy="sarathi_chunked", config=cfg, token_budget=512)
    slo = simulate_slo_scheduling(uniform_wl, policy="slo_admit_chunked", config=cfg, token_budget=512)

    assert slo.shed_early_requests > 0
    assert slo.goodput_req_s > sarathi.goodput_req_s * 3.0
    assert slo.ttft_p99_ms <= 1200.0


def test_run_benchmark_markdown_output() -> None:
    report = run_benchmark(duration_ms=6_000.0, seed=7)
    assert "Analytical discrete-event simulation, not hardware measurement" in report
    for section in ("`low`", "`medium`", "`overload`"):
        assert section in report
    for label in (
        "FCFS Unchunked",
        "Sarathi Chunked (B=256)",
        "Sarathi Chunked (B=512)",
        "Sarathi Chunked (B=1024)",
        "SLO Admit + Chunked (B=512)",
    ):
        assert label in report
    assert "GPU-hr / 10k good req" in report
