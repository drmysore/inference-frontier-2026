"""Unit and integration tests for the Wave-2 P:D autoscaler and pool rebalancer."""

from __future__ import annotations

import math

import pytest
import torch

from inference_frontier.cost_model import HARDWARE_COST_META
from inference_frontier.pd_autoscaler import (
    DEFAULT_PHASES,
    AutoscalerConfig,
    AutoscalerRequest,
    PhaseSpec,
    compute_oracle_phase_splits,
    estimate_transport_transfer_ms,
    generate_multiphase_trace,
    ideal_pd_split_for_regime,
    run_benchmark,
    simulate_pd_autoscaling,
    trace_records_to_autoscaler_requests,
)
from inference_frontier.slo_scheduler import SLORequest
from inference_frontier.traces import generate_bursty_trace


@pytest.fixture(autouse=True)
def _single_thread_torch() -> None:
    torch.set_num_threads(1)


def _compact_multiphase_trace(seed: int = 7) -> list[AutoscalerRequest]:
    phases = (
        PhaseSpec(
            name="cold_rag",
            num_requests=24,
            mean_arrival_rate_rps=8.0,
            burst_rate_multiplier=2.0,
            prompt_log_mean=8.8,
            prompt_log_sigma=0.2,
            output_log_mean=4.6,
            output_log_sigma=0.2,
            min_prompt_tokens=4096,
            max_prompt_tokens=10240,
            min_output_tokens=64,
            max_output_tokens=192,
            num_tenants=8,
            num_shared_prefixes=0,
            shared_prefix_prob=0.0,
            shared_prefix_tokens=0,
            slo_ttft_ms=1800.0,
            slo_tpot_ms=45.0,
        ),
        PhaseSpec(
            name="multiturn_agent",
            num_requests=28,
            mean_arrival_rate_rps=12.0,
            burst_rate_multiplier=2.0,
            prompt_log_mean=7.4,
            prompt_log_sigma=0.2,
            output_log_mean=5.6,
            output_log_sigma=0.2,
            min_prompt_tokens=512,
            max_prompt_tokens=2048,
            min_output_tokens=160,
            max_output_tokens=384,
            num_tenants=8,
            num_shared_prefixes=2,
            shared_prefix_prob=0.9,
            shared_prefix_tokens=512,
            slo_ttft_ms=1500.0,
            slo_tpot_ms=45.0,
        ),
        PhaseSpec(
            name="low_trough",
            num_requests=18,
            mean_arrival_rate_rps=1.0,
            burst_rate_multiplier=1.2,
            prompt_log_mean=7.0,
            prompt_log_sigma=0.2,
            output_log_mean=4.5,
            output_log_sigma=0.2,
            min_prompt_tokens=512,
            max_prompt_tokens=2048,
            min_output_tokens=48,
            max_output_tokens=128,
            num_tenants=4,
            num_shared_prefixes=2,
            shared_prefix_prob=0.9,
            shared_prefix_tokens=512,
            slo_ttft_ms=1500.0,
            slo_tpot_ms=45.0,
        ),
    )
    return generate_multiphase_trace(phases=phases, seed=seed)


def test_ideal_pd_split_matches_idea8_math() -> None:
    rag_cold = ideal_pd_split_for_regime(20000, 200, total_gpus=8)
    assert rag_cold["mu_p_tok_ms"] == pytest.approx(32.0)
    assert rag_cold["mu_d_tok_ms"] == pytest.approx(16.0 / 21.6)
    assert rag_cold["p_load_ms"] == pytest.approx(625.0)
    assert rag_cold["d_load_ms"] == pytest.approx(270.0)
    assert rag_cold["p_share"] * 100.0 == pytest.approx(69.8, abs=0.1)

    rag_warm = ideal_pd_split_for_regime(10000, 200, total_gpus=8)
    assert rag_warm["p_share"] * 100.0 == pytest.approx(53.6, abs=0.1)

    chat = ideal_pd_split_for_regime(1000, 300, total_gpus=8)
    assert chat["p_share"] * 100.0 == pytest.approx(7.2, abs=0.1)

    reasoning = ideal_pd_split_for_regime(1000, 2000, total_gpus=8)
    assert reasoning["p_share"] * 100.0 == pytest.approx(1.1, abs=0.1)


def test_reuses_traces_slo_cost_and_kv_transfer() -> None:
    full_trace = generate_multiphase_trace(seed=2026)
    assert len(full_trace) == sum(p.num_requests for p in DEFAULT_PHASES) == 1000
    assert {r.phase for r in full_trace} == {p.name for p in DEFAULT_PHASES}

    # Check adapters for TraceRecord and SLORequest.
    recs = generate_bursty_trace(num_requests=10, include_expert_ids=False, seed=3)
    conv_recs = trace_records_to_autoscaler_requests(recs, shared_prefix_tokens=256)
    assert len(conv_recs) == 10
    assert conv_recs[0].shared_prefix_tokens == 256

    slo_reqs = [
        SLORequest(timestamp_ms=float(i * 10), session_id="s0", prefix_hash="p0", prompt_tokens=256, output_tokens=32, slo_ttft_ms=800.0, slo_tpot_ms=40.0)
        for i in range(4)
    ]
    conv_slo = trace_records_to_autoscaler_requests(slo_reqs)
    assert conv_slo[0].slo_ttft_ms == pytest.approx(800.0)
    assert conv_slo[0].slo_tpot_ms == pytest.approx(40.0)

    # Check KV transfer ordering across fabrics reusing kv_transfer.TRANSPORT_PRESETS.
    t_nvlink = estimate_transport_transfer_ms(512.0, "nvlink")
    t_ib = estimate_transport_transfer_ms(512.0, "ib_400g")
    t_roce = estimate_transport_transfer_ms(512.0, "rocev2_100g")
    t_tcp = estimate_transport_transfer_ms(512.0, "tcp_25g")
    assert 0.0 < t_nvlink < t_ib < t_roce < t_tcp
    assert estimate_transport_transfer_ms(1024.0, "ib_400g") > t_ib
    assert estimate_transport_transfer_ms(0.0, "ib_400g") == 0.0

    # Check heterogeneous hardware pricing from cost_model.HARDWARE_COST_META.
    small = conv_slo[:4]
    r_h200 = simulate_pd_autoscaling(
        small,
        AutoscalerConfig(policy="static", initial_prefill_workers=2, initial_decode_workers=2, min_workers=4, max_workers=4, prefill_hw_key="h200", decode_hw_key="h200"),
    )
    r_het = simulate_pd_autoscaling(
        small,
        AutoscalerConfig(policy="static", initial_prefill_workers=2, initial_decode_workers=2, min_workers=4, max_workers=4, prefill_hw_key="gb200_nvl72_gpu", decode_hw_key="h200"),
    )
    assert HARDWARE_COST_META["gb200_nvl72_gpu"].cloud_usd_per_hr > HARDWARE_COST_META["h200"].cloud_usd_per_hr
    assert r_het.total_cost_usd > r_h200.total_cost_usd


def test_zero_dropped_stuck_and_gpu_second_conservation() -> None:
    trace = _compact_multiphase_trace(seed=11)
    configs = [
        AutoscalerConfig(policy="static", initial_prefill_workers=2, initial_decode_workers=4, min_workers=6, max_workers=6),
        AutoscalerConfig(policy="colocated_rr", initial_prefill_workers=3, initial_decode_workers=3, min_workers=6, max_workers=6),
        AutoscalerConfig(policy="naive", initial_prefill_workers=3, initial_decode_workers=3, min_workers=6, max_workers=6, cooldown_ms=0.0, control_interval_ms=250.0),
        AutoscalerConfig(policy="mpc", initial_prefill_workers=3, initial_decode_workers=3, min_workers=6, max_workers=6, cooldown_ms=1000.0, warm_cache_persistence=False),
        AutoscalerConfig(policy="mpc", initial_prefill_workers=3, initial_decode_workers=3, min_workers=6, max_workers=6, cooldown_ms=1000.0, warm_cache_persistence=True, enable_hybrid_overflow=True),
        AutoscalerConfig(policy="mpc", initial_prefill_workers=3, initial_decode_workers=3, min_workers=6, max_workers=6, cooldown_ms=1000.0, warm_cache_persistence=True, live_kv_migration=True),
        AutoscalerConfig(policy="mpc", initial_prefill_workers=3, initial_decode_workers=3, min_workers=2, max_workers=6, cooldown_ms=1000.0, warm_cache_persistence=True),
        AutoscalerConfig(policy="oracle", initial_prefill_workers=3, initial_decode_workers=3, min_workers=2, max_workers=6, warm_cache_persistence=True),
    ]
    for cfg in configs:
        res = simulate_pd_autoscaling(trace, cfg)
        assert res.completed_requests == res.total_requests == len(trace)
        assert res.dropped_requests == 0
        assert res.stuck_requests == 0
        summed = (
            res.active_busy_gpu_seconds
            + res.idle_active_gpu_seconds
            + res.drain_gpu_seconds
            + res.warmup_gpu_seconds
        )
        assert summed == pytest.approx(res.total_billed_gpu_seconds, rel=1e-9, abs=1e-9)
        assert res.goodput_per_dollar == pytest.approx(res.good_requests / res.total_cost_usd, rel=1e-9)
        for ev in res.transitions:
            assert ev.drain_ms >= 0.0
            assert ev.warmup_ms >= 0.0
            assert ev.from_role != ev.to_role


def test_warm_cache_persistence_vs_cold_eviction() -> None:
    reqs = [
        AutoscalerRequest(
            timestamp_ms=float((i // 4) * 10),
            session_id=f"s{i % 4}",
            prefix_hash=f"shared_sys_{i % 4}",
            prompt_tokens=2048,
            output_tokens=64 if i < 16 else 256,
            shared_prefix_tokens=1536,
            phase="p1" if i < 16 else "p2",
        )
        for i in range(44)
    ]
    splits = (("p1", 4, 2), ("p2", 2, 4))
    r_cold = simulate_pd_autoscaling(
        reqs,
        AutoscalerConfig(
            policy="oracle",
            initial_prefill_workers=4,
            initial_decode_workers=2,
            min_workers=6,
            max_workers=6,
            warm_cache_persistence=False,
            oracle_phase_splits=splits,
        ),
    )
    r_warm = simulate_pd_autoscaling(
        reqs,
        AutoscalerConfig(
            policy="oracle",
            initial_prefill_workers=4,
            initial_decode_workers=2,
            min_workers=6,
            max_workers=6,
            warm_cache_persistence=True,
            oracle_phase_splits=splits,
        ),
    )
    assert r_cold.evicted_cache_tokens_on_flip > 0
    assert r_cold.dram_reload_hit_rate == 0.0
    assert r_warm.dram_reload_hit_rate > 0.0
    assert r_warm.mean_dram_reload_ms > 0.0
    assert r_cold.completed_requests == r_warm.completed_requests == len(reqs)
    assert r_cold.dropped_requests == r_warm.dropped_requests == 0


def test_elastic_scaling_cuts_trough_cost() -> None:
    trough = [
        AutoscalerRequest(
            timestamp_ms=float(i * 800),
            session_id=f"s{i % 4}",
            prefix_hash="trough_sys",
            prompt_tokens=1024,
            output_tokens=64,
            shared_prefix_tokens=512,
            phase="low_trough",
        )
        for i in range(30)
    ]
    r_fixed = simulate_pd_autoscaling(
        trough,
        AutoscalerConfig(policy="static", initial_prefill_workers=4, initial_decode_workers=4, min_workers=8, max_workers=8),
    )
    r_elastic = simulate_pd_autoscaling(
        trough,
        AutoscalerConfig(policy="mpc", initial_prefill_workers=4, initial_decode_workers=4, min_workers=2, max_workers=8, cooldown_ms=1000.0, control_interval_ms=500.0, window_ms=2000.0, horizon_ms=4000.0),
    )
    assert r_elastic.scale_down_count > 0
    assert r_elastic.off_gpu_seconds > 0.0
    assert r_elastic.total_cost_usd < r_fixed.total_cost_usd
    assert r_elastic.dropped_requests == 0
    assert r_elastic.stuck_requests == 0


def test_live_kv_migration_moves_inflight_decode_without_drops() -> None:
    reqs: list[AutoscalerRequest] = []
    for i in range(20):
        reqs.append(
            AutoscalerRequest(
                timestamp_ms=float(i * 10),
                session_id=f"d{i}",
                prefix_hash=f"u{i}",
                prompt_tokens=1024,
                output_tokens=200,
                phase="decode_heavy",
            )
        )
    for i in range(20, 40):
        reqs.append(
            AutoscalerRequest(
                timestamp_ms=300.0 + float((i - 20) * 15),
                session_id=f"p{i}",
                prefix_hash=f"u{i}",
                prompt_tokens=4096,
                output_tokens=32,
                phase="prefill_heavy",
            )
        )
    splits = (("decode_heavy", 1, 5), ("prefill_heavy", 4, 2))
    r_mig = simulate_pd_autoscaling(
        reqs,
        AutoscalerConfig(
            policy="oracle",
            initial_prefill_workers=1,
            initial_decode_workers=5,
            min_workers=6,
            max_workers=6,
            live_kv_migration=True,
            oracle_phase_splits=splits,
        ),
    )
    assert r_mig.migrated_requests > 0
    assert r_mig.completed_requests == len(reqs)
    assert r_mig.dropped_requests == 0
    assert r_mig.stuck_requests == 0
    assert math.isfinite(r_mig.tpot_p99_ms) and r_mig.tpot_p99_ms > 0.0


def test_hybrid_overflow_activates_under_prefill_skew() -> None:
    reqs = [
        AutoscalerRequest(
            timestamp_ms=float(i * 40),
            session_id=f"r{i}",
            prefix_hash=f"u{i}",
            prompt_tokens=16384,
            output_tokens=64,
        )
        for i in range(16)
    ]
    res = simulate_pd_autoscaling(
        reqs,
        AutoscalerConfig(
            policy="static",
            initial_prefill_workers=1,
            initial_decode_workers=3,
            min_workers=4,
            max_workers=4,
            enable_hybrid_overflow=True,
            overflow_prefill_threshold_ms=200.0,
        ),
    )
    assert res.overflow_prefill_requests > 0
    assert res.completed_requests == len(reqs)
    assert res.dropped_requests == 0
    assert res.stuck_requests == 0


def test_one_token_decode_drain_completes_cleanly() -> None:
    reqs = [
        AutoscalerRequest(
            timestamp_ms=float(i * 25),
            session_id=f"s{i}",
            prefix_hash=f"p{i}",
            prompt_tokens=512,
            output_tokens=1,
            phase="p1" if i < 6 else "p2",
        )
        for i in range(12)
    ]
    splits = (("p1", 1, 3), ("p2", 3, 1))
    res = simulate_pd_autoscaling(
        reqs,
        AutoscalerConfig(
            policy="oracle",
            initial_prefill_workers=1,
            initial_decode_workers=3,
            min_workers=4,
            max_workers=4,
            oracle_phase_splits=splits,
        ),
    )
    assert res.completed_requests == len(reqs)
    assert res.dropped_requests == 0
    assert res.stuck_requests == 0
    assert res.tpot_p50_ms == 0.0


def test_edge_cases_and_validation() -> None:
    empty = simulate_pd_autoscaling([], AutoscalerConfig())
    assert empty.total_requests == 0
    assert empty.goodput_per_dollar == 0.0
    assert empty.dropped_requests == 0
    assert empty.stuck_requests == 0

    with pytest.raises(ValueError):
        AutoscalerConfig(policy="bogus")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        AutoscalerConfig(initial_prefill_workers=2, initial_decode_workers=2, min_workers=6, max_workers=8)
    with pytest.raises(KeyError):
        AutoscalerConfig(prefill_hw_key="nonexistent_gpu")
    with pytest.raises(KeyError):
        AutoscalerConfig(transport_key="carrier_pigeon")
    with pytest.raises(ValueError):
        AutoscalerRequest(timestamp_ms=-1.0, session_id="s", prefix_hash="", prompt_tokens=10, output_tokens=10)
    with pytest.raises(ValueError):
        AutoscalerRequest(timestamp_ms=0.0, session_id="s", prefix_hash="", prompt_tokens=0, output_tokens=10)

    # compute_oracle_phase_splits returns bounded valid splits for all phases.
    trace = _compact_multiphase_trace(seed=5)
    splits = compute_oracle_phase_splits(trace, AutoscalerConfig(min_workers=2, max_workers=8))
    assert len(splits) == 3
    for _, p, d in splits:
        assert p >= 1 and d >= 1 and 2 <= p + d <= 8


def test_run_benchmark_format_and_disclaimer() -> None:
    out = run_benchmark()
    assert "analytical simulation, not hardware measurement" in out.lower()
    assert "### " in out
    assert not any(line.startswith("## ") for line in out.splitlines())
    assert "PASS" in out or "FAIL" in out
