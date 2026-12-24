"""Verification tests for router-lookahead speculative MoE expert prefetch."""

from __future__ import annotations

import pytest
import torch

from inference_frontier.moe_prefetch import (
    LookaheadConfig,
    aggregate_baseline_tiering,
    generate_bursty_moe_trace,
    generate_multilayer_moe_trace,
    simulate_router_lookahead,
)
from inference_frontier.moe_tiering import TierConfig


@pytest.fixture(autouse=True)
def _single_thread_torch() -> None:
    torch.set_num_threads(1)


@pytest.mark.parametrize("base_policy", ["lfu", "lru"])
def test_lookahead_disabled_matches_moe_tiering_exactly(base_policy: str) -> None:
    cfg = TierConfig(num_experts=64, active_k=4, expert_size_mb=32.0, gpu_slots=8, ram_slots=20)
    trace = generate_multilayer_moe_trace(
        num_tokens=40,
        num_layers=4,
        config=cfg,
        trace_type="zipf",
        alpha=1.2,
        seed=7,
    )

    baseline = aggregate_baseline_tiering(trace, cfg, policy=base_policy)  # type: ignore[arg-type]
    disabled = simulate_router_lookahead(
        trace,
        cfg,
        LookaheadConfig(lookahead_depth=0, p_hit=0.85, base_policy=base_policy, seed=0),  # type: ignore[arg-type]
    )

    assert disabled.gpu_hits == baseline.gpu_hits
    assert disabled.ram_hits == baseline.ram_hits
    assert disabled.nvme_misses == baseline.nvme_misses
    assert disabled.pcie_bytes == baseline.pcie_bytes
    assert disabled.nvme_bytes == baseline.nvme_bytes
    assert disabled.total_latency_ms == pytest.approx(baseline.total_latency_ms, rel=1e-9, abs=1e-9)
    assert disabled.tokens_per_sec == pytest.approx(baseline.tokens_per_sec, rel=1e-9, abs=1e-9)
    assert disabled.prefetch_issued == 0
    assert disabled.prefetch_hits == 0
    assert disabled.prefetch_wasted == 0
    assert disabled.wasted_bandwidth_gb == 0.0
    assert disabled.contention_stall_ms == 0.0


@pytest.mark.parametrize("trace_type", ["zipf", "bursty"])
@pytest.mark.parametrize("lookahead_depth", [1, 2])
@pytest.mark.parametrize("p_hit", [0.5, 0.85])
@pytest.mark.parametrize("prefetch_nvme_to_gpu", [True, False])
def test_capacity_and_conservation_invariants(
    trace_type: str,
    lookahead_depth: int,
    p_hit: float,
    prefetch_nvme_to_gpu: bool,
) -> None:
    cfg = TierConfig(num_experts=64, active_k=4, expert_size_mb=32.0, gpu_slots=8, ram_slots=20)
    trace = generate_multilayer_moe_trace(
        num_tokens=40,
        num_layers=4,
        config=cfg,
        trace_type=trace_type,  # type: ignore[arg-type]
        burst_length=10,
        hot_pool_size=8,
        seed=3,
    )
    res = simulate_router_lookahead(
        trace,
        cfg,
        LookaheadConfig(
            lookahead_depth=lookahead_depth,
            p_hit=p_hit,
            prefetch_nvme_to_gpu=prefetch_nvme_to_gpu,
            seed=11,
        ),
    )

    assert res.num_tokens == 40
    assert res.num_layers == 4
    assert res.total_lookups == 40 * 4 * 4
    assert res.gpu_hits + res.ram_hits + res.nvme_misses == res.total_lookups
    assert res.gpu_hit_rate + res.ram_hit_rate + res.nvme_miss_rate == pytest.approx(1.0, abs=1e-12)
    assert res.fast_tier_hit_rate == pytest.approx(res.gpu_hit_rate + res.ram_hit_rate, abs=1e-12)
    assert res.max_gpu_occupancy <= cfg.gpu_slots
    assert res.max_ram_occupancy <= cfg.ram_slots
    assert res.prefetch_hits + res.prefetch_wasted == res.prefetch_issued
    assert res.prefetch_full_hits + res.prefetch_partial_hits == res.prefetch_hits
    assert 0.0 <= res.prefetch_accuracy <= 1.0
    assert 0.0 <= res.router_recall <= 1.0
    if prefetch_nvme_to_gpu:
        assert res.pcie_bytes >= res.nvme_bytes
    else:
        assert res.pcie_bytes + res.wasted_nvme_bytes >= res.nvme_bytes
    assert res.wasted_pcie_bytes <= res.prefetch_pcie_bytes <= res.pcie_bytes
    assert res.wasted_nvme_bytes <= res.prefetch_nvme_bytes <= res.nvme_bytes
    assert res.contention_stall_ms >= 0.0
    assert res.tokens_per_sec > 0.0


def test_accuracy_monotonicity_and_wasted_bandwidth_penalty() -> None:
    cfg = TierConfig(num_experts=128, active_k=4, expert_size_mb=48.0, gpu_slots=16, ram_slots=48)
    trace = generate_multilayer_moe_trace(num_tokens=60, num_layers=6, config=cfg, trace_type="zipf", alpha=1.25, seed=0)

    low = simulate_router_lookahead(trace, cfg, LookaheadConfig(lookahead_depth=1, p_hit=0.50, seed=0))
    high = simulate_router_lookahead(trace, cfg, LookaheadConfig(lookahead_depth=1, p_hit=0.95, seed=0))
    oracle = simulate_router_lookahead(trace, cfg, LookaheadConfig(lookahead_depth=1, p_hit=1.00, seed=0))

    assert low.prefetch_accuracy < high.prefetch_accuracy < oracle.prefetch_accuracy
    assert oracle.prefetch_accuracy == pytest.approx(1.0, abs=1e-12)
    assert oracle.wasted_bandwidth_gb == 0.0
    assert low.wasted_bandwidth_gb > high.wasted_bandwidth_gb > 0.0
    assert low.contention_stall_ms > high.contention_stall_ms
    assert high.tokens_per_sec > low.tokens_per_sec
    assert oracle.tokens_per_sec > high.tokens_per_sec


def test_warm_ram_oracle_and_high_accuracy_beat_baselines() -> None:
    cfg = TierConfig(
        num_experts=128,
        active_k=4,
        expert_size_mb=48.0,
        gpu_slots=16,
        ram_slots=80,
        nvme_bw_gbps=14.0,
        compute_overhead_ms=1.50,
    )
    trace = generate_multilayer_moe_trace(num_tokens=60, num_layers=6, config=cfg, trace_type="zipf", alpha=1.25, seed=0)

    lru_res = aggregate_baseline_tiering(trace, cfg, policy="lru")
    lfu_res = aggregate_baseline_tiering(trace, cfg, policy="lfu")
    freq_res = aggregate_baseline_tiering(trace, cfg, policy="frequency_prefetch")
    la_res = simulate_router_lookahead(trace, cfg, LookaheadConfig(lookahead_depth=1, p_hit=0.95, seed=0))

    assert la_res.gpu_hit_rate > lfu_res.gpu_hit_rate
    assert la_res.nvme_miss_rate < lfu_res.nvme_miss_rate
    assert la_res.tokens_per_sec > lru_res.tokens_per_sec
    assert la_res.tokens_per_sec > lfu_res.tokens_per_sec
    assert la_res.tokens_per_sec > freq_res.tokens_per_sec


def test_bus_idle_only_cuts_wasted_bandwidth_and_contention() -> None:
    cfg = TierConfig(num_experts=128, active_k=4, expert_size_mb=48.0, gpu_slots=16, ram_slots=40)
    trace = generate_multilayer_moe_trace(num_tokens=60, num_layers=6, config=cfg, trace_type="zipf", alpha=1.25, seed=0)

    eager = simulate_router_lookahead(trace, cfg, LookaheadConfig(lookahead_depth=1, p_hit=0.50, bus_idle_only=False, seed=0))
    gated = simulate_router_lookahead(trace, cfg, LookaheadConfig(lookahead_depth=1, p_hit=0.50, bus_idle_only=True, seed=0))

    assert gated.prefetch_issued < eager.prefetch_issued
    assert gated.wasted_bandwidth_gb < eager.wasted_bandwidth_gb
    assert gated.contention_stall_ms < eager.contention_stall_ms
    assert gated.tokens_per_sec > eager.tokens_per_sec


def test_gap_filling_prevents_phantom_pcie_blocking() -> None:
    from inference_frontier.moe_prefetch import _BusQueue

    nvme_bus = _BusQueue()
    pcie_bus = _BusQueue()
    # Cold NVMe->RAM->GPU prefetch: NVMe [0, 6.86], PCIe [6.86, 8.36].
    _, n_end = nvme_bus.reserve(0.0, 6.86)
    p_start, p_end = pcie_bus.reserve(n_end, 1.50)
    assert (p_start, p_end) == pytest.approx((6.86, 8.36))
    # Independent RAM->GPU demand arriving at t=0 fits inside the idle PCIe window [0, 6.86].
    assert pcie_bus.is_idle(0.0, 1.50)
    d_start, d_end = pcie_bus.reserve(0.0, 1.50)
    assert (d_start, d_end) == pytest.approx((0.0, 1.50))
    # Second request overlapping [6.86, 8.36] must queue after 8.36.
    late_start, late_end = pcie_bus.reserve(6.0, 1.50)
    assert (late_start, late_end) == pytest.approx((8.36, 9.86))


def test_bursty_trace_and_validation_and_edge_cases() -> None:
    b1 = generate_bursty_moe_trace(num_tokens=30, num_experts=32, active_k=4, burst_length=10, hot_pool_size=6, seed=5)
    b2 = generate_bursty_moe_trace(num_tokens=30, num_experts=32, active_k=4, burst_length=10, hot_pool_size=6, seed=5)
    assert b1 == b2
    assert all(len(step) == 4 and len(set(step)) == 4 for step in b1)

    cfg = TierConfig(num_experts=16, active_k=2, gpu_slots=0, ram_slots=4)
    empty = simulate_router_lookahead([], cfg, LookaheadConfig())
    assert empty.num_tokens == 0
    assert empty.total_lookups == 0
    assert empty.tokens_per_sec == 0.0

    # gpu_slots=0 with RAM-only prefetch.
    trace = generate_multilayer_moe_trace(num_tokens=16, num_layers=3, config=cfg, trace_type="bursty", burst_length=8, hot_pool_size=4, seed=2)
    ram_only = simulate_router_lookahead(trace, cfg, LookaheadConfig(lookahead_depth=1, p_hit=0.8, prefetch_nvme_to_gpu=False, seed=0))
    assert ram_only.gpu_hits == 0
    assert ram_only.max_gpu_occupancy == 0
    assert ram_only.max_ram_occupancy <= 4
    assert ram_only.prefetch_hits + ram_only.prefetch_wasted == ram_only.prefetch_issued

    with pytest.raises(ValueError, match="p_hit"):
        LookaheadConfig(p_hit=1.5)
    with pytest.raises(ValueError, match="lookahead_depth"):
        LookaheadConfig(lookahead_depth=-1)
    with pytest.raises(ValueError, match="Unsupported base_policy"):
        LookaheadConfig(base_policy="fifo")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Unsupported trace_type"):
        generate_multilayer_moe_trace(num_tokens=4, num_layers=2, config=cfg, trace_type="uniform")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="out of range"):
        simulate_router_lookahead([[[0, 99]]], cfg, LookaheadConfig())
