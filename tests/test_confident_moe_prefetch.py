"""Verification tests for confidence- and entropy-gated MoE router-lookahead prefetch."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from inference_frontier.confident_moe_prefetch import (
    ConfidentLookaheadConfig,
    compute_ece_and_brier,
    fit_router_calibrator,
    records_to_multilayer_trace,
    run_benchmark,
    simulate_confident_lookahead,
)
from inference_frontier.moe_prefetch import (
    LookaheadConfig,
    aggregate_baseline_tiering,
    generate_multilayer_moe_trace,
    simulate_router_lookahead,
)
from inference_frontier.moe_tiering import TierConfig
from inference_frontier.traces import TraceRecord, generate_bursty_trace


@pytest.fixture(autouse=True)
def _single_thread_torch() -> None:
    torch.set_num_threads(1)


@pytest.mark.parametrize("base_policy", ["lfu", "lru"])
def test_lookahead_disabled_matches_baselines_exactly(base_policy: str) -> None:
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
    w1_disabled = simulate_router_lookahead(
        trace, cfg, LookaheadConfig(lookahead_depth=0, p_hit=0.85, base_policy=base_policy, seed=0)  # type: ignore[arg-type]
    )
    w2_disabled = simulate_confident_lookahead(
        trace,
        cfg,
        ConfidentLookaheadConfig(lookahead_depth=0, p_hit=0.85, tau_p=0.85, base_policy=base_policy, seed=0),  # type: ignore[arg-type]
    )

    for ref in (baseline, w1_disabled):
        assert w2_disabled.base.gpu_hits == ref.gpu_hits
        assert w2_disabled.base.ram_hits == ref.ram_hits
        assert w2_disabled.base.nvme_misses == ref.nvme_misses
        assert w2_disabled.base.pcie_bytes == ref.pcie_bytes
        assert w2_disabled.base.nvme_bytes == ref.nvme_bytes
        assert w2_disabled.base.total_latency_ms == pytest.approx(ref.total_latency_ms, rel=1e-9, abs=1e-9)
        assert w2_disabled.tokens_per_sec == pytest.approx(ref.tokens_per_sec, rel=1e-9, abs=1e-9)
    assert w2_disabled.base.prefetch_issued == 0
    assert w2_disabled.pins_applied == 0
    assert w2_disabled.eval_ece == 0.0
    assert w2_disabled.contention_stall_ms == 0.0


@pytest.mark.parametrize("trace_type", ["zipf", "bursty"])
@pytest.mark.parametrize("separate_stage", [True, False])
@pytest.mark.parametrize("pin_prefetched", [True, False])
@pytest.mark.parametrize("gate_mode", ["and", "or"])
def test_capacity_and_conservation_invariants(
    trace_type: str,
    separate_stage: bool,
    pin_prefetched: bool,
    gate_mode: str,
) -> None:
    cfg = TierConfig(num_experts=64, active_k=4, expert_size_mb=32.0, gpu_slots=8, ram_slots=20)
    trace = generate_multilayer_moe_trace(
        num_tokens=36,
        num_layers=3,
        config=cfg,
        trace_type=trace_type,  # type: ignore[arg-type]
        burst_length=10,
        hot_pool_size=8,
        seed=3,
    )
    res = simulate_confident_lookahead(
        trace,
        cfg,
        ConfidentLookaheadConfig(
            lookahead_depth=2,
            p_hit=0.70,
            tau_p=0.50,
            tau_h=0.90,
            gate_mode=gate_mode,  # type: ignore[arg-type]
            separate_stage=separate_stage,
            pin_prefetched=pin_prefetched,
            cal_samples=400,
            seed=11,
        ),
    )

    b = res.base
    assert b.num_tokens == 36
    assert b.num_layers == 3
    assert b.total_lookups == 36 * 3 * 4
    assert b.gpu_hits + b.ram_hits + b.nvme_misses == b.total_lookups
    assert b.max_gpu_occupancy <= cfg.gpu_slots
    assert b.max_ram_occupancy <= cfg.ram_slots
    assert b.prefetch_hits + b.prefetch_wasted == b.prefetch_issued
    assert b.prefetch_full_hits + b.prefetch_partial_hits == b.prefetch_hits
    assert b.wasted_pcie_bytes <= b.prefetch_pcie_bytes <= b.pcie_bytes
    assert b.wasted_nvme_bytes <= b.prefetch_nvme_bytes <= b.nvme_bytes
    assert 0.0 <= res.prefetch_accuracy <= 1.0
    assert 0.0 <= res.gate_pass_rate <= 1.0
    assert res.candidates_passed_gate <= res.candidates_evaluated
    assert 0.0 <= res.eval_ece <= 1.0
    assert 0.0 <= res.eval_brier <= 1.0
    assert res.contention_stall_ms >= 0.0
    assert res.tokens_per_sec > 0.0
    if separate_stage:
        assert res.pollution_evictions == 0
        assert res.prefetched_evicted_before_use == 0


def test_calibrator_accuracy_ece_and_caching() -> None:
    ece_zero, brier_zero = compute_ece_and_brier(np.array([0.0, 1.0]), np.array([0.0, 1.0]))
    assert ece_zero == pytest.approx(0.0, abs=1e-12)
    assert brier_zero == pytest.approx(0.0, abs=1e-12)
    ece_half, brier_half = compute_ece_and_brier(np.array([0.5, 0.5]), np.array([0.0, 1.0]))
    assert ece_half == pytest.approx(0.0, abs=1e-12)
    assert brier_half == pytest.approx(0.25, abs=1e-12)
    ece_bad, brier_bad = compute_ece_and_brier(np.array([1.0, 0.0]), np.array([0.0, 1.0]))
    assert ece_bad == pytest.approx(1.0, abs=1e-12)
    assert brier_bad == pytest.approx(1.0, abs=1e-12)

    for p_hit in (0.50, 0.70, 0.85, 0.95):
        cal = fit_router_calibrator(384, 6, p_hit, snr_sigma=0.35, cal_samples=1200, cal_seed=42)
        assert abs(cal.cal_recall - p_hit) < 0.04
        assert cal.cal_ece < 0.05
        assert 0.0 <= cal.cal_brier <= 0.25

    cal_a = fit_router_calibrator(64, 4, 0.70, snr_sigma=0.35, cal_samples=400, cal_seed=7)
    cal_b = fit_router_calibrator(64, 4, 0.70, snr_sigma=0.35, cal_samples=400, cal_seed=7)
    assert cal_a is cal_b


def test_confidence_gating_eliminates_wasted_bw_stall() -> None:
    cfg = TierConfig(num_experts=128, active_k=4, expert_size_mb=48.0, gpu_slots=16, ram_slots=48)
    trace = generate_multilayer_moe_trace(num_tokens=60, num_layers=6, config=cfg, trace_type="zipf", alpha=1.25, seed=0)

    w1_eager = simulate_router_lookahead(trace, cfg, LookaheadConfig(lookahead_depth=1, p_hit=0.50, seed=0))
    ungated = simulate_confident_lookahead(
        trace, cfg, ConfidentLookaheadConfig(lookahead_depth=1, p_hit=0.50, tau_p=0.0, tau_h=1.0, cal_samples=600, seed=0)
    )
    prob_gated = simulate_confident_lookahead(
        trace, cfg, ConfidentLookaheadConfig(lookahead_depth=1, p_hit=0.50, tau_p=0.85, tau_h=1.0, cal_samples=600, seed=0)
    )
    full_gated = simulate_confident_lookahead(
        trace,
        cfg,
        ConfidentLookaheadConfig(
            lookahead_depth=1,
            p_hit=0.50,
            tau_p=0.85,
            tau_h=0.85,
            bus_idle_only=True,
            pin_prefetched=True,
            cal_samples=600,
            seed=0,
        ),
    )

    assert prob_gated.wasted_bandwidth_gb < 0.25 * ungated.wasted_bandwidth_gb
    assert prob_gated.contention_stall_ms < 0.25 * ungated.contention_stall_ms
    assert prob_gated.prefetch_accuracy > ungated.prefetch_accuracy
    assert prob_gated.tokens_per_sec > ungated.tokens_per_sec
    assert full_gated.wasted_bandwidth_gb < w1_eager.wasted_bandwidth_gb
    assert full_gated.tokens_per_sec > w1_eager.tokens_per_sec


def test_entropy_gating_gate_modes_and_top_m_cap() -> None:
    cfg = TierConfig(num_experts=128, active_k=4, expert_size_mb=48.0, gpu_slots=16, ram_slots=48)
    trace = generate_multilayer_moe_trace(num_tokens=50, num_layers=4, config=cfg, trace_type="zipf", alpha=1.25, seed=1)

    loose_h = simulate_confident_lookahead(
        trace, cfg, ConfidentLookaheadConfig(p_hit=0.70, tau_p=0.0, tau_h=0.95, cal_samples=600, seed=1)
    )
    tight_h = simulate_confident_lookahead(
        trace, cfg, ConfidentLookaheadConfig(p_hit=0.70, tau_p=0.0, tau_h=0.70, cal_samples=600, seed=1)
    )
    assert tight_h.candidates_passed_gate < loose_h.candidates_passed_gate
    assert tight_h.wasted_bandwidth_gb < loose_h.wasted_bandwidth_gb

    and_res = simulate_confident_lookahead(
        trace, cfg, ConfidentLookaheadConfig(p_hit=0.70, tau_p=0.80, tau_h=0.75, gate_mode="and", cal_samples=600, seed=1)
    )
    or_res = simulate_confident_lookahead(
        trace, cfg, ConfidentLookaheadConfig(p_hit=0.70, tau_p=0.80, tau_h=0.75, gate_mode="or", cal_samples=600, seed=1)
    )
    assert or_res.candidates_passed_gate >= and_res.candidates_passed_gate

    uncapped = simulate_confident_lookahead(
        trace, cfg, ConfidentLookaheadConfig(p_hit=0.70, tau_p=0.50, max_prefetch_per_layer=None, cal_samples=600, seed=1)
    )
    capped = simulate_confident_lookahead(
        trace, cfg, ConfidentLookaheadConfig(p_hit=0.70, tau_p=0.50, max_prefetch_per_layer=1, cal_samples=600, seed=1)
    )
    assert capped.base.prefetch_issued <= uncapped.base.prefetch_issued


def test_miscalibration_degrades_ece_and_selectivity() -> None:
    cfg = TierConfig(num_experts=128, active_k=4, expert_size_mb=48.0, gpu_slots=16, ram_slots=48)
    trace = generate_multilayer_moe_trace(num_tokens=60, num_layers=6, config=cfg, trace_type="zipf", alpha=1.25, seed=0)

    calibrated = simulate_confident_lookahead(
        trace,
        cfg,
        ConfidentLookaheadConfig(p_hit=0.50, tau_p=0.85, miscalibration_scale=1.0, cal_samples=600, seed=0),
    )
    overconfident = simulate_confident_lookahead(
        trace,
        cfg,
        ConfidentLookaheadConfig(p_hit=0.50, tau_p=0.85, miscalibration_scale=2.5, cal_samples=600, seed=0),
    )

    assert overconfident.eval_ece > calibrated.eval_ece
    assert overconfident.gate_pass_rate > calibrated.gate_pass_rate
    assert overconfident.wasted_bandwidth_gb > calibrated.wasted_bandwidth_gb
    assert overconfident.prefetch_accuracy < calibrated.prefetch_accuracy


@pytest.mark.parametrize("base_policy", ["lfu", "lru"])
def test_shared_pool_pinning_and_traces_adapter(base_policy: str) -> None:
    cfg = TierConfig(num_experts=64, active_k=4, expert_size_mb=32.0, gpu_slots=8, ram_slots=20)
    records = generate_bursty_trace(
        num_requests=10,
        include_expert_ids=True,
        num_experts=cfg.num_experts,
        active_k=cfg.active_k,
        expert_alpha=1.25,
        num_expert_regimes=4,
        regime_stay_prob=0.92,
        expert_tokens_per_request=12,
        seed=0,
    )
    trace = records_to_multilayer_trace(records)
    assert len(trace) == 120
    assert len(trace[0]) == 1

    unpinned = simulate_confident_lookahead(
        trace,
        cfg,
        ConfidentLookaheadConfig(
            lookahead_depth=2,
            p_hit=0.70,
            base_policy=base_policy,  # type: ignore[arg-type]
            separate_stage=False,
            pin_prefetched=False,
            cal_samples=400,
            seed=0,
        ),
    )
    pinned = simulate_confident_lookahead(
        trace,
        cfg,
        ConfidentLookaheadConfig(
            lookahead_depth=2,
            p_hit=0.70,
            base_policy=base_policy,  # type: ignore[arg-type]
            separate_stage=False,
            pin_prefetched=True,
            cal_samples=400,
            seed=0,
        ),
    )

    assert unpinned.base.prefetch_hits + unpinned.base.prefetch_wasted == unpinned.base.prefetch_issued
    assert pinned.base.prefetch_hits + pinned.base.prefetch_wasted == pinned.base.prefetch_issued
    assert pinned.pins_applied > 0
    assert unpinned.pollution_evictions > 0
    assert pinned.prefetched_evicted_before_use <= unpinned.prefetched_evicted_before_use


def test_validation_marginal_mode_and_edge_cases() -> None:
    cfg = TierConfig(num_experts=16, active_k=2, gpu_slots=0, ram_slots=4)
    assert records_to_multilayer_trace([]) == []

    empty = simulate_confident_lookahead([], cfg, ConfidentLookaheadConfig())
    assert empty.base.num_tokens == 0
    assert empty.tokens_per_sec == 0.0

    # Unordered records sorted by timestamp_ms.
    recs = [
        TraceRecord(timestamp_ms=10.0, session_id="s1", prefix_hash="p", prompt_tokens=8, output_tokens=1, expert_ids=[[2, 3]]),
        TraceRecord(timestamp_ms=1.0, session_id="s1", prefix_hash="p", prompt_tokens=8, output_tokens=1, expert_ids=[[0, 1]]),
    ]
    adapted = records_to_multilayer_trace(recs)
    assert adapted == [[[0, 1]], [[2, 3]]]

    missing_rec = TraceRecord(timestamp_ms=0.0, session_id="s1", prefix_hash="p", prompt_tokens=8, output_tokens=1, expert_ids=None)
    with pytest.raises(ValueError, match="missing expert_ids"):
        records_to_multilayer_trace([missing_rec])

    trace = generate_multilayer_moe_trace(num_tokens=16, num_layers=3, config=cfg, trace_type="zipf", seed=2)
    ram_only = simulate_confident_lookahead(
        trace,
        cfg,
        ConfidentLookaheadConfig(
            lookahead_depth=1,
            p_hit=0.70,
            prefetch_nvme_to_gpu=False,
            mispred_mode="marginal",
            cal_samples=200,
            seed=0,
        ),
    )
    assert ram_only.base.gpu_hits == 0
    assert ram_only.base.max_gpu_occupancy == 0
    assert ram_only.base.max_ram_occupancy <= 4
    assert ram_only.base.prefetch_hits + ram_only.base.prefetch_wasted == ram_only.base.prefetch_issued

    with pytest.raises(ValueError, match="tau_p"):
        ConfidentLookaheadConfig(tau_p=1.2)
    with pytest.raises(ValueError, match="tau_h"):
        ConfidentLookaheadConfig(tau_h=-0.1)
    with pytest.raises(ValueError, match="gate_mode"):
        ConfidentLookaheadConfig(gate_mode="xor")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="miscalibration_scale"):
        ConfidentLookaheadConfig(miscalibration_scale=0.0)
    with pytest.raises(ValueError, match="entropy_temperature"):
        ConfidentLookaheadConfig(entropy_temperature=-1.0)
    with pytest.raises(ValueError, match="out of range"):
        simulate_confident_lookahead([[[0, 99]]], cfg, ConfidentLookaheadConfig())


def test_run_benchmark_markdown_contract() -> None:
    report = run_benchmark()
    lines = report.splitlines()
    assert any(line.startswith("### ") for line in lines)
    assert not any(line.startswith("## ") for line in lines)
    assert "analytical simulation, not hardware measurement" in report.lower()
    for p_str in ("0.50", "0.70", "0.85", "0.95"):
        assert f"| {p_str} |" in report
