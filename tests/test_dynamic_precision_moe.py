"""Verification tests for Wave-2 dynamic_precision_moe composite module."""

from __future__ import annotations

import pytest
import torch

from inference_frontier.dynamic_precision_moe import (
    PRECISION_FORMATS,
    DynamicPrecisionPolicy,
    compute_ssd_footprint,
    measure_expert_bank_quantization,
    replay_dynamic_precision_trace,
    simulate_dynamic_precision_moe,
)
from inference_frontier.moe_prefetch import (
    LookaheadConfig,
    aggregate_baseline_tiering,
    generate_multilayer_moe_trace,
    simulate_router_lookahead,
)
from inference_frontier.moe_tiering import TierConfig
from inference_frontier.nvfp4 import quantize_mixfp4, quantize_mxfp4, quantize_nvfp4
from inference_frontier.traces import TraceRecord, generate_bursty_trace
from inference_frontier.weight_quant import (
    generate_synthetic_layer,
    quantize_awq,
    quantize_gptq,
    quantize_hqq,
    quantize_rtn,
)


@pytest.fixture(autouse=True)
def _single_thread_torch() -> None:
    torch.set_num_threads(1)


def test_precision_format_specs_match_upstream_modules() -> None:
    layer = generate_synthetic_layer(out_features=64, in_features=128, n_cal=64, n_eval=16, seed=0)
    w, x_cal = layer["w"], layer["x_cal"]

    assert PRECISION_FORMATS["mxfp4"].effective_bpw == pytest.approx(quantize_mxfp4(w, block_size=32).bits_per_element)
    assert PRECISION_FORMATS["nvfp4"].effective_bpw == pytest.approx(quantize_nvfp4(w, block_size=16).bits_per_element)
    assert PRECISION_FORMATS["mixfp4"].effective_bpw == pytest.approx(quantize_mixfp4(w, block_size=16).bits_per_element)
    assert PRECISION_FORMATS["awq_w4_g128"].effective_bpw == pytest.approx(
        quantize_awq(w, x_cal, bits=4, group_size=128, n_grid=2).effective_bits_per_weight
    )
    assert PRECISION_FORMATS["hqq_w3_g64"].effective_bpw == pytest.approx(
        quantize_hqq(w, bits=3, group_size=64, iters=2).effective_bits_per_weight
    )
    assert PRECISION_FORMATS["hqq_w2_g64"].effective_bpw == pytest.approx(
        quantize_hqq(w, bits=2, group_size=64, iters=2).effective_bits_per_weight
    )
    assert PRECISION_FORMATS["rtn_w2_g64"].effective_bpw == pytest.approx(
        quantize_rtn(w, bits=2, group_size=64).effective_bits_per_weight
    )
    assert PRECISION_FORMATS["gptq_w2_g64"].effective_bpw == pytest.approx(
        quantize_gptq(w, x_cal, bits=2, group_size=64, block_size=64).effective_bits_per_weight
    )


@pytest.mark.parametrize("base_policy", ["lfu", "lru"])
@pytest.mark.parametrize("lookahead_depth", [0, 1])
def test_uniform_fp8_matches_moe_prefetch_and_tiering_exactly(base_policy: str, lookahead_depth: int) -> None:
    cfg = TierConfig(num_experts=64, active_k=4, expert_size_mb=48.0, gpu_slots=8, ram_slots=20)
    trace = generate_multilayer_moe_trace(
        num_tokens=40,
        num_layers=4,
        config=cfg,
        trace_type="zipf",
        alpha=1.25,
        seed=5,
    )
    pol_fp8 = DynamicPrecisionPolicy(
        name="fp8_uniform",
        hot_format="fp8",
        warm_format="fp8",
        cold_format="fp8",
        hot_gpu_count=cfg.gpu_slots,
        warm_ram_count=cfg.ram_slots,
        upgrade_mode="none",
        master_copy_on_nvme=False,
    )
    lh = LookaheadConfig(lookahead_depth=lookahead_depth, p_hit=0.80, base_policy=base_policy, seed=3)  # type: ignore[arg-type]

    ref = simulate_router_lookahead(trace, cfg, lh)
    got = simulate_dynamic_precision_moe(trace, cfg, pol_fp8, lh)

    assert got.gpu_hits == ref.gpu_hits
    assert got.ram_hits == ref.ram_hits
    assert got.nvme_misses == ref.nvme_misses
    assert got.pcie_bytes == ref.pcie_bytes
    assert got.nvme_bytes == ref.nvme_bytes
    assert got.total_latency_ms == pytest.approx(ref.total_latency_ms, rel=1e-9, abs=1e-9)
    assert got.tokens_per_sec == pytest.approx(ref.tokens_per_sec, rel=1e-9, abs=1e-9)
    assert got.prefetch_issued == ref.prefetch_issued
    assert got.prefetch_hits == ref.prefetch_hits
    assert got.prefetch_wasted == ref.prefetch_wasted
    assert got.wasted_pcie_bytes == ref.wasted_pcie_bytes
    assert got.wasted_nvme_bytes == ref.wasted_nvme_bytes
    assert got.contention_stall_ms == pytest.approx(ref.contention_stall_ms, rel=1e-9, abs=1e-9)

    if lookahead_depth == 0:
        base_ref = aggregate_baseline_tiering(trace, cfg, policy=base_policy)  # type: ignore[arg-type]
        assert got.total_latency_ms == pytest.approx(base_ref.total_latency_ms, rel=1e-9, abs=1e-9)


def test_ssd_footprint_accounting_exact() -> None:
    cfg = TierConfig(num_experts=384, active_k=6, expert_size_mb=48.0, gpu_slots=32, ram_slots=128)

    pol_hybrid = DynamicPrecisionPolicy(
        name="hybrid",
        hot_format="fp8",
        warm_format="nvfp4",
        cold_format="hqq_w2_g64",
        hot_gpu_count=16,
        warm_ram_count=112,
    )
    fp = compute_ssd_footprint(cfg, pol_hybrid)
    assert fp.base_fp8_gb == pytest.approx(18.432)
    assert fp.master_plus_cold_mult == pytest.approx(1.3125)
    assert fp.all_distinct_copies_mult == pytest.approx(1.875)
    expected_static = (16 * 8.0 + 112 * 4.5 + 256 * 2.5) / (384 * 8.0)
    assert fp.static_partitioned_mult == pytest.approx(expected_static)
    assert (fp.eq_gpu_slots_hot, fp.eq_gpu_slots_warm, fp.eq_gpu_slots_cold) == (32, 56, 102)
    assert (fp.eq_ram_slots_hot, fp.eq_ram_slots_warm, fp.eq_ram_slots_cold) == (128, 227, 409)

    pol_nvfp4 = DynamicPrecisionPolicy(
        name="nvfp4",
        hot_format="nvfp4",
        warm_format="nvfp4",
        cold_format="nvfp4",
        upgrade_mode="none",
        master_copy_on_nvme=False,
    )
    fp_nv = compute_ssd_footprint(cfg, pol_nvfp4)
    assert fp_nv.master_plus_cold_mult == pytest.approx(4.5 / 8.0)
    assert fp_nv.all_distinct_copies_mult == pytest.approx(4.5 / 8.0)
    assert fp_nv.static_partitioned_mult == pytest.approx(4.5 / 8.0)

    pol_alt = DynamicPrecisionPolicy(
        name="alt",
        hot_format="nvfp4",
        warm_format="mxfp4",
        cold_format="awq_w3_g64",
    )
    fp_alt = compute_ssd_footprint(cfg, pol_alt)
    assert fp_alt.master_plus_cold_mult == pytest.approx(1.0)


@pytest.mark.parametrize("trace_type", ["zipf", "bursty"])
@pytest.mark.parametrize("upgrade_mode", ["none", "degraded_first", "block_for_upgrade"])
@pytest.mark.parametrize("lookahead_depth", [0, 1])
@pytest.mark.parametrize("base_policy", ["lfu", "lru"])
def test_byte_conservation_disjointness_and_prefetch_invariants(
    trace_type: str,
    upgrade_mode: str,
    lookahead_depth: int,
    base_policy: str,
) -> None:
    cfg = TierConfig(num_experts=64, active_k=4, expert_size_mb=48.0, gpu_slots=8, ram_slots=16)
    trace = generate_multilayer_moe_trace(
        num_tokens=32,
        num_layers=3,
        config=cfg,
        trace_type=trace_type,  # type: ignore[arg-type]
        burst_length=10,
        hot_pool_size=8,
        seed=9,
    )
    pol = DynamicPrecisionPolicy(
        name=f"test_{upgrade_mode}",
        hot_format="fp8",
        warm_format="nvfp4",
        cold_format="hqq_w2_g64",
        hot_gpu_count=4,
        warm_ram_count=12,
        upgrade_mode=upgrade_mode,  # type: ignore[arg-type]
        master_copy_on_nvme=(upgrade_mode != "none"),
        store_warm_on_nvme=True,
        upgrade_idle_only=True,
        confidence_threshold=0.55 if lookahead_depth > 0 else 0.0,
    )
    lh = LookaheadConfig(
        lookahead_depth=lookahead_depth,
        p_hit=0.80,
        bus_idle_only=True,
        base_policy=base_policy,  # type: ignore[arg-type]
        seed=4,
    )
    res = simulate_dynamic_precision_moe(trace, cfg, pol, lh)

    assert res.total_lookups == 32 * 3 * 4
    assert res.gpu_hits + res.ram_hits + res.nvme_misses == res.total_lookups
    assert res.gpu_hit_rate + res.ram_hit_rate + res.nvme_miss_rate == pytest.approx(1.0, abs=1e-12)
    assert res.max_gpu_bytes_used <= res.gpu_budget_bytes
    assert res.max_ram_bytes_used <= res.ram_budget_bytes
    assert res.prefetch_hits + res.prefetch_wasted == res.prefetch_issued
    assert res.prefetch_full_hits + res.prefetch_partial_hits == res.prefetch_hits
    assert sum(res.served_counts_by_format.values()) == res.total_lookups
    assert res.wasted_pcie_bytes <= res.prefetch_pcie_bytes <= res.pcie_bytes
    assert res.wasted_nvme_bytes <= res.prefetch_nvme_bytes <= res.nvme_bytes
    assert res.upgrades_completed <= res.upgrades_issued
    assert res.contention_stall_ms >= 0.0
    assert res.tokens_per_sec > 0.0


def test_dynamic_precision_expands_capacity_and_upgrade_tradeoff() -> None:
    cfg = TierConfig(num_experts=192, active_k=6, expert_size_mb=48.0, gpu_slots=16, ram_slots=48)
    trace = generate_multilayer_moe_trace(num_tokens=160, num_layers=4, config=cfg, trace_type="zipf", alpha=1.25, seed=0)

    pol_fp8 = DynamicPrecisionPolicy(
        name="fp8",
        hot_format="fp8",
        warm_format="fp8",
        cold_format="fp8",
        hot_gpu_count=16,
        warm_ram_count=48,
        upgrade_mode="none",
        master_copy_on_nvme=False,
    )
    pol_deg = DynamicPrecisionPolicy(
        name="deg",
        hot_format="fp8",
        warm_format="nvfp4",
        cold_format="hqq_w2_g64",
        hot_gpu_count=8,
        warm_ram_count=64,
        upgrade_mode="degraded_first",
        store_warm_on_nvme=True,
        upgrade_idle_only=True,
    )
    pol_blk = DynamicPrecisionPolicy(
        name="blk",
        hot_format="fp8",
        warm_format="nvfp4",
        cold_format="hqq_w2_g64",
        hot_gpu_count=8,
        warm_ram_count=64,
        upgrade_mode="block_for_upgrade",
        store_warm_on_nvme=True,
    )
    lh_off = LookaheadConfig(lookahead_depth=0, base_policy="lfu", seed=0)

    r_fp8 = simulate_dynamic_precision_moe(trace, cfg, pol_fp8, lh_off)
    r_deg = simulate_dynamic_precision_moe(trace, cfg, pol_deg, lh_off)
    r_blk = simulate_dynamic_precision_moe(trace, cfg, pol_blk, lh_off)

    assert r_deg.max_gpu_occupancy > r_fp8.max_gpu_occupancy
    assert r_deg.max_ram_occupancy > r_fp8.max_ram_occupancy
    assert r_deg.nvme_miss_rate < r_fp8.nvme_miss_rate
    assert r_deg.tokens_per_sec > r_blk.tokens_per_sec
    assert r_deg.tokens_per_sec > r_fp8.tokens_per_sec
    assert r_blk.degraded_serves == 0


def test_confidence_gating_and_cold_prefetch_ablation() -> None:
    cfg = TierConfig(num_experts=128, active_k=4, expert_size_mb=48.0, gpu_slots=12, ram_slots=32)
    trace = generate_multilayer_moe_trace(num_tokens=80, num_layers=4, config=cfg, trace_type="zipf", alpha=1.25, seed=0)
    lh = LookaheadConfig(lookahead_depth=1, p_hit=0.70, bus_idle_only=False, base_policy="lfu", seed=0)

    pol_open = DynamicPrecisionPolicy(
        name="open",
        upgrade_mode="degraded_first",
        hot_gpu_count=6,
        warm_ram_count=32,
        store_warm_on_nvme=False,
        upgrade_freq_threshold=1,
        prefetch_in_cold_format=False,
        confidence_threshold=0.0,
    )
    pol_conf = DynamicPrecisionPolicy(
        name="conf",
        upgrade_mode="degraded_first",
        hot_gpu_count=6,
        warm_ram_count=32,
        store_warm_on_nvme=False,
        upgrade_freq_threshold=1,
        prefetch_in_cold_format=False,
        confidence_threshold=0.65,
    )
    pol_conf_cold = DynamicPrecisionPolicy(
        name="conf_cold",
        upgrade_mode="degraded_first",
        hot_gpu_count=6,
        warm_ram_count=32,
        store_warm_on_nvme=False,
        upgrade_freq_threshold=1,
        prefetch_in_cold_format=True,
        confidence_threshold=0.65,
    )

    r_open = simulate_dynamic_precision_moe(trace, cfg, pol_open, lh)
    r_conf = simulate_dynamic_precision_moe(trace, cfg, pol_conf, lh)
    r_cold = simulate_dynamic_precision_moe(trace, cfg, pol_conf_cold, lh)

    assert r_conf.prefetch_skipped_confidence > 0
    assert r_conf.prefetch_issued < r_open.prefetch_issued
    assert r_conf.prefetch_accuracy > r_open.prefetch_accuracy
    assert r_conf.wasted_bandwidth_gb < r_open.wasted_bandwidth_gb
    assert r_cold.prefetch_nvme_bytes < r_conf.prefetch_nvme_bytes


def test_quantization_bank_and_activation_weighted_sqnr() -> None:
    fmts = ("fp8", "nvfp4", "mxfp4", "hqq_w3_g64", "hqq_w2_g64")
    bank = measure_expert_bank_quantization(
        fmts,
        num_experts=32,
        out_features=64,
        in_features=64,
        n_cal=32,
        n_eval=16,
        seed=0,
    )
    assert bank["fp8"].mean_output_sqnr_db > bank["nvfp4"].mean_output_sqnr_db
    assert bank["nvfp4"].mean_output_sqnr_db > bank["mxfp4"].mean_output_sqnr_db
    assert bank["mxfp4"].mean_output_sqnr_db > bank["hqq_w3_g64"].mean_output_sqnr_db
    assert bank["hqq_w3_g64"].mean_output_sqnr_db > bank["hqq_w2_g64"].mean_output_sqnr_db

    cfg = TierConfig(num_experts=32, active_k=4, expert_size_mb=48.0, gpu_slots=6, ram_slots=12)
    trace = generate_multilayer_moe_trace(num_tokens=40, num_layers=2, config=cfg, trace_type="zipf", alpha=1.25, seed=0)
    lh = LookaheadConfig(lookahead_depth=0, base_policy="lfu", seed=0)

    r_fp8 = simulate_dynamic_precision_moe(
        trace,
        cfg,
        DynamicPrecisionPolicy(name="fp8", hot_format="fp8", warm_format="fp8", cold_format="fp8", upgrade_mode="none", master_copy_on_nvme=False),
        lh,
        bank,
    )
    r_cold = simulate_dynamic_precision_moe(
        trace,
        cfg,
        DynamicPrecisionPolicy(name="cold", hot_format="hqq_w2_g64", warm_format="hqq_w2_g64", cold_format="hqq_w2_g64", upgrade_mode="none", master_copy_on_nvme=False),
        lh,
        bank,
    )
    r_hyb = simulate_dynamic_precision_moe(
        trace,
        cfg,
        DynamicPrecisionPolicy(name="hyb", hot_format="fp8", warm_format="nvfp4", cold_format="hqq_w2_g64", hot_gpu_count=4, warm_ram_count=8, upgrade_mode="none", master_copy_on_nvme=False),
        lh,
        bank,
    )

    assert r_hyb.activation_weighted_output_sqnr_db is not None
    assert r_cold.activation_weighted_output_sqnr_db is not None
    assert r_fp8.activation_weighted_output_sqnr_db is not None
    assert r_cold.activation_weighted_output_sqnr_db < r_hyb.activation_weighted_output_sqnr_db < r_fp8.activation_weighted_output_sqnr_db
    assert r_hyb.min_lookup_output_sqnr_db <= r_hyb.p05_lookup_output_sqnr_db <= r_hyb.mean_lookup_output_sqnr_db  # type: ignore[operator]


def test_trace_replay_hook_and_validation_and_edge_cases() -> None:
    cfg = TierConfig(num_experts=32, active_k=4, expert_size_mb=48.0, gpu_slots=6, ram_slots=12)
    records = generate_bursty_trace(
        num_requests=6,
        include_expert_ids=True,
        num_experts=cfg.num_experts,
        active_k=cfg.active_k,
        expert_tokens_per_request=5,
        seed=0,
    )
    pol = DynamicPrecisionPolicy(name="replay", hot_gpu_count=4, warm_ram_count=8)
    res = replay_dynamic_precision_trace(records, cfg, pol, LookaheadConfig(lookahead_depth=1, p_hit=0.8, bus_idle_only=True, seed=0))
    assert res.total_lookups == 6 * 5 * 4
    assert res.gpu_hits + res.ram_hits + res.nvme_misses == res.total_lookups

    empty = replay_dynamic_precision_trace([], cfg, pol)
    assert empty.num_tokens == 0
    assert empty.total_lookups == 0
    assert empty.tokens_per_sec == 0.0

    missing_rec = TraceRecord(timestamp_ms=0.0, session_id="s1", prefix_hash="", prompt_tokens=16, output_tokens=8, expert_ids=None)
    with pytest.raises(ValueError, match="missing expert_ids"):
        replay_dynamic_precision_trace([missing_rec], cfg, pol)

    with pytest.raises(ValueError, match="Unknown precision format"):
        DynamicPrecisionPolicy(name="bad_fmt", hot_format="int1")
    with pytest.raises(ValueError, match="non-increasing"):
        DynamicPrecisionPolicy(name="bad_order", hot_format="nvfp4", warm_format="fp8", cold_format="hqq_w2_g64")
    with pytest.raises(ValueError, match="master_copy_on_nvme"):
        DynamicPrecisionPolicy(name="no_master", upgrade_mode="degraded_first", master_copy_on_nvme=False)
    with pytest.raises(ValueError, match="confidence_threshold"):
        DynamicPrecisionPolicy(name="bad_conf", confidence_threshold=1.2)
    with pytest.raises(ValueError, match="out of range"):
        simulate_dynamic_precision_moe([[[0, 99]]], cfg, pol)
