"""Unit tests for the analytical edge deployment planner (NOT hardware measurements)."""

from __future__ import annotations

import math

import pytest
import torch

from inference_frontier.edge_planner import (
    DEFAULT_CONTEXT_LENGTHS,
    DEFAULT_DEVICE_KEYS,
    DEFAULT_MODEL_KEYS,
    DEFAULT_QUANT_KEYS,
    EDGE_HARDWARE_PRESETS,
    EDGE_MODEL_PRESETS,
    EDGE_RUNTIME_PROFILES,
    NVME_OFFLOAD_EFFICIENCY,
    QUANT_PRESETS,
    RAM_OFFLOAD_EFFICIENCY,
    build_edge_matrix,
    compute_kv_cache_gb,
    plan_edge_deployment,
    recommend_configs,
    run_benchmark,
)
from inference_frontier.hw_sim import HARDWARE_PRESETS, MODEL_PRESETS

torch.set_num_threads(1)


def test_presets_reuse_hw_sim_and_cover_required_matrix() -> None:
    # Reuse exact dataclass objects from hw_sim without duplicating them.
    assert EDGE_HARDWARE_PRESETS["m4_max_128gb"] is HARDWARE_PRESETS["m4_max_128gb"]
    assert (
        EDGE_HARDWARE_PRESETS["consumer_rtx_12gb_nvme"]
        is HARDWARE_PRESETS["consumer_rtx_12gb_nvme"]
    )
    assert EDGE_MODEL_PRESETS["qwen3_32b"] is MODEL_PRESETS["qwen3_32b"]
    assert EDGE_MODEL_PRESETS["llama3_70b"] is MODEL_PRESETS["llama3_70b"]
    assert (
        EDGE_MODEL_PRESETS["deepseek_v4_1_flash_763b_a16b"]
        is MODEL_PRESETS["deepseek_v4_1_flash_763b_a16b"]
    )

    assert set(DEFAULT_DEVICE_KEYS) == {
        "m4_max_128gb",
        "consumer_rtx_12gb_nvme",
        "rtx_a6000_48gb",
        "mobile_phone_npu_12gb",
    }
    assert set(DEFAULT_DEVICE_KEYS).issubset(EDGE_RUNTIME_PROFILES.keys())
    assert set(DEFAULT_QUANT_KEYS) == {"fp16_bf16", "q8_fp8", "q4_nvfp4", "q3", "q2"}
    assert DEFAULT_CONTEXT_LENGTHS == (4096, 32768, 131072)
    assert len(EDGE_MODEL_PRESETS) == 7

    # Published headline checks on added presets.
    a6000 = EDGE_HARDWARE_PRESETS["rtx_a6000_48gb"]
    assert a6000.hbm_capacity_gb == 48.0
    assert a6000.hbm_bw_gbs == 768.0
    assert a6000.fp8_tflops is None
    assert a6000.fp4_tflops is None

    phone = EDGE_HARDWARE_PRESETS["mobile_phone_npu_12gb"]
    assert phone.hbm_capacity_gb == 12.0
    assert 68.0 <= phone.hbm_bw_gbs <= 77.0
    assert phone.is_unified_memory is True
    assert phone.fp8_tflops == 45.0


def test_quantization_monotonicity_in_memory_and_speed() -> None:
    prev_weights = float("inf")
    prev_tok_s = 0.0
    for q_key in DEFAULT_QUANT_KEYS:
        res = plan_edge_deployment("m4_max_128gb", "qwen3_32b", q_key, context_len=4096)
        assert res.fits_fast_memory is True
        assert res.decode_regime == "memory_bound"
        assert res.weights_gb < prev_weights
        assert res.decode_tok_s > prev_tok_s
        prev_weights = res.weights_gb
        prev_tok_s = res.decode_tok_s


def test_kv_cache_modes_gqa_mla_and_hybrid_swa() -> None:
    # Standard GQA scales linearly with context length.
    kv_4k, mode_gqa, mla_gqa = compute_kv_cache_gb("llama3_1_8b", "q4_nvfp4", 4096)
    kv_32k, _, _ = compute_kv_cache_gb("llama3_1_8b", "q4_nvfp4", 32768)
    assert mode_gqa == "gqa"
    assert mla_gqa == 1.0
    assert math.isclose(kv_32k / kv_4k, 8.0, rel_tol=1e-12)

    # MLA achieves exact 8x reduction relative to uncompressed GQA-equivalent dims.
    kv_mla, mode_mla, eff_mla = compute_kv_cache_gb(
        "deepseek_v4_1_flash_763b_a16b", "q4_nvfp4", 32768
    )
    kv_no_mla, _, _ = compute_kv_cache_gb(
        "deepseek_v4_1_flash_763b_a16b", "q4_nvfp4", 32768, mla_ratio=1.0
    )
    assert mode_mla == "mla"
    assert eff_mla == 8.0
    assert math.isclose(kv_no_mla / kv_mla, 8.0, rel_tol=1e-12)

    # Hybrid SWA-1024 + global K=V (Gemma-4 26B-A4B) grows much slower than naive 30L full GQA.
    kv_g4_128k, mode_g4, _ = compute_kv_cache_gb("gemma4_26b_a4b", "q4_nvfp4", 131072)
    m_g4 = EDGE_MODEL_PRESETS["gemma4_26b_a4b"]
    naive_full_128k = (
        2.0
        * m_g4.n_layers
        * m_g4.n_kv_heads
        * m_g4.head_dim
        * QUANT_PRESETS["q4_nvfp4"].kv_bytes_per_elem
        * 131072
    ) / 1e9
    assert mode_g4 == "hybrid_swa_gqa"
    assert kv_g4_128k < naive_full_128k / 10.0

    # At ctx <= 1024 sliding window, doubling context doubles hybrid KV exactly.
    kv_g4_512, _, _ = compute_kv_cache_gb("gemma4_26b_a4b", "q4_nvfp4", 512)
    kv_g4_1024, _, _ = compute_kv_cache_gb("gemma4_26b_a4b", "q4_nvfp4", 1024)
    assert math.isclose(kv_g4_1024 / kv_g4_512, 2.0, rel_tol=1e-12)


def test_runtime_overhead_and_os_reservation_affect_fit() -> None:
    # M4 Max reserves 32 GB by default (96 GB usable), so Llama-3 70B Q8 (~75 GB) fits
    # while Qwen3 32B FP16 (~65.6 GB + ~17.2 GB KV@128K + buffers) also fits,
    # and Llama-3 70B FP16 (~141 GB) overflows to unified_flash_spill.
    m4_q8_70b = plan_edge_deployment("m4_max_128gb", "llama3_70b", "q8_fp8", context_len=4096)
    assert m4_q8_70b.os_reserved_fast_gb == 32.0
    assert m4_q8_70b.usable_fast_gb == 96.0
    assert m4_q8_70b.runtime_buffer_gb > 0.0
    assert m4_q8_70b.activation_gb > 0.0
    assert m4_q8_70b.fits_fast_memory is True
    assert m4_q8_70b.placement_tier == "fast_only"

    # A6000 48 GB fits Llama-3 70B Q4 at 4K, but spills KV+weights to RAM at 128K.
    a6000_4k = plan_edge_deployment("rtx_a6000_48gb", "llama3_70b", "q4_nvfp4", context_len=4096)
    a6000_128k = plan_edge_deployment(
        "rtx_a6000_48gb", "llama3_70b", "q4_nvfp4", context_len=131072
    )
    assert a6000_4k.fits_fast_memory is True
    assert a6000_4k.placement_tier == "fast_only"
    assert a6000_128k.fits_fast_memory is False
    assert a6000_128k.fits_fast_plus_ram is True
    assert a6000_128k.placement_tier == "fast_plus_ram"
    assert a6000_128k.decode_tok_s < a6000_4k.decode_tok_s


def test_offload_tier_transitions_and_penalties() -> None:
    # Consumer RTX 12GB + 64GB DDR5 + NVMe covers all 3 discrete tiers:
    fit_8b = plan_edge_deployment("consumer_rtx_12gb_nvme", "llama3_1_8b", "q4_nvfp4", 4096)
    ram_70b = plan_edge_deployment("consumer_rtx_12gb_nvme", "llama3_70b", "q4_nvfp4", 4096)
    nvme_763b = plan_edge_deployment(
        "consumer_rtx_12gb_nvme", "deepseek_v4_1_flash_763b_a16b", "q4_nvfp4", 4096
    )

    assert fit_8b.placement_tier == "fast_only"
    assert math.isclose(fit_8b.offload_penalty_factor, 1.0, rel_tol=1e-12)
    assert fit_8b.fast_read_frac == 1.0

    assert ram_70b.placement_tier == "fast_plus_ram"
    assert ram_70b.ram_read_frac > 0.0 and ram_70b.nvme_read_frac == 0.0
    assert ram_70b.offload_penalty_factor < 1.0
    assert math.isclose(
        ram_70b.fast_read_frac + ram_70b.ram_read_frac + ram_70b.nvme_read_frac,
        1.0,
        rel_tol=1e-12,
    )

    assert nvme_763b.placement_tier == "fast_ram_nvme"
    assert nvme_763b.nvme_read_frac > 0.0
    assert nvme_763b.offload_penalty_factor < ram_70b.offload_penalty_factor
    assert math.isclose(
        nvme_763b.fast_read_frac + nvme_763b.ram_read_frac + nvme_763b.nvme_read_frac,
        1.0,
        rel_tol=1e-12,
    )

    # Unified-memory devices spill directly to flash/SSD rather than separate host RAM.
    phone_32b = plan_edge_deployment("mobile_phone_npu_12gb", "qwen3_32b", "q4_nvfp4", 4096)
    assert phone_32b.placement_tier == "unified_flash_spill"
    assert phone_32b.ram_read_frac == 0.0
    assert phone_32b.nvme_read_frac > 0.0
    assert 0.0 < RAM_OFFLOAD_EFFICIENCY < 1.0
    assert 0.0 < NVME_OFFLOAD_EFFICIENCY < RAM_OFFLOAD_EFFICIENCY


def test_moe_hot_expert_hit_respects_physical_active_cap() -> None:
    base = plan_edge_deployment(
        "m4_max_128gb", "deepseek_v4_1_flash_763b_a16b", "q4_nvfp4", context_len=4096
    )
    zipf = plan_edge_deployment(
        "m4_max_128gb",
        "deepseek_v4_1_flash_763b_a16b",
        "q4_nvfp4",
        context_len=4096,
        moe_hot_expert_hit=0.80,
    )
    assert zipf.fast_read_frac > base.fast_read_frac
    assert zipf.decode_tok_s > base.decode_tok_s

    # Even if hit=1.0 is requested on 12 GB phone where 9 GB active > 5.7 GB usable, cap applies.
    phone_ds = plan_edge_deployment(
        "mobile_phone_npu_12gb",
        "deepseek_v4_1_flash_763b_a16b",
        "q4_nvfp4",
        context_len=4096,
        moe_hot_expert_hit=1.0,
    )
    assert phone_ds.fast_read_frac < 1.0
    assert phone_ds.nvme_read_frac > 0.0


def test_recommend_configs_filters_and_ranks() -> None:
    for d_key in DEFAULT_DEVICE_KEYS:
        recs = recommend_configs(d_key, min_tok_s=10.0, context_len=8192)
        assert len(recs) >= 1
        params = [EDGE_MODEL_PRESETS[r.model].total_params_b for r in recs]
        assert params == sorted(params, reverse=True)
        for r in recs:
            assert r.device == d_key
            assert r.fits_fast_memory is True
            assert r.decode_tok_s >= 10.0
            assert r.context_len == 8192

    # Unreachable throughput returns empty list.
    assert recommend_configs("mobile_phone_npu_12gb", min_tok_s=1e6, context_len=8192) == []

    # one_per_model=False returns multiple quants for fitting models.
    expanded = recommend_configs(
        "mobile_phone_npu_12gb", min_tok_s=10.0, context_len=8192, one_per_model=False
    )
    dedup = recommend_configs(
        "mobile_phone_npu_12gb", min_tok_s=10.0, context_len=8192, one_per_model=True
    )
    assert len(expanded) > len(dedup)


def test_input_validation_errors() -> None:
    with pytest.raises(KeyError):
        plan_edge_deployment("nonexistent_device", "qwen2_5_1_5b", "q4_nvfp4")
    with pytest.raises(KeyError):
        plan_edge_deployment("m4_max_128gb", "nonexistent_model", "q4_nvfp4")
    with pytest.raises(KeyError):
        plan_edge_deployment("m4_max_128gb", "qwen2_5_1_5b", "nonexistent_quant")
    with pytest.raises(ValueError):
        plan_edge_deployment("m4_max_128gb", "qwen2_5_1_5b", "q4_nvfp4", context_len=0)
    with pytest.raises(ValueError):
        plan_edge_deployment("m4_max_128gb", "qwen2_5_1_5b", "q4_nvfp4", moe_hot_expert_hit=1.5)
    with pytest.raises(ValueError):
        recommend_configs("m4_max_128gb", min_tok_s=-1.0)


def test_full_matrix_finite_and_run_benchmark_markdown() -> None:
    matrix = build_edge_matrix()
    expected_len = (
        len(DEFAULT_DEVICE_KEYS)
        * len(DEFAULT_MODEL_KEYS)
        * len(DEFAULT_QUANT_KEYS)
        * len(DEFAULT_CONTEXT_LENGTHS)
    )
    assert len(matrix) == expected_len
    for r in matrix:
        assert r.simulation_tag == "analytical_edge_planner_simulation"
        assert math.isfinite(r.decode_tok_s) and r.decode_tok_s > 0.0
        assert math.isfinite(r.ttft_ms) and r.ttft_ms > 0.0
        assert math.isfinite(r.total_required_gb) and r.total_required_gb > 0.0

    md = run_benchmark()
    assert "analytical simulation, not hardware measurement" in md
    assert "## 1. Edge Hardware Profiles" in md
    assert "## 2. Model Matrix & KV Cache Scaling" in md
    assert "## 3. Cross-Device Fit & Decode" in md
    assert "## 4. Quantization Sweep at 32K Context" in md
    assert "## 5. Recommended Configs" in md
    for m_key in DEFAULT_MODEL_KEYS:
        assert EDGE_MODEL_PRESETS[m_key].label in md
