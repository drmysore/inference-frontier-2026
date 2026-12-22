"""Multi-hardware analytical roofline & 30-repo inference stack simulator.

DISCLAIMER:
    Every number produced by this module is an **analytical roofline / queueing
    simulation** derived from approximate published hardware specifications and
    first-order FLOPs/byte models. These are NOT physical GPU, Apple Silicon, or
    NVMe benchmark measurements.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Sequence

Precision = Literal["bf16", "fp8", "fp4"]

# Approximate bytes per stored parameter / KV element.
# FP4 weights include NVFP4-style E4M3 block-16 scale overhead (4.5 bits/param).
WEIGHT_BYTES_PER_PARAM: dict[str, float] = {
    "bf16": 2.0,
    "fp8": 1.0,
    "fp4": 0.5625,
}
KV_BYTES_PER_ELEM: dict[str, float] = {
    "bf16": 2.0,
    "fp8": 1.0,
    "fp4": 0.5,
}

# Analytical efficiency factors (constant across comparisons unless noted).
# Clearly documented so callers understand raw vs. effective roofline numbers.
COMPUTE_EFFICIENCY = 0.60
MEMORY_EFFICIENCY = 0.80


@dataclass(frozen=True)
class HardwareSpec:
    """Approximate published hardware specification for roofline modeling."""

    key: str
    label: str
    hbm_capacity_gb: float
    hbm_bw_gbs: float
    ram_capacity_gb: float
    ram_bw_gbs: float
    nvme_bw_gbs: float
    bf16_tflops: float
    fp8_tflops: float | None
    fp4_tflops: float | None
    interconnect_gbs: float
    interconnect_bi_gbs: float
    is_unified_memory: bool = False
    notes: str = ""


@dataclass(frozen=True)
class ModelSpec:
    """Model architecture parameters for FLOPs, weight, and KV-cache sizing."""

    key: str
    label: str
    total_params_b: float
    active_params_b: float
    n_layers: int
    n_kv_heads: int
    head_dim: int
    d_model: int
    is_moe: bool = False
    default_mla_ratio: float = 1.0
    notes: str = ""


@dataclass(frozen=True)
class RooflineResult:
    """Output of an analytical roofline / queueing estimate (not measured)."""

    model: str
    hardware: str
    precision_requested: str
    compute_precision_used: str
    native_compute_supported: bool
    batch_size: int
    seq_len: int
    mla_ratio: float
    spec_speedup: float
    disagg_pd: bool
    weights_gb: float
    active_weights_gb: float
    kv_cache_gb: float
    total_mem_gb: float
    fits_in_hbm: bool
    requires_offload: bool
    fits_in_hbm_plus_ram: bool
    offload_tier: str
    fast_hit_used: float
    effective_bw_gbs: float
    effective_tflops: float
    ridge_point: float
    prefill_flops: float
    prefill_bytes: float
    prefill_ai: float
    prefill_regime: Literal["compute_bound", "memory_bound"]
    decode_flops: float
    decode_bytes: float
    decode_ai: float
    decode_regime: Literal["compute_bound", "memory_bound"]
    kv_transfer_ms: float
    ttft_ms: float
    tpot_ms: float
    decode_tok_s: float
    per_stream_tok_s: float
    simulation_tag: str = "analytical_roofline_simulation"


@dataclass(frozen=True)
class RepoProfile:
    """Analytical simulation profile for one repository in TOP_30_INFERENCE_REPOS_2026."""

    rank: int
    repo: str
    primary_hw: str
    optimization_axis: str
    default_model: str
    precision: Precision
    batch_size: int
    seq_len: int
    mla_ratio: float = 1.0
    spec_speedup: float = 1.0
    disagg_pd: bool = False
    expert_offload_fast_hit: float = 1.0
    notes: str = ""


# Approximate published hardware specs (NOT measured).
HARDWARE_PRESETS: dict[str, HardwareSpec] = {
    "gb200_nvl72_gpu": HardwareSpec(
        key="gb200_nvl72_gpu",
        label="NVIDIA GB200/B200 (1 GPU)",
        hbm_capacity_gb=192.0,
        hbm_bw_gbs=8000.0,
        ram_capacity_gb=480.0,
        ram_bw_gbs=450.0,
        nvme_bw_gbs=14.0,
        bf16_tflops=2250.0,
        fp8_tflops=4500.0,
        fp4_tflops=9000.0,
        interconnect_gbs=900.0,
        interconnect_bi_gbs=1800.0,
        is_unified_memory=False,
        notes="Approx. dense Tensor Core specs (~2.25/4.5/9.0 PFLOPS), 192 GB HBM3e @ ~8 TB/s, NVLink 900 GB/s uni / 1.8 TB/s bi.",
    ),
    "mi355x": HardwareSpec(
        key="mi355x",
        label="AMD Instinct MI355X",
        hbm_capacity_gb=288.0,
        hbm_bw_gbs=8000.0,
        ram_capacity_gb=512.0,
        ram_bw_gbs=400.0,
        nvme_bw_gbs=14.0,
        bf16_tflops=2500.0,
        fp8_tflops=5000.0,
        fp4_tflops=10000.0,
        interconnect_gbs=896.0,
        interconnect_bi_gbs=1792.0,
        is_unified_memory=False,
        notes="Approx. published MI355X class: 288 GB HBM3e @ ~8 TB/s, ~2.5/5.0/10.0 PFLOPS BF16/FP8/FP4, Infinity Fabric ~896 GB/s.",
    ),
    "h200": HardwareSpec(
        key="h200",
        label="NVIDIA H200 SXM",
        hbm_capacity_gb=141.0,
        hbm_bw_gbs=4800.0,
        ram_capacity_gb=512.0,
        ram_bw_gbs=380.0,
        nvme_bw_gbs=12.0,
        bf16_tflops=989.0,
        fp8_tflops=1979.0,
        fp4_tflops=None,
        interconnect_gbs=450.0,
        interconnect_bi_gbs=900.0,
        is_unified_memory=False,
        notes="Approx. dense SXM specs: 141 GB HBM3e @ 4.8 TB/s, BF16 ~989 TFLOPS, FP8 ~1979 TFLOPS, no native FP4.",
    ),
    "m4_max_128gb": HardwareSpec(
        key="m4_max_128gb",
        label="Apple M4 Max (128 GB)",
        hbm_capacity_gb=128.0,
        hbm_bw_gbs=546.0,
        ram_capacity_gb=0.0,
        ram_bw_gbs=0.0,
        nvme_bw_gbs=7.0,
        bf16_tflops=54.0,
        fp8_tflops=None,
        fp4_tflops=None,
        interconnect_gbs=0.0,
        interconnect_bi_gbs=0.0,
        is_unified_memory=True,
        notes="Approx. Apple M4 Max 40-core GPU: 128 GB unified @ 546 GB/s, BF16/FP16 ~54 TFLOPS, no native FP8/FP4.",
    ),
    "consumer_rtx_12gb_nvme": HardwareSpec(
        key="consumer_rtx_12gb_nvme",
        label="Consumer 12 GB VRAM + 64 GB DDR5 + NVMe",
        hbm_capacity_gb=12.0,
        hbm_bw_gbs=504.0,
        ram_capacity_gb=64.0,
        ram_bw_gbs=80.0,
        nvme_bw_gbs=7.0,
        bf16_tflops=58.0,
        fp8_tflops=116.0,
        fp4_tflops=None,
        interconnect_gbs=32.0,
        interconnect_bi_gbs=64.0,
        is_unified_memory=False,
        notes="Approx. consumer desktop tier (RTX 4070-class): 12 GB @ 504 GB/s + 64 GB DDR5 @ 80 GB/s + Gen4 NVMe @ 7 GB/s; PCIe Gen4 ~32 GB/s.",
    ),
}

MODEL_PRESETS: dict[str, ModelSpec] = {
    "llama3_70b": ModelSpec(
        key="llama3_70b",
        label="Llama-3 70B",
        total_params_b=70.6,
        active_params_b=70.6,
        n_layers=80,
        n_kv_heads=8,
        head_dim=128,
        d_model=8192,
        is_moe=False,
        default_mla_ratio=1.0,
        notes="Dense 70.6B GQA-8 baseline.",
    ),
    "deepseek_v4_1_flash_763b_a16b": ModelSpec(
        key="deepseek_v4_1_flash_763b_a16b",
        label="DeepSeek-V4.1-Flash 763B-A16B",
        total_params_b=763.0,
        active_params_b=16.0,
        n_layers=61,
        n_kv_heads=8,
        head_dim=128,
        d_model=7168,
        is_moe=True,
        default_mla_ratio=8.0,
        notes="Sparse MoE 763B total / 16B active; architectural dims approx. DeepSeek V3/V4 class.",
    ),
    "qwen3_32b": ModelSpec(
        key="qwen3_32b",
        label="Qwen3 32B",
        total_params_b=32.8,
        active_params_b=32.8,
        n_layers=64,
        n_kv_heads=8,
        head_dim=128,
        d_model=5120,
        is_moe=False,
        default_mla_ratio=1.0,
        notes="Dense 32.8B GQA-8 model.",
    ),
    "kimi_k3_2_78t_moe": ModelSpec(
        key="kimi_k3_2_78t_moe",
        label="Kimi K3 2.78T MoE",
        total_params_b=2780.0,
        active_params_b=48.0,
        n_layers=96,
        n_kv_heads=8,
        head_dim=128,
        d_model=8192,
        is_moe=True,
        default_mla_ratio=8.0,
        notes="Extreme sparse MoE (2.78T total); active params/layers approx. for analytical simulation.",
    ),
}


def _resolve_model(model: ModelSpec | str) -> ModelSpec:
    if isinstance(model, ModelSpec):
        return model
    if model in MODEL_PRESETS:
        return MODEL_PRESETS[model]
    raise KeyError(f"Unknown model preset {model!r}. Available: {sorted(MODEL_PRESETS)}")


def _resolve_hw(hw: HardwareSpec | str) -> HardwareSpec:
    if isinstance(hw, HardwareSpec):
        return hw
    if hw in HARDWARE_PRESETS:
        return HARDWARE_PRESETS[hw]
    raise KeyError(f"Unknown hardware preset {hw!r}. Available: {sorted(HARDWARE_PRESETS)}")


def _resolve_compute_tflops(hw: HardwareSpec, precision: str) -> tuple[float, str, bool]:
    if precision == "bf16":
        return hw.bf16_tflops, "bf16", True
    if precision == "fp8":
        if hw.fp8_tflops is not None and hw.fp8_tflops > 0:
            return hw.fp8_tflops, "fp8", True
        return hw.bf16_tflops, "bf16", False
    if precision == "fp4":
        if hw.fp4_tflops is not None and hw.fp4_tflops > 0:
            return hw.fp4_tflops, "fp4", True
        if hw.fp8_tflops is not None and hw.fp8_tflops > 0:
            return hw.fp8_tflops, "fp8", False
        return hw.bf16_tflops, "bf16", False
    raise ValueError(f"Unsupported precision {precision!r}; expected 'bf16', 'fp8', or 'fp4'.")


def estimate_roofline(
    model: ModelSpec | str,
    hw: HardwareSpec | str,
    precision: Precision = "bf16",
    batch_size: int = 1,
    seq_len: int = 4096,
    mla_ratio: float = 1.0,
    spec_speedup: float = 1.0,
    disagg_pd: bool = False,
    expert_offload_fast_hit: float = 1.0,
) -> RooflineResult:
    """Compute an analytical roofline / queueing estimate (NOT a physical measurement).

    Args:
        model: ``ModelSpec`` instance or key in ``MODEL_PRESETS``.
        hw: ``HardwareSpec`` instance or key in ``HARDWARE_PRESETS``.
        precision: Storage/compute precision (``"bf16"``, ``"fp8"``, ``"fp4"``).
            When the target hardware lacks native FP4/FP8 Tensor Cores, storage
            still uses the requested precision (weight-only quantization) while
            compute falls back to the fastest natively supported precision.
        batch_size: Concurrent decode batch size (>= 1).
        seq_len: Context length in tokens per sequence (>= 1).
        mla_ratio: KV-cache compression ratio (> 0); divides KV-cache size exactly.
        spec_speedup: Speculative decoding accepted-length throughput multiplier (> 0).
        disagg_pd: If True, removes colocated P/D contention and adds KV-transfer
            latency over ``hw.interconnect_gbs`` to TTFT only.
        expert_offload_fast_hit: Fraction of active reads served from the fast tier
            (HBM/VRAM/unified) when weights+KV exceed fast memory capacity.
            When left at the default ``1.0`` on an overflowing model, no Zipf cache
            hit assumption is applied and the fast-tier share is capped to the
            raw capacity ratio ``hbm_capacity_gb / total_mem_gb``.
    """
    m = _resolve_model(model)
    h = _resolve_hw(hw)

    if precision not in WEIGHT_BYTES_PER_PARAM:
        raise ValueError(f"Unsupported precision {precision!r}; expected 'bf16', 'fp8', or 'fp4'.")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if seq_len < 1:
        raise ValueError(f"seq_len must be >= 1, got {seq_len}")
    if mla_ratio <= 0:
        raise ValueError(f"mla_ratio must be > 0, got {mla_ratio}")
    if spec_speedup <= 0:
        raise ValueError(f"spec_speedup must be > 0, got {spec_speedup}")
    if not (0.0 <= expert_offload_fast_hit <= 1.0):
        raise ValueError(
            f"expert_offload_fast_hit must be in [0, 1], got {expert_offload_fast_hit}"
        )

    w_bytes = WEIGHT_BYTES_PER_PARAM[precision]
    kv_elem_bytes = KV_BYTES_PER_ELEM[precision]

    # Decimal GB (1e9 bytes) matches bandwidth specs (GB/s) directly.
    weights_gb = m.total_params_b * w_bytes
    active_weights_gb = m.active_params_b * w_bytes

    base_kv_bytes_per_tok = 2.0 * m.n_layers * m.n_kv_heads * m.head_dim * kv_elem_bytes
    kv_bytes_per_tok = base_kv_bytes_per_tok / mla_ratio
    kv_cache_gb = (batch_size * seq_len * kv_bytes_per_tok) / 1e9

    total_mem_gb = weights_gb + kv_cache_gb
    fits_in_hbm = total_mem_gb <= h.hbm_capacity_gb
    requires_offload = not fits_in_hbm
    ram_extra_gb = 0.0 if h.is_unified_memory else h.ram_capacity_gb
    fits_in_hbm_plus_ram = total_mem_gb <= (h.hbm_capacity_gb + ram_extra_gb)

    # Effective memory bandwidth (harmonic mean across tiered reads).
    if not requires_offload:
        offload_tier = "hbm_only"
        fast_hit_used = 1.0
        eff_bw_raw = h.hbm_bw_gbs
    else:
        raw_cap_ratio = min(1.0, h.hbm_capacity_gb / max(total_mem_gb, 1e-12))
        if expert_offload_fast_hit >= 1.0:
            # No speculative hot-expert caching assumption when left at default 1.0.
            fast_hit_used = raw_cap_ratio
        elif m.is_moe:
            # MoE hot-expert caching can keep a larger share of *active* experts in VRAM,
            # physically bounded by how much active state fits in HBM/VRAM.
            max_active_ratio = min(1.0, h.hbm_capacity_gb / max(active_weights_gb, 1e-12))
            fast_hit_used = min(expert_offload_fast_hit, max_active_ratio)
        else:
            fast_hit_used = min(expert_offload_fast_hit, raw_cap_ratio)

        p_miss = 1.0 - fast_hit_used
        if h.is_unified_memory or ram_extra_gb <= 0.0 or h.ram_bw_gbs <= 0.0:
            offload_tier = "unified_ssd_spill"
            p_ram = 0.0
            p_nvme = p_miss
        elif fits_in_hbm_plus_ram:
            offload_tier = "hbm_plus_ram"
            p_ram = p_miss
            p_nvme = 0.0
        else:
            offload_tier = "hbm_ram_nvme"
            overflow_gb = max(total_mem_gb - h.hbm_capacity_gb, 1e-12)
            ram_share = min(1.0, ram_extra_gb / overflow_gb)
            p_ram = p_miss * ram_share
            p_nvme = p_miss - p_ram

        inv_bw = fast_hit_used / h.hbm_bw_gbs
        if p_ram > 0.0:
            inv_bw += p_ram / h.ram_bw_gbs
        if p_nvme > 0.0:
            inv_bw += p_nvme / h.nvme_bw_gbs
        eff_bw_raw = 1.0 / inv_bw

    peak_tflops, compute_prec, native_supported = _resolve_compute_tflops(h, precision)
    eff_tflops = peak_tflops * COMPUTE_EFFICIENCY
    eff_bw_gbs = eff_bw_raw * MEMORY_EFFICIENCY
    ridge_point = (eff_tflops * 1e12) / (eff_bw_gbs * 1e9)

    # Prefill FLOPs & memory traffic for batch_size * seq_len prompt tokens.
    total_prefill_tokens = batch_size * seq_len
    prefill_linear_flops = 2.0 * (m.active_params_b * 1e9) * total_prefill_tokens
    prefill_attn_flops = 2.0 * m.n_layers * batch_size * (seq_len ** 2) * m.d_model
    prefill_flops = prefill_linear_flops + prefill_attn_flops

    # For large MoE prefills, routers activate most experts across the prompt.
    prefill_weight_gb = (
        weights_gb if (m.is_moe and total_prefill_tokens >= 128) else active_weights_gb
    )
    prefill_bytes = (prefill_weight_gb + kv_cache_gb) * 1e9
    prefill_ai = prefill_flops / prefill_bytes
    prefill_regime: Literal["compute_bound", "memory_bound"] = (
        "compute_bound" if prefill_ai >= ridge_point else "memory_bound"
    )

    # Decode FLOPs & memory traffic for 1 output step across batch_size streams.
    decode_linear_flops = 2.0 * (m.active_params_b * 1e9) * batch_size
    decode_attn_flops = 2.0 * m.n_layers * batch_size * seq_len * m.d_model
    decode_flops = decode_linear_flops + decode_attn_flops
    decode_bytes = (active_weights_gb + kv_cache_gb) * 1e9
    decode_ai = decode_flops / decode_bytes
    decode_regime: Literal["compute_bound", "memory_bound"] = (
        "compute_bound" if decode_ai >= ridge_point else "memory_bound"
    )

    # Ideal roofline times (seconds) with analytical efficiency factors.
    t_prefill_s = max(
        prefill_flops / (eff_tflops * 1e12),
        prefill_bytes / (eff_bw_gbs * 1e9),
    )
    t_decode_s = max(
        decode_flops / (eff_tflops * 1e12),
        decode_bytes / (eff_bw_gbs * 1e9),
    )

    # Simple analytical P/D contention / queueing model:
    # Colocated serving suffers interference as batch size grows; disaggregated P/D
    # isolates decode/prefill pools at the cost of interconnect KV transfer in TTFT.
    if disagg_pd:
        prefill_contention = 1.0
        decode_contention = 1.0
        kv_transfer_ms = (
            (kv_cache_gb / h.interconnect_gbs) * 1000.0 if h.interconnect_gbs > 0.0 else 0.0
        )
    else:
        prefill_contention = min(1.6, 1.0 + 0.015 * max(0, batch_size - 1))
        decode_contention = min(2.5, 1.0 + 0.03 * max(0, batch_size - 1))
        kv_transfer_ms = 0.0

    ttft_ms = t_prefill_s * prefill_contention * 1000.0 + kv_transfer_ms
    tpot_ms = (t_decode_s * decode_contention * 1000.0) / spec_speedup
    decode_tok_s = (batch_size * 1000.0) / tpot_ms
    per_stream_tok_s = 1000.0 / tpot_ms

    return RooflineResult(
        model=m.key,
        hardware=h.key,
        precision_requested=precision,
        compute_precision_used=compute_prec,
        native_compute_supported=native_supported,
        batch_size=batch_size,
        seq_len=seq_len,
        mla_ratio=mla_ratio,
        spec_speedup=spec_speedup,
        disagg_pd=disagg_pd,
        weights_gb=weights_gb,
        active_weights_gb=active_weights_gb,
        kv_cache_gb=kv_cache_gb,
        total_mem_gb=total_mem_gb,
        fits_in_hbm=fits_in_hbm,
        requires_offload=requires_offload,
        fits_in_hbm_plus_ram=fits_in_hbm_plus_ram,
        offload_tier=offload_tier,
        fast_hit_used=fast_hit_used,
        effective_bw_gbs=eff_bw_gbs,
        effective_tflops=eff_tflops,
        ridge_point=ridge_point,
        prefill_flops=prefill_flops,
        prefill_bytes=prefill_bytes,
        prefill_ai=prefill_ai,
        prefill_regime=prefill_regime,
        decode_flops=decode_flops,
        decode_bytes=decode_bytes,
        decode_ai=decode_ai,
        decode_regime=decode_regime,
        kv_transfer_ms=kv_transfer_ms,
        ttft_ms=ttft_ms,
        tpot_ms=tpot_ms,
        decode_tok_s=decode_tok_s,
        per_stream_tok_s=per_stream_tok_s,
    )


# Structured profiles for all 30 repositories in docs/TOP_30_INFERENCE_REPOS_2026.md.
# Non-LLM or non-GPU engines (audio.cpp, FreeVideo, laya-mlx, covex-neuron) are mapped
# to explicit analytical roofline proxies noted in `notes`.
REPO_PROFILES: tuple[RepoProfile, ...] = (
    RepoProfile(1, "Niko1221/Strata", "consumer_rtx_12gb_nvme", "moe_tiering",
                "deepseek_v4_1_flash_763b_a16b", "fp4", 1, 4096, mla_ratio=8.0,
                expert_offload_fast_hit=0.70, notes="Consumer 12GB+RAM MoE tiering (strata-dsv41)."),
    RepoProfile(2, "JustVugg/colibri", "consumer_rtx_12gb_nvme", "moe_tiering",
                "deepseek_v4_1_flash_763b_a16b", "fp4", 1, 4096, mla_ratio=8.0,
                expert_offload_fast_hit=0.65, notes="Pure-C hot/warm/cold GPU->RAM->NVMe MoE engine."),
    RepoProfile(3, "deepseek-ai/DeepInfer", "gb200_nvl72_gpu", "kernel",
                "deepseek_v4_1_flash_763b_a16b", "fp8", 32, 4096, mla_ratio=8.0,
                disagg_pd=True, notes="Official DeepSeek EP/CUDA Blackwell serving stack (single-GPU slice proxy)."),
    RepoProfile(4, "jundot/omlx", "m4_max_128gb", "kv_cache",
                "qwen3_32b", "fp4", 4, 8192, mla_ratio=1.0,
                notes="Apple Silicon continuous batching + SSD KV-cache persistence."),
    RepoProfile(5, "antirez/ds4", "m4_max_128gb", "runtime",
                "deepseek_v4_1_flash_763b_a16b", "fp4", 1, 4096, mla_ratio=8.0,
                expert_offload_fast_hit=0.35, notes="Minimalist Metal/CUDA/ROCm DeepSeek-4 runner."),
    RepoProfile(6, "magnitudedev/magnitude", "consumer_rtx_12gb_nvme", "moe_tiering",
                "deepseek_v4_1_flash_763b_a16b", "fp4", 1, 4096, mla_ratio=8.0,
                expert_offload_fast_hit=0.60, notes="Auto-striped GPU/RAM/SSD tiered engine."),
    RepoProfile(7, "FlashML-org/FreeToken", "consumer_rtx_12gb_nvme", "moe_tiering",
                "llama3_70b", "fp4", 1, 4096,
                expert_offload_fast_hit=0.50, notes="Desktop serving engine with memory offloading."),
    RepoProfile(8, "FareedKhan-dev/kimi-k3-in-c", "consumer_rtx_12gb_nvme", "moe_tiering",
                "kimi_k3_2_78t_moe", "fp4", 1, 2048, mla_ratio=8.0,
                expert_offload_fast_hit=0.25, notes="Portable C99 mmap streaming proxy for 2.78T Kimi K3."),
    RepoProfile(9, "jesdga95/basalt", "gb200_nvl72_gpu", "quantization",
                "llama3_70b", "fp4", 8, 4096,
                notes="Blackwell SM100/SM120 native NVFP4/microscaling local engine."),
    RepoProfile(10, "drumih/turbo-fieldfare", "m4_max_128gb", "quantization",
                "qwen3_32b", "fp4", 1, 4096,
                notes="Compact quantized MoE/small-model laptop proxy (Gemma-4-26B class)."),
    RepoProfile(11, "mizorewww/laya-mlx", "m4_max_128gb", "runtime",
                "qwen3_32b", "bf16", 1, 512,
                notes="Short-context typed decision runtime proxy on MLX."),
    RepoProfile(12, "FlashML-org/FreeVideo", "consumer_rtx_12gb_nvme", "moe_tiering",
                "qwen3_32b", "fp4", 1, 4096,
                expert_offload_fast_hit=0.55, notes="Adaptive video-gen offload proxy (8GB VRAM+16GB RAM tier)."),
    RepoProfile(13, "0xShug0/audio.cpp", "consumer_rtx_12gb_nvme", "runtime",
                "qwen3_32b", "fp8", 1, 1024,
                notes="Pure C++ ggml real-time audio pipeline proxy."),
    RepoProfile(14, "incoai/splash", "m4_max_128gb", "kernel",
                "qwen3_32b", "fp4", 1, 4096,
                notes="Model-co-designed Metal runtime for Apple Silicon."),
    RepoProfile(15, "Covex-Code/covex-neuron", "mi355x", "kernel",
                "llama3_70b", "fp8", 16, 4096,
                notes="AWS Trainium/NKI custom-kernel serving proxy on non-NVIDIA high-HBM ASIC."),
    RepoProfile(16, "lightseekorg/tokenspeed", "gb200_nvl72_gpu", "runtime",
                "llama3_70b", "fp8", 16, 4096, disagg_pd=True,
                notes="C++ control plane / Python exec split for bursty agentic serving."),
    RepoProfile(17, "ashhart/TensorFold", "m4_max_128gb", "runtime",
                "qwen3_32b", "fp8", 1, 4096,
                notes="Portable Metal/CUDA/Vulkan unified inference backend."),
    RepoProfile(18, "cloudflareresearch/infire", "gb200_nvl72_gpu", "pd_disagg",
                "llama3_70b", "fp8", 16, 8192, disagg_pd=True,
                notes="Rust engine + Mooncake RDMA disaggregated prefill."),
    RepoProfile(19, "z-lab/dflash", "gb200_nvl72_gpu", "speculative",
                "llama3_70b", "fp8", 4, 4096, spec_speedup=3.5,
                notes="DFlash block-diffusion speculative decoding (conservative 3.5x modeled speedup)."),
    RepoProfile(20, "sgl-project/SpecForge", "gb200_nvl72_gpu", "speculative",
                "qwen3_32b", "fp8", 8, 4096, spec_speedup=2.8,
                notes="EAGLE-3/DFlash/DFlash2 drafter pipeline into SGLang (2.8x modeled speedup)."),
    RepoProfile(21, "ai-dynamo/dynamo", "gb200_nvl72_gpu", "pd_disagg",
                "llama3_70b", "fp4", 32, 8192, disagg_pd=True,
                notes="NVIDIA Rust/Python P/D orchestration + KV-aware routing."),
    RepoProfile(22, "llm-d/llm-d", "mi355x", "pd_disagg",
                "llama3_70b", "fp8", 32, 8192, disagg_pd=True,
                notes="Kubernetes-native heterogeneous fleet P/D disaggregation stack."),
    RepoProfile(23, "kvcache-ai/Mooncake", "gb200_nvl72_gpu", "pd_disagg",
                "deepseek_v4_1_flash_763b_a16b", "fp8", 16, 16384, mla_ratio=8.0, disagg_pd=True,
                notes="KV-cache-centric RDMA disaggregated serving + EP."),
    RepoProfile(24, "LMCache/LMCache", "h200", "kv_cache",
                "llama3_70b", "fp8", 16, 16384, mla_ratio=2.0,
                notes="Tiered GPU/DRAM/SSD KV reuse (2.0x effective KV reduction modeled)."),
    RepoProfile(25, "ai-dynamo/nixl", "gb200_nvl72_gpu", "pd_disagg",
                "llama3_70b", "fp8", 32, 8192, disagg_pd=True,
                notes="NIXL async point-to-point KV transfer backbone."),
    RepoProfile(26, "ggml-org/llama.cpp", "consumer_rtx_12gb_nvme", "quantization",
                "qwen3_32b", "fp4", 1, 4096,
                notes="Cross-platform GGUF baseline (Q4-class weight sizing)."),
    RepoProfile(27, "vllm-project/vllm", "h200", "runtime",
                "llama3_70b", "fp8", 32, 4096,
                notes="Production PagedAttention/V1 continuous batching baseline."),
    RepoProfile(28, "sgl-project/sglang", "gb200_nvl72_gpu", "runtime",
                "llama3_70b", "fp8", 32, 4096, spec_speedup=2.2,
                notes="RadixAttention + overlap scheduling + native spec decode."),
    RepoProfile(29, "flashinfer-ai/flashinfer", "gb200_nvl72_gpu", "kernel",
                "llama3_70b", "fp4", 32, 8192,
                notes="Paged/radix attention & MoE kernels with Autotuner v2."),
    RepoProfile(30, "deepseek-ai/FlashMLA", "gb200_nvl72_gpu", "kv_cache",
                "deepseek_v4_1_flash_763b_a16b", "fp8", 16, 16384, mla_ratio=8.0,
                notes="Hopper/Blackwell MLA low-KV decoding kernels (~8x KV compression)."),
)

DEFAULT_MATRIX_HARDWARE: tuple[str, ...] = (
    "gb200_nvl72_gpu",
    "mi355x",
    "m4_max_128gb",
    "consumer_rtx_12gb_nvme",
)


def simulate_top30_matrix(
    hw_keys: Sequence[str] = DEFAULT_MATRIX_HARDWARE,
) -> list[dict[str, Any]]:
    """Run analytical roofline simulations for all 30 repos across target hardware.

    Returns one dict per ``REPO_PROFILES`` entry containing repo metadata and
    nested ``hardware`` results keyed by hardware preset name.
    """
    rows: list[dict[str, Any]] = []
    for profile in REPO_PROFILES:
        hw_results: dict[str, dict[str, Any]] = {}
        for hw_key in hw_keys:
            res = estimate_roofline(
                model=profile.default_model,
                hw=hw_key,
                precision=profile.precision,
                batch_size=profile.batch_size,
                seq_len=profile.seq_len,
                mla_ratio=profile.mla_ratio,
                spec_speedup=profile.spec_speedup,
                disagg_pd=profile.disagg_pd,
                expert_offload_fast_hit=profile.expert_offload_fast_hit,
            )
            hw_results[hw_key] = {
                "tok_s": res.decode_tok_s,
                "per_stream_tok_s": res.per_stream_tok_s,
                "ttft_ms": res.ttft_ms,
                "tpot_ms": res.tpot_ms,
                "fits_in_hbm": res.fits_in_hbm,
                "requires_offload": res.requires_offload,
                "offload_tier": res.offload_tier,
                "decode_regime": res.decode_regime,
                "prefill_regime": res.prefill_regime,
                "total_mem_gb": res.total_mem_gb,
                "kv_cache_gb": res.kv_cache_gb,
                "effective_bw_gbs": res.effective_bw_gbs,
            }
        rows.append(
            {
                "rank": profile.rank,
                "repo": profile.repo,
                "primary_hw": profile.primary_hw,
                "axis": profile.optimization_axis,
                "model": profile.default_model,
                "precision": profile.precision,
                "batch_size": profile.batch_size,
                "seq_len": profile.seq_len,
                "mla_ratio": profile.mla_ratio,
                "spec_speedup": profile.spec_speedup,
                "disagg_pd": profile.disagg_pd,
                "simulation_tag": "analytical_roofline_simulation",
                "hardware": hw_results,
            }
        )
    return rows


def format_top30_summary_table(
    rows: Sequence[dict[str, Any]] | None = None,
    hw_keys: Sequence[str] = DEFAULT_MATRIX_HARDWARE,
) -> str:
    """Format a compact ASCII summary table of simulated decode tok/s (* = offload)."""
    if rows is None:
        rows = simulate_top30_matrix(hw_keys=hw_keys)
    short_names = {
        "gb200_nvl72_gpu": "GB200",
        "mi355x": "MI355X",
        "h200": "H200",
        "m4_max_128gb": "M4Max",
        "consumer_rtx_12gb_nvme": "RTX12G+NVMe",
    }
    header_hw = " | ".join(f"{short_names.get(k, k):>12}" for k in hw_keys)
    lines = [
        "ANALYTICAL ROOFLINE / QUEUEING SIMULATION (NOT physical GPU measurements)",
        "Units: aggregate decode tok/s ('*' = requires memory offload beyond HBM/VRAM)",
        f"{'#':>2}  {'Repo':<29} {'Axis':<12} {'Model/Prec':<20} {'B':>2} | {header_hw}",
        "-" * (72 + 15 * len(hw_keys)),
    ]
    model_short = {
        "llama3_70b": "L3-70B",
        "deepseek_v4_1_flash_763b_a16b": "DSv4.1-763B",
        "qwen3_32b": "Q3-32B",
        "kimi_k3_2_78t_moe": "KimiK3-2.8T",
    }
    for row in rows:
        mp = f"{model_short.get(row['model'], row['model'])}/{row['precision']}"
        vals = []
        for k in hw_keys:
            r = row["hardware"][k]
            flag = "*" if r["requires_offload"] else " "
            val = r["tok_s"]
            txt = f"{val:9.1f}{flag}" if val < 1e5 else f"{val:9.0f}{flag}"
            vals.append(f"{txt:>12}")
        lines.append(
            f"{row['rank']:>2}  {row['repo']:<29} {row['axis']:<12} {mp:<20} {row['batch_size']:>2} | "
            + " | ".join(vals)
        )
    return "\n".join(lines)


if __name__ == "__main__":
    print(format_top30_summary_table())
