"""Edge "will it fit / how fast" deployment planner across local hardware tiers.

DISCLAIMER:
    Every number produced by this module is an **analytical simulation / planner**
    derived from approximate published hardware specifications, model architecture
    metadata, and first-order memory/bandwidth roofline equations. These are NOT
    physical GPU, Apple Silicon, NPU, DDR5, NVMe, or UFS benchmark measurements.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

import torch

from inference_frontier.hw_sim import (
    COMPUTE_EFFICIENCY,
    HARDWARE_PRESETS,
    MEMORY_EFFICIENCY,
    MODEL_PRESETS,
    HardwareSpec,
    ModelSpec,
)

# Analytical tier penalties (NOT measured hardware constants).
# Discrete GPU RAM offload streams weights over PCIe and incurs host/device sync overhead.
# Flash/SSD paging incurs random-read / page-fault amplification relative to sequential peak.
RAM_OFFLOAD_EFFICIENCY = 0.75
NVME_OFFLOAD_EFFICIENCY = 0.45

DEFAULT_CONTEXT_LENGTHS: tuple[int, ...] = (4096, 32768, 131072)
DEFAULT_DEVICE_KEYS: tuple[str, ...] = (
    "m4_max_128gb",
    "consumer_rtx_12gb_nvme",
    "rtx_a6000_48gb",
    "mobile_phone_npu_12gb",
)
DEFAULT_MODEL_KEYS: tuple[str, ...] = (
    "qwen2_5_1_5b",
    "llama3_2_3b",
    "llama3_1_8b",
    "gemma4_26b_a4b",
    "qwen3_32b",
    "llama3_70b",
    "deepseek_v4_1_flash_763b_a16b",
)
DEFAULT_QUANT_KEYS: tuple[str, ...] = (
    "fp16_bf16",
    "q8_fp8",
    "q4_nvfp4",
    "q3",
    "q2",
)


@dataclass(frozen=True)
class QuantSpec:
    """Storage precision and scale/metadata overhead for weights and KV cache."""

    key: str
    label: str
    weight_bytes_per_param: float
    kv_bytes_per_elem: float
    compute_precision: Literal["bf16", "fp8", "fp4"]
    quality_tier: str
    notes: str = ""


@dataclass(frozen=True)
class EdgeRuntimeProfile:
    """OS reservation, runtime buffer, and sustained bandwidth assumptions per device."""

    os_reserved_fast_gb: float
    runtime_buffer_gb: float
    os_reserved_ram_gb: float
    sustained_bw_efficiency: float
    ram_offload_efficiency: float = RAM_OFFLOAD_EFFICIENCY
    nvme_offload_efficiency: float = NVME_OFFLOAD_EFFICIENCY
    storage_label: str = "NVMe"
    notes: str = ""


@dataclass(frozen=True)
class HybridKVSpec:
    """Hybrid sliding-window + global full-attention KV cache geometry."""

    n_sliding_layers: int
    sliding_window: int
    sliding_kv_heads: int
    sliding_head_dim: int
    n_global_layers: int
    global_kv_heads: int
    global_head_dim: int
    global_k_eq_v: bool = False
    notes: str = ""


@dataclass(frozen=True)
class EdgePlanResult:
    """Output of an analytical edge fit/throughput estimate (NOT a measurement)."""

    device: str
    device_label: str
    model: str
    model_label: str
    quant: str
    quant_label: str
    context_len: int
    batch_size: int
    kv_mode: Literal["gqa", "mla", "hybrid_swa_gqa"]
    mla_ratio: float
    weights_gb: float
    active_weights_gb: float
    kv_cache_gb: float
    activation_gb: float
    runtime_buffer_gb: float
    os_reserved_fast_gb: float
    usable_fast_gb: float
    usable_ram_gb: float
    total_required_gb: float
    headroom_fast_gb: float
    fits_fast_memory: bool
    fits_fast_plus_ram: bool
    requires_offload: bool
    placement_tier: Literal["fast_only", "fast_plus_ram", "fast_ram_nvme", "unified_flash_spill"]
    fast_read_frac: float
    ram_read_frac: float
    nvme_read_frac: float
    peak_fast_bw_gbs: float
    effective_bw_gbs: float
    offload_penalty_factor: float
    effective_tflops: float
    compute_precision_used: str
    native_compute_supported: bool
    decode_regime: Literal["compute_bound", "memory_bound"]
    tpot_ms: float
    decode_tok_s: float
    ttft_ms: float
    simulation_tag: str = "analytical_edge_planner_simulation"


# Reuses m4_max_128gb and consumer_rtx_12gb_nvme directly from hw_sim.HARDWARE_PRESETS
# and adds RTX A6000 48GB and Mobile Phone NPU 12GB locally.
EDGE_HARDWARE_PRESETS: dict[str, HardwareSpec] = {
    "m4_max_128gb": HARDWARE_PRESETS["m4_max_128gb"],
    "consumer_rtx_12gb_nvme": HARDWARE_PRESETS["consumer_rtx_12gb_nvme"],
    "rtx_a6000_48gb": HardwareSpec(
        key="rtx_a6000_48gb",
        label="NVIDIA RTX A6000 (48 GB)",
        hbm_capacity_gb=48.0,
        hbm_bw_gbs=768.0,
        ram_capacity_gb=128.0,
        ram_bw_gbs=80.0,
        nvme_bw_gbs=7.0,
        bf16_tflops=154.8,
        fp8_tflops=None,
        fp4_tflops=None,
        interconnect_gbs=32.0,
        interconnect_bi_gbs=64.0,
        is_unified_memory=False,
        notes=(
            "Approx. NVIDIA Ampere datasheet: 48 GB ECC GDDR6 (384-bit) @ 768 GB/s, "
            "154.8 TFLOPS dense BF16/FP16 Tensor Core (309.7 sparse), no native FP8/FP4, "
            "300 W TBP, PCIe 4.0 x16 (~32 GB/s uni), paired w/ 128 GB DDR5 + Gen4 NVMe."
        ),
    ),
    "mobile_phone_npu_12gb": HardwareSpec(
        key="mobile_phone_npu_12gb",
        label="Mobile Phone NPU (12 GB LPDDR5X)",
        hbm_capacity_gb=12.0,
        hbm_bw_gbs=76.8,
        ram_capacity_gb=0.0,
        ram_bw_gbs=0.0,
        nvme_bw_gbs=4.2,
        bf16_tflops=6.1,
        fp8_tflops=45.0,
        fp4_tflops=45.0,
        interconnect_gbs=0.0,
        interconnect_bi_gbs=0.0,
        is_unified_memory=True,
        notes=(
            "Snapdragon 8 Gen 3-class flagship proxy: 12 GB shared LPDDR5X-9600 (64-bit @ 4800 MHz) "
            "= 76.8 GB/s peak, Hexagon NPU 45 TOPS INT8/INT4 (proxied in fp8/fp4_tflops), "
            "Adreno 750 ~6.1 TFLOPS FP16 fallback, UFS 4.0 sequential read up to 4.2 GB/s."
        ),
    ),
}

EDGE_RUNTIME_PROFILES: dict[str, EdgeRuntimeProfile] = {
    "m4_max_128gb": EdgeRuntimeProfile(
        os_reserved_fast_gb=32.0,
        runtime_buffer_gb=1.5,
        os_reserved_ram_gb=0.0,
        sustained_bw_efficiency=MEMORY_EFFICIENCY,
        storage_label="NVMe",
        notes=(
            "macOS defaults Metal recommendedMaxWorkingSetSize / iogpu.wired_limit_mb to ~75% "
            "of 128 GB (~96 GB usable GPU pool, 32 GB reserved). Tunable higher at OS risk."
        ),
    ),
    "consumer_rtx_12gb_nvme": EdgeRuntimeProfile(
        os_reserved_fast_gb=0.5,
        runtime_buffer_gb=0.8,
        os_reserved_ram_gb=8.0,
        sustained_bw_efficiency=MEMORY_EFFICIENCY,
        storage_label="NVMe",
        notes=(
            "Reserves ~0.5 GB VRAM for display compositor, ~0.8 GB CUDA context/graph buffers, "
            "and ~8 GB host RAM for OS/apps (56 GB usable DDR5)."
        ),
    ),
    "rtx_a6000_48gb": EdgeRuntimeProfile(
        os_reserved_fast_gb=0.5,
        runtime_buffer_gb=1.2,
        os_reserved_ram_gb=16.0,
        sustained_bw_efficiency=MEMORY_EFFICIENCY,
        storage_label="NVMe",
        notes=(
            "Reserves ~0.5 GB VRAM for ECC/display/driver overhead, ~1.2 GB CUDA workspace, "
            "and ~16 GB host RAM for OS/services (112 GB usable DDR5)."
        ),
    ),
    "mobile_phone_npu_12gb": EdgeRuntimeProfile(
        os_reserved_fast_gb=5.5,
        runtime_buffer_gb=0.8,
        os_reserved_ram_gb=0.0,
        sustained_bw_efficiency=0.70,
        storage_label="UFS 4.0",
        notes=(
            "Reserves ~5.5 GB for mobile OS/background apps and ~0.8 GB for NPU graph/delegate "
            "buffers (~5.7 GB usable for weights+KV+activations). Sustained BW factor 0.70 "
            "reflects shared SoC memory traffic and phone thermal envelope."
        ),
    ),
}

# Reuses qwen3_32b, llama3_70b, and deepseek_v4_1_flash_763b_a16b from hw_sim.MODEL_PRESETS.
EDGE_MODEL_PRESETS: dict[str, ModelSpec] = {
    "qwen2_5_1_5b": ModelSpec(
        key="qwen2_5_1_5b",
        label="Qwen2.5 1.5B",
        total_params_b=1.54,
        active_params_b=1.54,
        n_layers=28,
        n_kv_heads=2,
        head_dim=128,
        d_model=1536,
        is_moe=False,
        default_mla_ratio=1.0,
        notes="Dense 1.54B GQA-2 (12Q/2KV, 28L, d=1536).",
    ),
    "llama3_2_3b": ModelSpec(
        key="llama3_2_3b",
        label="Llama-3.2 3B",
        total_params_b=3.21,
        active_params_b=3.21,
        n_layers=28,
        n_kv_heads=8,
        head_dim=128,
        d_model=3072,
        is_moe=False,
        default_mla_ratio=1.0,
        notes="Dense 3.21B GQA-8 (24Q/8KV, 28L, d=3072).",
    ),
    "llama3_1_8b": ModelSpec(
        key="llama3_1_8b",
        label="Llama-3.1 8B",
        total_params_b=8.03,
        active_params_b=8.03,
        n_layers=32,
        n_kv_heads=8,
        head_dim=128,
        d_model=4096,
        is_moe=False,
        default_mla_ratio=1.0,
        notes="Dense 8.03B GQA-8 (32Q/8KV, 32L, d=4096).",
    ),
    "gemma4_26b_a4b": ModelSpec(
        key="gemma4_26b_a4b",
        label="Gemma-4 26B-A4B",
        total_params_b=25.2,
        active_params_b=3.8,
        n_layers=30,
        n_kv_heads=8,
        head_dim=256,
        d_model=2816,
        is_moe=True,
        default_mla_ratio=1.0,
        notes=(
            "Hybrid SWA+global MoE: 25.2B total / 3.8B active (128 routed experts, top-8). "
            "25 sliding layers (W=1024, 8KV, d=256) + 5 global layers (2KV, d=512, k_eq_v)."
        ),
    ),
    "qwen3_32b": MODEL_PRESETS["qwen3_32b"],
    "llama3_70b": MODEL_PRESETS["llama3_70b"],
    "deepseek_v4_1_flash_763b_a16b": MODEL_PRESETS["deepseek_v4_1_flash_763b_a16b"],
}

# Exact hybrid attention KV geometry for models that mix sliding-window and global layers.
HYBRID_KV_SPECS: dict[str, HybridKVSpec] = {
    "gemma4_26b_a4b": HybridKVSpec(
        n_sliding_layers=25,
        sliding_window=1024,
        sliding_kv_heads=8,
        sliding_head_dim=256,
        n_global_layers=5,
        global_kv_heads=2,
        global_head_dim=512,
        global_k_eq_v=True,
        notes="Published Gemma-4 26B-A4B hybrid attention: 25 SWA-1024 + 5 global K=V layers.",
    ),
}

# Quantization presets with realistic block-scale/metadata overhead (bpw = bits/weight).
# q4_nvfp4 (0.5625 B/param = 4.5 bpw) matches both hw_sim NVFP4 block-16+E4M3 and GGUF Q4_0.
# q3/q2 floor KV cache at 4-bit (0.5 B/elem) because sub-4-bit KV degrades attention severely.
QUANT_PRESETS: dict[str, QuantSpec] = {
    "fp16_bf16": QuantSpec(
        key="fp16_bf16",
        label="FP16/BF16",
        weight_bytes_per_param=2.0,
        kv_bytes_per_elem=2.0,
        compute_precision="bf16",
        quality_tier="reference",
        notes="16.0 bpw weights, FP16/BF16 KV cache.",
    ),
    "q8_fp8": QuantSpec(
        key="q8_fp8",
        label="Q8/FP8",
        weight_bytes_per_param=1.0625,
        kv_bytes_per_elem=1.0,
        compute_precision="fp8",
        quality_tier="near-lossless",
        notes="8.5 bpw weights (Q8_0 block-32 scale overhead; FP8 tensorwise ~8.0 bpw), 8-bit KV.",
    ),
    "q4_nvfp4": QuantSpec(
        key="q4_nvfp4",
        label="Q4/NVFP4",
        weight_bytes_per_param=0.5625,
        kv_bytes_per_elem=0.5,
        compute_precision="fp4",
        quality_tier="sweet-spot",
        notes="4.5 bpw weights (NVFP4 E4M3 block-16 / GGUF Q4_0 parity), 4-bit KV.",
    ),
    "q3": QuantSpec(
        key="q3",
        label="Q3",
        weight_bytes_per_param=0.4375,
        kv_bytes_per_elem=0.5,
        compute_precision="fp4",
        quality_tier="degraded",
        notes="3.5 bpw weights (Q3_K-class incl. scales/metadata), 4-bit KV floor.",
    ),
    "q2": QuantSpec(
        key="q2",
        label="Q2",
        weight_bytes_per_param=0.3125,
        kv_bytes_per_elem=0.5,
        compute_precision="fp4",
        quality_tier="heavy-loss",
        notes="2.5 bpw weights (Q2_K/IQ2-class incl. scales/codebooks), 4-bit KV floor.",
    ),
}


def _resolve_device(device: HardwareSpec | str) -> tuple[HardwareSpec, EdgeRuntimeProfile]:
    if isinstance(device, HardwareSpec):
        profile = EDGE_RUNTIME_PROFILES.get(
            device.key,
            EdgeRuntimeProfile(
                os_reserved_fast_gb=0.0,
                runtime_buffer_gb=0.5,
                os_reserved_ram_gb=0.0,
                sustained_bw_efficiency=MEMORY_EFFICIENCY,
            ),
        )
        return device, profile
    if device in EDGE_HARDWARE_PRESETS:
        return EDGE_HARDWARE_PRESETS[device], EDGE_RUNTIME_PROFILES[device]
    raise KeyError(
        f"Unknown edge device preset {device!r}. Available: {sorted(EDGE_HARDWARE_PRESETS)}"
    )


def _resolve_model(model: ModelSpec | str) -> ModelSpec:
    if isinstance(model, ModelSpec):
        return model
    if model in EDGE_MODEL_PRESETS:
        return EDGE_MODEL_PRESETS[model]
    raise KeyError(
        f"Unknown edge model preset {model!r}. Available: {sorted(EDGE_MODEL_PRESETS)}"
    )


def _resolve_quant(quant: QuantSpec | str) -> QuantSpec:
    if isinstance(quant, QuantSpec):
        return quant
    if quant in QUANT_PRESETS:
        return QUANT_PRESETS[quant]
    raise KeyError(
        f"Unknown quantization preset {quant!r}. Available: {sorted(QUANT_PRESETS)}"
    )


def _resolve_compute_tflops(hw: HardwareSpec, compute_precision: str) -> tuple[float, str, bool]:
    if compute_precision == "bf16":
        return hw.bf16_tflops, "bf16", True
    if compute_precision == "fp8":
        if hw.fp8_tflops is not None and hw.fp8_tflops > 0.0:
            return hw.fp8_tflops, "fp8", True
        return hw.bf16_tflops, "bf16", False
    if compute_precision == "fp4":
        if hw.fp4_tflops is not None and hw.fp4_tflops > 0.0:
            return hw.fp4_tflops, "fp4", True
        if hw.fp8_tflops is not None and hw.fp8_tflops > 0.0:
            return hw.fp8_tflops, "fp8", False
        return hw.bf16_tflops, "bf16", False
    raise ValueError(f"Unsupported compute precision {compute_precision!r}")


def compute_kv_cache_gb(
    model: ModelSpec | str,
    quant: QuantSpec | str,
    context_len: int,
    batch_size: int = 1,
    mla_ratio: float | None = None,
) -> tuple[float, Literal["gqa", "mla", "hybrid_swa_gqa"], float]:
    """Compute KV cache footprint in decimal GB (1e9 bytes) and report attention mode."""
    m = _resolve_model(model)
    q = _resolve_quant(quant)
    if context_len < 1:
        raise ValueError(f"context_len must be >= 1, got {context_len}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    eff_mla = m.default_mla_ratio if mla_ratio is None else mla_ratio
    if eff_mla <= 0.0:
        raise ValueError(f"mla_ratio must be > 0, got {eff_mla}")

    if m.key in HYBRID_KV_SPECS:
        h = HYBRID_KV_SPECS[m.key]
        sliding_toks = min(context_len, h.sliding_window)
        sliding_bytes = (
            h.n_sliding_layers
            * 2.0
            * h.sliding_kv_heads
            * h.sliding_head_dim
            * q.kv_bytes_per_elem
            * sliding_toks
        )
        global_factor = 1.0 if h.global_k_eq_v else 2.0
        global_bytes = (
            h.n_global_layers
            * global_factor
            * h.global_kv_heads
            * h.global_head_dim
            * q.kv_bytes_per_elem
            * context_len
        )
        # Allow caller-supplied mla_ratio overrides relative to model default.
        scale = eff_mla / m.default_mla_ratio
        kv_gb = (batch_size * (sliding_bytes + global_bytes) / scale) / 1e9
        return kv_gb, "hybrid_swa_gqa", eff_mla

    base_kv_bytes_per_tok = 2.0 * m.n_layers * m.n_kv_heads * m.head_dim * q.kv_bytes_per_elem
    kv_gb = (batch_size * context_len * (base_kv_bytes_per_tok / eff_mla)) / 1e9
    mode: Literal["gqa", "mla"] = "mla" if eff_mla > 1.0 else "gqa"
    return kv_gb, mode, eff_mla


def _compute_activation_gb(model: ModelSpec, context_len: int, batch_size: int) -> float:
    """Chunked-prefill peak activation workspace proxy (FP16 buffers + FP32 logits)."""
    prefill_chunk = min(context_len, 512)
    # Approx. 16x d_model live intermediate elements in 2-byte activations + 128K-vocab FP32 logits.
    act_bytes = batch_size * prefill_chunk * model.d_model * 16.0 * 2.0
    logits_bytes = batch_size * 128_000 * 4.0
    return (act_bytes + logits_bytes) / 1e9


def plan_edge_deployment(
    device: HardwareSpec | str,
    model: ModelSpec | str,
    quant: QuantSpec | str,
    context_len: int = 4096,
    batch_size: int = 1,
    mla_ratio: float | None = None,
    moe_hot_expert_hit: float | None = None,
    runtime_profile: EdgeRuntimeProfile | None = None,
) -> EdgePlanResult:
    """Estimate memory fit and decode/prefill speed on an edge device (analytical, NOT measured)."""
    hw, default_profile = _resolve_device(device)
    profile = default_profile if runtime_profile is None else runtime_profile
    m = _resolve_model(model)
    q = _resolve_quant(quant)

    if context_len < 1:
        raise ValueError(f"context_len must be >= 1, got {context_len}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if moe_hot_expert_hit is not None and not (0.0 <= moe_hot_expert_hit <= 1.0):
        raise ValueError(
            f"moe_hot_expert_hit must be in [0, 1], got {moe_hot_expert_hit}"
        )

    weights_gb = m.total_params_b * q.weight_bytes_per_param
    active_weights_gb = m.active_params_b * q.weight_bytes_per_param
    kv_cache_gb, kv_mode, eff_mla = compute_kv_cache_gb(
        m, q, context_len=context_len, batch_size=batch_size, mla_ratio=mla_ratio
    )
    activation_gb = _compute_activation_gb(m, context_len=context_len, batch_size=batch_size)

    usable_fast_gb = max(0.0, hw.hbm_capacity_gb - profile.os_reserved_fast_gb)
    usable_ram_gb = (
        0.0 if hw.is_unified_memory else max(0.0, hw.ram_capacity_gb - profile.os_reserved_ram_gb)
    )
    total_required_gb = weights_gb + kv_cache_gb + activation_gb + profile.runtime_buffer_gb
    headroom_fast_gb = usable_fast_gb - total_required_gb
    fits_fast_memory = total_required_gb <= usable_fast_gb
    fits_fast_plus_ram = total_required_gb <= (usable_fast_gb + usable_ram_gb)
    requires_offload = not fits_fast_memory

    eff_fast_bw = hw.hbm_bw_gbs * profile.sustained_bw_efficiency

    if not requires_offload:
        placement_tier: Literal[
            "fast_only", "fast_plus_ram", "fast_ram_nvme", "unified_flash_spill"
        ] = "fast_only"
        fast_read_frac = 1.0
        ram_read_frac = 0.0
        nvme_read_frac = 0.0
        effective_bw_gbs = eff_fast_bw
    else:
        # Place runtime buffers + activations + KV in fast memory first, then weights.
        fixed_fast = min(usable_fast_gb, profile.runtime_buffer_gb + activation_gb)
        rem_fast = max(0.0, usable_fast_gb - fixed_fast)
        kv_in_fast_gb = min(kv_cache_gb, rem_fast)
        rem_fast_weights = max(0.0, rem_fast - kv_in_fast_gb)

        kv_miss_gb = kv_cache_gb - kv_in_fast_gb
        weight_cap_ratio = min(1.0, rem_fast_weights / max(weights_gb, 1e-12))

        if moe_hot_expert_hit is not None and m.is_moe:
            # Physical cap: hot-expert caching cannot exceed active weights fitting in fast memory.
            max_active_ratio = min(1.0, rem_fast_weights / max(active_weights_gb, 1e-12))
            fast_weight_hit = min(moe_hot_expert_hit, max_active_ratio)
        else:
            fast_weight_hit = weight_cap_ratio

        active_in_fast_gb = active_weights_gb * fast_weight_hit
        active_miss_gb = active_weights_gb - active_in_fast_gb

        decode_traffic_gb = max(active_weights_gb + kv_cache_gb, 1e-12)
        fast_read_frac = (active_in_fast_gb + kv_in_fast_gb) / decode_traffic_gb
        miss_read_frac = 1.0 - fast_read_frac

        if hw.is_unified_memory or usable_ram_gb <= 0.0 or hw.ram_bw_gbs <= 0.0:
            placement_tier = "unified_flash_spill"
            ram_read_frac = 0.0
            nvme_read_frac = miss_read_frac
        elif fits_fast_plus_ram:
            placement_tier = "fast_plus_ram"
            ram_read_frac = miss_read_frac
            nvme_read_frac = 0.0
        else:
            placement_tier = "fast_ram_nvme"
            overflow_gb = max(total_required_gb - usable_fast_gb, 1e-12)
            # Allocate spilled bytes to RAM first up to usable_ram_gb, remainder to NVMe.
            ram_share = min(1.0, usable_ram_gb / overflow_gb)
            miss_bytes = active_miss_gb + kv_miss_gb
            ram_read_frac = (miss_bytes * ram_share) / decode_traffic_gb
            nvme_read_frac = max(0.0, miss_read_frac - ram_read_frac)

        # Discrete GPUs paging from DDR5 are capped by PCIe unidirectional bandwidth.
        ram_raw_bw = (
            min(hw.ram_bw_gbs, hw.interconnect_gbs)
            if (not hw.is_unified_memory and hw.interconnect_gbs > 0.0)
            else hw.ram_bw_gbs
        )
        eff_ram_bw = ram_raw_bw * profile.sustained_bw_efficiency * profile.ram_offload_efficiency
        eff_nvme_bw = hw.nvme_bw_gbs * profile.sustained_bw_efficiency * profile.nvme_offload_efficiency

        inv_bw = fast_read_frac / max(eff_fast_bw, 1e-12)
        if ram_read_frac > 0.0:
            inv_bw += ram_read_frac / max(eff_ram_bw, 1e-12)
        if nvme_read_frac > 0.0:
            inv_bw += nvme_read_frac / max(eff_nvme_bw, 1e-12)
        effective_bw_gbs = 1.0 / inv_bw

    offload_penalty_factor = effective_bw_gbs / max(eff_fast_bw, 1e-12)

    peak_tflops, compute_prec, native_supported = _resolve_compute_tflops(hw, q.compute_precision)
    eff_tflops = peak_tflops * COMPUTE_EFFICIENCY

    # Decode roofline for 1 token step across batch_size streams.
    decode_linear_flops = 2.0 * (m.active_params_b * 1e9) * batch_size
    decode_attn_flops = 2.0 * m.n_layers * batch_size * context_len * m.d_model
    decode_flops = decode_linear_flops + decode_attn_flops
    decode_bytes = (active_weights_gb + kv_cache_gb) * 1e9

    t_decode_compute_s = decode_flops / (eff_tflops * 1e12)
    t_decode_mem_s = decode_bytes / (effective_bw_gbs * 1e9)
    decode_regime: Literal["compute_bound", "memory_bound"] = (
        "compute_bound" if t_decode_compute_s >= t_decode_mem_s else "memory_bound"
    )
    tpot_ms = max(t_decode_compute_s, t_decode_mem_s) * 1000.0
    decode_tok_s = (batch_size * 1000.0) / tpot_ms

    # Prefill roofline for batch_size * context_len tokens.
    total_prefill_tokens = batch_size * context_len
    prefill_linear_flops = 2.0 * (m.active_params_b * 1e9) * total_prefill_tokens
    prefill_attn_flops = 2.0 * m.n_layers * batch_size * (context_len ** 2) * m.d_model
    prefill_flops = prefill_linear_flops + prefill_attn_flops
    prefill_weight_gb = (
        weights_gb if (m.is_moe and total_prefill_tokens >= 128) else active_weights_gb
    )
    prefill_bytes = (prefill_weight_gb + kv_cache_gb) * 1e9
    ttft_ms = (
        max(
            prefill_flops / (eff_tflops * 1e12),
            prefill_bytes / (effective_bw_gbs * 1e9),
        )
        * 1000.0
    )

    return EdgePlanResult(
        device=hw.key,
        device_label=hw.label,
        model=m.key,
        model_label=m.label,
        quant=q.key,
        quant_label=q.label,
        context_len=context_len,
        batch_size=batch_size,
        kv_mode=kv_mode,
        mla_ratio=eff_mla,
        weights_gb=weights_gb,
        active_weights_gb=active_weights_gb,
        kv_cache_gb=kv_cache_gb,
        activation_gb=activation_gb,
        runtime_buffer_gb=profile.runtime_buffer_gb,
        os_reserved_fast_gb=profile.os_reserved_fast_gb,
        usable_fast_gb=usable_fast_gb,
        usable_ram_gb=usable_ram_gb,
        total_required_gb=total_required_gb,
        headroom_fast_gb=headroom_fast_gb,
        fits_fast_memory=fits_fast_memory,
        fits_fast_plus_ram=fits_fast_plus_ram,
        requires_offload=requires_offload,
        placement_tier=placement_tier,
        fast_read_frac=fast_read_frac,
        ram_read_frac=ram_read_frac,
        nvme_read_frac=nvme_read_frac,
        peak_fast_bw_gbs=hw.hbm_bw_gbs,
        effective_bw_gbs=effective_bw_gbs,
        offload_penalty_factor=offload_penalty_factor,
        effective_tflops=eff_tflops,
        compute_precision_used=compute_prec,
        native_compute_supported=native_supported,
        decode_regime=decode_regime,
        tpot_ms=tpot_ms,
        decode_tok_s=decode_tok_s,
        ttft_ms=ttft_ms,
    )


def build_edge_matrix(
    devices: Sequence[str] = DEFAULT_DEVICE_KEYS,
    models: Sequence[str] = DEFAULT_MODEL_KEYS,
    quants: Sequence[str] = DEFAULT_QUANT_KEYS,
    context_lengths: Sequence[int] = DEFAULT_CONTEXT_LENGTHS,
    batch_size: int = 1,
) -> list[EdgePlanResult]:
    """Evaluate the full Cartesian product of edge devices, models, quants, and contexts."""
    results: list[EdgePlanResult] = []
    for d_key in devices:
        for m_key in models:
            for q_key in quants:
                for ctx in context_lengths:
                    results.append(
                        plan_edge_deployment(
                            device=d_key,
                            model=m_key,
                            quant=q_key,
                            context_len=ctx,
                            batch_size=batch_size,
                        )
                    )
    return results


def recommend_configs(
    device_key: str,
    min_tok_s: float = 10.0,
    context_len: int = 8192,
    *,
    require_fast_fit: bool = True,
    one_per_model: bool = True,
    top_k: int | None = None,
    models: Sequence[str] = DEFAULT_MODEL_KEYS,
    quants: Sequence[str] = DEFAULT_QUANT_KEYS,
) -> list[EdgePlanResult]:
    """Return best-fitting model/quant options on ``device_key`` meeting ``min_tok_s``.

    Candidates are ranked by largest total parameter count first, then highest
    quantization precision (bytes/param), then highest analytical decode tok/s.
    """
    if min_tok_s < 0.0:
        raise ValueError(f"min_tok_s must be >= 0, got {min_tok_s}")
    if context_len < 1:
        raise ValueError(f"context_len must be >= 1, got {context_len}")
    # Fail fast with KeyError if device_key is unknown.
    _resolve_device(device_key)

    qualifying: list[EdgePlanResult] = []
    for m_key in models:
        m = _resolve_model(m_key)
        model_candidates: list[EdgePlanResult] = []
        for q_key in quants:
            res = plan_edge_deployment(
                device=device_key,
                model=m,
                quant=q_key,
                context_len=context_len,
                batch_size=1,
            )
            fit_ok = res.fits_fast_memory if require_fast_fit else (
                res.fits_fast_memory or res.fits_fast_plus_ram
            )
            if fit_ok and res.decode_tok_s >= min_tok_s:
                model_candidates.append(res)
        model_candidates.sort(
            key=lambda r: (
                QUANT_PRESETS[r.quant].weight_bytes_per_param,
                r.decode_tok_s,
            ),
            reverse=True,
        )
        if one_per_model:
            if model_candidates:
                qualifying.append(model_candidates[0])
        else:
            qualifying.extend(model_candidates)

    qualifying.sort(
        key=lambda r: (
            EDGE_MODEL_PRESETS[r.model].total_params_b,
            QUANT_PRESETS[r.quant].weight_bytes_per_param,
            r.decode_tok_s,
        ),
        reverse=True,
    )
    if top_k is not None:
        return qualifying[: max(0, top_k)]
    return qualifying


def _tier_tag(res: EdgePlanResult) -> str:
    if res.placement_tier == "fast_only":
        return "FIT"
    if res.placement_tier == "fast_plus_ram":
        return "RAM"
    if res.placement_tier == "fast_ram_nvme":
        return "NVMe"
    return "FLASH"


def _fmt_ctx(ctx: int) -> str:
    if ctx % 1024 == 0:
        return f"{ctx // 1024}K"
    return str(ctx)


def _fmt_cell(res: EdgePlanResult) -> str:
    tag = _tier_tag(res)
    if res.decode_tok_s >= 100.0:
        return f"{res.decode_tok_s:.0f} ({tag})"
    if res.decode_tok_s >= 10.0:
        return f"{res.decode_tok_s:.1f} ({tag})"
    return f"{res.decode_tok_s:.2f} ({tag})"


def run_benchmark() -> str:
    """Return markdown tables for the analytical edge deployment planner (NOT measured)."""
    torch.set_num_threads(1)

    lines: list[str] = [
        "# Edge Deployment Planner Report (Analytical Simulation)",
        "",
        "> **Disclaimer:** Every number below is an **analytical simulation, not hardware "
        "measurement**, derived from approximate published hardware specifications, model "
        "architecture dimensions, and first-order memory/bandwidth roofline equations.",
        f"> Global constants: `COMPUTE_EFFICIENCY={COMPUTE_EFFICIENCY:.2f}`, "
        f"`MEMORY_EFFICIENCY={MEMORY_EFFICIENCY:.2f}`, "
        f"`RAM_OFFLOAD_EFFICIENCY={RAM_OFFLOAD_EFFICIENCY:.2f}`, "
        f"`NVME_OFFLOAD_EFFICIENCY={NVME_OFFLOAD_EFFICIENCY:.2f}` "
        f"(mobile sustained BW factor `0.70`).",
        "",
        "## 1. Edge Hardware Profiles",
        "",
        "| Device | Fast Mem (GB) | OS Resv (GB) | Runtime Buf (GB) | Usable Fast (GB) | Usable RAM (GB) | Peak Fast BW (GB/s) | Sustained BW (GB/s) | Storage Peak (GB/s) | Compute Proxy (TFLOPS/TOPS) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]

    short_dev = {
        "m4_max_128gb": "M4 Max 128GB",
        "consumer_rtx_12gb_nvme": "RTX 12GB+64GB",
        "rtx_a6000_48gb": "RTX A6000 48GB",
        "mobile_phone_npu_12gb": "Phone NPU 12GB",
    }

    for d_key in DEFAULT_DEVICE_KEYS:
        hw = EDGE_HARDWARE_PRESETS[d_key]
        prof = EDGE_RUNTIME_PROFILES[d_key]
        usable_fast = hw.hbm_capacity_gb - prof.os_reserved_fast_gb
        usable_ram = 0.0 if hw.is_unified_memory else (hw.ram_capacity_gb - prof.os_reserved_ram_gb)
        eff_bw = hw.hbm_bw_gbs * prof.sustained_bw_efficiency
        if d_key == "mobile_phone_npu_12gb":
            compute_txt = f"{hw.fp8_tflops:.0f} TOPS INT8/4 (Adreno {hw.bf16_tflops:.1f} FP16)"
        elif hw.fp8_tflops is not None:
            compute_txt = f"{hw.bf16_tflops:.0f} BF16 / {hw.fp8_tflops:.0f} FP8"
        else:
            compute_txt = f"{hw.bf16_tflops:.1f} BF16 (no native FP8/FP4)"
        lines.append(
            f"| {hw.label} | {hw.hbm_capacity_gb:.0f} | {prof.os_reserved_fast_gb:.1f} | "
            f"{prof.runtime_buffer_gb:.1f} | {usable_fast:.1f} | {usable_ram:.1f} | "
            f"{hw.hbm_bw_gbs:.1f} | {eff_bw:.1f} | {hw.nvme_bw_gbs:.1f} ({prof.storage_label}) | "
            f"{compute_txt} |"
        )

    lines.extend([
        "",
        "## 2. Model Matrix & KV Cache Scaling (`q4_nvfp4`, batch=1)",
        "",
        "| Model | Total / Active (B) | KV Mode | Q4 Weights (GB) | KV 4K (GB) | KV 32K (GB) | KV 128K (GB) |",
        "|---|---:|---|---:|---:|---:|---:|",
    ])
    for m_key in DEFAULT_MODEL_KEYS:
        m = EDGE_MODEL_PRESETS[m_key]
        q4 = QUANT_PRESETS["q4_nvfp4"]
        kv4, mode, _ = compute_kv_cache_gb(m, q4, 4096)
        kv32, _, _ = compute_kv_cache_gb(m, q4, 32768)
        kv128, _, _ = compute_kv_cache_gb(m, q4, 131072)
        w4 = m.total_params_b * q4.weight_bytes_per_param
        lines.append(
            f"| {m.label} | {m.total_params_b:.2f} / {m.active_params_b:.2f} | `{mode}` | "
            f"{w4:.2f} | {kv4:.3f} | {kv32:.3f} | {kv128:.3f} |"
        )

    lines.extend([
        "",
        "## 3. Cross-Device Fit & Decode `tok/s` at `Q4/NVFP4` (4K / 32K / 128K)",
        "",
        "Tags: `FIT` = fast memory only (VRAM / unified), `RAM` = VRAM -> DDR5 spill, "
        "`NVMe` = VRAM -> DDR5 -> NVMe spill, `FLASH` = unified memory -> SSD/UFS spill.",
        "",
        "| Model | Ctx | Req Mem (GB) | "
        + " | ".join(short_dev[d] for d in DEFAULT_DEVICE_KEYS)
        + " |",
        "|---|---:|---:|" + "---:|" * len(DEFAULT_DEVICE_KEYS),
    ])
    for m_key in DEFAULT_MODEL_KEYS:
        m = EDGE_MODEL_PRESETS[m_key]
        for ctx in DEFAULT_CONTEXT_LENGTHS:
            row_res = [
                plan_edge_deployment(d_key, m, "q4_nvfp4", context_len=ctx)
                for d_key in DEFAULT_DEVICE_KEYS
            ]
            # Show required model+KV+act (excluding device-specific runtime buffer) for clarity.
            req_core = row_res[0].weights_gb + row_res[0].kv_cache_gb + row_res[0].activation_gb
            cells = " | ".join(_fmt_cell(r) for r in row_res)
            lines.append(f"| {m.label} | {_fmt_ctx(ctx)} | {req_core:.2f} | {cells} |")

    lines.extend([
        "",
        "## 4. Quantization Sweep at 32K Context (Analytical Decode `tok/s`)",
        "",
        "| Model | Quant | Weights (GB) | "
        + " | ".join(short_dev[d] for d in DEFAULT_DEVICE_KEYS)
        + " |",
        "|---|---|---:|" + "---:|" * len(DEFAULT_DEVICE_KEYS),
    ])
    for m_key in DEFAULT_MODEL_KEYS:
        m = EDGE_MODEL_PRESETS[m_key]
        for q_key in DEFAULT_QUANT_KEYS:
            row_res = [
                plan_edge_deployment(d_key, m, q_key, context_len=32768)
                for d_key in DEFAULT_DEVICE_KEYS
            ]
            q_label = QUANT_PRESETS[q_key].label
            w_gb = row_res[0].weights_gb
            cells = " | ".join(_fmt_cell(r) for r in row_res)
            lines.append(f"| {m.label} | {q_label} | {w_gb:.2f} | {cells} |")

    lines.extend([
        "",
        "## 5. Recommended Configs (`min_tok_s=10.0`, `context_len=8192`, fast-memory fit)",
        "",
        "| Device | Model | Quant | Quality Tier | Req (GB) | Headroom (GB) | Decode tok/s | TTFT (ms) |",
        "|---|---|---|---|---:|---:|---:|---:|",
    ])
    for d_key in DEFAULT_DEVICE_KEYS:
        recs = recommend_configs(d_key, min_tok_s=10.0, context_len=8192)
        if not recs:
            lines.append(f"| {short_dev[d_key]} | (none) | - | - | - | - | - | - |")
            continue
        for r in recs:
            q_tier = QUANT_PRESETS[r.quant].quality_tier
            lines.append(
                f"| {short_dev[d_key]} | {r.model_label} | {r.quant_label} | {q_tier} | "
                f"{r.total_required_gb:.2f} | {r.headroom_fast_gb:.2f} | "
                f"{r.decode_tok_s:.1f} | {r.ttft_ms:.0f} |"
            )

    return "\n".join(lines)


if __name__ == "__main__":
    print(run_benchmark())
