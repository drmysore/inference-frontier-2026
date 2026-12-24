"""Wave-2 composite optimizer: Stacked MLA + FP8 + Paged Radix P/D transfer.

Composes Wave-1 modules without duplicating their core logic:
- ``paged_kv.py`` (``KVPageLayout``, ``PagedBlockTable``, ``simulate_paged_disagg_serving``)
- ``kv_transfer.py`` (``TRANSPORT_PRESETS``, ``KV_FORMAT_PRESETS``, ``_run_layer_pipeline``,
  ``_scale_hw_for_prefill_gpus``, ``simulate_kv_transfer``)
- ``kv_lowbit.py`` (``quantize_fp8_kv``, ``dequantize_fp8_kv``)
- ``fp8_kv.py`` (``DEFAULT_KV_GEOMETRY``, ``evaluate_attention_quant_error``,
  ``_build_synthetic_kv``, ``_decode_mla_absorbed``, ``_error_metrics``)
- ``mla_kv.py`` (``MLAAttention``)
- ``cost_model.py`` (``HARDWARE_COST_META``, ``estimate_token_cost``)
- ``pd_scheduler.py`` (``RadixPrefixCache``, ``Request``, ``generate_agent_workload``)
- ``traces.py`` (``generate_bursty_trace``)

DISCLAIMER:
    All throughput, latency, transfer, fragmentation, doorbell, and $/1M-token
    cost numbers produced by this module are **analytical simulation, not
    hardware measurement**. Only the PyTorch MLA + FP8 attention cosine similarity
    and logit-error checks are CPU-measured tensor metrics on synthetic inputs.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, replace
import heapq
import math
import platform
import time
from typing import Literal

import numpy as np
import torch
import torch.nn as nn

from inference_frontier.cost_model import HARDWARE_COST_META, estimate_token_cost
from inference_frontier.fp8_kv import (
    DEFAULT_KV_GEOMETRY,
    _build_synthetic_kv,
    _decode_mla_absorbed,
    _error_metrics,
    evaluate_attention_quant_error,
)
from inference_frontier.hw_sim import (
    HARDWARE_PRESETS,
    MEMORY_EFFICIENCY,
    MODEL_PRESETS,
    HardwareSpec,
    ModelSpec,
    estimate_roofline,
)
from inference_frontier.kv_lowbit import dequantize_fp8_kv, quantize_fp8_kv
from inference_frontier.kv_transfer import (
    KV_FORMAT_PRESETS,
    TRANSPORT_PRESETS,
    TransferMode,
    TransportSpec,
    _run_layer_pipeline,
    _scale_hw_for_prefill_gpus,
)
from inference_frontier.mla_kv import MLAAttention
from inference_frontier.paged_kv import (
    EvictionHookPolicy,
    KVPageLayout,
    PagedBlockTable,
    simulate_paged_disagg_serving,
)
from inference_frontier.pd_scheduler import (
    RadixPrefixCache,
    Request,
    _gen_tokens,
    _percentile,
    _stable_seed,
    generate_agent_workload,
)
from inference_frontier.traces import generate_bursty_trace

SIMULATION_TAG = "analytical_paged_mla_pd_simulation"

StackedKVFormat = Literal["gqa_fp16", "gqa_fp8", "mla_fp16", "mla_fp8", "mla_fp8_kr16"]
TransferScope = Literal["uncached_only", "full_sequence"]
ComputePrecisionMode = Literal["fp8", "bf16", "match_kv"]

DEFAULT_PAGE_SIZES: tuple[int, ...] = (16, 32, 64, 128)
DEFAULT_FORMATS: tuple[StackedKVFormat, ...] = (
    "gqa_fp16",
    "gqa_fp8",
    "mla_fp16",
    "mla_fp8",
    "mla_fp8_kr16",
)
DEFAULT_TRANSPORTS: tuple[str, ...] = ("nvlink", "ib_400g", "rocev2_100g")
DEFAULT_PAGE_TABLE_ENTRY_BYTES: int = 4
# DeepSeek-V3 geometry ratio d_r / (d_c + d_r) = 64 / 576 from fp8_kv.DEFAULT_KV_GEOMETRY.
DEFAULT_ROPE_ELEM_FRAC: float = DEFAULT_KV_GEOMETRY.qk_rope_head_dim / float(
    DEFAULT_KV_GEOMETRY.kv_lora_rank + DEFAULT_KV_GEOMETRY.qk_rope_head_dim
)


@dataclass(frozen=True)
class StackedKVFormatSpec:
    """Stacked KV storage/wire format linking ``kv_transfer`` and ``paged_kv``."""

    key: StackedKVFormat
    label: str
    kv_format_key: str
    is_mla: bool
    is_fp8: bool
    kr_fp16: bool
    rope_elem_frac: float = 0.0
    notes: str = ""

    def __post_init__(self) -> None:
        if self.kv_format_key not in KV_FORMAT_PRESETS:
            raise KeyError(
                f"Unknown kv_format_key {self.kv_format_key!r}; "
                f"expected one of {sorted(KV_FORMAT_PRESETS)}"
            )
        if not (0.0 <= self.rope_elem_frac < 1.0):
            raise ValueError(f"rope_elem_frac must be in [0, 1), got {self.rope_elem_frac}")
        if self.kr_fp16 and not (self.is_mla and self.is_fp8):
            raise ValueError("kr_fp16 protection applies only to MLA-FP8 formats")

    @property
    def scale_overhead_frac(self) -> float:
        return KV_FORMAT_PRESETS[self.kv_format_key].scale_overhead_frac


STACKED_KV_FORMATS: dict[StackedKVFormat, StackedKVFormatSpec] = {
    "gqa_fp16": StackedKVFormatSpec(
        key="gqa_fp16",
        label="GQA-FP16",
        kv_format_key="fp16",
        is_mla=False,
        is_fp8=False,
        kr_fp16=False,
        notes="Uncompressed GQA KV cache in 16-bit precision (baseline).",
    ),
    "gqa_fp8": StackedKVFormatSpec(
        key="gqa_fp8",
        label="GQA-FP8",
        kv_format_key="fp8",
        is_mla=False,
        is_fp8=True,
        kr_fp16=False,
        notes="GQA KV cache in FP8 E4M3 with block-128 FP16 scale metadata (+1.5625%).",
    ),
    "mla_fp16": StackedKVFormatSpec(
        key="mla_fp16",
        label="MLA-FP16",
        kv_format_key="fp16",
        is_mla=True,
        is_fp8=False,
        kr_fp16=False,
        notes="MLA latent KV cache (default_mla_ratio) stored in FP16.",
    ),
    "mla_fp8": StackedKVFormatSpec(
        key="mla_fp8",
        label="MLA-FP8",
        kv_format_key="mla_fp8",
        is_mla=True,
        is_fp8=True,
        kr_fp16=False,
        notes="MLA latent + k_r in FP8 E4M3 with block-128 FP16 scale metadata (+1.5625%).",
    ),
    "mla_fp8_kr16": StackedKVFormatSpec(
        key="mla_fp8_kr16",
        label="MLA-FP8 (k_r FP16)",
        kv_format_key="mla_fp8",
        is_mla=True,
        is_fp8=True,
        kr_fp16=True,
        rope_elem_frac=DEFAULT_ROPE_ELEM_FRAC,
        notes="MLA latent c_kv in FP8 E4M3 (+block-128 scale) with decoupled RoPE key k_r kept in FP16.",
    ),
}


@dataclass(frozen=True)
class StackedServingConfig:
    """Configuration for one stacked MLA + FP8 + paged radix P/D simulation."""

    model_key: str = "deepseek_v4_1_flash_763b_a16b"
    hw_key: str = "gb200_nvl72_gpu"
    prefill_gpus: int = 8
    tp_efficiency: float = 0.85
    transport_key: str = "ib_400g"
    kv_format: StackedKVFormat = "mla_fp8_kr16"
    block_size: int = 64
    pipeline_mode: TransferMode = "pipelined"
    pool_mb_per_worker: float = 2000.0
    capacity_blocks: int | None = None
    num_prefill_workers: int = 2
    num_decode_workers: int = 2
    high_watermark: float = 0.85
    low_watermark: float = 0.65
    eviction_policy: EvictionHookPolicy = "lru"
    num_sink_blocks: int = 4
    recent_window_blocks: int = 4
    transfer_scope: TransferScope = "uncached_only"
    wire_compression_ratio: float = 1.0
    coalesce_pages_per_doorbell: int = 1
    layer_coalesce_factor: int = 1
    quantize_on_wire: bool = False
    compute_precision: ComputePrecisionMode = "fp8"
    mla_ratio_override: float | None = None
    rope_elem_frac: float = DEFAULT_ROPE_ELEM_FRAC
    page_table_entry_bytes: int = DEFAULT_PAGE_TABLE_ENTRY_BYTES
    decode_step_ms: float = 12.0
    decode_batch_slope_ms: float = 0.6
    decode_max_batch: int = 64
    utilization: float = 0.50

    def __post_init__(self) -> None:
        if self.kv_format not in STACKED_KV_FORMATS:
            raise ValueError(
                f"Unsupported kv_format {self.kv_format!r}; expected one of {tuple(STACKED_KV_FORMATS)}"
            )
        if self.transport_key not in TRANSPORT_PRESETS:
            raise KeyError(
                f"Unknown transport {self.transport_key!r}; available: {sorted(TRANSPORT_PRESETS)}"
            )
        if self.hw_key not in HARDWARE_PRESETS:
            raise KeyError(f"Unknown hardware {self.hw_key!r}; available: {sorted(HARDWARE_PRESETS)}")
        if self.model_key not in MODEL_PRESETS:
            raise KeyError(f"Unknown model {self.model_key!r}; available: {sorted(MODEL_PRESETS)}")
        if self.pipeline_mode not in ("blocking", "pipelined"):
            raise ValueError(f"pipeline_mode must be 'blocking' or 'pipelined', got {self.pipeline_mode!r}")
        if self.transfer_scope not in ("uncached_only", "full_sequence"):
            raise ValueError(
                f"transfer_scope must be 'uncached_only' or 'full_sequence', got {self.transfer_scope!r}"
            )
        if self.compute_precision not in ("fp8", "bf16", "match_kv"):
            raise ValueError(
                f"compute_precision must be 'fp8', 'bf16', or 'match_kv', got {self.compute_precision!r}"
            )
        if self.block_size <= 0:
            raise ValueError("block_size must be positive")
        if self.prefill_gpus < 1:
            raise ValueError("prefill_gpus must be >= 1")
        if not (0.0 < self.tp_efficiency <= 1.0):
            raise ValueError("tp_efficiency must be in (0, 1]")
        if self.wire_compression_ratio < 1.0 or not math.isfinite(self.wire_compression_ratio):
            raise ValueError("wire_compression_ratio must be finite and >= 1.0")
        if self.coalesce_pages_per_doorbell < 1:
            raise ValueError("coalesce_pages_per_doorbell must be >= 1")
        if self.layer_coalesce_factor < 1:
            raise ValueError("layer_coalesce_factor must be >= 1")
        if self.page_table_entry_bytes < 0:
            raise ValueError("page_table_entry_bytes must be >= 0")
        if not (0.0 <= self.rope_elem_frac < 1.0):
            raise ValueError("rope_elem_frac must be in [0, 1)")


@dataclass(frozen=True)
class StackedServingResult:
    """Analytical stacked MLA + FP8 + paged radix P/D output (NOT measured)."""

    model_key: str
    hw_key: str
    prefill_gpus: int
    transport_key: str
    effective_bw_gbs: float
    kv_format: StackedKVFormat
    block_size: int
    pipeline_mode: TransferMode
    transfer_scope: TransferScope
    wire_compression_ratio: float
    coalesce_pages_per_doorbell: int
    layer_coalesce_factor: int
    quantize_on_wire: bool
    bytes_per_token: int
    bytes_per_block: int
    gqa_fp16_bytes_per_token: int
    scale_bytes_per_token: float
    kr_fp16_bytes_per_token: float
    kv_reduction_vs_gqa_fp16: float
    page_table_bytes_per_req_mean: float
    pool_mb_per_worker: float
    capacity_blocks_per_worker: int
    num_requests: int
    token_exact_prefix_hit_rate: float
    page_aligned_prefix_hit_rate: float
    prefix_alignment_loss_pct_pts: float
    peak_block_utilization: float
    mean_block_utilization: float
    frag_waste_pct: float
    theoretical_frag_pct: float
    total_evictions: int
    eviction_hook_calls: int
    evicted_sink_blocks: int
    cow_copies: int
    dedup_hits: int
    invariants_verified: bool
    leaked_blocks_post_drain: int
    mean_active_kv_mb: float
    mean_allocated_kv_mb: float
    mean_wire_kv_mb: float
    mean_doorbells_per_req: float
    mean_prefill_compute_ms: float
    mean_raw_transfer_ms: float
    mean_exposed_transfer_ms: float
    p99_exposed_transfer_ms: float
    mean_overlapped_ms: float
    overlap_efficiency_pct: float
    mean_serialize_dequant_ms: float
    ttft_p50_ms: float
    ttft_p99_ms: float
    tpot_p99_ms: float
    throughput_tok_s: float
    est_blended_usd_per_1m: float
    est_hbm_cost_share_per_req_usd_hr: float
    kv_slots_per_node: int
    est_slot_usd_per_hr: float
    simulation_tag: str = SIMULATION_TAG


@dataclass(frozen=True)
class FidelityResult:
    """CPU-measured tensor fidelity metric for MLA + FP8 quantization."""

    seq_len: int
    kv_format: str
    fp8_impl: Literal["kv_lowbit", "fp8_kv"]
    per_token: bool
    kr_fp16: bool
    bytes_per_tok_layer: float
    baseline_fp16_bytes_per_tok_layer: float
    ratio_vs_baseline_fp16: float
    baseline_label: str
    output_cosine_sim: float
    max_logit_err: float
    logit_rmse: float
    rel_l2_err: float
    rope_max_logit_err: float


@dataclass(frozen=True)
class ObjectiveWeights:
    """Weights for J(P, fmt, pipe) = w_ttft_p99 * TTFT_p99 + w_hbm_cost * HBM_cost_share."""

    w_ttft_p99: float = 1.0
    w_hbm_cost: float = 1000.0


@dataclass(frozen=True)
class OptimizationCandidate:
    """One evaluated (page_size, kv_format, pipeline_mode) point."""

    config: StackedServingConfig
    result: StackedServingResult
    objective_j: float
    quality_cos_sim: float
    feasible: bool


@dataclass(frozen=True)
class OptimizationReport:
    """Joint (P*, fmt*, pipe*) optimization summary against fixed baselines."""

    best: OptimizationCandidate
    candidates: tuple[OptimizationCandidate, ...]
    quality_threshold: float
    weights: ObjectiveWeights
    baseline_gqa_fp16_unpaged_serial: StackedServingResult | None = None
    baseline_mla_fp16_p64_serial: StackedServingResult | None = None
    skipped_oom: tuple[tuple[int, StackedKVFormat, TransferMode], ...] = ()


def _resolve_mla_ratio(
    model: ModelSpec,
    spec: StackedKVFormatSpec,
    mla_ratio_override: float | None,
) -> float:
    if not spec.is_mla:
        return 1.0
    if mla_ratio_override is not None:
        if mla_ratio_override <= 0:
            raise ValueError(f"mla_ratio_override must be > 0, got {mla_ratio_override}")
        return float(mla_ratio_override)
    if model.default_mla_ratio <= 1.0:
        raise ValueError(
            f"Model {model.key!r} has default_mla_ratio={model.default_mla_ratio}; "
            "pass mla_ratio_override explicitly for counterfactual MLA sizing."
        )
    return float(model.default_mla_ratio)


def build_stacked_page_layout(
    model_key: str,
    block_size: int,
    kv_format: StackedKVFormat,
    *,
    mla_ratio_override: float | None = None,
    rope_elem_frac: float = DEFAULT_ROPE_ELEM_FRAC,
    label: str | None = None,
) -> tuple[KVPageLayout, dict[str, float]]:
    """Build a ``KVPageLayout`` and exact byte breakdown for a stacked format."""
    if model_key not in MODEL_PRESETS:
        raise KeyError(f"Unknown model preset {model_key!r}; available: {sorted(MODEL_PRESETS)}")
    if kv_format not in STACKED_KV_FORMATS:
        raise ValueError(
            f"Unsupported kv_format {kv_format!r}; expected one of {tuple(STACKED_KV_FORMATS)}"
        )
    if not (0.0 <= rope_elem_frac < 1.0):
        raise ValueError(f"rope_elem_frac must be in [0, 1), got {rope_elem_frac}")

    model = MODEL_PRESETS[model_key]
    spec = STACKED_KV_FORMATS[kv_format]
    mla_ratio = _resolve_mla_ratio(model, spec, mla_ratio_override)

    # Reuse paged_kv.KVPageLayout.from_model_preset for exact FP16 baselines.
    gqa_fp16_layout = KVPageLayout.from_model_preset(
        model_key=model_key,
        block_size=block_size,
        precision="bf16",
        mode="gqa",
    )
    gqa_fp16_bpt = float(gqa_fp16_layout.bytes_per_token)
    scale_frac = spec.scale_overhead_frac
    active_rope_frac = rope_elem_frac if spec.kr_fp16 else 0.0

    if not spec.is_mla:
        base_fp16_bpt = gqa_fp16_bpt
    else:
        mla_fp16_layout = KVPageLayout.from_model_preset(
            model_key=model_key,
            block_size=block_size,
            precision="bf16",
            mode="mla",
            mla_ratio=mla_ratio,
        )
        base_fp16_bpt = float(mla_fp16_layout.bytes_per_token)

    if not spec.is_fp8:
        payload_bpt = base_fp16_bpt
        scale_bpt = 0.0
        kr_fp16_bpt = 0.0
        total_bpt_exact = base_fp16_bpt
        dtype_bytes = 2.0
    elif not spec.kr_fp16:
        raw_fp8_bpt = base_fp16_bpt * 0.5
        payload_bpt = raw_fp8_bpt
        scale_bpt = raw_fp8_bpt * scale_frac
        kr_fp16_bpt = 0.0
        total_bpt_exact = raw_fp8_bpt + scale_bpt
        dtype_bytes = 1.0 * (1.0 + scale_frac)
    else:
        c_kv_fp8_bpt = base_fp16_bpt * 0.5 * (1.0 - active_rope_frac)
        scale_bpt = c_kv_fp8_bpt * scale_frac
        kr_fp16_bpt = base_fp16_bpt * active_rope_frac
        payload_bpt = c_kv_fp8_bpt + kr_fp16_bpt
        total_bpt_exact = c_kv_fp8_bpt + scale_bpt + kr_fp16_bpt
        dtype_bytes = (1.0 - active_rope_frac) * (1.0 + scale_frac) + active_rope_frac * 2.0

    total_bpt = max(1, int(round(total_bpt_exact)))
    default_label = f"{model.key}/{spec.label}/P={block_size}"
    layout = KVPageLayout(
        mode="mla" if spec.is_mla else "gqa",
        block_size=block_size,
        n_layers=model.n_layers,
        bytes_per_token=total_bpt,
        bytes_per_block=block_size * total_bpt,
        dtype_bytes=dtype_bytes,
        label=label or default_label,
    )
    info = {
        "gqa_fp16_bpt": gqa_fp16_bpt,
        "mla_ratio_used": mla_ratio,
        "payload_bpt": payload_bpt,
        "scale_bpt": scale_bpt,
        "kr_fp16_bpt": kr_fp16_bpt,
        "total_bpt_exact": total_bpt_exact,
        "total_bpt": float(total_bpt),
        "reduction_vs_gqa_fp16": gqa_fp16_bpt / float(total_bpt),
        "rope_elem_frac": active_rope_frac,
    }
    return layout, info


def _scaled_node_for_cost(base_hw: HardwareSpec, prefill_gpus: int, tp_efficiency: float) -> HardwareSpec:
    """Scale hardware specs like ``kv_transfer._scale_hw_for_prefill_gpus`` while keeping ``base_hw.key``."""
    scaled = _scale_hw_for_prefill_gpus(base_hw, prefill_gpus=prefill_gpus, tp_efficiency=tp_efficiency)
    return replace(scaled, key=base_hw.key)


def _compute_roofline_prefill_ms(
    model: ModelSpec,
    h_scaled: HardwareSpec,
    prec: Literal["bf16", "fp8"],
    seq_len: int,
    mla_ratio: float,
) -> float:
    roof = estimate_roofline(
        model=model,
        hw=h_scaled,
        precision=prec,
        batch_size=1,
        seq_len=seq_len,
        mla_ratio=mla_ratio,
        disagg_pd=True,
    )
    return max(0.0, roof.ttft_ms - roof.kv_transfer_ms)


def _simulate_single_request_transfer(
    *,
    model: ModelSpec,
    h_scaled: HardwareSpec,
    transport: TransportSpec,
    spec: StackedKVFormatSpec,
    mla_ratio: float,
    prefill_compute_ms: float,
    wire_payload_bytes: float,
    raw_kv_elems: float,
    xfer_pages: int,
    pipeline_mode: TransferMode,
    coalesce_pages_per_doorbell: int,
    layer_coalesce_factor: int,
    quantize_on_wire: bool,
) -> tuple[float, float, float, float, int]:
    """Return ``(raw_transfer_ms, exposed_ms, overlapped_ms, ser_deq_ms, total_doorbells)``."""
    n_stages_layers = max(1, math.ceil(model.n_layers / layer_coalesce_factor))
    layer_compute_ms = prefill_compute_ms / n_stages_layers
    layer_payload_mb = (wire_payload_bytes / n_stages_layers) / 1e6

    page_chunks = max(1, math.ceil(xfer_pages / coalesce_pages_per_doorbell))
    bw_chunks = max(1, math.ceil(layer_payload_mb / transport.max_chunk_mb))
    chunks_per_stage = max(bw_chunks, page_chunks)
    total_doorbells = chunks_per_stage * n_stages_layers

    stage_times_ms = tuple(
        ((layer_payload_mb / 1e3) / bw_gbs) * 1000.0 + (chunks_per_stage * ov_us) / 1000.0
        for bw_gbs, ov_us in transport.stages
    )
    handshake_ms = transport.handshake_us / 1000.0

    f_spec = KV_FORMAT_PRESETS[spec.kv_format_key]
    if quantize_on_wire and spec.is_fp8 and f_spec.wire_cast_bytes_per_elem > 0.0:
        eff_hbm_gbs = h_scaled.hbm_bw_gbs * MEMORY_EFFICIENCY
        # Protect k_r in FP16 -> skip casting the rope slice when kr_fp16 is enabled.
        cast_elems = raw_kv_elems * (1.0 - (spec.rope_elem_frac if spec.kr_fp16 else 0.0))
        cast_bytes = cast_elems * f_spec.wire_cast_bytes_per_elem
        serialize_ms = ((cast_bytes / 1e9) / eff_hbm_gbs) * 1000.0
        dequant_ms = serialize_ms
    else:
        serialize_ms = 0.0
        dequant_ms = 0.0

    stage_ser_ms = serialize_ms / n_stages_layers
    stage_deq_ms = dequant_ms / n_stages_layers

    blocking_finish_ms, _ = _run_layer_pipeline(
        n_layers=n_stages_layers,
        layer_compute_ms=layer_compute_ms,
        handshake_ms=handshake_ms,
        layer_serialize_ms=stage_ser_ms,
        stage_times_ms=stage_times_ms,
        layer_dequant_ms=stage_deq_ms,
        mode="blocking",
    )
    raw_transfer_ms = max(0.0, blocking_finish_ms - prefill_compute_ms)

    if pipeline_mode == "blocking":
        finish_ms = blocking_finish_ms
    else:
        finish_ms, _ = _run_layer_pipeline(
            n_layers=n_stages_layers,
            layer_compute_ms=layer_compute_ms,
            handshake_ms=handshake_ms,
            layer_serialize_ms=stage_ser_ms,
            stage_times_ms=stage_times_ms,
            layer_dequant_ms=stage_deq_ms,
            mode="pipelined",
        )

    exposed_ms = max(0.0, finish_ms - prefill_compute_ms)
    overlapped_ms = max(0.0, raw_transfer_ms - exposed_ms)
    return raw_transfer_ms, exposed_ms, overlapped_ms, serialize_ms + dequant_ms, total_doorbells


def _effective_compute_precision(config: StackedServingConfig, spec: StackedKVFormatSpec) -> Literal["bf16", "fp8"]:
    if config.compute_precision == "fp8":
        return "fp8"
    if config.compute_precision == "bf16":
        return "bf16"
    # match_kv: mirror kv_transfer.simulate_kv_transfer exactly.
    if config.quantize_on_wire and spec.is_fp8:
        return "bf16"
    return "fp8" if spec.is_fp8 else "bf16"


def simulate_stacked_paged_pd(
    requests: Sequence[Request],
    config: StackedServingConfig,
) -> StackedServingResult:
    """Run an analytical stacked MLA + FP8 + paged radix P/D simulation (NOT measured)."""
    model = MODEL_PRESETS[config.model_key]
    base_hw = HARDWARE_PRESETS[config.hw_key]
    transport = TRANSPORT_PRESETS[config.transport_key]
    spec = STACKED_KV_FORMATS[config.kv_format]
    layout, byte_info = build_stacked_page_layout(
        model_key=config.model_key,
        block_size=config.block_size,
        kv_format=config.kv_format,
        mla_ratio_override=config.mla_ratio_override,
        rope_elem_frac=config.rope_elem_frac,
    )
    mla_ratio = byte_info["mla_ratio_used"]

    if config.capacity_blocks is not None:
        if config.capacity_blocks <= 0:
            raise ValueError("capacity_blocks must be positive")
        cap_blocks = config.capacity_blocks
    else:
        cap_blocks = max(1, int((config.pool_mb_per_worker * 1e6) // layout.bytes_per_block))
    effective_pool_mb = (cap_blocks * layout.bytes_per_block) / 1e6

    h_scaled = _scaled_node_for_cost(base_hw, config.prefill_gpus, config.tp_efficiency)
    cost_meta = HARDWARE_COST_META[config.hw_key]
    node_usd_per_hr = cost_meta.cloud_usd_per_hr * config.prefill_gpus
    node_tdp_watts = cost_meta.tdp_watts * config.prefill_gpus
    comp_prec = _effective_compute_precision(config, spec)

    if not requests:
        return StackedServingResult(
            model_key=config.model_key,
            hw_key=config.hw_key,
            prefill_gpus=config.prefill_gpus,
            transport_key=config.transport_key,
            effective_bw_gbs=transport.effective_bw_gbs,
            kv_format=config.kv_format,
            block_size=config.block_size,
            pipeline_mode=config.pipeline_mode,
            transfer_scope=config.transfer_scope,
            wire_compression_ratio=config.wire_compression_ratio,
            coalesce_pages_per_doorbell=config.coalesce_pages_per_doorbell,
            layer_coalesce_factor=config.layer_coalesce_factor,
            quantize_on_wire=config.quantize_on_wire,
            bytes_per_token=layout.bytes_per_token,
            bytes_per_block=layout.bytes_per_block,
            gqa_fp16_bytes_per_token=int(byte_info["gqa_fp16_bpt"]),
            scale_bytes_per_token=byte_info["scale_bpt"],
            kr_fp16_bytes_per_token=byte_info["kr_fp16_bpt"],
            kv_reduction_vs_gqa_fp16=byte_info["reduction_vs_gqa_fp16"],
            page_table_bytes_per_req_mean=0.0,
            pool_mb_per_worker=effective_pool_mb,
            capacity_blocks_per_worker=cap_blocks,
            num_requests=0,
            token_exact_prefix_hit_rate=0.0,
            page_aligned_prefix_hit_rate=0.0,
            prefix_alignment_loss_pct_pts=0.0,
            peak_block_utilization=0.0,
            mean_block_utilization=0.0,
            frag_waste_pct=0.0,
            theoretical_frag_pct=0.0,
            total_evictions=0,
            eviction_hook_calls=0,
            evicted_sink_blocks=0,
            cow_copies=0,
            dedup_hits=0,
            invariants_verified=True,
            leaked_blocks_post_drain=0,
            mean_active_kv_mb=0.0,
            mean_allocated_kv_mb=0.0,
            mean_wire_kv_mb=0.0,
            mean_doorbells_per_req=0.0,
            mean_prefill_compute_ms=0.0,
            mean_raw_transfer_ms=0.0,
            mean_exposed_transfer_ms=0.0,
            p99_exposed_transfer_ms=0.0,
            mean_overlapped_ms=0.0,
            overlap_efficiency_pct=0.0,
            mean_serialize_dequant_ms=0.0,
            ttft_p50_ms=0.0,
            ttft_p99_ms=0.0,
            tpot_p99_ms=0.0,
            throughput_tok_s=0.0,
            est_blended_usd_per_1m=0.0,
            est_hbm_cost_share_per_req_usd_hr=0.0,
            kv_slots_per_node=0,
            est_slot_usd_per_hr=float("inf"),
        )

    ordered = sorted(requests, key=lambda r: (r.arrival_ms, r.req_id))
    prefill_tables = [
        PagedBlockTable(
            layout=layout,
            capacity_blocks=cap_blocks,
            high_watermark=config.high_watermark,
            low_watermark=config.low_watermark,
            eviction_policy=config.eviction_policy,
            num_sink_blocks=config.num_sink_blocks,
            recent_window_blocks=config.recent_window_blocks,
        )
        for _ in range(config.num_prefill_workers)
    ]
    # Parallel token-exact RadixPrefixCache per worker (same token capacity) to quantify alignment loss.
    exact_caches = [
        RadixPrefixCache(max_tokens=cap_blocks * config.block_size)
        for _ in range(config.num_prefill_workers)
    ]

    prefill_free_at = [0.0 for _ in range(config.num_prefill_workers)]
    pin_releases: list[list[tuple[float, int]]] = [[] for _ in range(config.num_prefill_workers)]
    decode_rdma_free_at = [0.0 for _ in range(config.num_decode_workers)]
    decode_load_est = [0.0 for _ in range(config.num_decode_workers)]
    decode_buckets: list[list[dict[str, float | int]]] = [[] for _ in range(config.num_decode_workers)]

    prefill_ms_cache: dict[int, float] = {}
    ttfts: list[float] = []
    prefill_times: list[float] = []
    raw_xfers: list[float] = []
    exposed_xfers: list[float] = []
    overlaps: list[float] = []
    ser_deqs: list[float] = []
    doorbells: list[int] = []
    active_bytes_list: list[int] = []
    alloc_bytes_list: list[int] = []
    wire_bytes_list: list[float] = []
    pt_bytes_list: list[int] = []
    theo_waste_sum = 0.0
    theo_res_sum = 0.0
    first_arrival = ordered[0].arrival_ms
    makespan_ms = 0.0

    for req in ordered:
        arr = req.arrival_ms
        for wid in range(config.num_prefill_workers):
            heap = pin_releases[wid]
            while heap and heap[0][0] <= arr:
                _, rid = heapq.heappop(heap)
                prefill_tables[wid].release_sequence(rid)

        tokens = (
            req.token_ids
            if req.token_ids is not None
            else tuple(_gen_tokens(_stable_seed("req", req.req_id), req.prompt_tokens, vocab_offset=100))
        )

        best_p = 0
        best_key: tuple[float, float, int] | None = None
        for pid in range(config.num_prefill_workers):
            pm = prefill_tables[pid].match_prefix(tokens, update_stats=False, touch=False)
            uncached_est = max(1, req.prompt_tokens - pm.matched_tokens)
            est_prefill = prefill_ms_cache.get(uncached_est)
            if est_prefill is None:
                est_prefill = _compute_roofline_prefill_ms(model, h_scaled, comp_prec, uncached_est, mla_ratio)
                prefill_ms_cache[uncached_est] = est_prefill
            est_start = max(arr, prefill_free_at[pid])
            key = (est_start + est_prefill, prefill_free_at[pid], pid)
            if best_key is None or key < best_key:
                best_key = key
                best_p = pid

        p_start = max(arr, prefill_free_at[best_p])
        worker_heap = pin_releases[best_p]
        while worker_heap and worker_heap[0][0] <= p_start:
            _, rid = heapq.heappop(worker_heap)
            prefill_tables[best_p].release_sequence(rid)

        req_blocks = math.ceil(len(tokens) / config.block_size)
        if req_blocks > cap_blocks:
            raise MemoryError(
                f"Request {req.req_id} needs {req_blocks} blocks ({len(tokens)} tokens, P={config.block_size}) "
                f"exceeding worker capacity of {cap_blocks} blocks ({effective_pool_mb:.1f} MB) for {config.kv_format}"
            )
        while worker_heap and prefill_tables[best_p].pinned_blocks + req_blocks > cap_blocks:
            rel_ms, rid = heapq.heappop(worker_heap)
            prefill_tables[best_p].release_sequence(rid)
            if rel_ms > p_start:
                p_start = rel_ms

        exact_caches[best_p].match(tokens, update_stats=True, touch=True)
        exact_caches[best_p].insert(tokens)

        alloc = prefill_tables[best_p].allocate_sequence(req.req_id, tokens, update_stats=True)
        uncached_tokens = max(1, req.prompt_tokens - alloc.matched_tokens)
        prefill_ms = prefill_ms_cache.get(uncached_tokens)
        if prefill_ms is None:
            prefill_ms = _compute_roofline_prefill_ms(model, h_scaled, comp_prec, uncached_tokens, mla_ratio)
            prefill_ms_cache[uncached_tokens] = prefill_ms
        p_done = p_start + prefill_ms
        prefill_free_at[best_p] = p_done

        if config.transfer_scope == "uncached_only":
            xfer_pages = max(1, math.ceil(uncached_tokens / config.block_size))
            xfer_tokens_padded = xfer_pages * config.block_size
            xfer_bytes = xfer_pages * layout.bytes_per_block
        else:
            xfer_pages = len(alloc.block_ids)
            xfer_tokens_padded = xfer_pages * config.block_size
            xfer_bytes = alloc.allocated_bytes

        wire_payload_bytes = xfer_bytes / config.wire_compression_ratio
        raw_kv_elems = (
            2.0 * model.n_layers * xfer_tokens_padded * model.n_kv_heads * model.head_dim / mla_ratio
        )

        raw_xfer_ms, ideal_exposed_ms, overlapped_ms, ser_deq_ms, n_doorbells = (
            _simulate_single_request_transfer(
                model=model,
                h_scaled=h_scaled,
                transport=transport,
                spec=spec,
                mla_ratio=mla_ratio,
                prefill_compute_ms=prefill_ms,
                wire_payload_bytes=wire_payload_bytes,
                raw_kv_elems=raw_kv_elems,
                xfer_pages=xfer_pages,
                pipeline_mode=config.pipeline_mode,
                coalesce_pages_per_doorbell=config.coalesce_pages_per_doorbell,
                layer_coalesce_factor=config.layer_coalesce_factor,
                quantize_on_wire=config.quantize_on_wire,
            )
        )

        best_d = min(
            range(config.num_decode_workers),
            key=lambda d: (decode_load_est[d], decode_rdma_free_at[d], d),
        )
        if config.pipeline_mode == "blocking":
            xfer_start = max(p_done, decode_rdma_free_at[best_d])
            xfer_done = xfer_start + raw_xfer_ms
        else:
            # Ideal pipelined finish or FIFO NIC queue tail, whichever is later.
            xfer_done = max(p_done + ideal_exposed_ms, decode_rdma_free_at[best_d] + raw_xfer_ms)
        decode_rdma_free_at[best_d] = xfer_done
        exposed_ms = max(0.0, xfer_done - p_done)

        heapq.heappush(worker_heap, (xfer_done, req.req_id))

        ttfts.append(xfer_done - arr)
        prefill_times.append(prefill_ms)
        raw_xfers.append(raw_xfer_ms)
        exposed_xfers.append(exposed_ms)
        overlaps.append(overlapped_ms)
        ser_deqs.append(ser_deq_ms)
        doorbells.append(n_doorbells)
        active_bytes_list.append(alloc.active_bytes)
        alloc_bytes_list.append(alloc.allocated_bytes)
        wire_bytes_list.append(wire_payload_bytes * (1.0 + transport.header_overhead_frac))
        pt_bytes_list.append(len(alloc.block_ids) * config.page_table_entry_bytes)
        theo_waste_sum += (config.block_size - 1) / 2.0
        theo_res_sum += len(alloc.block_ids) * config.block_size
        if xfer_done > makespan_ms:
            makespan_ms = xfer_done

        rem_out = req.output_tokens - 1
        if rem_out > 0:
            decode_load_est[best_d] += rem_out * config.decode_step_ms
            decode_buckets[best_d].append(
                {
                    "req_id": req.req_id,
                    "ready_ms": xfer_done,
                    "last_ms": xfer_done,
                    "rem_out": rem_out,
                }
            )

    for wid in range(config.num_prefill_workers):
        heap = pin_releases[wid]
        while heap:
            _, rid = heapq.heappop(heap)
            prefill_tables[wid].release_sequence(rid)

    invariants_ok = True
    leaked_blocks = 0
    for table in prefill_tables:
        table.verify_invariants()
        leaked_blocks += table.pinned_blocks
    if leaked_blocks != 0:
        invariants_ok = False

    tpots: list[float] = []
    for bucket in decode_buckets:
        if not bucket:
            continue
        bucket.sort(key=lambda s: (float(s["ready_ms"]), int(s["req_id"])))
        arrivals = deque(bucket)
        decode_wait: deque[dict[str, float | int]] = deque()
        active_decode: list[dict[str, float | int]] = []
        t = float(arrivals[0]["ready_ms"])

        while arrivals or decode_wait or active_decode:
            while arrivals and float(arrivals[0]["ready_ms"]) <= t:
                decode_wait.append(arrivals.popleft())
            while decode_wait and len(active_decode) < config.decode_max_batch:
                active_decode.append(decode_wait.popleft())
            if not active_decode:
                t = float(arrivals[0]["ready_ms"])
                continue
            step_dur = config.decode_step_ms + config.decode_batch_slope_ms * len(active_decode)
            t += step_dur
            next_active: list[dict[str, float | int]] = []
            for item in active_decode:
                tpots.append(t - float(item["last_ms"]))
                item["last_ms"] = t
                rem = int(item["rem_out"]) - 1
                item["rem_out"] = rem
                if rem > 0:
                    next_active.append(item)
            active_decode = next_active
        if t > makespan_ms:
            makespan_ms = t

    total_q = sum(t.total_query_tokens for t in prefill_tables)
    total_m = sum(t.total_matched_tokens for t in prefill_tables)
    page_hit_rate = (total_m / total_q) if total_q > 0 else 0.0

    exact_q = sum(c.total_query_tokens for c in exact_caches)
    exact_m = sum(c.total_matched_tokens for c in exact_caches)
    exact_hit_rate = (exact_m / exact_q) if exact_q > 0 else 0.0

    table_stats = [t.stats() for t in prefill_tables]
    peak_util = max(s.peak_utilization for s in table_stats)
    mean_util = float(np.mean([s.mean_utilization for s in table_stats]))
    total_reserved = sum(t._cum_reserved_slots for t in prefill_tables)
    total_wasted = sum(t._cum_wasted_slots for t in prefill_tables)
    frag_waste_pct = (total_wasted / total_reserved * 100.0) if total_reserved > 0 else 0.0
    theoretical_frag_pct = (theo_waste_sum / theo_res_sum * 100.0) if theo_res_sum > 0 else 0.0

    mean_raw_xfer = float(np.mean(raw_xfers))
    mean_overlapped = float(np.mean(overlaps))
    overlap_eff = (100.0 * mean_overlapped / mean_raw_xfer) if mean_raw_xfer > 0 else 0.0

    mean_alloc_bytes = float(np.mean(alloc_bytes_list))
    mean_pt_bytes = float(np.mean(pt_bytes_list))
    mean_seq_len = max(1, int(round(float(np.mean([r.prompt_tokens for r in ordered])))))
    # Reuse cost_model.estimate_token_cost with the actual KV footprint ratio.
    hw_kv_bpt = byte_info["gqa_fp16_bpt"] * (0.5 if comp_prec == "fp8" else 1.0)
    cost_mla_ratio = hw_kv_bpt / float(layout.bytes_per_token)
    token_cost = estimate_token_cost(
        hardware=h_scaled,
        model=model,
        precision=comp_prec,
        batch_size=max(1, min(config.decode_max_batch, len(ordered) // config.num_decode_workers)),
        seq_len=mean_seq_len,
        mla_ratio=cost_mla_ratio,
        prefix_hit_rate=page_hit_rate,
        utilization=config.utilization,
        cloud_usd_per_hr=node_usd_per_hr,
        tdp_watts=node_tdp_watts,
        disagg_pd=True,
    )
    hbm_cap_bytes = h_scaled.hbm_capacity_gb * 1e9
    weight_bytes = model.total_params_b * 1e9 * (1.0 if comp_prec == "fp8" else 2.0)
    slot_bytes = mean_alloc_bytes + mean_pt_bytes
    est_hbm_cost_share = (slot_bytes / hbm_cap_bytes) * node_usd_per_hr if hbm_cap_bytes > 0 else 0.0
    free_kv_bytes = max(0.0, hbm_cap_bytes - weight_bytes)
    kv_slots_per_node = int(free_kv_bytes // slot_bytes) if slot_bytes > 0 else 0
    est_slot_usd_per_hr = (node_usd_per_hr / kv_slots_per_node) if kv_slots_per_node > 0 else float("inf")

    total_output_tokens = sum(r.output_tokens for r in ordered)
    total_time_ms = max(0.0, makespan_ms - first_arrival)
    throughput = (total_output_tokens / (total_time_ms / 1000.0)) if total_time_ms > 0 else 0.0

    return StackedServingResult(
        model_key=config.model_key,
        hw_key=config.hw_key,
        prefill_gpus=config.prefill_gpus,
        transport_key=config.transport_key,
        effective_bw_gbs=transport.effective_bw_gbs,
        kv_format=config.kv_format,
        block_size=config.block_size,
        pipeline_mode=config.pipeline_mode,
        transfer_scope=config.transfer_scope,
        wire_compression_ratio=config.wire_compression_ratio,
        coalesce_pages_per_doorbell=config.coalesce_pages_per_doorbell,
        layer_coalesce_factor=config.layer_coalesce_factor,
        quantize_on_wire=config.quantize_on_wire,
        bytes_per_token=layout.bytes_per_token,
        bytes_per_block=layout.bytes_per_block,
        gqa_fp16_bytes_per_token=int(byte_info["gqa_fp16_bpt"]),
        scale_bytes_per_token=byte_info["scale_bpt"],
        kr_fp16_bytes_per_token=byte_info["kr_fp16_bpt"],
        kv_reduction_vs_gqa_fp16=byte_info["reduction_vs_gqa_fp16"],
        page_table_bytes_per_req_mean=mean_pt_bytes,
        pool_mb_per_worker=effective_pool_mb,
        capacity_blocks_per_worker=cap_blocks,
        num_requests=len(ordered),
        token_exact_prefix_hit_rate=exact_hit_rate,
        page_aligned_prefix_hit_rate=page_hit_rate,
        prefix_alignment_loss_pct_pts=(exact_hit_rate - page_hit_rate) * 100.0,
        peak_block_utilization=peak_util,
        mean_block_utilization=mean_util,
        frag_waste_pct=frag_waste_pct,
        theoretical_frag_pct=theoretical_frag_pct,
        total_evictions=sum(s.total_evictions for s in table_stats),
        eviction_hook_calls=sum(s.eviction_hook_calls for s in table_stats),
        evicted_sink_blocks=sum(s.evicted_sink_blocks for s in table_stats),
        cow_copies=sum(s.cow_copies for s in table_stats),
        dedup_hits=sum(s.dedup_hits for s in table_stats),
        invariants_verified=invariants_ok,
        leaked_blocks_post_drain=leaked_blocks,
        mean_active_kv_mb=float(np.mean(active_bytes_list)) / 1e6,
        mean_allocated_kv_mb=mean_alloc_bytes / 1e6,
        mean_wire_kv_mb=float(np.mean(wire_bytes_list)) / 1e6,
        mean_doorbells_per_req=float(np.mean(doorbells)),
        mean_prefill_compute_ms=float(np.mean(prefill_times)),
        mean_raw_transfer_ms=mean_raw_xfer,
        mean_exposed_transfer_ms=float(np.mean(exposed_xfers)),
        p99_exposed_transfer_ms=_percentile(exposed_xfers, 99),
        mean_overlapped_ms=mean_overlapped,
        overlap_efficiency_pct=overlap_eff,
        mean_serialize_dequant_ms=float(np.mean(ser_deqs)),
        ttft_p50_ms=_percentile(ttfts, 50),
        ttft_p99_ms=_percentile(ttfts, 99),
        tpot_p99_ms=_percentile(tpots, 99),
        throughput_tok_s=throughput,
        est_blended_usd_per_1m=token_cost.blended_usd_per_1m,
        est_hbm_cost_share_per_req_usd_hr=est_hbm_cost_share,
        kv_slots_per_node=kv_slots_per_node,
        est_slot_usd_per_hr=est_slot_usd_per_hr,
    )


def simulate_unpaged_baseline(
    requests: Sequence[Request],
    *,
    model_key: str = "deepseek_v4_1_flash_763b_a16b",
    hw_key: str = "gb200_nvl72_gpu",
    prefill_gpus: int = 8,
    tp_efficiency: float = 0.85,
    transport_key: str = "ib_400g",
    pool_mb_per_worker: float = 2000.0,
    num_prefill_workers: int = 2,
    num_decode_workers: int = 2,
    compute_precision: ComputePrecisionMode = "fp8",
) -> StackedServingResult:
    """Unpaged ``GQA-FP16`` serialized P/D baseline reusing ``RadixPrefixCache`` + ``kv_transfer``."""
    model = MODEL_PRESETS[model_key]
    base_hw = HARDWARE_PRESETS[hw_key]
    transport = TRANSPORT_PRESETS[transport_key]
    layout, byte_info = build_stacked_page_layout(model_key, block_size=1, kv_format="gqa_fp16")
    gqa_bpt = layout.bytes_per_token
    max_tokens = max(1, int((pool_mb_per_worker * 1e6) // gqa_bpt))
    h_scaled = _scaled_node_for_cost(base_hw, prefill_gpus, tp_efficiency)
    cost_meta = HARDWARE_COST_META[hw_key]
    node_usd_per_hr = cost_meta.cloud_usd_per_hr * prefill_gpus
    node_tdp_watts = cost_meta.tdp_watts * prefill_gpus
    comp_prec: Literal["bf16", "fp8"] = "bf16" if compute_precision == "match_kv" else compute_precision

    ordered = sorted(requests, key=lambda r: (r.arrival_ms, r.req_id))
    caches = [RadixPrefixCache(max_tokens=max_tokens) for _ in range(num_prefill_workers)]
    prefill_free_at = [0.0] * num_prefill_workers
    decode_rdma_free_at = [0.0] * num_decode_workers
    decode_load_est = [0.0] * num_decode_workers
    decode_buckets: list[list[dict[str, float | int]]] = [[] for _ in range(num_decode_workers)]

    ttfts: list[float] = []
    prefills: list[float] = []
    xfers: list[float] = []
    doorbells: list[int] = []
    active_bytes_list: list[int] = []
    wire_bytes_list: list[float] = []
    first_arrival = ordered[0].arrival_ms if ordered else 0.0
    makespan_ms = 0.0

    for req in ordered:
        arr = req.arrival_ms
        tokens = (
            req.token_ids
            if req.token_ids is not None
            else tuple(_gen_tokens(_stable_seed("req", req.req_id), req.prompt_tokens, vocab_offset=100))
        )
        best_p = min(
            range(num_prefill_workers),
            key=lambda pid: (
                max(arr, prefill_free_at[pid])
                + _compute_roofline_prefill_ms(
                    model,
                    h_scaled,
                    comp_prec,
                    max(1, len(tokens) - caches[pid].match(tokens, update_stats=False, touch=False)),
                    1.0,
                ),
                prefill_free_at[pid],
                pid,
            ),
        )
        matched = caches[best_p].match(tokens, update_stats=True, touch=True)
        caches[best_p].insert(tokens)
        uncached = max(1, len(tokens) - matched)

        p_start = max(arr, prefill_free_at[best_p])
        prefill_ms = _compute_roofline_prefill_ms(model, h_scaled, comp_prec, uncached, 1.0)
        p_done = p_start + prefill_ms
        prefill_free_at[best_p] = p_done

        xfer_bytes = uncached * gqa_bpt
        raw_xfer_ms, _, _, _, n_db = _simulate_single_request_transfer(
            model=model,
            h_scaled=h_scaled,
            transport=transport,
            spec=STACKED_KV_FORMATS["gqa_fp16"],
            mla_ratio=1.0,
            prefill_compute_ms=prefill_ms,
            wire_payload_bytes=float(xfer_bytes),
            raw_kv_elems=float(2 * model.n_layers * uncached * model.n_kv_heads * model.head_dim),
            xfer_pages=1,
            pipeline_mode="blocking",
            coalesce_pages_per_doorbell=1,
            layer_coalesce_factor=1,
            quantize_on_wire=False,
        )
        best_d = min(range(num_decode_workers), key=lambda d: (decode_load_est[d], decode_rdma_free_at[d], d))
        xfer_start = max(p_done, decode_rdma_free_at[best_d])
        xfer_done = xfer_start + raw_xfer_ms
        decode_rdma_free_at[best_d] = xfer_done

        ttfts.append(xfer_done - arr)
        prefills.append(prefill_ms)
        xfers.append(xfer_done - p_done)
        doorbells.append(n_db)
        active_bytes_list.append(len(tokens) * gqa_bpt)
        wire_bytes_list.append(xfer_bytes * (1.0 + transport.header_overhead_frac))
        if xfer_done > makespan_ms:
            makespan_ms = xfer_done
        rem_out = req.output_tokens - 1
        if rem_out > 0:
            decode_load_est[best_d] += rem_out * 12.0
            decode_buckets[best_d].append(
                {"req_id": req.req_id, "ready_ms": xfer_done, "last_ms": xfer_done, "rem_out": rem_out}
            )

    tpots: list[float] = []
    for bucket in decode_buckets:
        if not bucket:
            continue
        bucket.sort(key=lambda s: (float(s["ready_ms"]), int(s["req_id"])))
        arrivals = deque(bucket)
        decode_wait: deque[dict[str, float | int]] = deque()
        active_decode: list[dict[str, float | int]] = []
        t = float(arrivals[0]["ready_ms"])
        while arrivals or decode_wait or active_decode:
            while arrivals and float(arrivals[0]["ready_ms"]) <= t:
                decode_wait.append(arrivals.popleft())
            while decode_wait and len(active_decode) < 64:
                active_decode.append(decode_wait.popleft())
            if not active_decode:
                t = float(arrivals[0]["ready_ms"])
                continue
            t += 12.0 + 0.6 * len(active_decode)
            nxt: list[dict[str, float | int]] = []
            for item in active_decode:
                tpots.append(t - float(item["last_ms"]))
                item["last_ms"] = t
                rem = int(item["rem_out"]) - 1
                item["rem_out"] = rem
                if rem > 0:
                    nxt.append(item)
            active_decode = nxt
        if t > makespan_ms:
            makespan_ms = t

    exact_q = sum(c.total_query_tokens for c in caches)
    exact_m = sum(c.total_matched_tokens for c in caches)
    hit_rate = (exact_m / exact_q) if exact_q > 0 else 0.0
    mean_alloc_bytes = float(np.mean(active_bytes_list)) if active_bytes_list else 0.0
    mean_seq_len = max(1, int(round(float(np.mean([r.prompt_tokens for r in ordered]))))) if ordered else 1
    token_cost = estimate_token_cost(
        hardware=h_scaled,
        model=model,
        precision=comp_prec,
        batch_size=max(1, min(64, len(ordered) // num_decode_workers)),
        seq_len=mean_seq_len,
        mla_ratio=0.5 if comp_prec == "fp8" else 1.0,
        prefix_hit_rate=hit_rate,
        utilization=0.50,
        cloud_usd_per_hr=node_usd_per_hr,
        tdp_watts=node_tdp_watts,
        disagg_pd=True,
    )
    hbm_cap_bytes = h_scaled.hbm_capacity_gb * 1e9
    weight_bytes = model.total_params_b * 1e9 * (1.0 if comp_prec == "fp8" else 2.0)
    kv_slots = int(max(0.0, hbm_cap_bytes - weight_bytes) // mean_alloc_bytes) if mean_alloc_bytes > 0 else 0
    total_output = sum(r.output_tokens for r in ordered)
    makespan_dur = max(0.0, makespan_ms - first_arrival)

    return StackedServingResult(
        model_key=model_key,
        hw_key=hw_key,
        prefill_gpus=prefill_gpus,
        transport_key=transport_key,
        effective_bw_gbs=transport.effective_bw_gbs,
        kv_format="gqa_fp16",
        block_size=1,
        pipeline_mode="blocking",
        transfer_scope="uncached_only",
        wire_compression_ratio=1.0,
        coalesce_pages_per_doorbell=1,
        layer_coalesce_factor=1,
        quantize_on_wire=False,
        bytes_per_token=gqa_bpt,
        bytes_per_block=gqa_bpt,
        gqa_fp16_bytes_per_token=int(byte_info["gqa_fp16_bpt"]),
        scale_bytes_per_token=0.0,
        kr_fp16_bytes_per_token=0.0,
        kv_reduction_vs_gqa_fp16=1.0,
        page_table_bytes_per_req_mean=0.0,
        pool_mb_per_worker=(max_tokens * gqa_bpt) / 1e6,
        capacity_blocks_per_worker=max_tokens,
        num_requests=len(ordered),
        token_exact_prefix_hit_rate=hit_rate,
        page_aligned_prefix_hit_rate=hit_rate,
        prefix_alignment_loss_pct_pts=0.0,
        peak_block_utilization=max(c.cached_tokens / max_tokens for c in caches),
        mean_block_utilization=float(np.mean([c.cached_tokens / max_tokens for c in caches])),
        frag_waste_pct=0.0,
        theoretical_frag_pct=0.0,
        total_evictions=sum(c.evictions for c in caches),
        eviction_hook_calls=0,
        evicted_sink_blocks=0,
        cow_copies=0,
        dedup_hits=0,
        invariants_verified=all(c.verify_invariants() <= max_tokens for c in caches),
        leaked_blocks_post_drain=0,
        mean_active_kv_mb=mean_alloc_bytes / 1e6,
        mean_allocated_kv_mb=mean_alloc_bytes / 1e6,
        mean_wire_kv_mb=float(np.mean(wire_bytes_list)) / 1e6 if wire_bytes_list else 0.0,
        mean_doorbells_per_req=float(np.mean(doorbells)) if doorbells else 0.0,
        mean_prefill_compute_ms=float(np.mean(prefills)) if prefills else 0.0,
        mean_raw_transfer_ms=float(np.mean(xfers)) if xfers else 0.0,
        mean_exposed_transfer_ms=float(np.mean(xfers)) if xfers else 0.0,
        p99_exposed_transfer_ms=_percentile(xfers, 99) if xfers else 0.0,
        mean_overlapped_ms=0.0,
        overlap_efficiency_pct=0.0,
        mean_serialize_dequant_ms=0.0,
        ttft_p50_ms=_percentile(ttfts, 50) if ttfts else 0.0,
        ttft_p99_ms=_percentile(ttfts, 99) if ttfts else 0.0,
        tpot_p99_ms=_percentile(tpots, 99) if tpots else 0.0,
        throughput_tok_s=(total_output / (makespan_dur / 1000.0)) if makespan_dur > 0 else 0.0,
        est_blended_usd_per_1m=token_cost.blended_usd_per_1m,
        est_hbm_cost_share_per_req_usd_hr=(mean_alloc_bytes / hbm_cap_bytes) * node_usd_per_hr,
        kv_slots_per_node=kv_slots,
        est_slot_usd_per_hr=(node_usd_per_hr / kv_slots) if kv_slots > 0 else float("inf"),
    )


def evaluate_mla_fp8_fidelity(
    seq_lengths: Sequence[int] = (128, 512, 1024),
    *,
    per_token: bool = True,
    seed: int = 42,
    d_model: int = 128,
    n_heads: int = 8,
    n_kv_heads: int = 2,
    kv_lora_rank: int = 32,
    qk_nope_head_dim: int = 16,
    qk_rope_head_dim: int = 8,
    v_head_dim: int = 16,
) -> list[FidelityResult]:
    """Measure CPU attention fidelity for MLA + FP8 E4M3 with and without ``k_r`` FP16 protection.

    Uses ``MLAAttention`` from ``mla_kv.py``, ``quantize_fp8_kv`` / ``dequantize_fp8_kv``
    from ``kv_lowbit.py``, and cross-checks against ``fp8_kv.evaluate_attention_quant_error``.
    Default ``MLAAttention`` dims give exact ``8.0x`` MLA compression vs. ``MHA-FP16``.
    """
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    mla = MLAAttention(
        d_model=d_model,
        n_heads=n_heads,
        kv_lora_rank=kv_lora_rank,
        qk_nope_head_dim=qk_nope_head_dim,
        qk_rope_head_dim=qk_rope_head_dim,
        v_head_dim=v_head_dim,
    )
    qk_dim = qk_nope_head_dim + qk_rope_head_dim
    w_gk = nn.Linear(d_model, n_kv_heads * qk_dim, bias=False)
    w_gv = nn.Linear(d_model, n_kv_heads * v_head_dim, bias=False)
    w_gq = nn.Linear(d_model, n_heads * qk_dim, bias=False)

    mha_stats = mla.kv_cache_bytes(seq_len=1, n_layers=1, dtype_bytes=2)
    mha_fp16_bptl = float(mha_stats["mha_bytes"])
    mla_fp16_bptl = float(mha_stats["mla_bytes"])
    scale_mode = "per_token_head" if per_token else "per_tensor"
    results: list[FidelityResult] = []

    for seq_len in seq_lengths:
        data = _build_synthetic_kv(
            seq_len=seq_len,
            mla=mla,
            w_gk=w_gk,
            w_gv=w_gv,
            w_gq=w_gq,
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            seed=seed + seq_len,
        )
        with torch.no_grad():
            c_ref = data["c_kv"].to(torch.float16).to(torch.float32)
            r_ref = data["k_r"].to(torch.float16).to(torch.float32)
            logits_ref, out_ref = _decode_mla_absorbed(
                data["q_absorbed"], data["q_rope"], c_ref, r_ref, data["w_uv"], mla.scale
            )
            rope_ref = torch.einsum("bhtd,bsd->bhts", data["q_rope"], r_ref) * mla.scale

            # Reuse kv_lowbit.quantize_fp8_kv / dequantize_fp8_kv (4D B, H=1, T, D wrapper).
            q_c = quantize_fp8_kv(data["c_kv"].unsqueeze(1), per_token=per_token)
            q_r = quantize_fp8_kv(data["k_r"].unsqueeze(1), per_token=per_token)
            c_hat = dequantize_fp8_kv(q_c).squeeze(1)
            r_hat = dequantize_fp8_kv(q_r).squeeze(1)

            c_bptl = q_c.packed_bytes() / float(seq_len)
            r_fp8_bptl = q_r.packed_bytes() / float(seq_len)
            r_fp16_bptl = float(qk_rope_head_dim * 2)

            for fmt_name, r_use, r_bptl, kr_flag in (
                ("mla_fp8", r_hat, r_fp8_bptl, False),
                ("mla_fp8_kr16", r_ref, r_fp16_bptl, True),
            ):
                logits_hat, out_hat = _decode_mla_absorbed(
                    data["q_absorbed"], data["q_rope"], c_hat, r_use, data["w_uv"], mla.scale
                )
                rope_hat = torch.einsum("bhtd,bsd->bhts", data["q_rope"], r_use) * mla.scale
                rope_err = float((rope_hat - rope_ref).abs().max().item())
                em = _error_metrics(logits_ref, out_ref, logits_hat, out_hat)
                tot_bptl = c_bptl + r_bptl
                results.append(
                    FidelityResult(
                        seq_len=seq_len,
                        kv_format=fmt_name,
                        fp8_impl="kv_lowbit",
                        per_token=per_token,
                        kr_fp16=kr_flag,
                        bytes_per_tok_layer=tot_bptl,
                        baseline_fp16_bytes_per_tok_layer=mha_fp16_bptl,
                        ratio_vs_baseline_fp16=mha_fp16_bptl / tot_bptl,
                        baseline_label=f"MHA-{n_heads}-FP16",
                        output_cosine_sim=em["output_cosine_sim"],
                        max_logit_err=em["max_logit_err"],
                        logit_rmse=em["logit_rmse"],
                        rel_l2_err=em["rel_l2_err"],
                        rope_max_logit_err=rope_err,
                    )
                )

        # Cross-check with fp8_kv.evaluate_attention_quant_error (IEEE RTNE float8_e4m3fn).
        for kr_flag, fmt_name, r_bptl in (
            (False, "mla_fp8", float(qk_rope_head_dim) + (4.0 if per_token else 4.0 / seq_len)),
            (True, "mla_fp8_kr16", float(qk_rope_head_dim * 2)),
        ):
            fp8_res = evaluate_attention_quant_error(
                seq_len=seq_len,
                scale_mode=scale_mode,
                seed=seed,
                d_model=d_model,
                n_heads=n_heads,
                n_kv_heads=n_kv_heads,
                kv_lora_rank=kv_lora_rank,
                qk_nope_head_dim=qk_nope_head_dim,
                qk_rope_head_dim=qk_rope_head_dim,
                v_head_dim=v_head_dim,
                kr_fp16=kr_flag,
            )["mla_fp8_e4m3"]
            c_fp8_bptl = float(kv_lora_rank) + (4.0 if per_token else 4.0 / seq_len)
            tot_bptl = c_fp8_bptl + r_bptl
            results.append(
                FidelityResult(
                    seq_len=seq_len,
                    kv_format=fmt_name,
                    fp8_impl="fp8_kv",
                    per_token=per_token,
                    kr_fp16=kr_flag,
                    bytes_per_tok_layer=tot_bptl,
                    baseline_fp16_bytes_per_tok_layer=mha_fp16_bptl,
                    ratio_vs_baseline_fp16=mha_fp16_bptl / tot_bptl,
                    baseline_label=f"MHA-{n_heads}-FP16",
                    output_cosine_sim=fp8_res["output_cosine_sim"],
                    max_logit_err=fp8_res["max_logit_err"],
                    logit_rmse=fp8_res["logit_rmse"],
                    rel_l2_err=fp8_res["rel_l2_err"],
                    rope_max_logit_err=0.0 if kr_flag else float("nan"),
                )
            )

    _ = mla_fp16_bptl
    return results


def _format_quality_map(
    formats: Sequence[StackedKVFormat],
    *,
    seq_len: int = 512,
    per_token: bool = True,
    seed: int = 42,
) -> dict[StackedKVFormat, float]:
    """Compute CPU cosine similarity per format against its FP16 reference."""
    qmap: dict[StackedKVFormat, float] = {}
    need_mla = any(f in ("mla_fp8", "mla_fp8_kr16") for f in formats)
    mla_fid = (
        evaluate_mla_fp8_fidelity(seq_lengths=(seq_len,), per_token=per_token, seed=seed)
        if need_mla
        else []
    )
    need_gqa_fp8 = "gqa_fp8" in formats
    gqa_cos = (
        evaluate_attention_quant_error(
            seq_len=seq_len,
            scale_mode="per_token_head" if per_token else "per_tensor",
            seed=seed,
        )["gqa_fp8_e4m3"]["output_cosine_sim"]
        if need_gqa_fp8
        else 1.0
    )
    for fmt in formats:
        if fmt in ("gqa_fp16", "mla_fp16"):
            qmap[fmt] = 1.0
        elif fmt == "gqa_fp8":
            qmap[fmt] = gqa_cos
        else:
            matches = [r for r in mla_fid if r.fp8_impl == "fp8_kv" and r.kv_format == fmt]
            qmap[fmt] = matches[0].output_cosine_sim
    return qmap


def optimize_paged_mla_pd(
    requests: Sequence[Request],
    *,
    page_sizes: Sequence[int] = DEFAULT_PAGE_SIZES,
    formats: Sequence[StackedKVFormat] = DEFAULT_FORMATS,
    pipeline_modes: Sequence[TransferMode] = ("blocking", "pipelined"),
    transport_key: str = "ib_400g",
    model_key: str = "deepseek_v4_1_flash_763b_a16b",
    hw_key: str = "gb200_nvl72_gpu",
    prefill_gpus: int = 8,
    tp_efficiency: float = 0.85,
    pool_mb_per_worker: float = 2000.0,
    num_prefill_workers: int = 2,
    num_decode_workers: int = 2,
    transfer_scope: TransferScope = "uncached_only",
    coalesce_pages_per_doorbell: int = 1,
    layer_coalesce_factor: int = 1,
    wire_compression_ratio: float = 1.0,
    compute_precision: ComputePrecisionMode = "fp8",
    quality_threshold: float = 0.995,
    weights: ObjectiveWeights = ObjectiveWeights(),
    fidelity_seq_len: int = 512,
    include_baselines: bool = True,
) -> OptimizationReport:
    """Jointly optimize ``(page_size P, kv_format, pipeline_mode)`` under quality constraint."""
    quality_map = _format_quality_map(formats, seq_len=fidelity_seq_len, per_token=True)
    candidates: list[OptimizationCandidate] = []
    skipped_oom: list[tuple[int, StackedKVFormat, TransferMode]] = []

    for fmt in formats:
        cos_sim = quality_map[fmt]
        feasible = cos_sim >= quality_threshold
        for p in page_sizes:
            for mode in pipeline_modes:
                cfg = StackedServingConfig(
                    model_key=model_key,
                    hw_key=hw_key,
                    prefill_gpus=prefill_gpus,
                    tp_efficiency=tp_efficiency,
                    transport_key=transport_key,
                    kv_format=fmt,
                    block_size=p,
                    pipeline_mode=mode,
                    pool_mb_per_worker=pool_mb_per_worker,
                    num_prefill_workers=num_prefill_workers,
                    num_decode_workers=num_decode_workers,
                    transfer_scope=transfer_scope,
                    coalesce_pages_per_doorbell=coalesce_pages_per_doorbell,
                    layer_coalesce_factor=layer_coalesce_factor,
                    wire_compression_ratio=wire_compression_ratio,
                    compute_precision=compute_precision,
                )
                try:
                    res = simulate_stacked_paged_pd(requests, cfg)
                except MemoryError:
                    skipped_oom.append((p, fmt, mode))
                    continue
                obj_j = (
                    weights.w_ttft_p99 * res.ttft_p99_ms
                    + weights.w_hbm_cost * res.est_hbm_cost_share_per_req_usd_hr
                )
                candidates.append(
                    OptimizationCandidate(
                        config=cfg,
                        result=res,
                        objective_j=obj_j,
                        quality_cos_sim=cos_sim,
                        feasible=feasible,
                    )
                )

    feasible_cands = [c for c in candidates if c.feasible]
    if not feasible_cands:
        if not candidates:
            raise MemoryError(
                f"All candidate configurations exhausted pool_mb_per_worker={pool_mb_per_worker}"
            )
        raise ValueError(
            f"No candidate meets quality_threshold={quality_threshold}; "
            f"best cos_sim={max(c.quality_cos_sim for c in candidates):.6f}"
        )
    best = min(
        feasible_cands,
        key=lambda c: (c.objective_j, c.result.ttft_p99_ms, c.result.bytes_per_token, c.config.block_size),
    )

    unpaged_base: StackedServingResult | None = None
    mla_p64_base: StackedServingResult | None = None
    if include_baselines:
        unpaged_base = simulate_unpaged_baseline(
            requests,
            model_key=model_key,
            hw_key=hw_key,
            prefill_gpus=prefill_gpus,
            tp_efficiency=tp_efficiency,
            transport_key=transport_key,
            pool_mb_per_worker=pool_mb_per_worker,
            num_prefill_workers=num_prefill_workers,
            num_decode_workers=num_decode_workers,
            compute_precision=compute_precision,
        )
        try:
            mla_p64_base = simulate_stacked_paged_pd(
                requests,
                StackedServingConfig(
                    model_key=model_key,
                    hw_key=hw_key,
                    prefill_gpus=prefill_gpus,
                    tp_efficiency=tp_efficiency,
                    transport_key=transport_key,
                    kv_format="mla_fp16",
                    block_size=64,
                    pipeline_mode="blocking",
                    pool_mb_per_worker=pool_mb_per_worker,
                    num_prefill_workers=num_prefill_workers,
                    num_decode_workers=num_decode_workers,
                    transfer_scope=transfer_scope,
                    coalesce_pages_per_doorbell=coalesce_pages_per_doorbell,
                    layer_coalesce_factor=layer_coalesce_factor,
                    wire_compression_ratio=wire_compression_ratio,
                    compute_precision=compute_precision,
                ),
            )
        except MemoryError:
            mla_p64_base = None

    return OptimizationReport(
        best=best,
        candidates=tuple(candidates),
        quality_threshold=quality_threshold,
        weights=weights,
        baseline_gqa_fp16_unpaged_serial=unpaged_base,
        baseline_mla_fp16_p64_serial=mla_p64_base,
        skipped_oom=tuple(skipped_oom),
    )


def build_mixed_workload(
    num_requests: int = 128,
    num_sessions: int = 16,
    seed: int = 0,
) -> list[Request]:
    """Compose short-RAG bursty traffic (``traces``) and long multi-turn agent turns (``pd_scheduler``)."""
    n_agent = num_requests // 2
    n_rag = num_requests - n_agent
    agent_reqs = generate_agent_workload(
        num_requests=n_agent,
        num_sessions=max(1, num_sessions // 2),
        arrival_rate_rps=16.0,
        base_prompt_tokens=1510,
        turn_growth_tokens=173,
        output_tokens=64,
        seed=seed,
    )
    bursty = generate_bursty_trace(
        num_requests=n_rag,
        num_tenants=max(1, num_sessions // 2),
        num_shared_prefixes=4,
        shared_prefix_prob=0.80,
        mean_arrival_rate_rps=16.0,
        prompt_log_mean=math.log(512.0),
        prompt_log_sigma=0.35,
        min_prompt_tokens=192,
        max_prompt_tokens=1024,
        include_expert_ids=False,
        seed=seed + 1,
    )
    combined: list[Request] = list(agent_reqs)
    next_id = len(combined)
    for rec in bursty:
        plen = rec.prompt_tokens
        shared_len = min(plen, 325)
        suf_len = plen - shared_len
        prefix = _gen_tokens(_stable_seed("rag_pfx", rec.prefix_hash, seed), shared_len, vocab_offset=2_000_000)
        suffix = _gen_tokens(_stable_seed("rag_suf", rec.session_id, next_id, seed), suf_len, vocab_offset=500_000)
        combined.append(
            Request(
                req_id=next_id,
                arrival_ms=rec.timestamp_ms,
                prompt_tokens=plen,
                output_tokens=rec.output_tokens,
                shared_prefix_id=rec.prefix_hash,
                token_ids=tuple(prefix + suffix),
            )
        )
        next_id += 1
    combined.sort(key=lambda r: (r.arrival_ms, r.req_id))
    return combined


def build_short_hbm_tight_workload(num_requests: int = 128, num_sessions: int = 16, seed: int = 7) -> list[Request]:
    """Short non-aligned RAG workload (290-550 tok) emphasizing page fragmentation and pool pressure."""
    bursty = generate_bursty_trace(
        num_requests=num_requests,
        num_tenants=num_sessions,
        num_shared_prefixes=8,
        shared_prefix_prob=0.85,
        mean_arrival_rate_rps=40.0,
        prompt_log_mean=math.log(410.0),
        prompt_log_sigma=0.22,
        min_prompt_tokens=280,
        max_prompt_tokens=600,
        include_expert_ids=False,
        seed=seed,
    )
    requests: list[Request] = []
    for rid, rec in enumerate(bursty):
        plen = rec.prompt_tokens
        shared_len = min(plen, 275)  # Intentionally non-aligned to 16/32/64/128.
        suf_len = plen - shared_len
        pfx = _gen_tokens(_stable_seed("short_pfx", rec.prefix_hash, seed), shared_len, vocab_offset=3_000_000)
        suf = _gen_tokens(_stable_seed("short_suf", rec.session_id, rid, seed), suf_len, vocab_offset=4_000_000)
        requests.append(
            Request(
                req_id=rid,
                arrival_ms=rec.timestamp_ms,
                prompt_tokens=plen,
                output_tokens=min(64, rec.output_tokens),
                shared_prefix_id=rec.prefix_hash,
                token_ids=tuple(pfx + suf),
            )
        )
    requests.sort(key=lambda r: (r.arrival_ms, r.req_id))
    return requests


def build_long_doorbell_workload(num_requests: int = 32, num_sessions: int = 4, seed: int = 11) -> list[Request]:
    """Long-context agent workload (8K-12K tok) where per-page RDMA doorbells dominate TTFT."""
    return generate_agent_workload(
        num_requests=num_requests,
        num_sessions=num_sessions,
        arrival_rate_rps=8.0,
        base_prompt_tokens=8192,
        turn_growth_tokens=512,
        output_tokens=64,
        seed=seed,
    )


def _fmt_ctx(seq_len: int) -> str:
    return f"{seq_len // 1024}K" if seq_len % 1024 == 0 else str(seq_len)


def run_benchmark() -> str:
    """Run stacked MLA + FP8 + paged radix P/D simulations and return Markdown (``### `` headings)."""
    torch.set_num_threads(1)
    t0 = time.perf_counter()

    model_key = "deepseek_v4_1_flash_763b_a16b"
    hw_key = "gb200_nvl72_gpu"

    # 1. Analytical byte-per-token table & 32K KV-transfer comparison (matching Idea 2 geometry).
    format_rows: list[str] = []
    for fmt in DEFAULT_FORMATS:
        layout, info = build_stacked_page_layout(model_key, block_size=64, kv_format=fmt)
        kb32_mb = (layout.bytes_per_token * 32768) / 1e6
        eff_ib = TRANSPORT_PRESETS["ib_400g"].effective_bw_gbs
        eff_roce = TRANSPORT_PRESETS["rocev2_100g"].effective_bw_gbs
        ib_wire_ms = (kb32_mb / 1e3) / eff_ib * 1000.0 + TRANSPORT_PRESETS["ib_400g"].handshake_us / 1000.0
        roce_wire_ms = (kb32_mb / 1e3) / eff_roce * 1000.0 + TRANSPORT_PRESETS["rocev2_100g"].handshake_us / 1000.0
        format_rows.append(
            f"| `{STACKED_KV_FORMATS[fmt].label}` | {layout.bytes_per_token:,} | {info['scale_bpt']:.1f} "
            f"| {info['kr_fp16_bpt']:.1f} | {info['reduction_vs_gqa_fp16']:.2f}x | {kb32_mb:,.1f} "
            f"| {ib_wire_ms:.2f} | {roce_wire_ms:.2f} |"
        )

    # 2. Mixed workload sweep across fabrics and serialized vs layer-pipelined mode.
    mixed_reqs = build_mixed_workload(num_requests=128, num_sessions=16, seed=0)
    fabric_rows: list[str] = []
    for tr_key in DEFAULT_TRANSPORTS:
        for fmt in ("gqa_fp16", "gqa_fp8", "mla_fp16", "mla_fp8", "mla_fp8_kr16"):
            blk = simulate_stacked_paged_pd(
                mixed_reqs,
                StackedServingConfig(
                    model_key=model_key,
                    hw_key=hw_key,
                    prefill_gpus=8,
                    transport_key=tr_key,
                    kv_format=fmt,
                    block_size=64,
                    pipeline_mode="blocking",
                    pool_mb_per_worker=1500.0,
                    coalesce_pages_per_doorbell=1,
                ),
            )
            pip = simulate_stacked_paged_pd(
                mixed_reqs,
                StackedServingConfig(
                    model_key=model_key,
                    hw_key=hw_key,
                    prefill_gpus=8,
                    transport_key=tr_key,
                    kv_format=fmt,
                    block_size=64,
                    pipeline_mode="pipelined",
                    pool_mb_per_worker=1500.0,
                    coalesce_pages_per_doorbell=1,
                ),
            )
            gain = blk.ttft_p50_ms / pip.ttft_p50_ms if pip.ttft_p50_ms > 0 else 1.0
            fabric_rows.append(
                f"| `{tr_key}` | `{STACKED_KV_FORMATS[fmt].label}` | {pip.bytes_per_token:,} "
                f"| {pip.mean_doorbells_per_req:.0f} | {pip.page_aligned_prefix_hit_rate * 100:.1f}% "
                f"| {blk.total_evictions} | {blk.mean_exposed_transfer_ms:.2f} | {pip.mean_exposed_transfer_ms:.2f} "
                f"| {pip.overlap_efficiency_pct:.1f}% | {blk.ttft_p50_ms:.2f} / {pip.ttft_p50_ms:.2f} "
                f"| {gain:.2f}x | ${pip.est_blended_usd_per_1m:.4f} |"
            )

    # 3. Joint (P, fmt, pipe) optimizer regime shift: short HBM-tight vs long doorbell-bound.
    short_reqs = build_short_hbm_tight_workload(num_requests=128, num_sessions=16, seed=7)
    short_opt = optimize_paged_mla_pd(
        short_reqs,
        page_sizes=DEFAULT_PAGE_SIZES,
        formats=("gqa_fp16", "mla_fp16", "mla_fp8", "mla_fp8_kr16"),
        pipeline_modes=("blocking", "pipelined"),
        transport_key="ib_400g",
        pool_mb_per_worker=30.0,
        coalesce_pages_per_doorbell=16,
        weights=ObjectiveWeights(w_ttft_p99=1.0, w_hbm_cost=1000.0),
        include_baselines=False,
    )
    long_reqs = build_long_doorbell_workload(num_requests=32, num_sessions=4, seed=11)
    long_opt = optimize_paged_mla_pd(
        long_reqs,
        page_sizes=DEFAULT_PAGE_SIZES,
        formats=("gqa_fp16", "mla_fp16", "mla_fp8", "mla_fp8_kr16"),
        pipeline_modes=("blocking", "pipelined"),
        transport_key="ib_400g",
        pool_mb_per_worker=2000.0,
        coalesce_pages_per_doorbell=1,
        weights=ObjectiveWeights(w_ttft_p99=1.0, w_hbm_cost=1000.0),
        include_baselines=False,
    )

    page_rows: list[str] = []
    for label, report in (
        ("Short RAG (30 MB/P, coal=16)", short_opt),
        ("Long Agent (2000 MB/P, coal=1)", long_opt),
    ):
        best_fmt = report.best.config.kv_format
        for p in DEFAULT_PAGE_SIZES:
            c = next(
                x
                for x in report.candidates
                if x.config.kv_format == best_fmt and x.config.block_size == p and x.config.pipeline_mode == "pipelined"
            )
            r = c.result
            mark = " **" if (p == report.best.config.block_size and best_fmt == report.best.config.kv_format) else ""
            page_rows.append(
                f"| {label} | `{STACKED_KV_FORMATS[best_fmt].label}` | {p}{mark} | {r.frag_waste_pct:.2f}% "
                f"| {r.token_exact_prefix_hit_rate * 100:.1f}% / {r.page_aligned_prefix_hit_rate * 100:.1f}% "
                f"| {r.total_evictions} | {r.mean_doorbells_per_req:,.0f} | {r.ttft_p50_ms:.2f} / {r.ttft_p99_ms:.2f} "
                f"| {c.objective_j:.2f} | {r.leaked_blocks_post_drain} |"
            )

    # 4. Baseline comparison on mixed workload (reuses paged_kv.simulate_paged_disagg_serving cross-check).
    base_unpaged = simulate_unpaged_baseline(mixed_reqs, model_key=model_key, hw_key=hw_key, transport_key="ib_400g", pool_mb_per_worker=1500.0)
    base_mla_p64 = simulate_stacked_paged_pd(
        mixed_reqs,
        StackedServingConfig(
            model_key=model_key, hw_key=hw_key, prefill_gpus=8, transport_key="ib_400g",
            kv_format="mla_fp16", block_size=64, pipeline_mode="blocking", pool_mb_per_worker=1500.0,
        ),
    )
    opt_mixed = optimize_paged_mla_pd(
        mixed_reqs,
        page_sizes=DEFAULT_PAGE_SIZES,
        formats=("gqa_fp16", "mla_fp16", "mla_fp8", "mla_fp8_kr16"),
        pipeline_modes=("blocking", "pipelined"),
        transport_key="ib_400g",
        pool_mb_per_worker=1500.0,
        coalesce_pages_per_doorbell=1,
        include_baselines=False,
    )
    # Also run paged_kv baseline cross-check on NVLink for reference.
    ref_layout = KVPageLayout.from_model_preset(model_key, block_size=64, precision="bf16", mode="mla")
    paged_kv_ref = simulate_paged_disagg_serving(
        mixed_reqs, ref_layout, pool_mb_per_worker=1500.0, hw_key=hw_key, prefill_tokens_per_ms=32.0
    )

    # 5. CPU-measured MLA + FP8 tensor fidelity (k_r FP8 vs k_r FP16).
    fid_rows = evaluate_mla_fp8_fidelity(seq_lengths=(128, 512, 1024), per_token=True, seed=42)
    fidelity_md: list[str] = []
    for fr in fid_rows:
        rope_cell = f"{fr.rope_max_logit_err:.4f}" if not math.isnan(fr.rope_max_logit_err) else "-"
        fidelity_md.append(
            f"| {_fmt_ctx(fr.seq_len)} | `{fr.fp8_impl}` | `{fr.kv_format}` | {fr.bytes_per_tok_layer:.2f} "
            f"| {fr.ratio_vs_baseline_fp16:.2f}x | {fr.output_cosine_sim:.6f} | {fr.max_logit_err:.4f} "
            f"| {rope_cell} | {fr.rel_l2_err:.4f} |"
        )

    elapsed = time.perf_counter() - t0

    lines = [
        "### Stacked MLA + FP8 + Paged Radix P/D Optimizer (Analytical Simulation, Not Hardware Measurement)",
        "",
        f"> Environment: `{platform.machine()}`, `Python {platform.python_version()}`, `PyTorch {torch.__version__}`, "
        f"CPU-only (`torch.set_num_threads(1)`), runtime `{elapsed:.2f}s`.",
        "> **Disclaimer:** All throughput, latency, transfer, fragmentation, doorbell, and `$/1M` cost figures are "
        "**analytical simulation, not hardware measurement**, reusing `paged_kv`, `kv_transfer`, `cost_model`, `hw_sim`, "
        "`pd_scheduler`, and `traces`. Only Section 5 reports CPU-measured tensor error metrics on synthetic sequences.",
        "",
        "### 1. Stacked KV Format Footprint & 32K Analytical Wire Time (`deepseek_v4_1_flash_763b_a16b`, `61L`)",
        "",
        "| Format | B/tok (Total) | Scale B/tok | `k_r` FP16 B/tok | Reduction vs `GQA-FP16` | 32K KV (MB) | `ib_400g` Wire* (ms) | `rocev2_100g` Wire* (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        *format_rows,
        "",
        "*\\*Wire time uses effective link BW (`43.69 GB/s` IB-400G, `10.12 GB/s` RoCEv2-100G) + handshake; excludes per-page doorbells (modeled in Sections 2-4).*",
        "",
        "### 2. Fabric x Format x Pipelining Sweep (Mixed 128-req Workload, `P=64`, `1500 MB/P`, `8x GB200` proxy, `coal=1`)",
        "",
        "| Fabric | Format | B/tok | Doorbells/req | Page Hit % | Evictions | Block Exp (ms) | Pipe Exp (ms) | Hidden % | TTFT p50 (Blk / Pipe ms) | Pipe Gain | Est $/1M* |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|",
        *fabric_rows,
        "",
        "### 3. Page-Size Trade-Off & Joint `(P*, fmt*, pipe*)` Regime Shift (`ib_400g`, `8x GB200` proxy)",
        "",
        f"Short RAG optimal: **`P*={short_opt.best.config.block_size}`**, **`{short_opt.best.config.kv_format}`**, "
        f"**`{short_opt.best.config.pipeline_mode}`** (`J={short_opt.best.objective_j:.2f}`, "
        f"`TTFT p99={short_opt.best.result.ttft_p99_ms:.2f} ms`, `cos_sim={short_opt.best.quality_cos_sim:.6f}`, "
        f"`skipped_oom={len(short_opt.skipped_oom)}` `GQA-FP16` configs). "
        f"Long Agent optimal: **`P*={long_opt.best.config.block_size}`**, **`{long_opt.best.config.kv_format}`**, "
        f"**`{long_opt.best.config.pipeline_mode}`** (`J={long_opt.best.objective_j:.2f}`, "
        f"`TTFT p99={long_opt.best.result.ttft_p99_ms:.2f} ms`, `cos_sim={long_opt.best.quality_cos_sim:.6f}`, "
        f"`skipped_oom={len(long_opt.skipped_oom)}`).",
        "",
        "| Regime | Format | Page `P` | Frag % | Exact / Page Hit % | Evictions | Doorbells/req | TTFT p50 / p99 (ms) | Obj `J` | Leaked Blks |",
        "|---|---|---:|---:|---|---:|---:|---|---:|---:|",
        *page_rows,
        "",
        "### 4. Mixed Workload Baselines vs. Optimal Stacked Configuration (`ib_400g`, `1500 MB/P`, `8x GB200` proxy)",
        "",
        "| Policy | Page `P` | Mode | B/tok | Reduction | Evictions | Page Hit % | Doorbells/req | TTFT p50 (ms) | TTFT p99 (ms) | KV Slots/Node | Est $/1M* |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| Unpaged `GQA-FP16` | 1 | `blocking` | {base_unpaged.bytes_per_token:,} | {base_unpaged.kv_reduction_vs_gqa_fp16:.2f}x "
        f"| {base_unpaged.total_evictions} | {base_unpaged.page_aligned_prefix_hit_rate * 100:.1f}% | {base_unpaged.mean_doorbells_per_req:.0f} "
        f"| {base_unpaged.ttft_p50_ms:.2f} | {base_unpaged.ttft_p99_ms:.2f} | {base_unpaged.kv_slots_per_node:,} | ${base_unpaged.est_blended_usd_per_1m:.4f} |",
        f"| Paged `MLA-FP16` | 64 | `blocking` | {base_mla_p64.bytes_per_token:,} | {base_mla_p64.kv_reduction_vs_gqa_fp16:.2f}x "
        f"| {base_mla_p64.total_evictions} | {base_mla_p64.page_aligned_prefix_hit_rate * 100:.1f}% | {base_mla_p64.mean_doorbells_per_req:.0f} "
        f"| {base_mla_p64.ttft_p50_ms:.2f} | {base_mla_p64.ttft_p99_ms:.2f} | {base_mla_p64.kv_slots_per_node:,} | ${base_mla_p64.est_blended_usd_per_1m:.4f} |",
        f"| Optimal `{STACKED_KV_FORMATS[opt_mixed.best.config.kv_format].label}` | {opt_mixed.best.config.block_size} "
        f"| `{opt_mixed.best.config.pipeline_mode}` | {opt_mixed.best.result.bytes_per_token:,} "
        f"| {opt_mixed.best.result.kv_reduction_vs_gqa_fp16:.2f}x | {opt_mixed.best.result.total_evictions} "
        f"| {opt_mixed.best.result.page_aligned_prefix_hit_rate * 100:.1f}% | {opt_mixed.best.result.mean_doorbells_per_req:.0f} "
        f"| {opt_mixed.best.result.ttft_p50_ms:.2f} | {opt_mixed.best.result.ttft_p99_ms:.2f} "
        f"| {opt_mixed.best.result.kv_slots_per_node:,} | ${opt_mixed.best.result.est_blended_usd_per_1m:.4f} |",
        "",
        f"*(Reference `paged_kv.simulate_paged_disagg_serving` cross-check on NVLink `MLA-FP16` `P=64`: "
        f"`prefix_hit={paged_kv_ref.prefix_hit_rate * 100:.1f}%`, `frag={paged_kv_ref.frag_waste_pct:.2f}%`, "
        f"`evictions={paged_kv_ref.total_evictions}`.)*",
        "",
        "### 5. CPU-Measured MLA + FP8 E4M3 Fidelity & `k_r` FP16 Protection Ablation (`per_token=True`)",
        "",
        "Synthetic sequence with 4 sinks (8x) and sparse outliers (1% tokens, 15% channels, 30x std) on default `MLAAttention` (`d_model=128, H=8, d_c=32, d_nope=16, d_rope=8, d_v=16`, exact `8.0x` MLA ratio vs `MHA-8-FP16`).",
        "",
        "| Seq Len | FP8 Impl | Format | B/tok/L | Ratio vs `MHA-8-FP16` | Cos Sim | Max \\|dLogit\\| | RoPE Max \\|dLogit\\| | Rel L2 |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|",
        *fidelity_md,
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    print(run_benchmark())
