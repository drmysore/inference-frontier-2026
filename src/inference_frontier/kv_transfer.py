"""Analytical disaggregated KV-cache transfer & pipelining model.

Models Mooncake / NIXL / LMCache-style prefill-to-decode KV-cache migration
across heterogeneous interconnects, comparing blocking end-of-prefill transfer
against layer-wise asynchronous pipelining overlapped with prefill compute.

DISCLAIMER:
    Every number produced by this module is an **analytical simulation, not
    hardware measurement**, derived from approximate published interconnect
    specifications, ``hw_sim.py`` roofline estimates, and first-order
    protocol/chunking/pipeline equations.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal, Sequence

import torch

from inference_frontier.hw_sim import (
    HARDWARE_PRESETS,
    MEMORY_EFFICIENCY,
    MODEL_PRESETS,
    HardwareSpec,
    ModelSpec,
    estimate_roofline,
)

SIMULATION_TAG = "analytical_kv_transfer_simulation"
TransferMode = Literal["blocking", "pipelined"]

DEFAULT_CONTEXT_LENGTHS: tuple[int, ...] = (4096, 16384, 65536, 131072)
DEFAULT_SWEEP_TRANSPORTS: tuple[str, ...] = (
    "nvlink",
    "ib_400g",
    "rocev2_100g",
    "tcp_25g",
    "pcie_gen5_x16",
    "host_ddr5_staging",
)


@dataclass(frozen=True)
class TransportSpec:
    """Analytical parameters for one unidirectional KV-transfer fabric.

    All bandwidths use decimal GB/s (1e9 bytes/s) to match ``hw_sim.py``.
    ``per_chunk_overhead_us`` is charged once per chunk on each primary hop.
    """

    key: str
    label: str
    raw_bw_gbs: float
    link_utilization: float
    header_overhead_frac: float
    handshake_us: float
    per_chunk_overhead_us: float
    max_chunk_mb: float
    staging_hops: int = 1
    staging_bw_gbs: float | None = None
    bounce_chunk_overhead_us: float = 0.0
    notes: str = ""

    def __post_init__(self) -> None:
        if self.raw_bw_gbs <= 0:
            raise ValueError(f"raw_bw_gbs must be > 0, got {self.raw_bw_gbs}")
        if not (0.0 < self.link_utilization <= 1.0):
            raise ValueError(f"link_utilization must be in (0, 1], got {self.link_utilization}")
        if self.header_overhead_frac < 0:
            raise ValueError(f"header_overhead_frac must be >= 0, got {self.header_overhead_frac}")
        if self.handshake_us < 0:
            raise ValueError(f"handshake_us must be >= 0, got {self.handshake_us}")
        if self.per_chunk_overhead_us < 0:
            raise ValueError(
                f"per_chunk_overhead_us must be >= 0, got {self.per_chunk_overhead_us}"
            )
        if self.max_chunk_mb <= 0:
            raise ValueError(f"max_chunk_mb must be > 0, got {self.max_chunk_mb}")
        if self.staging_hops < 1:
            raise ValueError(f"staging_hops must be >= 1, got {self.staging_hops}")
        if self.staging_bw_gbs is not None and self.staging_bw_gbs <= 0:
            raise ValueError(f"staging_bw_gbs must be > 0, got {self.staging_bw_gbs}")
        if self.bounce_chunk_overhead_us < 0:
            raise ValueError(
                f"bounce_chunk_overhead_us must be >= 0, got {self.bounce_chunk_overhead_us}"
            )

    @property
    def effective_bw_gbs(self) -> float:
        """Sustained payload bandwidth after utilization and header framing."""
        return self.raw_bw_gbs * self.link_utilization / (1.0 + self.header_overhead_frac)

    @property
    def stages(self) -> tuple[tuple[float, float], ...]:
        """Ordered pipeline hops as ``(effective_bw_gbs, per_chunk_overhead_us)``."""
        primary = (self.effective_bw_gbs, self.per_chunk_overhead_us)
        if self.staging_bw_gbs is not None:
            bounce = (self.staging_bw_gbs, self.bounce_chunk_overhead_us)
            return (bounce, primary, bounce)
        return (primary,) * self.staging_hops


@dataclass(frozen=True)
class KVFormatSpec:
    """KV-cache element precision, MLA latent ratio, and serialization cost."""

    key: str
    label: str
    bytes_per_elem: float
    mla_ratio: float
    scale_overhead_frac: float = 0.0
    wire_cast_bytes_per_elem: float = 0.0
    requires_mla_arch: bool = False
    notes: str = ""

    def __post_init__(self) -> None:
        if self.bytes_per_elem <= 0:
            raise ValueError(f"bytes_per_elem must be > 0, got {self.bytes_per_elem}")
        if self.mla_ratio <= 0:
            raise ValueError(f"mla_ratio must be > 0, got {self.mla_ratio}")
        if self.scale_overhead_frac < 0:
            raise ValueError(f"scale_overhead_frac must be >= 0, got {self.scale_overhead_frac}")
        if self.wire_cast_bytes_per_elem < 0:
            raise ValueError(
                f"wire_cast_bytes_per_elem must be >= 0, got {self.wire_cast_bytes_per_elem}"
            )


@dataclass(frozen=True)
class LayerTransferSlot:
    """Per-layer pipeline timestamps (ms) from prefill completion to decode arrival."""

    layer_idx: int
    compute_done_ms: float
    tx_ready_ms: float
    tx_start_ms: float
    tx_end_ms: float
    rx_done_ms: float
    layer_transfer_ms: float
    behind_compute_ms: float


@dataclass(frozen=True)
class KVTransferResult:
    """Analytical simulation output for one KV-transfer configuration (NOT measured)."""

    model: str
    hardware: str
    prefill_gpus: int
    transport: str
    kv_format: str
    mode: TransferMode
    seq_len: int
    batch_size: int
    n_layers: int
    mla_ratio_used: float
    chunk_size_mb: float
    chunks_per_layer: int
    total_chunks: int
    quantize_on_wire: bool
    payload_raw_mb: float
    payload_mb: float
    payload_mib: float
    wire_mb: float
    effective_bw_gbs: float
    prefill_compute_ms: float
    handshake_ms: float
    serialize_ms: float
    dequant_ms: float
    chunk_overhead_ms: float
    wire_transfer_ms: float
    transfer_ms: float
    exposed_transfer_ms: float
    overlapped_ms: float
    ttft_ms: float
    pct_of_ttft: float
    offload_tier: str
    schedule: tuple[LayerTransferSlot, ...]
    simulation_tag: str = SIMULATION_TAG


# Approximate published per-link/per-GPU specifications for analytical simulation.
TRANSPORT_PRESETS: dict[str, TransportSpec] = {
    "nvlink": TransportSpec(
        key="nvlink",
        label="NVLink 5 (intra-node)",
        raw_bw_gbs=HARDWARE_PRESETS["gb200_nvl72_gpu"].interconnect_gbs,
        link_utilization=0.88,
        header_overhead_frac=0.01,
        handshake_us=10.0,
        per_chunk_overhead_us=4.0,
        max_chunk_mb=64.0,
        staging_hops=1,
        notes="Matches gb200_nvl72_gpu unidirectional interconnect (900 GB/s raw).",
    ),
    "ib_400g": TransportSpec(
        key="ib_400g",
        label="InfiniBand RDMA 400Gb/s",
        raw_bw_gbs=50.0,
        link_utilization=0.90,
        header_overhead_frac=0.03,
        handshake_us=60.0,
        per_chunk_overhead_us=12.0,
        max_chunk_mb=64.0,
        staging_hops=1,
        notes="Single-rail NDR 400 Gb/s GPUDirect RDMA (analytical middle ground across UCX/UCCL/Mooncake).",
    ),
    "rocev2_100g": TransportSpec(
        key="rocev2_100g",
        label="RoCEv2 RDMA 100Gb/s",
        raw_bw_gbs=12.5,
        link_utilization=0.85,
        header_overhead_frac=0.05,
        handshake_us=120.0,
        per_chunk_overhead_us=20.0,
        max_chunk_mb=32.0,
        staging_hops=1,
        notes="Single-rail 100 Gb/s GPUDirect RDMA over lossless Ethernet (PFC/ECN headroom).",
    ),
    "tcp_25g": TransportSpec(
        key="tcp_25g",
        label="TCP/IP 25Gb/s (socket)",
        raw_bw_gbs=3.125,
        link_utilization=0.78,
        header_overhead_frac=0.06,
        handshake_us=350.0,
        per_chunk_overhead_us=45.0,
        max_chunk_mb=8.0,
        staging_hops=1,
        staging_bw_gbs=50.46,
        bounce_chunk_overhead_us=4.0,
        notes="Kernel TCP socket with host D2H/H2D bounce hops (~50.5 GB/s PCIe Gen5 x16).",
    ),
    "pcie_gen5_x16": TransportSpec(
        key="pcie_gen5_x16",
        label="PCIe Gen5 x16 (P2P)",
        raw_bw_gbs=64.0,
        link_utilization=0.82,
        header_overhead_frac=0.04,
        handshake_us=25.0,
        per_chunk_overhead_us=8.0,
        max_chunk_mb=64.0,
        staging_hops=1,
        notes="Direct peer-to-peer DMA; header_overhead_frac covers 128b/130b + TLP framing.",
    ),
    "host_ddr5_staging": TransportSpec(
        key="host_ddr5_staging",
        label="Host DDR5 staging",
        raw_bw_gbs=64.0,
        link_utilization=0.70,
        header_overhead_frac=0.04,
        handshake_us=180.0,
        per_chunk_overhead_us=18.0,
        max_chunk_mb=32.0,
        staging_hops=2,
        notes="2-hop store-and-forward D2H -> pinned DDR5 -> H2D via PCIe Gen5 x16 bottleneck.",
    ),
}


KV_FORMAT_PRESETS: dict[str, KVFormatSpec] = {
    "fp16": KVFormatSpec(
        key="fp16",
        label="FP16",
        bytes_per_elem=2.0,
        mla_ratio=1.0,
        scale_overhead_frac=0.0,
        wire_cast_bytes_per_elem=0.0,
        requires_mla_arch=False,
        notes="Standard 16-bit K/V cache; matches hw_sim.py bf16 KV byte width.",
    ),
    "fp8": KVFormatSpec(
        key="fp8",
        label="FP8 (block-128 scale)",
        bytes_per_elem=1.0,
        mla_ratio=1.0,
        scale_overhead_frac=2.0 / 128.0,
        wire_cast_bytes_per_elem=3.0,
        requires_mla_arch=False,
        notes="8-bit E4M3 KV + 2-byte scale per 128 elements; wire cast reads 2B + writes 1B.",
    ),
    "mla_fp8": KVFormatSpec(
        key="mla_fp8",
        label="MLA-FP8 (8x latent)",
        bytes_per_elem=1.0,
        mla_ratio=8.0,
        scale_overhead_frac=2.0 / 128.0,
        wire_cast_bytes_per_elem=3.0,
        requires_mla_arch=True,
        notes="Multi-head Latent Attention compressed KV (8x latent reduction) stored in FP8.",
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


def _resolve_transport(transport: TransportSpec | str) -> TransportSpec:
    if isinstance(transport, TransportSpec):
        return transport
    if transport in TRANSPORT_PRESETS:
        return TRANSPORT_PRESETS[transport]
    raise KeyError(
        f"Unknown transport preset {transport!r}. Available: {sorted(TRANSPORT_PRESETS)}"
    )


def _resolve_kv_format(kv_format: KVFormatSpec | str) -> KVFormatSpec:
    if isinstance(kv_format, KVFormatSpec):
        return kv_format
    if kv_format in KV_FORMAT_PRESETS:
        return KV_FORMAT_PRESETS[kv_format]
    raise KeyError(
        f"Unknown KV format preset {kv_format!r}. Available: {sorted(KV_FORMAT_PRESETS)}"
    )


def _scale_hw_for_prefill_gpus(
    hw: HardwareSpec,
    prefill_gpus: int,
    tp_efficiency: float,
) -> HardwareSpec:
    if prefill_gpus == 1:
        return hw
    scale = prefill_gpus * tp_efficiency
    return HardwareSpec(
        key=f"{hw.key}_x{prefill_gpus}",
        label=f"{prefill_gpus}x {hw.label} (TP/EP eff={tp_efficiency:.2f})",
        hbm_capacity_gb=hw.hbm_capacity_gb * prefill_gpus,
        hbm_bw_gbs=hw.hbm_bw_gbs * scale,
        ram_capacity_gb=hw.ram_capacity_gb * prefill_gpus,
        ram_bw_gbs=hw.ram_bw_gbs * scale,
        nvme_bw_gbs=hw.nvme_bw_gbs * prefill_gpus,
        bf16_tflops=hw.bf16_tflops * scale,
        fp8_tflops=(hw.fp8_tflops * scale) if hw.fp8_tflops is not None else None,
        fp4_tflops=(hw.fp4_tflops * scale) if hw.fp4_tflops is not None else None,
        interconnect_gbs=hw.interconnect_gbs,
        interconnect_bi_gbs=hw.interconnect_bi_gbs,
        is_unified_memory=hw.is_unified_memory,
        notes=f"Analytical {prefill_gpus}-GPU node proxy derived from {hw.key}.",
    )


def _run_layer_pipeline(
    n_layers: int,
    layer_compute_ms: float,
    handshake_ms: float,
    layer_serialize_ms: float,
    stage_times_ms: tuple[float, ...],
    layer_dequant_ms: float,
    mode: TransferMode,
) -> tuple[float, tuple[LayerTransferSlot, ...]]:
    """Simulate a multi-hop FIFO layer-wise KV transfer pipeline."""
    total_prefill_ms = n_layers * layer_compute_ms
    n_stages = len(stage_times_ms)
    stage_end = [0.0] * n_stages
    ser_end = 0.0
    deq_end = 0.0
    slots: list[LayerTransferSlot] = []

    for i in range(n_layers):
        compute_done = (i + 1) * layer_compute_ms
        if mode == "blocking":
            ser_ready = total_prefill_ms + handshake_ms
        else:
            ser_ready = max(compute_done, handshake_ms)

        if layer_serialize_ms > 0.0:
            ser_start = max(ser_ready, ser_end)
            ser_end = ser_start + layer_serialize_ms
            tx_ready = ser_end
        else:
            tx_ready = ser_ready

        tx_start = max(tx_ready, stage_end[0])
        t_cur = tx_ready
        for s_idx, s_time in enumerate(stage_times_ms):
            s_start = max(t_cur, stage_end[s_idx])
            s_end = s_start + s_time
            stage_end[s_idx] = s_end
            t_cur = s_end
        tx_end = t_cur

        if layer_dequant_ms > 0.0:
            d_start = max(tx_end, deq_end)
            deq_end = d_start + layer_dequant_ms
            rx_done = deq_end
        else:
            rx_done = tx_end

        slots.append(
            LayerTransferSlot(
                layer_idx=i,
                compute_done_ms=compute_done,
                tx_ready_ms=tx_ready,
                tx_start_ms=tx_start,
                tx_end_ms=tx_end,
                rx_done_ms=rx_done,
                layer_transfer_ms=tx_end - tx_start,
                behind_compute_ms=max(0.0, rx_done - compute_done),
            )
        )

    finish_ms = slots[-1].rx_done_ms
    return finish_ms, tuple(slots)


def simulate_kv_transfer(
    model: ModelSpec | str,
    hw: HardwareSpec | str,
    transport: TransportSpec | str,
    kv_format: KVFormatSpec | str = "fp16",
    seq_len: int = 4096,
    batch_size: int = 1,
    mode: TransferMode = "pipelined",
    chunk_size_mb: float | None = None,
    prefill_gpus: int = 1,
    tp_efficiency: float = 0.85,
    quantize_on_wire: bool = False,
    mla_ratio_override: float | None = None,
) -> KVTransferResult:
    """Estimate disaggregated KV-cache transfer latency and TTFT exposure.

    This is an **analytical simulation, not hardware measurement**.
    Prefill compute time is sourced directly from ``hw_sim.estimate_roofline``
    with ``disagg_pd=True`` and its ideal transfer term subtracted out.

    Args:
        model: ``ModelSpec`` instance or key in ``MODEL_PRESETS``.
        hw: ``HardwareSpec`` instance or key in ``HARDWARE_PRESETS``.
        transport: ``TransportSpec`` instance or key in ``TRANSPORT_PRESETS``.
        kv_format: ``KVFormatSpec`` instance or key in ``KV_FORMAT_PRESETS``.
        seq_len: Prompt sequence length in tokens (>= 1).
        batch_size: Prompt batch size (>= 1).
        mode: ``"blocking"`` (end-of-prefill) or ``"pipelined"`` (layer-wise async).
        chunk_size_mb: Override max transfer chunk size in decimal MB (> 0).
        prefill_gpus: Number of GPUs in the prefill TP/EP replica (>= 1).
        tp_efficiency: Parallel scaling efficiency applied when ``prefill_gpus > 1``.
        quantize_on_wire: If True, charge sender-side cast and receiver-side dequant
            HBM traffic (e.g., FP16 resident -> FP8 wire -> FP16 decode).
        mla_ratio_override: Explicit KV compression divisor (> 0) for ablation runs.
    """
    m = _resolve_model(model)
    h_base = _resolve_hw(hw)
    t = _resolve_transport(transport)
    f = _resolve_kv_format(kv_format)

    if mode not in ("blocking", "pipelined"):
        raise ValueError(f"mode must be 'blocking' or 'pipelined', got {mode!r}")
    if seq_len < 1:
        raise ValueError(f"seq_len must be >= 1, got {seq_len}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if prefill_gpus < 1:
        raise ValueError(f"prefill_gpus must be >= 1, got {prefill_gpus}")
    if not (0.0 < tp_efficiency <= 1.0):
        raise ValueError(f"tp_efficiency must be in (0, 1], got {tp_efficiency}")
    if mla_ratio_override is not None and mla_ratio_override <= 0:
        raise ValueError(f"mla_ratio_override must be > 0, got {mla_ratio_override}")

    chunk_mb = t.max_chunk_mb if chunk_size_mb is None else float(chunk_size_mb)
    if chunk_mb <= 0:
        raise ValueError(f"chunk_size_mb must be > 0, got {chunk_mb}")

    if mla_ratio_override is not None:
        mla_ratio = mla_ratio_override
    elif f.requires_mla_arch and m.default_mla_ratio > 1.0:
        mla_ratio = m.default_mla_ratio
    else:
        mla_ratio = f.mla_ratio

    h = _scale_hw_for_prefill_gpus(h_base, prefill_gpus=prefill_gpus, tp_efficiency=tp_efficiency)
    roofline_prec: Literal["bf16", "fp8"] = "bf16" if f.bytes_per_elem >= 2.0 else "fp8"
    if quantize_on_wire and f.bytes_per_elem < 2.0:
        roofline_prec = "bf16"

    roof = estimate_roofline(
        model=m,
        hw=h,
        precision=roofline_prec,
        batch_size=batch_size,
        seq_len=seq_len,
        mla_ratio=mla_ratio,
        disagg_pd=True,
    )
    prefill_compute_ms = roof.ttft_ms - roof.kv_transfer_ms
    layer_compute_ms = prefill_compute_ms / m.n_layers

    # Exact KV byte formula matches hw_sim.py before optional scale-factor metadata.
    n_kv_elems = 2.0 * m.n_layers * batch_size * seq_len * m.n_kv_heads * m.head_dim / mla_ratio
    raw_bytes = n_kv_elems * f.bytes_per_elem
    payload_bytes = raw_bytes * (1.0 + f.scale_overhead_frac)
    payload_raw_mb = raw_bytes / 1e6
    payload_mb = payload_bytes / 1e6
    payload_mib = payload_bytes / float(1024 ** 2)
    wire_mb = payload_mb * (1.0 + t.header_overhead_frac)

    layer_payload_mb = payload_mb / m.n_layers
    chunks_per_layer = max(1, math.ceil(layer_payload_mb / chunk_mb))
    total_chunks = chunks_per_layer * m.n_layers

    stages = t.stages
    stage_times_ms = tuple(
        ((layer_payload_mb / 1e3) / bw_gbs) * 1000.0 + (chunks_per_layer * ov_us) / 1000.0
        for bw_gbs, ov_us in stages
    )
    chunk_overhead_ms = sum(
        (total_chunks * ov_us) / 1000.0 for _, ov_us in stages
    )
    wire_transfer_ms = ((payload_mb / 1e3) / t.effective_bw_gbs) * 1000.0
    handshake_ms = t.handshake_us / 1000.0

    # Wire-cast / dequant cost uses effective HBM bandwidth of one prefill/decode GPU replica.
    if quantize_on_wire and f.wire_cast_bytes_per_elem > 0.0:
        eff_hbm_gbs = h.hbm_bw_gbs * MEMORY_EFFICIENCY
        cast_bytes = n_kv_elems * f.wire_cast_bytes_per_elem
        serialize_ms = ((cast_bytes / 1e9) / eff_hbm_gbs) * 1000.0
        dequant_ms = serialize_ms
    else:
        serialize_ms = 0.0
        dequant_ms = 0.0

    layer_serialize_ms = serialize_ms / m.n_layers
    layer_dequant_ms = dequant_ms / m.n_layers

    blocking_finish_ms, blocking_schedule = _run_layer_pipeline(
        n_layers=m.n_layers,
        layer_compute_ms=layer_compute_ms,
        handshake_ms=handshake_ms,
        layer_serialize_ms=layer_serialize_ms,
        stage_times_ms=stage_times_ms,
        layer_dequant_ms=layer_dequant_ms,
        mode="blocking",
    )
    transfer_ms = max(0.0, blocking_finish_ms - prefill_compute_ms)

    if mode == "blocking":
        finish_ms = blocking_finish_ms
        schedule = blocking_schedule
    else:
        finish_ms, schedule = _run_layer_pipeline(
            n_layers=m.n_layers,
            layer_compute_ms=layer_compute_ms,
            handshake_ms=handshake_ms,
            layer_serialize_ms=layer_serialize_ms,
            stage_times_ms=stage_times_ms,
            layer_dequant_ms=layer_dequant_ms,
            mode="pipelined",
        )

    exposed_transfer_ms = max(0.0, finish_ms - prefill_compute_ms)
    overlapped_ms = max(0.0, transfer_ms - exposed_transfer_ms)
    ttft_ms = prefill_compute_ms + exposed_transfer_ms
    pct_of_ttft = (100.0 * exposed_transfer_ms / ttft_ms) if ttft_ms > 0.0 else 0.0

    return KVTransferResult(
        model=m.key,
        hardware=h.key,
        prefill_gpus=prefill_gpus,
        transport=t.key,
        kv_format=f.key,
        mode=mode,
        seq_len=seq_len,
        batch_size=batch_size,
        n_layers=m.n_layers,
        mla_ratio_used=mla_ratio,
        chunk_size_mb=chunk_mb,
        chunks_per_layer=chunks_per_layer,
        total_chunks=total_chunks,
        quantize_on_wire=quantize_on_wire,
        payload_raw_mb=payload_raw_mb,
        payload_mb=payload_mb,
        payload_mib=payload_mib,
        wire_mb=wire_mb,
        effective_bw_gbs=t.effective_bw_gbs,
        prefill_compute_ms=prefill_compute_ms,
        handshake_ms=handshake_ms,
        serialize_ms=serialize_ms,
        dequant_ms=dequant_ms,
        chunk_overhead_ms=chunk_overhead_ms,
        wire_transfer_ms=wire_transfer_ms,
        transfer_ms=transfer_ms,
        exposed_transfer_ms=exposed_transfer_ms,
        overlapped_ms=overlapped_ms,
        ttft_ms=ttft_ms,
        pct_of_ttft=pct_of_ttft,
        offload_tier=roof.offload_tier,
        schedule=schedule,
    )


def sweep_kv_transfer(
    model: ModelSpec | str = "llama3_70b",
    hw: HardwareSpec | str = "gb200_nvl72_gpu",
    transports: Sequence[TransportSpec | str] = DEFAULT_SWEEP_TRANSPORTS,
    context_lengths: Sequence[int] = DEFAULT_CONTEXT_LENGTHS,
    kv_format: KVFormatSpec | str = "fp16",
    batch_size: int = 1,
    prefill_gpus: int = 1,
    tp_efficiency: float = 0.85,
    quantize_on_wire: bool = False,
) -> list[KVTransferResult]:
    """Sweep context length, transport fabric, and blocking vs. pipelined mode."""
    results: list[KVTransferResult] = []
    for seq_len in context_lengths:
        for transport in transports:
            for mode in ("blocking", "pipelined"):
                results.append(
                    simulate_kv_transfer(
                        model=model,
                        hw=hw,
                        transport=transport,
                        kv_format=kv_format,
                        seq_len=seq_len,
                        batch_size=batch_size,
                        mode=mode,  # type: ignore[arg-type]
                        prefill_gpus=prefill_gpus,
                        tp_efficiency=tp_efficiency,
                        quantize_on_wire=quantize_on_wire,
                    )
                )
    return results


def sweep_chunk_sizes(
    chunk_sizes_mb: Sequence[float] = (0.25, 1.0, 8.0, 64.0, 537.0),
    model: ModelSpec | str = "llama3_70b",
    hw: HardwareSpec | str = "gb200_nvl72_gpu",
    transports: Sequence[TransportSpec | str] = ("ib_400g", "rocev2_100g"),
    seq_len: int = 131072,
    kv_format: KVFormatSpec | str = "fp16",
    mode: TransferMode = "blocking",
) -> list[KVTransferResult]:
    """Sweep chunk size granularity to expose per-chunk descriptor overhead."""
    results: list[KVTransferResult] = []
    for transport in transports:
        for chunk_mb in chunk_sizes_mb:
            results.append(
                simulate_kv_transfer(
                    model=model,
                    hw=hw,
                    transport=transport,
                    kv_format=kv_format,
                    seq_len=seq_len,
                    mode=mode,
                    chunk_size_mb=chunk_mb,
                )
            )
    return results


def _fmt_ctx(seq_len: int) -> str:
    return f"{seq_len // 1024}K" if seq_len % 1024 == 0 else str(seq_len)


def _format_paired_table(results: Sequence[KVTransferResult]) -> list[str]:
    pairs: dict[tuple[int, str], dict[str, KVTransferResult]] = {}
    order: list[tuple[int, str]] = []
    for r in results:
        key = (r.seq_len, r.transport)
        if key not in pairs:
            pairs[key] = {}
            order.append(key)
        pairs[key][r.mode] = r

    lines = [
        "| Ctx | KV Payload (MB) | Prefill (ms) | Transport | Block Xfer (ms) | Block Exposed (ms) | Block % TTFT | Pipe Exposed (ms) | Pipe % TTFT | Hidden % |",
        "|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for key in order:
        blk = pairs[key]["blocking"]
        pip = pairs[key]["pipelined"]
        hidden_pct = (100.0 * pip.overlapped_ms / pip.transfer_ms) if pip.transfer_ms > 0 else 0.0
        lines.append(
            f"| {_fmt_ctx(blk.seq_len)} | {blk.payload_mb:,.2f} | {blk.prefill_compute_ms:,.2f} "
            f"| `{blk.transport}` | {blk.transfer_ms:,.2f} | {blk.exposed_transfer_ms:,.2f} "
            f"| {blk.pct_of_ttft:.2f}% | {pip.exposed_transfer_ms:,.2f} "
            f"| {pip.pct_of_ttft:.2f}% | {hidden_pct:.1f}% |"
        )
    return lines


def run_benchmark() -> str:
    """Run all analytical KV-transfer sweeps and return Markdown tables.

    All outputs are explicitly labeled as analytical simulation, not hardware
    measurement.
    """
    torch.set_num_threads(1)

    lines: list[str] = [
        "# Disaggregated KV-Cache Transfer Model (Analytical Simulation, Not Hardware Measurement)",
        "",
        "> **Disclaimer:** Every value below is an **analytical simulation, not hardware measurement**,",
        "> combining `hw_sim.estimate_roofline` prefill compute times with first-order protocol, chunking,",
        "> framing, staging-hop, and layer-wise pipeline models.",
        "> Payloads are reported in decimal MB (`1e6 bytes`); for `llama3_70b` FP16 at 128K (`131,072` tokens),",
        "> `42,949.67 MB` equals `40.00 GiB`.",
        "",
        "## 1. Transport Fabric Assumptions (Unidirectional per Link)",
        "",
        "| Transport | Raw GB/s | Util | Header Frac | Eff GB/s | Handshake (µs) | Per-Chunk (µs/hop) | Max Chunk (MB) | Hops |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key in DEFAULT_SWEEP_TRANSPORTS:
        t = TRANSPORT_PRESETS[key]
        hops_label = "3 (D2H/W/H2D)" if t.staging_bw_gbs is not None else str(t.staging_hops)
        lines.append(
            f"| `{t.key}` | {t.raw_bw_gbs:.3f} | {t.link_utilization:.2f} "
            f"| {t.header_overhead_frac:.2f} | {t.effective_bw_gbs:.2f} "
            f"| {t.handshake_us:.0f} | {t.per_chunk_overhead_us:.0f} "
            f"| {t.max_chunk_mb:.0f} | {hops_label} |"
        )

    lines.extend([
        "",
        "## 2. Context-Length & Transport Sweep (`llama3_70b`, `fp16`, `1x gb200_nvl72_gpu`, `hbm_only`)",
        "",
        "Blocking = transfer starts after prefill finishes. Pipelined = layer-wise async transfer overlapped with prefill compute.",
        "",
    ])
    main_results = sweep_kv_transfer(
        model="llama3_70b",
        hw="gb200_nvl72_gpu",
        transports=DEFAULT_SWEEP_TRANSPORTS,
        context_lengths=DEFAULT_CONTEXT_LENGTHS,
        kv_format="fp16",
        prefill_gpus=1,
    )
    lines.extend(_format_paired_table(main_results))

    lines.extend([
        "",
        "## 3. Serialization / Quantization Sweep (`FP16` vs. `FP8` vs. `MLA-FP8` at 16K & 128K)",
        "",
        "Note: `llama3_70b` is native GQA-8 (`mla=1`). `deepseek_v4_1_flash_763b_a16b` is modeled on an `8x GB200` node proxy (`tp_efficiency=0.85`, 1,536 GB HBM3e so FP8 weights fit without host offload); `fp8 (no MLA)` is a counterfactual `mla=1` ablation. `Cast+Dequant` reports total per-GPU HBM cast+dequant work (pipelined per layer). Wire-cast rows model FP16-resident prefill (`bf16` compute) cast to FP8 on the wire, which doubles prefill compute time relative to native FP8.",
        "",
        "| Model / Node | Format | Ctx | KV Payload (MB) | Transport | Block Xfer (ms) | Block % TTFT | Pipe Exposed (ms) | Pipe % TTFT | Cast+Dequant (ms) |",
        "|---|---|---:|---:|---|---:|---:|---:|---:|---:|",
    ])
    fmt_cases: list[tuple[str, str, int, str, bool, float | None, str]] = [
        ("llama3_70b", "1x GB200", 1, "fp16", False, None, "FP16"),
        ("llama3_70b", "1x GB200", 1, "fp8", False, None, "FP8 native"),
        ("llama3_70b", "1x GB200", 1, "fp8", True, None, "FP8 wire-cast"),
        ("deepseek_v4_1_flash_763b_a16b", "8x GB200*", 8, "fp8", False, 1.0, "FP8 (no MLA, mla=1)"),
        ("deepseek_v4_1_flash_763b_a16b", "8x GB200*", 8, "mla_fp8", False, 8.0, "MLA-FP8 (mla=8)"),
        ("deepseek_v4_1_flash_763b_a16b", "8x GB200*", 8, "mla_fp8", True, 8.0, "MLA-FP8 wire-cast"),
    ]
    for seq_len in (16384, 131072):
        for tr_key in ("ib_400g", "rocev2_100g", "tcp_25g", "host_ddr5_staging"):
            for m_key, node_lbl, gpus, f_key, q_wire, mla_ov, f_lbl in fmt_cases:
                blk = simulate_kv_transfer(
                    model=m_key,
                    hw="gb200_nvl72_gpu",
                    transport=tr_key,
                    kv_format=f_key,
                    seq_len=seq_len,
                    mode="blocking",
                    prefill_gpus=gpus,
                    quantize_on_wire=q_wire,
                    mla_ratio_override=mla_ov,
                )
                pip = simulate_kv_transfer(
                    model=m_key,
                    hw="gb200_nvl72_gpu",
                    transport=tr_key,
                    kv_format=f_key,
                    seq_len=seq_len,
                    mode="pipelined",
                    prefill_gpus=gpus,
                    quantize_on_wire=q_wire,
                    mla_ratio_override=mla_ov,
                )
                model_short = "L3-70B" if m_key == "llama3_70b" else "DSv4.1-763B"
                cast_ms = blk.serialize_ms + blk.dequant_ms
                lines.append(
                    f"| {model_short} ({node_lbl}) | {f_lbl} | {_fmt_ctx(seq_len)} "
                    f"| {blk.payload_mb:,.2f} | `{tr_key}` | {blk.transfer_ms:,.2f} "
                    f"| {blk.pct_of_ttft:.2f}% | {pip.exposed_transfer_ms:,.2f} "
                    f"| {pip.pct_of_ttft:.2f}% | {cast_ms:.2f} |"
                )

    lines.extend([
        "",
        "## 4. Multi-GPU Prefill Node Sensitivity (`llama3_70b`, `fp16`, `8x GB200`, `tp_efficiency=0.85`)",
        "",
        "Faster TP=8 prefill shrinks compute time per layer (~6.8x), exposing slow fabrics and highlighting layer-wise pipelining gains.",
        "",
    ])
    tp8_results = sweep_kv_transfer(
        model="llama3_70b",
        hw="gb200_nvl72_gpu",
        transports=DEFAULT_SWEEP_TRANSPORTS,
        context_lengths=DEFAULT_CONTEXT_LENGTHS,
        kv_format="fp16",
        prefill_gpus=8,
        tp_efficiency=0.85,
    )
    lines.extend(_format_paired_table(tp8_results))

    lines.extend([
        "",
        "## 5. Per-Layer Chunking & Protocol Overhead (`llama3_70b`, `fp16`, `128K`, blocking)",
        "",
        "Layer payload is `536.87 MB` (`512 MiB`). Small chunk/block sizes multiply descriptor/posting overhead.",
        "",
        "| Transport | Chunk (MB) | Chunks/Layer | Total Chunks | Wire (ms) | Chunk Overhead (ms) | Total Xfer (ms) | Overhead Share |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    chunk_results = sweep_chunk_sizes(
        chunk_sizes_mb=(0.25, 1.0, 8.0, 64.0, 537.0),
        model="llama3_70b",
        hw="gb200_nvl72_gpu",
        transports=("ib_400g", "rocev2_100g"),
        seq_len=131072,
        kv_format="fp16",
        mode="blocking",
    )
    for r in chunk_results:
        ov_share = (100.0 * r.chunk_overhead_ms / r.transfer_ms) if r.transfer_ms > 0 else 0.0
        lines.append(
            f"| `{r.transport}` | {r.chunk_size_mb:.2f} | {r.chunks_per_layer:,} "
            f"| {r.total_chunks:,} | {r.wire_transfer_ms:,.2f} | {r.chunk_overhead_ms:,.2f} "
            f"| {r.transfer_ms:,.2f} | {ov_share:.1f}% |"
        )

    return "\n".join(lines)


if __name__ == "__main__":
    print(run_benchmark())
