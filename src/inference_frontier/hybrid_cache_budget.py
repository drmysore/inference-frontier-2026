"""Hybrid Gated DeltaNet/SSM + MLA + H2O Per-Layer Cache Budget Allocator.

Wave-2 composite module (Idea 3 + Pitfall 6 in ``inference_innovations.md``)
that reuses:
- ``hybrid_attn``: ``recurrent_gated_delta_rule``, ``chunk_gated_delta_rule``,
  ``HybridArchSpec``, ``build_default_architectures``, ``bytes_per_sequence``,
  ``max_concurrent_batch_size``, ``SIMULATION_LABEL``
- ``mla_kv``: ``MLAAttention``, ``apply_rope``
- ``kv_eviction``: ``evict_kv_cache``
- ``kv_lowbit``: ``quantize_fp8_kv``, ``dequantize_fp8_kv``
- ``edge_planner``: ``HybridKVSpec``, ``EDGE_HARDWARE_PRESETS``,
  ``EDGE_RUNTIME_PROFILES`` (and ``hw_sim.HARDWARE_PRESETS`` for H200/H100)

Combines:
1. Bounded greedy water-filling allocation of sparse MLA H2O/sink token budgets
   under a fixed byte budget after deducting Gated DeltaNet recurrent state and
   periodic prefix-cache snapshot overhead (since recurrent state ``S_t`` cannot
   be sliced backward like paged KV caches).
2. Executable CPU PyTorch multi-key associative recall benchmark comparing
   Pure Gated DeltaNet, Hybrid uniform ``sink_h2o``, Hybrid PyramidKV monotonic
   decay, and Hybrid non-uniform water-filling across real ``MLAAttention`` and
   ``evict_kv_cache`` layers.
3. Executable CPU PyTorch recurrent-state precision drift check comparing FP32,
   FP16, FP8 E4M3fn (per-tensor and per-row per-step quantization), and
   FP8 snapshot-only quantization over ``T=512`` steps.
4. Analytical memory scaling (4K--128K), prefix-snapshot stride overhead, and
   simulated batch concurrency for 3:1 / 5:1 / 7:1 GDN:MLA hybrids vs. all-MLA
   and pure GDN.

DISCLAIMER:
    Every memory, snapshot-overhead, and batch-concurrency projection in the
    scaling tables is an **analytical simulation, not hardware measurement**.
    Only the PyTorch multi-key recall, MLA absorption check, and FP32/FP16/FP8
    recurrent-state drift experiments execute on CPU.
"""

from __future__ import annotations

from dataclasses import dataclass
import heapq
import math
from typing import Literal, Sequence

import torch
import torch.nn.functional as F

from inference_frontier.edge_planner import (
    EDGE_HARDWARE_PRESETS,
    EDGE_RUNTIME_PROFILES,
    HybridKVSpec,
)
from inference_frontier.hw_sim import HARDWARE_PRESETS
from inference_frontier.hybrid_attn import (
    DEFAULT_D_MODEL,
    DEFAULT_FP8_WEIGHTS_GB,
    DEFAULT_HEAD_DIM,
    DEFAULT_MLA_LORA_RANK,
    DEFAULT_MLA_ROPE_DIM,
    DEFAULT_N_KV_HEADS,
    DEFAULT_N_LAYERS,
    DEFAULT_N_Q_HEADS,
    DEFAULT_RUNTIME_OVERHEAD_GB,
    SIMULATION_LABEL,
    HybridArchSpec,
    build_default_architectures,
    bytes_per_sequence,
    chunk_gated_delta_rule,
    max_concurrent_batch_size,
    recurrent_gated_delta_rule,
)
from inference_frontier.kv_eviction import EvictionPolicy, evict_kv_cache
from inference_frontier.kv_lowbit import dequantize_fp8_kv, quantize_fp8_kv
from inference_frontier.mla_kv import MLAAttention, apply_rope

StatePrecision = Literal["fp32", "fp16", "fp8"]
AllocationMethod = Literal["uniform", "pyramid", "water_filling"]

STATE_DTYPE_BYTES: dict[StatePrecision, int] = {
    "fp32": 4,
    "fp16": 2,
    "fp8": 1,
}

# Iso-depth 48-layer baseline matches Qwen3-Next layer depth and divides cleanly
# by 4 (3:1), 6 (5:1), and 8 (7:1) for exact integer layer counts.
SCALING_N_LAYERS: int = 48
SCALING_CONTEXT_LENGTHS: tuple[int, ...] = (4096, 16384, 32768, 65536, 131072)
SCALING_SNAPSHOT_STRIDES: tuple[int | None, ...] = (64, 256, 1024, None)
# Scale 64-layer DEFAULT_FP8_WEIGHTS_GB linearly to 48 layers for iso-width consistency.
SCALING_FP8_WEIGHTS_GB: float = DEFAULT_FP8_WEIGHTS_GB * (SCALING_N_LAYERS / DEFAULT_N_LAYERS)


@dataclass(frozen=True)
class MLALayerProfile:
    """Measured per-layer attention-mass profile for H2O budget water-filling."""

    layer_idx: int
    seq_len: int
    num_sinks: int
    recent_window: int
    token_scores: tuple[float, ...]
    sorted_mid_gains: tuple[float, ...]
    mid_mass_fraction: float
    mean_entropy_norm: float
    mid_entropy_norm: float
    sensitivity_weight: float
    role: str = "unspecified"

    @property
    def min_budget(self) -> int:
        return min(self.seq_len, self.num_sinks + self.recent_window)

    @property
    def max_mid_tokens(self) -> int:
        return len(self.sorted_mid_gains)


@dataclass(frozen=True)
class LayerBudgetAllocation:
    """Allocated cache budget and retained attention mass for one MLA layer."""

    layer_idx: int
    role: str
    allocated_tokens: int
    allocated_bytes: int
    retained_mass_fraction: float
    mid_tokens_kept: int


@dataclass(frozen=True)
class HybridCacheBudgetPlan:
    """Complete VRAM/RAM byte budget split across GDN recurrent and MLA layers."""

    arch_key: str
    method: AllocationMethod
    state_precision: StatePrecision
    seq_len: int
    total_budget_bytes: int
    live_state_bytes: int
    snapshot_stride: int | None
    n_historical_snapshots: int
    snapshot_state_bytes: int
    total_recurrent_bytes: int
    mla_budget_bytes: int
    mla_allocated_bytes: int
    fragmentation_bytes: int
    mla_bytes_per_tok_per_layer: int
    page_size: int
    feasible: bool
    deficit_bytes: int
    total_mla_tokens: int
    weighted_unretained_loss: float
    per_layer: tuple[LayerBudgetAllocation, ...]


@dataclass(frozen=True)
class RecallExperimentRow:
    """Measured CPU PyTorch multi-key recall metrics for one strategy/setting."""

    seq_len: int
    k_needles: int
    retrieval_layer_idx: int
    total_mla_token_budget: int
    strategy: str
    mean_needle_cosine: float
    mean_ref_cosine: float
    needle_retention_rate: float
    recall_at_09_rate: float
    mean_output_l2: float
    per_layer_budgets: tuple[int, ...]


@dataclass(frozen=True)
class StateDriftRow:
    """Measured CPU PyTorch recurrent-state quantization drift at step ``t``."""

    regime: str
    precision: str
    seq_len: int
    state_bytes_per_batch: int
    state_rel_l2: float
    state_cos_sim: float
    state_max_abs_diff: float
    out_rel_l2: float
    out_cos_sim: float
    within_tolerance: bool


@dataclass(frozen=True)
class AnalyticalScalingRow:
    """Analytical per-sequence memory and concurrency row (NOT measured)."""

    arch_key: str
    label: str
    state_precision: StatePrecision
    snapshot_stride: int | None
    seq_len: int
    n_linear_layers: int
    n_attn_layers: int
    live_state_bytes: int
    n_historical_snapshots: int
    snapshot_bytes: int
    mla_kv_bytes: int
    total_bytes: int
    reduction_vs_all_mla: float
    simulation_tag: str = SIMULATION_LABEL


def gdn_state_bytes_per_layer(
    state_precision: StatePrecision = "fp32",
    *,
    gdn_n_heads: int = 32,
    gdn_head_dim: int = 128,
    conv_kernel: int = 4,
    kv_dtype_bytes: int = 2,
    fp8_per_row_scales: bool = False,
) -> int:
    """Compute exact per-layer Gated DeltaNet state + causal conv1d buffer bytes.

    Matches ``hybrid_attn.build_default_architectures`` for FP32 (and adds FP32
    quantization scales when ``state_precision == "fp8"``).
    """
    if state_precision not in STATE_DTYPE_BYTES:
        raise ValueError(f"Unsupported state_precision: {state_precision!r}")
    dtype_bytes = STATE_DTYPE_BYTES[state_precision]
    mat_bytes = gdn_n_heads * gdn_head_dim * gdn_head_dim * dtype_bytes
    scale_bytes = 0
    if state_precision == "fp8":
        # One FP32 scale per row (matching quantize_fp8_kv per_token=True) or per head.
        n_scales = gdn_n_heads * gdn_head_dim if fp8_per_row_scales else gdn_n_heads
        scale_bytes = n_scales * 4
    conv_dim = 3 * gdn_n_heads * gdn_head_dim  # Q, K, V short causal conv1d
    conv_bytes = (conv_kernel - 1) * conv_dim * kv_dtype_bytes
    return mat_bytes + scale_bytes + conv_bytes


def build_hybrid_mla_architectures(
    *,
    n_layers: int = SCALING_N_LAYERS,
    state_precision: StatePrecision = "fp32",
    d_model: int = DEFAULT_D_MODEL,
    n_q_heads: int = DEFAULT_N_Q_HEADS,
    n_kv_heads: int = DEFAULT_N_KV_HEADS,
    head_dim: int = DEFAULT_HEAD_DIM,
    mla_lora_rank: int = DEFAULT_MLA_LORA_RANK,
    mla_rope_dim: int = DEFAULT_MLA_ROPE_DIM,
    kv_dtype_bytes: int = 2,
    mla_fp8_c_kv_only: bool = False,
    gdn_n_heads: int = 32,
    gdn_head_dim: int = 128,
    conv_kernel: int = 4,
    fp8_per_row_scales: bool = False,
) -> dict[str, HybridArchSpec]:
    """Build iso-depth GDN:MLA specs (All-MLA, 3:1, 5:1, 7:1, Pure GDN).

    Reuses ``hybrid_attn.build_default_architectures`` directly for base specs
    and adds the exact ``5:1`` ratio (``n_layers`` must be divisible by 24 for
    integer 3:1, 5:1, and 7:1 splits; default ``48`` matches Qwen3-Next depth).
    """
    if n_layers <= 0 or n_layers % 24 != 0:
        raise ValueError(
            f"n_layers must be a positive multiple of 24 for exact 3:1/5:1/7:1 ratios, got {n_layers}."
        )
    if state_precision not in STATE_DTYPE_BYTES:
        raise ValueError(f"Unsupported state_precision: {state_precision!r}")

    base = build_default_architectures(
        n_layers=n_layers,
        d_model=d_model,
        n_q_heads=n_q_heads,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        mla_lora_rank=mla_lora_rank,
        mla_rope_dim=mla_rope_dim,
        kv_dtype_bytes=kv_dtype_bytes,
        state_dtype_bytes=STATE_DTYPE_BYTES[state_precision],
        gdn_n_heads=gdn_n_heads,
        gdn_head_dim=gdn_head_dim,
        conv_kernel=conv_kernel,
    )

    mla_ref = base["mla_full"]
    gdn_ref = base["gdn_pure"]

    # Adjust GDN state bytes only when FP8 requires explicit FP32 scale metadata.
    if state_precision == "fp8":
        gdn_state_b = gdn_state_bytes_per_layer(
            state_precision="fp8",
            gdn_n_heads=gdn_n_heads,
            gdn_head_dim=gdn_head_dim,
            conv_kernel=conv_kernel,
            kv_dtype_bytes=kv_dtype_bytes,
            fp8_per_row_scales=fp8_per_row_scales,
        )
        gdn_rw_b = 2 * gdn_state_b
    else:
        gdn_state_b = gdn_ref.linear_state_bytes_per_layer
        gdn_rw_b = gdn_ref.linear_decode_rw_bytes_per_layer

    # Pitfall 3: when compressing MLA to FP8, protect decoupled k_r in FP16/BF16 (2 B/elem).
    if mla_fp8_c_kv_only:
        mla_kv_b = mla_lora_rank * 1 + 4 + mla_rope_dim * 2
    else:
        mla_kv_b = mla_ref.attn_kv_bytes_per_tok_per_layer

    def _clone_mla(spec: HybridArchSpec, label: str | None = None, notes: str | None = None) -> HybridArchSpec:
        return HybridArchSpec(
            key=spec.key,
            label=label or spec.label,
            n_layers=spec.n_layers,
            n_linear_layers=spec.n_linear_layers,
            n_attn_layers=spec.n_attn_layers,
            linear_type=spec.linear_type,
            attn_type=spec.attn_type,
            linear_state_bytes_per_layer=0 if spec.n_linear_layers == 0 else gdn_state_b,
            linear_decode_rw_bytes_per_layer=0 if spec.n_linear_layers == 0 else gdn_rw_b,
            linear_decode_flops_per_layer=spec.linear_decode_flops_per_layer,
            attn_kv_bytes_per_tok_per_layer=0 if spec.n_attn_layers == 0 else mla_kv_b,
            attn_decode_flops_per_tok_per_layer=spec.attn_decode_flops_per_tok_per_layer,
            notes=notes if notes is not None else spec.notes,
        )

    l5_lin = (5 * n_layers) // 6
    l5_att = n_layers // 6
    ratio_5_1 = HybridArchSpec(
        key="hybrid_5_1_gdn_mla",
        label="Hybrid 5:1 GDN:MLA",
        n_layers=n_layers,
        n_linear_layers=l5_lin,
        n_attn_layers=l5_att,
        linear_type="gdn",
        attn_type="mla",
        linear_state_bytes_per_layer=gdn_state_b,
        linear_decode_rw_bytes_per_layer=gdn_rw_b,
        linear_decode_flops_per_layer=gdn_ref.linear_decode_flops_per_layer,
        attn_kv_bytes_per_tok_per_layer=mla_kv_b,
        attn_decode_flops_per_tok_per_layer=mla_ref.attn_decode_flops_per_tok_per_layer,
        notes=f"5:1 ratio ({l5_lin} GDN + {l5_att} MLA, state={state_precision}).",
    )

    return {
        "mla_full": _clone_mla(
            base["mla_full"],
            label=f"All-MLA ({n_layers}L)",
            notes=f"{n_layers}x MLA ({mla_lora_rank}+{mla_rope_dim}).",
        ),
        "hybrid_3_1_gdn_mla": _clone_mla(
            base["hybrid_3_1_gdn_mla"],
            label=f"Hybrid 3:1 GDN:MLA ({base['hybrid_3_1_gdn_mla'].n_linear_layers}:{base['hybrid_3_1_gdn_mla'].n_attn_layers})",
        ),
        "hybrid_5_1_gdn_mla": ratio_5_1,
        "hybrid_7_1_gdn_mla": _clone_mla(
            base["hybrid_7_1_gdn_mla"],
            label=f"Hybrid 7:1 GDN:MLA ({base['hybrid_7_1_gdn_mla'].n_linear_layers}:{base['hybrid_7_1_gdn_mla'].n_attn_layers})",
        ),
        "gdn_pure": _clone_mla(
            base["gdn_pure"],
            label=f"Pure GDN ({n_layers}L)",
            notes=f"{n_layers}x GDN (state={state_precision}).",
        ),
    }


def as_edge_hybrid_kv_spec(
    arch: HybridArchSpec,
    *,
    mla_lora_rank: int = DEFAULT_MLA_LORA_RANK,
    mla_rope_dim: int = DEFAULT_MLA_ROPE_DIM,
) -> HybridKVSpec:
    """Map an MLA-hybrid architecture's global attention layers onto ``edge_planner.HybridKVSpec``.

    Uses ``global_k_eq_v=True`` with ``global_kv_heads=1`` and
    ``global_head_dim=mla_lora_rank + mla_rope_dim`` so the per-token global
    layer footprint equals MLA's exact ``(d_c + d_r) * dtype_bytes``.
    Fixed GDN recurrent-state bytes are accounted for separately because
    ``HybridKVSpec`` only encodes sliding/global KV caches.
    """
    return HybridKVSpec(
        n_sliding_layers=0,
        sliding_window=0,
        sliding_kv_heads=0,
        sliding_head_dim=0,
        n_global_layers=arch.n_attn_layers,
        global_kv_heads=1,
        global_head_dim=mla_lora_rank + mla_rope_dim,
        global_k_eq_v=True,
        notes=(
            f"MLA global-layer projection of {arch.key}; "
            f"excludes {arch.fixed_bytes_per_seq:,} B fixed GDN state."
        ),
    )


def historical_snapshot_count(seq_len: int, snapshot_stride: int | None) -> int:
    """Count historical recurrent-state snapshots stored for prefix rollback.

    Because Gated DeltaNet state ``S_t`` cannot be sliced backward mid-sequence,
    prefix reuse stores periodic snapshots strictly before ``seq_len`` at
    positions ``C, 2C, ... < seq_len`` (the live state already covers ``seq_len``).
    """
    if seq_len < 0:
        raise ValueError(f"seq_len must be >= 0, got {seq_len}")
    if snapshot_stride is None:
        return 0
    if snapshot_stride <= 0:
        raise ValueError(f"snapshot_stride must be positive or None, got {snapshot_stride}")
    if seq_len == 0:
        return 0
    return (seq_len - 1) // snapshot_stride


def compute_recurrent_cache_bytes(
    arch: HybridArchSpec,
    seq_len: int,
    *,
    snapshot_stride: int | None = None,
    snapshot_state_bytes_per_layer: int | None = None,
) -> tuple[int, int, int, int]:
    """Return ``(live_bytes, n_snapshots, snapshot_bytes, total_recurrent_bytes)``."""
    live_bytes = arch.fixed_bytes_per_seq
    n_snaps = historical_snapshot_count(seq_len, snapshot_stride)
    if arch.n_linear_layers == 0 or n_snaps == 0:
        return live_bytes, 0, 0, live_bytes
    per_layer_snap = (
        arch.linear_state_bytes_per_layer
        if snapshot_state_bytes_per_layer is None
        else snapshot_state_bytes_per_layer
    )
    snap_bytes = n_snaps * arch.n_linear_layers * per_layer_snap
    return live_bytes, n_snaps, snap_bytes, live_bytes + snap_bytes


def profile_mla_layer_sensitivity(
    attn_probs: torch.Tensor,
    *,
    layer_idx: int,
    num_sinks: int = 4,
    recent_window: int = 16,
    sensitivity_weight: float | None = None,
    role: str = "unspecified",
) -> MLALayerProfile:
    """Profile one MLA layer's cumulative attention mass and H2O marginal gains.

    Args:
        attn_probs: Causal attention probabilities of shape ``(..., Q, T)``.
            Rows are averaged across leading batch/head dims and summed over
            queries ``Q`` to align with ``kv_eviction.evict_kv_cache``.
    """
    if attn_probs.ndim < 2:
        raise ValueError(f"attn_probs must have >= 2 dims (..., Q, T), got {attn_probs.ndim}D")
    probs = attn_probs.detach().float()
    seq_len = int(probs.shape[-1])
    q_len = int(probs.shape[-2])
    if seq_len <= 0 or q_len <= 0:
        raise ValueError("attn_probs query and key dimensions must be positive")
    if num_sinks < 0 or recent_window < 0:
        raise ValueError("num_sinks and recent_window must be >= 0")

    # Collapse batch/head dims by mean, then sum mass over queries (matching kv_eviction).
    while probs.ndim > 2:
        probs = probs.mean(dim=0)
    eps = 1e-12
    row_sums = probs.sum(dim=-1, keepdim=True).clamp_min(eps)
    probs = probs / row_sums
    token_scores_t = probs.sum(dim=0)
    total_mass = float(token_scores_t.sum().item())
    norm_scores = token_scores_t / max(total_mass, eps)

    # Normalized per-query causal entropy in [0, 1].
    p_clamped = probs.clamp_min(eps)
    ent = -(probs * p_clamped.log()).sum(dim=-1)
    # Use log(support_size) per query when Q == T (causal); else log(seq_len).
    if q_len == seq_len:
        support = torch.arange(1, seq_len + 1, dtype=torch.float32, device=probs.device)
        denom = support.clamp_min(2.0).log()
        mean_ent_norm = float((ent[1:] / denom[1:]).mean().item()) if seq_len > 1 else 0.0
    else:
        mean_ent_norm = float((ent / max(math.log(max(seq_len, 2)), eps)).mean().item())
    mean_ent_norm = max(0.0, min(1.0, mean_ent_norm))

    n_sinks = min(num_sinks, seq_len)
    n_recent = min(recent_window, seq_len - n_sinks)
    mid_end = seq_len - n_recent
    if mid_end > n_sinks:
        mid_scores = norm_scores[n_sinks:mid_end]
        mid_mass_frac = float(mid_scores.sum().item())
        mid_sorted = torch.sort(mid_scores, descending=True).values
        sorted_gains = tuple(float(v) for v in mid_sorted.tolist())
        if mid_mass_frac > eps:
            pm = mid_scores / mid_mass_frac
            mid_ent = float(-(pm * pm.clamp_min(eps).log()).sum().item())
            mid_ent_norm = mid_ent / max(math.log(max(int(mid_scores.numel()), 2)), eps)
            mid_ent_norm = max(0.0, min(1.0, mid_ent_norm))
        else:
            mid_ent_norm = 1.0
    else:
        mid_mass_frac = 0.0
        sorted_gains = ()
        mid_ent_norm = 1.0

    # Default weight = 1.0 yields exact global retained-mass maximization under
    # greedy water-filling; callers may override with layer sensitivity weights.
    eff_weight = 1.0 if sensitivity_weight is None else float(sensitivity_weight)
    if eff_weight < 0.0:
        raise ValueError(f"sensitivity_weight must be >= 0, got {eff_weight}")

    return MLALayerProfile(
        layer_idx=layer_idx,
        seq_len=seq_len,
        num_sinks=n_sinks,
        recent_window=n_recent,
        token_scores=tuple(float(v) for v in token_scores_t.tolist()),
        sorted_mid_gains=sorted_gains,
        mid_mass_fraction=mid_mass_frac,
        mean_entropy_norm=mean_ent_norm,
        mid_entropy_norm=mid_ent_norm,
        sensitivity_weight=eff_weight,
        role=role,
    )


def _retained_mass_for_mid(profile: MLALayerProfile, mid_kept: int) -> float:
    base_mass = max(0.0, 1.0 - profile.mid_mass_fraction)
    if mid_kept <= 0 or not profile.sorted_mid_gains:
        return min(1.0, base_mass)
    k = min(mid_kept, len(profile.sorted_mid_gains))
    return min(1.0, base_mass + sum(profile.sorted_mid_gains[:k]))


def allocate_mla_token_budgets(
    profiles: Sequence[MLALayerProfile],
    total_mla_tokens: int,
    *,
    method: AllocationMethod = "water_filling",
    min_tokens_per_layer: int | None = None,
    page_size: int = 1,
    pyramid_ratio: float = 4.0,
) -> tuple[list[int], int]:
    """Allocate ``total_mla_tokens`` across MLA layers under bounded constraints.

    Solves the bounded separable concave maximization:
        min_{k_l} sum_l w_l * (1 - mass_l(k_l))
        s.t.      sum_l k_l <= total_mla_tokens,  k_min_l <= k_l <= L_l

    Because ``sorted_mid_gains`` is monotonically non-increasing, greedy
    marginal-gain water-filling is globally optimal for integer slots (and for
    aligned page blocks when ``page_size > 1``).

    Returns ``(budgets_per_layer, leftover_tokens)``.
    """
    if not profiles:
        return [], max(0, total_mla_tokens)
    if total_mla_tokens < 0:
        raise ValueError(f"total_mla_tokens must be >= 0, got {total_mla_tokens}")
    if page_size <= 0:
        raise ValueError(f"page_size must be positive, got {page_size}")
    if method not in ("uniform", "pyramid", "water_filling"):
        raise ValueError(f"Unsupported allocation method: {method!r}")

    n_layers = len(profiles)
    caps = [p.seq_len for p in profiles]
    raw_mins = [
        p.min_budget if min_tokens_per_layer is None else min(p.seq_len, max(0, min_tokens_per_layer))
        for p in profiles
    ]
    if page_size > 1:
        mins = [
            min(caps[i], ((raw_mins[i] + page_size - 1) // page_size) * page_size)
            for i in range(n_layers)
        ]
    else:
        mins = raw_mins

    # When total_mla_tokens is below sum(mins), allocate evenly in page_size steps.
    if total_mla_tokens <= sum(mins):
        budgets = [0] * n_layers
        rem = total_mla_tokens
        idx = 0
        while rem >= page_size and any(budgets[i] < mins[i] for i in range(n_layers)):
            if budgets[idx] < mins[idx]:
                step = min(page_size, rem, mins[idx] - budgets[idx])
                if page_size > 1 and step < page_size and (budgets[idx] + step) != caps[idx]:
                    idx = (idx + 1) % n_layers
                    continue
                if step == 0:
                    break
                budgets[idx] += step
                rem -= step
            idx = (idx + 1) % n_layers
        if page_size == 1:
            while rem > 0 and any(budgets[i] < mins[i] for i in range(n_layers)):
                if budgets[idx] < mins[idx]:
                    budgets[idx] += 1
                    rem -= 1
                idx = (idx + 1) % n_layers
        return budgets, rem

    budgets = list(mins)
    remaining = total_mla_tokens - sum(budgets)

    if method == "uniform":
        # Distribute remaining tokens evenly in page_size chunks, respecting caps.
        while remaining >= page_size:
            progressed = False
            for i in range(n_layers):
                avail = caps[i] - budgets[i]
                if avail >= page_size and remaining >= page_size:
                    budgets[i] += page_size
                    remaining -= page_size
                    progressed = True
            if not progressed:
                break
        if page_size == 1:
            for i in range(n_layers):
                if remaining <= 0:
                    break
                if budgets[i] < caps[i]:
                    budgets[i] += 1
                    remaining -= 1
        return budgets, remaining

    if method == "pyramid":
        # PyramidKV-style monotonic linear decay: lower layer_idx receives higher share.
        if n_layers == 1:
            add = min(remaining, caps[0] - budgets[0])
            add = (add // page_size) * page_size
            budgets[0] += add
            return budgets, remaining - add
        weights = [
            pyramid_ratio - (pyramid_ratio - 1.0) * (i / (n_layers - 1))
            for i in range(n_layers)
        ]
        # Iterative proportional allocation respecting caps and page granularity.
        target_rem = remaining
        active = [i for i in range(n_layers) if budgets[i] < caps[i]]
        extra = [0] * n_layers
        while target_rem >= page_size and active:
            w_sum = sum(weights[i] for i in active)
            if w_sum <= 0.0:
                break
            n_pages_rem = target_rem // page_size
            if n_pages_rem == 0:
                break
            raw = [(weights[i] / w_sum) * n_pages_rem for i in active]
            assigned_any = False
            new_active: list[int] = []
            for i, r in zip(active, raw):
                cap_pages = (caps[i] - budgets[i] - extra[i]) // page_size
                give_pages = min(cap_pages, int(math.floor(r)))
                if give_pages > 0:
                    extra[i] += give_pages * page_size
                    target_rem -= give_pages * page_size
                    assigned_any = True
                if (caps[i] - budgets[i] - extra[i]) >= page_size:
                    new_active.append(i)
            if not assigned_any:
                # Assign remaining whole pages by largest fractional share.
                order = sorted(
                    zip(active, raw),
                    key=lambda item: (item[1] - math.floor(item[1]), weights[item[0]], -item[0]),
                    reverse=True,
                )
                for i, _ in order:
                    if target_rem < page_size:
                        break
                    if caps[i] - budgets[i] - extra[i] >= page_size:
                        extra[i] += page_size
                        target_rem -= page_size
                        assigned_any = True
                if not assigned_any:
                    break
            active = [i for i in new_active if caps[i] - budgets[i] - extra[i] >= page_size]
        budgets = [budgets[i] + extra[i] for i in range(n_layers)]
        return budgets, target_rem

    # water_filling: exact max-heap greedy marginal-gain allocation (tie-break by lower idx).
    # Each layer's cursor tracks how many mid-range tokens have already been kept beyond base.
    def _mid_kept(i: int) -> int:
        return max(0, budgets[i] - profiles[i].min_budget)

    cursors = [_mid_kept(i) for i in range(n_layers)]
    heap: list[tuple[float, int, int, int]] = []  # (-gain, layer_idx, step_tokens, next_cursor)

    def _push_next(i: int) -> None:
        cur = cursors[i]
        avail_cap = caps[i] - budgets[i]
        if avail_cap <= 0:
            return
        step = min(page_size, avail_cap)
        if page_size > 1 and step < page_size:
            return
        gains = profiles[i].sorted_mid_gains
        end = min(len(gains), cur + step)
        if cur >= len(gains):
            # Still allow allocating leftover cap if all mid gains are exhausted (0 marginal gain).
            marginal = 0.0
        else:
            marginal = profiles[i].sensitivity_weight * sum(gains[cur:end])
        heapq.heappush(heap, (-marginal, i, step, cur + step))

    for i in range(n_layers):
        _push_next(i)

    while heap and remaining > 0:
        neg_gain, i, step, _ = heapq.heappop(heap)
        if step > remaining:
            continue
        budgets[i] += step
        remaining -= step
        cursors[i] += step
        if remaining >= page_size:
            _push_next(i)

    return budgets, remaining


def allocate_hybrid_cache_budget(
    total_budget_bytes: int,
    arch: HybridArchSpec,
    seq_len: int,
    profiles: Sequence[MLALayerProfile],
    *,
    state_precision: StatePrecision = "fp32",
    snapshot_stride: int | None = None,
    snapshot_state_bytes_per_layer: int | None = None,
    method: AllocationMethod = "water_filling",
    min_tokens_per_layer: int | None = None,
    page_size: int = 1,
    pyramid_ratio: float = 4.0,
) -> HybridCacheBudgetPlan:
    """Allocate a fixed byte budget across GDN recurrent state (+ snapshots) and MLA layers."""
    if total_budget_bytes < 0:
        raise ValueError(f"total_budget_bytes must be >= 0, got {total_budget_bytes}")
    if len(profiles) != arch.n_attn_layers:
        raise ValueError(
            f"Expected {arch.n_attn_layers} MLA layer profiles for {arch.key}, got {len(profiles)}."
        )

    live_b, n_snaps, snap_b, total_rec_b = compute_recurrent_cache_bytes(
        arch,
        seq_len,
        snapshot_stride=snapshot_stride,
        snapshot_state_bytes_per_layer=snapshot_state_bytes_per_layer,
    )
    mla_budget_bytes = total_budget_bytes - total_rec_b
    bytes_per_tok = arch.attn_kv_bytes_per_tok_per_layer

    if arch.n_attn_layers == 0 or bytes_per_tok == 0:
        feasible = mla_budget_bytes >= 0
        return HybridCacheBudgetPlan(
            arch_key=arch.key,
            method=method,
            state_precision=state_precision,
            seq_len=seq_len,
            total_budget_bytes=total_budget_bytes,
            live_state_bytes=live_b,
            snapshot_stride=snapshot_stride,
            n_historical_snapshots=n_snaps,
            snapshot_state_bytes=snap_b,
            total_recurrent_bytes=total_rec_b,
            mla_budget_bytes=max(0, mla_budget_bytes),
            mla_allocated_bytes=0,
            fragmentation_bytes=max(0, mla_budget_bytes),
            mla_bytes_per_tok_per_layer=bytes_per_tok,
            page_size=page_size,
            feasible=feasible,
            deficit_bytes=max(0, -mla_budget_bytes),
            total_mla_tokens=0,
            weighted_unretained_loss=0.0,
            per_layer=(),
        )

    if mla_budget_bytes < 0:
        empty_allocs = tuple(
            LayerBudgetAllocation(
                layer_idx=p.layer_idx,
                role=p.role,
                allocated_tokens=0,
                allocated_bytes=0,
                retained_mass_fraction=0.0,
                mid_tokens_kept=0,
            )
            for p in profiles
        )
        return HybridCacheBudgetPlan(
            arch_key=arch.key,
            method=method,
            state_precision=state_precision,
            seq_len=seq_len,
            total_budget_bytes=total_budget_bytes,
            live_state_bytes=live_b,
            snapshot_stride=snapshot_stride,
            n_historical_snapshots=n_snaps,
            snapshot_state_bytes=snap_b,
            total_recurrent_bytes=total_rec_b,
            mla_budget_bytes=0,
            mla_allocated_bytes=0,
            fragmentation_bytes=0,
            mla_bytes_per_tok_per_layer=bytes_per_tok,
            page_size=page_size,
            feasible=False,
            deficit_bytes=-mla_budget_bytes,
            total_mla_tokens=0,
            weighted_unretained_loss=sum(p.sensitivity_weight for p in profiles),
            per_layer=empty_allocs,
        )

    max_tokens = mla_budget_bytes // bytes_per_tok
    budgets, leftover_tok = allocate_mla_token_budgets(
        profiles,
        max_tokens,
        method=method,
        min_tokens_per_layer=min_tokens_per_layer,
        page_size=page_size,
        pyramid_ratio=pyramid_ratio,
    )

    allocs: list[LayerBudgetAllocation] = []
    weighted_loss = 0.0
    for p, k_l in zip(profiles, budgets):
        mid_kept = max(0, k_l - p.min_budget)
        retained = _retained_mass_for_mid(p, mid_kept)
        weighted_loss += p.sensitivity_weight * (1.0 - retained)
        allocs.append(
            LayerBudgetAllocation(
                layer_idx=p.layer_idx,
                role=p.role,
                allocated_tokens=k_l,
                allocated_bytes=k_l * bytes_per_tok,
                retained_mass_fraction=retained,
                mid_tokens_kept=mid_kept,
            )
        )

    total_alloc_tokens = sum(budgets)
    mla_alloc_bytes = total_alloc_tokens * bytes_per_tok
    frag_bytes = mla_budget_bytes - mla_alloc_bytes
    raw_mins = [
        p.min_budget if min_tokens_per_layer is None else min(p.seq_len, min_tokens_per_layer)
        for p in profiles
    ]
    shortfall_tok = sum(max(0, rm - k_l) for rm, k_l in zip(raw_mins, budgets))
    feasible = shortfall_tok == 0
    deficit_b = shortfall_tok * bytes_per_tok
    _ = leftover_tok  # reflected in frag_bytes

    return HybridCacheBudgetPlan(
        arch_key=arch.key,
        method=method,
        state_precision=state_precision,
        seq_len=seq_len,
        total_budget_bytes=total_budget_bytes,
        live_state_bytes=live_b,
        snapshot_stride=snapshot_stride,
        n_historical_snapshots=n_snaps,
        snapshot_state_bytes=snap_b,
        total_recurrent_bytes=total_rec_b,
        mla_budget_bytes=mla_budget_bytes,
        mla_allocated_bytes=mla_alloc_bytes,
        fragmentation_bytes=frag_bytes,
        mla_bytes_per_tok_per_layer=bytes_per_tok,
        page_size=page_size,
        feasible=feasible,
        deficit_bytes=deficit_b,
        total_mla_tokens=total_alloc_tokens,
        weighted_unretained_loss=weighted_loss,
        per_layer=tuple(allocs),
    )


def _mla_absorbed_with_eviction(
    mla: MLAAttention,
    x: torch.Tensor,
    positions: torch.Tensor,
    *,
    budget: int | None,
    num_sinks: int,
    recent_window: int,
    policy: EvictionPolicy,
    eval_q_nope: torch.Tensor | None = None,
    eval_q_rope: torch.Tensor | None = None,
    attn_score_override: torch.Tensor | None = None,
    local_decay: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run matrix-absorbed ``MLAAttention`` using ``evict_kv_cache`` on ``(c_kv, k_r)``.

    Uses public ``MLAAttention`` attributes/methods (``compress_kv``, ``w_q_nope``,
    ``w_q_rope``, ``w_uk``, ``w_uv``, ``w_o``, ``apply_rope``) so no module code
    is duplicated and full-cache output matches ``mla.forward_absorbed``.

    Returns ``(eval_out, full_attn_probs, kept_indices, full_eval_out)``.
    """
    bsz, seq_len, _ = x.shape
    c_kv, k_r = mla.compress_kv(x, positions=positions)  # (B, T, d_c), (B, T, d_r)

    q_nope = (
        mla.w_q_nope(x).view(bsz, seq_len, mla.n_heads, mla.qk_nope_head_dim).transpose(1, 2)
    )
    q_rope = (
        mla.w_q_rope(x).view(bsz, seq_len, mla.n_heads, mla.qk_rope_head_dim).transpose(1, 2)
    )
    q_rope = apply_rope(q_rope, positions=positions, base=mla.rope_base)

    w_uk = mla.w_uk.weight.view(mla.n_heads, mla.qk_nope_head_dim, mla.kv_lora_rank)
    w_uv = mla.w_uv.weight.view(mla.n_heads, mla.v_head_dim, mla.kv_lora_rank)

    q_absorbed = torch.einsum("bhtd,hdr->bhtr", q_nope, w_uk)
    nope_scores = torch.einsum("bhtr,bsr->bhts", q_absorbed, c_kv)
    rope_scores = torch.einsum("bhtd,bsd->bhts", q_rope, k_r)
    scores = (nope_scores + rope_scores) * mla.scale

    pos_idx = torch.arange(seq_len, device=x.device)
    dist = pos_idx.unsqueeze(1) - pos_idx.unsqueeze(0)
    if local_decay > 0.0:
        # Distance penalty modeling local-attention heads without touching MLAAttention.
        scores = scores - local_decay * dist.clamp_min(0).float().view(1, 1, seq_len, seq_len)

    causal_mask = dist < 0
    scores = scores.masked_fill(causal_mask.view(1, 1, seq_len, seq_len), float("-inf"))
    attn_probs = F.softmax(scores, dim=-1)

    if eval_q_nope is not None and eval_q_rope is not None:
        eq_abs = torch.einsum("bhqd,hdr->bhqr", eval_q_nope, w_uk)
        ev_scores = (
            torch.einsum("bhqr,bsr->bhqs", eq_abs, c_kv)
            + torch.einsum("bhqd,bsd->bhqs", eval_q_rope, k_r)
        ) * mla.scale
        ev_probs_full = F.softmax(ev_scores, dim=-1)
        latent_full = torch.einsum("bhqs,bsr->bhqr", ev_probs_full, c_kv)
        full_out = torch.einsum("bhqr,hvr->bhqv", latent_full, w_uv)
        full_out = (
            full_out.transpose(1, 2).contiguous().view(bsz, eval_q_nope.shape[2], -1)
        )
        full_out = mla.w_o(full_out)
    else:
        eq_abs = q_absorbed
        ev_scores = scores
        latent_full = torch.einsum("bhts,bsr->bhtr", attn_probs, c_kv)
        full_out = torch.einsum("bhtr,hvr->bhtv", latent_full, w_uv)
        full_out = full_out.transpose(1, 2).contiguous().view(bsz, seq_len, -1)
        full_out = mla.w_o(full_out)

    if budget is None or budget >= seq_len:
        return full_out, attn_probs, torch.arange(seq_len, device=x.device), full_out

    # Concatenate latent (c_kv, k_r) so evict_kv_cache selects identical indices for both.
    latent_kv = torch.cat((c_kv, k_r), dim=-1)
    score_src = attn_probs if attn_score_override is None else attn_score_override
    kept_latent, _, kept_idx = evict_kv_cache(
        latent_kv,
        latent_kv,
        score_src,
        budget=budget,
        num_sinks=num_sinks,
        recent_window=recent_window,
        policy=policy,
    )
    c_kept = kept_latent[..., : mla.kv_lora_rank]
    kr_kept = kept_latent[..., mla.kv_lora_rank :]

    if eval_q_nope is not None and eval_q_rope is not None:
        ev_kept_scores = (
            torch.einsum("bhqr,bsr->bhqs", eq_abs, c_kept)
            + torch.einsum("bhqd,bsd->bhqs", eval_q_rope, kr_kept)
        ) * mla.scale
        ev_kept_probs = F.softmax(ev_kept_scores, dim=-1)
        latent_out = torch.einsum("bhqs,bsr->bhqr", ev_kept_probs, c_kept)
        out = torch.einsum("bhqr,hvr->bhqv", latent_out, w_uv)
        out = out.transpose(1, 2).contiguous().view(bsz, eval_q_nope.shape[2], -1)
        out = mla.w_o(out)
    else:
        ev_kept_scores = (
            torch.einsum("bhtr,bsr->bhts", q_absorbed, c_kept)
            + torch.einsum("bhtd,bsd->bhts", q_rope, kr_kept)
        ) * mla.scale
        kept_pos = kept_idx.view(1, 1, 1, -1)
        q_pos = pos_idx.view(1, 1, seq_len, 1)
        if local_decay > 0.0:
            ev_kept_scores = ev_kept_scores - local_decay * (q_pos - kept_pos).clamp_min(0).float()
        ev_kept_scores = ev_kept_scores.masked_fill(q_pos < kept_pos, float("-inf"))
        ev_kept_probs = F.softmax(ev_kept_scores, dim=-1)
        latent_out = torch.einsum("bhts,bsr->bhtr", ev_kept_probs, c_kept)
        out = torch.einsum("bhtr,hvr->bhtv", latent_out, w_uv)
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, -1)
        out = mla.w_o(out)

    return out, attn_probs, kept_idx, full_out


def _build_heterogeneous_mla_stack(
    *,
    n_mla_layers: int,
    retrieval_layer_idx: int,
    d_model: int,
    n_heads: int,
    kv_lora_rank: int,
    qk_nope_head_dim: int,
    qk_rope_head_dim: int,
    v_head_dim: int,
    seed: int,
) -> tuple[list[MLAAttention], list[str], list[float]]:
    """Build heterogeneous ``MLAAttention`` layers (local, diffuse, sharp retrieval).

    Input ``x`` uses three disjoint subspaces of width ``key_dim = qk_nope_head_dim``:
    ``[0:d]`` = key-write, ``[d:2d]`` = value-write, ``[2d:3d]`` = query-read.
    This prevents re-read query tokens from appearing as duplicate keys or
    overwriting needle values in either MLA or Gated DeltaNet.

    Returns ``(modules, roles, local_decays)``.
    """
    if d_model < 3 * qk_nope_head_dim or kv_lora_rank < qk_nope_head_dim + v_head_dim:
        raise ValueError("Require d_model >= 3*d_k and kv_lora_rank >= d_k + d_v.")
    torch.manual_seed(seed)
    layers: list[MLAAttention] = []
    roles: list[str] = []
    decays: list[float] = []

    d_k = qk_nope_head_dim
    d_v = v_head_dim
    diffuse_assigned = False

    for i in range(n_mla_layers):
        mla = MLAAttention(
            d_model=d_model,
            n_heads=n_heads,
            kv_lora_rank=kv_lora_rank,
            qk_nope_head_dim=d_k,
            qk_rope_head_dim=qk_rope_head_dim,
            v_head_dim=d_v,
        )
        with torch.no_grad():
            if i == retrieval_layer_idx:
                role = "retrieval"
                decay = 0.0
                # c_kv = [key (0:d_k), val (d_k:d_k+d_v)] directly from x[0:d_k+d_v].
                w_dkv = torch.zeros(kv_lora_rank, d_model)
                w_dkv[: d_k + d_v, : d_k + d_v] = torch.eye(d_k + d_v)
                mla.w_dkv.weight.copy_(w_dkv)
                mla.w_kr.weight.zero_()
                mla.w_q_rope.weight.zero_()

                w_uk = torch.zeros(n_heads, d_k, kv_lora_rank)
                w_uv = torch.zeros(n_heads, d_v, kv_lora_rank)
                w_qn = torch.zeros(n_heads, d_k, d_model)
                for h in range(n_heads):
                    w_uk[h, :, :d_k] = torch.eye(d_k)
                    w_uv[h, :, d_k : d_k + d_v] = torch.eye(d_v)
                    # Query reads the dedicated Q subspace [d_k+d_v : 2*d_k+d_v].
                    w_qn[h, :, d_k + d_v : 2 * d_k + d_v] = torch.eye(d_k) * 32.0
                mla.w_uk.weight.copy_(w_uk.view(-1, kv_lora_rank))
                mla.w_uv.weight.copy_(w_uv.view(-1, kv_lora_rank))
                mla.w_q_nope.weight.copy_(w_qn.view(-1, d_model))

                w_o = torch.zeros(d_model, n_heads * d_v)
                for h in range(n_heads):
                    w_o[d_k : d_k + d_v, h * d_v : (h + 1) * d_v] = torch.eye(d_v) / n_heads
                mla.w_o.weight.copy_(w_o)
            elif not diffuse_assigned and i != 0 and i != n_mla_layers - 1:
                role = "diffuse"
                decay = 0.0
                diffuse_assigned = True
                for lin in (mla.w_q_nope, mla.w_q_rope, mla.w_dkv, mla.w_kr, mla.w_uk, mla.w_uv, mla.w_o):
                    lin.weight.mul_(0.15)
            else:
                role = "local"
                decay = 2.0
                for lin in (mla.w_q_nope, mla.w_q_rope, mla.w_dkv, mla.w_kr, mla.w_uk, mla.w_uv, mla.w_o):
                    lin.weight.mul_(0.5)
        layers.append(mla)
        roles.append(role)
        decays.append(decay)
    return layers, roles, decays


def _make_multi_key_sequence(
    *,
    seq_len: int,
    k_needles: int,
    d_model: int,
    key_dim: int,
    num_sinks: int,
    recent_window: int,
    seed: int,
) -> tuple[torch.Tensor, list[int], torch.Tensor, torch.Tensor]:
    """Build synthetic multi-key associative recall input ``x`` of shape ``(1, T, d_model)``.

    Disjoint subspaces of width ``key_dim``:
    - ``x[:, :, 0:d]``: key-write tokens (needle keys appear ONLY at ``needle_positions``)
    - ``x[:, :, d:2d]``: value-write tokens (distinct random unit values at ``needle_positions``)
    - ``x[:, :, 2d:3d]``: query-read tokens (periodic re-read queries in second half)
    """
    if k_needles <= 0:
        raise ValueError(f"k_needles must be > 0, got {k_needles}")
    if d_model < 3 * key_dim:
        raise ValueError(f"d_model ({d_model}) must be >= 3 * key_dim ({3 * key_dim})")
    gen = torch.Generator(device="cpu").manual_seed(seed)
    mid_start = num_sinks
    mid_end = seq_len - recent_window
    if mid_end - mid_start < k_needles + 4:
        raise ValueError(
            f"seq_len={seq_len} too short for k_needles={k_needles}, sinks={num_sinks}, recent={recent_window}"
        )

    sink_dir = F.normalize(torch.randn(key_dim, generator=gen), dim=-1)
    needle_keys = torch.empty(k_needles, key_dim)
    for idx in range(k_needles):
        vec = torch.randn(key_dim, generator=gen)
        vec = vec - (vec @ sink_dir) * sink_dir
        for prev in range(idx):
            vec = vec - (vec @ needle_keys[prev]) * needle_keys[prev]
        if float(vec.norm().item()) < 1e-4:
            vec = torch.randn(key_dim, generator=gen)
        needle_keys[idx] = F.normalize(vec, dim=-1)

    # Distinct unit value vectors orthogonalized against each other for clean recall scoring.
    needle_vals = torch.empty(k_needles, key_dim)
    for idx in range(k_needles):
        vvec = torch.randn(key_dim, generator=gen)
        for prev in range(idx):
            vvec = vvec - (vvec @ needle_vals[prev]) * needle_vals[prev]
        if float(vvec.norm().item()) < 1e-4:
            vvec = torch.randn(key_dim, generator=gen)
        needle_vals[idx] = F.normalize(vvec, dim=-1)

    place_lo = num_sinks + 2
    place_hi = max(place_lo + k_needles, seq_len // 2)
    stride = max(1, (place_hi - place_lo) // k_needles)
    needle_positions = [place_lo + i * stride for i in range(k_needles)]
    if needle_positions[-1] >= mid_end:
        step = (mid_end - place_lo - 1) / max(k_needles, 1)
        needle_positions = [int(place_lo + i * step) for i in range(k_needles)]

    x = torch.randn(1, seq_len, d_model, generator=gen) * 0.15
    # Low-magnitude haystack keys/values in K and V subspaces.
    x[0, :, :key_dim] = F.normalize(torch.randn(seq_len, key_dim, generator=gen), dim=-1) * 0.35
    x[0, :, key_dim : 2 * key_dim] = (
        F.normalize(torch.randn(seq_len, key_dim, generator=gen), dim=-1) * 0.35
    )
    x[0, :, 2 * key_dim : 3 * key_dim] = (
        F.normalize(torch.randn(seq_len, key_dim, generator=gen), dim=-1) * 0.15
    )

    for s in range(num_sinks):
        x[0, s, :key_dim] = F.normalize(
            sink_dir + 0.05 * torch.randn(key_dim, generator=gen), dim=-1
        )

    for idx, pos in enumerate(needle_positions):
        x[0, pos, :key_dim] = needle_keys[idx]
        x[0, pos, key_dim : 2 * key_dim] = needle_vals[idx]

    # Periodic re-read queries in the Q subspace only (no duplicate K or V writes!).
    reread_start = max(needle_positions[-1] + 2, seq_len // 2)
    reread_end = max(reread_start, seq_len - recent_window)
    for step, t in enumerate(range(reread_start, reread_end)):
        n_idx = step % k_needles
        noise = torch.randn(key_dim, generator=gen) * 0.02
        x[0, t, 2 * key_dim : 3 * key_dim] = F.normalize(needle_keys[n_idx] + noise, dim=-1)

    return x, needle_positions, needle_keys, needle_vals


def run_multi_key_recall_experiment(
    *,
    seq_len: int = 256,
    k_needles: int = 16,
    n_gdn_layers: int = 12,
    n_mla_layers: int = 4,
    retrieval_layer_idx: int = 2,
    extra_mid_slots: int = 24,
    num_sinks: int = 4,
    recent_window: int = 16,
    d_model: int = 64,
    n_heads: int = 4,
    kv_lora_rank: int = 32,
    qk_nope_head_dim: int = 16,
    qk_rope_head_dim: int = 8,
    v_head_dim: int = 16,
    gdn_decay_alpha: float = 0.97,
    gdn_beta_val: float = 0.55,
    seed: int = 42,
) -> list[RecallExperimentRow]:
    """Run real CPU PyTorch multi-key recall comparing Pure GDN and Hybrid MLA+H2O.

    Strategies evaluated at identical total MLA token budget ``B_tot``:
    - ``pure_gdn``: ``chunk_gated_delta_rule`` over the exact same K/V stream (0 MLA layers)
    - ``hybrid_uniform``: equal ``sink_h2o`` budget per MLA layer
    - ``hybrid_pyramid``: PyramidKV monotonic decay (layer 0 largest -> layer M-1 smallest)
    - ``hybrid_water_filling``: exact marginal-gain greedy water-filling allocation
    """
    torch.set_num_threads(1)
    assert kv_lora_rank >= qk_nope_head_dim + v_head_dim and qk_nope_head_dim == v_head_dim
    _ = n_gdn_layers

    x, needle_positions, needle_keys, needle_vals = _make_multi_key_sequence(
        seq_len=seq_len,
        k_needles=k_needles,
        d_model=d_model,
        key_dim=qk_nope_head_dim,
        num_sinks=num_sinks,
        recent_window=recent_window,
        seed=seed,
    )
    positions = torch.arange(seq_len, dtype=torch.long)

    # 1. Pure Gated DeltaNet baseline on the exact same K/V write stream (no query leakage).
    d_k = qk_nope_head_dim
    k_raw = x[0, :, :d_k].view(1, seq_len, 1, d_k).expand(1, seq_len, n_heads, d_k).contiguous()
    v_raw = (
        x[0, :, d_k : 2 * d_k].view(1, seq_len, 1, d_k).expand(1, seq_len, n_heads, d_k).contiguous()
    )
    k_norm = F.normalize(k_raw, dim=-1)
    g_gdn = torch.full((1, seq_len, n_heads), math.log(gdn_decay_alpha), dtype=torch.float32)
    beta_gdn = torch.full((1, seq_len, n_heads), gdn_beta_val, dtype=torch.float32)
    _, state = chunk_gated_delta_rule(
        torch.zeros_like(k_norm),
        k_norm,
        v_raw,
        g_gdn,
        beta_gdn,
        chunk_size=32,
        output_final_state=True,
    )
    assert state is not None
    q_eval_gdn = needle_keys.view(1, k_needles, 1, d_k).expand(1, k_needles, n_heads, d_k)
    gdn_readout = torch.einsum("bkhd,bhdv->bkhv", q_eval_gdn, state).mean(dim=2)[0]
    gdn_cos = F.cosine_similarity(gdn_readout, needle_vals, dim=-1)
    gdn_l2 = torch.linalg.vector_norm(gdn_readout - needle_vals, dim=-1)

    rows: list[RecallExperimentRow] = [
        RecallExperimentRow(
            seq_len=seq_len,
            k_needles=k_needles,
            retrieval_layer_idx=retrieval_layer_idx,
            total_mla_token_budget=0,
            strategy="pure_gdn",
            mean_needle_cosine=float(gdn_cos.mean().item()),
            mean_ref_cosine=float(gdn_cos.mean().item()),
            needle_retention_rate=0.0,
            recall_at_09_rate=float((gdn_cos >= 0.9).float().mean().item()),
            mean_output_l2=float(gdn_l2.mean().item()),
            per_layer_budgets=(),
        )
    ]

    # 2. Heterogeneous MLA stack (L0=local, L1=diffuse, L2=sharp retrieval, L3=local).
    mla_layers, roles, decays = _build_heterogeneous_mla_stack(
        n_mla_layers=n_mla_layers,
        retrieval_layer_idx=retrieval_layer_idx,
        d_model=d_model,
        n_heads=n_heads,
        kv_lora_rank=kv_lora_rank,
        qk_nope_head_dim=qk_nope_head_dim,
        qk_rope_head_dim=qk_rope_head_dim,
        v_head_dim=v_head_dim,
        seed=seed + 7,
    )

    profiles: list[MLALayerProfile] = []
    layer_attn_probs: list[torch.Tensor] = []
    for idx, (mla, role, decay) in enumerate(zip(mla_layers, roles, decays)):
        _, probs, _, _ = _mla_absorbed_with_eviction(
            mla,
            x,
            positions,
            budget=None,
            num_sinks=num_sinks,
            recent_window=recent_window,
            policy="sink_h2o",
            local_decay=decay,
        )
        layer_attn_probs.append(probs)
        profiles.append(
            profile_mla_layer_sensitivity(
                probs,
                layer_idx=idx,
                num_sinks=num_sinks,
                recent_window=recent_window,
                role=role,
            )
        )

    # Final evaluation queries target each needle key in the retrieval layer.
    eval_q_nope = (
        needle_keys.view(1, 1, k_needles, d_k).expand(1, n_heads, k_needles, d_k) * 32.0
    )
    eval_q_rope = torch.zeros(1, n_heads, k_needles, qk_rope_head_dim)

    min_total = sum(p.min_budget for p in profiles)
    total_mla_budget = min(sum(p.seq_len for p in profiles), min_total + extra_mid_slots)

    ret_mla = mla_layers[retrieval_layer_idx]
    ret_probs = layer_attn_probs[retrieval_layer_idx]
    ret_decay = decays[retrieval_layer_idx]

    target_vecs = torch.zeros(k_needles, d_model)
    target_vecs[:, d_k : d_k + v_head_dim] = needle_vals

    for method in ("uniform", "pyramid", "water_filling"):
        budgets, _ = allocate_mla_token_budgets(
            profiles,
            total_mla_budget,
            method=method,
            page_size=1,
            pyramid_ratio=4.0,
        )
        ret_budget = budgets[retrieval_layer_idx]
        out_ev, _, kept_idx, out_full = _mla_absorbed_with_eviction(
            ret_mla,
            x,
            positions,
            budget=ret_budget,
            num_sinks=num_sinks,
            recent_window=recent_window,
            policy="sink_h2o",
            eval_q_nope=eval_q_nope,
            eval_q_rope=eval_q_rope,
            attn_score_override=ret_probs,
            local_decay=ret_decay,
        )
        ev_vecs = out_ev[0]
        full_vecs = out_full[0]
        ref_cos = F.cosine_similarity(ev_vecs, full_vecs, dim=-1)
        needle_cos = F.cosine_similarity(ev_vecs, target_vecs, dim=-1)
        l2_err = torch.linalg.vector_norm(ev_vecs - full_vecs, dim=-1)
        kept_set = set(int(i) for i in kept_idx.tolist())
        retention = sum(1 for p in needle_positions if p in kept_set) / float(len(needle_positions))

        rows.append(
            RecallExperimentRow(
                seq_len=seq_len,
                k_needles=k_needles,
                retrieval_layer_idx=retrieval_layer_idx,
                total_mla_token_budget=total_mla_budget,
                strategy=f"hybrid_{method}",
                mean_needle_cosine=float(needle_cos.mean().item()),
                mean_ref_cosine=float(ref_cos.mean().item()),
                needle_retention_rate=retention,
                recall_at_09_rate=float((needle_cos >= 0.9).float().mean().item()),
                mean_output_l2=float(l2_err.mean().item()),
                per_layer_budgets=tuple(budgets),
            )
        )

    return rows


def run_state_precision_drift_experiment(
    *,
    seq_len: int = 512,
    checkpoints: Sequence[int] = (64, 128, 256, 512),
    batch_size: int = 1,
    n_heads: int = 4,
    head_dim: int = 32,
    seed: int = 17,
    out_cos_tol: float = 0.995,
    state_rel_l2_tol: float = 0.05,
) -> list[StateDriftRow]:
    """Compare FP32 vs FP16 vs FP8 E4M3fn Gated DeltaNet recurrent-state drift over ``seq_len``.

    Reuses ``hybrid_attn.recurrent_gated_delta_rule`` as the exact FP32 reference
    and ``kv_lowbit.quantize_fp8_kv`` / ``dequantize_fp8_kv`` for FP8 simulation.
    """
    torch.set_num_threads(1)
    max_t = max(max(checkpoints), seq_len)
    sorted_ckpts = sorted(set(int(c) for c in checkpoints if 0 < c <= max_t))
    scale = head_dim**-0.5

    results: list[StateDriftRow] = []
    regimes = [
        ("contractive [0.85, 0.995]", 0.85, 0.145),
        ("long_mem [0.99, 0.999]", 0.99, 0.009),
    ]

    for regime_name, alpha_lo, alpha_span in regimes:
        gen = torch.Generator(device="cpu").manual_seed(seed)
        q = F.normalize(torch.randn(batch_size, max_t, n_heads, head_dim, generator=gen), dim=-1)
        k = F.normalize(torch.randn(batch_size, max_t, n_heads, head_dim, generator=gen), dim=-1)
        v = torch.randn(batch_size, max_t, n_heads, head_dim, generator=gen)
        alpha = alpha_lo + alpha_span * torch.rand(batch_size, max_t, n_heads, generator=gen)
        g = alpha.log()
        beta = 0.05 + 0.90 * torch.rand(batch_size, max_t, n_heads, generator=gen)

        # Exact FP32 reference outputs and intermediate state snapshots at checkpoints.
        o_ref_all, s_ref_final = recurrent_gated_delta_rule(
            q, k, v, g, beta, scale=scale, output_final_state=True
        )
        assert s_ref_final is not None
        ref_states: dict[int, torch.Tensor] = {}
        state_ref = torch.zeros(batch_size, n_heads, head_dim, head_dim, dtype=torch.float32)
        q_f = q.transpose(1, 2).contiguous() * scale
        k_f = k.transpose(1, 2).contiguous()
        v_f = v.transpose(1, 2).contiguous()
        g_f = g.transpose(1, 2).contiguous()
        b_f = beta.transpose(1, 2).contiguous()

        ckpt_set = set(sorted_ckpts)
        for t in range(max_t):
            alpha_t = g_f[:, :, t].exp()
            beta_t = b_f[:, :, t]
            k_t = k_f[:, :, t]
            v_t = v_f[:, :, t]
            state_ref = state_ref * alpha_t[..., None, None]
            v_pred = (state_ref * k_t.unsqueeze(-1)).sum(dim=-2)
            v_upd = (v_t - v_pred) * beta_t.unsqueeze(-1)
            state_ref = state_ref + k_t.unsqueeze(-1) * v_upd.unsqueeze(-2)
            if (t + 1) in ckpt_set:
                ref_states[t + 1] = state_ref.clone()

        # Verify loop matches recurrent_gated_delta_rule exactly at max_t.
        assert torch.allclose(state_ref, s_ref_final, atol=1e-6)

        modes: list[tuple[str, str]] = [
            ("fp16_recurrent", "fp16"),
            ("fp8_recurrent_per_tensor", "fp8_tensor"),
            ("fp8_recurrent_per_row", "fp8_row"),
            ("fp8_snapshot_only", "fp8_snap"),
        ]

        for label, mode in modes:
            state = torch.zeros(batch_size, n_heads, head_dim, head_dim, dtype=torch.float32)
            o_cand = torch.empty(batch_size, n_heads, max_t, head_dim, dtype=torch.float32)
            last_bytes = 0

            for t in range(max_t):
                q_t = q_f[:, :, t]
                k_t = k_f[:, :, t]
                v_t = v_f[:, :, t]
                alpha_t = g_f[:, :, t].exp()
                beta_t = b_f[:, :, t]

                if mode == "fp8_snap":
                    # Keep live recurrence in FP32; only quantize snapshot when evaluating checkpoint.
                    state = state * alpha_t[..., None, None]
                    v_pred = (state * k_t.unsqueeze(-1)).sum(dim=-2)
                    v_upd = (v_t - v_pred) * beta_t.unsqueeze(-1)
                    state = state + k_t.unsqueeze(-1) * v_upd.unsqueeze(-2)
                    o_cand[:, :, t] = torch.einsum("bhk,bhkv->bhv", q_t, state)
                else:
                    state = state * alpha_t[..., None, None]
                    v_pred = (state * k_t.unsqueeze(-1)).sum(dim=-2)
                    v_upd = (v_t - v_pred) * beta_t.unsqueeze(-1)
                    state = state + k_t.unsqueeze(-1) * v_upd.unsqueeze(-2)
                    o_cand[:, :, t] = torch.einsum("bhk,bhkv->bhv", q_t, state)

                    if mode == "fp16":
                        state = state.to(torch.float16).to(torch.float32)
                        last_bytes = int(state.numel()) * 2
                    elif mode == "fp8_tensor":
                        qs = quantize_fp8_kv(state, per_token=False)
                        last_bytes = qs.packed_bytes()
                        state = dequantize_fp8_kv(qs).to(torch.float32)
                    elif mode == "fp8_row":
                        qs = quantize_fp8_kv(state, per_token=True)
                        last_bytes = qs.packed_bytes()
                        state = dequantize_fp8_kv(qs).to(torch.float32)

                step = t + 1
                if step in ckpt_set:
                    s_ref = ref_states[step]
                    if mode == "fp8_snap":
                        qs = quantize_fp8_kv(s_ref, per_token=False)
                        s_cmp = dequantize_fp8_kv(qs).to(torch.float32)
                        last_bytes = qs.packed_bytes()
                        # One-step readout error from quantized snapshot.
                        o_s_ref = torch.einsum("bhk,bhkv->bhv", q_t, s_ref)
                        o_s_cmp = torch.einsum("bhk,bhkv->bhv", q_t, s_cmp)
                        o_rel = float((o_s_ref - o_s_cmp).norm() / o_s_ref.norm().clamp_min(1e-12))
                        o_cos = float(
                            F.cosine_similarity(o_s_ref.flatten(), o_s_cmp.flatten(), dim=0).item()
                        )
                    else:
                        s_cmp = state
                        o_ref_slice = o_ref_all[:, :step].transpose(1, 2)
                        o_c_slice = o_cand[:, :, :step]
                        o_rel = float(
                            (o_ref_slice - o_c_slice).norm() / o_ref_slice.norm().clamp_min(1e-12)
                        )
                        o_cos = float(
                            F.cosine_similarity(
                                o_ref_slice.flatten(), o_c_slice.flatten(), dim=0
                            ).item()
                        )
                    s_diff = s_ref - s_cmp
                    s_rel = float(s_diff.norm() / s_ref.norm().clamp_min(1e-12))
                    s_cos = float(
                        F.cosine_similarity(s_ref.flatten(), s_cmp.flatten(), dim=0).item()
                    )
                    s_max = float(s_diff.abs().max().item())
                    ok = (o_cos >= out_cos_tol) and (s_rel <= state_rel_l2_tol)
                    results.append(
                        StateDriftRow(
                            regime=regime_name,
                            precision=label,
                            seq_len=step,
                            state_bytes_per_batch=last_bytes,
                            state_rel_l2=s_rel,
                            state_cos_sim=s_cos,
                            state_max_abs_diff=s_max,
                            out_rel_l2=o_rel,
                            out_cos_sim=o_cos,
                            within_tolerance=ok,
                        )
                    )

    return results


def build_analytical_scaling_table(
    *,
    n_layers: int = SCALING_N_LAYERS,
    context_lengths: Sequence[int] = SCALING_CONTEXT_LENGTHS,
    state_precisions: Sequence[StatePrecision] = ("fp32", "fp16", "fp8"),
    snapshot_strides: Sequence[int | None] = (None,),
) -> list[AnalyticalScalingRow]:
    """Analytical per-sequence state + MLA KV memory scaling (NOT measured)."""
    rows: list[AnalyticalScalingRow] = []
    ordered_keys = (
        "mla_full",
        "hybrid_3_1_gdn_mla",
        "hybrid_5_1_gdn_mla",
        "hybrid_7_1_gdn_mla",
        "gdn_pure",
    )
    for sp in state_precisions:
        archs = build_hybrid_mla_architectures(n_layers=n_layers, state_precision=sp)
        mla_base = archs["mla_full"]
        for stride in snapshot_strides:
            for ctx in context_lengths:
                base_bytes = bytes_per_sequence(mla_base, ctx)
                for key in ordered_keys:
                    arch = archs[key]
                    live_b, n_snaps, snap_b, rec_b = compute_recurrent_cache_bytes(
                        arch, ctx, snapshot_stride=stride
                    )
                    mla_b = ctx * arch.slope_bytes_per_tok
                    total_b = rec_b + mla_b
                    ratio = base_bytes / float(total_b) if total_b > 0 else float("inf")
                    rows.append(
                        AnalyticalScalingRow(
                            arch_key=key,
                            label=arch.label,
                            state_precision=sp,
                            snapshot_stride=stride,
                            seq_len=ctx,
                            n_linear_layers=arch.n_linear_layers,
                            n_attn_layers=arch.n_attn_layers,
                            live_state_bytes=live_b,
                            n_historical_snapshots=n_snaps,
                            snapshot_bytes=snap_b,
                            mla_kv_bytes=mla_b,
                            total_bytes=total_b,
                            reduction_vs_all_mla=ratio,
                        )
                    )
    return rows


def estimate_max_batch_with_snapshots(
    arch: HybridArchSpec,
    seq_len: int,
    *,
    device_key: str,
    weights_gb: float = SCALING_FP8_WEIGHTS_GB,
    snapshot_stride: int | None = None,
    mla_retention_frac: float = 1.0,
) -> int:
    """Analytical max concurrent batch size on H200 / RTX A6000 / M4 Max (NOT measured).

    Reuses ``hw_sim.HARDWARE_PRESETS`` (H200), ``edge_planner.EDGE_HARDWARE_PRESETS`` /
    ``EDGE_RUNTIME_PROFILES`` (RTX A6000, M4 Max), and
    ``hybrid_attn.max_concurrent_batch_size``.
    """
    if not (0.0 < mla_retention_frac <= 1.0):
        raise ValueError(f"mla_retention_frac must be in (0, 1], got {mla_retention_frac}")

    if device_key in EDGE_HARDWARE_PRESETS:
        hw = EDGE_HARDWARE_PRESETS[device_key]
        prof = EDGE_RUNTIME_PROFILES[device_key]
        gpu_total_gb = hw.hbm_capacity_gb
        overhead_gb = prof.os_reserved_fast_gb + prof.runtime_buffer_gb
    elif device_key in HARDWARE_PRESETS:
        hw = HARDWARE_PRESETS[device_key]
        gpu_total_gb = hw.hbm_capacity_gb
        overhead_gb = DEFAULT_RUNTIME_OVERHEAD_GB
    else:
        raise KeyError(f"Unknown device_key {device_key!r}")

    eff_mla_len = int(math.ceil(seq_len * mla_retention_frac))
    # Snapshot overhead scales the fixed recurrent bytes per sequence.
    _, _, snap_b, _ = compute_recurrent_cache_bytes(
        arch, seq_len, snapshot_stride=snapshot_stride
    )
    if snap_b == 0 and mla_retention_frac == 1.0:
        return max_concurrent_batch_size(
            arch,
            seq_len,
            gpu_total_gb,
            weights_gb=weights_gb,
            runtime_overhead_gb=overhead_gb,
        )

    budget_bytes = (gpu_total_gb - weights_gb - overhead_gb) * 1e9
    if budget_bytes <= 0.0:
        return 0
    per_seq = arch.fixed_bytes_per_seq + snap_b + eff_mla_len * arch.slope_bytes_per_tok
    if per_seq <= 0:
        return 0
    return int(budget_bytes // per_seq)


def _fmt_bytes(n: float) -> str:
    if n >= 1e9:
        return f"{n / 1e9:.2f} GB"
    if n >= 1e6:
        return f"{n / 1e6:.1f} MB"
    return f"{n / 1e3:.1f} KB"


def _fmt_ctx(seq_len: int) -> str:
    if seq_len % 1024 == 0:
        return f"{seq_len // 1024}K"
    return str(seq_len)


def run_benchmark() -> str:
    """Run CPU PyTorch verification + analytical scaling and return markdown tables."""
    torch.set_num_threads(1)

    lines: list[str] = [
        "### 1. Executable CPU PyTorch Multi-Key Recall: Pure GDN vs. Hybrid MLA+H2O",
        "",
        "Measured on CPU (`OMP_NUM_THREADS=1`, `torch.set_num_threads(1)`, `MLAAttention` "
        "+ `evict_kv_cache` + `chunk_gated_delta_rule`). Heterogeneous 4-layer MLA stack: "
        "L0=local, L1=diffuse, L2=sharp retrieval (starves PyramidKV monotonic decay), "
        "L3=local; `num_sinks=4`, `recent_window=16`, equal total token budget `B_tot`:",
        "",
        "| Seq | K Needles | B_tot (tok) | Strategy | Mean Needle Cos | Ref Cos | Needle Retention | Recall@0.9 | Out L2 | Per-Layer Budgets |",
        "|---:|---:|---:|---|---:|---:|---:|---:|---:|---|",
    ]

    recall_sweeps = [
        (128, 4, 12),
        (128, 8, 14),
        (256, 8, 16),
        (256, 16, 24),
        (512, 16, 24),
    ]
    for seq_len, k_needles, extra_mid in recall_sweeps:
        rows = run_multi_key_recall_experiment(
            seq_len=seq_len,
            k_needles=k_needles,
            extra_mid_slots=extra_mid,
            retrieval_layer_idx=2,
            seed=42,
        )
        for r in rows:
            b_str = "-" if not r.per_layer_budgets else str(list(r.per_layer_budgets))
            lines.append(
                f"| {r.seq_len} | {r.k_needles} | {r.total_mla_token_budget} | "
                f"`{r.strategy}` | {r.mean_needle_cosine:.4f} | {r.mean_ref_cosine:.4f} | "
                f"{r.needle_retention_rate * 100:.1f}% | {r.recall_at_09_rate * 100:.1f}% | "
                f"{r.mean_output_l2:.4f} | `{b_str}` |"
            )

    lines.extend([
        "",
        "### 2. Executable CPU PyTorch Recurrent-State Drift: FP32 vs. FP16 vs. FP8 E4M3fn",
        "",
        "Measured on CPU (`B=1`, `H=4`, `d_k=d_v=32`, `T=512`, `recurrent_gated_delta_rule` "
        "vs. `quantize_fp8_kv`). Tolerance gate: `out_cos >= 0.995` and `state_rel_l2 <= 0.05` "
        "(explicitly reported; no silent pass):",
        "",
        "| Decay Regime | Precision | Step T | State Bytes | State Rel L2 | State Cos | Max \\|ΔS\\| | Out Rel L2 | Out Cos | Status |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ])
    drift_rows = run_state_precision_drift_experiment(seq_len=512, checkpoints=(64, 128, 256, 512))
    for d in drift_rows:
        status = "PASS" if d.within_tolerance else "FAIL"
        lines.append(
            f"| `{d.regime}` | `{d.precision}` | {d.seq_len} | {d.state_bytes_per_batch:,} | "
            f"{d.state_rel_l2:.4e} | {d.state_cos_sim:.6f} | {d.state_max_abs_diff:.4e} | "
            f"{d.out_rel_l2:.4e} | {d.out_cos_sim:.6f} | **{status}** |"
        )

    # Joint byte-budget allocation demo (fixed budget with and without snapshot overhead).
    lines.extend([
        "",
        "### 3. Shared Byte-Budget Allocation Example (`page_size=16`, CPU Profiled MLA Stack)",
        "",
        "Same 4-layer profiled MLA stack (`T=256`, `K_needles=16`, `num_sinks=4`, `recent=16`) "
        "paired with 12 GDN layers (`4` heads, `d=16` toy dimensions scaled to bytes, "
        "`attn_kv_bytes=1152 B/tok/L` from 48L spec) demonstrating `fragmentation_bytes` and "
        "prefix-snapshot budget pressure:",
        "",
        "| Snapshot Stride | Method | Feasible | Recurrent Bytes | MLA Alloc Bytes | Frag Bytes | Weighted Loss | Budgets |",
        "|---|---|---|---|---:|---:|---:|---|",
    ])
    archs_fp16 = build_hybrid_mla_architectures(n_layers=SCALING_N_LAYERS, state_precision="fp16")
    # Build tiny 4-MLA hybrid spec matching real MLA per-token bytes for crisp byte accounting.
    toy_arch = HybridArchSpec(
        key="toy_12_4_gdn_mla",
        label="Toy 3:1 GDN:MLA",
        n_layers=16,
        n_linear_layers=12,
        n_attn_layers=4,
        linear_type="gdn",
        attn_type="mla",
        linear_state_bytes_per_layer=4 * 16 * 16 * 2,  # 2 KB/layer FP16 toy state
        linear_decode_rw_bytes_per_layer=4 * 16 * 16 * 4,
        linear_decode_flops_per_layer=7 * 4 * 16 * 16,
        attn_kv_bytes_per_tok_per_layer=archs_fp16["mla_full"].attn_kv_bytes_per_tok_per_layer,
        attn_decode_flops_per_tok_per_layer=archs_fp16["mla_full"].attn_decode_flops_per_tok_per_layer,
    )
    x_demo, _, _, _ = _make_multi_key_sequence(
        seq_len=256, k_needles=16, d_model=64, key_dim=16, num_sinks=4, recent_window=16, seed=42
    )
    demo_layers, demo_roles, demo_decays = _build_heterogeneous_mla_stack(
        n_mla_layers=4,
        retrieval_layer_idx=2,
        d_model=64,
        n_heads=4,
        kv_lora_rank=32,
        qk_nope_head_dim=16,
        qk_rope_head_dim=8,
        v_head_dim=16,
        seed=49,
    )
    demo_profiles = []
    pos_demo = torch.arange(256, dtype=torch.long)
    for i, (m, r_role, d_val) in enumerate(zip(demo_layers, demo_roles, demo_decays)):
        _, probs, _, _ = _mla_absorbed_with_eviction(
            m, x_demo, pos_demo, budget=None, num_sinks=4, recent_window=16, policy="sink_h2o", local_decay=d_val
        )
        demo_profiles.append(
            profile_mla_layer_sensitivity(probs, layer_idx=i, num_sinks=4, recent_window=16, role=r_role)
        )
    # Fixed budget: live GDN state (24,576 B) + 11 pages (176 tok) + 7 unaligned tok (8,064 B frag).
    fixed_budget_b = toy_arch.fixed_bytes_per_seq + 183 * toy_arch.attn_kv_bytes_per_tok_per_layer
    for stride in (None, 64):
        for method in ("uniform", "pyramid", "water_filling"):
            plan = allocate_hybrid_cache_budget(
                fixed_budget_b,
                toy_arch,
                256,
                demo_profiles,
                state_precision="fp16",
                snapshot_stride=stride,
                method=method,
                page_size=16,
            )
            stride_s = "inf" if stride is None else str(stride)
            b_list = [pl.allocated_tokens for pl in plan.per_layer]
            lines.append(
                f"| `{stride_s}` | `{method}` | `{plan.feasible}` | {plan.total_recurrent_bytes:,} | "
                f"{plan.mla_allocated_bytes:,} | {plan.fragmentation_bytes:,} | "
                f"{plan.weighted_unretained_loss:.4f} | `{b_list}` |"
            )

    # Analytical memory scaling (4K - 128K, 5:1 / 7:1 vs all-MLA).
    lines.extend([
        "",
        f"### 4. Per-Sequence Memory Scaling, 4K--128K ({SIMULATION_LABEL})",
        "",
        f"Iso-depth {SCALING_N_LAYERS}-layer model (`d_model={DEFAULT_D_MODEL}`, "
        f"`n_q={DEFAULT_N_Q_HEADS}`, `n_kv={DEFAULT_N_KV_HEADS}`, `head_dim={DEFAULT_HEAD_DIM}`, "
        f"`MLA r={DEFAULT_MLA_LORA_RANK}+d_r={DEFAULT_MLA_ROPE_DIM}` BF16 = `1,152 B/tok/L`, "
        f"`GDN 32x128x128 + conv4 BF16`, decimal units `1 MB = 1e6 B`, `1 GB = 1e9 B`). "
        "Note: this is an **analytical simulation, not hardware measurement**:",
        "",
        "| State Prec | Architecture | Fixed State | 4K | 16K | 32K | 64K | 128K | 128K vs All-MLA |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for sp in ("fp32", "fp16", "fp8"):
        scaling = build_analytical_scaling_table(
            n_layers=SCALING_N_LAYERS,
            context_lengths=SCALING_CONTEXT_LENGTHS,
            state_precisions=(sp,),
            snapshot_strides=(None,),
        )
        by_arch: dict[str, dict[int, AnalyticalScalingRow]] = {}
        labels: dict[str, str] = {}
        for row in scaling:
            by_arch.setdefault(row.arch_key, {})[row.seq_len] = row
            labels[row.arch_key] = row.label
        for key in ("mla_full", "hybrid_3_1_gdn_mla", "hybrid_5_1_gdn_mla", "hybrid_7_1_gdn_mla", "gdn_pure"):
            rmap = by_arch[key]
            fixed_s = _fmt_bytes(rmap[4096].live_state_bytes)
            vals = " | ".join(_fmt_bytes(rmap[c].total_bytes) for c in SCALING_CONTEXT_LENGTHS)
            red = f"{rmap[131072].reduction_vs_all_mla:.2f}x"
            lines.append(f"| `{sp}` | {labels[key]} | {fixed_s} | {vals} | {red} |")

    # Snapshot stride overhead table (FP16 state, 5:1 vs all-MLA).
    lines.extend([
        "",
        f"### 5. Prefix-Cache State Snapshot Overhead, FP16 State ({SIMULATION_LABEL})",
        "",
        "Historical snapshots stored at multiples `C, 2C, ... < L` (`n_snaps = (L - 1) // C`) "
        "plus 1 live state; **analytical simulation, not hardware measurement**:",
        "",
        "| Architecture | Stride C | 4K (snaps / total / vs MLA) | 32K (snaps / total / vs MLA) | 128K (snaps / total / vs MLA) |",
        "|---|---:|---:|---:|---:|",
    ])
    snap_rows = build_analytical_scaling_table(
        n_layers=SCALING_N_LAYERS,
        context_lengths=(4096, 32768, 131072),
        state_precisions=("fp16",),
        snapshot_strides=SCALING_SNAPSHOT_STRIDES,
    )
    snap_map: dict[tuple[str, int | None, int], AnalyticalScalingRow] = {
        (r.arch_key, r.snapshot_stride, r.seq_len): r for r in snap_rows
    }
    for key in ("hybrid_5_1_gdn_mla", "hybrid_7_1_gdn_mla", "gdn_pure"):
        label = snap_map[(key, None, 4096)].label
        for stride in SCALING_SNAPSHOT_STRIDES:
            s_lbl = "inf" if stride is None else str(stride)
            cells = []
            for ctx in (4096, 32768, 131072):
                rr = snap_map[(key, stride, ctx)]
                cells.append(
                    f"{rr.n_historical_snapshots} / {_fmt_bytes(rr.total_bytes)} / {rr.reduction_vs_all_mla:.2f}x"
                )
            lines.append(f"| {label} | `{s_lbl}` | " + " | ".join(cells) + " |")

    # Batch concurrency across H200, RTX A6000, M4 Max.
    lines.extend([
        "",
        f"### 6. Simulated Max Concurrent Batch Size ({SIMULATION_LABEL})",
        "",
        f"Assumes 48L FP8 weights `{SCALING_FP8_WEIGHTS_GB:.1f} GB` + device OS/runtime overhead "
        f"(`H200`: `141 GB` total, `4.0 GB` overhead; `RTX A6000`: `48 GB`, `1.7 GB`; "
        f"`M4 Max`: `128 GB`, `33.5 GB`). Note: **analytical simulation, not hardware measurement**:",
        "",
        "| Device | Architecture (FP16 state) | Snapshot C | 4K | 32K | 128K | 128K (50% H2O) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    for dev in ("h200", "rtx_a6000_48gb", "m4_max_128gb"):
        for key in ("mla_full", "hybrid_5_1_gdn_mla", "hybrid_7_1_gdn_mla"):
            arch = archs_fp16[key]
            strides = (None,) if key == "mla_full" else (None, 256)
            for stride in strides:
                s_lbl = "inf" if stride is None else str(stride)
                b4 = estimate_max_batch_with_snapshots(arch, 4096, device_key=dev, snapshot_stride=stride)
                b32 = estimate_max_batch_with_snapshots(arch, 32768, device_key=dev, snapshot_stride=stride)
                b128 = estimate_max_batch_with_snapshots(arch, 131072, device_key=dev, snapshot_stride=stride)
                b128_h2o = estimate_max_batch_with_snapshots(
                    arch, 131072, device_key=dev, snapshot_stride=stride, mla_retention_frac=0.5
                )
                lines.append(
                    f"| `{dev}` | {arch.label} | `{s_lbl}` | {b4} | {b32} | {b128} | {b128_h2o} |"
                )

    return "\n".join(lines)


if __name__ == "__main__":
    print(run_benchmark())
