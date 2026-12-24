"""Entropy- & Head-Importance-Guided Dynamic KV Bitwidth Allocator (Wave-2).

Composes Wave-1 modules without duplicating quantization or RoPE primitives:
- ``kv_lowbit.py``: ``quantize_fp8_kv`` / ``dequantize_fp8_kv``,
  ``quantize_groupwise_asymmetric`` / ``dequantize_groupwise_asymmetric``,
  ``make_rademacher_signs``, ``randomized_hadamard_rotate`` / ``unrotate``,
  ``_attention_ref``, ``_sqnr_db``.
- ``nvfp4.py``: ``quantize_nvfp4`` / ``dequantize_nvfp4``, ``NVFP4Tensor``.
- ``fp8_kv.py``: ``quantize_fp8`` / ``dequantize_fp8``, ``_cosine_similarity``,
  ``_decode_mla_absorbed``.
- ``kv_eviction.py``: ``_reduce_token_scores`` for heavy-hitter importance.
- ``mla_kv.py``: ``apply_rope`` and ``MLAAttention`` for pre-/post-RoPE and
  decoupled ``k_r`` safety checks.
- ``hw_sim.py``: ``MODEL_PRESETS`` for analytical KV memory scaling.

DISCLAIMER:
    Attention fidelity metrics (cosine similarity, logit error, SQNR, relative
    L2 error) are real CPU PyTorch measurements on deterministic synthetic
    multi-role heads. Memory-scaling GiB/seq and bandwidth-saving projections
    are **analytical simulation, not hardware measurement**.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import platform
import random
import time
from typing import Any, Literal, Sequence

import torch
import torch.nn.functional as F

from inference_frontier.fp8_kv import (
    _cosine_similarity,
    _decode_mla_absorbed,
    dequantize_fp8,
    quantize_fp8,
)
from inference_frontier.hw_sim import MODEL_PRESETS
from inference_frontier.kv_eviction import _reduce_token_scores
from inference_frontier.kv_lowbit import (
    FP8KVTensor,
    Granularity,
    QuantizedKVGroupTensor,
    _attention_ref,
    _sqnr_db,
    dequantize_fp8_kv,
    dequantize_groupwise_asymmetric,
    make_rademacher_signs,
    quantize_fp8_kv,
    quantize_groupwise_asymmetric,
    randomized_hadamard_rotate,
    randomized_hadamard_unrotate,
)
from inference_frontier.mla_kv import MLAAttention, apply_rope
from inference_frontier.nvfp4 import NVFP4Tensor, dequantize_nvfp4, quantize_nvfp4

PrecisionTier = Literal["fp16", "fp8", "nvfp4", "kivi4", "kivi2"]
AllocationPolicy = Literal[
    "entropy_importance",
    "entropy_only",
    "random",
    "uniform_fp16",
    "uniform_fp8",
    "uniform_nvfp4",
    "uniform_kivi4",
    "uniform_kivi2",
]
HeadRole = Literal["retrieval", "entity", "streaming_diffuse", "streaming_local"]

ALL_TIERS: tuple[PrecisionTier, ...] = ("kivi2", "nvfp4", "kivi4", "fp8", "fp16")

# Nominal payload bit capacity used as SQNR-proportional utility in the
# multiple-choice knapsack allocator (no hand-tuned head-role thresholds).
TIER_UTILITY: dict[PrecisionTier, float] = {
    "kivi2": 2.0,
    "nvfp4": 4.0,
    "kivi4": 4.0,
    "fp8": 8.0,
    "fp16": 16.0,
}


@dataclass(frozen=True)
class HeadScore:
    """Per-KV-head-group attention entropy and heavy-hitter importance profile."""

    head_idx: int
    entropy_nats: float
    normalized_entropy: float
    distant_frac: float
    distant_sharpness: float
    heavy_hitter_share: float
    sensitivity: float


@dataclass(frozen=True)
class HeadAllocationPlan:
    """Exact bitwidth assignment and byte accounting across all KV head groups."""

    policy: str
    tiers: tuple[PrecisionTier, ...]
    target_bpe: float
    effective_bpe: float
    total_bytes: int
    sink_bytes: int
    payload_and_meta_bytes: int
    fp16_baseline_bytes: int
    compression_vs_fp16: float
    compression_vs_fp8: float
    num_sinks: int
    group_size: int
    residual_window: int
    nvfp4_block_size: int
    tier_counts: dict[str, int]


@dataclass
class QuantizedHeadKV:
    """Quantized KV storage for one KV head with optional FP16 sink tokens."""

    head_idx: int
    tier: PrecisionTier
    k_sinks_fp16: torch.Tensor  # (B, 1, n_sinks, D)
    v_sinks_fp16: torch.Tensor  # (B, 1, n_sinks, D)
    k_body: torch.Tensor | FP8KVTensor | NVFP4Tensor | QuantizedKVGroupTensor
    v_body: torch.Tensor | FP8KVTensor | NVFP4Tensor | QuantizedKVGroupTensor
    orig_shape: tuple[int, int, int, int]  # (B, 1, T, D)
    num_sinks: int
    k_signs: torch.Tensor | None = None
    v_signs: torch.Tensor | None = None

    def sink_bytes(self) -> int:
        return int(self.k_sinks_fp16.numel() * 2 + self.v_sinks_fp16.numel() * 2)

    def body_bytes(self) -> int:
        return _tensor_packed_bytes(self.k_body) + _tensor_packed_bytes(self.v_body)

    def total_bytes(self) -> int:
        return self.sink_bytes() + self.body_bytes()

    @property
    def effective_bpe(self) -> float:
        bsz, n_heads, seq_len, head_dim = self.orig_shape
        total_elems = 2 * bsz * n_heads * seq_len * head_dim
        if total_elems == 0:
            return 0.0
        return (self.total_bytes() * 8.0) / float(total_elems)


@dataclass
class MixedPrecisionKVCache:
    """Head-heterogeneous quantized KV cache backed by Wave-1 quantizer tensors."""

    heads: list[QuantizedHeadKV]
    plan: HeadAllocationPlan

    def sink_bytes(self) -> int:
        return sum(h.sink_bytes() for h in self.heads)

    def total_bytes(self) -> int:
        return sum(h.total_bytes() for h in self.heads)

    @property
    def effective_bpe(self) -> float:
        total_elems = 0
        for h in self.heads:
            bsz, n_heads, seq_len, head_dim = h.orig_shape
            total_elems += 2 * bsz * n_heads * seq_len * head_dim
        if total_elems == 0:
            return 0.0
        return (self.total_bytes() * 8.0) / float(total_elems)

    def dequantize(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Reconstruct ``(K_hat, V_hat)`` with shape ``(B, H_kv, T, D)``."""
        k_parts: list[torch.Tensor] = []
        v_parts: list[torch.Tensor] = []
        for h in self.heads:
            k_h, v_h = dequantize_head_kv(h)
            k_parts.append(k_h)
            v_parts.append(v_h)
        return torch.cat(k_parts, dim=1), torch.cat(v_parts, dim=1)


@dataclass(frozen=True)
class MultiRoleWorkload:
    """Synthetic multi-role KV workload with pre-RoPE K, post-RoPE K/Q, and needles."""

    q_rope: torch.Tensor  # (B, H_kv, Q, D)
    k_pre_rope: torch.Tensor  # (B, H_kv, T, D)
    k_rope: torch.Tensor  # (B, H_kv, T, D)
    v: torch.Tensor  # (B, H_kv, T, D)
    roles: tuple[HeadRole, ...]
    needle_heads: tuple[int, ...]
    needle_positions: dict[int, int]
    needle_values: dict[int, torch.Tensor]
    num_sinks: int
    positions: torch.Tensor


@dataclass(frozen=True)
class MixedEvalMetrics:
    """Attention fidelity and exact storage metrics for a bitwidth allocation."""

    label: str
    policy: str
    tier_summary: str
    effective_bpe: float
    compression_vs_fp16: float
    compression_vs_fp8: float
    output_cosine_sim: float
    needle_cosine_sim: float
    needle_to_v_cosine_sim: float
    streaming_cosine_sim: float
    needle_rel_l2: float
    max_needle_logit_error: float
    k_sqnr_db: float
    v_sqnr_db: float
    ce_proxy_kl: float
    total_bytes: int


def _validate_4d(x: torch.Tensor, name: str) -> tuple[int, int, int, int]:
    if x.ndim != 4:
        raise ValueError(f"{name} must be 4D (B, H, T, D), got {x.ndim}D")
    b, h, t, d = x.shape
    return int(b), int(h), int(t), int(d)


def nvfp4_packed_bytes(q: NVFP4Tensor) -> int:
    """Exact bit-packed storage bytes for an ``NVFP4Tensor`` including scales."""
    if q.orig_numel == 0:
        return 0
    # 4-bit E2M1 codes packed tightly + 1 B FP8 E4M3 scale/block + 4 B FP32 global scale.
    code_bytes = (int(q.indices.numel()) * 4 + 7) // 8
    block_scale_bytes = int(q.block_scales.numel())
    return code_bytes + block_scale_bytes + 4


def _tensor_packed_bytes(
    t: torch.Tensor | FP8KVTensor | NVFP4Tensor | QuantizedKVGroupTensor,
) -> int:
    if isinstance(t, (FP8KVTensor, QuantizedKVGroupTensor)):
        return t.packed_bytes()
    if isinstance(t, NVFP4Tensor):
        return nvfp4_packed_bytes(t)
    return int(t.numel()) * 2


def compute_head_packed_bytes(
    tier: PrecisionTier,
    seq_len: int,
    head_dim: int,
    batch_size: int = 1,
    num_sinks: int = 4,
    group_size: int = 64,
    residual_window: int = 0,
    nvfp4_block_size: int = 16,
    k_granularity: Granularity = "per_channel",
    v_granularity: Granularity = "per_token",
) -> tuple[int, int]:
    """Return exact ``(sink_bytes, body_bytes)`` for one KV head (K + V combined).

    Matches ``quantize_head_kv`` byte-for-byte including FP16 sinks, FP32 FP8
    scales, FP8 block + FP32 global NVFP4 scales, FP16 KIVI scale/zero-point
    pairs, and KIVI's streaming FP16 tail residual.
    """
    if tier not in ALL_TIERS:
        raise ValueError(f"Unsupported tier {tier!r}; expected one of {ALL_TIERS}")
    if seq_len < 0 or head_dim < 0 or batch_size < 0 or num_sinks < 0:
        raise ValueError("seq_len, head_dim, batch_size, and num_sinks must be >= 0")

    n_sinks = min(num_sinks, seq_len)
    body_len = seq_len - n_sinks
    sink_bytes = 2 * batch_size * n_sinks * head_dim * 2
    if body_len == 0 or head_dim == 0 or batch_size == 0:
        return sink_bytes, 0

    if tier == "fp16":
        body_bytes = 2 * batch_size * body_len * head_dim * 2
    elif tier == "fp8":
        # One FP32 per-tensor scale for K and one for V per head tensor.
        body_bytes = 2 * (batch_size * body_len * head_dim + 4)
    elif tier == "nvfp4":
        orig_numel = batch_size * body_len * head_dim
        num_blocks = (orig_numel + nvfp4_block_size - 1) // nvfp4_block_size
        code_bytes = (num_blocks * nvfp4_block_size * 4 + 7) // 8
        single_bytes = code_bytes + num_blocks + 4
        body_bytes = 2 * single_bytes
    else:
        bits = 4 if tier == "kivi4" else 2
        body_bytes = (
            _kivi_single_bytes(batch_size, body_len, head_dim, bits, group_size, residual_window, k_granularity)
            + _kivi_single_bytes(batch_size, body_len, head_dim, bits, group_size, residual_window, v_granularity)
        )
    return sink_bytes, body_bytes


def _kivi_single_bytes(
    batch_size: int,
    seq_len: int,
    head_dim: int,
    bits: int,
    group_size: int,
    residual_window: int,
    granularity: Granularity,
) -> int:
    base_res = min(residual_window, seq_len)
    prefix_len = seq_len - base_res
    if granularity == "per_channel":
        n_seq_groups = prefix_len // group_size
        quant_tokens = n_seq_groups * group_size
        n_groups = batch_size * n_seq_groups * head_dim
    else:
        quant_tokens = prefix_len
        n_dim_groups = (head_dim + group_size - 1) // group_size
        n_groups = batch_size * quant_tokens * n_dim_groups
    res_tokens = seq_len - quant_tokens
    code_bytes = (batch_size * quant_tokens * head_dim * bits + 7) // 8
    meta_bytes = n_groups * 4
    res_bytes = batch_size * res_tokens * head_dim * 2
    return code_bytes + meta_bytes + res_bytes


def _entropy_nats(probs: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    safe = probs.clamp_min(eps)
    return -(probs * safe.log()).sum(dim=-1)


def score_kv_heads(
    attn_probs: torch.Tensor,
    n_kv_heads: int | None = None,
    num_sinks: int = 4,
    residual_window: int = 0,
    top_k_heavy: int = 4,
    entropy_weight: float = 0.5,
    importance_weight: float = 0.5,
    v: torch.Tensor | None = None,
) -> list[HeadScore]:
    """Score each KV head group using attention entropy and heavy-hitter mass.

    Reuses ``kv_eviction._reduce_token_scores`` to aggregate per-key attention
    mass inside each GQA group, then measures sharpness and top-k heavy-hitter
    concentration strictly on the *quantized* body ``[num_sinks : T - R]`` so
    FP16 sink/residual tokens do not trigger false upgrades. For GQA groups,
    aggregates across sibling query heads via ``max`` (worst-case protection).
    """
    bsz, n_q_heads, _, seq_len = _validate_4d(attn_probs, "attn_probs")
    kv_heads = n_q_heads if n_kv_heads is None else n_kv_heads
    if kv_heads <= 0 or n_q_heads % kv_heads != 0:
        raise ValueError(f"n_q_heads ({n_q_heads}) must be divisible by n_kv_heads ({kv_heads})")
    if entropy_weight < 0.0 or importance_weight < 0.0:
        raise ValueError("entropy_weight and importance_weight must be >= 0")
    w_sum = entropy_weight + importance_weight
    if w_sum == 0.0:
        raise ValueError("At least one of entropy_weight or importance_weight must be > 0")
    if v is not None:
        vb, vh, vt, _ = _validate_4d(v, "v")
        if (vb, vh, vt) != (bsz, kv_heads, seq_len):
            raise ValueError(
                f"v shape prefix {(vb, vh, vt)} must match {(bsz, kv_heads, seq_len)}"
            )

    n_sinks = min(max(num_sinks, 0), seq_len)
    res_win = min(max(residual_window, 0), max(seq_len - n_sinks, 0))
    dist_end = seq_len - res_win
    dist_len = max(dist_end - n_sinks, 0)

    probs = attn_probs.detach().float()
    log_full = math.log(float(max(seq_len, 2)))
    log_dist = math.log(float(max(dist_len, 2)))
    gqa_rep = n_q_heads // kv_heads
    eps = 1e-12

    scores_out: list[HeadScore] = []
    for kvh in range(kv_heads):
        v_rel_weights: torch.Tensor | None = None
        if v is not None and dist_len > 0:
            v_norms = torch.linalg.vector_norm(v[:, kvh, n_sinks:dist_end, :].float(), dim=-1).mean(dim=0)
            mean_norm = float(v_norms.mean().item())
            if mean_norm > eps:
                v_rel_weights = v_norms / mean_norm

        best_score: HeadScore | None = None
        for rep in range(gqa_rep):
            qh = kvh * gqa_rep + rep
            p_h = probs[:, qh : qh + 1, :, :]  # (B, 1, Q, T)
            ent_full = float(_entropy_nats(p_h).mean().item())
            norm_ent = ent_full / log_full

            # Reuse Wave-1 token-score reducer to aggregate per-key attention mass.
            tok_mass = _reduce_token_scores(p_h, seq_len=seq_len, k_ndim=4)
            total_mass = float(tok_mass.sum().item())
            if total_mass <= eps or dist_len == 0:
                dist_frac = 0.0
                dist_sharp = 0.0
                hh_share = 0.0
            else:
                dist_tok = tok_mass[n_sinks:dist_end]
                dist_frac = float(dist_tok.sum().item() / total_mass)

                p_dist = p_h[..., n_sinks:dist_end]
                p_dist_sum = p_dist.sum(dim=-1, keepdim=True)
                has_mass = p_dist_sum.squeeze(-1) > eps
                if has_mass.any():
                    p_dist_norm = p_dist / p_dist_sum.clamp_min(eps)
                    ent_dist = _entropy_nats(p_dist_norm)[has_mass].mean().item()
                    dist_sharp = max(0.0, min(1.0, 1.0 - float(ent_dist) / log_dist))
                else:
                    dist_sharp = 0.0

                eff_dist_tok = dist_tok * v_rel_weights if v_rel_weights is not None else dist_tok
                eff_total = float(total_mass)
                if v_rel_weights is not None:
                    eff_total = float((tok_mass.sum() - dist_tok.sum() + eff_dist_tok.sum()).item())
                k_eff = min(max(top_k_heavy, 1), dist_len)
                hh_mass = float(torch.topk(eff_dist_tok, k=k_eff, largest=True).values.sum().item())
                hh_share = max(0.0, min(1.0, hh_mass / max(eff_total, eps)))

            sens = dist_frac * (
                (entropy_weight * dist_sharp + importance_weight * hh_share) / w_sum
            )
            cand = HeadScore(
                head_idx=kvh,
                entropy_nats=ent_full,
                normalized_entropy=norm_ent,
                distant_frac=dist_frac,
                distant_sharpness=dist_sharp,
                heavy_hitter_share=hh_share,
                sensitivity=sens,
            )
            if best_score is None or cand.sensitivity > best_score.sensitivity:
                best_score = cand

        assert best_score is not None
        scores_out.append(best_score)
    return scores_out


def _build_plan(
    policy: str,
    assigned: list[PrecisionTier],
    target_bpe: float,
    seq_len: int,
    head_dim: int,
    batch_size: int,
    num_sinks: int,
    group_size: int,
    residual_window: int,
    nvfp4_block_size: int,
    k_granularity: Granularity,
    v_granularity: Granularity,
) -> HeadAllocationPlan:
    n_heads = len(assigned)
    sink_total = 0
    body_total = 0
    tier_counts: dict[str, int] = {}
    for tier in assigned:
        sb, bb = compute_head_packed_bytes(
            tier=tier,
            seq_len=seq_len,
            head_dim=head_dim,
            batch_size=batch_size,
            num_sinks=num_sinks,
            group_size=group_size,
            residual_window=residual_window,
            nvfp4_block_size=nvfp4_block_size,
            k_granularity=k_granularity,
            v_granularity=v_granularity,
        )
        sink_total += sb
        body_total += bb
        tier_counts[tier] = tier_counts.get(tier, 0) + 1

    total_bytes = sink_total + body_total
    total_elems = 2 * batch_size * n_heads * seq_len * head_dim
    eff_bpe = (total_bytes * 8.0) / float(total_elems) if total_elems > 0 else 0.0
    fp16_bytes = total_elems * 2
    fp8_bytes = 2 * n_heads * (batch_size * seq_len * head_dim + 4)
    return HeadAllocationPlan(
        policy=policy,
        tiers=tuple(assigned),
        target_bpe=float(target_bpe),
        effective_bpe=eff_bpe,
        total_bytes=total_bytes,
        sink_bytes=sink_total,
        payload_and_meta_bytes=body_total,
        fp16_baseline_bytes=fp16_bytes,
        compression_vs_fp16=fp16_bytes / float(max(total_bytes, 1)),
        compression_vs_fp8=fp8_bytes / float(max(total_bytes, 1)),
        num_sinks=num_sinks,
        group_size=group_size,
        residual_window=residual_window,
        nvfp4_block_size=nvfp4_block_size,
        tier_counts=tier_counts,
    )


def allocate_head_bitwidths(
    head_scores: Sequence[HeadScore],
    target_bpe: float,
    seq_len: int,
    head_dim: int,
    batch_size: int = 1,
    num_sinks: int = 4,
    group_size: int = 64,
    residual_window: int = 0,
    nvfp4_block_size: int = 16,
    tiers: Sequence[PrecisionTier] = ("kivi2", "nvfp4", "fp8"),
    policy: AllocationPolicy = "entropy_importance",
    k_granularity: Granularity = "per_channel",
    v_granularity: Granularity = "per_token",
    seed: int = 0,
    reference_plan: HeadAllocationPlan | None = None,
) -> HeadAllocationPlan:
    """Allocate a precision tier to each KV head within ``target_bpe`` (exact bytes).

    Uses greedy multiple-choice knapsack (MCKP) over all upward tier jumps
    ranked by ``priority_h * (utility(t') - utility(t)) / (bytes(t') - bytes(t))``.
    Checking direct jumps (not only adjacent tiers) handles non-convex metadata
    overhead such as ``fp8`` (0.001 bpe metadata) vs. ``nvfp4``/``kivi`` (0.5 bpe).
    """
    n_heads = len(head_scores)
    if n_heads == 0:
        raise ValueError("head_scores must be non-empty")
    if len(tiers) == 0:
        raise ValueError("tiers must be non-empty")

    uniform_map: dict[str, PrecisionTier] = {
        "uniform_fp16": "fp16",
        "uniform_fp8": "fp8",
        "uniform_nvfp4": "nvfp4",
        "uniform_kivi4": "kivi4",
        "uniform_kivi2": "kivi2",
    }
    if policy in uniform_map:
        ut = uniform_map[policy]
        return _build_plan(
            policy=policy,
            assigned=[ut] * n_heads,
            target_bpe=target_bpe,
            seq_len=seq_len,
            head_dim=head_dim,
            batch_size=batch_size,
            num_sinks=num_sinks,
            group_size=group_size,
            residual_window=residual_window,
            nvfp4_block_size=nvfp4_block_size,
            k_granularity=k_granularity,
            v_granularity=v_granularity,
        )

    if policy == "random":
        rng = random.Random(seed)
        if reference_plan is not None:
            if len(reference_plan.tiers) != n_heads:
                raise ValueError("reference_plan head count must match head_scores")
            assigned = list(reference_plan.tiers)
            rng.shuffle(assigned)
            return _build_plan(
                policy=policy,
                assigned=assigned,
                target_bpe=reference_plan.target_bpe,
                seq_len=seq_len,
                head_dim=head_dim,
                batch_size=batch_size,
                num_sinks=num_sinks,
                group_size=group_size,
                residual_window=residual_window,
                nvfp4_block_size=nvfp4_block_size,
                k_granularity=k_granularity,
                v_granularity=v_granularity,
            )
        priorities = [rng.random() + 1e-6 for _ in range(n_heads)]
    elif policy == "entropy_only":
        priorities = [max(0.0, 1.0 - hs.normalized_entropy) for hs in head_scores]
    elif policy == "entropy_importance":
        priorities = [max(0.0, hs.sensitivity) for hs in head_scores]
    else:
        raise ValueError(f"Unsupported allocation policy: {policy!r}")

    ordered_tiers = sorted(set(tiers), key=lambda t: (TIER_UTILITY[t], tiers.index(t)))
    tier_bytes: dict[PrecisionTier, int] = {}
    for t in ordered_tiers:
        sb, bb = compute_head_packed_bytes(
            tier=t,
            seq_len=seq_len,
            head_dim=head_dim,
            batch_size=batch_size,
            num_sinks=num_sinks,
            group_size=group_size,
            residual_window=residual_window,
            nvfp4_block_size=nvfp4_block_size,
            k_granularity=k_granularity,
            v_granularity=v_granularity,
        )
        tier_bytes[t] = sb + bb

    base_tier = ordered_tiers[0]
    assigned = [base_tier] * n_heads
    cur_bytes = tier_bytes[base_tier] * n_heads
    total_elems = 2 * batch_size * n_heads * seq_len * head_dim
    budget_bytes = int(math.floor(target_bpe * total_elems / 8.0))
    if cur_bytes > budget_bytes:
        min_bpe = (cur_bytes * 8.0) / float(max(total_elems, 1))
        raise ValueError(
            f"target_bpe={target_bpe:.3f} is below minimum achievable {min_bpe:.3f} bpe "
            f"for base tier {base_tier!r} with num_sinks={num_sinks}, seq_len={seq_len}"
        )

    # Greedy MCKP: upgrade whichever (head, higher_tier) maximizes priority * dU / dBytes.
    while True:
        remaining = budget_bytes - cur_bytes
        best_ratio = -1.0
        best_choice: tuple[int, PrecisionTier, int] | None = None
        for idx in range(n_heads):
            cur_t = assigned[idx]
            cur_u = TIER_UTILITY[cur_t]
            cur_b = tier_bytes[cur_t]
            pri = priorities[idx]
            for cand_t in ordered_tiers:
                du = TIER_UTILITY[cand_t] - cur_u
                db = tier_bytes[cand_t] - cur_b
                if du <= 0.0 or db <= 0 or db > remaining:
                    continue
                ratio = (pri * du) / float(db)
                if ratio > best_ratio:
                    best_ratio = ratio
                    best_choice = (idx, cand_t, db)
        if best_choice is None:
            break
        idx, cand_t, db = best_choice
        assigned[idx] = cand_t
        cur_bytes += db

    return _build_plan(
        policy=policy,
        assigned=assigned,
        target_bpe=target_bpe,
        seq_len=seq_len,
        head_dim=head_dim,
        batch_size=batch_size,
        num_sinks=num_sinks,
        group_size=group_size,
        residual_window=residual_window,
        nvfp4_block_size=nvfp4_block_size,
        k_granularity=k_granularity,
        v_granularity=v_granularity,
    )


def _quantize_single_body(
    t: torch.Tensor,
    tier: PrecisionTier,
    group_size: int,
    residual_window: int,
    nvfp4_block_size: int,
    granularity: Granularity,
    rademacher_signs: torch.Tensor | None = None,
) -> torch.Tensor | FP8KVTensor | NVFP4Tensor | QuantizedKVGroupTensor:
    if t.shape[2] == 0:
        return t.to(dtype=torch.float16)
    x = t
    if rademacher_signs is not None and tier in ("kivi4", "kivi2"):
        x = randomized_hadamard_rotate(t, rademacher_signs).to(dtype=t.dtype)

    if tier == "fp16":
        return x.to(dtype=torch.float16)
    if tier == "fp8":
        return quantize_fp8_kv(x, per_token=False)
    if tier == "nvfp4":
        return quantize_nvfp4(x, block_size=nvfp4_block_size)
    bits = 4 if tier == "kivi4" else 2
    return quantize_groupwise_asymmetric(
        x,
        bits=bits,
        group_size=group_size,
        granularity=granularity,
        residual_window=residual_window,
    )


def _dequantize_single_body(
    q: torch.Tensor | FP8KVTensor | NVFP4Tensor | QuantizedKVGroupTensor,
    orig_dtype: torch.dtype,
    rademacher_signs: torch.Tensor | None = None,
) -> torch.Tensor:
    if isinstance(q, FP8KVTensor):
        out = dequantize_fp8_kv(q)
    elif isinstance(q, NVFP4Tensor):
        out = dequantize_nvfp4(q)
    elif isinstance(q, QuantizedKVGroupTensor):
        out = dequantize_groupwise_asymmetric(q)
    else:
        out = q.to(dtype=orig_dtype)
    if rademacher_signs is not None and out.shape[2] > 0:
        out = randomized_hadamard_unrotate(out, rademacher_signs).to(dtype=orig_dtype)
    return out


def quantize_mixed_kv(
    k: torch.Tensor,
    v: torch.Tensor,
    plan: HeadAllocationPlan,
    k_granularity: Granularity = "per_channel",
    v_granularity: Granularity = "per_token",
    use_rademacher: bool = False,
    rht_seed: int = 12345,
) -> MixedPrecisionKVCache:
    """Quantize ``(K, V)`` head-by-head according to ``plan``, keeping sinks in FP16."""
    kb, kh, kt, kd = _validate_4d(k, "k")
    vb, vh, vt, vd = _validate_4d(v, "v")
    if (kb, kh, kt, kd) != (vb, vh, vt, vd):
        raise ValueError(f"k shape {tuple(k.shape)} must match v shape {tuple(v.shape)}")
    if len(plan.tiers) != kh:
        raise ValueError(f"plan has {len(plan.tiers)} heads, got {kh}")

    n_sinks = min(plan.num_sinks, kt)
    k_signs = make_rademacher_signs(kd, seed=rht_seed, device=k.device) if use_rademacher else None
    v_signs = make_rademacher_signs(kd, seed=rht_seed + 1, device=v.device) if use_rademacher else None

    heads: list[QuantizedHeadKV] = []
    for h_idx, tier in enumerate(plan.tiers):
        k_h = k[:, h_idx : h_idx + 1, :, :]
        v_h = v[:, h_idx : h_idx + 1, :, :]
        k_sink = k_h[:, :, :n_sinks, :].to(dtype=torch.float16)
        v_sink = v_h[:, :, :n_sinks, :].to(dtype=torch.float16)
        k_body = _quantize_single_body(
            k_h[:, :, n_sinks:, :],
            tier=tier,
            group_size=plan.group_size,
            residual_window=plan.residual_window,
            nvfp4_block_size=plan.nvfp4_block_size,
            granularity=k_granularity,
            rademacher_signs=k_signs if tier in ("kivi4", "kivi2") else None,
        )
        v_body = _quantize_single_body(
            v_h[:, :, n_sinks:, :],
            tier=tier,
            group_size=plan.group_size,
            residual_window=plan.residual_window,
            nvfp4_block_size=plan.nvfp4_block_size,
            granularity=v_granularity,
            rademacher_signs=v_signs if tier in ("kivi4", "kivi2") else None,
        )
        heads.append(
            QuantizedHeadKV(
                head_idx=h_idx,
                tier=tier,
                k_sinks_fp16=k_sink,
                v_sinks_fp16=v_sink,
                k_body=k_body,
                v_body=v_body,
                orig_shape=(kb, 1, kt, kd),
                num_sinks=n_sinks,
                k_signs=k_signs if (use_rademacher and tier in ("kivi4", "kivi2")) else None,
                v_signs=v_signs if (use_rademacher and tier in ("kivi4", "kivi2")) else None,
            )
        )
    return MixedPrecisionKVCache(heads=heads, plan=plan)


def dequantize_head_kv(qh: QuantizedHeadKV) -> tuple[torch.Tensor, torch.Tensor]:
    """Dequantize a single ``QuantizedHeadKV`` back to its original dtype and shape."""
    if isinstance(qh.k_body, (FP8KVTensor, NVFP4Tensor, QuantizedKVGroupTensor)):
        orig_dtype = qh.k_body.orig_dtype
    else:
        orig_dtype = qh.k_sinks_fp16.dtype
    k_b = _dequantize_single_body(qh.k_body, orig_dtype, qh.k_signs)
    v_b = _dequantize_single_body(qh.v_body, orig_dtype, qh.v_signs)
    if qh.num_sinks > 0:
        k_s = qh.k_sinks_fp16.to(dtype=orig_dtype)
        v_s = qh.v_sinks_fp16.to(dtype=orig_dtype)
        return torch.cat((k_s, k_b), dim=2), torch.cat((v_s, v_b), dim=2)
    return k_b, v_b


def generate_multirole_kv_workload(
    batch_size: int = 1,
    n_kv_heads: int = 8,
    seq_len: int = 516,
    n_queries: int = 16,
    head_dim: int = 64,
    num_sinks: int = 4,
    k_outlier_channels: int = 4,
    k_outlier_bias: float = 8.0,
    k_outlier_std: float = 1.5,
    v_spike_frac: float = 0.025,
    v_spike_scale: float = 5.0,
    seed: int = 7,
) -> MultiRoleWorkload:
    """Generate a synthetic 8-head (or custom) multi-role KV workload with RoPE.

    Default role layout interleaves roles across head indices so the allocator
    cannot rely on head ordering:
      - 2 ``retrieval`` heads (sharp distant needle + sink mass)
      - 2 ``entity`` heads (moderate multi-entity mid-context concentration)
      - 2 ``streaming_diffuse`` heads (high-entropy uniform attention)
      - 2 ``streaming_local`` heads (recent-window attention)

    All heads carry persistent pre-RoPE channel-wise K outliers, sparse
    token-wise V spikes, and elevated FP16 sink tokens.
    """
    if head_dim % 2 != 0:
        raise ValueError(f"head_dim must be even for RoPE, got {head_dim}")
    if seq_len <= num_sinks + 16:
        raise ValueError(f"seq_len ({seq_len}) must exceed num_sinks + 16 ({num_sinks + 16})")

    base_roles: tuple[HeadRole, ...] = (
        "retrieval",
        "streaming_diffuse",
        "entity",
        "streaming_local",
        "retrieval",
        "streaming_diffuse",
        "entity",
        "streaming_local",
    )
    roles = tuple(base_roles[i % len(base_roles)] for i in range(n_kv_heads))
    gen = torch.Generator().manual_seed(seed)

    k_pre = torch.randn((batch_size, n_kv_heads, seq_len, head_dim), generator=gen, dtype=torch.float32) * 0.5
    v = torch.randn((batch_size, n_kv_heads, seq_len, head_dim), generator=gen, dtype=torch.float32) * 0.5

    # Persistent pre-RoPE channel-wise K outliers across all roles.
    for b in range(batch_size):
        for h in range(n_kv_heads):
            ch_idx = torch.randperm(head_dim, generator=gen)[:k_outlier_channels]
            signs = (torch.randint(0, 2, (k_outlier_channels,), generator=gen) * 2 - 1).float()
            mag = k_outlier_bias * (0.75 + 0.5 * torch.rand(k_outlier_channels, generator=gen))
            k_pre[b, h, :, ch_idx] = (
                k_pre[b, h, :, ch_idx] * k_outlier_std + (signs * mag).unsqueeze(0)
            )

    # Sparse token-wise V spikes plus elevated sink tokens.
    n_spikes = max(1, int(round(seq_len * v_spike_frac)))
    for b in range(batch_size):
        for h in range(n_kv_heads):
            spike_pos = torch.randperm(seq_len - num_sinks, generator=gen)[:n_spikes] + num_sinks
            sink_pos = torch.arange(min(num_sinks, seq_len))
            all_pos = torch.unique(torch.cat((sink_pos, spike_pos)))
            tok_bias = torch.randn((all_pos.numel(), 1), generator=gen) * (0.25 * v_spike_scale)
            v[b, h, all_pos, :] = v[b, h, all_pos, :] * v_spike_scale + tok_bias

    # Boost sink keys slightly in pre-RoPE space so sinks attract baseline mass.
    if num_sinks > 0:
        sink_dir = F.normalize(torch.randn((batch_size, n_kv_heads, 1, head_dim), generator=gen), dim=-1)
        k_pre[:, :, :num_sinks, :] = k_pre[:, :, :num_sinks, :] + 3.0 * sink_dir

    positions = torch.arange(seq_len, dtype=torch.float32)
    q_rope = torch.randn((batch_size, n_kv_heads, n_queries, head_dim), generator=gen, dtype=torch.float32) * 0.5

    needle_heads: list[int] = []
    needle_positions: dict[int, int] = {}
    needle_values: dict[int, torch.Tensor] = {}

    body_len = seq_len - num_sinks
    k_rope_tmp = apply_rope(k_pre, positions=positions)
    for h, role in enumerate(roles):
        if role == "retrieval":
            # Place needle away from sinks and trailing window (matches mid-context retrieval).
            frac = 0.27 if len(needle_heads) % 2 == 0 else 0.64
            pos = num_sinks + int(frac * body_len)
            needle_heads.append(h)
            needle_positions[h] = pos
            # Distinct needle key component in non-outlier direction so attention locks sharply.
            k_mean = k_pre[0, h, num_sinks:, :].mean(dim=0)
            needle_k = torch.randn(head_dim, generator=gen)
            needle_k = needle_k - (needle_k @ F.normalize(k_mean, dim=0)) * F.normalize(k_mean, dim=0)
            needle_k = F.normalize(needle_k, dim=0) * 6.0
            k_pre[:, h, pos, :] = k_pre[:, h, pos, :] + needle_k
            # Distinct needle value vector amplified slightly to reflect salient retrieval.
            nv = F.normalize(torch.randn(head_dim, generator=gen), dim=0) * 6.0
            v[:, h, pos, :] = nv
            needle_values[h] = nv.to(dtype=torch.float16)
            # Re-RoPE needle key and align queries directly to it.
            k_target_full = apply_rope(k_pre[0:1, h : h + 1, :, :], positions=positions)[0, 0, pos]
            k_target = F.normalize(k_target_full, dim=0)
            for qi in range(n_queries):
                q_rope[:, h, qi, :] = 0.15 * q_rope[:, h, qi, :] + 14.0 * k_target
        elif role == "entity":
            # Moderate concentration across 8 spread-out entity positions.
            n_ent = min(8, max(2, body_len // 32))
            ent_idx = torch.linspace(
                num_sinks + 8, seq_len - 16, steps=n_ent
            ).round().long()
            for qi in range(n_queries):
                t_idx = int(ent_idx[qi % n_ent].item())
                k_target = F.normalize(k_rope_tmp[0, h, t_idx], dim=0)
                q_rope[:, h, qi, :] = 0.35 * q_rope[:, h, qi, :] + 7.0 * k_target
        elif role == "streaming_local":
            # Local streaming queries attend weakly across the recent 64 tokens.
            win = min(64, body_len)
            for qi in range(n_queries):
                t_idx = seq_len - 1 - (qi * 3) % win
                k_target = F.normalize(k_rope_tmp[0, h, t_idx], dim=0)
                q_rope[:, h, qi, :] = 0.7 * q_rope[:, h, qi, :] + 2.5 * k_target
        else:
            # Diffuse high-entropy head: keep queries weakly scaled.
            q_rope[:, h, :, :] *= 0.6

    # Recompute exact RoPE keys in FP16 round-trip consistency.
    k_pre_fp16 = k_pre.to(dtype=torch.float16)
    k_rope_fp16 = apply_rope(k_pre_fp16.float(), positions=positions).to(dtype=torch.float16)
    return MultiRoleWorkload(
        q_rope=q_rope.to(dtype=torch.float16),
        k_pre_rope=k_pre_fp16,
        k_rope=k_rope_fp16,
        v=v.to(dtype=torch.float16),
        roles=roles,
        needle_heads=tuple(needle_heads),
        needle_positions=needle_positions,
        needle_values=needle_values,
        num_sinks=num_sinks,
        positions=positions,
    )


def _kl_softmax(logits_ref: torch.Tensor, logits_hat: torch.Tensor) -> float:
    p_ref = F.softmax(logits_ref.float(), dim=-1)
    log_p_ref = F.log_softmax(logits_ref.float(), dim=-1)
    log_p_hat = F.log_softmax(logits_hat.float(), dim=-1)
    return float((p_ref * (log_p_ref - log_p_hat)).sum(dim=-1).mean().item())


def evaluate_mixed_kv_policy(
    workload: MultiRoleWorkload,
    plan: HeadAllocationPlan,
    label: str,
    quantize_pre_rope: bool = True,
    k_granularity: Granularity = "per_channel",
    v_granularity: Granularity = "per_token",
    use_rademacher: bool = False,
) -> MixedEvalMetrics:
    """Quantize a multi-role workload under ``plan`` and measure real CPU attention error."""
    k_ref = workload.k_rope
    v_ref = workload.v
    logits_ref, out_ref = _attention_ref(workload.q_rope, k_ref, v_ref)

    k_in = workload.k_pre_rope if quantize_pre_rope else workload.k_rope
    cache = quantize_mixed_kv(
        k=k_in,
        v=v_ref,
        plan=plan,
        k_granularity=k_granularity,
        v_granularity=v_granularity,
        use_rademacher=use_rademacher,
    )
    k_hat_raw, v_hat = cache.dequantize()
    k_hat = (
        apply_rope(k_hat_raw.float(), positions=workload.positions).to(dtype=k_ref.dtype)
        if quantize_pre_rope
        else k_hat_raw
    )
    logits_hat, out_hat = _attention_ref(workload.q_rope, k_hat, v_hat)

    head_dim = k_ref.shape[-1]
    out_cos = float(
        F.cosine_similarity(
            out_ref.reshape(-1, head_dim).float(),
            out_hat.reshape(-1, head_dim).float(),
            dim=-1,
        ).mean().item()
    )

    n_heads = list(workload.needle_heads)
    if n_heads:
        nr = out_ref[:, n_heads, :, :].float()
        nh = out_hat[:, n_heads, :, :].float()
        needle_cos = float(
            F.cosine_similarity(nr.reshape(-1, head_dim), nh.reshape(-1, head_dim), dim=-1).mean().item()
        )
        ref_norm = float(torch.linalg.vector_norm(nr).item())
        needle_rel_l2 = float(torch.linalg.vector_norm(nh - nr).item()) / max(ref_norm, 1e-12)
        max_needle_logit = float(
            (logits_ref[:, n_heads] - logits_hat[:, n_heads]).abs().max().item()
        )
        nv_sims: list[float] = []
        for h in n_heads:
            nv = workload.needle_values[h].float()
            out_h = out_hat[:, h, :, :].float().reshape(-1, head_dim)
            nv_sims.append(float(F.cosine_similarity(out_h, nv.unsqueeze(0).expand_as(out_h), dim=-1).mean().item()))
        needle_to_v = sum(nv_sims) / len(nv_sims)
    else:
        needle_cos = out_cos
        needle_rel_l2 = 0.0
        max_needle_logit = 0.0
        needle_to_v = 0.0

    stream_heads = [i for i, r in enumerate(workload.roles) if r.startswith("streaming")]
    if stream_heads:
        sr = out_ref[:, stream_heads, :, :].float()
        sh = out_hat[:, stream_heads, :, :].float()
        stream_cos = float(
            F.cosine_similarity(sr.reshape(-1, head_dim), sh.reshape(-1, head_dim), dim=-1).mean().item()
        )
    else:
        stream_cos = out_cos

    tier_summary = ", ".join(
        f"{cnt} {t}" for t, cnt in sorted(plan.tier_counts.items(), key=lambda kv: -TIER_UTILITY[kv[0]])  # type: ignore[arg-type]
    )
    total_b = cache.total_bytes()
    total_elems = 2 * k_ref.numel()
    eff_bpe = (total_b * 8.0) / float(total_elems)
    fp8_bytes = 2 * k_ref.shape[1] * (k_ref.shape[0] * k_ref.shape[2] * head_dim + 4)

    return MixedEvalMetrics(
        label=label,
        policy=plan.policy,
        tier_summary=tier_summary,
        effective_bpe=eff_bpe,
        compression_vs_fp16=(total_elems * 2.0) / float(max(total_b, 1)),
        compression_vs_fp8=float(fp8_bytes) / float(max(total_b, 1)),
        output_cosine_sim=out_cos,
        needle_cosine_sim=needle_cos,
        needle_to_v_cosine_sim=needle_to_v,
        streaming_cosine_sim=stream_cos,
        needle_rel_l2=needle_rel_l2,
        max_needle_logit_error=max_needle_logit,
        k_sqnr_db=_sqnr_db(k_ref, k_hat),
        v_sqnr_db=_sqnr_db(v_ref, v_hat),
        ce_proxy_kl=_kl_softmax(logits_ref, logits_hat),
        total_bytes=total_bytes_check(total_b, plan.total_bytes),
    )


def total_bytes_check(actual_bytes: int, planned_bytes: int) -> int:
    if actual_bytes != planned_bytes:
        raise AssertionError(
            f"Quantized byte count ({actual_bytes}) diverged from planned ({planned_bytes})"
        )
    return actual_bytes


def evaluate_uniform_fp8_ieee(workload: MultiRoleWorkload) -> dict[str, float]:
    """Cross-check uniform FP8 E4M3fn using ``fp8_kv.quantize_fp8`` (IEEE RNE, per_head)."""
    k_q = quantize_fp8(workload.k_pre_rope, fmt="e4m3", scale_mode="per_head", head_dim=1, token_dim=2)
    v_q = quantize_fp8(workload.v, fmt="e4m3", scale_mode="per_head", head_dim=1, token_dim=2)
    k_hat = apply_rope(dequantize_fp8(k_q).float(), positions=workload.positions).to(dtype=workload.k_rope.dtype)
    v_hat = dequantize_fp8(v_q)
    logits_ref, out_ref = _attention_ref(workload.q_rope, workload.k_rope, workload.v)
    logits_hat, out_hat = _attention_ref(workload.q_rope, k_hat, v_hat)
    head_dim = workload.k_rope.shape[-1]
    nh = list(workload.needle_heads)
    total_bytes = k_q.total_bytes + v_q.total_bytes
    eff_bpe = (total_bytes * 8.0) / float(2 * workload.k_rope.numel())
    out_cos = float(
        F.cosine_similarity(
            out_ref.reshape(-1, head_dim).float(),
            out_hat.reshape(-1, head_dim).float(),
            dim=-1,
        ).mean().item()
    )
    needle_cos = float(
        F.cosine_similarity(
            out_ref[:, nh].reshape(-1, head_dim).float(),
            out_hat[:, nh].reshape(-1, head_dim).float(),
            dim=-1,
        ).mean().item()
    )
    return {
        "effective_bpe": eff_bpe,
        "output_cosine_sim": out_cos,
        "needle_cosine_sim": needle_cos,
        "global_output_cosine_sim": _cosine_similarity(out_ref, out_hat),
        "max_needle_logit_error": float((logits_ref[:, nh] - logits_hat[:, nh]).abs().max().item()),
    }


def check_mla_kr_safety(
    seq_len: int = 260,
    kr_tier: PrecisionTier = "fp8",
    c_kv_tier: PrecisionTier = "kivi2",
    group_size: int = 64,
    num_sinks: int = 4,
    seed: int = 19,
) -> dict[str, float]:
    """Check precision sensitivity of MLA's decoupled shared RoPE key ``k_r``.

    Reuses ``mla_kv.MLAAttention`` and ``fp8_kv._decode_mla_absorbed`` to test
    keeping ``k_r`` at ``kr_tier`` while compressing the latent ``c_kv`` at
    ``c_kv_tier`` (protecting the shared positional key across all heads).
    """
    torch.manual_seed(seed)
    mla = MLAAttention(
        d_model=128,
        n_heads=8,
        kv_lora_rank=64,
        qk_nope_head_dim=16,
        qk_rope_head_dim=16,
        v_head_dim=16,
    )
    with torch.no_grad():
        x = torch.randn(1, seq_len, 128)
        # Inject mild channel outlier into latent c_kv and sink spike into initial tokens.
        x[:, :num_sinks, :] *= 4.0
        pos = torch.arange(seq_len)
        c_kv, k_r = mla.compress_kv(x, positions=pos)
        q_nope, q_rope = mla._project_q(x[:, -8:, :], positions=pos[-8:])
        w_uk = mla.w_uk.weight.view(mla.n_heads, mla.qk_nope_head_dim, mla.kv_lora_rank)
        w_uv = mla.w_uv.weight.view(mla.n_heads, mla.v_head_dim, mla.kv_lora_rank)
        q_abs = torch.einsum("bhtd,hdr->bhtr", q_nope, w_uk)

        l_ref, o_ref = _decode_mla_absorbed(q_abs, q_rope, c_kv, k_r, w_uv, mla.scale)

        def _q3d(t: torch.Tensor, tier: PrecisionTier, gran: Granularity) -> tuple[torch.Tensor, int]:
            t4 = t.unsqueeze(1)  # (B, 1, T, D)
            n_s = min(num_sinks, t4.shape[2])
            s = t4[:, :, :n_s, :].to(dtype=torch.float16)
            qb = _quantize_single_body(
                t4[:, :, n_s:, :],
                tier=tier,
                group_size=group_size,
                residual_window=0,
                nvfp4_block_size=16,
                granularity=gran,
            )
            b_bytes = s.numel() * 2 + _tensor_packed_bytes(qb)
            rec = _dequantize_single_body(qb, t4.dtype)
            full = torch.cat((s.to(dtype=t4.dtype), rec), dim=2) if n_s > 0 else rec
            return full.squeeze(1), b_bytes

        c_hat, c_bytes = _q3d(c_kv, c_kv_tier, "per_channel")
        r_hat, r_bytes = _q3d(k_r, kr_tier, "per_channel")
        l_hat, o_hat = _decode_mla_absorbed(q_abs, q_rope, c_hat, r_hat, w_uv, mla.scale)
        total_elems = c_kv.numel() + k_r.numel()
        return {
            "effective_bpe": ((c_bytes + r_bytes) * 8.0) / float(total_elems),
            "output_cosine_sim": _cosine_similarity(o_ref, o_hat),
            "max_logit_error": float((l_ref - l_hat).abs().max().item()),
            "kr_sqnr_db": _sqnr_db(k_r, r_hat),
        }


def estimate_kv_memory_scaling(
    model_key: str = "llama3_70b",
    context_lengths: Sequence[int] = (4096, 32768, 131072),
    num_sinks: int = 4,
    group_size: int = 64,
    residual_window: int = 0,
    nvfp4_block_size: int = 16,
    policies: Sequence[tuple[str, tuple[PrecisionTier, ...]]] | None = None,
) -> list[dict[str, Any]]:
    """Analytical KV-cache GiB/seq scaling (analytical simulation, NOT measured).

    Reuses ``hw_sim.MODEL_PRESETS`` and ``compute_head_packed_bytes`` so every
    bitwidth pool includes exact metadata (scales, zero-points, FP16 sinks, and
    any incomplete KIVI streaming tail).
    """
    model = MODEL_PRESETS[model_key]
    h_kv = model.n_kv_heads
    if policies is None:
        policies = [
            ("Uniform FP16", tuple(["fp16"] * h_kv)),
            ("Uniform FP8", tuple(["fp8"] * h_kv)),
            ("Uniform NVFP4 (g=16)", tuple(["nvfp4"] * h_kv)),
            ("Uniform KIVI-4 (g=64)", tuple(["kivi4"] * h_kv)),
            ("Uniform KIVI-2 (g=64)", tuple(["kivi2"] * h_kv)),
            ("Mixed: 2 FP8 + 2 NVFP4 + 4 KIVI-2", ("fp8", "fp8", "nvfp4", "nvfp4", "kivi2", "kivi2", "kivi2", "kivi2")[:h_kv]),
            ("Mixed: 2 FP8 + 2 KIVI-4 + 4 KIVI-2", ("fp8", "fp8", "kivi4", "kivi4", "kivi2", "kivi2", "kivi2", "kivi2")[:h_kv]),
            ("Mixed: 2 FP8 + 6 KIVI-2", ("fp8", "fp8", "kivi2", "kivi2", "kivi2", "kivi2", "kivi2", "kivi2")[:h_kv]),
        ]

    rows: list[dict[str, Any]] = []
    for ctx in context_lengths:
        fp16_plan = _build_plan(
            policy="uniform_fp16",
            assigned=["fp16"] * h_kv,
            target_bpe=16.0,
            seq_len=ctx,
            head_dim=model.head_dim,
            batch_size=1,
            num_sinks=num_sinks,
            group_size=group_size,
            residual_window=residual_window,
            nvfp4_block_size=nvfp4_block_size,
            k_granularity="per_channel",
            v_granularity="per_token",
        )
        fp8_plan = _build_plan(
            policy="uniform_fp8",
            assigned=["fp8"] * h_kv,
            target_bpe=8.0,
            seq_len=ctx,
            head_dim=model.head_dim,
            batch_size=1,
            num_sinks=num_sinks,
            group_size=group_size,
            residual_window=residual_window,
            nvfp4_block_size=nvfp4_block_size,
            k_granularity="per_channel",
            v_granularity="per_token",
        )
        fp8_gib = (fp8_plan.total_bytes * model.n_layers) / float(1024**3)
        fp16_gib = (fp16_plan.total_bytes * model.n_layers) / float(1024**3)
        for label, tier_tuple in policies:
            p = _build_plan(
                policy=label,
                assigned=list(tier_tuple),
                target_bpe=16.0,
                seq_len=ctx,
                head_dim=model.head_dim,
                batch_size=1,
                num_sinks=num_sinks,
                group_size=group_size,
                residual_window=residual_window,
                nvfp4_block_size=nvfp4_block_size,
                k_granularity="per_channel",
                v_granularity="per_token",
            )
            kv_gib = (p.total_bytes * model.n_layers) / float(1024**3)
            rows.append(
                {
                    "ctx_len": ctx,
                    "label": label,
                    "effective_bpe": p.effective_bpe,
                    "bytes_per_tok_layer": p.total_bytes / float(ctx),
                    "kv_gib_seq": kv_gib,
                    "ratio_vs_fp16": fp16_gib / max(kv_gib, 1e-12),
                    "ratio_vs_fp8": fp8_gib / max(kv_gib, 1e-12),
                    "gib_saved_vs_fp8": fp8_gib - kv_gib,
                    "simulation_tag": "analytical_simulation_not_hardware_measurement",
                }
            )
    return rows


def run_benchmark() -> str:
    """Execute CPU PyTorch multi-role benchmarks and return markdown tables."""
    torch.set_num_threads(1)
    t0 = time.perf_counter()

    # 516 = 4 FP16 sinks + 512 body tokens (exact multiple of g=64 and block=16).
    workload = generate_multirole_kv_workload(
        batch_size=1, n_kv_heads=8, seq_len=516, n_queries=16, head_dim=64, num_sinks=4, seed=7
    )
    logits_ref, _ = _attention_ref(workload.q_rope, workload.k_rope, workload.v)
    attn_probs = F.softmax(logits_ref, dim=-1)
    scores = score_kv_heads(
        attn_probs, n_kv_heads=8, num_sinks=workload.num_sinks, residual_window=0, top_k_heavy=4, v=workload.v
    )

    common = dict(
        seq_len=workload.k_rope.shape[2],
        head_dim=workload.k_rope.shape[3],
        batch_size=workload.k_rope.shape[0],
        num_sinks=workload.num_sinks,
        group_size=64,
        residual_window=0,
        nvfp4_block_size=16,
    )

    plan_ei_nv = allocate_head_bitwidths(
        scores, target_bpe=4.50, tiers=("kivi2", "nvfp4", "fp8"), policy="entropy_importance", **common
    )
    plan_ei_k4 = allocate_head_bitwidths(
        scores, target_bpe=4.50, tiers=("kivi2", "kivi4", "fp8"), policy="entropy_importance", **common
    )
    plan_ei_40 = allocate_head_bitwidths(
        scores, target_bpe=4.00, tiers=("kivi2", "nvfp4", "fp8"), policy="entropy_importance", **common
    )
    plan_eo_nv = allocate_head_bitwidths(
        scores, target_bpe=4.50, tiers=("kivi2", "nvfp4", "fp8"), policy="entropy_only", **common
    )
    plan_rand = allocate_head_bitwidths(
        scores, target_bpe=4.50, policy="random", seed=123, reference_plan=plan_ei_nv, **common
    )

    # Evaluate main comparison table.
    eval_specs: list[tuple[str, HeadAllocationPlan]] = [
        ("Uniform FP16", allocate_head_bitwidths(scores, 16.0, policy="uniform_fp16", **common)),
        ("Uniform FP8 (`kv_lowbit`)", allocate_head_bitwidths(scores, 8.0, policy="uniform_fp8", **common)),
        ("Uniform NVFP4 (g=16)", allocate_head_bitwidths(scores, 5.0, policy="uniform_nvfp4", **common)),
        ("Uniform KIVI-4 (g=64)", allocate_head_bitwidths(scores, 5.0, policy="uniform_kivi4", **common)),
        ("Uniform KIVI-2 (g=64)", allocate_head_bitwidths(scores, 3.0, policy="uniform_kivi2", **common)),
        ("Entropy-Guided (<=4.5, NVFP4)", plan_ei_nv),
        ("Entropy-Guided (<=4.5, KIVI-4)", plan_ei_k4),
        ("Entropy-Guided (<=4.0, NVFP4)", plan_ei_40),
        ("Entropy-Only (<=4.5, NVFP4)", plan_eo_nv),
        ("Random (matched bpe, s=123)", plan_rand),
    ]
    main_metrics = [evaluate_mixed_kv_policy(workload, p, label=lbl) for lbl, p in eval_specs]
    fp8_ieee = evaluate_uniform_fp8_ieee(workload)

    # Ablations on real CPU PyTorch tensors.
    ab_pre_rope = evaluate_mixed_kv_policy(workload, plan_ei_nv, "Pre-RoPE K (default)", quantize_pre_rope=True)
    ab_post_rope = evaluate_mixed_kv_policy(workload, plan_ei_nv, "Post-RoPE K", quantize_pre_rope=False)
    ab_k2_std = evaluate_mixed_kv_policy(
        workload, eval_specs[4][1], "KIVI-2 (K:per_ch, V:per_tok)", k_granularity="per_channel", v_granularity="per_token"
    )
    ab_k2_swap = evaluate_mixed_kv_policy(
        workload,
        allocate_head_bitwidths(
            scores, 3.0, policy="uniform_kivi2", k_granularity="per_token", v_granularity="per_channel", **common
        ),
        "KIVI-2 (K:per_tok, V:per_ch)",
        k_granularity="per_token",
        v_granularity="per_channel",
    )
    ab_no_sink = evaluate_mixed_kv_policy(
        workload,
        allocate_head_bitwidths(
            scores,
            target_bpe=4.50,
            tiers=("kivi2", "nvfp4", "fp8"),
            policy="entropy_importance",
            seq_len=common["seq_len"],
            head_dim=common["head_dim"],
            batch_size=common["batch_size"],
            num_sinks=0,
            group_size=64,
            residual_window=0,
            nvfp4_block_size=16,
        ),
        "Mixed w/ num_sinks=0",
    )
    ab_k2_rht = evaluate_mixed_kv_policy(workload, eval_specs[4][1], "KIVI-2 + RHT rotation", use_rademacher=True)
    # Match exact bpe for RHT ablation on mixed plan too.
    ab_mix_rht = evaluate_mixed_kv_policy(workload, plan_ei_nv, "Mixed (<=4.5) + RHT on KIVI", use_rademacher=True)

    # MLA decoupled k_r precision safety check.
    mla_kr_fp16 = check_mla_kr_safety(kr_tier="fp16", c_kv_tier="kivi2")
    mla_kr_fp8 = check_mla_kr_safety(kr_tier="fp8", c_kv_tier="kivi2")
    mla_kr_kivi2 = check_mla_kr_safety(kr_tier="kivi2", c_kv_tier="kivi2")

    # Analytical KV GiB/seq scaling on Llama-3 70B (80 layers, H_kv=8, d=128).
    scaling_rows = estimate_kv_memory_scaling(
        model_key="llama3_70b", context_lengths=(4096, 32768, 131072), num_sinks=4, group_size=64
    )
    elapsed = time.perf_counter() - t0

    lines: list[str] = [
        "### Entropy- & Head-Importance-Guided Dynamic KV Bitwidth Allocator",
        "",
        f"> Environment: `{platform.machine()}`, `Python {platform.python_version()}`, "
        f"`PyTorch {torch.__version__}`, CPU-only (1 thread), runtime `{elapsed:.2f}s`.",
        "> Workload: `B=1, H_kv=8, seq=516` (`4` FP16 sinks + `512` body tokens = `8 x g=64` full groups), "
        "`d=64, Q=16`, persistent pre-RoPE K outliers (`4 ch, +/-8`), sparse V spikes (`2.5%, 5x`), RoPE applied.",
        "",
        "### 1. Per-Head Sensitivity Scoring & Assigned Tiers",
        "",
        "| Head | Role | H (nats) | Norm H | Dist Frac | Dist Sharp | HH Share | Sensitivity | <=4.5 (NVFP4) | <=4.5 (KIVI-4) | <=4.0 |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---|---|---|",
    ]
    for i, hs in enumerate(scores):
        lines.append(
            f"| {i} | `{workload.roles[i]}` | {hs.entropy_nats:.3f} | {hs.normalized_entropy:.3f} "
            f"| {hs.distant_frac:.3f} | {hs.distant_sharpness:.3f} | {hs.heavy_hitter_share:.3f} "
            f"| {hs.sensitivity:.3f} | `{plan_ei_nv.tiers[i]}` | `{plan_ei_k4.tiers[i]}` | `{plan_ei_40.tiers[i]}` |"
        )

    lines.extend([
        "",
        "### 2. Multi-Role Attention Comparison (CPU PyTorch Measured Metrics)",
        "",
        "Effective bpe includes FP16 sinks, FP32/FP8/FP16 scales, zero-points, and any residual tail. "
        "`Needle->V Cos` measures retrieval output alignment to the planted needle value vector.",
        "",
        "| Policy | Tier Mix | Eff. bpe | vs FP16 | vs FP8 | Output Cos | Needle Cos | Needle->V Cos | Stream Cos | Needle Rel L2 | Max \\|dLogit\\| | KL Proxy |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for m in main_metrics:
        lines.append(
            f"| {m.label} | {m.tier_summary} | {m.effective_bpe:.3f} | {m.compression_vs_fp16:.2f}x "
            f"| {m.compression_vs_fp8:.2f}x | {m.output_cosine_sim:.5f} | {m.needle_cosine_sim:.5f} "
            f"| {m.needle_to_v_cosine_sim:.5f} | {m.streaming_cosine_sim:.5f} | {m.needle_rel_l2:.4f} "
            f"| {m.max_needle_logit_error:.4f} | {m.ce_proxy_kl:.5f} |"
        )
    lines.append(
        f"| Uniform FP8-E4M3 (`fp8_kv` IEEE, 0 sinks) | 8 fp8 | {fp8_ieee['effective_bpe']:.3f} | - | - "
        f"| {fp8_ieee['output_cosine_sim']:.5f} | {fp8_ieee['needle_cosine_sim']:.5f} | - | - | - "
        f"| {fp8_ieee['max_needle_logit_error']:.4f} | - |"
    )

    lines.extend([
        "",
        "### 3. Component Ablations (CPU PyTorch Measured Metrics)",
        "",
        "| Ablation | Eff. bpe | Output Cos | Needle Cos | Needle Rel L2 | Max \\|dLogit\\| | K SQNR (dB) | V SQNR (dB) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for m in (ab_pre_rope, ab_post_rope, ab_k2_std, ab_k2_swap, ab_no_sink, ab_k2_rht, ab_mix_rht):
        lines.append(
            f"| {m.label} | {m.effective_bpe:.3f} | {m.output_cosine_sim:.5f} | {m.needle_cosine_sim:.5f} "
            f"| {m.needle_rel_l2:.4f} | {m.max_needle_logit_error:.4f} | {m.k_sqnr_db:.2f} | {m.v_sqnr_db:.2f} |"
        )

    lines.extend([
        "",
        "MLA decoupled `k_r` safety check (`c_kv` in `kivi2`, `seq=260` = `4` FP16 sinks + `256` body tokens, `d_c=64`, `d_rope=16`):",
        "",
        "| `k_r` Tier | `c_kv` Tier | Eff. bpe | Output Cos | Max \\|dLogit\\| | `k_r` SQNR (dB) |",
        "|---|---|---:|---:|---:|---:|",
        f"| `fp16` | `kivi2` | {mla_kr_fp16['effective_bpe']:.3f} | {mla_kr_fp16['output_cosine_sim']:.5f} | {mla_kr_fp16['max_logit_error']:.4f} | inf |",
        f"| `fp8` | `kivi2` | {mla_kr_fp8['effective_bpe']:.3f} | {mla_kr_fp8['output_cosine_sim']:.5f} | {mla_kr_fp8['max_logit_error']:.4f} | {mla_kr_fp8['kr_sqnr_db']:.2f} |",
        f"| `kivi2` | `kivi2` | {mla_kr_kivi2['effective_bpe']:.3f} | {mla_kr_kivi2['output_cosine_sim']:.5f} | {mla_kr_kivi2['max_logit_error']:.4f} | {mla_kr_kivi2['kr_sqnr_db']:.2f} |",
        "",
        "### 4. Analytical KV GiB/seq Scaling — analytical simulation, not hardware measurement",
        "",
        "Model: `Llama-3 70B` (`80` layers, `H_kv=8`, `d=128`, `num_sinks=4` FP16, `g=64`, `R=0`). "
        "All bytes include packed codes, scales, zero-points, FP16 sinks, and any unaligned KIVI per-channel tail (`(ctx - 4) % 64 = 60` FP16 tokens).",
        "",
        "| Ctx | Policy | Eff. bpe | B/tok/L | KV GiB/seq | vs FP16 | vs FP8 | GiB Saved vs FP8 |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ])
    for r in scaling_rows:
        ctx_lbl = f"{r['ctx_len'] // 1024}K"
        lines.append(
            f"| {ctx_lbl} | {r['label']} | {r['effective_bpe']:.3f} | {r['bytes_per_tok_layer']:.1f} "
            f"| {r['kv_gib_seq']:.2f} | {r['ratio_vs_fp16']:.2f}x | {r['ratio_vs_fp8']:.2f}x | {r['gib_saved_vs_fp8']:.2f} |"
        )

    return "\n".join(lines)


if __name__ == "__main__":
    print(run_benchmark())
