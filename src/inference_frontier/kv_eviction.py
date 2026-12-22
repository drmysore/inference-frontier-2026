"""Streaming attention-sink and heavy-hitter (H2O / SnapKV) KV cache eviction."""

from __future__ import annotations

import math
from typing import Literal

import torch
import torch.nn.functional as F

EvictionPolicy = Literal["fifo", "sink_recent", "sink_h2o"]


def _reduce_token_scores(attn_scores: torch.Tensor, seq_len: int, k_ndim: int) -> torch.Tensor:
    """Reduce attention scores to a 1D per-key cumulative importance vector."""
    if attn_scores.shape[-1] != seq_len:
        raise ValueError(
            f"attn_scores last dim ({attn_scores.shape[-1]}) must match seq_len ({seq_len})"
        )
    scores = attn_scores.detach().float()
    if scores.ndim == 1:
        return scores
    if scores.ndim == k_ndim:
        # Assume shape (..., query_len, key_len): sum mass over queries, mean over batch/head.
        scores = scores.sum(dim=-2)
    while scores.ndim > 1:
        scores = scores.mean(dim=0)
    return scores


def evict_kv_cache(
    k: torch.Tensor,
    v: torch.Tensor,
    attn_scores: torch.Tensor,
    budget: int,
    num_sinks: int = 4,
    recent_window: int = 16,
    policy: EvictionPolicy = "sink_h2o",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evict KV cache entries along sequence dim ``-2`` to fit within ``budget``.

    Policies:
      - ``fifo``: keep the most recent ``budget`` tokens.
      - ``sink_recent``: keep first ``num_sinks`` + most recent ``budget - num_sinks`` tokens.
      - ``sink_h2o``: keep first ``num_sinks`` + most recent ``recent_window`` +
        top-scoring remaining tokens by cumulative attention mass.

    Returns ``(k_kept, v_kept, kept_indices)`` with indices sorted chronologically.
    """
    if k.shape != v.shape:
        raise ValueError(f"k and v must have identical shapes, got {tuple(k.shape)} vs {tuple(v.shape)}")
    if k.ndim < 2:
        raise ValueError(f"k and v must have at least 2 dims (..., seq_len, head_dim), got {k.ndim}")
    if budget < 0 or num_sinks < 0 or recent_window < 0:
        raise ValueError("budget, num_sinks, and recent_window must be >= 0")
    if policy not in ("fifo", "sink_recent", "sink_h2o"):
        raise ValueError(f"Unsupported eviction policy: {policy!r}")

    seq_len = k.shape[-2]
    device = k.device
    token_scores = _reduce_token_scores(attn_scores, seq_len=seq_len, k_ndim=k.ndim)

    if budget == 0 or seq_len == 0:
        kept_indices = torch.empty(0, dtype=torch.long, device=device)
    elif seq_len <= budget:
        kept_indices = torch.arange(seq_len, dtype=torch.long, device=device)
    elif policy == "fifo":
        kept_indices = torch.arange(seq_len - budget, seq_len, dtype=torch.long, device=device)
    elif policy == "sink_recent":
        n_sinks = min(num_sinks, budget, seq_len)
        n_recent = min(budget - n_sinks, seq_len - n_sinks)
        sink_idx = torch.arange(n_sinks, dtype=torch.long, device=device)
        recent_idx = torch.arange(seq_len - n_recent, seq_len, dtype=torch.long, device=device)
        kept_indices = torch.cat((sink_idx, recent_idx))
    else:  # sink_h2o
        n_sinks = min(num_sinks, budget, seq_len)
        n_recent = min(recent_window, budget - n_sinks, seq_len - n_sinks)
        sink_idx = torch.arange(n_sinks, dtype=torch.long, device=device)
        recent_idx = torch.arange(seq_len - n_recent, seq_len, dtype=torch.long, device=device)

        mid_end = seq_len - n_recent
        n_heavy = min(budget - n_sinks - n_recent, mid_end - n_sinks)
        if n_heavy > 0:
            mid_scores = token_scores[n_sinks:mid_end]
            top_rel = torch.topk(mid_scores, k=n_heavy, largest=True, sorted=False).indices
            heavy_idx = (top_rel + n_sinks).to(device=device, dtype=torch.long)
            kept_indices = torch.cat((sink_idx, heavy_idx, recent_idx)).sort().values
        else:
            kept_indices = torch.cat((sink_idx, recent_idx)).sort().values

    k_kept = k.index_select(-2, kept_indices)
    v_kept = v.index_select(-2, kept_indices)
    return k_kept, v_kept, kept_indices


def eval_eviction_recall(
    seq_len: int = 128,
    budget: int = 32,
    needle_pos: int = 24,
    seed: int = 0,
    num_sinks: int = 4,
    recent_window: int = 16,
    head_dim: int = 32,
) -> dict[str, dict[str, float | int | bool]]:
    """Synthetic distant-needle retrieval benchmark comparing eviction policies.

    Builds a streaming causal attention trace where tokens attend to initial
    sinks, local neighbors, and periodic re-reads of the needle at ``needle_pos``,
    then measures final needle query retrieval fidelity against the full cache.
    """
    if not (0 <= needle_pos < seq_len):
        raise ValueError(f"needle_pos ({needle_pos}) must be in [0, {seq_len})")

    gen = torch.Generator().manual_seed(seed)
    scale = 1.0 / math.sqrt(head_dim)

    # Unit-norm haystack keys and values.
    k = F.normalize(torch.randn(seq_len, head_dim, generator=gen), dim=-1)
    v = F.normalize(torch.randn(seq_len, head_dim, generator=gen), dim=-1)

    # Distinct needle direction orthogonalized against the sink direction.
    needle_k = F.normalize(torch.randn(head_dim, generator=gen), dim=-1)
    needle_v = F.normalize(torch.randn(head_dim, generator=gen), dim=-1)
    sink_k = F.normalize(torch.randn(head_dim, generator=gen), dim=-1)
    needle_k = F.normalize(needle_k - (needle_k @ sink_k) * sink_k, dim=-1)

    k[:num_sinks] = F.normalize(sink_k + 0.05 * k[:num_sinks], dim=-1)
    k[needle_pos] = needle_k
    v[needle_pos] = needle_v

    # Streaming queries: mix of sink bias, local context, and repeated needle references.
    q = F.normalize(torch.randn(seq_len, head_dim, generator=gen), dim=-1)
    q = F.normalize(q + 0.6 * sink_k, dim=-1)
    for t in range(needle_pos + 1, seq_len):
        if (t - needle_pos) % 4 == 0:
            q[t] = F.normalize(needle_k + 0.05 * q[t], dim=-1)

    logits = (q @ k.T) * 8.0
    # Mild local recency bias matching typical transformer attention patterns.
    pos = torch.arange(seq_len)
    dist = pos.unsqueeze(1) - pos.unsqueeze(0)
    causal_mask = dist < 0
    local_bias = torch.where((dist >= 0) & (dist <= 4), 1.5, 0.0)
    logits = (logits + local_bias).masked_fill(causal_mask, float("-inf"))
    attn_probs = F.softmax(logits, dim=-1)
    attn_scores = attn_probs.sum(dim=0)

    # Final evaluation query specifically targets the needle key.
    # Magnitudes match ||q|| = 8 * sqrt(head_dim) so aligned logit after scaling is 8.0.
    q_eval = needle_k * (8.0 / scale)
    full_out = F.softmax((q_eval @ k.T) * scale, dim=-1) @ v

    results: dict[str, dict[str, float | int | bool]] = {}
    for policy in ("fifo", "sink_recent", "sink_h2o"):
        k_kept, v_kept, kept_idx = evict_kv_cache(
            k,
            v,
            attn_scores,
            budget=budget,
            num_sinks=num_sinks,
            recent_window=recent_window,
            policy=policy,
        )
        evicted_out = F.softmax((q_eval @ k_kept.T) * scale, dim=-1) @ v_kept
        cos_sim = float(F.cosine_similarity(evicted_out.unsqueeze(0), full_out.unsqueeze(0)).item())
        needle_cos = float(F.cosine_similarity(evicted_out.unsqueeze(0), needle_v.unsqueeze(0)).item())
        l2_error = float(torch.linalg.vector_norm(evicted_out - full_out).item())
        results[policy] = {
            "cosine_similarity": cos_sim,
            "needle_cosine_similarity": needle_cos,
            "l2_error": l2_error,
            "needle_retained": bool((kept_idx == needle_pos).any().item()),
            "kept_len": int(kept_idx.numel()),
            "sinks_retained": int((kept_idx < num_sinks).sum().item()),
        }
    return results
