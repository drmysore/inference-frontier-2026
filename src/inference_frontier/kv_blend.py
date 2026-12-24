"""CacheBlend / LMCache-style non-prefix KV cache reuse for multi-chunk RAG.

Provides:
  1. A real CPU PyTorch multi-layer causal self-attention model
     (:class:`TinyRAGTransformer`) with RoPE positional re-alignment to measure
     actual hidden-state and attention-output fidelity when fusing standalone
     precomputed chunk KV caches ``[docA, docB, docC, query]``.
  2. Selective recomputation strategies:
       - ``full``: exact full prefill baseline.
       - ``naive``: RoPE-realigned concatenation with zero context recompute.
       - ``random``: uniform random selection of ``r%`` cached context tokens.
       - ``hkvd``: CacheBlend-style High-KV-Deviation selection at
         ``check_layer`` (layer 0 or 1), recomputing the top-``r%`` tokens with
         largest deviation from cached standalone KV.
       - ``boundary``: EPIC/LegoLink-style static selection of initial tokens
         of each non-first chunk (budget-matched to ``r%``).
  3. An analytical TTFT & storage-tier simulation (NOT a hardware measurement)
     built on hardware and model presets from ``inference_frontier.hw_sim``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from inference_frontier.hw_sim import (
    COMPUTE_EFFICIENCY,
    HARDWARE_PRESETS,
    KV_BYTES_PER_ELEM,
    MEMORY_EFFICIENCY,
    MODEL_PRESETS,
    WEIGHT_BYTES_PER_PARAM,
    HardwareSpec,
    ModelSpec,
    Precision,
)
from inference_frontier.mla_kv import apply_rope

Strategy = Literal["full", "naive", "random", "hkvd", "boundary"]
DeviationMetric = Literal["l1", "l2"]
StorageTier = Literal["hbm", "ram", "nvme"]


def realign_rope(
    k: torch.Tensor,
    source_positions: torch.Tensor,
    target_positions: torch.Tensor,
    base: float = 10000.0,
) -> torch.Tensor:
    """Rotate cached RoPE keys from ``source_positions`` to ``target_positions``.

    Because RoPE applies a 2D rotation per frequency pair, shifting a cached
    key satisfies ``R(target - source) @ (R(source) @ k_raw) == R(target) @ k_raw``.
    """
    if source_positions.shape != target_positions.shape:
        raise ValueError(
            f"source_positions {tuple(source_positions.shape)} and "
            f"target_positions {tuple(target_positions.shape)} must match"
        )
    if source_positions.ndim != 1 or k.shape[-2] != source_positions.numel():
        raise ValueError(
            f"positions must be 1D of length seq_len={k.shape[-2]}, "
            f"got {tuple(source_positions.shape)}"
        )
    delta = (target_positions - source_positions).to(device=k.device, dtype=torch.float32)
    return apply_rope(k, positions=delta, base=base)


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * rms).to(dtype=x.dtype) * self.weight


@dataclass
class KVLayerCache:
    """Per-layer KV cache tensor pair and the RoPE positions used to encode them."""

    k: torch.Tensor  # (B, H, T, head_dim)
    v: torch.Tensor  # (B, H, T, head_dim)
    positions: torch.Tensor  # (T,)


class CausalRAGBlock(nn.Module):
    """Pre-norm causal Transformer block supporting full and sparse-token prefill."""

    def __init__(
        self,
        d_model: int = 64,
        n_heads: int = 4,
        mlp_ratio: int = 2,
        rope_base: float = 10000.0,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        head_dim = d_model // n_heads
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim ({head_dim}) must be even for RoPE")

        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.rope_base = rope_base
        self.scale = 1.0 / math.sqrt(head_dim)
        hidden_dim = d_model * mlp_ratio

        self.attn_norm = RMSNorm(d_model)
        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)

        self.mlp_norm = RMSNorm(d_model)
        self.w_gate = nn.Linear(d_model, hidden_dim, bias=False)
        self.w_up = nn.Linear(d_model, hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, d_model, bias=False)

    def _reshape_heads(self, t: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = t.shape
        return t.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

    def project_kv(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Project normalized hidden states to RoPE-rotated K and raw V."""
        normed = self.attn_norm(x)
        k = apply_rope(self._reshape_heads(self.w_k(normed)), positions=positions, base=self.rope_base)
        v = self._reshape_heads(self.w_v(normed))
        return k, v

    def _mlp(self, h: torch.Tensor) -> torch.Tensor:
        normed = self.mlp_norm(h)
        return self.w_down(F.silu(self.w_gate(normed)) * self.w_up(normed))

    def forward_full(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
    ) -> tuple[torch.Tensor, KVLayerCache, torch.Tensor]:
        """Standard full causal self-attention + SwiGLU MLP forward pass."""
        bsz, seq_len, _ = x.shape
        normed = self.attn_norm(x)
        q = apply_rope(self._reshape_heads(self.w_q(normed)), positions=positions, base=self.rope_base)
        k = apply_rope(self._reshape_heads(self.w_k(normed)), positions=positions, base=self.rope_base)
        v = self._reshape_heads(self.w_v(normed))

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        causal_mask = positions.unsqueeze(0) > positions.unsqueeze(1)
        scores = scores.masked_fill(causal_mask, float("-inf"))
        attn = F.softmax(scores, dim=-1)

        attn_out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        attn_proj = self.w_o(attn_out)
        h = x + attn_proj
        out = h + self._mlp(h)
        return out, KVLayerCache(k=k, v=v, positions=positions.clone()), attn_proj

    def forward_partial(
        self,
        x_sel: torch.Tensor,
        sel_indices: torch.Tensor,
        full_k: torch.Tensor,
        full_v: torch.Tensor,
        full_positions: torch.Tensor,
        update_kv: bool = True,
        k_sel_override: torch.Tensor | None = None,
        v_sel_override: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Recompute only ``sel_indices`` queries (and optionally KV) against full KV.

        Returns ``(out_sel, updated_k, updated_v, attn_proj_sel)``.
        """
        bsz, sel_len, _ = x_sel.shape
        sel_pos = full_positions.index_select(0, sel_indices)
        normed = self.attn_norm(x_sel)
        q_sel = apply_rope(self._reshape_heads(self.w_q(normed)), positions=sel_pos, base=self.rope_base)

        k_cur = full_k.clone()
        v_cur = full_v.clone()
        if update_kv:
            if k_sel_override is not None and v_sel_override is not None:
                k_new, v_new = k_sel_override, v_sel_override
            else:
                k_new = apply_rope(
                    self._reshape_heads(self.w_k(normed)), positions=sel_pos, base=self.rope_base
                )
                v_new = self._reshape_heads(self.w_v(normed))
            k_cur[:, :, sel_indices, :] = k_new
            v_cur[:, :, sel_indices, :] = v_new

        scores = torch.matmul(q_sel, k_cur.transpose(-2, -1)) * self.scale
        causal_mask = full_positions.unsqueeze(0) > sel_pos.unsqueeze(1)
        scores = scores.masked_fill(causal_mask, float("-inf"))
        attn = F.softmax(scores, dim=-1)

        attn_out = torch.matmul(attn, v_cur).transpose(1, 2).contiguous().view(bsz, sel_len, self.d_model)
        attn_proj = self.w_o(attn_out)
        h = x_sel + attn_proj
        out_sel = h + self._mlp(h)
        return out_sel, k_cur, v_cur, attn_proj


class TinyRAGTransformer(nn.Module):
    """Multi-layer causal Transformer toy model for CacheBlend KV-reuse experiments."""

    def __init__(
        self,
        n_layers: int = 4,
        d_model: int = 64,
        n_heads: int = 4,
        mlp_ratio: int = 2,
        rope_base: float = 10000.0,
    ) -> None:
        super().__init__()
        if n_layers < 2:
            raise ValueError(f"n_layers must be >= 2 for layer 0/1 blending, got {n_layers}")
        self.n_layers = n_layers
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.rope_base = rope_base
        self.layers = nn.ModuleList(
            [
                CausalRAGBlock(
                    d_model=d_model,
                    n_heads=n_heads,
                    mlp_ratio=mlp_ratio,
                    rope_base=rope_base,
                )
                for _ in range(n_layers)
            ]
        )

    def forward_full(
        self,
        x: torch.Tensor,
        positions: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, list[KVLayerCache], list[torch.Tensor]]:
        """Run exact full causal prefill returning hidden states, KV caches, and attn outputs."""
        seq_len = x.shape[1]
        if positions is None:
            positions = torch.arange(seq_len, device=x.device, dtype=torch.long)
        h = x
        caches: list[KVLayerCache] = []
        attn_outs: list[torch.Tensor] = []
        for layer in self.layers:
            h, cache, attn_out = layer.forward_full(h, positions=positions)
            caches.append(cache)
            attn_outs.append(attn_out)
        return h, caches, attn_outs

    def precompute_chunk_caches(
        self,
        chunks: Sequence[torch.Tensor],
    ) -> list[list[KVLayerCache]]:
        """Independently encode each document chunk starting at local position 0."""
        all_caches: list[list[KVLayerCache]] = []
        with torch.no_grad():
            for chunk in chunks:
                _, caches, _ = self.forward_full(chunk)
                all_caches.append(caches)
        return all_caches

    def concatenate_chunk_caches(
        self,
        chunk_caches: Sequence[Sequence[KVLayerCache]],
        realign: bool = True,
    ) -> list[KVLayerCache]:
        """Concatenate per-chunk KV caches with optional RoPE positional re-alignment."""
        if not chunk_caches:
            raise ValueError("chunk_caches must be non-empty")
        merged: list[KVLayerCache] = []
        for layer_idx in range(self.n_layers):
            ks: list[torch.Tensor] = []
            vs: list[torch.Tensor] = []
            pos_list: list[torch.Tensor] = []
            offset = 0
            for c_idx in range(len(chunk_caches)):
                c = chunk_caches[c_idx][layer_idx]
                length = c.k.shape[-2]
                src_pos = c.positions
                dst_pos = torch.arange(offset, offset + length, device=c.k.device, dtype=torch.long)
                k_aligned = (
                    realign_rope(c.k, src_pos, dst_pos, base=self.rope_base) if realign else c.k
                )
                ks.append(k_aligned)
                vs.append(c.v)
                pos_list.append(dst_pos)
                offset += length
            merged.append(
                KVLayerCache(
                    k=torch.cat(ks, dim=-2),
                    v=torch.cat(vs, dim=-2),
                    positions=torch.cat(pos_list, dim=0),
                )
            )
        return merged


@dataclass(frozen=True)
class AccuracyMetrics:
    """Fidelity of a blended forward pass relative to exact full recompute."""

    query_cos_sim: float
    query_max_abs_err: float
    query_rel_l2_err: float
    final_attn_query_cos_sim: float
    final_attn_query_max_abs_err: float
    final_attn_query_rel_l2_err: float
    final_kv_ctx_cos_sim: float
    final_kv_ctx_max_abs_err: float
    final_kv_ctx_rel_l2_err: float


@dataclass(frozen=True)
class BlendRunResult:
    """Output and diagnostics from a single KV-reuse evaluation run."""

    strategy: Strategy
    recompute_ratio_requested: float
    recompute_ratio_actual: float
    num_ctx_tokens: int
    num_query_tokens: int
    selected_ctx_indices: tuple[int, ...]
    check_layer: int | None
    layer_kv_deviations: tuple[float, ...]
    hidden_out: torch.Tensor
    final_attn_out: torch.Tensor
    metrics: AccuracyMetrics


def _compare_tensors(approx: torch.Tensor, exact: torch.Tensor) -> tuple[float, float, float]:
    """Return ``(cosine_similarity, max_abs_error, relative_l2_error)``."""
    a = approx.detach().float().reshape(-1, approx.shape[-1])
    e = exact.detach().float().reshape(-1, exact.shape[-1])
    cos_sim = float(F.cosine_similarity(a, e, dim=-1, eps=1e-12).mean().item())
    diff = a - e
    max_abs = float(diff.abs().max().item())
    rel_l2 = float(
        (torch.linalg.vector_norm(diff) / torch.linalg.vector_norm(e).clamp_min(1e-12)).item()
    )
    return cos_sim, max_abs, rel_l2


def compute_kv_deviation(
    k_new: torch.Tensor,
    v_new: torch.Tensor,
    k_cached: torch.Tensor,
    v_cached: torch.Tensor,
    metric: DeviationMetric = "l1",
) -> torch.Tensor:
    """Compute per-token KV deviation score ``(seq_len,)`` from cached standalone KV."""
    if k_new.shape != k_cached.shape or v_new.shape != v_cached.shape:
        raise ValueError("New and cached KV shapes must match")
    dk = k_new.float() - k_cached.float()
    dv = v_new.float() - v_cached.float()
    if metric == "l1":
        # Matches CacheBlend's absolute KV deviation averaged over batch/heads/dims.
        return (dk.abs() + dv.abs()).mean(dim=(0, 1, 3))
    if metric == "l2":
        return torch.linalg.vector_norm(dk, dim=-1).mean(dim=(0, 1)) + torch.linalg.vector_norm(
            dv, dim=-1
        ).mean(dim=(0, 1))
    raise ValueError(f"Unsupported deviation metric {metric!r}; expected 'l1' or 'l2'")


def _select_boundary_indices(chunk_lengths: Sequence[int], k_budget: int) -> torch.Tensor:
    """EPIC/LegoLink-style round-robin selection of leading tokens in non-first chunks."""
    if k_budget <= 0 or len(chunk_lengths) <= 1:
        return torch.empty(0, dtype=torch.long)
    offsets: list[int] = []
    cur = 0
    for length in chunk_lengths:
        offsets.append(cur)
        cur += length
    selected: list[int] = []
    max_len = max(chunk_lengths[1:])
    for local_pos in range(max_len):
        for c_idx in range(1, len(chunk_lengths)):
            if local_pos < chunk_lengths[c_idx]:
                selected.append(offsets[c_idx] + local_pos)
                if len(selected) == k_budget:
                    return torch.tensor(sorted(selected), dtype=torch.long)
    # If non-first chunks are exhausted, spill into chunk 0.
    for local_pos in range(chunk_lengths[0]):
        selected.append(local_pos)
        if len(selected) == k_budget:
            break
    return torch.tensor(sorted(selected), dtype=torch.long)


def _select_random_indices(n_ctx: int, k_budget: int, seed: int) -> torch.Tensor:
    if k_budget <= 0:
        return torch.empty(0, dtype=torch.long)
    if k_budget >= n_ctx:
        return torch.arange(n_ctx, dtype=torch.long)
    gen = torch.Generator().manual_seed(seed)
    return torch.randperm(n_ctx, generator=gen)[:k_budget].sort().values


def run_blend_strategy(
    model: TinyRAGTransformer,
    chunks: Sequence[torch.Tensor],
    query: torch.Tensor,
    strategy: Strategy,
    recompute_ratio: float = 0.15,
    check_layer: int = 1,
    deviation_metric: DeviationMetric = "l1",
    seed: int = 0,
    realign: bool = True,
    chunk_caches: Sequence[Sequence[KVLayerCache]] | None = None,
    ref_full: tuple[torch.Tensor, list[KVLayerCache], list[torch.Tensor]] | None = None,
    update_check_layer_all: bool = False,
) -> BlendRunResult:
    """Evaluate a KV-reuse blending strategy on ``[*chunks, query]``."""
    if not chunks:
        raise ValueError("chunks must be non-empty")
    if strategy not in ("full", "naive", "random", "hkvd", "boundary"):
        raise ValueError(f"Unsupported strategy {strategy!r}")
    if not (0.0 <= recompute_ratio <= 1.0):
        raise ValueError(f"recompute_ratio must be in [0, 1], got {recompute_ratio}")
    if not (0 <= check_layer < model.n_layers):
        raise ValueError(f"check_layer must be in [0, {model.n_layers - 1}], got {check_layer}")

    chunk_lengths = [c.shape[1] for c in chunks]
    n_ctx = sum(chunk_lengths)
    n_q = query.shape[1]
    n_total = n_ctx + n_q
    device = query.device
    x_ctx = torch.cat(list(chunks), dim=1)
    x_all = torch.cat([x_ctx, query], dim=1)
    full_pos = torch.arange(n_total, device=device, dtype=torch.long)
    query_indices = torch.arange(n_ctx, n_total, device=device, dtype=torch.long)

    with torch.no_grad():
        if ref_full is None:
            ref_h, ref_caches, ref_attns = model.forward_full(x_all, positions=full_pos)
        else:
            ref_h, ref_caches, ref_attns = ref_full

        if chunk_caches is None:
            chunk_caches = model.precompute_chunk_caches(chunks)
        merged_ctx = model.concatenate_chunk_caches(chunk_caches, realign=realign)

        # Measure per-layer mean KV deviation of standalone cached KV vs exact full KV.
        layer_devs = tuple(
            float(
                compute_kv_deviation(
                    ref_caches[li].k[:, :, :n_ctx, :],
                    ref_caches[li].v[:, :, :n_ctx, :],
                    merged_ctx[li].k,
                    merged_ctx[li].v,
                    metric=deviation_metric,
                )
                .mean()
                .item()
            )
            for li in range(model.n_layers)
        )

        # Baseline full-cache placeholder for query positions (overwritten at every layer).
        bsz = query.shape[0]
        zeros_q = torch.zeros(
            bsz, model.n_heads, n_q, model.head_dim, device=device, dtype=query.dtype
        )

        if strategy == "full":
            h_out = ref_h.clone()
            final_attn = ref_attns[-1].clone()
            final_k_ctx = ref_caches[-1].k[:, :, :n_ctx, :].clone()
            final_v_ctx = ref_caches[-1].v[:, :, :n_ctx, :].clone()
            sel_ctx = torch.arange(n_ctx, device=device, dtype=torch.long)
            req_ratio = 1.0
            used_check: int | None = None
        else:
            req_ratio = 0.0 if strategy == "naive" else recompute_ratio
            k_budget = int(round(req_ratio * n_ctx))
            k_budget = max(0, min(n_ctx, k_budget))
            final_k_ctx = merged_ctx[-1].k.clone()
            final_v_ctx = merged_ctx[-1].v.clone()

            if strategy == "naive":
                sel_ctx = torch.empty(0, device=device, dtype=torch.long)
                used_check = None
                h_q = query
                attn_q = torch.zeros_like(query)
                for li, layer in enumerate(model.layers):
                    full_k = torch.cat([merged_ctx[li].k, zeros_q], dim=-2)
                    full_v = torch.cat([merged_ctx[li].v, zeros_q], dim=-2)
                    h_q, k_upd, v_upd, attn_q = layer.forward_partial(
                        h_q,
                        query_indices,
                        full_k,
                        full_v,
                        full_pos,
                        update_kv=True,
                    )
                    if li == model.n_layers - 1:
                        final_k_ctx = k_upd[:, :, :n_ctx, :]
                        final_v_ctx = v_upd[:, :, :n_ctx, :]
                h_out = x_all.clone()
                h_out[:, n_ctx:, :] = h_q
                final_attn = torch.zeros_like(x_all)
                final_attn[:, n_ctx:, :] = attn_q

            elif strategy == "hkvd":
                used_check = check_layer
                # Run prefix layers [0, check_layer) using cached context KV (no context KV rewrite)
                # so check_layer sees true cross-chunk hidden states.
                h_all = x_all.clone()
                all_indices = torch.arange(n_total, device=device, dtype=torch.long)
                last_attn = torch.zeros_like(x_all)
                for li in range(check_layer):
                    layer = model.layers[li]
                    full_k = torch.cat([merged_ctx[li].k, zeros_q], dim=-2)
                    full_v = torch.cat([merged_ctx[li].v, zeros_q], dim=-2)
                    # Only query KV is written; cached context KV is exact at layer 0 after re-RoPE.
                    k_q, v_q = layer.project_kv(h_all[:, n_ctx:, :], full_pos[n_ctx:])
                    full_k[:, :, n_ctx:, :] = k_q
                    full_v[:, :, n_ctx:, :] = v_q
                    h_all, _, _, last_attn = layer.forward_partial(
                        h_all,
                        all_indices,
                        full_k,
                        full_v,
                        full_pos,
                        update_kv=False,
                    )

                # At check_layer, project fresh KV on cached context to measure HKVD scores.
                check_blk = model.layers[check_layer]
                k_ctx_new, v_ctx_new = check_blk.project_kv(h_all[:, :n_ctx, :], full_pos[:n_ctx])
                dev_scores = compute_kv_deviation(
                    k_ctx_new,
                    v_ctx_new,
                    merged_ctx[check_layer].k,
                    merged_ctx[check_layer].v,
                    metric=deviation_metric,
                )
                if k_budget == 0:
                    sel_ctx = torch.empty(0, device=device, dtype=torch.long)
                elif k_budget >= n_ctx:
                    sel_ctx = torch.arange(n_ctx, device=device, dtype=torch.long)
                else:
                    sel_ctx = torch.topk(dev_scores, k=k_budget, largest=True, sorted=False).indices
                    sel_ctx = sel_ctx.sort().values

                active_indices = torch.cat([sel_ctx, query_indices], dim=0)
                h_active = h_all.index_select(1, active_indices)
                h_out = h_all.clone()
                final_attn = last_attn.clone()

                for li in range(check_layer, model.n_layers):
                    layer = model.layers[li]
                    if li == check_layer and update_check_layer_all:
                        base_k = torch.cat([k_ctx_new, zeros_q], dim=-2)
                        base_v = torch.cat([v_ctx_new, zeros_q], dim=-2)
                        k_q, v_q = layer.project_kv(h_all[:, n_ctx:, :], full_pos[n_ctx:])
                        base_k[:, :, n_ctx:, :] = k_q
                        base_v[:, :, n_ctx:, :] = v_q
                        h_active, k_upd, v_upd, attn_active = layer.forward_partial(
                            h_active,
                            active_indices,
                            base_k,
                            base_v,
                            full_pos,
                            update_kv=False,
                        )
                    else:
                        base_k = torch.cat([merged_ctx[li].k, zeros_q], dim=-2)
                        base_v = torch.cat([merged_ctx[li].v, zeros_q], dim=-2)
                        h_active, k_upd, v_upd, attn_active = layer.forward_partial(
                            h_active,
                            active_indices,
                            base_k,
                            base_v,
                            full_pos,
                            update_kv=True,
                        )
                    if li == model.n_layers - 1:
                        h_out[:, active_indices, :] = h_active
                        final_attn[:, active_indices, :] = attn_active
                        final_k_ctx = k_upd[:, :, :n_ctx, :]
                        final_v_ctx = v_upd[:, :, :n_ctx, :]

            else:  # random or boundary
                used_check = None
                if strategy == "random":
                    sel_ctx = _select_random_indices(n_ctx, k_budget, seed=seed).to(device)
                else:
                    sel_ctx = _select_boundary_indices(chunk_lengths, k_budget).to(device)
                active_indices = torch.cat([sel_ctx, query_indices], dim=0)
                h_active = x_all.index_select(1, active_indices)
                h_out = x_all.clone()
                final_attn = torch.zeros_like(x_all)
                for li, layer in enumerate(model.layers):
                    base_k = torch.cat([merged_ctx[li].k, zeros_q], dim=-2)
                    base_v = torch.cat([merged_ctx[li].v, zeros_q], dim=-2)
                    h_active, k_upd, v_upd, attn_active = layer.forward_partial(
                        h_active,
                        active_indices,
                        base_k,
                        base_v,
                        full_pos,
                        update_kv=True,
                    )
                    if li == model.n_layers - 1:
                        h_out[:, active_indices, :] = h_active
                        final_attn[:, active_indices, :] = attn_active
                        final_k_ctx = k_upd[:, :, :n_ctx, :]
                        final_v_ctx = v_upd[:, :, :n_ctx, :]

    q_cos, q_max, q_rel = _compare_tensors(h_out[:, n_ctx:, :], ref_h[:, n_ctx:, :])
    attn_q_cos, attn_q_max, attn_q_rel = _compare_tensors(
        final_attn[:, n_ctx:, :], ref_attns[-1][:, n_ctx:, :]
    )
    blended_kv = torch.cat([final_k_ctx, final_v_ctx], dim=-1)
    ref_kv = torch.cat(
        [ref_caches[-1].k[:, :, :n_ctx, :], ref_caches[-1].v[:, :, :n_ctx, :]], dim=-1
    )
    kv_cos, kv_max, kv_rel = _compare_tensors(blended_kv, ref_kv)

    metrics = AccuracyMetrics(
        query_cos_sim=q_cos,
        query_max_abs_err=q_max,
        query_rel_l2_err=q_rel,
        final_attn_query_cos_sim=attn_q_cos,
        final_attn_query_max_abs_err=attn_q_max,
        final_attn_query_rel_l2_err=attn_q_rel,
        final_kv_ctx_cos_sim=kv_cos,
        final_kv_ctx_max_abs_err=kv_max,
        final_kv_ctx_rel_l2_err=kv_rel,
    )
    return BlendRunResult(
        strategy=strategy,
        recompute_ratio_requested=req_ratio,
        recompute_ratio_actual=float(sel_ctx.numel()) / max(n_ctx, 1),
        num_ctx_tokens=n_ctx,
        num_query_tokens=n_q,
        selected_ctx_indices=tuple(int(i) for i in sel_ctx.tolist()),
        check_layer=used_check,
        layer_kv_deviations=layer_devs,
        hidden_out=h_out,
        final_attn_out=final_attn,
        metrics=metrics,
    )


def make_synthetic_rag_inputs(
    chunk_lens: Sequence[int] = (64, 64, 64),
    query_len: int = 16,
    d_model: int = 64,
    batch_size: int = 1,
    seed: int = 0,
    structured: bool = True,
) -> tuple[list[torch.Tensor], torch.Tensor]:
    """Generate deterministic multi-chunk RAG embeddings ``([docA, docB, docC], query)``.

    When ``structured=True``, injects shared entity/bridge vectors linking
    ``docA`` to a sparse subset of tokens in ``docB``, ``docC``, and ``query``
    so cross-chunk attention concentration reflects real multi-hop RAG prompts.
    """
    gen = torch.Generator().manual_seed(seed)
    chunks = [torch.randn(batch_size, length, d_model, generator=gen) for length in chunk_lens]
    query = torch.randn(batch_size, query_len, d_model, generator=gen)

    if structured and len(chunks) >= 2:
        # Three recurring entity directions anchored in docA and cross-referenced downstream.
        n_entities = 3
        entities = F.normalize(torch.randn(n_entities, d_model, generator=gen), dim=-1) * math.sqrt(
            d_model
        )
        # Anchor entities inside docA.
        for e_idx in range(n_entities):
            pos_a = min(4 + e_idx * 16, chunks[0].shape[1] - 1)
            chunks[0][:, pos_a, :] = 0.25 * chunks[0][:, pos_a, :] + 1.5 * entities[e_idx]
        # Sparse bridge mentions in docB, docC, ...
        for c_idx in range(1, len(chunks)):
            length = chunks[c_idx].shape[1]
            for e_idx in range(n_entities):
                for rep in range(2):
                    pos = (2 + e_idx * 11 + rep * 23 + c_idx * 3) % length
                    chunks[c_idx][:, pos, :] = 0.3 * chunks[c_idx][:, pos, :] + 1.3 * entities[e_idx]
        # Query references those same entities.
        for e_idx in range(min(n_entities, query_len)):
            query[:, e_idx * 3 % query_len, :] = (
                0.3 * query[:, e_idx * 3 % query_len, :] + 1.4 * entities[e_idx]
            )
    return chunks, query


def create_toy_rag_model(
    n_layers: int = 4,
    d_model: int = 64,
    n_heads: int = 4,
    mlp_ratio: int = 2,
    seed: int = 0,
    qk_gain: float = 1.8,
) -> TinyRAGTransformer:
    """Create a deterministically initialized ``TinyRAGTransformer``.

    ``qk_gain`` sharpens Q/K projections slightly so untrained multi-layer causal
    attention exhibits realistic non-uniform (peaked) attention distributions.
    """
    torch.manual_seed(seed)
    model = TinyRAGTransformer(n_layers=n_layers, d_model=d_model, n_heads=n_heads, mlp_ratio=mlp_ratio)
    with torch.no_grad():
        for blk in model.layers:
            blk.w_q.weight.mul_(qk_gain)
            blk.w_k.weight.mul_(qk_gain)
    return model


# ---------------------------------------------------------------------------
# Analytical TTFT & storage-tier simulation (NOT physical hardware measurement)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AnalyticalTTFTResult:
    """Analytical roofline TTFT estimate for non-prefix KV reuse (not measured)."""

    model: str
    hardware: str
    precision: str
    storage_tier: StorageTier
    num_ctx_tokens: int
    num_query_tokens: int
    recompute_ratio: float
    include_check_overhead: bool
    cached_kv_gb: float
    full_ttft_ms: float
    compute_ms: float
    kv_fetch_ms: float
    ttft_serialized_ms: float
    ttft_pipelined_ms: float
    speedup_serialized: float
    speedup_pipelined: float
    pipeline_hides_compute: bool
    pipeline_hides_fetch: bool
    simulation_tag: str = "analytical_simulation_not_hardware_measurement"


def estimate_blend_ttft(
    recompute_ratio: float,
    model: ModelSpec | str = "llama3_70b",
    hw: HardwareSpec | str = "h200",
    precision: Precision = "bf16",
    storage_tier: StorageTier = "ram",
    num_ctx_tokens: int = 12288,
    num_query_tokens: int = 512,
    mla_ratio: float = 1.0,
    include_check_overhead: bool = True,
) -> AnalyticalTTFTResult:
    """Estimate analytical TTFT speedup for selective KV recompute + tiered fetch.

    Models ``B=1`` prefill latency using the same hardware/model constants and
    ``COMPUTE_EFFICIENCY`` / ``MEMORY_EFFICIENCY`` factors as ``hw_sim.py``.
    NOTE: This is an analytical simulation, not a hardware measurement.
    """
    m = MODEL_PRESETS[model] if isinstance(model, str) else model
    h = HARDWARE_PRESETS[hw] if isinstance(hw, str) else hw
    if not (0.0 <= recompute_ratio <= 1.0):
        raise ValueError(f"recompute_ratio must be in [0, 1], got {recompute_ratio}")
    if num_ctx_tokens < 1 or num_query_tokens < 1:
        raise ValueError("num_ctx_tokens and num_query_tokens must be >= 1")
    if storage_tier not in ("hbm", "ram", "nvme"):
        raise ValueError(f"Unsupported storage_tier {storage_tier!r}")
    if mla_ratio <= 0:
        raise ValueError(f"mla_ratio must be > 0, got {mla_ratio}")

    # Effective compute throughput matching hw_sim._resolve_compute_tflops.
    if precision == "fp4" and h.fp4_tflops:
        peak_tflops = h.fp4_tflops
    elif precision in ("fp4", "fp8") and h.fp8_tflops:
        peak_tflops = h.fp8_tflops
    else:
        peak_tflops = h.bf16_tflops
    eff_tflops = peak_tflops * COMPUTE_EFFICIENCY
    eff_hbm_bw = h.hbm_bw_gbs * MEMORY_EFFICIENCY

    w_bytes = m.active_params_b * 1e9 * WEIGHT_BYTES_PER_PARAM[precision]
    kv_elem_bytes = KV_BYTES_PER_ELEM[precision]
    kv_bytes_per_tok = (2.0 * m.n_layers * m.n_kv_heads * m.head_dim * kv_elem_bytes) / mla_ratio
    cached_kv_bytes = num_ctx_tokens * kv_bytes_per_tok
    n_total = num_ctx_tokens + num_query_tokens
    full_kv_bytes = n_total * kv_bytes_per_tok

    # Baseline full prefill (matches hw_sim.estimate_roofline for B=1 dense).
    full_lin_flops = 2.0 * (m.active_params_b * 1e9) * n_total
    full_attn_flops = 2.0 * m.n_layers * (n_total**2) * m.d_model
    full_flops = full_lin_flops + full_attn_flops
    full_bytes = w_bytes + full_kv_bytes
    full_ttft_s = max(full_flops / (eff_tflops * 1e12), full_bytes / (eff_hbm_bw * 1e9))

    # Selective recompute per-layer FLOPs (exact match with full when recompute_ratio == 1.0).
    if recompute_ratio >= 1.0 and not include_check_overhead:
        comp_s = full_ttft_s
        fetch_s = 0.0
    else:
        k_ctx = recompute_ratio * num_ctx_tokens
        k_per_layer = k_ctx + num_query_tokens
        params_per_layer = (m.active_params_b * 1e9) / m.n_layers
        sel_lin_per_layer = 2.0 * params_per_layer * k_per_layer
        # Distributed HKVD tokens have avg causal length ~ N_ctx/2; query tokens attend to N_ctx + N_q/2.
        sel_attn_per_layer = 4.0 * m.d_model * (
            k_ctx * (num_ctx_tokens * 0.5) + num_query_tokens * (num_ctx_tokens + num_query_tokens * 0.5)
        )
        n_sel_layers = m.n_layers
        check_flops = 0.0
        if include_check_overhead and recompute_ratio < 1.0:
            # Layer 0 runs full Q/attn/O/FFN for N_total (conservative 1 full layer);
            # Layer 1 projects K,V for N_ctx cached tokens to score HKVD (~2 * d * d_kv * 2).
            n_sel_layers = max(0, m.n_layers - 1)
            kv_dim = m.n_kv_heads * m.head_dim
            layer0_flops = 2.0 * params_per_layer * n_total + 2.0 * (n_total**2) * m.d_model
            check_kv_proj_flops = 2.0 * (2.0 * m.d_model * kv_dim) * num_ctx_tokens
            check_flops = layer0_flops + check_kv_proj_flops

        total_flops = check_flops + n_sel_layers * (sel_lin_per_layer + sel_attn_per_layer)
        # Active weights are still streamed from HBM once per forward pass at B=1.
        comp_bytes = w_bytes + full_kv_bytes
        comp_s = max(total_flops / (eff_tflops * 1e12), comp_bytes / (eff_hbm_bw * 1e9))

        if storage_tier == "hbm":
            fetch_s = 0.0
        elif storage_tier == "ram":
            if h.ram_bw_gbs <= 0:
                raise ValueError(f"Hardware {h.key!r} has no separate RAM tier")
            fetch_s = cached_kv_bytes / (h.ram_bw_gbs * MEMORY_EFFICIENCY * 1e9)
        else:  # nvme
            fetch_s = cached_kv_bytes / (h.nvme_bw_gbs * MEMORY_EFFICIENCY * 1e9)

    if fetch_s == 0.0:
        ttft_serial_s = comp_s
        ttft_pipe_s = comp_s
    else:
        ttft_serial_s = fetch_s + comp_s
        t_fetch_l = fetch_s / m.n_layers
        t_comp_l = comp_s / m.n_layers
        # Layer-wise CacheBlend pipeline: prefetch layer i+1 KV during layer i compute.
        ttft_pipe_s = t_fetch_l + t_comp_l + (m.n_layers - 1) * max(t_fetch_l, t_comp_l)

    return AnalyticalTTFTResult(
        model=m.key,
        hardware=h.key,
        precision=precision,
        storage_tier=storage_tier,
        num_ctx_tokens=num_ctx_tokens,
        num_query_tokens=num_query_tokens,
        recompute_ratio=recompute_ratio,
        include_check_overhead=include_check_overhead,
        cached_kv_gb=cached_kv_bytes / 1e9,
        full_ttft_ms=full_ttft_s * 1000.0,
        compute_ms=comp_s * 1000.0,
        kv_fetch_ms=fetch_s * 1000.0,
        ttft_serialized_ms=ttft_serial_s * 1000.0,
        ttft_pipelined_ms=ttft_pipe_s * 1000.0,
        speedup_serialized=full_ttft_s / ttft_serial_s,
        speedup_pipelined=full_ttft_s / ttft_pipe_s,
        pipeline_hides_compute=(fetch_s > 0.0 and comp_s <= fetch_s),
        pipeline_hides_fetch=(fetch_s > 0.0 and fetch_s <= comp_s),
    )


def run_benchmark(
    ratios: Sequence[float] = (0.05, 0.10, 0.15, 0.25),
    seeds: Sequence[int] = (0, 1, 2),
) -> str:
    """Run CPU accuracy experiments + analytical TTFT tables and return Markdown."""
    torch.set_num_threads(1)

    chunk_lens = (64, 64, 64)
    query_len = 16
    n_layers = 4
    d_model = 64
    n_heads = 4

    def _mean(vals: Sequence[float]) -> float:
        return sum(vals) / len(vals)

    # Precompute model, inputs, chunk caches, and exact reference once per seed.
    fixtures = []
    layer_dev_accum = [0.0] * n_layers
    for seed in seeds:
        model = create_toy_rag_model(n_layers=n_layers, d_model=d_model, n_heads=n_heads, seed=seed)
        chunks, query = make_synthetic_rag_inputs(
            chunk_lens=chunk_lens,
            query_len=query_len,
            d_model=d_model,
            seed=seed + 100,
            structured=True,
        )
        caches = model.precompute_chunk_caches(chunks)
        x_all = torch.cat([*chunks, query], dim=1)
        with torch.no_grad():
            ref = model.forward_full(x_all)
        probe = run_blend_strategy(model, chunks, query, "naive", chunk_caches=caches, ref_full=ref)
        for li, d in enumerate(probe.layer_kv_deviations):
            layer_dev_accum[li] += d
        fixtures.append((seed, model, chunks, query, caches, ref))

    mean_layer_devs = [d / len(fixtures) for d in layer_dev_accum]

    lines: list[str] = [
        "# CacheBlend / LMCache Non-Prefix KV Reuse Benchmark",
        "",
        "## 1. Real CPU PyTorch Attention Accuracy (4 layers, d=64, 4 heads)",
        "",
        "Workload: `[docA(64), docB(64), docC(64), query(16)]` (`N_ctx=192`, `N_q=16`), "
        f"averaged over {len(seeds)} seeds (`{list(seeds)}`), `deviation_metric='l1'`, "
        "`check_layer=1`, `update_check_layer_all=False` (strict KV-update budget parity "
        "with `random` and `boundary`). Structured RAG inputs inject 3 shared entity vectors "
        "across chunks. Final-KV metrics compare the full `(K, V)` cache at the last layer "
        "apples-to-apples across every strategy.",
        "",
    ]

    specs: list[tuple[str, Strategy, float, bool]] = [
        ("Full recompute (exact)", "full", 1.0, True),
        ("Naive concat (no re-RoPE)", "naive", 0.0, False),
        ("Naive concat (re-RoPE, 0%)", "naive", 0.0, True),
    ]
    for r in ratios:
        specs.append((f"Random ({int(round(r * 100))}%)", "random", r, True))
    for r in ratios:
        specs.append((f"Boundary/EPIC ({int(round(r * 100))}%)", "boundary", r, True))
    for r in ratios:
        specs.append((f"CacheBlend HKVD ({int(round(r * 100))}%)", "hkvd", r, True))

    lines.append(
        "| Strategy | Recomp % | Query Cos Sim | Query Max Abs Err | Query Rel L2 Err | "
        "Final-Attn Q Cos | Final-Attn Q Rel L2 | Final-KV Cos Sim | Final-KV Rel L2 |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")

    hkvd_by_seed_15: dict[int, tuple[int, ...]] = {}
    bd_by_seed_15: dict[int, tuple[int, ...]] = {}
    for label, strat, r, do_realign in specs:
        q_cos_l, q_max_l, q_rel_l = [], [], []
        aq_cos_l, aq_rel_l = [], []
        kv_cos_l, kv_rel_l = [], []
        for seed, model, chunks, query, caches, ref in fixtures:
            res = run_blend_strategy(
                model,
                chunks,
                query,
                strategy=strat,
                recompute_ratio=r,
                check_layer=1,
                deviation_metric="l1",
                seed=seed,
                realign=do_realign,
                chunk_caches=caches,
                ref_full=ref,
                update_check_layer_all=False,
            )
            if abs(r - 0.15) < 1e-9 and strat == "hkvd":
                hkvd_by_seed_15[seed] = res.selected_ctx_indices
            elif abs(r - 0.15) < 1e-9 and strat == "boundary":
                bd_by_seed_15[seed] = res.selected_ctx_indices
            m = res.metrics
            q_cos_l.append(m.query_cos_sim)
            q_max_l.append(m.query_max_abs_err)
            q_rel_l.append(m.query_rel_l2_err)
            aq_cos_l.append(m.final_attn_query_cos_sim)
            aq_rel_l.append(m.final_attn_query_rel_l2_err)
            kv_cos_l.append(m.final_kv_ctx_cos_sim)
            kv_rel_l.append(m.final_kv_ctx_rel_l2_err)
        lines.append(
            f"| {label} | {r * 100:.0f}% | {_mean(q_cos_l):.5f} | {_mean(q_max_l):.5f} | "
            f"{_mean(q_rel_l):.5f} | {_mean(aq_cos_l):.5f} | {_mean(aq_rel_l):.5f} | "
            f"{_mean(kv_cos_l):.5f} | {_mean(kv_rel_l):.5f} |"
        )

    lines.append("")
    lines.append(
        "Mean standalone-vs-full L1 KV deviation per layer (after RoPE re-alignment): "
        + ", ".join(f"L{li}={d:.6f}" for li, d in enumerate(mean_layer_devs))
        + " (L0 is ~0 because RoPE re-alignment makes token-wise layer-0 KV exact; "
        "cross-chunk deviation emerges at L1+)."
    )
    if hkvd_by_seed_15 and bd_by_seed_15:
        overlaps = [
            len(set(hkvd_by_seed_15[s]) & set(bd_by_seed_15[s])) / max(len(hkvd_by_seed_15[s]), 1)
            for s in seeds
            if s in hkvd_by_seed_15 and s in bd_by_seed_15
        ]
        doc_a = _mean([sum(1 for i in hkvd_by_seed_15[s] if i < 64) for s in seeds])
        doc_b = _mean([sum(1 for i in hkvd_by_seed_15[s] if 64 <= i < 128) for s in seeds])
        doc_c = _mean([sum(1 for i in hkvd_by_seed_15[s] if i >= 128) for s in seeds])
        lines.append(
            f"At 15% budget, HKVD selects mean docA/docB/docC split = "
            f"{doc_a:.1f}/{doc_b:.1f}/{doc_c:.1f} tokens (0 from exact-prefix `docA`), "
            f"with {_mean(overlaps) * 100:.1f}% overlap with EPIC/Boundary leading tokens."
        )

    # Free check-layer KV update ablation.
    lines.extend(
        [
            "",
            "### 1b. Check-Layer Free-KV-Update Ablation (real CPU PyTorch)",
            "",
            "CacheBlend projects fresh K/V for all context tokens at `check_layer=1` to score HKVD; "
            "reusing those already-computed K/V values at L1 (`update_check_layer_all=True`) adds zero FLOPs.",
            "",
            "| Strategy | Recomp % | Query Cos Sim | Query Max Abs Err | Query Rel L2 Err | "
            "Final-Attn Q Cos | Final-KV Rel L2 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in ratios:
        qc_l, qm_l, qr_l, aq_l, kv_l = [], [], [], [], []
        for seed, model, chunks, query, caches, ref in fixtures:
            res = run_blend_strategy(
                model,
                chunks,
                query,
                strategy="hkvd",
                recompute_ratio=r,
                check_layer=1,
                deviation_metric="l1",
                seed=seed,
                realign=True,
                chunk_caches=caches,
                ref_full=ref,
                update_check_layer_all=True,
            )
            m = res.metrics
            qc_l.append(m.query_cos_sim)
            qm_l.append(m.query_max_abs_err)
            qr_l.append(m.query_rel_l2_err)
            aq_l.append(m.final_attn_query_cos_sim)
            kv_l.append(m.final_kv_ctx_rel_l2_err)
        lines.append(
            f"| HKVD + free L1 KV update | {r * 100:.0f}% | {_mean(qc_l):.5f} | "
            f"{_mean(qm_l):.5f} | {_mean(qr_l):.5f} | {_mean(aq_l):.5f} | {_mean(kv_l):.5f} |"
        )

    # Analytical TTFT table (clearly labeled simulation!).
    # Llama-3 70B FP8 (70.6 GB weights + 4.03 GB cached KV = 74.6 GB) fits inside H200 141 GB HBM.
    lines.extend(
        [
            "",
            "## 2. Analytical TTFT Speedup (analytical simulation, not hardware measurement)",
            "",
            "Model: `llama3_70b` (FP8, `80` layers, `70.6 GB` weights, `160 KiB/tok` KV) on `h200` "
            "(141 GB HBM @ `4800 GB/s`, RAM `380 GB/s`, NVMe `12 GB/s`, FP8 `1979 TFLOPS`; "
            f"`COMPUTE_EFFICIENCY={COMPUTE_EFFICIENCY}`, `MEMORY_EFFICIENCY={MEMORY_EFFICIENCY}`). "
            "Prompt: `N_ctx=24576` cached (3 x 8192-token docs, `4.03 GB` KV) + `N_q=512` query "
            "(`N=25088`, `74.7 GB` total — fits in H200 HBM), `B=1`.",
            "",
            "| Tier | Recomp % | Check OH | Full TTFT (ms) | Compute (ms) | Fetch (ms) | "
            "Serial TTFT (ms) | Serial Spd | Pipe TTFT (ms) | Pipe Spd | Hidden |",
            "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )

    for tier in ("hbm", "ram", "nvme"):
        for r, chk in [(0.0, False), (0.05, True), (0.10, True), (0.15, True), (0.25, True)]:
            t = estimate_blend_ttft(
                recompute_ratio=r,
                model="llama3_70b",
                hw="h200",
                precision="fp8",
                storage_tier=tier,
                num_ctx_tokens=24576,
                num_query_tokens=512,
                include_check_overhead=chk,
            )
            hidden = (
                "compute"
                if t.pipeline_hides_compute
                else ("fetch" if t.pipeline_hides_fetch else "n/a")
            )
            lines.append(
                f"| {tier.upper()} | {r * 100:.0f}% | {'yes' if chk else 'no'} | "
                f"{t.full_ttft_ms:.1f} | {t.compute_ms:.1f} | {t.kv_fetch_ms:.1f} | "
                f"{t.ttft_serialized_ms:.1f} | {t.speedup_serialized:.2f}x | "
                f"{t.ttft_pipelined_ms:.1f} | {t.speedup_pipelined:.2f}x | {hidden} |"
            )

    lines.extend(
        [
            "",
            "> **Note**: Analytical simulation assumes 100% cache hit on `N_ctx=24576`, "
            "ignores kernel launch/scatter overhead and hash lookup, and uses host `ram_bw_gbs` "
            "from `hw_sim.py` (discrete PCIe Gen5 x16 hosts see lower ~50-64 GB/s CPU->GPU copy bandwidth). "
            "All TTFT rows are **analytical simulation, not hardware measurement**.",
        ]
    )
    return "\n".join(lines)


if __name__ == "__main__":
    print(run_benchmark())
