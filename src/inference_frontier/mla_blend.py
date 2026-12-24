"""CacheBlend HKVD selective recompute adapted to compressed MLA latent caches.

Adapts ``kv_blend.py``'s cross-chunk High-KV-Deviation (HKVD) scoring and
selective recomputation to Multi-head Latent Attention ``(c_kv, k_r)`` caches
(``mla_kv.py``), with optional FP8 latent-cache quantization (``fp8_kv.py``).

Provides:
  1. Real CPU PyTorch multi-layer MLA Transformer (:class:`TinyMLARAGTransformer`)
     reusing :class:`mla_kv.MLAAttention` and :class:`kv_blend.RMSNorm`, with:
       - Decoupled RoPE re-alignment on ``k_r`` only (never ``c_kv``), plus a
         negative ``both_corrupt`` ablation showing why rotation windows must
         exclude latent content dimensions.
       - Latent-space HKVD scoring (``latent_sum``, ``latent_concat``,
         ``c_kv_only``) vs. decompressed-KV HKVD scoring (reusing
         ``kv_blend.compute_kv_deviation``), compared via Spearman rank
         correlation (with exact average-tie handling) and top-k overlap.
       - Free check-layer latent update (reusing already-projected L1
         ``(c_kv, k_r)`` for all context tokens at zero extra FLOPs).
       - Optional FP8-E4M3 / FP8-E5M2 latent-cache simulation reusing
         ``fp8_kv.fake_quantize_fp8`` (with optional ``k_r`` kept in FP16).
  2. Analytical roofline comparison of ``GQA-FP16``, ``MLA-FP16``, and
     ``MLA-FP8-E4M3`` CacheBlend on 16K/24K/64K RAG context across HBM, host
     RAM, and NVMe, quantifying the NVMe I/O-bound -> recompute-bound crossover.

DISCLAIMER:
    TTFT, bandwidth, and crossover tables produced by the analytical functions
    are **analytical simulation, not hardware measurement**, derived from
    ``hw_sim.HARDWARE_PRESETS``, ``hw_sim.MODEL_PRESETS``, and
    ``fp8_kv.compute_kv_storage_stats``. Accuracy, deviation, Spearman rho, and
    overlap metrics are **CPU-measured tensor metrics** on a deterministic
    synthetic 4-layer MLA model.
"""

from __future__ import annotations

import math
import platform
import time
from dataclasses import dataclass
from typing import Literal, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from inference_frontier.fp8_kv import (
    DEFAULT_KV_GEOMETRY,
    FP8Format,
    KVModelGeometry,
    ScaleMode,
    compute_kv_storage_stats,
    fake_quantize_fp8,
)
from inference_frontier.hw_sim import (
    COMPUTE_EFFICIENCY,
    HARDWARE_PRESETS,
    MEMORY_EFFICIENCY,
    MODEL_PRESETS,
    WEIGHT_BYTES_PER_PARAM,
    HardwareSpec,
    ModelSpec,
    Precision,
)
from inference_frontier.kv_blend import (
    AccuracyMetrics,
    DeviationMetric,
    RMSNorm,
    StorageTier,
    _compare_tensors,
    _select_boundary_indices,
    _select_random_indices,
    compute_kv_deviation,
    make_synthetic_rag_inputs,
    realign_rope,
)
from inference_frontier.mla_kv import MLAAttention

MLAStrategy = Literal[
    "full",
    "naive",
    "random",
    "boundary",
    "hkvd_latent",
    "hkvd_decompressed",
]
RealignMode = Literal["kr_only", "none", "both_corrupt"]
LatentScoreMode = Literal["latent_sum", "latent_concat", "c_kv_only"]
AnalyticalScheme = Literal["gqa_fp16", "mla_fp16", "mla_fp8_e4m3"]
CheckScoreMode = Literal["latent", "decompressed"]

DEFAULT_ANALYTICAL_MODEL = "deepseek_v4_1_flash_763b_a16b"
DEFAULT_RAG_CONTEXTS: tuple[int, ...] = (16384, 24576, 65536)
DEFAULT_ANALYTICAL_SCHEMES: tuple[AnalyticalScheme, ...] = (
    "gqa_fp16",
    "mla_fp16",
    "mla_fp8_e4m3",
)
SIMULATION_TAG = "analytical_simulation_not_hardware_measurement"


@dataclass
class MLALayerCache:
    """Per-layer compressed MLA cache ``(c_kv, k_r)`` and RoPE positions."""

    c_kv: torch.Tensor  # (B, T, kv_lora_rank) — NO RoPE applied
    k_r: torch.Tensor  # (B, T, qk_rope_head_dim) — rotated at `positions`
    positions: torch.Tensor  # (T,)


def realign_mla_cache(
    cache: MLALayerCache,
    target_positions: torch.Tensor,
    rope_base: float = 10000.0,
    realign_mode: RealignMode = "kr_only",
) -> MLALayerCache:
    """Re-align a compressed MLA cache to ``target_positions``.

    In ``realign_mode='kr_only'`` (the correct MLA formulation), only the
    decoupled RoPE key ``k_r`` is rotated by ``target - source`` while the
    shared latent ``c_kv`` is preserved untouched. ``'none'`` disables rotation
    and ``'both_corrupt'`` intentionally rotates ``c_kv`` as a negative ablation
    demonstrating why rotation windows must exclude latent content channels.
    """
    if realign_mode == "none":
        return MLALayerCache(
            c_kv=cache.c_kv,
            k_r=cache.k_r,
            positions=target_positions.clone(),
        )
    if realign_mode == "kr_only":
        k_r_aligned = realign_rope(
            cache.k_r,
            source_positions=cache.positions,
            target_positions=target_positions,
            base=rope_base,
        )
        return MLALayerCache(
            c_kv=cache.c_kv,
            k_r=k_r_aligned,
            positions=target_positions.clone(),
        )
    if realign_mode == "both_corrupt":
        c_kv_corrupt = realign_rope(
            cache.c_kv,
            source_positions=cache.positions,
            target_positions=target_positions,
            base=rope_base,
        )
        k_r_aligned = realign_rope(
            cache.k_r,
            source_positions=cache.positions,
            target_positions=target_positions,
            base=rope_base,
        )
        return MLALayerCache(
            c_kv=c_kv_corrupt,
            k_r=k_r_aligned,
            positions=target_positions.clone(),
        )
    raise ValueError(
        f"Unsupported realign_mode {realign_mode!r}; expected 'kr_only', 'none', or 'both_corrupt'"
    )


def average_ranks(x: torch.Tensor) -> torch.Tensor:
    """Compute 1D ascending average ranks in ``[1, N]`` (handles ties)."""
    if x.ndim != 1:
        raise ValueError(f"Expected 1D tensor, got shape {tuple(x.shape)}")
    n = x.numel()
    if n == 0:
        return torch.empty(0, dtype=torch.float64, device=x.device)
    vals = x.detach().to(dtype=torch.float64)
    sorted_vals, order = torch.sort(vals, stable=True)
    ranks_sorted = torch.empty(n, dtype=torch.float64, device=x.device)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_vals[j].item() == sorted_vals[i].item():
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        ranks_sorted[i:j] = avg_rank
        i = j
    ranks = torch.empty(n, dtype=torch.float64, device=x.device)
    ranks[order] = ranks_sorted
    return ranks


def spearman_rho(a: torch.Tensor, b: torch.Tensor) -> float:
    """Compute Spearman rank correlation between two 1D tensors."""
    if a.ndim != 1 or b.ndim != 1 or a.shape != b.shape:
        raise ValueError(
            f"Expected matching 1D tensors, got {tuple(a.shape)} and {tuple(b.shape)}"
        )
    if a.numel() < 2:
        return 1.0 if a.numel() == 1 and torch.equal(a, b) else 0.0
    ra = average_ranks(a)
    rb = average_ranks(b)
    da = ra - ra.mean()
    db = rb - rb.mean()
    denom = float((da.norm() * db.norm()).item())
    if denom == 0.0:
        return 1.0 if torch.allclose(a.float(), b.float()) else 0.0
    return float(((da * db).sum() / denom).item())


def compute_latent_deviation(
    c_new: torch.Tensor,
    kr_new: torch.Tensor,
    c_cached: torch.Tensor,
    kr_cached: torch.Tensor,
    metric: DeviationMetric = "l1",
    score_mode: LatentScoreMode = "latent_sum",
) -> torch.Tensor:
    """Compute per-token HKVD score ``(seq_len,)`` directly in MLA latent space.

    Modes:
      - ``latent_sum``: ``mean(|dc|) + mean(|dr|)`` (L1) or
        ``mean(||dc||_2) + mean(||dr||_2)`` (L2), mirroring ``kv_blend.compute_kv_deviation``.
      - ``latent_concat``: treats ``cat([c_kv, k_r], dim=-1)`` as one flat cached row.
      - ``c_kv_only``: scores only the shared low-rank latent ``c_kv``.
    """
    if c_new.shape != c_cached.shape or kr_new.shape != kr_cached.shape:
        raise ValueError("New and cached MLA latent shapes must match")
    dc = c_new.float() - c_cached.float()
    dr = kr_new.float() - kr_cached.float()

    if score_mode == "latent_sum":
        if metric == "l1":
            return dc.abs().mean(dim=(0, 2)) + dr.abs().mean(dim=(0, 2))
        if metric == "l2":
            return (
                torch.linalg.vector_norm(dc, dim=-1).mean(dim=0)
                + torch.linalg.vector_norm(dr, dim=-1).mean(dim=0)
            )
    elif score_mode == "latent_concat":
        d_all = torch.cat((dc, dr), dim=-1)
        if metric == "l1":
            return d_all.abs().mean(dim=(0, 2))
        if metric == "l2":
            return torch.linalg.vector_norm(d_all, dim=-1).mean(dim=0)
    elif score_mode == "c_kv_only":
        if metric == "l1":
            return dc.abs().mean(dim=(0, 2))
        if metric == "l2":
            return torch.linalg.vector_norm(dc, dim=-1).mean(dim=0)
    else:
        raise ValueError(
            f"Unsupported score_mode {score_mode!r}; "
            "expected 'latent_sum', 'latent_concat', or 'c_kv_only'"
        )
    raise ValueError(f"Unsupported deviation metric {metric!r}; expected 'l1' or 'l2'")


def _compute_decompressed_kv_deviation(
    k_new: torch.Tensor,
    v_new: torch.Tensor,
    k_cached: torch.Tensor,
    v_cached: torch.Tensor,
    metric: DeviationMetric = "l1",
) -> torch.Tensor:
    """Compute decompressed per-head KV deviation supporting ``d_k != d_v``.

    Delegates directly to ``kv_blend.compute_kv_deviation`` whenever
    ``metric == 'l2'`` or ``d_k == d_v``; for ``metric == 'l1'`` with unequal
    head dims (MLA: ``d_nope + d_rope != d_v``), computes
    ``mean(|dk|) + mean(|dv|)`` which matches ``kv_blend`` identically when
    ``d_k == d_v``.
    """
    if metric == "l2" or k_new.shape[-1] == v_new.shape[-1]:
        return compute_kv_deviation(k_new, v_new, k_cached, v_cached, metric=metric)
    if k_new.shape != k_cached.shape or v_new.shape != v_cached.shape:
        raise ValueError("New and cached KV shapes must match")
    if metric != "l1":
        raise ValueError(f"Unsupported deviation metric {metric!r}; expected 'l1' or 'l2'")
    dk = k_new.float() - k_cached.float()
    dv = v_new.float() - v_cached.float()
    return dk.abs().mean(dim=(0, 1, 3)) + dv.abs().mean(dim=(0, 1, 3))


class MLARAGBlock(nn.Module):
    """Pre-norm causal Transformer block using matrix-absorbed ``MLAAttention``."""

    def __init__(
        self,
        d_model: int = 64,
        n_heads: int = 4,
        kv_lora_rank: int = 16,
        qk_nope_head_dim: int = 16,
        qk_rope_head_dim: int = 8,
        v_head_dim: int = 16,
        mlp_ratio: int = 2,
        rope_base: float = 10000.0,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.kv_lora_rank = kv_lora_rank
        self.qk_nope_head_dim = qk_nope_head_dim
        self.qk_rope_head_dim = qk_rope_head_dim
        self.v_head_dim = v_head_dim
        self.rope_base = rope_base
        hidden_dim = d_model * mlp_ratio

        self.attn_norm = RMSNorm(d_model)
        self.attn = MLAAttention(
            d_model=d_model,
            n_heads=n_heads,
            kv_lora_rank=kv_lora_rank,
            qk_nope_head_dim=qk_nope_head_dim,
            qk_rope_head_dim=qk_rope_head_dim,
            v_head_dim=v_head_dim,
            rope_base=rope_base,
        )

        self.mlp_norm = RMSNorm(d_model)
        self.w_gate = nn.Linear(d_model, hidden_dim, bias=False)
        self.w_up = nn.Linear(d_model, hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, d_model, bias=False)

    def compress_kv(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Project normalized hidden states to compressed ``(c_kv, k_r)``."""
        normed = self.attn_norm(x)
        return self.attn.compress_kv(normed, positions=positions)

    def decompress_kv(
        self,
        c_kv: torch.Tensor,
        k_r: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Expand compressed ``(c_kv, k_r)`` into full per-head ``(K, V)``."""
        bsz, seq_len, _ = c_kv.shape
        k_nope = (
            self.attn.w_uk(c_kv)
            .view(bsz, seq_len, self.n_heads, self.qk_nope_head_dim)
            .transpose(1, 2)
        )
        k_rope = k_r.unsqueeze(1).expand(bsz, self.n_heads, seq_len, self.qk_rope_head_dim)
        k = torch.cat((k_nope, k_rope), dim=-1)
        v = (
            self.attn.w_uv(c_kv)
            .view(bsz, seq_len, self.n_heads, self.v_head_dim)
            .transpose(1, 2)
        )
        return k, v

    def _mlp(self, h: torch.Tensor) -> torch.Tensor:
        normed = self.mlp_norm(h)
        return self.w_down(F.silu(self.w_gate(normed)) * self.w_up(normed))

    def _absorbed_attn(
        self,
        normed_q: torch.Tensor,
        q_positions: torch.Tensor,
        c_kv: torch.Tensor,
        k_r: torch.Tensor,
        kv_positions: torch.Tensor,
    ) -> torch.Tensor:
        bsz, q_len, _ = normed_q.shape
        q_nope, q_rope = self.attn._project_q(normed_q, positions=q_positions)

        w_uk = self.attn.w_uk.weight.view(
            self.n_heads, self.qk_nope_head_dim, self.kv_lora_rank
        )
        w_uv = self.attn.w_uv.weight.view(
            self.n_heads, self.v_head_dim, self.kv_lora_rank
        )

        # (q_nope @ W_UK) @ c_kv^T == q_nope @ (c_kv @ W_UK^T)^T
        q_absorbed = torch.einsum("bhtd,hdr->bhtr", q_nope, w_uk)
        nope_scores = torch.einsum("bhtr,bsr->bhts", q_absorbed, c_kv)
        rope_scores = torch.einsum("bhtd,bsd->bhts", q_rope, k_r)

        scores = (nope_scores + rope_scores) * self.attn.scale
        causal_mask = kv_positions.unsqueeze(0) > q_positions.unsqueeze(1)
        scores = scores.masked_fill(causal_mask, float("-inf"))
        attn = F.softmax(scores, dim=-1)

        latent_out = torch.einsum("bhts,bsr->bhtr", attn, c_kv)
        out = torch.einsum("bhtr,hvr->bhtv", latent_out, w_uv)
        out = out.transpose(1, 2).contiguous().view(bsz, q_len, self.n_heads * self.v_head_dim)
        return self.attn.w_o(out)

    def forward_full(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
    ) -> tuple[torch.Tensor, MLALayerCache, torch.Tensor]:
        """Run full matrix-absorbed causal MLA attention + SwiGLU MLP."""
        normed = self.attn_norm(x)
        c_kv, k_r = self.attn.compress_kv(normed, positions=positions)
        attn_proj = self._absorbed_attn(normed, positions, c_kv, k_r, positions)
        h = x + attn_proj
        out = h + self._mlp(h)
        return out, MLALayerCache(c_kv=c_kv, k_r=k_r, positions=positions.clone()), attn_proj

    def forward_partial(
        self,
        x_sel: torch.Tensor,
        sel_indices: torch.Tensor,
        full_c_kv: torch.Tensor,
        full_k_r: torch.Tensor,
        full_positions: torch.Tensor,
        update_kv: bool = True,
        c_kv_override: torch.Tensor | None = None,
        k_r_override: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Recompute only ``sel_indices`` queries (and optionally latents) via matrix absorption."""
        sel_pos = full_positions.index_select(0, sel_indices)
        normed = self.attn_norm(x_sel)

        c_cur = full_c_kv.clone()
        kr_cur = full_k_r.clone()
        if update_kv:
            if c_kv_override is not None and k_r_override is not None:
                c_new, kr_new = c_kv_override, k_r_override
            else:
                c_new, kr_new = self.attn.compress_kv(normed, positions=sel_pos)
            c_cur[:, sel_indices, :] = c_new
            kr_cur[:, sel_indices, :] = kr_new

        attn_proj = self._absorbed_attn(normed, sel_pos, c_cur, kr_cur, full_positions)
        h = x_sel + attn_proj
        out_sel = h + self._mlp(h)
        return out_sel, c_cur, kr_cur, attn_proj


class TinyMLARAGTransformer(nn.Module):
    """Multi-layer causal MLA Transformer for CacheBlend latent-cache experiments."""

    def __init__(
        self,
        n_layers: int = 4,
        d_model: int = 64,
        n_heads: int = 4,
        kv_lora_rank: int = 16,
        qk_nope_head_dim: int = 16,
        qk_rope_head_dim: int = 8,
        v_head_dim: int = 16,
        mlp_ratio: int = 2,
        rope_base: float = 10000.0,
    ) -> None:
        super().__init__()
        if n_layers < 2:
            raise ValueError(f"n_layers must be >= 2 for layer 0/1 blending, got {n_layers}")
        self.n_layers = n_layers
        self.d_model = d_model
        self.n_heads = n_heads
        self.kv_lora_rank = kv_lora_rank
        self.qk_nope_head_dim = qk_nope_head_dim
        self.qk_rope_head_dim = qk_rope_head_dim
        self.v_head_dim = v_head_dim
        self.rope_base = rope_base
        self.layers = nn.ModuleList(
            [
                MLARAGBlock(
                    d_model=d_model,
                    n_heads=n_heads,
                    kv_lora_rank=kv_lora_rank,
                    qk_nope_head_dim=qk_nope_head_dim,
                    qk_rope_head_dim=qk_rope_head_dim,
                    v_head_dim=v_head_dim,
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
    ) -> tuple[torch.Tensor, list[MLALayerCache], list[torch.Tensor]]:
        """Run exact full causal prefill returning hidden states, latent caches, and attn outputs."""
        seq_len = x.shape[1]
        if positions is None:
            positions = torch.arange(seq_len, device=x.device, dtype=torch.long)
        h = x
        caches: list[MLALayerCache] = []
        attn_outs: list[torch.Tensor] = []
        for layer in self.layers:
            h, cache, attn_out = layer.forward_full(h, positions=positions)
            caches.append(cache)
            attn_outs.append(attn_out)
        return h, caches, attn_outs

    def precompute_chunk_caches(
        self,
        chunks: Sequence[torch.Tensor],
    ) -> list[list[MLALayerCache]]:
        """Independently encode each document chunk starting at local position 0."""
        all_caches: list[list[MLALayerCache]] = []
        with torch.no_grad():
            for chunk in chunks:
                _, caches, _ = self.forward_full(chunk)
                all_caches.append(caches)
        return all_caches

    def concatenate_chunk_caches(
        self,
        chunk_caches: Sequence[Sequence[MLALayerCache]],
        realign_mode: RealignMode = "kr_only",
        cache_fp8_fmt: FP8Format | None = None,
        cache_scale_mode: ScaleMode = "per_token_head",
        cache_kr_fp16: bool = False,
        requantize_kr_after_rerope: bool = True,
    ) -> list[MLALayerCache]:
        """Concatenate per-chunk MLA caches with decoupled RoPE re-alignment and optional FP8.

        When ``cache_fp8_fmt`` is specified, each stored chunk ``(c_kv, k_r)`` is
        fake-quantized using ``fp8_kv.fake_quantize_fp8`` (``head_dim=None, token_dim=1``)
        prior to re-RoPEing ``k_r``; if ``requantize_kr_after_rerope=True`` and
        ``not cache_kr_fp16``, the rotated ``k_r`` is quantized again to model
        storing the shifted key back in FP8.
        """
        if not chunk_caches:
            raise ValueError("chunk_caches must be non-empty")
        merged: list[MLALayerCache] = []
        for layer_idx in range(self.n_layers):
            cs: list[torch.Tensor] = []
            krs: list[torch.Tensor] = []
            pos_list: list[torch.Tensor] = []
            offset = 0
            for c_idx in range(len(chunk_caches)):
                raw = chunk_caches[c_idx][layer_idx]
                c_in = raw.c_kv
                kr_in = raw.k_r
                if cache_fp8_fmt is not None:
                    c_in = fake_quantize_fp8(
                        c_in,
                        fmt=cache_fp8_fmt,
                        scale_mode=cache_scale_mode,
                        head_dim=None,
                        token_dim=1,
                    )
                    if not cache_kr_fp16:
                        kr_in = fake_quantize_fp8(
                            kr_in,
                            fmt=cache_fp8_fmt,
                            scale_mode=cache_scale_mode,
                            head_dim=None,
                            token_dim=1,
                        )
                length = c_in.shape[1]
                dst_pos = torch.arange(offset, offset + length, device=c_in.device, dtype=torch.long)
                aligned = realign_mla_cache(
                    MLALayerCache(c_kv=c_in, k_r=kr_in, positions=raw.positions),
                    target_positions=dst_pos,
                    rope_base=self.rope_base,
                    realign_mode=realign_mode,
                )
                kr_out = aligned.k_r
                if (
                    cache_fp8_fmt is not None
                    and not cache_kr_fp16
                    and realign_mode != "none"
                    and requantize_kr_after_rerope
                ):
                    kr_out = fake_quantize_fp8(
                        kr_out,
                        fmt=cache_fp8_fmt,
                        scale_mode=cache_scale_mode,
                        head_dim=None,
                        token_dim=1,
                    )
                cs.append(aligned.c_kv)
                krs.append(kr_out)
                pos_list.append(dst_pos)
                offset += length
            merged.append(
                MLALayerCache(
                    c_kv=torch.cat(cs, dim=1),
                    k_r=torch.cat(krs, dim=1),
                    positions=torch.cat(pos_list, dim=0),
                )
            )
        return merged


def create_toy_mla_rag_model(
    n_layers: int = 4,
    d_model: int = 64,
    n_heads: int = 4,
    kv_lora_rank: int = 16,
    qk_nope_head_dim: int = 16,
    qk_rope_head_dim: int = 8,
    v_head_dim: int = 16,
    mlp_ratio: int = 2,
    seed: int = 0,
    qk_gain: float = 1.8,
) -> TinyMLARAGTransformer:
    """Create a deterministically initialized ``TinyMLARAGTransformer``.

    Scales Q/K projections (``w_q_nope``, ``w_q_rope``, ``w_uk``, ``w_kr``) by
    ``qk_gain`` so untrained causal attention is peaked without inflating ``V``.
    """
    torch.manual_seed(seed)
    model = TinyMLARAGTransformer(
        n_layers=n_layers,
        d_model=d_model,
        n_heads=n_heads,
        kv_lora_rank=kv_lora_rank,
        qk_nope_head_dim=qk_nope_head_dim,
        qk_rope_head_dim=qk_rope_head_dim,
        v_head_dim=v_head_dim,
        mlp_ratio=mlp_ratio,
    )
    with torch.no_grad():
        for blk in model.layers:
            blk.attn.w_q_nope.weight.mul_(qk_gain)
            blk.attn.w_q_rope.weight.mul_(qk_gain)
            blk.attn.w_uk.weight.mul_(qk_gain)
            blk.attn.w_kr.weight.mul_(qk_gain)
    return model


@dataclass(frozen=True)
class MLABlendRunResult:
    """Output and diagnostics from a single MLA CacheBlend evaluation run."""

    strategy: MLAStrategy
    realign_mode: RealignMode
    latent_score_mode: LatentScoreMode
    cache_fp8_fmt: FP8Format | None
    recompute_ratio_requested: float
    recompute_ratio_actual: float
    num_ctx_tokens: int
    num_query_tokens: int
    selected_ctx_indices: tuple[int, ...]
    check_layer: int | None
    update_check_layer_all: bool
    layer_latent_deviations: tuple[float, ...]
    layer_decompressed_deviations: tuple[float, ...]
    latent_vs_decomp_spearman_all: float | None
    latent_vs_decomp_spearman_non_prefix: float | None
    latent_vs_decomp_topk_overlap: float | None
    final_c_kv_cos_sim: float
    final_c_kv_rel_l2_err: float
    final_kr_cos_sim: float
    final_kr_rel_l2_err: float
    hidden_out: torch.Tensor
    final_attn_out: torch.Tensor
    metrics: AccuracyMetrics


def _select_topk(scores: torch.Tensor, k_budget: int, device: torch.device) -> torch.Tensor:
    n_ctx = scores.numel()
    if k_budget <= 0:
        return torch.empty(0, device=device, dtype=torch.long)
    if k_budget >= n_ctx:
        return torch.arange(n_ctx, device=device, dtype=torch.long)
    return torch.topk(scores, k=k_budget, largest=True, sorted=False).indices.sort().values


def run_mla_blend_strategy(
    model: TinyMLARAGTransformer,
    chunks: Sequence[torch.Tensor],
    query: torch.Tensor,
    strategy: MLAStrategy,
    recompute_ratio: float = 0.15,
    check_layer: int = 1,
    deviation_metric: DeviationMetric = "l1",
    latent_score_mode: LatentScoreMode = "latent_sum",
    seed: int = 0,
    realign_mode: RealignMode = "kr_only",
    chunk_caches: Sequence[Sequence[MLALayerCache]] | None = None,
    ref_full: tuple[torch.Tensor, list[MLALayerCache], list[torch.Tensor]] | None = None,
    update_check_layer_all: bool = False,
    cache_fp8_fmt: FP8Format | None = None,
    cache_scale_mode: ScaleMode = "per_token_head",
    cache_kr_fp16: bool = False,
    requantize_kr_after_rerope: bool = True,
) -> MLABlendRunResult:
    """Evaluate a CacheBlend strategy adapted to MLA ``(c_kv, k_r)`` caches."""
    if not chunks:
        raise ValueError("chunks must be non-empty")
    valid_strategies = ("full", "naive", "random", "boundary", "hkvd_latent", "hkvd_decompressed")
    if strategy not in valid_strategies:
        raise ValueError(f"Unsupported strategy {strategy!r}; expected one of {valid_strategies}")
    if not (0.0 <= recompute_ratio <= 1.0):
        raise ValueError(f"recompute_ratio must be in [0, 1], got {recompute_ratio}")
    if not (0 <= check_layer < model.n_layers):
        raise ValueError(f"check_layer must be in [0, {model.n_layers - 1}], got {check_layer}")

    chunk_lengths = [c.shape[1] for c in chunks]
    first_chunk_len = chunk_lengths[0]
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
        merged_ctx = model.concatenate_chunk_caches(
            chunk_caches,
            realign_mode=realign_mode,
            cache_fp8_fmt=cache_fp8_fmt,
            cache_scale_mode=cache_scale_mode,
            cache_kr_fp16=cache_kr_fp16,
            requantize_kr_after_rerope=requantize_kr_after_rerope,
        )

        # Measure per-layer latent and decompressed-KV deviation vs exact full prefill.
        layer_latent_devs: list[float] = []
        layer_decomp_devs: list[float] = []
        for li, layer in enumerate(model.layers):
            ref_c = ref_caches[li].c_kv[:, :n_ctx, :]
            ref_r = ref_caches[li].k_r[:, :n_ctx, :]
            m_c = merged_ctx[li].c_kv
            m_r = merged_ctx[li].k_r
            layer_latent_devs.append(
                float(
                    compute_latent_deviation(
                        ref_c, ref_r, m_c, m_r, metric=deviation_metric, score_mode=latent_score_mode
                    )
                    .mean()
                    .item()
                )
            )
            ref_k, ref_v = layer.decompress_kv(ref_c, ref_r)
            m_k, m_v = layer.decompress_kv(m_c, m_r)
            layer_decomp_devs.append(
                float(
                    _compute_decompressed_kv_deviation(ref_k, ref_v, m_k, m_v, metric=deviation_metric)
                    .mean()
                    .item()
                )
            )

        bsz = query.shape[0]
        zeros_q_c = torch.zeros(bsz, n_q, model.kv_lora_rank, device=device, dtype=query.dtype)
        zeros_q_r = torch.zeros(bsz, n_q, model.qk_rope_head_dim, device=device, dtype=query.dtype)

        rho_all: float | None = None
        rho_non_prefix: float | None = None
        topk_overlap: float | None = None

        if strategy == "full":
            h_out = ref_h.clone()
            final_attn = ref_attns[-1].clone()
            final_c_ctx = ref_caches[-1].c_kv[:, :n_ctx, :].clone()
            final_r_ctx = ref_caches[-1].k_r[:, :n_ctx, :].clone()
            sel_ctx = torch.arange(n_ctx, device=device, dtype=torch.long)
            req_ratio = 1.0
            used_check: int | None = None
        else:
            req_ratio = 0.0 if strategy == "naive" else recompute_ratio
            k_budget = max(0, min(n_ctx, int(round(req_ratio * n_ctx))))
            final_c_ctx = merged_ctx[-1].c_kv.clone()
            final_r_ctx = merged_ctx[-1].k_r.clone()

            if strategy == "naive":
                sel_ctx = torch.empty(0, device=device, dtype=torch.long)
                used_check = None
                h_q = query
                attn_q = torch.zeros_like(query)
                for li, layer in enumerate(model.layers):
                    base_c = torch.cat([merged_ctx[li].c_kv, zeros_q_c], dim=1)
                    base_r = torch.cat([merged_ctx[li].k_r, zeros_q_r], dim=1)
                    h_q, c_upd, r_upd, attn_q = layer.forward_partial(
                        h_q,
                        query_indices,
                        base_c,
                        base_r,
                        full_pos,
                        update_kv=True,
                    )
                    if li == model.n_layers - 1:
                        final_c_ctx = c_upd[:, :n_ctx, :]
                        final_r_ctx = r_upd[:, :n_ctx, :]
                h_out = x_all.clone()
                h_out[:, n_ctx:, :] = h_q
                final_attn = torch.zeros_like(x_all)
                final_attn[:, n_ctx:, :] = attn_q

            elif strategy in ("hkvd_latent", "hkvd_decompressed"):
                used_check = check_layer
                h_all = x_all.clone()
                all_indices = torch.arange(n_total, device=device, dtype=torch.long)
                last_attn = torch.zeros_like(x_all)
                for li in range(check_layer):
                    layer = model.layers[li]
                    base_c = torch.cat([merged_ctx[li].c_kv, zeros_q_c], dim=1)
                    base_r = torch.cat([merged_ctx[li].k_r, zeros_q_r], dim=1)
                    c_q, r_q = layer.compress_kv(h_all[:, n_ctx:, :], full_pos[n_ctx:])
                    base_c[:, n_ctx:, :] = c_q
                    base_r[:, n_ctx:, :] = r_q
                    h_all, _, _, last_attn = layer.forward_partial(
                        h_all,
                        all_indices,
                        base_c,
                        base_r,
                        full_pos,
                        update_kv=False,
                    )

                check_blk = model.layers[check_layer]
                c_ctx_new, r_ctx_new = check_blk.compress_kv(h_all[:, :n_ctx, :], full_pos[:n_ctx])
                c_ctx_cached = merged_ctx[check_layer].c_kv
                r_ctx_cached = merged_ctx[check_layer].k_r

                dev_latent = compute_latent_deviation(
                    c_ctx_new,
                    r_ctx_new,
                    c_ctx_cached,
                    r_ctx_cached,
                    metric=deviation_metric,
                    score_mode=latent_score_mode,
                )
                k_new, v_new = check_blk.decompress_kv(c_ctx_new, r_ctx_new)
                k_cached, v_cached = check_blk.decompress_kv(c_ctx_cached, r_ctx_cached)
                dev_decomp = _compute_decompressed_kv_deviation(
                    k_new, v_new, k_cached, v_cached, metric=deviation_metric
                )

                rho_all = spearman_rho(dev_latent, dev_decomp)
                if first_chunk_len < n_ctx - 1:
                    rho_non_prefix = spearman_rho(
                        dev_latent[first_chunk_len:], dev_decomp[first_chunk_len:]
                    )
                sel_latent = _select_topk(dev_latent, k_budget, device)
                sel_decomp = _select_topk(dev_decomp, k_budget, device)
                if k_budget > 0:
                    inter = len(set(sel_latent.tolist()) & set(sel_decomp.tolist()))
                    topk_overlap = inter / float(k_budget)

                sel_ctx = sel_latent if strategy == "hkvd_latent" else sel_decomp
                active_indices = torch.cat([sel_ctx, query_indices], dim=0)
                h_active = h_all.index_select(1, active_indices)
                h_out = h_all.clone()
                final_attn = last_attn.clone()

                for li in range(check_layer, model.n_layers):
                    layer = model.layers[li]
                    if li == check_layer and update_check_layer_all:
                        # Reuse the already-projected L1 (c_kv, k_r) for all context tokens (0 extra FLOPs).
                        base_c = torch.cat([c_ctx_new, zeros_q_c], dim=1)
                        base_r = torch.cat([r_ctx_new, zeros_q_r], dim=1)
                        c_q, r_q = layer.compress_kv(h_all[:, n_ctx:, :], full_pos[n_ctx:])
                        base_c[:, n_ctx:, :] = c_q
                        base_r[:, n_ctx:, :] = r_q
                        h_active, c_upd, r_upd, attn_active = layer.forward_partial(
                            h_active,
                            active_indices,
                            base_c,
                            base_r,
                            full_pos,
                            update_kv=False,
                        )
                    else:
                        base_c = torch.cat([merged_ctx[li].c_kv, zeros_q_c], dim=1)
                        base_r = torch.cat([merged_ctx[li].k_r, zeros_q_r], dim=1)
                        h_active, c_upd, r_upd, attn_active = layer.forward_partial(
                            h_active,
                            active_indices,
                            base_c,
                            base_r,
                            full_pos,
                            update_kv=True,
                        )
                    if li == model.n_layers - 1:
                        h_out[:, active_indices, :] = h_active
                        final_attn[:, active_indices, :] = attn_active
                        final_c_ctx = c_upd[:, :n_ctx, :]
                        final_r_ctx = r_upd[:, :n_ctx, :]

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
                    base_c = torch.cat([merged_ctx[li].c_kv, zeros_q_c], dim=1)
                    base_r = torch.cat([merged_ctx[li].k_r, zeros_q_r], dim=1)
                    h_active, c_upd, r_upd, attn_active = layer.forward_partial(
                        h_active,
                        active_indices,
                        base_c,
                        base_r,
                        full_pos,
                        update_kv=True,
                    )
                    if li == model.n_layers - 1:
                        h_out[:, active_indices, :] = h_active
                        final_attn[:, active_indices, :] = attn_active
                        final_c_ctx = c_upd[:, :n_ctx, :]
                        final_r_ctx = r_upd[:, :n_ctx, :]

    q_cos, q_max, q_rel = _compare_tensors(h_out[:, n_ctx:, :], ref_h[:, n_ctx:, :])
    attn_q_cos, attn_q_max, attn_q_rel = _compare_tensors(
        final_attn[:, n_ctx:, :], ref_attns[-1][:, n_ctx:, :]
    )

    last_layer = model.layers[-1]
    ref_c_last = ref_caches[-1].c_kv[:, :n_ctx, :]
    ref_r_last = ref_caches[-1].k_r[:, :n_ctx, :]
    final_k_ctx, final_v_ctx = last_layer.decompress_kv(final_c_ctx, final_r_ctx)
    ref_k_ctx, ref_v_ctx = last_layer.decompress_kv(ref_c_last, ref_r_last)
    # K has dim (d_nope + d_rope), V has dim d_v; concatenate along channel dim for KV fidelity.
    kv_cos, kv_max, kv_rel = _compare_tensors(
        torch.cat((final_k_ctx, final_v_ctx), dim=-1),
        torch.cat((ref_k_ctx, ref_v_ctx), dim=-1),
    )
    c_cos, _, c_rel = _compare_tensors(final_c_ctx, ref_c_last)
    r_cos, _, r_rel = _compare_tensors(final_r_ctx, ref_r_last)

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
    return MLABlendRunResult(
        strategy=strategy,
        realign_mode=realign_mode,
        latent_score_mode=latent_score_mode,
        cache_fp8_fmt=cache_fp8_fmt,
        recompute_ratio_requested=req_ratio,
        recompute_ratio_actual=float(sel_ctx.numel()) / max(n_ctx, 1),
        num_ctx_tokens=n_ctx,
        num_query_tokens=n_q,
        selected_ctx_indices=tuple(int(i) for i in sel_ctx.tolist()),
        check_layer=used_check,
        update_check_layer_all=update_check_layer_all,
        layer_latent_deviations=tuple(layer_latent_devs),
        layer_decompressed_deviations=tuple(layer_decomp_devs),
        latent_vs_decomp_spearman_all=rho_all,
        latent_vs_decomp_spearman_non_prefix=rho_non_prefix,
        latent_vs_decomp_topk_overlap=topk_overlap,
        final_c_kv_cos_sim=c_cos,
        final_c_kv_rel_l2_err=c_rel,
        final_kr_cos_sim=r_cos,
        final_kr_rel_l2_err=r_rel,
        hidden_out=h_out,
        final_attn_out=final_attn,
        metrics=metrics,
    )


# ---------------------------------------------------------------------------
# Analytical TTFT, storage-tier & NVMe crossover simulation (NOT measured)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MLAAnalyticalTTFTResult:
    """Analytical roofline TTFT estimate for GQA/MLA CacheBlend (not measured)."""

    model: str
    hardware: str
    compute_precision: Precision
    scheme: AnalyticalScheme
    scale_mode: str
    storage_tier: StorageTier
    num_ctx_tokens: int
    num_query_tokens: int
    recompute_ratio: float
    include_check_overhead: bool
    check_score_mode: CheckScoreMode
    bytes_per_tok_per_layer: float
    cached_kv_gb: float
    full_ttft_ms: float
    check_kv_proj_ms: float
    compute_ms: float
    kv_fetch_ms: float
    ttft_serialized_ms: float
    ttft_pipelined_ms: float
    speedup_serialized: float
    speedup_pipelined: float
    bound_regime: Literal["compute_only", "io_bound", "recompute_bound"]
    pipeline_hides_compute: bool
    pipeline_hides_fetch: bool
    simulation_tag: str = SIMULATION_TAG


@dataclass(frozen=True)
class CrossoverAnalysis:
    """Analytical I/O-bound -> recompute-bound crossover metrics (not measured)."""

    scheme: AnalyticalScheme
    storage_tier: StorageTier
    num_ctx_tokens: int
    num_query_tokens: int
    reference_ratio: float
    cached_kv_gb: float
    kv_fetch_ms: float
    compute_ms_at_ref: float
    check_kv_proj_ms: float
    crossover_recompute_ratio: float | None
    crossover_raw_bw_gbs: float
    crossover_eff_bw_gbs: float
    bound_at_ref: Literal["compute_only", "io_bound", "recompute_bound"]
    simulation_tag: str = SIMULATION_TAG


def _resolve_compute_tflops(h: HardwareSpec, precision: Precision) -> float:
    if precision == "fp4" and h.fp4_tflops:
        return h.fp4_tflops
    if precision in ("fp4", "fp8") and h.fp8_tflops:
        return h.fp8_tflops
    return h.bf16_tflops


def _check_kv_proj_flops(
    scheme: AnalyticalScheme,
    m: ModelSpec,
    geom: KVModelGeometry,
    num_ctx_tokens: int,
    check_score_mode: CheckScoreMode,
) -> float:
    if scheme == "gqa_fp16":
        kv_dim = geom.n_kv_heads * geom.gqa_head_dim
        return 2.0 * (2.0 * m.d_model * kv_dim) * num_ctx_tokens
    latent_proj = 2.0 * m.d_model * (geom.kv_lora_rank + geom.qk_rope_head_dim) * num_ctx_tokens
    if check_score_mode == "latent":
        return latent_proj
    # Decompressing c_kv into full per-head K_nope and V adds W_UK + W_UV matmuls.
    decomp_flops = (
        2.0
        * geom.kv_lora_rank
        * geom.n_heads
        * (geom.qk_nope_head_dim + geom.v_head_dim)
        * num_ctx_tokens
    )
    return latent_proj + decomp_flops


def estimate_mla_blend_ttft(
    recompute_ratio: float,
    scheme: AnalyticalScheme = "mla_fp8_e4m3",
    model: ModelSpec | str = DEFAULT_ANALYTICAL_MODEL,
    geom: KVModelGeometry = DEFAULT_KV_GEOMETRY,
    hw: HardwareSpec | str = "h200",
    compute_precision: Precision = "fp8",
    storage_tier: StorageTier = "nvme",
    scale_mode: ScaleMode = "per_token_head",
    num_ctx_tokens: int = 24576,
    num_query_tokens: int = 512,
    include_check_overhead: bool = True,
    check_score_mode: CheckScoreMode = "latent",
) -> MLAAnalyticalTTFTResult:
    """Analytical roofline TTFT for GQA-FP16, MLA-FP16, and MLA-FP8 CacheBlend.

    Reuses ``fp8_kv.compute_kv_storage_stats`` for exact KV payload + FP32 scale
    bytes, and follows the ``kv_blend.estimate_blend_ttft`` roofline conventions
    (``COMPUTE_EFFICIENCY``, ``MEMORY_EFFICIENCY``, layer-wise fetch/compute
    pipelining). NOTE: Analytical simulation, not a hardware measurement.
    """
    m = MODEL_PRESETS[model] if isinstance(model, str) else model
    h = HARDWARE_PRESETS[hw] if isinstance(hw, str) else hw
    if m.n_layers != geom.n_layers:
        raise ValueError(
            f"model.n_layers ({m.n_layers}) must match geom.n_layers ({geom.n_layers})"
        )
    if scheme not in DEFAULT_ANALYTICAL_SCHEMES:
        raise ValueError(f"Unsupported scheme {scheme!r}; expected {DEFAULT_ANALYTICAL_SCHEMES}")
    if not (0.0 <= recompute_ratio <= 1.0):
        raise ValueError(f"recompute_ratio must be in [0, 1], got {recompute_ratio}")
    if storage_tier not in ("hbm", "ram", "nvme"):
        raise ValueError(f"Unsupported storage_tier {storage_tier!r}")
    if num_ctx_tokens < 1 or num_query_tokens < 1:
        raise ValueError("num_ctx_tokens and num_query_tokens must be >= 1")
    if check_score_mode not in ("latent", "decompressed"):
        raise ValueError(
            f"Unsupported check_score_mode {check_score_mode!r}; expected 'latent' or 'decompressed'"
        )

    eff_tflops = _resolve_compute_tflops(h, compute_precision) * COMPUTE_EFFICIENCY
    eff_hbm_bw = h.hbm_bw_gbs * MEMORY_EFFICIENCY

    kv_stats = compute_kv_storage_stats(
        seq_len=num_ctx_tokens,
        scheme=scheme,
        scale_mode=scale_mode,
        geom=geom,
        hw_keys=(),
    )
    bptl = float(kv_stats["bytes_per_tok_per_layer"])
    cached_kv_bytes = float(kv_stats["total_bytes"])
    n_total = num_ctx_tokens + num_query_tokens
    full_kv_bytes = n_total * m.n_layers * bptl
    w_bytes = m.active_params_b * 1e9 * WEIGHT_BYTES_PER_PARAM[compute_precision]

    full_lin_flops = 2.0 * (m.active_params_b * 1e9) * n_total
    full_attn_flops = 2.0 * m.n_layers * (n_total**2) * m.d_model
    full_flops = full_lin_flops + full_attn_flops
    full_bytes = w_bytes + full_kv_bytes
    full_ttft_s = max(full_flops / (eff_tflops * 1e12), full_bytes / (eff_hbm_bw * 1e9))

    check_kv_proj_flops = 0.0
    if recompute_ratio >= 1.0 and not include_check_overhead:
        comp_s = full_ttft_s
        fetch_s = 0.0
    else:
        k_ctx = recompute_ratio * num_ctx_tokens
        k_per_layer = k_ctx + num_query_tokens
        params_per_layer = (m.active_params_b * 1e9) / m.n_layers
        sel_lin_per_layer = 2.0 * params_per_layer * k_per_layer
        sel_attn_per_layer = 4.0 * m.d_model * (
            k_ctx * (num_ctx_tokens * 0.5) + num_query_tokens * (num_ctx_tokens + num_query_tokens * 0.5)
        )
        n_sel_layers = m.n_layers
        check_flops = 0.0
        if include_check_overhead and recompute_ratio < 1.0:
            n_sel_layers = max(0, m.n_layers - 1)
            layer0_flops = 2.0 * params_per_layer * n_total + 2.0 * (n_total**2) * m.d_model
            check_kv_proj_flops = _check_kv_proj_flops(
                scheme, m, geom, num_ctx_tokens, check_score_mode
            )
            check_flops = layer0_flops + check_kv_proj_flops

        total_flops = check_flops + n_sel_layers * (sel_lin_per_layer + sel_attn_per_layer)
        comp_bytes = w_bytes + full_kv_bytes
        comp_s = max(total_flops / (eff_tflops * 1e12), comp_bytes / (eff_hbm_bw * 1e9))

        if storage_tier == "hbm":
            fetch_s = 0.0
        elif storage_tier == "ram":
            if h.ram_bw_gbs <= 0:
                raise ValueError(f"Hardware {h.key!r} has no separate RAM tier")
            fetch_s = cached_kv_bytes / (h.ram_bw_gbs * MEMORY_EFFICIENCY * 1e9)
        else:
            fetch_s = cached_kv_bytes / (h.nvme_bw_gbs * MEMORY_EFFICIENCY * 1e9)

    if fetch_s == 0.0:
        ttft_serial_s = comp_s
        ttft_pipe_s = comp_s
        bound: Literal["compute_only", "io_bound", "recompute_bound"] = "compute_only"
    else:
        ttft_serial_s = fetch_s + comp_s
        t_fetch_l = fetch_s / m.n_layers
        t_comp_l = comp_s / m.n_layers
        ttft_pipe_s = t_fetch_l + t_comp_l + (m.n_layers - 1) * max(t_fetch_l, t_comp_l)
        bound = "io_bound" if fetch_s > comp_s else "recompute_bound"

    return MLAAnalyticalTTFTResult(
        model=m.key,
        hardware=h.key,
        compute_precision=compute_precision,
        scheme=scheme,
        scale_mode="none" if scheme.endswith("_fp16") else scale_mode,
        storage_tier=storage_tier,
        num_ctx_tokens=num_ctx_tokens,
        num_query_tokens=num_query_tokens,
        recompute_ratio=recompute_ratio,
        include_check_overhead=include_check_overhead,
        check_score_mode=check_score_mode,
        bytes_per_tok_per_layer=bptl,
        cached_kv_gb=cached_kv_bytes / 1e9,
        full_ttft_ms=full_ttft_s * 1000.0,
        check_kv_proj_ms=(check_kv_proj_flops / (eff_tflops * 1e12)) * 1000.0,
        compute_ms=comp_s * 1000.0,
        kv_fetch_ms=fetch_s * 1000.0,
        ttft_serialized_ms=ttft_serial_s * 1000.0,
        ttft_pipelined_ms=ttft_pipe_s * 1000.0,
        speedup_serialized=full_ttft_s / ttft_serial_s,
        speedup_pipelined=full_ttft_s / ttft_pipe_s,
        bound_regime=bound,
        pipeline_hides_compute=(fetch_s > 0.0 and comp_s <= fetch_s),
        pipeline_hides_fetch=(fetch_s > 0.0 and fetch_s <= comp_s),
    )


def analyze_io_compute_crossover(
    scheme: AnalyticalScheme = "mla_fp8_e4m3",
    storage_tier: StorageTier = "nvme",
    num_ctx_tokens: int = 24576,
    num_query_tokens: int = 512,
    reference_ratio: float = 0.15,
    model: ModelSpec | str = DEFAULT_ANALYTICAL_MODEL,
    geom: KVModelGeometry = DEFAULT_KV_GEOMETRY,
    hw: HardwareSpec | str = "h200",
    compute_precision: Precision = "fp8",
    scale_mode: ScaleMode = "per_token_head",
    include_check_overhead: bool = True,
    check_score_mode: CheckScoreMode = "latent",
) -> CrossoverAnalysis:
    """Solve the exact I/O-bound -> recompute-bound crossover (analytical simulation)."""
    ref = estimate_mla_blend_ttft(
        recompute_ratio=reference_ratio,
        scheme=scheme,
        model=model,
        geom=geom,
        hw=hw,
        compute_precision=compute_precision,
        storage_tier=storage_tier,
        scale_mode=scale_mode,
        num_ctx_tokens=num_ctx_tokens,
        num_query_tokens=num_query_tokens,
        include_check_overhead=include_check_overhead,
        check_score_mode=check_score_mode,
    )
    if storage_tier == "hbm":
        r_cross: float | None = 0.0
    else:
        lo = estimate_mla_blend_ttft(
            recompute_ratio=0.0,
            scheme=scheme,
            model=model,
            geom=geom,
            hw=hw,
            compute_precision=compute_precision,
            storage_tier=storage_tier,
            scale_mode=scale_mode,
            num_ctx_tokens=num_ctx_tokens,
            num_query_tokens=num_query_tokens,
            include_check_overhead=include_check_overhead,
            check_score_mode=check_score_mode,
        )
        hi = estimate_mla_blend_ttft(
            recompute_ratio=1.0,
            scheme=scheme,
            model=model,
            geom=geom,
            hw=hw,
            compute_precision=compute_precision,
            storage_tier=storage_tier,
            scale_mode=scale_mode,
            num_ctx_tokens=num_ctx_tokens,
            num_query_tokens=num_query_tokens,
            include_check_overhead=False,
            check_score_mode=check_score_mode,
        )
        if lo.compute_ms >= lo.kv_fetch_ms:
            r_cross = 0.0
        elif hi.compute_ms < hi.kv_fetch_ms:
            r_cross = None
        else:
            # Linear interpolation is exact in the compute-bound regime (r in [0, 1)).
            m = MODEL_PRESETS[model] if isinstance(model, str) else model
            h = HARDWARE_PRESETS[hw] if isinstance(hw, str) else hw
            eff_tflops = _resolve_compute_tflops(h, compute_precision) * COMPUTE_EFFICIENCY
            n_sel_layers = max(0, m.n_layers - 1) if include_check_overhead else m.n_layers
            params_per_layer = (m.active_params_b * 1e9) / m.n_layers
            slope_flops = n_sel_layers * (
                2.0 * params_per_layer * num_ctx_tokens
                + 2.0 * m.d_model * (num_ctx_tokens**2)
            )
            slope_ms = (slope_flops / (eff_tflops * 1e12)) * 1000.0
            r_exact = (lo.kv_fetch_ms - lo.compute_ms) / slope_ms
            r_cross = max(0.0, min(1.0, r_exact))

    eff_bw_gbs = ref.cached_kv_gb / (ref.compute_ms / 1000.0)
    raw_bw_gbs = eff_bw_gbs / MEMORY_EFFICIENCY
    return CrossoverAnalysis(
        scheme=scheme,
        storage_tier=storage_tier,
        num_ctx_tokens=num_ctx_tokens,
        num_query_tokens=num_query_tokens,
        reference_ratio=reference_ratio,
        cached_kv_gb=ref.cached_kv_gb,
        kv_fetch_ms=ref.kv_fetch_ms,
        compute_ms_at_ref=ref.compute_ms,
        check_kv_proj_ms=ref.check_kv_proj_ms,
        crossover_recompute_ratio=r_cross,
        crossover_raw_bw_gbs=raw_bw_gbs,
        crossover_eff_bw_gbs=eff_bw_gbs,
        bound_at_ref=ref.bound_regime,
    )


def _fmt_ctx(seq_len: int) -> str:
    return f"{seq_len // 1024}K" if seq_len % 1024 == 0 else str(seq_len)


def run_benchmark(
    ratios: Sequence[float] = (0.05, 0.10, 0.15, 0.25),
    seeds: Sequence[int] = (0, 1, 2),
    contexts: Sequence[int] = DEFAULT_RAG_CONTEXTS,
) -> str:
    """Run CPU MLA CacheBlend experiments + analytical comparisons and return Markdown."""
    torch.set_num_threads(1)
    t0 = time.perf_counter()

    chunk_lens = (64, 64, 64)
    query_len = 16
    n_layers = 4
    d_model = 64
    n_heads = 4
    kv_lora_rank = 16
    qk_nope_head_dim = 16
    qk_rope_head_dim = 8
    v_head_dim = 16

    def _mean(vals: Sequence[float]) -> float:
        return sum(vals) / len(vals)

    fixtures = []
    lat_dev_acc = [0.0] * n_layers
    dec_dev_acc = [0.0] * n_layers
    for seed in seeds:
        model = create_toy_mla_rag_model(
            n_layers=n_layers,
            d_model=d_model,
            n_heads=n_heads,
            kv_lora_rank=kv_lora_rank,
            qk_nope_head_dim=qk_nope_head_dim,
            qk_rope_head_dim=qk_rope_head_dim,
            v_head_dim=v_head_dim,
            seed=seed,
        )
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
        probe = run_mla_blend_strategy(
            model, chunks, query, "naive", chunk_caches=caches, ref_full=ref
        )
        for li in range(n_layers):
            lat_dev_acc[li] += probe.layer_latent_deviations[li]
            dec_dev_acc[li] += probe.layer_decompressed_deviations[li]
        fixtures.append((seed, model, chunks, query, caches, ref))

    kv_sizes = fixtures[0][1].layers[0].attn.kv_cache_bytes(seq_len=1, n_layers=1, dtype_bytes=2)
    mean_lat_devs = [d / len(fixtures) for d in lat_dev_acc]
    mean_dec_devs = [d / len(fixtures) for d in dec_dev_acc]

    specs: list[tuple[str, MLAStrategy, float, RealignMode]] = [
        ("Full recompute (exact)", "full", 1.0, "kr_only"),
        ("Naive (no re-RoPE)", "naive", 0.0, "none"),
        ("Naive (both rotated, corrupt)", "naive", 0.0, "both_corrupt"),
        ("Naive (k_r-only re-RoPE)", "naive", 0.0, "kr_only"),
    ]
    for r in ratios:
        specs.append((f"Random ({int(round(r * 100))}%)", "random", r, "kr_only"))
    for r in ratios:
        specs.append((f"Boundary/EPIC ({int(round(r * 100))}%)", "boundary", r, "kr_only"))
    for r in ratios:
        specs.append((f"HKVD-Latent ({int(round(r * 100))}%)", "hkvd_latent", r, "kr_only"))
    for r in ratios:
        specs.append((f"HKVD-Decomp KV ({int(round(r * 100))}%)", "hkvd_decompressed", r, "kr_only"))

    main_rows: list[str] = []
    hkvd_lat_15: dict[int, tuple[int, ...]] = {}
    bd_15: dict[int, tuple[int, ...]] = {}
    for label, strat, r, mode in specs:
        qc, qm, qr, aq, kvr, cr = [], [], [], [], [], []
        for seed, model, chunks, query, caches, ref in fixtures:
            res = run_mla_blend_strategy(
                model,
                chunks,
                query,
                strategy=strat,
                recompute_ratio=r,
                check_layer=1,
                deviation_metric="l1",
                latent_score_mode="latent_sum",
                seed=seed,
                realign_mode=mode,
                chunk_caches=caches,
                ref_full=ref,
                update_check_layer_all=False,
            )
            if abs(r - 0.15) < 1e-9 and strat == "hkvd_latent":
                hkvd_lat_15[seed] = res.selected_ctx_indices
            elif abs(r - 0.15) < 1e-9 and strat == "boundary":
                bd_15[seed] = res.selected_ctx_indices
            m = res.metrics
            qc.append(m.query_cos_sim)
            qm.append(m.query_max_abs_err)
            qr.append(m.query_rel_l2_err)
            aq.append(m.final_attn_query_cos_sim)
            kvr.append(m.final_kv_ctx_rel_l2_err)
            cr.append(res.final_c_kv_rel_l2_err)
        main_rows.append(
            f"| {label} | {r * 100:.0f}% | {_mean(qc):.5f} | {_mean(qm):.5f} | "
            f"{_mean(qr):.5f} | {_mean(aq):.5f} | {_mean(kvr):.5f} | {_mean(cr):.5f} |"
        )

    split_note = ""
    if hkvd_lat_15 and bd_15:
        overlaps = [
            len(set(hkvd_lat_15[s]) & set(bd_15[s])) / max(len(hkvd_lat_15[s]), 1)
            for s in seeds
            if s in hkvd_lat_15 and s in bd_15
        ]
        doc_a = _mean([sum(1 for i in hkvd_lat_15[s] if i < 64) for s in seeds])
        doc_b = _mean([sum(1 for i in hkvd_lat_15[s] if 64 <= i < 128) for s in seeds])
        doc_c = _mean([sum(1 for i in hkvd_lat_15[s] if i >= 128) for s in seeds])
        split_note = (
            f"At 15% budget, HKVD-Latent selects mean docA/docB/docC split = "
            f"{doc_a:.1f}/{doc_b:.1f}/{doc_c:.1f} tokens (0 from exact-prefix `docA`), "
            f"with {_mean(overlaps) * 100:.1f}% overlap with EPIC/Boundary leading tokens."
        )

    # Spearman rho rank correlation: latent-space HKVD vs decompressed-KV HKVD.
    corr_rows: list[str] = []
    for metric in ("l1", "l2"):
        for score_mode in ("latent_sum", "latent_concat", "c_kv_only"):
            ra_l, rn_l, ov_l, qr_l = [], [], [], []
            for seed, model, chunks, query, caches, ref in fixtures:
                res = run_mla_blend_strategy(
                    model,
                    chunks,
                    query,
                    strategy="hkvd_latent",
                    recompute_ratio=0.15,
                    check_layer=1,
                    deviation_metric=metric,  # type: ignore[arg-type]
                    latent_score_mode=score_mode,  # type: ignore[arg-type]
                    seed=seed,
                    chunk_caches=caches,
                    ref_full=ref,
                    update_check_layer_all=False,
                )
                assert res.latent_vs_decomp_spearman_all is not None
                assert res.latent_vs_decomp_spearman_non_prefix is not None
                assert res.latent_vs_decomp_topk_overlap is not None
                ra_l.append(res.latent_vs_decomp_spearman_all)
                rn_l.append(res.latent_vs_decomp_spearman_non_prefix)
                ov_l.append(res.latent_vs_decomp_topk_overlap)
                qr_l.append(res.metrics.query_rel_l2_err)
            corr_rows.append(
                f"| `{metric}` | `{score_mode}` | {_mean(ra_l):.4f} | {_mean(rn_l):.4f} | "
                f"{_mean(ov_l) * 100:.1f}% | {_mean(qr_l):.5f} |"
            )

    # Free check-layer latent update + FP8 latent-cache ablation.
    free_rows: list[str] = []
    for r in ratios:
        qc, qm, qr, aq, kvr, cr = [], [], [], [], [], []
        for seed, model, chunks, query, caches, ref in fixtures:
            res = run_mla_blend_strategy(
                model,
                chunks,
                query,
                strategy="hkvd_latent",
                recompute_ratio=r,
                check_layer=1,
                deviation_metric="l1",
                latent_score_mode="latent_sum",
                seed=seed,
                chunk_caches=caches,
                ref_full=ref,
                update_check_layer_all=True,
            )
            m = res.metrics
            qc.append(m.query_cos_sim)
            qm.append(m.query_max_abs_err)
            qr.append(m.query_rel_l2_err)
            aq.append(m.final_attn_query_cos_sim)
            kvr.append(m.final_kv_ctx_rel_l2_err)
            cr.append(res.final_c_kv_rel_l2_err)
        free_rows.append(
            f"| HKVD-Latent + free L1 update | {r * 100:.0f}% | {_mean(qc):.5f} | {_mean(qm):.5f} | "
            f"{_mean(qr):.5f} | {_mean(aq):.5f} | {_mean(kvr):.5f} | {_mean(cr):.5f} |"
        )

    fp8_rows: list[str] = []
    fp8_configs: list[tuple[str, FP8Format | None, bool, bool]] = [
        ("MLA-FP32 ref (HKVD-Latent, 15%)", None, False, False),
        ("MLA-FP8-E4M3 (HKVD-Latent, 15%)", "e4m3", False, False),
        ("MLA-FP8-E4M3 + k_r FP16 (15%)", "e4m3", True, False),
        ("MLA-FP8-E5M2 (HKVD-Latent, 15%)", "e5m2", False, False),
        ("MLA-FP8-E4M3 + free L1 (15%)", "e4m3", False, True),
    ]
    for label, fmt, kr_fp16, free_l1 in fp8_configs:
        qc, qr, kvr, cr, rhos = [], [], [], [], []
        for seed, model, chunks, query, caches, ref in fixtures:
            res = run_mla_blend_strategy(
                model,
                chunks,
                query,
                strategy="hkvd_latent",
                recompute_ratio=0.15,
                check_layer=1,
                deviation_metric="l1",
                latent_score_mode="latent_sum",
                seed=seed,
                chunk_caches=caches,
                ref_full=ref,
                update_check_layer_all=free_l1,
                cache_fp8_fmt=fmt,
                cache_scale_mode="per_token_head",
                cache_kr_fp16=kr_fp16,
            )
            assert res.latent_vs_decomp_spearman_non_prefix is not None
            qc.append(res.metrics.query_cos_sim)
            qr.append(res.metrics.query_rel_l2_err)
            kvr.append(res.metrics.final_kv_ctx_rel_l2_err)
            cr.append(res.final_c_kv_rel_l2_err)
            rhos.append(res.latent_vs_decomp_spearman_non_prefix)
        fp8_rows.append(
            f"| {label} | {_mean(qc):.5f} | {_mean(qr):.5f} | {_mean(kvr):.5f} | "
            f"{_mean(cr):.5f} | {_mean(rhos):.4f} |"
        )

    # Analytical TTFT & Tier comparison (16K / 24K / 64K over HBM, RAM, NVMe).
    scheme_labels: dict[AnalyticalScheme, str] = {
        "gqa_fp16": "GQA-FP16",
        "mla_fp16": "MLA-FP16",
        "mla_fp8_e4m3": "MLA-FP8-E4M3",
    }
    tier_rows: list[str] = []
    for ctx in contexts:
        for tier in ("hbm", "ram", "nvme"):
            for scheme in DEFAULT_ANALYTICAL_SCHEMES:
                t = estimate_mla_blend_ttft(
                    recompute_ratio=0.15,
                    scheme=scheme,
                    model=DEFAULT_ANALYTICAL_MODEL,
                    geom=DEFAULT_KV_GEOMETRY,
                    hw="h200",
                    compute_precision="fp8",
                    storage_tier=tier,
                    scale_mode="per_token_head",
                    num_ctx_tokens=ctx,
                    num_query_tokens=512,
                    include_check_overhead=True,
                    check_score_mode="latent",
                )
                tier_rows.append(
                    f"| {_fmt_ctx(ctx)} | `{scheme_labels[scheme]}` | {tier.upper()} "
                    f"| {t.cached_kv_gb:.2f} | {t.full_ttft_ms:.1f} | {t.compute_ms:.1f} "
                    f"| {t.kv_fetch_ms:.1f} | {t.ttft_pipelined_ms:.1f} "
                    f"| {t.speedup_pipelined:.2f}x | `{t.bound_regime}` |"
                )

    # NVMe I/O-bound -> recompute-bound crossover table across 16K/24K/64K and r=5/10/15/25%.
    cross_rows: list[str] = []
    for ctx in contexts:
        for scheme in DEFAULT_ANALYTICAL_SCHEMES:
            cx = analyze_io_compute_crossover(
                scheme=scheme,
                storage_tier="nvme",
                num_ctx_tokens=ctx,
                num_query_tokens=512,
                reference_ratio=0.15,
                model=DEFAULT_ANALYTICAL_MODEL,
                geom=DEFAULT_KV_GEOMETRY,
                hw="h200",
                compute_precision="fp8",
                scale_mode="per_token_head",
                include_check_overhead=True,
                check_score_mode="latent",
            )
            decomp_t = estimate_mla_blend_ttft(
                recompute_ratio=0.15,
                scheme=scheme,
                model=DEFAULT_ANALYTICAL_MODEL,
                geom=DEFAULT_KV_GEOMETRY,
                hw="h200",
                compute_precision="fp8",
                storage_tier="nvme",
                num_ctx_tokens=ctx,
                num_query_tokens=512,
                include_check_overhead=True,
                check_score_mode="decompressed",
            )
            r_cells = []
            for rr in ratios:
                rt = estimate_mla_blend_ttft(
                    recompute_ratio=rr,
                    scheme=scheme,
                    model=DEFAULT_ANALYTICAL_MODEL,
                    geom=DEFAULT_KV_GEOMETRY,
                    hw="h200",
                    compute_precision="fp8",
                    storage_tier="nvme",
                    num_ctx_tokens=ctx,
                    num_query_tokens=512,
                    include_check_overhead=True,
                    check_score_mode="latent",
                )
                tag = "IO" if rt.bound_regime == "io_bound" else "COMP"
                r_cells.append(f"{rt.ttft_pipelined_ms:.1f} ({tag})")
            r_star = (
                "never"
                if cx.crossover_recompute_ratio is None
                else f"{cx.crossover_recompute_ratio * 100:.1f}%"
            )
            cross_rows.append(
                f"| {_fmt_ctx(ctx)} | `{scheme_labels[scheme]}` | {cx.cached_kv_gb:.2f} "
                f"| {cx.kv_fetch_ms:.1f} | {cx.check_kv_proj_ms:.1f} ({decomp_t.check_kv_proj_ms:.1f}) "
                f"| {' | '.join(r_cells)} | {r_star} | {cx.crossover_raw_bw_gbs:.1f} |"
            )

    elapsed = time.perf_counter() - t0
    r_headers = " | ".join(f"r={int(round(rr * 100))}% ms (bound)*" for rr in ratios)
    r_sep = "|---:" * len(ratios)
    h = HARDWARE_PRESETS["h200"]
    m = MODEL_PRESETS[DEFAULT_ANALYTICAL_MODEL]

    lines = [
        "### MLA CacheBlend: HKVD Selective Recompute on Compressed Latent Caches",
        "",
        f"> Environment: `{platform.machine()}`, `Python {platform.python_version()}`, "
        f"`PyTorch {torch.__version__}`, CPU-only (1 thread), runtime `{elapsed:.2f}s`.",
        ">",
        "> **Methodology note:** Sections 1-3 report **real CPU PyTorch tensor metrics** on a "
        f"4-layer MLA model (`d_model={d_model}, H={n_heads}, d_c={kv_lora_rank}, "
        f"d_nope={qk_nope_head_dim}, d_rope={qk_rope_head_dim}, d_v={v_head_dim}`, "
        f"`{kv_sizes['compression_ratio']:.2f}x` KV compression vs. MHA). Sections 4-5 are "
        "**analytical simulation, not hardware measurement**, built on `hw_sim.py` and "
        "`fp8_kv.compute_kv_storage_stats`.",
        "",
        "#### 1. Real CPU PyTorch Accuracy: RoPE Alignment & HKVD Scoring (strict budget parity)",
        "",
        f"Workload: `[docA(64), docB(64), docC(64), query(16)]` (`N_ctx=192`, `N_q=16`), "
        f"averaged over {len(seeds)} seeds (`{list(seeds)}`), `check_layer=1`, "
        "`deviation_metric='l1'`, `latent_score_mode='latent_sum'`, `update_check_layer_all=False`.",
        "",
        "| Strategy | Recomp % | Query Cos Sim | Query Max Abs Err | Query Rel L2 Err | "
        "Final-Attn Q Cos | Final-KV Rel L2 | Final-c_kv Rel L2 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        *main_rows,
        "",
        "Mean standalone-vs-full L1 deviation per layer (`k_r`-only re-RoPE): "
        "latent "
        + ", ".join(f"L{li}={d:.6f}" for li, d in enumerate(mean_lat_devs))
        + "; decompressed KV "
        + ", ".join(f"L{li}={d:.6f}" for li, d in enumerate(mean_dec_devs))
        + ".",
        split_note,
        "",
        "#### 2. Latent-Space vs. Decompressed-KV HKVD Rank Correlation (real CPU PyTorch, r=15%)",
        "",
        "Spearman rho uses exact average-tie ranking. `docB+docC` excludes exact-prefix `docA` "
        "where deviations are `~0` (floating-point rounding noise).",
        "",
        "| Metric | Latent Score Mode | Spearman rho (all) | Spearman rho (docB+docC) | Top-15% Overlap | Query Rel L2 |",
        "|---|---|---:|---:|---:|---:|",
        *corr_rows,
        "",
        "#### 3. Free Check-Layer Latent Update & FP8 Latent-Cache Ablation (real CPU PyTorch)",
        "",
        "Reusing L1 `(c_kv, k_r)` already projected for HKVD scoring adds zero FLOPs.",
        "",
        "| Strategy | Recomp % | Query Cos Sim | Query Max Abs Err | Query Rel L2 Err | "
        "Final-Attn Q Cos | Final-KV Rel L2 | Final-c_kv Rel L2 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        *free_rows,
        "",
        "FP8 latent-cache quantization uses `fp8_kv.fake_quantize_fp8` (`scale_mode='per_token_head'`, "
        "`head_dim=None, token_dim=1`), dequantizing before `k_r`-only re-RoPE and re-quantizing "
        "rotated `k_r` unless `k_r` is kept in FP16:",
        "",
        "| FP8 Cache Variant (r=15%) | Query Cos Sim | Query Rel L2 | Final-KV Rel L2 | "
        "Final-c_kv Rel L2 | Spearman rho (docB+docC) |",
        "|---|---:|---:|---:|---:|---:|",
        *fp8_rows,
        "",
        "#### 4. Analytical TTFT & Tier Comparison at r=15% (analytical simulation, not hardware measurement)",
        "",
        f"Active-compute roofline: `{m.key}` (`{m.active_params_b:.0f}B` active, `{m.n_layers}L`, "
        f"`d_model={m.d_model}`) paired with `{DEFAULT_KV_GEOMETRY.label}` on `{h.key}` "
        f"(FP8 `{h.fp8_tflops:.0f} TFLOPS`, HBM `{h.hbm_bw_gbs:.0f} GB/s`, RAM `{h.ram_bw_gbs:.0f} GB/s`, "
        f"NVMe `{h.nvme_bw_gbs:.0f} GB/s`; `COMPUTE_EFFICIENCY={COMPUTE_EFFICIENCY}`, "
        f"`MEMORY_EFFICIENCY={MEMORY_EFFICIENCY}`), `N_q=512`, `B=1`, `check_score_mode='latent'`. "
        "Note: total MoE weights exceed one H200; this models the per-GPU active-parameter prefill roofline.",
        "",
        "| Ctx | Scheme | Tier | KV GB* | Full TTFT ms* | Compute ms* | Fetch ms* | "
        "Pipe TTFT ms* | Pipe Spd* | Bound* |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---|",
        *tier_rows,
        "",
        "#### 5. NVMe I/O-Bound -> Recompute-Bound Crossover (analytical simulation, not hardware measurement)",
        "",
        f"`NVMe = {h.nvme_bw_gbs:.0f} GB/s` raw (`{h.nvme_bw_gbs * MEMORY_EFFICIENCY:.1f} GB/s` effective). "
        "`Check KV-Proj ms*` reports `latent (decompressed)` check-layer projection time. "
        "`Crossover r*` is the recompute ratio where compute equals NVMe fetch (above `r*`, "
        "pipelining hides NVMe I/O); `BW*` is the raw storage bandwidth required to hide fetch "
        "behind `r=15%` recompute.",
        "",
        f"| Ctx | Scheme | KV GB* | NVMe Fetch ms* | Check KV-Proj ms* | {r_headers} | Crossover r* | BW* @15% (GB/s)* |",
        f"|---:|---|---:|---:|---:{r_sep}|---:|---:|",
        *cross_rows,
        "",
        "> **Note**: Columns marked `*` are **analytical simulation, not hardware measurement**. "
        "Assumes 100% cache hit, ignores gather/scatter/kernel-launch overhead, and omits "
        "absorption FLOP differences during partial prefill.",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    print(run_benchmark())
