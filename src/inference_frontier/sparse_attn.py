"""DeepSeek-style NSA / DSA sparse attention reference & decode cost model.

Implements four causal / decode attention paths in PyTorch (CPU-friendly):
  (a) Dense causal softmax attention (reference baseline).
  (b) Sliding-window + attention sinks (StreamingLLM-style fixed pattern).
  (c) Block-compressed + top-k selected blocks + sliding window (NSA-style,
      Yuan et al., arXiv:2502.11089v2).
  (d) Low-dimensional MQA lightning indexer + fine-grained top-k token selection
      (DSA-style, DeepSeek-V3.2, arXiv:2512.02556v1).

Also provides an analytical decode KV-bytes-read and HBM-bandwidth latency model
across 8K, 32K, 128K, and 1M contexts using approximate published hardware specs
from ``inference_frontier.hw_sim.HARDWARE_PRESETS``.

DISCLAIMER:
    Decode byte/latency figures are an **analytical simulation, not hardware
    measurement**. Synthetic needle benchmarks run on CPU PyTorch without
    trained checkpoints; NSA uses mean-pooled compression with log-sum-exp
    branch gating and DSA uses a Johnson-Lindenstrauss low-dim projection as a
    proxy for a KL-warmed-up lightning indexer.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from inference_frontier.hw_sim import (
    HARDWARE_PRESETS,
    MEMORY_EFFICIENCY,
    MODEL_PRESETS,
    HardwareSpec,
)

BranchCombineMode = Literal["lse_gated", "fixed_equal"]
TaskMode = Literal["single_needle", "multi_needle"]
ModelArchKey = Literal["deepseek_v3_2_mla_fp8", "llama3_70b_gqa8_fp8"]


@dataclass(frozen=True)
class SparseAttnMetrics:
    """Measured CPU accuracy/recall metrics for one sparse attention run."""

    task: str
    method: str
    seq_len: int
    budget: int
    raw_kv_tokens_read: int
    compressed_tokens_read: int
    indexer_tokens_scanned: int
    cosine_similarity: float
    mass_recall: float
    max_abs_error: float
    needle_hit_rate: float


@dataclass(frozen=True)
class DecodeCostSpec:
    """Per-token per-layer KV layout for analytical decode bandwidth modeling."""

    key: str
    label: str
    n_layers: int
    main_kv_bytes_per_tok_layer: int
    indexer_bytes_per_tok_layer: int
    notes: str


@dataclass(frozen=True)
class DecodeCostRow:
    """Analytical decode KV-read and HBM-bandwidth time estimate (not measured)."""

    model_key: str
    hardware_key: str
    method: str
    seq_len: int
    total_cache_gb: float
    fits_kv_in_hbm: bool
    bytes_read_per_step_gb: float
    effective_read_fraction: float
    reduction_vs_dense: float
    hbm_time_ms: float
    simulation_tag: str = "analytical_simulation"


# Per-layer KV layouts (decimal GB = 1e9 bytes matches hw_sim bandwidth units).
# DeepSeek-V3.2 MLA FP8 layout matches published SGLang/V3.2 allocation:
#   main KV: 512B latent FP8 + 16B FP32 block-128 scales + 128B RoPE BF16 = 656 B/tok/layer
#   indexer: 128B shared MQA key FP8 + 4B FP32 block-128 scale = 132 B/tok/layer
# Layer count (61) matches hw_sim.MODEL_PRESETS["deepseek_v4_1_flash_763b_a16b"].
# Llama-3 70B GQA-8 FP8 dims come directly from hw_sim.MODEL_PRESETS["llama3_70b"].
_LLAMA3_70B = MODEL_PRESETS["llama3_70b"]
DECODE_COST_SPECS: dict[str, DecodeCostSpec] = {
    "deepseek_v3_2_mla_fp8": DecodeCostSpec(
        key="deepseek_v3_2_mla_fp8",
        label="DeepSeek-V3.2-class MLA FP8 (61L, 656B KV + 132B idx)",
        n_layers=MODEL_PRESETS["deepseek_v4_1_flash_763b_a16b"].n_layers,
        main_kv_bytes_per_tok_layer=656,
        indexer_bytes_per_tok_layer=132,
        notes="512B FP8 NoPE latent + 16B scales + 128B BF16 RoPE; 128B FP8 MQA indexer key + 4B scale.",
    ),
    "llama3_70b_gqa8_fp8": DecodeCostSpec(
        key="llama3_70b_gqa8_fp8",
        label="Llama-3 70B GQA-8 FP8 (80L, 2048B KV + 132B idx proxy)",
        n_layers=_LLAMA3_70B.n_layers,
        main_kv_bytes_per_tok_layer=2 * _LLAMA3_70B.n_kv_heads * _LLAMA3_70B.head_dim,
        indexer_bytes_per_tok_layer=132,
        notes="GQA-8 FP8 KV derived from hw_sim.MODEL_PRESETS['llama3_70b']; same 132B FP8 MQA indexer proxy.",
    ),
}


def _expand_kv(k: torch.Tensor, v: torch.Tensor, n_heads_q: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Expand KV heads to match ``n_heads_q`` for GQA/MQA attention."""
    n_heads_kv = k.shape[1]
    if n_heads_q % n_heads_kv != 0:
        raise ValueError(f"n_heads_q ({n_heads_q}) must be divisible by n_heads_kv ({n_heads_kv})")
    if n_heads_kv == n_heads_q:
        return k, v
    repeats = n_heads_q // n_heads_kv
    return k.repeat_interleave(repeats, dim=1), v.repeat_interleave(repeats, dim=1)


def _validate_qkv(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> tuple[int, int, int, int, int]:
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError(
            f"q, k, v must be 4D (B, H, T, D); got {tuple(q.shape)}, {tuple(k.shape)}, {tuple(v.shape)}"
        )
    if k.shape != v.shape:
        raise ValueError(f"k and v shapes must match; got {tuple(k.shape)} vs {tuple(v.shape)}")
    bsz, h_q, q_len, d_head = q.shape
    if k.shape[0] != bsz or k.shape[3] != d_head:
        raise ValueError(
            f"Incompatible batch/head_dim between q {tuple(q.shape)} and k {tuple(k.shape)}"
        )
    kv_len = k.shape[2]
    if q_len > kv_len:
        raise ValueError(f"q_len ({q_len}) cannot exceed kv_len ({kv_len})")
    if h_q % k.shape[1] != 0:
        raise ValueError(f"n_heads_q ({h_q}) must be divisible by n_heads_kv ({k.shape[1]})")
    return bsz, h_q, q_len, kv_len, d_head


def _default_q_positions(q_len: int, kv_len: int, device: torch.device) -> torch.Tensor:
    return torch.arange(kv_len - q_len, kv_len, device=device, dtype=torch.long)


def _gather_tokens_by_index(
    k_exp: torch.Tensor,
    v_exp: torch.Tensor,
    indices: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather KV entries for ``indices`` of shape ``(B, H, q_len, K)``."""
    bsz, h_q, q_len, k_sel = indices.shape
    d_head = k_exp.shape[-1]
    flat_idx = indices.reshape(bsz, h_q, q_len * k_sel).unsqueeze(-1).expand(-1, -1, -1, d_head)
    k_sel_t = k_exp.gather(dim=2, index=flat_idx).reshape(bsz, h_q, q_len, k_sel, d_head)
    v_sel_t = v_exp.gather(dim=2, index=flat_idx).reshape(bsz, h_q, q_len, k_sel, d_head)
    return k_sel_t, v_sel_t


def dense_causal_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float | None = None,
    return_attn: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Reference dense causal softmax attention supporting MHA, GQA, and MQA."""
    _, h_q, q_len, kv_len, d_head = _validate_qkv(q, k, v)
    if scale is None:
        scale = 1.0 / math.sqrt(d_head)

    k_exp, v_exp = _expand_kv(k, v, h_q)
    scores = torch.matmul(q, k_exp.transpose(-2, -1)) * scale

    q_pos = _default_q_positions(q_len, kv_len, q.device).unsqueeze(1)
    k_pos = torch.arange(kv_len, device=q.device, dtype=torch.long).unsqueeze(0)
    causal_mask = k_pos > q_pos
    scores = scores.masked_fill(causal_mask.unsqueeze(0).unsqueeze(0), float("-inf"))

    attn = F.softmax(scores, dim=-1)
    out = torch.matmul(attn, v_exp)
    if return_attn:
        return out, attn
    return out


def sliding_window_sink_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    num_sinks: int = 4,
    window_size: int = 60,
    scale: float | None = None,
    return_mask: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Causal attention attending only to initial sink tokens plus a local window."""
    bsz, h_q, q_len, kv_len, d_head = _validate_qkv(q, k, v)
    if num_sinks < 0 or window_size < 0:
        raise ValueError("num_sinks and window_size must be >= 0")
    if num_sinks == 0 and window_size == 0:
        raise ValueError("At least one of num_sinks or window_size must be > 0")
    if scale is None:
        scale = 1.0 / math.sqrt(d_head)

    k_exp, v_exp = _expand_kv(k, v, h_q)
    scores = torch.matmul(q, k_exp.transpose(-2, -1)) * scale

    q_pos = _default_q_positions(q_len, kv_len, q.device).unsqueeze(1)
    k_pos = torch.arange(kv_len, device=q.device, dtype=torch.long).unsqueeze(0)
    causal = k_pos <= q_pos
    is_sink = k_pos < num_sinks
    is_window = (q_pos - k_pos) < window_size
    allowed = causal & (is_sink | is_window)

    scores = scores.masked_fill(~allowed.unsqueeze(0).unsqueeze(0), float("-inf"))
    attn = F.softmax(scores, dim=-1)
    out = torch.matmul(attn, v_exp)
    if return_mask:
        return out, allowed.unsqueeze(0).unsqueeze(0).expand(bsz, h_q, q_len, kv_len)
    return out


def _branch_softmax(
    q_step: torch.Tensor,
    k_branch: torch.Tensor,
    v_branch: torch.Tensor,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute softmax output and log-sum-exp for ``q_step (B,H,1,D)``."""
    scores = torch.matmul(q_step, k_branch.transpose(-2, -1)) * scale  # (B, H, 1, N)
    lse = torch.logsumexp(scores, dim=-1, keepdim=True)  # (B, H, 1, 1)
    probs = torch.exp(scores - lse)
    out = torch.matmul(probs, v_branch)  # (B, H, 1, D)
    return out, lse


def nsa_sparse_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    block_size: int = 16,
    compress_stride: int = 16,
    select_block_size: int = 16,
    num_select_blocks: int = 1,
    window_size: int = 16,
    combine_mode: BranchCombineMode = "lse_gated",
    scale: float | None = None,
    return_metadata: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor | int]]:
    """NSA-style 3-branch sparse attention (compressed + selected + sliding window).

    Follows the branch structure of Native Sparse Attention (arXiv:2502.11089v2)
    for causal/decode execution:
      1. Compression branch: mean-pools contiguous/strided blocks prior to the
         sliding window into compressed KV summaries (untrained proxy for NSA's
         learned block MLP).
      2. Selection branch: scores candidate selection blocks strictly outside
         the sliding window by aggregating compression attention scores across
         all heads in each KV group, then attends over the raw KV tokens of the
         top-``num_select_blocks`` blocks.
      3. Sliding-window branch: attends over the most recent ``window_size``
         causal tokens.

    Branches are combined via normalized log-sum-exp weights (``lse_gated``,
    an untrained proxy for NSA's learned sigmoid branch gates) or equal
    ``1/3`` weights (``fixed_equal``).
    """
    bsz, h_q, q_len, kv_len, d_head = _validate_qkv(q, k, v)
    if block_size < 1 or compress_stride < 1 or select_block_size < 1:
        raise ValueError("block_size, compress_stride, and select_block_size must be >= 1")
    if num_select_blocks < 0 or window_size < 1:
        raise ValueError("num_select_blocks must be >= 0 and window_size must be >= 1")
    if combine_mode not in ("lse_gated", "fixed_equal"):
        raise ValueError(f"Unsupported combine_mode: {combine_mode!r}")
    if scale is None:
        scale = 1.0 / math.sqrt(d_head)

    k_exp, v_exp = _expand_kv(k, v, h_q)
    h_kv = k.shape[1]
    group_size = h_q // h_kv
    q_positions = _default_q_positions(q_len, kv_len, q.device)

    outputs: list[torch.Tensor] = []
    fine_masks: list[torch.Tensor] = []
    max_cmp_read = 0
    max_raw_read = 0

    for qi in range(q_len):
        t = int(q_positions[qi].item())
        q_step = q[:, :, qi : qi + 1, :]  # (B, H_q, 1, D)
        causal_len = t + 1
        win_start = max(0, causal_len - window_size)

        # Sliding-window branch (always present).
        k_win = k_exp[:, :, win_start:causal_len, :]
        v_win = v_exp[:, :, win_start:causal_len, :]
        o_win, lse_win = _branch_softmax(q_step, k_win, v_win, scale)
        branch_outs = [o_win]
        branch_lses = [lse_win]

        fine_mask = torch.zeros(bsz, h_q, 1, kv_len, dtype=torch.bool, device=q.device)
        fine_mask[:, :, :, win_start:causal_len] = True
        raw_count = causal_len - win_start
        cmp_count = 0

        # Non-window prefix available for compression and selection.
        prefix_len = win_start
        if prefix_len >= block_size:
            starts = list(range(0, prefix_len - block_size + 1, compress_stride))
            n_cmp = len(starts)
            cmp_count = n_cmp
            k_cmp = torch.stack(
                [k_exp[:, :, s : s + block_size, :].mean(dim=2) for s in starts], dim=2
            )
            v_cmp = torch.stack(
                [v_exp[:, :, s : s + block_size, :].mean(dim=2) for s in starts], dim=2
            )
            cmp_scores = torch.matmul(q_step, k_cmp.transpose(-2, -1)) * scale  # (B, H_q, 1, n_cmp)
            lse_cmp = torch.logsumexp(cmp_scores, dim=-1, keepdim=True)
            p_cmp = torch.exp(cmp_scores - lse_cmp)
            o_cmp = torch.matmul(p_cmp, v_cmp)
            branch_outs.append(o_cmp)
            branch_lses.append(lse_cmp)

            # Block selection branch using GQA-shared importance from compression scores.
            if num_select_blocks > 0 and prefix_len >= select_block_size:
                n_sel_total = prefix_len // select_block_size
                if n_sel_total > 0:
                    # Accumulate overlapping compression-block probability onto selection blocks.
                    p_grp = p_cmp.view(bsz, h_kv, group_size, n_cmp).sum(dim=2)  # (B, H_kv, n_cmp)
                    block_imp = torch.zeros(bsz, h_kv, n_sel_total, device=q.device, dtype=q.dtype)
                    for ci, c_start in enumerate(starts):
                        c_end = c_start + block_size
                        sb_lo = c_start // select_block_size
                        sb_hi = min(n_sel_total, math.ceil(c_end / select_block_size))
                        for sb in range(sb_lo, sb_hi):
                            block_imp[:, :, sb] += p_grp[:, :, ci]

                    k_blocks = min(num_select_blocks, n_sel_total)
                    top_blocks = torch.topk(block_imp, k=k_blocks, dim=-1, sorted=False).indices
                    top_blocks = top_blocks.sort(dim=-1).values  # (B, H_kv, k_blocks)

                    offsets = torch.arange(select_block_size, device=q.device, dtype=torch.long)
                    sel_tok_idx = (
                        top_blocks.unsqueeze(-1) * select_block_size + offsets
                    ).reshape(bsz, h_kv, k_blocks * select_block_size)
                    sel_tok_idx_exp = sel_tok_idx.repeat_interleave(group_size, dim=1).unsqueeze(2)
                    k_sel, v_sel = _gather_tokens_by_index(k_exp, v_exp, sel_tok_idx_exp)
                    o_sel, lse_sel = _branch_softmax(
                        q_step, k_sel.squeeze(2), v_sel.squeeze(2), scale
                    )
                    branch_outs.append(o_sel)
                    branch_lses.append(lse_sel)

                    fine_mask.scatter_(dim=-1, index=sel_tok_idx_exp, value=True)
                    raw_count += k_blocks * select_block_size

        max_cmp_read = max(max_cmp_read, cmp_count)
        max_raw_read = max(max_raw_read, raw_count)
        fine_masks.append(fine_mask)

        if len(branch_outs) == 1:
            outputs.append(branch_outs[0])
        elif combine_mode == "lse_gated":
            gates = F.softmax(torch.cat(branch_lses, dim=-1), dim=-1)  # (B, H_q, 1, n_branches)
            stacked = torch.stack(branch_outs, dim=-1)  # (B, H_q, 1, D, n_branches)
            outputs.append((stacked * gates.unsqueeze(-2)).sum(dim=-1))
        else:
            w = 1.0 / len(branch_outs)
            outputs.append(sum(branch_outs) * w)

    out = torch.cat(outputs, dim=2)
    if return_metadata:
        return out, {
            "fine_mask": torch.cat(fine_masks, dim=2),
            "compressed_tokens_read": max_cmp_read,
            "raw_kv_tokens_read": max_raw_read,
        }
    return out


class LightningIndexer(nn.Module):
    """DeepSeek-V3.2-style MQA lightning indexer for fine-grained token selection.

    Computes scalar relevance scores over all causal keys using ``n_index_heads``
    low-dimensional query heads and a single shared key vector per token:

        I_{t, s} = sum_{j=1}^{H_I} w_{t, j} * ReLU(q^I_{t, j} . k^I_s / sqrt(d_I))
    """

    def __init__(
        self,
        d_model: int,
        n_index_heads: int = 4,
        index_dim: int = 32,
    ) -> None:
        super().__init__()
        if d_model < 1 or n_index_heads < 1 or index_dim < 1:
            raise ValueError("d_model, n_index_heads, and index_dim must be >= 1")
        self.d_model = d_model
        self.n_index_heads = n_index_heads
        self.index_dim = index_dim
        self.scale = 1.0 / math.sqrt(index_dim)

        self.w_q = nn.Linear(d_model, n_index_heads * index_dim, bias=False)
        self.w_k = nn.Linear(d_model, index_dim, bias=False)
        self.w_head_weights = nn.Linear(d_model, n_index_heads, bias=False)

    def score_from_qk(
        self,
        q_idx: torch.Tensor,
        k_idx: torch.Tensor,
        head_weights: torch.Tensor | None = None,
        q_positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute causal indexer scores from pre-projected ``q_idx, k_idx``.

        Args:
            q_idx: ``(B, H_I, q_len, d_I)`` indexer queries.
            k_idx: ``(B, kv_len, d_I)`` shared MQA indexer keys.
            head_weights: Optional ``(B, q_len, H_I)`` per-head weights.
            q_positions: Optional 1D integer positions for each query row.
        """
        bsz, h_i, q_len, d_i = q_idx.shape
        kv_len = k_idx.shape[1]
        if head_weights is None:
            head_weights = torch.full(
                (bsz, q_len, h_i), 1.0 / h_i, device=q_idx.device, dtype=q_idx.dtype
            )
        dots = torch.einsum("bhtd,bsd->bhts", q_idx, k_idx) * (1.0 / math.sqrt(d_i))
        activated = F.relu(dots)
        scores = torch.einsum("bth,bhts->bts", head_weights, activated)

        if q_positions is None:
            q_positions = _default_q_positions(q_len, kv_len, q_idx.device)
        k_pos = torch.arange(kv_len, device=q_idx.device, dtype=torch.long).unsqueeze(0)
        causal_mask = k_pos > q_positions.unsqueeze(1)
        return scores.masked_fill(causal_mask.unsqueeze(0), float("-inf"))

    def forward(
        self,
        q_hidden: torch.Tensor,
        k_hidden: torch.Tensor,
        q_positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, q_len, _ = q_hidden.shape
        q_idx = (
            self.w_q(q_hidden)
            .view(bsz, q_len, self.n_index_heads, self.index_dim)
            .transpose(1, 2)
        )
        k_idx = self.w_k(k_hidden)
        weights = self.w_head_weights(q_hidden)
        return self.score_from_qk(q_idx, k_idx, head_weights=weights, q_positions=q_positions)

    def select_topk(
        self,
        scores: torch.Tensor,
        top_k: int,
    ) -> torch.Tensor:
        """Select top-``k`` causal token indices per query row, sorted chronologically."""
        if top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {top_k}")
        kv_len = scores.shape[-1]
        k_eff = min(top_k, kv_len)
        indices = torch.topk(scores, k=k_eff, dim=-1, largest=True, sorted=False).indices
        return indices.sort(dim=-1).values


def dsa_lightning_indexer_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    top_k: int = 64,
    index_dim: int = 32,
    n_index_heads: int | None = None,
    indexer_proj: torch.Tensor | None = None,
    scale: float | None = None,
    seed: int = 0,
    return_metadata: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor | int]]:
    """DSA-style attention using a low-dimensional MQA lightning indexer.

    Uses a shared Johnson-Lindenstrauss projection ``(d_head -> index_dim)`` as
    an untrained proxy for DeepSeek-V3.2's KL-warmed-up lightning indexer, then
    runs exact softmax attention over only the selected top-``k`` tokens.
    """
    bsz, h_q, q_len, kv_len, d_head = _validate_qkv(q, k, v)
    if top_k < 1 or index_dim < 1:
        raise ValueError("top_k and index_dim must be >= 1")
    if scale is None:
        scale = 1.0 / math.sqrt(d_head)

    k_exp, v_exp = _expand_kv(k, v, h_q)
    k_eff = min(top_k, kv_len)

    if k_eff == kv_len:
        # Avoid projection randomness when all causal tokens fit in budget.
        out, attn = dense_causal_attention(q, k, v, scale=scale, return_attn=True)
        if return_metadata:
            q_pos = _default_q_positions(q_len, kv_len, q.device).unsqueeze(1)
            k_pos = torch.arange(kv_len, device=q.device, dtype=torch.long).unsqueeze(0)
            mask = (k_pos <= q_pos).unsqueeze(0).unsqueeze(0).expand(bsz, h_q, q_len, kv_len)
            return out, {
                "selected_mask": mask,
                "raw_kv_tokens_read": k_eff,
                "indexer_tokens_scanned": kv_len,
            }
        return out

    h_i = n_index_heads if n_index_heads is not None else h_q
    if h_i < 1:
        raise ValueError(f"n_index_heads must be >= 1, got {h_i}")

    if indexer_proj is None:
        gen = torch.Generator(device=q.device).manual_seed(seed)
        proj = torch.randn(d_head, index_dim, generator=gen, device=q.device, dtype=q.dtype)
        # Column-normalized JL scaling preserves inner-product variance.
        proj = proj / math.sqrt(d_head)
    else:
        if indexer_proj.shape != (d_head, index_dim):
            raise ValueError(
                f"indexer_proj must have shape ({d_head}, {index_dim}), got {tuple(indexer_proj.shape)}"
            )
        proj = indexer_proj

    # Shared MQA key across indexer heads (averaged over KV heads if H_kv > 1).
    k_shared = k.mean(dim=1)  # (B, kv_len, d_head)
    k_idx = torch.matmul(k_shared, proj)  # (B, kv_len, index_dim)
    if h_i == h_q:
        q_for_idx = q
    else:
        q_for_idx = F.interpolate(
            q.permute(0, 2, 3, 1).reshape(bsz * q_len * d_head, 1, h_q),
            size=h_i,
            mode="linear",
            align_corners=False,
        ).reshape(bsz, q_len, d_head, h_i).permute(0, 3, 1, 2)
    q_idx = torch.matmul(q_for_idx, proj)  # (B, h_i, q_len, index_dim)

    indexer = LightningIndexer(d_model=d_head, n_index_heads=h_i, index_dim=index_dim)
    q_pos = _default_q_positions(q_len, kv_len, q.device)
    idx_scores = indexer.score_from_qk(q_idx, k_idx, q_positions=q_pos)
    top_indices = indexer.select_topk(idx_scores, top_k=k_eff)  # (B, q_len, k_eff)

    top_idx_exp = top_indices.unsqueeze(1).expand(bsz, h_q, q_len, k_eff)
    k_sel, v_sel = _gather_tokens_by_index(k_exp, v_exp, top_idx_exp)

    sel_scores = torch.einsum("bhtd,bhtkd->bhtk", q, k_sel) * scale
    k_pos_sel = top_idx_exp
    causal_sel = k_pos_sel <= q_pos.view(1, 1, q_len, 1)
    sel_scores = sel_scores.masked_fill(~causal_sel, float("-inf"))
    sel_probs = F.softmax(sel_scores, dim=-1)
    out = torch.einsum("bhtk,bhtkd->bhtd", sel_probs, v_sel)

    if return_metadata:
        selected_mask = torch.zeros(bsz, h_q, q_len, kv_len, dtype=torch.bool, device=q.device)
        selected_mask.scatter_(dim=-1, index=top_idx_exp, value=True)
        selected_mask &= causal_sel.any(dim=-1, keepdim=True) & (
            torch.arange(kv_len, device=q.device).view(1, 1, 1, kv_len)
            <= q_pos.view(1, 1, q_len, 1)
        )
        return out, {
            "selected_mask": selected_mask,
            "raw_kv_tokens_read": k_eff,
            "indexer_tokens_scanned": kv_len,
        }
    return out


def make_synthetic_needle_task(
    seq_len: int,
    task: TaskMode = "single_needle",
    n_q_heads: int = 4,
    n_kv_heads: int = 1,
    head_dim: int = 64,
    num_sinks: int = 4,
    needle_logit: float = 10.5,
    sink_logit: float = 7.5,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[int]]:
    """Create a synthetic long-context decode task with distant needle(s).

    Returns ``(q, k, v, needle_positions)`` with MQA/GQA shapes:
    ``q: (1, n_q_heads, 1, head_dim)``, ``k, v: (1, n_kv_heads, seq_len, head_dim)``.
    """
    if seq_len < 64:
        raise ValueError(f"seq_len must be >= 64, got {seq_len}")
    gen = torch.Generator().manual_seed(seed)
    scale = 1.0 / math.sqrt(head_dim)

    k = F.normalize(torch.randn(1, n_kv_heads, seq_len, head_dim, generator=gen), dim=-1)
    v = F.normalize(torch.randn(1, n_kv_heads, seq_len, head_dim, generator=gen), dim=-1)

    sink_dir = F.normalize(torch.randn(head_dim, generator=gen), dim=-1)
    k[:, :, :num_sinks, :] = F.normalize(
        sink_dir + 0.05 * k[:, :, :num_sinks, :], dim=-1
    )

    if task == "single_needle":
        raw_positions = [seq_len // 4]
    elif task == "multi_needle":
        raw_positions = [
            int(seq_len * 0.12),
            int(seq_len * 0.30),
            int(seq_len * 0.52),
            int(seq_len * 0.72),
        ]
    else:
        raise ValueError(f"Unsupported task: {task!r}")

    # Place needles away from sinks and distinct from each other.
    needle_positions = [max(num_sinks + 4, min(seq_len - 32, p)) for p in raw_positions]

    # Build mutually orthogonal needle key/value directions (and orthogonal to sink).
    basis = [sink_dir]
    needle_dirs: list[torch.Tensor] = []
    for pos in needle_positions:
        vec = torch.randn(head_dim, generator=gen)
        for b in basis:
            vec = vec - (vec @ b) * b
        vec = F.normalize(vec, dim=-1)
        basis.append(vec)
        needle_dirs.append(vec)
        k[:, :, pos, :] = vec
        val_vec = F.normalize(torch.randn(head_dim, generator=gen), dim=-1)
        v[:, :, pos, :] = val_vec

    # Mild local recency signal in the final 8 keys.
    local_dir = torch.randn(head_dim, generator=gen)
    for b in basis:
        local_dir = local_dir - (local_dir @ b) * b
    local_dir = F.normalize(local_dir, dim=-1)
    k[:, :, -8:, :] = F.normalize(k[:, :, -8:, :] + 0.45 * local_dir, dim=-1)

    q_list: list[torch.Tensor] = []
    for h in range(n_q_heads):
        target_dir = needle_dirs[h % len(needle_dirs)]
        qh = (
            target_dir * needle_logit
            + sink_dir * sink_logit
            + local_dir * 4.5
        ) / scale
        q_list.append(qh)
    q = torch.stack(q_list, dim=0).unsqueeze(0).unsqueeze(2)  # (1, H_q, 1, D)
    return q, k, v, needle_positions


def evaluate_sparse_methods(
    seq_lens: Sequence[int] = (512, 1024, 2048),
    budgets: Sequence[int] = (32, 64, 128, 256),
    tasks: Sequence[TaskMode] = ("single_needle", "multi_needle"),
    num_trials: int = 5,
    head_dim: int = 64,
    index_dim: int = 32,
    n_q_heads: int = 4,
    num_sinks: int = 4,
    nsa_block_size: int = 16,
) -> list[SparseAttnMetrics]:
    """Run real CPU PyTorch recall/accuracy comparison across tasks, lengths, and budgets."""
    torch.set_num_threads(1)
    rows: list[SparseAttnMetrics] = []

    for task in tasks:
        for seq_len in seq_lens:
            for budget in budgets:
                accum: dict[str, list[tuple[float, float, float, float, int, int, int]]] = {
                    "sliding_sink": [],
                    "nsa": [],
                    "dsa_indexer": [],
                }
                for trial in range(num_trials):
                    q, k, v, needle_pos = make_synthetic_needle_task(
                        seq_len=seq_len,
                        task=task,
                        n_q_heads=n_q_heads,
                        n_kv_heads=1,
                        head_dim=head_dim,
                        num_sinks=num_sinks,
                        seed=1000 * seq_len + trial,
                    )
                    out_dense, attn_dense = dense_causal_attention(q, k, v, return_attn=True)
                    needle_idx = torch.tensor(needle_pos, dtype=torch.long)

                    # (b) Sliding window + sinks at matched token budget.
                    win_b = max(1, budget - num_sinks)
                    out_sw, mask_sw = sliding_window_sink_attention(
                        q, k, v, num_sinks=num_sinks, window_size=win_b, return_mask=True
                    )
                    accum["sliding_sink"].append(
                        _score_candidate(
                            out_dense,
                            attn_dense,
                            out_sw,
                            mask_sw,
                            needle_idx,
                            raw_read=min(seq_len, num_sinks + win_b),
                            cmp_read=0,
                            idx_scan=0,
                        )
                    )

                    # (c) NSA-style compressed + selected + sliding window.
                    win_nsa = min(nsa_block_size, budget)
                    n_sel_blocks = max(0, (budget - win_nsa) // nsa_block_size)
                    out_nsa, meta_nsa = nsa_sparse_attention(
                        q,
                        k,
                        v,
                        block_size=nsa_block_size,
                        compress_stride=nsa_block_size,
                        select_block_size=nsa_block_size,
                        num_select_blocks=n_sel_blocks,
                        window_size=win_nsa,
                        combine_mode="lse_gated",
                        return_metadata=True,
                    )
                    accum["nsa"].append(
                        _score_candidate(
                            out_dense,
                            attn_dense,
                            out_nsa,
                            meta_nsa["fine_mask"],  # type: ignore[arg-type]
                            needle_idx,
                            raw_read=int(meta_nsa["raw_kv_tokens_read"]),
                            cmp_read=int(meta_nsa["compressed_tokens_read"]),
                            idx_scan=0,
                        )
                    )

                    # (d) DSA-style low-dim lightning indexer top-k.
                    out_dsa, meta_dsa = dsa_lightning_indexer_attention(
                        q,
                        k,
                        v,
                        top_k=budget,
                        index_dim=index_dim,
                        n_index_heads=n_q_heads,
                        seed=5000 + trial,
                        return_metadata=True,
                    )
                    accum["dsa_indexer"].append(
                        _score_candidate(
                            out_dense,
                            attn_dense,
                            out_dsa,
                            meta_dsa["selected_mask"],  # type: ignore[arg-type]
                            needle_idx,
                            raw_read=int(meta_dsa["raw_kv_tokens_read"]),
                            cmp_read=0,
                            idx_scan=int(meta_dsa["indexer_tokens_scanned"]),
                        )
                    )

                for method, vals in accum.items():
                    n = float(len(vals))
                    rows.append(
                        SparseAttnMetrics(
                            task=task,
                            method=method,
                            seq_len=seq_len,
                            budget=budget,
                            raw_kv_tokens_read=int(round(sum(x[4] for x in vals) / n)),
                            compressed_tokens_read=int(round(sum(x[5] for x in vals) / n)),
                            indexer_tokens_scanned=int(round(sum(x[6] for x in vals) / n)),
                            cosine_similarity=sum(x[0] for x in vals) / n,
                            mass_recall=sum(x[1] for x in vals) / n,
                            max_abs_error=sum(x[2] for x in vals) / n,
                            needle_hit_rate=sum(x[3] for x in vals) / n,
                        )
                    )
    return rows


def _score_candidate(
    out_dense: torch.Tensor,
    attn_dense: torch.Tensor,
    out_cand: torch.Tensor,
    mask_cand: torch.Tensor,
    needle_idx: torch.Tensor,
    raw_read: int,
    cmp_read: int,
    idx_scan: int,
) -> tuple[float, float, float, float, int, int, int]:
    cos = float(F.cosine_similarity(out_cand, out_dense, dim=-1).mean().item())
    mass_recall = float((attn_dense * mask_cand.to(attn_dense.dtype)).sum(dim=-1).mean().item())
    max_err = float((out_cand - out_dense).abs().max().item())
    # Union across heads: fraction of planted needles retained in fine-grained KV reads.
    union_mask = mask_cand.any(dim=1).squeeze(0).squeeze(0)  # (kv_len,)
    needle_hit = float(union_mask[needle_idx].float().mean().item())
    return cos, mass_recall, max_err, needle_hit, raw_read, cmp_read, idx_scan


def estimate_decode_kv_costs(
    seq_lens: Sequence[int] = (8192, 32768, 131072, 1048576),
    hw_keys: Sequence[str] = ("gb200_nvl72_gpu", "h200"),
    model_key: ModelArchKey = "deepseek_v3_2_mla_fp8",
    sliding_window: int = 512,
    num_sinks: int = 4,
    nsa_compress_stride: int = 16,
    nsa_select_block_size: int = 64,
    nsa_num_select_blocks: int = 16,
    dsa_top_k: int = 2048,
    batch_size: int = 1,
    memory_efficiency: float = MEMORY_EFFICIENCY,
) -> list[DecodeCostRow]:
    """Analytical decode KV-bytes-read and HBM-bandwidth time simulation (NOT measured).

    Computes KV-read-only lower-bound time per decode step at ``eff_bw =
    hw.hbm_bw_gbs * memory_efficiency`` (excludes weights, compute, launch
    overhead, and random-gather coalescing penalties).
    """
    if model_key not in DECODE_COST_SPECS:
        raise KeyError(f"Unknown model_key {model_key!r}; expected {sorted(DECODE_COST_SPECS)}")
    if batch_size < 1 or not (0.0 < memory_efficiency <= 1.0):
        raise ValueError("batch_size must be >= 1 and memory_efficiency in (0, 1]")

    spec = DECODE_COST_SPECS[model_key]
    rows: list[DecodeCostRow] = []

    for hw_key in hw_keys:
        if hw_key not in HARDWARE_PRESETS:
            raise KeyError(f"Unknown hardware key {hw_key!r}")
        hw: HardwareSpec = HARDWARE_PRESETS[hw_key]
        eff_bw_gbs = hw.hbm_bw_gbs * memory_efficiency

        for seq_len in seq_lens:
            if seq_len < 1:
                raise ValueError(f"seq_len must be >= 1, got {seq_len}")
            b_main = spec.main_kv_bytes_per_tok_layer
            b_idx = spec.indexer_bytes_per_tok_layer
            scale = float(batch_size * spec.n_layers)

            dense_bytes = seq_len * b_main * scale
            sw_tokens = min(seq_len, sliding_window + num_sinks)
            sw_bytes = sw_tokens * b_main * scale

            nsa_cmp_tokens = math.ceil(seq_len / nsa_compress_stride)
            nsa_raw_tokens = min(
                seq_len, nsa_num_select_blocks * nsa_select_block_size + sliding_window
            )
            nsa_bytes = (nsa_cmp_tokens + nsa_raw_tokens) * b_main * scale

            dsa_sel_tokens = min(seq_len, dsa_top_k)
            dsa_bytes = (dsa_sel_tokens * b_main + seq_len * b_idx) * scale

            # Total resident cache footprint (weights excluded).
            cache_by_method = {
                "dense": dense_bytes / 1e9,
                "sliding_sink": sw_bytes / 1e9,
                "nsa": (dense_bytes + nsa_cmp_tokens * b_main * scale) / 1e9,
                "dsa_indexer": (dense_bytes + seq_len * b_idx * scale) / 1e9,
            }
            read_by_method = {
                "dense": dense_bytes,
                "sliding_sink": sw_bytes,
                "nsa": nsa_bytes,
                "dsa_indexer": dsa_bytes,
            }

            for method in ("dense", "sliding_sink", "nsa", "dsa_indexer"):
                b_read = read_by_method[method]
                read_gb = b_read / 1e9
                cache_gb = cache_by_method[method]
                hbm_ms = (read_gb / eff_bw_gbs) * 1000.0
                rows.append(
                    DecodeCostRow(
                        model_key=model_key,
                        hardware_key=hw_key,
                        method=method,
                        seq_len=seq_len,
                        total_cache_gb=cache_gb,
                        fits_kv_in_hbm=cache_gb <= hw.hbm_capacity_gb,
                        bytes_read_per_step_gb=read_gb,
                        effective_read_fraction=b_read / dense_bytes,
                        reduction_vs_dense=dense_bytes / b_read,
                        hbm_time_ms=hbm_ms,
                    )
                )
    return rows


def _fmt_ctx(seq_len: int) -> str:
    if seq_len >= 1048576 and seq_len % 1048576 == 0:
        return f"{seq_len // 1048576}M"
    if seq_len % 1024 == 0:
        return f"{seq_len // 1024}K"
    return str(seq_len)


def run_benchmark() -> str:
    """Run CPU recall benchmark and analytical GB200/H200 decode cost simulation."""
    torch.set_num_threads(1)

    metrics = evaluate_sparse_methods(
        seq_lens=(512, 1024, 2048),
        budgets=(32, 64, 128, 256),
        tasks=("single_needle", "multi_needle"),
        num_trials=5,
    )

    lines: list[str] = [
        "### 1. Real CPU PyTorch Sparse Attention Recall vs. Dense Causal Softmax",
        "",
        "Config: `H_q=4`, `H_kv=1` (MQA), `d_head=64`, `d_index=32` (JL proxy), "
        "`nsa_block=16`, `num_sinks=4`, 5 seeds/cell (CPU, 1 thread).",
        "Notes: NSA uses untrained mean-pooled compression + LSE-gated 3 branches "
        "(`window=16`, raw KV budget = `window + n_sel*16`; `Cmp` column shows extra "
        "compressed blocks read). DSA uses a low-dim JL projection proxy for a "
        "KL-warmed-up lightning indexer (`Idx` column shows tokens scanned).",
        "",
        "| Task | L | Budget | Method | Raw KV | Cmp | Idx | Cos Sim | Mass Recall | Max Abs Err | Needle Hit |",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    label_map = {
        "sliding_sink": "Sliding+Sink",
        "nsa": "NSA-style",
        "dsa_indexer": "DSA-indexer",
    }
    for r in metrics:
        lines.append(
            f"| {r.task} | {r.seq_len} | {r.budget} | {label_map[r.method]} "
            f"| {r.raw_kv_tokens_read} | {r.compressed_tokens_read} | {r.indexer_tokens_scanned} "
            f"| {r.cosine_similarity:.4f} | {r.mass_recall:.4f} | {r.max_abs_error:.4f} "
            f"| {r.needle_hit_rate:.2f} |"
        )

    lines.extend(
        [
            "",
            "### 2. Analytical Decode KV-Bytes-Read & HBM-Bandwidth Time (GB200 vs. H200)",
            "",
            "> **Disclaimer:** Analytical simulation, not hardware measurement. "
            "Uses approximate published specs from `hw_sim.HARDWARE_PRESETS` "
            f"(`GB200`: {HARDWARE_PRESETS['gb200_nvl72_gpu'].hbm_bw_gbs:.0f} GB/s peak, "
            f"{HARDWARE_PRESETS['gb200_nvl72_gpu'].hbm_bw_gbs * MEMORY_EFFICIENCY:.0f} GB/s eff.; "
            f"`H200`: {HARDWARE_PRESETS['h200'].hbm_bw_gbs:.0f} GB/s peak, "
            f"{HARDWARE_PRESETS['h200'].hbm_bw_gbs * MEMORY_EFFICIENCY:.0f} GB/s eff. at "
            f"`MEMORY_EFFICIENCY={MEMORY_EFFICIENCY:.2f}`). "
            "Models `B=1` KV-read-only lower bound (excludes weights, compute, launch overhead, "
            "and gather coalescing penalties). `*` = resident KV cache exceeds single-GPU HBM capacity.",
            "",
        ]
    )

    cost_label = {
        "dense": "Dense (full)",
        "sliding_sink": "Sliding+Sink (512+4)",
        "nsa": "NSA (d=16, l'=64, n=16, w=512)",
        "dsa_indexer": "DSA (top-2048 + 132B idx)",
    }

    for model_key in ("deepseek_v3_2_mla_fp8", "llama3_70b_gqa8_fp8"):
        spec = DECODE_COST_SPECS[model_key]
        costs = estimate_decode_kv_costs(
            seq_lens=(8192, 32768, 131072, 1048576),
            hw_keys=("gb200_nvl72_gpu", "h200"),
            model_key=model_key,
        )
        by_key = {(c.hardware_key, c.seq_len, c.method): c for c in costs}

        lines.extend(
            [
                f"#### {spec.label}",
                "",
                "| Context | Method | Cache (GB) | Read/Step (GB) | % of Dense | Reduction | GB200 HBM (ms) | H200 HBM (ms) |",
                "|---:|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for seq_len in (8192, 32768, 131072, 1048576):
            for method in ("dense", "sliding_sink", "nsa", "dsa_indexer"):
                g = by_key[("gb200_nvl72_gpu", seq_len, method)]
                h = by_key[("h200", seq_len, method)]
                flag = "*" if (not g.fits_kv_in_hbm or not h.fits_kv_in_hbm) else ""
                if not g.fits_kv_in_hbm and not h.fits_kv_in_hbm:
                    fit_note = " (OOM GB200/H200)"
                elif not h.fits_kv_in_hbm:
                    fit_note = " (OOM H200)"
                else:
                    fit_note = ""
                lines.append(
                    f"| {_fmt_ctx(seq_len)} | {cost_label[method]} "
                    f"| {g.total_cache_gb:.3f}{flag}{fit_note} | {g.bytes_read_per_step_gb:.3f} "
                    f"| {g.effective_read_fraction * 100.0:.2f}% | {g.reduction_vs_dense:.2f}x "
                    f"| {g.hbm_time_ms:.3f} | {h.hbm_time_ms:.3f} |"
                )
        lines.append("")

    return "\n".join(lines).rstrip()


if __name__ == "__main__":
    print(run_benchmark())
