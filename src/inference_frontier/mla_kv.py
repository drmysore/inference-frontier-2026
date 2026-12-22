"""Multi-head Latent Attention (MLA) with matrix absorption.

Reference implementation matching the DeepSeek-V3/V4 and FlashMLA formulation:
hidden states are projected into a low-rank latent ``c_kv`` and a decoupled
shared RoPE key ``k_r``. Only ``(c_kv, k_r)`` is cached; during attention the
up-projection weights ``W_UK`` and ``W_UV`` are absorbed into ``q_nope`` and
the post-attention latent output respectively.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def apply_rope(
    x: torch.Tensor,
    positions: torch.Tensor | None = None,
    base: float = 10000.0,
) -> torch.Tensor:
    """Apply rotary position embeddings over the last dimension.

    Args:
        x: Tensor of shape ``(..., seq_len, head_dim)`` with even ``head_dim``.
        positions: Optional 1D integer tensor of length ``seq_len``.
        base: RoPE frequency base.
    """
    seq_len = x.shape[-2]
    head_dim = x.shape[-1]
    if head_dim % 2 != 0:
        raise ValueError(f"head_dim must be even for RoPE, got {head_dim}")

    if positions is None:
        positions = torch.arange(seq_len, device=x.device, dtype=torch.float32)
    else:
        positions = positions.to(device=x.device, dtype=torch.float32)

    half = head_dim // 2
    inv_freq = base ** (-torch.arange(0, half, device=x.device, dtype=torch.float32) / half)
    angles = torch.outer(positions, inv_freq)  # (seq_len, half)
    cos = angles.cos().to(dtype=x.dtype)
    sin = angles.sin().to(dtype=x.dtype)

    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    out_even = x_even * cos - x_odd * sin
    out_odd = x_even * sin + x_odd * cos
    return torch.stack((out_even, out_odd), dim=-1).flatten(-2)


class MLAAttention(nn.Module):
    """Multi-head Latent Attention supporting decompressed and matrix-absorbed paths."""

    def __init__(
        self,
        d_model: int = 128,
        n_heads: int = 8,
        kv_lora_rank: int = 32,
        qk_nope_head_dim: int = 16,
        qk_rope_head_dim: int = 8,
        v_head_dim: int = 16,
        rope_base: float = 10000.0,
    ) -> None:
        super().__init__()
        if qk_rope_head_dim % 2 != 0:
            raise ValueError(f"qk_rope_head_dim must be even, got {qk_rope_head_dim}")

        self.d_model = d_model
        self.n_heads = n_heads
        self.kv_lora_rank = kv_lora_rank
        self.qk_nope_head_dim = qk_nope_head_dim
        self.qk_rope_head_dim = qk_rope_head_dim
        self.v_head_dim = v_head_dim
        self.rope_base = rope_base
        self.qk_head_dim = qk_nope_head_dim + qk_rope_head_dim
        self.scale = 1.0 / math.sqrt(self.qk_head_dim)

        # Query projections (non-RoPE and decoupled RoPE halves).
        self.w_q_nope = nn.Linear(d_model, n_heads * qk_nope_head_dim, bias=False)
        self.w_q_rope = nn.Linear(d_model, n_heads * qk_rope_head_dim, bias=False)

        # KV compression into shared latent c_kv and single decoupled RoPE key k_r.
        self.w_dkv = nn.Linear(d_model, kv_lora_rank, bias=False)
        self.w_kr = nn.Linear(d_model, qk_rope_head_dim, bias=False)

        # Up-projections from latent c_kv to per-head K_nope and V.
        self.w_uk = nn.Linear(kv_lora_rank, n_heads * qk_nope_head_dim, bias=False)
        self.w_uv = nn.Linear(kv_lora_rank, n_heads * v_head_dim, bias=False)

        self.w_o = nn.Linear(n_heads * v_head_dim, d_model, bias=False)

    def compress_kv(
        self,
        x: torch.Tensor,
        positions: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute the compressed KV cache entry ``(c_kv, k_r)`` for ``x``."""
        c_kv = self.w_dkv(x)  # (B, T, kv_lora_rank)
        k_r = apply_rope(self.w_kr(x), positions=positions, base=self.rope_base)  # (B, T, d_rope)
        return c_kv, k_r

    def _project_q(
        self,
        x: torch.Tensor,
        positions: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len, _ = x.shape
        q_nope = (
            self.w_q_nope(x)
            .view(bsz, seq_len, self.n_heads, self.qk_nope_head_dim)
            .transpose(1, 2)
        )
        q_rope = (
            self.w_q_rope(x)
            .view(bsz, seq_len, self.n_heads, self.qk_rope_head_dim)
            .transpose(1, 2)
        )
        q_rope = apply_rope(q_rope, positions=positions, base=self.rope_base)
        return q_nope, q_rope

    @staticmethod
    def _causal_mask(seq_len: int, device: torch.device) -> torch.Tensor:
        """Return boolean mask where True indicates masked (future) positions."""
        return torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool, device=device), diagonal=1)

    def forward_decompressed(
        self,
        x: torch.Tensor,
        positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Standard attention after expanding ``c_kv`` into full per-head K and V."""
        bsz, seq_len, _ = x.shape
        q_nope, q_rope = self._project_q(x, positions=positions)
        c_kv, k_r = self.compress_kv(x, positions=positions)

        k_nope = (
            self.w_uk(c_kv)
            .view(bsz, seq_len, self.n_heads, self.qk_nope_head_dim)
            .transpose(1, 2)
        )
        v = (
            self.w_uv(c_kv)
            .view(bsz, seq_len, self.n_heads, self.v_head_dim)
            .transpose(1, 2)
        )
        k_rope = k_r.unsqueeze(1).expand(bsz, self.n_heads, seq_len, self.qk_rope_head_dim)

        q = torch.cat((q_nope, q_rope), dim=-1)
        k = torch.cat((k_nope, k_rope), dim=-1)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        scores = scores.masked_fill(self._causal_mask(seq_len, x.device), float("-inf"))
        attn = F.softmax(scores, dim=-1)

        out = torch.matmul(attn, v)  # (B, H, T, v_head_dim)
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.n_heads * self.v_head_dim)
        return self.w_o(out)

    def forward_absorbed(
        self,
        x: torch.Tensor,
        positions: torch.Tensor | None = None,
        return_cache: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """Matrix-absorbed attention caching only ``(c_kv, k_r)``.

        Folds ``W_UK`` into ``q_nope`` before scoring against ``c_kv``, and
        applies ``W_UV`` after weighting ``c_kv`` by attention probabilities.
        """
        bsz, seq_len, _ = x.shape
        q_nope, q_rope = self._project_q(x, positions=positions)
        c_kv, k_r = self.compress_kv(x, positions=positions)

        w_uk = self.w_uk.weight.view(self.n_heads, self.qk_nope_head_dim, self.kv_lora_rank)
        w_uv = self.w_uv.weight.view(self.n_heads, self.v_head_dim, self.kv_lora_rank)

        # (q_nope @ W_UK) @ c_kv^T == q_nope @ (c_kv @ W_UK^T)^T
        q_absorbed = torch.einsum("bhtd,hdr->bhtr", q_nope, w_uk)
        nope_scores = torch.einsum("bhtr,bsr->bhts", q_absorbed, c_kv)
        rope_scores = torch.einsum("bhtd,bsd->bhts", q_rope, k_r)

        scores = (nope_scores + rope_scores) * self.scale
        scores = scores.masked_fill(self._causal_mask(seq_len, x.device), float("-inf"))
        attn = F.softmax(scores, dim=-1)

        # (attn @ c_kv) @ W_UV^T == attn @ (c_kv @ W_UV^T)
        latent_out = torch.einsum("bhts,bsr->bhtr", attn, c_kv)
        out = torch.einsum("bhtr,hvr->bhtv", latent_out, w_uv)
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.n_heads * self.v_head_dim)
        out = self.w_o(out)

        if return_cache:
            return out, (c_kv, k_r)
        return out

    def forward(
        self,
        x: torch.Tensor,
        positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.forward_absorbed(x, positions=positions)

    def kv_cache_bytes(
        self,
        seq_len: int,
        n_layers: int = 1,
        dtype_bytes: int = 2,
    ) -> dict[str, int | float]:
        """Compare naive MHA KV cache bytes against compressed MLA KV cache bytes."""
        if seq_len < 0 or n_layers < 0 or dtype_bytes <= 0:
            raise ValueError("seq_len and n_layers must be >= 0, dtype_bytes must be > 0")

        mha_elems_per_token = self.n_heads * (self.qk_head_dim + self.v_head_dim)
        mla_elems_per_token = self.kv_lora_rank + self.qk_rope_head_dim

        mha_bytes = seq_len * n_layers * mha_elems_per_token * dtype_bytes
        mla_bytes = seq_len * n_layers * mla_elems_per_token * dtype_bytes
        compression_ratio = mha_elems_per_token / mla_elems_per_token

        return {
            "mha_elems_per_token": mha_elems_per_token,
            "mla_elems_per_token": mla_elems_per_token,
            "mha_bytes": mha_bytes,
            "mla_bytes": mla_bytes,
            "compression_ratio": compression_ratio,
            "savings_pct": (1.0 - 1.0 / compression_ratio) * 100.0,
        }
