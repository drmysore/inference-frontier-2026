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


def quantize_kv_fp8(
    x: torch.Tensor,
    fmt: str = "e4m3",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-token (last-dim) FP8 E4M3 or E5M2 KV-cache quantization.

    Returns ``(q_vals, scale)`` where ``q_vals`` holds exact representable FP8
    magnitudes scaled back to float32 (emulating 1-byte FP8 storage on CPU) and
    ``scale`` is the per-vector FP32 scale factor.
    """
    from inference_frontier.nvfp4 import FP8_E4M3_MAX, quantize_fp8_e4m3

    if fmt not in ("e4m3", "e5m2"):
        raise ValueError(f"Unsupported FP8 format {fmt!r}; expected 'e4m3' or 'e5m2'")
    xf = x.to(dtype=torch.float32)
    amax = xf.abs().amax(dim=-1, keepdim=True)
    if fmt == "e4m3":
        scale = (amax / FP8_E4M3_MAX).clamp_min(1e-12)
        q_norm = quantize_fp8_e4m3(xf / scale)
        return q_norm, scale

    # E5M2: 5 exponent bits (bias 15), 2 mantissa bits -> max finite = 57344.0
    e5m2_max = 57344.0
    scale = (amax / e5m2_max).clamp_min(1e-12)
    norm = (xf / scale).clamp(-e5m2_max, e5m2_max)
    sign = torch.sign(norm)
    mag = norm.abs()
    is_zero = mag < (2.0**-16)
    exp = torch.floor(torch.log2(mag.clamp_min(2.0**-16))).clamp(-14.0, 15.0)
    mant = torch.round((mag / torch.exp2(exp) - 1.0) * 4.0).clamp(0.0, 4.0)
    q_mag = torch.where(is_zero, torch.zeros_like(mag), (1.0 + mant / 4.0) * torch.exp2(exp))
    return sign * q_mag.clamp(max=e5m2_max), scale


def dequantize_kv_fp8(q_norm: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Dequantize per-token FP8 KV cache tensors back to ``dtype``."""
    return (q_norm * scale).to(dtype=dtype)


def benchmark_kv_compression(
    context_lengths: tuple[int, ...] = (8192, 32768, 131072),
    *,
    n_layers: int = 32,
    n_heads: int = 8,
    n_kv_heads_gqa: int = 2,
    kv_lora_rank: int = 32,
    qk_nope_head_dim: int = 16,
    qk_rope_head_dim: int = 8,
    v_head_dim: int = 16,
    rdma_bw_gbps: float = 50.0,
    rdma_base_latency_ms: float = 0.15,
    eval_seq_len: int = 64,
    seed: int = 0,
) -> list[dict[str, float | int | str]]:
    """Apples-to-apples benchmark of GQA-FP16, GQA-FP8, MLA-FP16, and MLA-FP8.

    Reports bytes/token/layer, total KV footprint across ``context_lengths``
    (e.g. 8K–128K), attention output cosine similarity, max logit error, and
    simulated RDMA P/D KV transfer latency at the longest context length.
    """
    gen = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    d_model = n_heads * v_head_dim
    mla = MLAAttention(
        d_model=d_model,
        n_heads=n_heads,
        kv_lora_rank=kv_lora_rank,
        qk_nope_head_dim=qk_nope_head_dim,
        qk_rope_head_dim=qk_rope_head_dim,
        v_head_dim=v_head_dim,
    )
    x = torch.randn((1, eval_seq_len, d_model), generator=gen)

    with torch.no_grad():
        q_nope, q_rope = mla._project_q(x)
        c_kv, k_r = mla.compress_kv(x)
        # Full-precision reference outputs & logits
        k_nope_fp = mla.w_uk(c_kv).view(1, eval_seq_len, n_heads, qk_nope_head_dim).transpose(1, 2)
        v_fp = mla.w_uv(c_kv).view(1, eval_seq_len, n_heads, v_head_dim).transpose(1, 2)
        k_rope_fp = k_r.unsqueeze(1).expand(1, n_heads, eval_seq_len, qk_rope_head_dim)
        q_cat = torch.cat((q_nope, q_rope), dim=-1)
        k_cat = torch.cat((k_nope_fp, k_rope_fp), dim=-1)
        mask = mla._causal_mask(eval_seq_len, x.device)
        ref_scores = torch.matmul(q_cat, k_cat.transpose(-2, -1)) * mla.scale
        ref_out = torch.matmul(F.softmax(ref_scores.masked_fill(mask, float("-inf")), dim=-1), v_fp)

        # GQA-FP8 quantization fidelity (quantize K and V in FP8 E4M3)
        k_q, k_s = quantize_kv_fp8(k_cat, fmt="e4m3")
        v_q, v_s = quantize_kv_fp8(v_fp, fmt="e4m3")
        k_fp8 = dequantize_kv_fp8(k_q, k_s)
        v_fp8 = dequantize_kv_fp8(v_q, v_s)
        gqa_fp8_scores = torch.matmul(q_cat, k_fp8.transpose(-2, -1)) * mla.scale
        gqa_fp8_out = torch.matmul(F.softmax(gqa_fp8_scores.masked_fill(mask, float("-inf")), dim=-1), v_fp8)

        # MLA-FP16 absorbed fidelity
        w_uk = mla.w_uk.weight.view(n_heads, qk_nope_head_dim, kv_lora_rank)
        w_uv = mla.w_uv.weight.view(n_heads, v_head_dim, kv_lora_rank)
        q_abs = torch.einsum("bhtd,hdr->bhtr", q_nope, w_uk)
        mla16_scores = (
            torch.einsum("bhtr,bsr->bhts", q_abs, c_kv.half().float())
            + torch.einsum("bhtd,bsd->bhts", q_rope, k_r.half().float())
        ) * mla.scale
        mla16_latent = torch.einsum("bhts,bsr->bhtr", F.softmax(mla16_scores.masked_fill(mask, float("-inf")), dim=-1), c_kv.half().float())
        mla16_out = torch.einsum("bhtr,hvr->bhtv", mla16_latent, w_uv)

        # MLA-FP8 stacked compression fidelity (quantize c_kv & k_r in FP8 E4M3)
        c_q, c_s = quantize_kv_fp8(c_kv, fmt="e4m3")
        kr_q, kr_s = quantize_kv_fp8(k_r, fmt="e4m3")
        c_fp8 = dequantize_kv_fp8(c_q, c_s)
        kr_fp8 = dequantize_kv_fp8(kr_q, kr_s)
        mla8_scores = (
            torch.einsum("bhtr,bsr->bhts", q_abs, c_fp8)
            + torch.einsum("bhtd,bsd->bhts", q_rope, kr_fp8)
        ) * mla.scale
        mla8_latent = torch.einsum("bhts,bsr->bhtr", F.softmax(mla8_scores.masked_fill(mask, float("-inf")), dim=-1), c_fp8)
        mla8_out = torch.einsum("bhtr,hvr->bhtv", mla8_latent, w_uv)

    def _fidelity(cand_scores: torch.Tensor, cand_out: torch.Tensor) -> tuple[float, float]:
        valid = ~mask
        max_logit_err = float((cand_scores - ref_scores)[..., valid].abs().max().item())
        cos = float(F.cosine_similarity(cand_out.reshape(1, -1), ref_out.reshape(1, -1)).item())
        return cos, max_logit_err

    qk_dim = qk_nope_head_dim + qk_rope_head_dim
    gqa_elems = n_kv_heads_gqa * (qk_dim + v_head_dim)
    mla_elems = kv_lora_rank + qk_rope_head_dim

    configs = [
        ("GQA-FP16", gqa_elems * 2, 1.0, 0.0),
        ("GQA-FP8", gqa_elems * 1, *_fidelity(gqa_fp8_scores, gqa_fp8_out)),
        ("MLA-FP16", mla_elems * 2, *_fidelity(mla16_scores, mla16_out)),
        ("MLA-FP8", mla_elems * 1, *_fidelity(mla8_scores, mla8_out)),
    ]

    rows: list[dict[str, float | int | str]] = []
    for name, bpt_layer, cos_sim, max_err in configs:
        row: dict[str, float | int | str] = {
            "scheme": name,
            "bytes_per_token_layer": bpt_layer,
            "cosine_similarity": cos_sim,
            "max_logit_error": max_err,
        }
        for ctx in context_lengths:
            total_mb = (ctx * n_layers * bpt_layer) / 1_000_000.0
            xfer_ms = rdma_base_latency_ms + total_mb / rdma_bw_gbps
            row[f"kv_mb_{ctx}"] = total_mb
            row[f"rdma_ms_{ctx}"] = xfer_ms
        rows.append(row)
    return rows

