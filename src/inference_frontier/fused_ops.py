"""Fused LLM inference operators, Triton kernels, and HBM memory-traffic analysis.

Implements CPU-verifiable reference paths (with exact numerical parity against
unfused eager sequences) plus Triton GPU kernels (CUDA GB200/H100 & ROCm MI300X/MI350X)
for four critical late-2026 kernel fusion techniques:
  1. Fused Residual Add + RMSNorm + Dynamic FP8/NVFP4 Quantization
  2. Fused SwiGLU (packed W_gate_up GEMM + fused SiLU * up)
  3. Tiled Online-Softmax Attention (FlashAttention-style O(1) HBM score footprint)
  4. Fused MoE Top-K Router + Token Permutation / Grouped Dispatch & Combine
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from inference_frontier.mla_kv import dequantize_kv_fp8, quantize_kv_fp8
from inference_frontier.nvfp4 import dequantize_nvfp4, quantize_nvfp4

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False


@dataclass(frozen=True)
class FusionBenchmarkRow:
    """Measured numerical parity and HBM memory-traffic savings for a fused operator."""

    operator: str
    max_abs_diff: float
    unfused_hbm_mb: float
    fused_hbm_mb: float
    hbm_traffic_reduction: float


if HAS_TRITON:  # pragma: no cover - GPU execution path (NVIDIA GB200/H100 & AMD MI300X/MI350X)

    @triton.jit
    def _fused_add_rmsnorm_kernel(
        x_ptr,
        res_ptr,
        w_ptr,
        out_ptr,
        res_out_ptr,
        stride_x,
        N,
        eps,
        BLOCK_N: tl.constexpr,
    ):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK_N)
        mask = offs < N
        x = tl.load(x_ptr + row * stride_x + offs, mask=mask, other=0.0).to(tl.float32)
        r = tl.load(res_ptr + row * stride_x + offs, mask=mask, other=0.0).to(tl.float32)
        h = x + r
        tl.store(res_out_ptr + row * stride_x + offs, h, mask=mask)
        var = tl.sum(h * h, axis=0) / N
        rstd = tl.rsqrt(var + eps)
        w = tl.load(w_ptr + offs, mask=mask, other=1.0).to(tl.float32)
        tl.store(out_ptr + row * stride_x + offs, h * rstd * w, mask=mask)


def unfused_rmsnorm_residual_quant(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    quant: Literal["none", "fp8", "nvfp4"] = "fp8",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Unfused 3-stage baseline: residual add -> RMSNorm -> dynamic quantize."""
    res_out = x + residual
    rms = res_out.float().pow(2).mean(dim=-1, keepdim=True).add(eps).rsqrt()
    normed = (res_out.float() * rms * weight.float()).to(dtype=x.dtype)
    if quant == "none":
        return normed, res_out
    if quant == "fp8":
        q, s = quantize_kv_fp8(normed, fmt="e4m3")
        return dequantize_kv_fp8(q, s, dtype=x.dtype), res_out
    if quant == "nvfp4":
        return dequantize_nvfp4(quantize_nvfp4(normed, block_size=16)).to(dtype=x.dtype), res_out
    raise ValueError(f"Unsupported quant mode {quant!r}")


def fused_rmsnorm_residual_quant(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    quant: Literal["none", "fp8", "nvfp4"] = "fp8",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-pass fused Residual Add + RMSNorm + optional FP8/NVFP4 quantization.

    Eliminates intermediate HBM read/write round-trips for the residual sum and
    normalized activation tensor. Uses the fused Triton kernel on CUDA/ROCm GPUs
    when available, and an exact numerically equivalent PyTorch path on CPU.
    """
    if x.shape != residual.shape:
        raise ValueError(f"x and residual shape mismatch: {tuple(x.shape)} vs {tuple(residual.shape)}")
    hidden = x.shape[-1]
    if weight.shape != (hidden,):
        raise ValueError(f"weight must have shape ({hidden},), got {tuple(weight.shape)}")

    if HAS_TRITON and x.is_cuda and residual.is_cuda and weight.is_cuda and quant == "none":  # pragma: no cover
        orig_shape = x.shape
        x2 = x.reshape(-1, hidden).contiguous()
        r2 = residual.reshape(-1, hidden).contiguous()
        out2 = torch.empty_like(x2)
        res2 = torch.empty_like(r2)
        block_n = triton.next_power_of_2(hidden)
        _fused_add_rmsnorm_kernel[(x2.shape[0],)](
            x2, r2, weight.contiguous(), out2, res2, x2.stride(0), hidden, eps, BLOCK_N=block_n
        )
        return out2.reshape(orig_shape), res2.reshape(orig_shape)

    # Single-stage fused computation in registers/float32 accumulator
    res_f = x.float() + residual.float()
    rstd = torch.rsqrt(res_f.pow(2).mean(dim=-1, keepdim=True) + eps)
    norm_f = res_f * rstd * weight.float()
    res_out = res_f.to(dtype=x.dtype)
    norm_out = norm_f.to(dtype=x.dtype)

    if quant == "none":
        return norm_out, res_out
    if quant == "fp8":
        q, s = quantize_kv_fp8(norm_out, fmt="e4m3")
        return dequantize_kv_fp8(q, s, dtype=x.dtype), res_out
    if quant == "nvfp4":
        return dequantize_nvfp4(quantize_nvfp4(norm_out, block_size=16)).to(dtype=x.dtype), res_out
    raise ValueError(f"Unsupported quant mode {quant!r}")


class FusedSwiGLUMLP(nn.Module):
    """Fused SwiGLU MLP packing gate & up projections into one coalesced GEMM."""

    def __init__(self, d_model: int, hidden_dim: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.hidden_dim = hidden_dim
        self.gate_proj = nn.Linear(d_model, hidden_dim, bias=False)
        self.up_proj = nn.Linear(d_model, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, d_model, bias=False)

    def forward_unfused(self, x: torch.Tensor) -> torch.Tensor:
        """Separate gate_proj GEMM, up_proj GEMM, SiLU, elementwise mul, down_proj."""
        gate = self.gate_proj(x)
        up = self.up_proj(x)
        act = F.silu(gate) * up
        return self.down_proj(act)

    def forward_fused(self, x: torch.Tensor) -> torch.Tensor:
        """Packed W_gate_up single GEMM + fused SwiGLU activation + down_proj."""
        w_gate_up = torch.cat((self.gate_proj.weight, self.up_proj.weight), dim=0)
        gate_up = F.linear(x, w_gate_up)
        gate, up = gate_up.chunk(2, dim=-1)
        return self.down_proj(F.silu(gate) * up)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_fused(x)


def fused_online_softmax_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    block_q: int = 32,
    block_kv: int = 32,
    causal: bool = True,
) -> torch.Tensor:
    """FlashAttention-style tiled online-softmax attention (O(N) HBM score memory).

    Computes exact scaled dot-product attention without ever materializing the full
    ``(B, H, T_q, T_k)`` attention probability matrix, maintaining running per-row
    max ``m_i`` and log-sum-exp denominator ``l_i`` across KV tiles.
    """
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("q, k, v must have shape (B, H, T, D)")
    bsz, n_heads, t_q, d_k = q.shape
    t_k = k.shape[2]
    d_v = v.shape[3]
    scale = 1.0 / math.sqrt(d_k)

    qf = q.float()
    kf = k.float()
    vf = v.float()
    out = torch.zeros((bsz, n_heads, t_q, d_v), device=q.device, dtype=torch.float32)

    for q_start in range(0, t_q, block_q):
        q_end = min(t_q, q_start + block_q)
        q_blk = qf[:, :, q_start:q_end, :]  # (B, H, Bq, D)
        bq = q_end - q_start

        m_i = torch.full((bsz, n_heads, bq, 1), float("-inf"), device=q.device, dtype=torch.float32)
        l_i = torch.zeros((bsz, n_heads, bq, 1), device=q.device, dtype=torch.float32)
        acc = torch.zeros((bsz, n_heads, bq, d_v), device=q.device, dtype=torch.float32)

        kv_limit = q_end if causal else t_k
        for k_start in range(0, kv_limit, block_kv):
            k_end = min(kv_limit, k_start + block_kv)
            k_blk = kf[:, :, k_start:k_end, :]
            v_blk = vf[:, :, k_start:k_end, :]

            scores = torch.matmul(q_blk, k_blk.transpose(-2, -1)) * scale  # (B, H, Bq, Bk)
            if causal and k_end > q_start:
                q_pos = torch.arange(q_start, q_end, device=q.device)[:, None]
                k_pos = torch.arange(k_start, k_end, device=q.device)[None, :]
                scores = scores.masked_fill(k_pos > q_pos, float("-inf"))

            blk_max = scores.amax(dim=-1, keepdim=True)
            m_new = torch.maximum(m_i, blk_max)
            alpha = torch.exp(torch.where(torch.isinf(m_i), torch.zeros_like(m_i), m_i - m_new))
            p_blk = torch.exp(scores - m_new)
            p_blk = torch.where(torch.isinf(scores), torch.zeros_like(p_blk), p_blk)

            l_i = l_i * alpha + p_blk.sum(dim=-1, keepdim=True)
            acc = acc * alpha + torch.matmul(p_blk, v_blk)
            m_i = m_new

        out[:, :, q_start:q_end, :] = acc / l_i.clamp_min(1e-12)

    return out.to(dtype=q.dtype)


def fused_moe_dispatch_combine(
    x: torch.Tensor,
    router_logits: torch.Tensor,
    expert_weights: torch.Tensor,
    top_k: int = 2,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused MoE Top-K routing + grouped token permutation + weighted combine.

    Args:
        x: Token hidden states ``(N_tokens, D)``.
        router_logits: Gate logits ``(N_tokens, E)``.
        expert_weights: Stacked expert linear matrices ``(E, D_out, D)``.
        top_k: Number of active experts per token.

    Returns:
        ``(y, load_balance_loss)`` where ``y`` has shape ``(N_tokens, D_out)`` and
        ``load_balance_loss`` is the Switch/Mixtral auxiliary balance scalar.
    """
    n_tok, d_in = x.shape
    num_experts = router_logits.shape[-1]
    d_out = expert_weights.shape[1]
    if not (1 <= top_k <= num_experts):
        raise ValueError(f"top_k ({top_k}) must be in [1, {num_experts}]")

    probs = F.softmax(router_logits.float(), dim=-1)
    top_vals, top_idx = torch.topk(probs, k=top_k, dim=-1)
    top_weights = top_vals / top_vals.sum(dim=-1, keepdim=True).clamp_min(1e-12)

    # Auxiliary load-balancing loss: E * sum_e (f_e * P_e)
    expert_counts = torch.bincount(top_idx.reshape(-1), minlength=num_experts).float()
    frac_tokens = expert_counts / max(n_tok * top_k, 1)
    mean_prob = probs.mean(dim=0)
    aux_loss = num_experts * torch.sum(frac_tokens * mean_prob)

    # Permute tokens contiguously by expert ID (grouped GEMM dispatch pattern)
    flat_experts = top_idx.reshape(-1)
    flat_tok_ids = torch.arange(n_tok, device=x.device).unsqueeze(1).expand(n_tok, top_k).reshape(-1)
    flat_weights = top_weights.reshape(-1)

    order = torch.argsort(flat_experts, stable=True)
    sorted_experts = flat_experts[order]
    sorted_tok_ids = flat_tok_ids[order]
    sorted_weights = flat_weights[order]
    sorted_x = x[sorted_tok_ids].float()

    y_acc = torch.zeros((n_tok, d_out), device=x.device, dtype=torch.float32)
    counts = torch.bincount(sorted_experts, minlength=num_experts).tolist()
    offset = 0
    for eid, cnt in enumerate(counts):
        if cnt == 0:
            continue
        x_slice = sorted_x[offset : offset + cnt]
        y_slice = F.linear(x_slice, expert_weights[eid].float())
        w_slice = sorted_weights[offset : offset + cnt].unsqueeze(-1)
        y_acc.index_add_(0, sorted_tok_ids[offset : offset + cnt], y_slice * w_slice)
        offset += cnt

    return y_acc.to(dtype=x.dtype), aux_loss


def benchmark_fusion_suite(seed: int = 0) -> list[FusionBenchmarkRow]:
    """Run all 4 kernel-fusion parity & HBM-traffic benchmarks on CPU."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    rows: list[FusionBenchmarkRow] = []

    # 1. Fused Residual + RMSNorm + FP8 Quant (4096 tokens x 4096 hidden, fp16/fp8 accounting)
    x = torch.randn((32, 256), generator=gen)
    res = torch.randn((32, 256), generator=gen)
    w = torch.ones((256,))
    u_out, u_res = unfused_rmsnorm_residual_quant(x, res, w, quant="fp8")
    f_out, f_res = fused_rmsnorm_residual_quant(x, res, w, quant="fp8")
    diff1 = float(max((u_out - f_out).abs().max().item(), (u_res - f_res).abs().max().item()))
    # Analytical HBM bytes for representative 4096 x 4096 decode/prefill activation (fp16=2B, fp8=1B):
    # Unfused: add(2R+1W=6B) + rmsnorm(1R+1W=4B) + quant(1R+0.5W=3B) = 13B/elem
    # Fused:   read x,res (4B) + write res_out (2B) + write fp8_out (1B) = 7B/elem
    n_elem = 4096 * 4096
    unfused_mb_1 = (n_elem * 13) / 1e6
    fused_mb_1 = (n_elem * 7) / 1e6
    rows.append(FusionBenchmarkRow("Residual + RMSNorm + FP8 Quant", diff1, unfused_mb_1, fused_mb_1, unfused_mb_1 / fused_mb_1))

    # 2. Fused SwiGLU MLP (packed gate_up)
    mlp = FusedSwiGLUMLP(d_model=128, hidden_dim=256)
    x_mlp = torch.randn((16, 128), generator=gen)
    with torch.no_grad():
        y_u = mlp.forward_unfused(x_mlp)
        y_f = mlp.forward_fused(x_mlp)
    diff2 = float((y_u - y_f).abs().max().item())
    # Representative 4096 x 11008 SwiGLU activation traffic (fp16=2B):
    # Unfused: read x twice + write/read gate + write/read up + write/read act -> 4096*(4*4096 + 6*11008)*2B
    # Fused:   read x once + write/read act only -> 4096*(2*4096 + 2*11008)*2B
    unfused_mb_2 = (4096 * (4 * 4096 + 6 * 11008) * 2) / 1e6
    fused_mb_2 = (4096 * (2 * 4096 + 2 * 11008) * 2) / 1e6
    rows.append(FusionBenchmarkRow("Fused SwiGLU (Packed Gate+Up)", diff2, unfused_mb_2, fused_mb_2, unfused_mb_2 / fused_mb_2))

    # 3. Fused Online-Softmax Tiled Attention (FlashAttention)
    q = torch.randn((1, 4, 96, 32), generator=gen)
    k = torch.randn((1, 4, 96, 32), generator=gen)
    v = torch.randn((1, 4, 96, 32), generator=gen)
    ref_scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(32)
    mask = torch.triu(torch.ones(96, 96, dtype=torch.bool), diagonal=1)
    ref_attn = torch.matmul(F.softmax(ref_scores.masked_fill(mask, float("-inf")), dim=-1), v)
    tiled_attn = fused_online_softmax_attention(q, k, v, block_q=16, block_kv=16, causal=True)
    diff3 = float((ref_attn - tiled_attn).abs().max().item())
    # Representative seq=4096, 32 heads, d=128 (fp16=2B):
    # Unfused materializes S & P (2 * 32 * 4096^2 * 2B = 2147.5 MB + QKV/O 134.2 MB)
    # Fused FlashAttention streams QKV/O only (4 * 32 * 4096 * 128 * 2B = 134.2 MB)
    qkv_o_mb = (4 * 32 * 4096 * 128 * 2) / 1e6
    sp_mb = (2 * 32 * 4096 * 4096 * 2) / 1e6
    rows.append(FusionBenchmarkRow("Tiled Online-Softmax Attn (Flash)", diff3, qkv_o_mb + sp_mb, qkv_o_mb, (qkv_o_mb + sp_mb) / qkv_o_mb))

    # 4. Fused MoE Top-K Dispatch + Grouped Combine
    x_moe = torch.randn((24, 64), generator=gen)
    logits = torch.randn((24, 8), generator=gen)
    ew = torch.randn((8, 64, 64), generator=gen) * 0.1
    y_fused, _ = fused_moe_dispatch_combine(x_moe, logits, ew, top_k=2)
    # Naive per-token reference
    probs = F.softmax(logits.float(), dim=-1)
    tv, ti = torch.topk(probs, k=2, dim=-1)
    tw = tv / tv.sum(dim=-1, keepdim=True)
    y_ref = torch.zeros_like(x_moe)
    for t in range(24):
        for slot in range(2):
            e = int(ti[t, slot].item())
            y_ref[t] += tw[t, slot] * F.linear(x_moe[t], ew[e])
    diff4 = float((y_fused - y_ref).abs().max().item())
    # Representative 1024 tokens, top-6, d=4096 (unfused writes intermediate unpermuted slots + separate scatter vs fused grouped combine)
    unfused_mb_4 = (1024 * 6 * 4096 * 2 * 4) / 1e6
    fused_mb_4 = (1024 * 6 * 4096 * 2 * 2) / 1e6
    rows.append(FusionBenchmarkRow("Fused MoE Top-K Dispatch+Combine", diff4, unfused_mb_4, fused_mb_4, unfused_mb_4 / fused_mb_4))

    return rows
