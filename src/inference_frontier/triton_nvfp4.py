"""Fused Triton NVFP4 E2M1 nibble-packed dequantization + GEMV kernel.

Designed to run natively on both NVIDIA Blackwell/Hopper (CUDA) and AMD
Instinct MI300X/MI350X (ROCm) when Triton + GPU are present, while cleanly
falling back to the exact CPU PyTorch packed GEMV path in CPU-only CI.
"""

from __future__ import annotations

import torch

from inference_frontier.nvfp4 import (
    PackedNVFP4Weight,
    nvfp4_gemv_cpu,
)

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:  # pragma: no cover - CPU-only environments without Triton
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False


if HAS_TRITON:  # pragma: no cover - requires CUDA or ROCm GPU

    @triton.jit
    def _nvfp4_dequant_gemv_kernel(
        x_ptr,          # [K] fp16/fp32
        w_packed_ptr,   # [N, K // 2] uint8 (2x 4-bit E2M1 codebook indices per byte)
        scales_ptr,     # [N, K // 16] fp32 (exact FP8 E4M3fn block scales)
        global_scale_ptr,  # [1] fp32
        lut_ptr,        # [16] fp32 E2M1 codebook LUT
        y_ptr,          # [N] fp32
        N,
        K,
        stride_wn,
        stride_sn,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,  # must be multiple of 32 (2 blocks of 16)
    ):
        pid_n = tl.program_id(0)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = offs_n < N

        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        g_scale = tl.load(global_scale_ptr)

        half_bk: tl.constexpr = BLOCK_K // 2
        for k0 in range(0, K, BLOCK_K):
            byte_offs = (k0 // 2) + tl.arange(0, half_bk)
            byte_mask = (k0 + 2 * tl.arange(0, half_bk)) < K

            packed = tl.load(
                w_packed_ptr + offs_n[:, None] * stride_wn + byte_offs[None, :],
                mask=n_mask[:, None] & byte_mask[None, :],
                other=0x77,  # index 7 == 0.0 in FP4_E2M1_CODEBOOK
            )
            lo_idx = (packed & 0x0F).to(tl.int32)
            hi_idx = ((packed >> 4) & 0x0F).to(tl.int32)

            lo_val = tl.load(lut_ptr + lo_idx)
            hi_val = tl.load(lut_ptr + hi_idx)

            # Each byte holds 2 contiguous elements along K; block_size=16 -> 8 bytes/block.
            blk_idx = (k0 // 16) + (tl.arange(0, half_bk) // 8)
            s8 = tl.load(
                scales_ptr + offs_n[:, None] * stride_sn + blk_idx[None, :],
                mask=n_mask[:, None] & byte_mask[None, :],
                other=0.0,
            )
            eff_scale = s8 * g_scale

            x_lo_offs = k0 + 2 * tl.arange(0, half_bk)
            x_hi_offs = x_lo_offs + 1
            x_lo = tl.load(x_ptr + x_lo_offs, mask=x_lo_offs < K, other=0.0).to(tl.float32)
            x_hi = tl.load(x_ptr + x_hi_offs, mask=x_hi_offs < K, other=0.0).to(tl.float32)

            prod = (lo_val * x_lo[None, :] + hi_val * x_hi[None, :]) * eff_scale
            acc += tl.sum(prod, axis=1)

        tl.store(y_ptr + offs_n, acc, mask=n_mask)


def nvfp4_gemv(x: torch.Tensor, weight: PackedNVFP4Weight) -> torch.Tensor:
    """Execute packed NVFP4 GEMV using fused Triton kernel on GPU or exact CPU fallback.

    Args:
        x: Input activation of shape ``(K,)`` or ``(B, K)``.
        weight: ``PackedNVFP4Weight`` of shape ``(N, K)`` with ``block_size=16``.
    """
    if (
        not HAS_TRITON
        or not x.is_cuda
        or not weight.packed_indices.is_cuda
        or weight.block_size != 16
    ):
        return nvfp4_gemv_cpu(x, weight)

    squeeze = x.ndim == 1  # pragma: no cover
    x_2d = x.unsqueeze(0) if squeeze else x  # pragma: no cover
    if x_2d.shape[0] != 1:  # pragma: no cover
        return nvfp4_gemv_cpu(x, weight)  # pragma: no cover

    n_out, k_in = weight.shape  # pragma: no cover
    y = torch.empty((1, n_out), device=x.device, dtype=torch.float32)  # pragma: no cover
    lut = torch.zeros(16, device=x.device, dtype=torch.float32)  # pragma: no cover
    from inference_frontier.nvfp4 import FP4_E2M1_CODEBOOK  # pragma: no cover

    lut[: FP4_E2M1_CODEBOOK.numel()] = FP4_E2M1_CODEBOOK.to(device=x.device)  # pragma: no cover
    g_scale = weight.global_scale.reshape(1).to(device=x.device, dtype=torch.float32)  # pragma: no cover
    scales_2d = weight.block_scales.to(device=x.device, dtype=torch.float32).contiguous()  # pragma: no cover
    packed_2d = weight.packed_indices.contiguous()  # pragma: no cover

    grid = (triton.cdiv(n_out, 32),)  # pragma: no cover
    _nvfp4_dequant_gemv_kernel[grid](  # pragma: no cover
        x_2d[0].contiguous(),
        packed_2d,
        scales_2d,
        g_scale,
        lut,
        y[0],
        n_out,
        k_in,
        packed_2d.stride(0),
        scales_2d.stride(0),
        BLOCK_N=32,
        BLOCK_K=64,
    )
    out = y.to(dtype=x.dtype)  # pragma: no cover
    return out[0] if squeeze else out  # pragma: no cover
