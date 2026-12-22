"""Blackwell microscaling FP4 quantization: MXFP4, NVFP4, and MixFP4.

Implements exact codebook and scale quantization matching:
- OCP Microscaling MXFP4 (`block_size=32`, power-of-two `E8M0` scale, `4.25` bpe)
- NVIDIA NVFP4 (`arXiv:2509.25149`: `block_size=16`, FP32 per-tensor scale
  `s_32 = amax / (6 * 448)` + FP8 `E4M3` per-block scale `s_8`, `4.50` bpe)
- Adaptive MixFP4 (`arXiv:2605.31035`: `block_size=16`, per-block MSE-optimal
  selection between FP4 `E2M1` and symmetric INT4/E1M2 `{-7..7}` with 1-bit
  format tag, `4.5625` bpe)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Literal, Tuple

import torch
import torch.nn.functional as F

FP4_E2M1_MAX: float = 6.0
INT4_SYM_MAX: float = 7.0
FP8_E4M3_MAX: float = 448.0
E8M0_EXP_MIN: int = -127
E8M0_EXP_MAX: int = 127

# Exact sorted FP4 E2M1 codebook (15 distinct numerical values; +/-0 unified at 0.0).
_FP4_E2M1_VALUES: Tuple[float, ...] = (
    -6.0,
    -4.0,
    -3.0,
    -2.0,
    -1.5,
    -1.0,
    -0.5,
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
)

# Exact sorted symmetric INT4 / E1M2-style uniform codebook (15 values: -7..7).
_INT4_SYM_VALUES: Tuple[float, ...] = tuple(float(v) for v in range(-7, 8))

FP4_E2M1_CODEBOOK: torch.Tensor = torch.tensor(_FP4_E2M1_VALUES, dtype=torch.float32)
INT4_SYM_CODEBOOK: torch.Tensor = torch.tensor(_INT4_SYM_VALUES, dtype=torch.float32)


def _build_fp8_e4m3_pos_table() -> torch.Tensor:
    """Build exact sorted non-negative finite IEEE/NVIDIA FP8 E4M3fn representable values."""
    vals = []
    # Subnormals: exp=0, mant=0..7 -> (m / 8) * 2^-6
    for m in range(8):
        vals.append((m / 8.0) * (2.0**-6))
    # Normals: exp=1..14, mant=0..7 -> (1 + m / 8) * 2^(exp - 7)
    for e in range(1, 15):
        scale = 2.0 ** (e - 7)
        for m in range(8):
            vals.append((1.0 + m / 8.0) * scale)
    # exp=15, mant=0..6 (mant=7 is NaN in E4M3fn) -> max finite = 448.0
    for m in range(7):
        vals.append((1.0 + m / 8.0) * (2.0**8))
    return torch.tensor(vals, dtype=torch.float32)


FP8_E4M3_POS_TABLE: torch.Tensor = _build_fp8_e4m3_pos_table()


def _midpoints(sorted_values: torch.Tensor) -> torch.Tensor:
    return 0.5 * (sorted_values[:-1] + sorted_values[1:])


def quantize_to_codebook(
    x: torch.Tensor, codebook: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize tensor `x` to nearest elements of sorted 1D `codebook`.

    Returns `(quantized_values, indices_uint8)` matching `x.shape`.
    """
    cb = codebook.to(device=x.device, dtype=torch.float32)
    xf = x.to(dtype=torch.float32)
    boundaries = _midpoints(cb)
    idx = torch.bucketize(xf.contiguous(), boundaries, right=False)
    idx = idx.clamp(0, cb.numel() - 1)
    q_vals = cb[idx]
    return q_vals, idx.to(dtype=torch.uint8)


def quantize_fp8_e4m3(x: torch.Tensor) -> torch.Tensor:
    """Quantize tensor to exact finite FP8 E4M3fn values (max magnitude 448.0)."""
    xf = x.to(dtype=torch.float32)
    table = FP8_E4M3_POS_TABLE.to(device=xf.device, dtype=torch.float32)
    boundaries = _midpoints(table)
    sign = torch.sign(xf)
    mag = xf.abs().clamp(max=FP8_E4M3_MAX)
    idx = torch.bucketize(mag.contiguous(), boundaries, right=False).clamp(
        0, table.numel() - 1
    )
    return sign * table[idx]


def quantize_e8m0(
    scale: torch.Tensor, mode: Literal["ceil", "nearest", "floor"] = "ceil"
) -> torch.Tensor:
    """Quantize non-negative scales to exact power-of-two E8M0 values (`2^e`, e in [-127, 127]).

    Zero scales stay exactly zero so all-zero blocks reconstruct cleanly.
    """
    sf = scale.to(dtype=torch.float32)
    is_zero = sf <= 0.0
    safe = sf.clamp_min(2.0**E8M0_EXP_MIN)
    log2_s = torch.log2(safe)
    if mode == "ceil":
        exp = torch.ceil(log2_s)
    elif mode == "nearest":
        exp = torch.round(log2_s)
    elif mode == "floor":
        exp = torch.floor(log2_s)
    else:
        raise ValueError(f"Unsupported E8M0 rounding mode: {mode!r}")
    exp = exp.clamp(float(E8M0_EXP_MIN), float(E8M0_EXP_MAX))
    q = torch.exp2(exp)
    return torch.where(is_zero, torch.zeros_like(q), q)


def _pad_to_blocks(
    x: torch.Tensor, block_size: int
) -> Tuple[torch.Tensor, Tuple[int, ...], int, torch.dtype]:
    if block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")
    orig_shape = tuple(x.shape)
    orig_dtype = x.dtype
    flat = x.reshape(-1).to(dtype=torch.float32)
    orig_numel = flat.numel()
    rem = orig_numel % block_size
    if rem != 0:
        flat = F.pad(flat, (0, block_size - rem), value=0.0)
    return flat.view(-1, block_size), orig_shape, orig_numel, orig_dtype


@dataclass
class MXFP4Tensor:
    """Quantized MXFP4 tensor (4-bit E2M1 codes + power-of-two E8M0 per-block scale)."""

    indices: torch.Tensor  # uint8, shape (num_blocks, block_size)
    scales: torch.Tensor  # float32 (exact E8M0 powers of 2), shape (num_blocks,)
    block_size: int
    orig_shape: Tuple[int, ...]
    orig_numel: int
    orig_dtype: torch.dtype

    @property
    def bits_per_element(self) -> float:
        return 4.0 + 8.0 / self.block_size


@dataclass
class NVFP4Tensor:
    """Quantized NVFP4 tensor (4-bit E2M1 + FP8 E4M3 block scale + FP32 tensor scale)."""

    indices: torch.Tensor  # uint8, shape (num_blocks, block_size)
    block_scales: torch.Tensor  # float32 (exact FP8 E4M3fn values), shape (num_blocks,)
    global_scale: torch.Tensor  # scalar float32: amax / (6 * 448)
    block_size: int
    orig_shape: Tuple[int, ...]
    orig_numel: int
    orig_dtype: torch.dtype

    @property
    def bits_per_element(self) -> float:
        return 4.0 + 8.0 / self.block_size


@dataclass
class MixFP4Tensor:
    """Quantized MixFP4 tensor (adaptive per-block E2M1 vs symmetric INT4/E1M2)."""

    indices: torch.Tensor  # uint8, shape (num_blocks, block_size)
    block_scales: torch.Tensor  # float32 (exact FP8 E4M3fn values), shape (num_blocks,)
    global_scale: torch.Tensor  # scalar float32: amax / (6 * 448)
    format_tag: torch.Tensor  # uint8 (0 = E2M1, 1 = INT4/E1M2), shape (num_blocks,)
    block_size: int
    orig_shape: Tuple[int, ...]
    orig_numel: int
    orig_dtype: torch.dtype

    @property
    def bits_per_element(self) -> float:
        return 4.0 + (8.0 + 1.0) / self.block_size

    @property
    def int4_fraction(self) -> float:
        if self.format_tag.numel() == 0:
            return 0.0
        return float(self.format_tag.to(torch.float32).mean().item())


def quantize_mxfp4(x: torch.Tensor, block_size: int = 32) -> MXFP4Tensor:
    """Quantize tensor `x` to MXFP4 format (group `block_size`, E8M0 scale)."""
    blocks, orig_shape, orig_numel, orig_dtype = _pad_to_blocks(x, block_size)
    amax = blocks.abs().amax(dim=-1)
    scales = quantize_e8m0(amax / FP4_E2M1_MAX, mode="ceil")
    safe_scales = torch.where(scales > 0.0, scales, torch.ones_like(scales))
    scaled = blocks / safe_scales.unsqueeze(-1)
    _, indices = quantize_to_codebook(scaled, FP4_E2M1_CODEBOOK)
    # Zero out codes for exact-zero blocks (index 7 is 0.0 in FP4_E2M1_CODEBOOK).
    zero_mask = scales == 0.0
    if zero_mask.any():
        indices = torch.where(
            zero_mask.unsqueeze(-1), torch.full_like(indices, 7), indices
        )
    return MXFP4Tensor(
        indices=indices,
        scales=scales,
        block_size=block_size,
        orig_shape=orig_shape,
        orig_numel=orig_numel,
        orig_dtype=orig_dtype,
    )


def dequantize_mxfp4(q: MXFP4Tensor) -> torch.Tensor:
    """Dequantize an `MXFP4Tensor` back to its original shape and dtype."""
    cb = FP4_E2M1_CODEBOOK.to(device=q.indices.device, dtype=torch.float32)
    vals = cb[q.indices.to(dtype=torch.long)]
    deq = vals * q.scales.unsqueeze(-1)
    return deq.reshape(-1)[: q.orig_numel].reshape(q.orig_shape).to(dtype=q.orig_dtype)


def quantize_nvfp4(x: torch.Tensor, block_size: int = 16) -> NVFP4Tensor:
    """Quantize tensor `x` to NVFP4 format (`arXiv:2509.25149`).

    Uses two-level scaling:
      - FP32 per-tensor scale: `s_32 = amax / (6 * 448)`
      - FP8 E4M3 per-block scale: `s_8 = E4M3(block_amax / (6 * s_32))`
    """
    blocks, orig_shape, orig_numel, orig_dtype = _pad_to_blocks(x, block_size)
    global_amax = blocks.abs().amax()
    global_scale = global_amax / (FP4_E2M1_MAX * FP8_E4M3_MAX)
    if global_scale.item() == 0.0:
        num_blocks = blocks.shape[0]
        return NVFP4Tensor(
            indices=torch.full(
                (num_blocks, block_size), 7, dtype=torch.uint8, device=blocks.device
            ),
            block_scales=torch.zeros(
                num_blocks, dtype=torch.float32, device=blocks.device
            ),
            global_scale=global_scale,
            block_size=block_size,
            orig_shape=orig_shape,
            orig_numel=orig_numel,
            orig_dtype=orig_dtype,
        )

    block_amax = blocks.abs().amax(dim=-1)
    raw_block_scales = block_amax / (FP4_E2M1_MAX * global_scale)
    block_scales = quantize_fp8_e4m3(raw_block_scales)
    eff_scales = block_scales * global_scale
    safe_eff = torch.where(eff_scales > 0.0, eff_scales, torch.ones_like(eff_scales))
    scaled = blocks / safe_eff.unsqueeze(-1)
    _, indices = quantize_to_codebook(scaled, FP4_E2M1_CODEBOOK)
    zero_mask = eff_scales == 0.0
    if zero_mask.any():
        indices = torch.where(
            zero_mask.unsqueeze(-1), torch.full_like(indices, 7), indices
        )
    return NVFP4Tensor(
        indices=indices,
        block_scales=block_scales,
        global_scale=global_scale,
        block_size=block_size,
        orig_shape=orig_shape,
        orig_numel=orig_numel,
        orig_dtype=orig_dtype,
    )


def dequantize_nvfp4(q: NVFP4Tensor) -> torch.Tensor:
    """Dequantize an `NVFP4Tensor` back to its original shape and dtype."""
    cb = FP4_E2M1_CODEBOOK.to(device=q.indices.device, dtype=torch.float32)
    vals = cb[q.indices.to(dtype=torch.long)]
    eff_scales = q.block_scales * q.global_scale
    deq = vals * eff_scales.unsqueeze(-1)
    return deq.reshape(-1)[: q.orig_numel].reshape(q.orig_shape).to(dtype=q.orig_dtype)


def quantize_mixfp4(x: torch.Tensor, block_size: int = 16) -> MixFP4Tensor:
    """Quantize tensor `x` to MixFP4 format (`arXiv:2605.31035`).

    For every block of size `block_size`, evaluates both FP4 E2M1 (`max=6`) and
    symmetric INT4/E1M2 (`{-7..7}`, `max=7`) under shared FP32 tensor scale +
    per-block FP8 E4M3 scale, and picks whichever minimizes per-block MSE.
    A 1-bit `format_tag` records the winner per block (0 = E2M1, 1 = INT4/E1M2).
    """
    blocks, orig_shape, orig_numel, orig_dtype = _pad_to_blocks(x, block_size)
    num_blocks = blocks.shape[0]
    global_amax = blocks.abs().amax()
    global_scale = global_amax / (FP4_E2M1_MAX * FP8_E4M3_MAX)
    if global_scale.item() == 0.0:
        return MixFP4Tensor(
            indices=torch.full(
                (num_blocks, block_size), 7, dtype=torch.uint8, device=blocks.device
            ),
            block_scales=torch.zeros(
                num_blocks, dtype=torch.float32, device=blocks.device
            ),
            global_scale=global_scale,
            format_tag=torch.zeros(
                num_blocks, dtype=torch.uint8, device=blocks.device
            ),
            block_size=block_size,
            orig_shape=orig_shape,
            orig_numel=orig_numel,
            orig_dtype=orig_dtype,
        )

    block_amax = blocks.abs().amax(dim=-1)

    # Candidate 0: FP4 E2M1 (exact match to NVFP4)
    s8_e2m1 = quantize_fp8_e4m3(block_amax / (FP4_E2M1_MAX * global_scale))
    eff_e2m1 = s8_e2m1 * global_scale
    safe_e2m1 = torch.where(eff_e2m1 > 0.0, eff_e2m1, torch.ones_like(eff_e2m1))
    q_e2m1, idx_e2m1 = quantize_to_codebook(
        blocks / safe_e2m1.unsqueeze(-1), FP4_E2M1_CODEBOOK
    )
    zero_e2m1 = eff_e2m1 == 0.0
    if zero_e2m1.any():
        idx_e2m1 = torch.where(
            zero_e2m1.unsqueeze(-1), torch.full_like(idx_e2m1, 7), idx_e2m1
        )
        q_e2m1 = torch.where(
            zero_e2m1.unsqueeze(-1), torch.zeros_like(q_e2m1), q_e2m1
        )
    rec_e2m1 = q_e2m1 * eff_e2m1.unsqueeze(-1)
    mse_e2m1 = (rec_e2m1 - blocks).pow(2).mean(dim=-1)

    # Candidate 1: Symmetric INT4 / E1M2 ({-7..7}, max=7)
    s8_int4 = quantize_fp8_e4m3(block_amax / (INT4_SYM_MAX * global_scale))
    eff_int4 = s8_int4 * global_scale
    safe_int4 = torch.where(eff_int4 > 0.0, eff_int4, torch.ones_like(eff_int4))
    q_int4, idx_int4 = quantize_to_codebook(
        blocks / safe_int4.unsqueeze(-1), INT4_SYM_CODEBOOK
    )
    zero_int4 = eff_int4 == 0.0
    if zero_int4.any():
        idx_int4 = torch.where(
            zero_int4.unsqueeze(-1), torch.full_like(idx_int4, 7), idx_int4
        )
        q_int4 = torch.where(
            zero_int4.unsqueeze(-1), torch.zeros_like(q_int4), q_int4
        )
    rec_int4 = q_int4 * eff_int4.unsqueeze(-1)
    mse_int4 = (rec_int4 - blocks).pow(2).mean(dim=-1)

    # Pick strictly lower MSE per block (tie -> E2M1).
    use_int4 = mse_int4 < mse_e2m1
    indices = torch.where(use_int4.unsqueeze(-1), idx_int4, idx_e2m1)
    block_scales = torch.where(use_int4, s8_int4, s8_e2m1)
    format_tag = use_int4.to(dtype=torch.uint8)

    return MixFP4Tensor(
        indices=indices,
        block_scales=block_scales,
        global_scale=global_scale,
        format_tag=format_tag,
        block_size=block_size,
        orig_shape=orig_shape,
        orig_numel=orig_numel,
        orig_dtype=orig_dtype,
    )


def dequantize_mixfp4(q: MixFP4Tensor) -> torch.Tensor:
    """Dequantize a `MixFP4Tensor` back to its original shape and dtype."""
    cb_e2m1 = FP4_E2M1_CODEBOOK.to(device=q.indices.device, dtype=torch.float32)
    cb_int4 = INT4_SYM_CODEBOOK.to(device=q.indices.device, dtype=torch.float32)
    idx = q.indices.to(dtype=torch.long)
    vals_e2m1 = cb_e2m1[idx]
    vals_int4 = cb_int4[idx]
    use_int4 = (q.format_tag == 1).unsqueeze(-1)
    vals = torch.where(use_int4, vals_int4, vals_e2m1)
    eff_scales = q.block_scales * q.global_scale
    deq = vals * eff_scales.unsqueeze(-1)
    return deq.reshape(-1)[: q.orig_numel].reshape(q.orig_shape).to(dtype=q.orig_dtype)


def _compute_metrics(
    x: torch.Tensor, x_hat: torch.Tensor, bits_per_element: float
) -> Dict[str, float]:
    xf = x.reshape(-1).to(dtype=torch.float64)
    hf = x_hat.reshape(-1).to(dtype=torch.float64)
    diff = xf - hf
    sig_pow = float((xf * xf).sum().item())
    err_pow = float((diff * diff).sum().item())
    mse = err_pow / max(xf.numel(), 1)
    if sig_pow == 0.0 and err_pow == 0.0:
        sqnr_db = float("inf")
        rel_l2 = 0.0
        cos_sim = 1.0
    elif err_pow == 0.0:
        sqnr_db = float("inf")
        rel_l2 = 0.0
        cos_sim = 1.0
    else:
        sqnr_db = float(10.0 * torch.log10(torch.tensor(sig_pow / err_pow)).item())
        rel_l2 = float((err_pow**0.5) / (sig_pow**0.5))
        norm_h = float((hf * hf).sum().item() ** 0.5)
        cos_sim = float((xf * hf).sum().item() / ((sig_pow**0.5) * norm_h)) if norm_h > 0.0 else 0.0
    return {
        "sqnr_db": sqnr_db,
        "rel_l2_error": rel_l2,
        "bits_per_element": float(bits_per_element),
        "cosine_similarity": cos_sim,
        "mse": mse,
    }


def compare_fp4_formats(x: torch.Tensor) -> Dict[str, Dict[str, float]]:
    """Compare MXFP4 (g=32), NVFP4 (g=16), and MixFP4 (g=16) on tensor `x`.

    Returns dict keyed by `"mxfp4"`, `"nvfp4"`, `"mixfp4"` with SQNR (dB),
    relative L2 error, bits-per-element (`4.25`, `4.50`, `4.5625`), cosine
    similarity, and MSE.
    """
    q_mx = quantize_mxfp4(x, block_size=32)
    q_nv = quantize_nvfp4(x, block_size=16)
    q_mix = quantize_mixfp4(x, block_size=16)

    m_mx = _compute_metrics(x, dequantize_mxfp4(q_mx), q_mx.bits_per_element)
    m_nv = _compute_metrics(x, dequantize_nvfp4(q_nv), q_nv.bits_per_element)
    m_mix = _compute_metrics(x, dequantize_mixfp4(q_mix), q_mix.bits_per_element)
    m_mix["int4_fraction"] = q_mix.int4_fraction

    return {
        "mxfp4": m_mx,
        "nvfp4": m_nv,
        "mixfp4": m_mix,
    }


def pack_e2m1_nibbles(indices: torch.Tensor) -> torch.Tensor:
    """Pack 4-bit E2M1 codebook indices (0..15) two per uint8 byte along the last dim.

    Low nibble (bits 0..3) stores even positions; high nibble (bits 4..7) stores odd
    positions. Odd last dimensions are zero-padded with index 7 (value ``0.0``).
    """
    if indices.dtype != torch.uint8:
        indices = indices.to(dtype=torch.uint8)
    if (indices > 15).any():
        raise ValueError("E2M1 nibble indices must be in [0, 15]")
    last_dim = indices.shape[-1]
    if last_dim % 2 != 0:
        indices = F.pad(indices, (0, 1), value=7)
    lo = indices[..., 0::2] & 0x0F
    hi = (indices[..., 1::2] & 0x0F) << 4
    return (lo | hi).contiguous()


def unpack_e2m1_nibbles(packed: torch.Tensor, orig_last_dim: int | None = None) -> torch.Tensor:
    """Unpack two 4-bit E2M1 indices per uint8 byte back into ``uint8`` codes."""
    if packed.dtype != torch.uint8:
        raise ValueError(f"Expected uint8 packed tensor, got {packed.dtype}")
    lo = packed & 0x0F
    hi = (packed >> 4) & 0x0F
    out = torch.stack((lo, hi), dim=-1).flatten(-2)
    if orig_last_dim is not None:
        out = out[..., :orig_last_dim]
    return out.contiguous()


@dataclass
class PackedNVFP4Weight:
    """2D linear weight ``(N, K)`` stored with 2-element/byte nibble-packed E2M1 codes.

    Uses ``uint8`` packed indices (``N x ceil(K/2)``), per-block FP8 E4M3 scales
    (1 byte per ``block_size`` elements in hardware; kept as exact E4M3 float32 for CPU
    execution), and a scalar FP32 global scale (~4.5 bits/element for ``block_size=16``).
    """

    packed_indices: torch.Tensor  # uint8, shape (N, K_padded // 2)
    block_scales: torch.Tensor    # float32 (exact FP8 E4M3fn), shape (N, K_padded // block_size)
    global_scale: torch.Tensor    # scalar float32
    shape: Tuple[int, int]        # (N, K)
    padded_k: int
    block_size: int = 16
    orig_dtype: torch.dtype = torch.float32

    @property
    def hardware_storage_bytes(self) -> int:
        """Exact device memory bytes (4-bit packed codes + 8-bit E4M3 scales + FP32 global)."""
        n_out, _ = self.shape
        code_bytes = int(self.packed_indices.numel())
        scale_bytes = n_out * (self.padded_k // self.block_size)
        return code_bytes + scale_bytes + 4

    @property
    def actual_bits_per_element(self) -> float:
        n_out, k_in = self.shape
        denom = max(n_out * k_in, 1)
        return (self.hardware_storage_bytes * 8.0) / denom


def pack_nvfp4_linear_weight(weight: torch.Tensor, block_size: int = 16) -> PackedNVFP4Weight:
    """Quantize and nibble-pack a 2D linear weight ``(N, K)`` into ``PackedNVFP4Weight``."""
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight (N, K), got shape {tuple(weight.shape)}")
    if block_size <= 0 or block_size % 2 != 0:
        raise ValueError(f"block_size must be a positive even integer, got {block_size}")
    n_out, k_in = weight.shape
    rem = k_in % block_size
    padded_k = k_in if rem == 0 else k_in + (block_size - rem)
    w_pad = F.pad(weight, (0, padded_k - k_in), value=0.0) if padded_k != k_in else weight
    q = quantize_nvfp4(w_pad, block_size=block_size)
    idx_2d = q.indices.reshape(n_out, padded_k)
    scales_2d = q.block_scales.reshape(n_out, padded_k // block_size)
    packed = pack_e2m1_nibbles(idx_2d)
    return PackedNVFP4Weight(
        packed_indices=packed,
        block_scales=scales_2d,
        global_scale=q.global_scale,
        shape=(n_out, k_in),
        padded_k=padded_k,
        block_size=block_size,
        orig_dtype=weight.dtype,
    )


def dequantize_packed_nvfp4_weight(weight: PackedNVFP4Weight) -> torch.Tensor:
    """Unpack and dequantize ``PackedNVFP4Weight`` back to ``(N, K)``."""
    n_out, k_in = weight.shape
    idx_2d = unpack_e2m1_nibbles(weight.packed_indices, orig_last_dim=weight.padded_k)
    cb = FP4_E2M1_CODEBOOK.to(device=idx_2d.device, dtype=torch.float32)
    vals = cb[idx_2d.to(dtype=torch.long)].view(n_out, weight.padded_k // weight.block_size, weight.block_size)
    eff_scales = (weight.block_scales * weight.global_scale).unsqueeze(-1)
    deq = (vals * eff_scales).reshape(n_out, weight.padded_k)[:, :k_in]
    return deq.to(dtype=weight.orig_dtype)


def nvfp4_gemv_cpu(x: torch.Tensor, weight: PackedNVFP4Weight) -> torch.Tensor:
    """Reference CPU packed-nibble NVFP4 dequant + GEMV matching eager ``F.linear``."""
    w_deq = dequantize_packed_nvfp4_weight(weight).to(device=x.device, dtype=torch.float32)
    xf = x.to(dtype=torch.float32)
    out = F.linear(xf, w_deq)
    return out.to(dtype=x.dtype)

