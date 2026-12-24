"""KIVI-style low-bit KV-cache quantization, FP8 baseline, and TurboQuant-MSE comparison.

Implements:
- KIVI (`arXiv:2402.02750`): tuning-free asymmetric 2-bit / 4-bit groupwise
  quantization with per-channel K (grouped along sequence length), per-token V
  (grouped along head dimension), FP16 scale/zero-point per group, and an
  optional FP16 residual window for the most recent tokens.
- FP8 E4M3fn KV-cache baseline reusing ``quantize_fp8_e4m3`` from ``nvfp4.py``
  with per-tensor (or per-token) FP32 scaling.
- TurboQuant-MSE style rotation baseline (`arXiv:2504.19874`): randomized
  Walsh-Hadamard transform (RHT) on unit-normalized vectors with FP16 L2 norms
  and exact Beta-marginal Lloyd-Max scalar codebooks (no per-group scale/zp).
- Analytical memory amortization (4K / 32K / 128K) and serving-cost roofline
  model (analytical simulation, not hardware measurement).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
from typing import Any, Literal

import torch
import torch.nn.functional as F

from inference_frontier.hw_sim import (
    COMPUTE_EFFICIENCY,
    HARDWARE_PRESETS,
    MEMORY_EFFICIENCY,
    MODEL_PRESETS,
)
from inference_frontier.nvfp4 import FP8_E4M3_MAX, quantize_fp8_e4m3

Granularity = Literal["per_channel", "per_token"]
SchemeName = Literal["fp16", "fp8", "kivi", "turboquant_mse"]

# Published RunPod H200 single-GPU on-demand list price (Dec 2026); used only
# for illustrative analytical cost projections, not measured cloud billing.
DEFAULT_H200_USD_PER_HR: float = 5.29
MODEL_REF_KEY: str = "llama3_70b"
HW_REF_KEY: str = "h200"


@dataclass
class QuantizedKVGroupTensor:
    """Simulated bit-packed KIVI asymmetric groupwise quantized KV tensor."""

    codes: torch.Tensor  # uint8 values in [0, 2^bits - 1]
    scales: torch.Tensor  # float16 scale per group
    zero_points: torch.Tensor  # float16 min/zero-point per group
    residual: torch.Tensor  # float16 unquantized trailing tokens (B, H, T_res, D)
    bits: int
    group_size: int
    granularity: Granularity
    residual_window: int
    orig_shape: tuple[int, int, int, int]
    quant_tokens: int
    residual_tokens: int
    orig_dtype: torch.dtype
    padded_head_dim: int

    @property
    def num_groups(self) -> int:
        return int(self.scales.numel())

    def packed_bytes(self, include_residual: bool = True) -> int:
        """Exact bit-packed storage bytes (codes + FP16 scale/zp + optional FP16 residual)."""
        bsz, n_heads, _, head_dim = self.orig_shape
        # Real kernels bit-pack 2-bit/4-bit codes tightly without padding head_dim.
        code_bits = bsz * self.quant_tokens * n_heads * head_dim * self.bits
        code_bytes = (code_bits + 7) // 8
        # FP16 scale (2 B) + FP16 zero-point (2 B) = 4 B per group (num_groups includes bsz).
        meta_bytes = self.num_groups * 4
        res_bytes = (
            bsz * self.residual_tokens * n_heads * head_dim * 2
            if include_residual
            else 0
        )
        return code_bytes + meta_bytes + res_bytes

    @property
    def effective_bits_per_element(self) -> float:
        bsz, n_heads, seq_len, head_dim = self.orig_shape
        total_elems = bsz * n_heads * seq_len * head_dim
        if total_elems == 0:
            return 0.0
        return (self.packed_bytes() * 8.0) / total_elems


@dataclass
class FP8KVTensor:
    """Simulated FP8 E4M3fn KV tensor with FP32 scale(s)."""

    values: torch.Tensor  # float32 holding exact finite E4M3fn values
    scales: torch.Tensor  # float32 (scalar for per-tensor, or (B, H, T, 1) for per-token)
    per_token: bool
    orig_shape: tuple[int, int, int, int]
    orig_dtype: torch.dtype

    def packed_bytes(self) -> int:
        bsz, n_heads, seq_len, head_dim = self.orig_shape
        elem_bytes = bsz * n_heads * seq_len * head_dim
        scale_bytes = int(self.scales.numel()) * 4
        return elem_bytes + scale_bytes

    @property
    def effective_bits_per_element(self) -> float:
        bsz, n_heads, seq_len, head_dim = self.orig_shape
        total_elems = bsz * n_heads * seq_len * head_dim
        if total_elems == 0:
            return 0.0
        return (self.packed_bytes() * 8.0) / total_elems


@dataclass
class RotatedKVTensor:
    """Simulated TurboQuant-MSE style RHT + Beta Lloyd-Max quantized KV tensor."""

    codes: torch.Tensor  # uint8 indices in [0, 2^bits - 1]
    norms: torch.Tensor  # float16 L2 norm per (b, h, t) vector
    residual: torch.Tensor  # float16 unquantized trailing tokens
    codebook: torch.Tensor  # float32 centroids on [-1, 1]
    signs: torch.Tensor  # float32 Rademacher +/-1 diagonal of length head_dim
    bits: int
    residual_window: int
    orig_shape: tuple[int, int, int, int]
    quant_tokens: int
    residual_tokens: int
    orig_dtype: torch.dtype

    def packed_bytes(self, include_residual: bool = True) -> int:
        bsz, n_heads, _, head_dim = self.orig_shape
        code_bits = bsz * self.quant_tokens * n_heads * head_dim * self.bits
        code_bytes = (code_bits + 7) // 8
        # One FP16 L2 norm per (batch, head, token) vector; no group scale/zero-point.
        norm_bytes = bsz * self.quant_tokens * n_heads * 2
        res_bytes = (
            bsz * self.residual_tokens * n_heads * head_dim * 2
            if include_residual
            else 0
        )
        return code_bytes + norm_bytes + res_bytes

    @property
    def effective_bits_per_element(self) -> float:
        bsz, n_heads, seq_len, head_dim = self.orig_shape
        total_elems = bsz * n_heads * seq_len * head_dim
        if total_elems == 0:
            return 0.0
        return (self.packed_bytes() * 8.0) / total_elems


@dataclass(frozen=True)
class MemoryBreakdown:
    """Exact bit-packed KV memory accounting for one layer (K + V combined)."""

    scheme: str
    seq_len: int
    n_kv_heads: int
    head_dim: int
    n_layers: int
    quant_tokens: int
    residual_tokens: int
    payload_bytes_per_layer: int
    metadata_bytes_per_layer: int
    residual_bytes_per_layer: int
    total_bytes_per_layer: int
    bytes_per_token_layer: float
    effective_bpe: float
    compression_vs_fp16: float
    total_bytes_all_layers: int


@dataclass(frozen=True)
class EvalMetrics:
    """Attention-level and tensor-level fidelity metrics for a KV quantization scheme."""

    label: str
    scheme: str
    k_granularity: str
    v_granularity: str
    bits: int
    group_size: int
    residual_window: int
    attn_cosine_sim: float
    max_logit_error: float
    mean_logit_abs_error: float
    k_sqnr_db: float
    v_sqnr_db: float
    attn_sqnr_db: float
    bytes_per_token_layer: float
    effective_bpe: float
    compression_vs_fp16: float


def _sqnr_db(ref: torch.Tensor, hat: torch.Tensor) -> float:
    rf = ref.reshape(-1).to(dtype=torch.float64)
    hf = hat.reshape(-1).to(dtype=torch.float64)
    diff = rf - hf
    sig_pow = float((rf * rf).sum().item())
    err_pow = float((diff * diff).sum().item())
    if err_pow == 0.0:
        return float("inf")
    if sig_pow == 0.0:
        return float("-inf")
    return float(10.0 * math.log10(sig_pow / err_pow))


def _validate_4d(x: torch.Tensor, name: str = "x") -> tuple[int, int, int, int]:
    if x.ndim != 4:
        raise ValueError(f"{name} must be 4D (batch, heads, seq_len, head_dim), got {x.ndim}D")
    b, h, t, d = x.shape
    return int(b), int(h), int(t), int(d)


def quantize_groupwise_asymmetric(
    x: torch.Tensor,
    bits: int = 2,
    group_size: int = 64,
    granularity: Granularity = "per_channel",
    residual_window: int = 128,
) -> QuantizedKVGroupTensor:
    """Quantize a 4D KV tensor ``(B, H, T, D)`` using KIVI asymmetric groupwise scaling.

    For ``per_channel`` (KIVI keys), groups span ``group_size`` consecutive tokens
    along ``dim=-2``; any incomplete tail beyond full groups stays in the FP16
    residual buffer, matching KIVI's streaming implementation. For ``per_token``
    (KIVI values), groups span ``group_size`` channels along ``dim=-1``.
    """
    bsz, n_heads, seq_len, head_dim = _validate_4d(x)
    if bits not in (2, 4):
        raise ValueError(f"bits must be 2 or 4, got {bits}")
    if group_size <= 0:
        raise ValueError(f"group_size must be positive, got {group_size}")
    if residual_window < 0:
        raise ValueError(f"residual_window must be >= 0, got {residual_window}")
    if granularity not in ("per_channel", "per_token"):
        raise ValueError(f"Unsupported granularity: {granularity!r}")

    orig_shape = (bsz, n_heads, seq_len, head_dim)
    orig_dtype = x.dtype
    xf = x.to(dtype=torch.float32)

    base_res = min(residual_window, seq_len)
    prefix_len = seq_len - base_res
    if granularity == "per_channel":
        n_seq_groups = prefix_len // group_size
        quant_tokens = n_seq_groups * group_size
    else:
        quant_tokens = prefix_len
    residual_tokens = seq_len - quant_tokens

    residual = xf[:, :, quant_tokens:, :].to(dtype=torch.float16)
    qmax = float((1 << bits) - 1)
    padded_head_dim = head_dim

    if quant_tokens == 0 or head_dim == 0 or n_heads == 0 or bsz == 0:
        return QuantizedKVGroupTensor(
            codes=torch.empty(0, dtype=torch.uint8, device=x.device),
            scales=torch.empty(0, dtype=torch.float16, device=x.device),
            zero_points=torch.empty(0, dtype=torch.float16, device=x.device),
            residual=residual,
            bits=bits,
            group_size=group_size,
            granularity=granularity,
            residual_window=residual_window,
            orig_shape=orig_shape,
            quant_tokens=0,
            residual_tokens=residual_tokens,
            orig_dtype=orig_dtype,
            padded_head_dim=padded_head_dim,
        )

    prefix = xf[:, :, :quant_tokens, :]
    if granularity == "per_channel":
        # (B, H, n_groups, G, D) -> min/max along group tokens (dim=3)
        n_groups = quant_tokens // group_size
        grouped = prefix.reshape(bsz, n_heads, n_groups, group_size, head_dim)
        g_min = grouped.amin(dim=3, keepdim=True)
        g_max = grouped.amax(dim=3, keepdim=True)
        zero_points = g_min.to(dtype=torch.float16)
        raw_scale = (g_max - g_min) / qmax
        scales = raw_scale.to(dtype=torch.float16)
        zp_f = zero_points.to(dtype=torch.float32)
        sc_f = scales.to(dtype=torch.float32)
        safe_sc = torch.where(sc_f > 0.0, sc_f, torch.ones_like(sc_f))
        codes = torch.round((grouped - zp_f) / safe_sc).clamp(0.0, qmax)
        codes = torch.where(sc_f > 0.0, codes, torch.zeros_like(codes)).to(dtype=torch.uint8)
    else:
        # (B, H, T_q, n_groups, G) -> min/max along group channels (dim=-1)
        rem = head_dim % group_size
        if rem != 0:
            pad_d = group_size - rem
            tail = prefix[..., -1:].expand(-1, -1, -1, pad_d)
            prefix = torch.cat((prefix, tail), dim=-1)
            padded_head_dim = head_dim + pad_d
        n_groups = padded_head_dim // group_size
        grouped = prefix.reshape(bsz, n_heads, quant_tokens, n_groups, group_size)
        g_min = grouped.amin(dim=-1, keepdim=True)
        g_max = grouped.amax(dim=-1, keepdim=True)
        zero_points = g_min.to(dtype=torch.float16)
        raw_scale = (g_max - g_min) / qmax
        scales = raw_scale.to(dtype=torch.float16)
        zp_f = zero_points.to(dtype=torch.float32)
        sc_f = scales.to(dtype=torch.float32)
        safe_sc = torch.where(sc_f > 0.0, sc_f, torch.ones_like(sc_f))
        codes = torch.round((grouped - zp_f) / safe_sc).clamp(0.0, qmax)
        codes = torch.where(sc_f > 0.0, codes, torch.zeros_like(codes)).to(dtype=torch.uint8)

    return QuantizedKVGroupTensor(
        codes=codes,
        scales=scales,
        zero_points=zero_points,
        residual=residual,
        bits=bits,
        group_size=group_size,
        granularity=granularity,
        residual_window=residual_window,
        orig_shape=orig_shape,
        quant_tokens=quant_tokens,
        residual_tokens=residual_tokens,
        orig_dtype=orig_dtype,
        padded_head_dim=padded_head_dim,
    )


def dequantize_groupwise_asymmetric(q: QuantizedKVGroupTensor) -> torch.Tensor:
    """Dequantize a ``QuantizedKVGroupTensor`` back to its original shape and dtype."""
    bsz, n_heads, _, head_dim = q.orig_shape
    parts: list[torch.Tensor] = []
    if q.quant_tokens > 0:
        vals = q.codes.to(dtype=torch.float32)
        sc_f = q.scales.to(dtype=torch.float32)
        zp_f = q.zero_points.to(dtype=torch.float32)
        rec = vals * sc_f + zp_f
        if q.granularity == "per_channel":
            prefix = rec.reshape(bsz, n_heads, q.quant_tokens, head_dim)
        else:
            prefix = rec.reshape(bsz, n_heads, q.quant_tokens, q.padded_head_dim)[
                ..., :head_dim
            ]
        parts.append(prefix)
    if q.residual_tokens > 0:
        parts.append(q.residual.to(dtype=torch.float32))
    if not parts:
        return torch.empty(q.orig_shape, dtype=q.orig_dtype, device=q.residual.device)
    out = parts[0] if len(parts) == 1 else torch.cat(parts, dim=2)
    return out.to(dtype=q.orig_dtype)


def quantize_fp8_kv(x: torch.Tensor, per_token: bool = False) -> FP8KVTensor:
    """Quantize a 4D KV tensor to simulated FP8 E4M3fn using ``nvfp4.quantize_fp8_e4m3``."""
    orig_shape = _validate_4d(x)
    orig_dtype = x.dtype
    xf = x.to(dtype=torch.float32)
    if per_token:
        amax = xf.abs().amax(dim=-1, keepdim=True)
    else:
        amax = xf.abs().amax()
    scales = amax / FP8_E4M3_MAX
    safe_sc = torch.where(scales > 0.0, scales, torch.ones_like(scales))
    q_vals = quantize_fp8_e4m3(xf / safe_sc)
    q_vals = torch.where(scales > 0.0, q_vals, torch.zeros_like(q_vals))
    return FP8KVTensor(
        values=q_vals,
        scales=scales,
        per_token=per_token,
        orig_shape=orig_shape,
        orig_dtype=orig_dtype,
    )


def dequantize_fp8_kv(q: FP8KVTensor) -> torch.Tensor:
    """Dequantize an ``FP8KVTensor`` back to its original shape and dtype."""
    return (q.values * q.scales).to(dtype=q.orig_dtype)


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def make_rademacher_signs(
    dim: int,
    seed: int = 12345,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Deterministic +/-1 Rademacher sign vector of length ``dim``."""
    if not _is_power_of_two(dim):
        raise ValueError(f"dim must be a power of 2 for Walsh-Hadamard rotation, got {dim}")
    gen = torch.Generator(device="cpu").manual_seed(seed)
    bits = torch.randint(0, 2, (dim,), generator=gen)
    signs = (bits.to(dtype=torch.float32) * 2.0 - 1.0).to(device=device, dtype=dtype)
    return signs


def fwht(x: torch.Tensor) -> torch.Tensor:
    """Orthonormal Fast Walsh-Hadamard Transform along the last dimension."""
    dim = x.shape[-1]
    if not _is_power_of_two(dim):
        raise ValueError(f"last dim must be a power of 2 for FWHT, got {dim}")
    out = x.to(dtype=torch.float32).clone()
    shape = out.shape
    out = out.reshape(-1, dim)
    h = 1
    while h < dim:
        out = out.view(-1, dim // (2 * h), 2, h)
        a = out[:, :, 0, :]
        b = out[:, :, 1, :]
        out = torch.stack((a + b, a - b), dim=2).view(-1, dim)
        h *= 2
    out = out / math.sqrt(float(dim))
    return out.view(shape)


def randomized_hadamard_rotate(x: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    """Apply ``R(x) = H D x / sqrt(d)`` along the last dimension."""
    return fwht(x.to(dtype=torch.float32) * signs.to(device=x.device, dtype=torch.float32))


def randomized_hadamard_unrotate(y: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    """Exact inverse ``R^T(y) = D H y / sqrt(d)`` along the last dimension."""
    return fwht(y.to(dtype=torch.float32)) * signs.to(device=y.device, dtype=torch.float32)


@lru_cache(maxsize=32)
def _cached_beta_lloyd_max(dim: int, bits: int, num_grid: int, max_iters: int) -> tuple[float, ...]:
    if dim < 4:
        raise ValueError(f"dim must be >= 4 for Beta marginal density, got {dim}")
    if bits not in (2, 3, 4):
        raise ValueError(f"bits must be in (2, 3, 4), got {bits}")
    k_levels = 1 << bits
    # Marginal coordinate of a uniform point on S^{d-1} has PDF proportional
    # to (1 - u^2)^((d - 3) / 2) on [-1, 1] (TurboQuant arXiv:2504.19874).
    u_max = min(1.0 - 1e-6, 6.0 / math.sqrt(float(dim)))
    grid = torch.linspace(-u_max, u_max, num_grid, dtype=torch.float64)
    exp = 0.5 * float(dim - 3)
    log_pdf = exp * torch.log1p(-grid * grid)
    pdf = torch.exp(log_pdf - log_pdf.max())
    pdf = pdf / pdf.sum()
    cdf = torch.cumsum(pdf, dim=0)

    # Initialize centroids at equal-probability quantiles.
    q_probs = torch.linspace(0.5 / k_levels, 1.0 - 0.5 / k_levels, k_levels, dtype=torch.float64)
    init_idx = torch.searchsorted(cdf, q_probs).clamp(0, num_grid - 1)
    centroids = grid[init_idx].clone()

    for _ in range(max_iters):
        boundaries = 0.5 * (centroids[:-1] + centroids[1:])
        assign = torch.bucketize(grid, boundaries, right=False)
        new_centroids = centroids.clone()
        for c in range(k_levels):
            mask = assign == c
            if mask.any():
                w = pdf[mask]
                new_centroids[c] = (grid[mask] * w).sum() / w.sum()
        # Symmetrize to preserve exact zero-mean structure.
        new_centroids = 0.5 * (new_centroids - torch.flip(new_centroids, dims=(0,)))
        if torch.max(torch.abs(new_centroids - centroids)).item() < 1e-10:
            centroids = new_centroids
            break
        centroids = new_centroids
    return tuple(float(v) for v in centroids.tolist())


def beta_lloyd_max_codebook(dim: int, bits: int = 2) -> torch.Tensor:
    """Return exact sorted Lloyd-Max centroids for unit-sphere coordinates in R^``dim``."""
    vals = _cached_beta_lloyd_max(dim, bits, 4096, 200)
    return torch.tensor(vals, dtype=torch.float32)


def quantize_turboquant_mse(
    x: torch.Tensor,
    bits: int = 2,
    residual_window: int = 0,
    sign_seed: int = 12345,
) -> RotatedKVTensor:
    """TurboQuant-MSE style online vector quantization (RHT + Beta Lloyd-Max).

    Stores one FP16 L2 norm per ``(batch, head, token)`` vector plus ``bits``-bit
    scalar codebook indices for the rotated unit vector. Eliminates per-group
    scale/zero-point overhead.
    """
    bsz, n_heads, seq_len, head_dim = _validate_4d(x)
    if bits not in (2, 3, 4):
        raise ValueError(f"bits must be in (2, 3, 4), got {bits}")
    if residual_window < 0:
        raise ValueError(f"residual_window must be >= 0, got {residual_window}")
    if not _is_power_of_two(head_dim):
        raise ValueError(f"head_dim must be a power of 2, got {head_dim}")

    orig_shape = (bsz, n_heads, seq_len, head_dim)
    orig_dtype = x.dtype
    xf = x.to(dtype=torch.float32)

    residual_tokens = min(residual_window, seq_len)
    quant_tokens = seq_len - residual_tokens
    residual = xf[:, :, quant_tokens:, :].to(dtype=torch.float16)
    signs = make_rademacher_signs(head_dim, seed=sign_seed, device=x.device, dtype=torch.float32)
    codebook = beta_lloyd_max_codebook(head_dim, bits=bits).to(device=x.device, dtype=torch.float32)

    if quant_tokens == 0:
        return RotatedKVTensor(
            codes=torch.empty(0, dtype=torch.uint8, device=x.device),
            norms=torch.empty(0, dtype=torch.float16, device=x.device),
            residual=residual,
            codebook=codebook,
            signs=signs,
            bits=bits,
            residual_window=residual_window,
            orig_shape=orig_shape,
            quant_tokens=0,
            residual_tokens=residual_tokens,
            orig_dtype=orig_dtype,
        )

    prefix = xf[:, :, :quant_tokens, :]
    norms_f = torch.linalg.vector_norm(prefix, dim=-1, keepdim=True)
    norms = norms_f.squeeze(-1).to(dtype=torch.float16)
    safe_norms = torch.where(norms_f > 0.0, norms_f, torch.ones_like(norms_f))
    unit = prefix / safe_norms
    rot = randomized_hadamard_rotate(unit, signs)
    boundaries = 0.5 * (codebook[:-1] + codebook[1:])
    codes = torch.bucketize(rot.contiguous(), boundaries, right=False).clamp(
        0, codebook.numel() - 1
    ).to(dtype=torch.uint8)
    return RotatedKVTensor(
        codes=codes,
        norms=norms,
        residual=residual,
        codebook=codebook,
        signs=signs,
        bits=bits,
        residual_window=residual_window,
        orig_shape=orig_shape,
        quant_tokens=quant_tokens,
        residual_tokens=residual_tokens,
        orig_dtype=orig_dtype,
    )


def dequantize_turboquant_mse(q: RotatedKVTensor) -> torch.Tensor:
    """Dequantize a ``RotatedKVTensor`` back to its original shape and dtype."""
    parts: list[torch.Tensor] = []
    if q.quant_tokens > 0:
        cb = q.codebook.to(device=q.codes.device, dtype=torch.float32)
        rot_hat = cb[q.codes.to(dtype=torch.long)]
        unit_hat = randomized_hadamard_unrotate(rot_hat, q.signs)
        norms_f = q.norms.to(device=q.codes.device, dtype=torch.float32).unsqueeze(-1)
        parts.append(unit_hat * norms_f)
    if q.residual_tokens > 0:
        parts.append(q.residual.to(dtype=torch.float32))
    if not parts:
        return torch.empty(q.orig_shape, dtype=q.orig_dtype, device=q.residual.device)
    out = parts[0] if len(parts) == 1 else torch.cat(parts, dim=2)
    return out.to(dtype=q.orig_dtype)


def _kivi_tensor_bytes(
    seq_len: int,
    n_kv_heads: int,
    head_dim: int,
    bits: int,
    group_size: int,
    residual_window: int,
    granularity: Granularity,
) -> tuple[int, int, int, int, int]:
    """Return ``(quant_tokens, res_tokens, payload_bytes, meta_bytes, res_bytes)`` for K or V."""
    base_res = min(residual_window, seq_len)
    prefix_len = seq_len - base_res
    if granularity == "per_channel":
        n_seq_groups = prefix_len // group_size
        quant_tokens = n_seq_groups * group_size
        n_groups = n_seq_groups * n_kv_heads * head_dim
    else:
        quant_tokens = prefix_len
        n_dim_groups = (head_dim + group_size - 1) // group_size
        n_groups = quant_tokens * n_kv_heads * n_dim_groups
    res_tokens = seq_len - quant_tokens
    payload_bytes = (quant_tokens * n_kv_heads * head_dim * bits + 7) // 8
    meta_bytes = n_groups * 4  # FP16 scale (2 B) + FP16 zero-point (2 B)
    res_bytes = res_tokens * n_kv_heads * head_dim * 2
    return quant_tokens, res_tokens, payload_bytes, meta_bytes, res_bytes


def kv_memory_breakdown(
    scheme: SchemeName,
    seq_len: int,
    n_kv_heads: int = 8,
    head_dim: int = 128,
    n_layers: int = 1,
    bits: int = 2,
    group_size: int = 64,
    residual_window: int = 128,
    k_granularity: Granularity = "per_channel",
    v_granularity: Granularity = "per_token",
) -> MemoryBreakdown:
    """Compute exact bit-packed KV-cache memory accounting (K + V combined)."""
    if seq_len <= 0 or n_kv_heads <= 0 or head_dim <= 0 or n_layers <= 0:
        raise ValueError("seq_len, n_kv_heads, head_dim, and n_layers must be positive")

    fp16_bytes_per_layer = 2 * seq_len * n_kv_heads * head_dim * 2
    if scheme == "fp16":
        q_tok, r_tok = 0, seq_len
        payload_b = fp16_bytes_per_layer
        meta_b = 0
        res_b = 0
    elif scheme == "fp8":
        q_tok, r_tok = seq_len, 0
        payload_b = 2 * seq_len * n_kv_heads * head_dim
        # One FP32 scale for K and one FP32 scale for V per layer.
        meta_b = 2 * 4
        res_b = 0
    elif scheme == "kivi":
        if bits not in (2, 4):
            raise ValueError(f"KIVI bits must be 2 or 4, got {bits}")
        qk, rk, pk, mk, resk = _kivi_tensor_bytes(
            seq_len, n_kv_heads, head_dim, bits, group_size, residual_window, k_granularity
        )
        qv, rv, pv, mv, resv = _kivi_tensor_bytes(
            seq_len, n_kv_heads, head_dim, bits, group_size, residual_window, v_granularity
        )
        q_tok = min(qk, qv)
        r_tok = max(rk, rv)
        payload_b = pk + pv
        meta_b = mk + mv
        res_b = resk + resv
    elif scheme == "turboquant_mse":
        if bits not in (2, 3, 4):
            raise ValueError(f"TurboQuant-MSE bits must be in (2, 3, 4), got {bits}")
        r_tok = min(residual_window, seq_len)
        q_tok = seq_len - r_tok
        payload_b = 2 * ((q_tok * n_kv_heads * head_dim * bits + 7) // 8)
        # One FP16 L2 norm per (head, token) for K and for V.
        meta_b = 2 * q_tok * n_kv_heads * 2
        res_b = 2 * r_tok * n_kv_heads * head_dim * 2
    else:
        raise ValueError(f"Unsupported scheme: {scheme!r}")

    total_b = payload_b + meta_b + res_b
    bytes_per_tok_layer = total_b / float(seq_len)
    eff_bpe = (total_b * 8.0) / float(2 * seq_len * n_kv_heads * head_dim)
    comp = fp16_bytes_per_layer / float(total_b)

    return MemoryBreakdown(
        scheme=scheme,
        seq_len=seq_len,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        n_layers=n_layers,
        quant_tokens=q_tok,
        residual_tokens=r_tok,
        payload_bytes_per_layer=payload_b,
        metadata_bytes_per_layer=meta_b,
        residual_bytes_per_layer=res_b,
        total_bytes_per_layer=total_b,
        bytes_per_token_layer=bytes_per_tok_layer,
        effective_bpe=eff_bpe,
        compression_vs_fp16=comp,
        total_bytes_all_layers=total_b * n_layers,
    )


def generate_synthetic_kv_workload(
    batch_size: int = 1,
    n_kv_heads: int = 8,
    seq_len: int = 2048,
    n_queries: int = 32,
    head_dim: int = 128,
    k_outlier_channels: int = 6,
    k_outlier_bias: float = 10.0,
    k_outlier_std: float = 2.0,
    v_spike_frac: float = 0.03,
    v_spike_scale: float = 6.0,
    num_sinks: int = 4,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate synthetic ``(Q, K, V)`` tensors matching KIVI / KVQuant outlier structure.

    - Keys ``K`` exhibit persistent channel-wise outliers across all tokens
      (fixed channels per head shifted by ``+/- k_outlier_bias``).
    - Values ``V`` exhibit sparse token-wise spikes (including initial sink tokens)
      amplified by ``v_spike_scale`` across all channels of the spiked token.
    - Queries ``Q`` mix Gaussian noise with key directions so attention softmax is
      peaked over both early/mid prefix tokens and the recent window.
    """
    gen = torch.Generator().manual_seed(seed)
    k = torch.randn((batch_size, n_kv_heads, seq_len, head_dim), generator=gen, dtype=torch.float32)
    v = torch.randn((batch_size, n_kv_heads, seq_len, head_dim), generator=gen, dtype=torch.float32)

    # Persistent channel-wise K outliers (consistent magnitude along sequence dim).
    for b in range(batch_size):
        for h in range(n_kv_heads):
            ch_idx = torch.randperm(head_dim, generator=gen)[:k_outlier_channels]
            signs = (torch.randint(0, 2, (k_outlier_channels,), generator=gen) * 2 - 1).float()
            mag = k_outlier_bias * (0.7 + 0.6 * torch.rand(k_outlier_channels, generator=gen))
            k[b, h, :, ch_idx] = (
                k[b, h, :, ch_idx] * k_outlier_std + (signs * mag).unsqueeze(0)
            )

    # Sparse token-wise V spikes (plus attention-sink tokens).
    n_spikes = max(1, int(round(seq_len * v_spike_frac)))
    for b in range(batch_size):
        for h in range(n_kv_heads):
            spike_pos = torch.randperm(seq_len, generator=gen)[:n_spikes]
            if num_sinks > 0:
                sink_pos = torch.arange(min(num_sinks, seq_len))
                spike_pos = torch.unique(torch.cat((sink_pos, spike_pos)))
            tok_bias = (
                torch.randn((spike_pos.numel(), 1), generator=gen) * (0.3 * v_spike_scale)
            )
            v[b, h, spike_pos, :] = v[b, h, spike_pos, :] * v_spike_scale + tok_bias

    # Decode queries with mild alignment to scattered prefix keys and recent tokens.
    q = torch.randn((batch_size, n_kv_heads, n_queries, head_dim), generator=gen, dtype=torch.float32)
    # Normalize channel-outlier sensitivity so random Q doesn't trivially collapse onto sinks.
    target_positions = torch.randint(0, seq_len, (batch_size, n_kv_heads, n_queries), generator=gen)
    for b in range(batch_size):
        for h in range(n_kv_heads):
            for qi in range(n_queries):
                # 25% of queries target the recent tail (<= 128 tokens) to reflect local attention.
                if qi % 4 == 0 and seq_len > 128:
                    pos = int(seq_len - 1 - (qi * 11) % 128)
                else:
                    pos = int(target_positions[b, h, qi].item())
                k_dir = F.normalize(k[b, h, pos], dim=0)
                q[b, h, qi] = 0.7 * q[b, h, qi] + 3.5 * k_dir

    return q.to(dtype=torch.float16), k.to(dtype=torch.float16), v.to(dtype=torch.float16)


def _attention_ref(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    qf = q.to(dtype=torch.float32)
    kf = k.to(dtype=torch.float32)
    vf = v.to(dtype=torch.float32)
    scale = 1.0 / math.sqrt(float(qf.shape[-1]))
    logits = torch.matmul(qf, kf.transpose(-2, -1)) * scale
    probs = F.softmax(logits, dim=-1)
    out = torch.matmul(probs, vf)
    return logits, out


def evaluate_kv_scheme(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    label: str,
    scheme: SchemeName,
    bits: int = 2,
    group_size: int = 64,
    residual_window: int = 128,
    k_granularity: Granularity = "per_channel",
    v_granularity: Granularity = "per_token",
) -> EvalMetrics:
    """Evaluate attention output fidelity, logit error, SQNR, and memory for one KV scheme."""
    _, n_heads, seq_len, head_dim = _validate_4d(k, "k")
    logits_ref, out_ref = _attention_ref(q, k, v)

    if scheme == "fp16":
        k_hat, v_hat = k.to(dtype=torch.float16), v.to(dtype=torch.float16)
        k_gran_str, v_gran_str, eff_bits, eff_group, eff_res = "fp16", "fp16", 16, 0, 0
    elif scheme == "fp8":
        qk = quantize_fp8_kv(k, per_token=False)
        qv = quantize_fp8_kv(v, per_token=False)
        k_hat, v_hat = dequantize_fp8_kv(qk), dequantize_fp8_kv(qv)
        k_gran_str, v_gran_str, eff_bits, eff_group, eff_res = "per_tensor", "per_tensor", 8, 0, 0
    elif scheme == "kivi":
        qk = quantize_groupwise_asymmetric(
            k, bits=bits, group_size=group_size, granularity=k_granularity,
            residual_window=residual_window,
        )
        qv = quantize_groupwise_asymmetric(
            v, bits=bits, group_size=group_size, granularity=v_granularity,
            residual_window=residual_window,
        )
        k_hat = dequantize_groupwise_asymmetric(qk)
        v_hat = dequantize_groupwise_asymmetric(qv)
        k_gran_str, v_gran_str = k_granularity, v_granularity
        eff_bits, eff_group, eff_res = bits, group_size, residual_window
    elif scheme == "turboquant_mse":
        qk = quantize_turboquant_mse(k, bits=bits, residual_window=residual_window, sign_seed=12345)
        qv = quantize_turboquant_mse(v, bits=bits, residual_window=residual_window, sign_seed=67890)
        k_hat = dequantize_turboquant_mse(qk)
        v_hat = dequantize_turboquant_mse(qv)
        k_gran_str, v_gran_str = "rht_per_vec", "rht_per_vec"
        eff_bits, eff_group, eff_res = bits, head_dim, residual_window
    else:
        raise ValueError(f"Unsupported scheme: {scheme!r}")

    logits_hat, out_hat = _attention_ref(q, k_hat, v_hat)
    logit_diff = (logits_ref - logits_hat).abs()
    max_logit_err = float(logit_diff.max().item())
    mean_logit_mae = float(logit_diff.mean().item())
    cos = F.cosine_similarity(
        out_ref.reshape(-1, head_dim).float(),
        out_hat.reshape(-1, head_dim).float(),
        dim=-1,
    )
    attn_cos = float(cos.mean().item())

    mem = kv_memory_breakdown(
        scheme=scheme,
        seq_len=seq_len,
        n_kv_heads=n_heads,
        head_dim=head_dim,
        n_layers=1,
        bits=eff_bits,
        group_size=max(eff_group, 1),
        residual_window=eff_res,
        k_granularity=k_granularity,
        v_granularity=v_granularity,
    )

    return EvalMetrics(
        label=label,
        scheme=scheme,
        k_granularity=k_gran_str,
        v_granularity=v_gran_str,
        bits=eff_bits,
        group_size=eff_group,
        residual_window=eff_res,
        attn_cosine_sim=attn_cos,
        max_logit_error=max_logit_err,
        mean_logit_abs_error=mean_logit_mae,
        k_sqnr_db=_sqnr_db(k.float(), k_hat.float()),
        v_sqnr_db=_sqnr_db(v.float(), v_hat.float()),
        attn_sqnr_db=_sqnr_db(out_ref, out_hat),
        bytes_per_token_layer=mem.bytes_per_token_layer,
        effective_bpe=mem.effective_bpe,
        compression_vs_fp16=mem.compression_vs_fp16,
    )


def estimate_serving_economics(
    ctx_len: int,
    usable_kv_gib: float = 60.0,
    gpu_hourly_usd: float = DEFAULT_H200_USD_PER_HR,
    model_key: str = MODEL_REF_KEY,
    hw_key: str = HW_REF_KEY,
) -> list[dict[str, Any]]:
    """Analytical roofline simulation of max concurrency and $/1M output tokens.

    NOTE: Analytical simulation, NOT a physical GPU measurement.
    Defaults to Llama-3 70B (FP8 weights ~70.6 GB, ~60 GiB usable KV pool) on
    1x NVIDIA H200 SXM (141 GB HBM3e, 4.8 TB/s, 1979 TFLOPS FP8, 989 TFLOPS BF16).
    """
    model = MODEL_PRESETS[model_key]
    hw = HARDWARE_PRESETS[hw_key]
    weights_bytes = model.total_params_b * 1e9  # FP8 weights = 1 B/param
    usable_kv_bytes = usable_kv_gib * (1024**3)
    eff_bw_bytes_s = hw.hbm_bw_gbs * 1e9 * MEMORY_EFFICIENCY
    eff_fp8_flops = (hw.fp8_tflops or hw.bf16_tflops) * 1e12 * COMPUTE_EFFICIENCY
    eff_bf16_flops = hw.bf16_tflops * 1e12 * COMPUTE_EFFICIENCY
    n_q_heads = model.d_model // model.head_dim

    configs: list[tuple[str, SchemeName, int, int, int]] = [
        ("FP16", "fp16", 16, 0, 0),
        ("FP8 E4M3", "fp8", 8, 0, 0),
        ("KIVI-4 (g=64, R=128)", "kivi", 4, 64, 128),
        ("KIVI-2 (g=64, R=128)", "kivi", 2, 64, 128),
        ("TurboQuant-MSE 4b", "turboquant_mse", 4, model.head_dim, 0),
        ("TurboQuant-MSE 2b", "turboquant_mse", 2, model.head_dim, 0),
    ]

    rows: list[dict[str, Any]] = []
    for label, scheme, bits, g, r in configs:
        mem = kv_memory_breakdown(
            scheme=scheme,
            seq_len=ctx_len,
            n_kv_heads=model.n_kv_heads,
            head_dim=model.head_dim,
            n_layers=model.n_layers,
            bits=bits,
            group_size=max(g, 1),
            residual_window=r,
        )
        kv_bytes_seq = mem.total_bytes_all_layers
        kv_gib_seq = kv_bytes_seq / float(1024**3)
        b_max = int(usable_kv_bytes // kv_bytes_seq)
        if b_max < 1:
            rows.append(
                {
                    "label": label,
                    "ctx_len": ctx_len,
                    "kv_gib_seq": kv_gib_seq,
                    "max_batch": 0,
                    "decode_tok_s": 0.0,
                    "usd_per_1m_tok": float("inf"),
                    "regime": "oom",
                }
            )
            continue

        total_bytes_read = weights_bytes + b_max * kv_bytes_seq
        t_mem_s = total_bytes_read / eff_bw_bytes_s
        t_gemm_s = (2.0 * model.active_params_b * 1e9 * b_max) / eff_fp8_flops
        # Attention QK^T + PV FLOPs per decode step (BF16/FP16 compute).
        attn_flops = 4.0 * model.n_layers * n_q_heads * model.head_dim * ctx_len * b_max
        t_attn_s = attn_flops / eff_bf16_flops
        t_step_s = max(t_mem_s, t_gemm_s + t_attn_s)
        tok_s = b_max / t_step_s
        usd_per_1m = (gpu_hourly_usd / 3600.0) * (1_000_000.0 / tok_s)
        regime = "memory_bound" if t_mem_s >= (t_gemm_s + t_attn_s) else "compute_bound"
        rows.append(
            {
                "label": label,
                "ctx_len": ctx_len,
                "kv_gib_seq": kv_gib_seq,
                "max_batch": b_max,
                "decode_tok_s": tok_s,
                "usd_per_1m_tok": usd_per_1m,
                "regime": regime,
            }
        )
    return rows


def _fmt_sqnr(val: float) -> str:
    if math.isinf(val):
        return "inf"
    return f"{val:.2f}"


def run_benchmark() -> str:
    """Run CPU KV-cache quantization benchmarks and return markdown tables."""
    torch.set_num_threads(1)

    q, k, v = generate_synthetic_kv_workload(
        batch_size=1,
        n_kv_heads=8,
        seq_len=2048,
        n_queries=32,
        head_dim=128,
        seed=42,
    )

    main_specs: list[tuple[str, SchemeName, int, int, int, Granularity, Granularity]] = [
        ("FP16 (baseline)", "fp16", 16, 0, 0, "per_channel", "per_token"),
        ("FP8 E4M3 (per-tensor scale)", "fp8", 8, 0, 0, "per_channel", "per_token"),
        ("KIVI-4 (g=32, R=0)", "kivi", 4, 32, 0, "per_channel", "per_token"),
        ("KIVI-4 (g=32, R=128)", "kivi", 4, 32, 128, "per_channel", "per_token"),
        ("KIVI-4 (g=64, R=0)", "kivi", 4, 64, 0, "per_channel", "per_token"),
        ("KIVI-4 (g=64, R=128)", "kivi", 4, 64, 128, "per_channel", "per_token"),
        ("KIVI-2 (g=32, R=0)", "kivi", 2, 32, 0, "per_channel", "per_token"),
        ("KIVI-2 (g=32, R=128)", "kivi", 2, 32, 128, "per_channel", "per_token"),
        ("KIVI-2 (g=64, R=0)", "kivi", 2, 64, 0, "per_channel", "per_token"),
        ("KIVI-2 (g=64, R=128)", "kivi", 2, 64, 128, "per_channel", "per_token"),
        ("TurboQuant-MSE 4-bit (R=0)", "turboquant_mse", 4, 128, 0, "per_channel", "per_token"),
        ("TurboQuant-MSE 2-bit (R=0)", "turboquant_mse", 2, 128, 0, "per_channel", "per_token"),
    ]

    lines: list[str] = []
    lines.append("### 1. KV-Cache Quantization Quality & Memory (`seq=2048`, `H_kv=8`, `d=128`, `Q=32`, CPU 1-thread)")
    lines.append("")
    lines.append(
        "Synthetic workload: 6 persistent channel-wise K outlier channels/head (`bias=+/-10`, `std=2.0`) + "
        "3% sparse token-wise V spikes (`scale=6x`) + 4 sink tokens."
    )
    lines.append("")
    lines.append(
        "| Scheme | Eff. bpe | Bytes/tok/layer | Ratio vs FP16 | Attn Cos Sim | Max Logit Err | K SQNR (dB) | V SQNR (dB) | Attn SQNR (dB) |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for label, scheme, bits, g, r, kg, vg in main_specs:
        m = evaluate_kv_scheme(
            q, k, v, label=label, scheme=scheme, bits=bits, group_size=g,
            residual_window=r, k_granularity=kg, v_granularity=vg,
        )
        lines.append(
            f"| {m.label} | {m.effective_bpe:.3f} | {m.bytes_per_token_layer:.1f} | "
            f"{m.compression_vs_fp16:.2f}x | {m.attn_cosine_sim:.5f} | "
            f"{m.max_logit_error:.4f} | {_fmt_sqnr(m.k_sqnr_db)} | "
            f"{_fmt_sqnr(m.v_sqnr_db)} | {_fmt_sqnr(m.attn_sqnr_db)} |"
        )

    lines.append("")
    lines.append("### 2. Granularity Ablation: Per-Channel vs. Per-Token (`g=64`, `R=0`)")
    lines.append("")
    lines.append(
        "| Bits | K Granularity | V Granularity | Attn Cos Sim | Max Logit Err | K SQNR (dB) | V SQNR (dB) | Attn SQNR (dB) |"
    )
    lines.append("|---:|---|---|---:|---:|---:|---:|---:|")
    for bits in (4, 2):
        for kg, vg in (
            ("per_channel", "per_token"),
            ("per_token", "per_token"),
            ("per_channel", "per_channel"),
            ("per_token", "per_channel"),
        ):
            m = evaluate_kv_scheme(
                q, k, v, label=f"{bits}b_{kg}_{vg}", scheme="kivi",
                bits=bits, group_size=64, residual_window=0,
                k_granularity=kg, v_granularity=vg,
            )
            lines.append(
                f"| {bits} | `{kg}` | `{vg}` | {m.attn_cosine_sim:.5f} | "
                f"{m.max_logit_error:.4f} | {_fmt_sqnr(m.k_sqnr_db)} | "
                f"{_fmt_sqnr(m.v_sqnr_db)} | {_fmt_sqnr(m.attn_sqnr_db)} |"
            )

    lines.append("")
    lines.append("### 3. Exact Memory Amortization (`Llama-3 70B`: `80` layers, `H_kv=8`, `d=128`)")
    lines.append("")
    lines.append(
        "Includes packed codes, FP16 scale/zero-point (or FP32 scale for FP8 / FP16 L2 norm for TurboQuant-MSE), "
        "and FP16 residual window amortization."
    )
    lines.append("")
    lines.append(
        "| Scheme | 4K B/tok/L | 4K bpe | 4K GiB/seq | 32K B/tok/L | 32K bpe | 32K GiB/seq | 128K B/tok/L | 128K bpe | 128K GiB/seq |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    mem_specs: list[tuple[str, SchemeName, int, int, int]] = [
        ("FP16", "fp16", 16, 0, 0),
        ("FP8 E4M3", "fp8", 8, 0, 0),
        ("KIVI-4 (g=32, R=128)", "kivi", 4, 32, 128),
        ("KIVI-4 (g=64, R=128)", "kivi", 4, 64, 128),
        ("KIVI-2 (g=32, R=128)", "kivi", 2, 32, 128),
        ("KIVI-2 (g=64, R=128)", "kivi", 2, 64, 128),
        ("TurboQuant-MSE 4-bit", "turboquant_mse", 4, 128, 0),
        ("TurboQuant-MSE 2-bit", "turboquant_mse", 2, 128, 0),
    ]
    for label, scheme, bits, g, r in mem_specs:
        cells = [label]
        for ctx in (4096, 32768, 131072):
            mb = kv_memory_breakdown(
                scheme=scheme, seq_len=ctx, n_kv_heads=8, head_dim=128,
                n_layers=80, bits=bits, group_size=max(g, 1), residual_window=r,
            )
            gib_seq = mb.total_bytes_all_layers / float(1024**3)
            cells.extend([f"{mb.bytes_per_token_layer:.1f}", f"{mb.effective_bpe:.3f}", f"{gib_seq:.2f}"])
        lines.append("| " + " | ".join(cells) + " |")

    lines.append("")
    lines.append(
        "### 4. Serving Cost Implications — Analytical Simulation, NOT Hardware Measurement"
    )
    lines.append("")
    lines.append(
        f"Model: `Llama-3 70B` (FP8 weights = `70.6 GB`, `60.0 GiB` usable KV budget) on "
        f"`1x H200 SXM` (`141 GB`, `4.8 TB/s`, eff. BW `0.80`, eff. compute `0.60`, "
        f"illustrative RunPod on-demand list price `${DEFAULT_H200_USD_PER_HR:.2f}/GPU-hr`, Dec 2026)."
    )
    lines.append("")
    lines.append(
        "| Context | Scheme | KV GiB/seq | Max Batch | Decode tok/s | $/1M Out Tokens | Regime |"
    )
    lines.append("|---:|---|---:|---:|---:|---:|---|")
    for ctx in (32768, 131072):
        for row in estimate_serving_economics(ctx_len=ctx):
            lines.append(
                f"| {ctx // 1024}K | {row['label']} | {row['kv_gib_seq']:.2f} | "
                f"{row['max_batch']} | {row['decode_tok_s']:.1f} | "
                f"${row['usd_per_1m_tok']:.2f} | `{row['regime']}` |"
            )

    return "\n".join(lines)


if __name__ == "__main__":
    print(run_benchmark())
