"""QJL 1-bit sign-sketch residual correction for low-bit KV caches.

Implements:
- Standalone 1-bit Quantized Johnson-Lindenstrauss (QJL) inner-product
  estimator (``arXiv:2406.03482v2``): given i.i.d. Gaussian projection
  ``S ~ N(0, 1)`` of shape ``(m, d)``, stores packed 1-bit signs ``sign(S r)``
  and FP16 L2 norm ``||r||_2``, estimating
  ``<q, r> ~= (sqrt(pi / 2) / m) * ||r||_2 * <S q, sign(S r)>``.
- Two-stage TurboQuant-prod style key quantization (``arXiv:2504.19874v1``):
  Stage 1 applies ``TurboQuant-MSE`` (2/3/4-bit RHT + Beta Lloyd-Max, reused
  from ``inference_frontier.kv_lowbit``), and Stage 2 applies the 1-bit QJL
  sign-sketch estimator to the exact residual ``r = k - k_mse_hat`` to remove
  MSE shrinkage bias on inner products / attention logits.
- Empirical unbiasedness & variance verification against closed-form theory,
  synthetic KV attention comparisons against FP16, ``KIVI-2/4``, and
  ``TurboQuant-MSE``, and exact bit-packed memory amortization / serving cost
  projections (analytical simulation, not hardware measurement).
"""

from __future__ import annotations

from dataclasses import dataclass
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
from inference_frontier.kv_lowbit import (
    DEFAULT_H200_USD_PER_HR,
    HW_REF_KEY,
    MODEL_REF_KEY,
    RotatedKVTensor,
    _attention_ref,
    _kivi_tensor_bytes,
    _sqnr_db,
    _validate_4d,
    dequantize_groupwise_asymmetric,
    dequantize_turboquant_mse,
    generate_synthetic_kv_workload,
    kv_memory_breakdown,
    quantize_groupwise_asymmetric,
    quantize_turboquant_mse,
)

QJLSchemeName = Literal[
    "fp16",
    "kivi",
    "turboquant_mse",
    "qjl_standalone",
    "turboquant_prod",
]

SQRT_PI_OVER_2: float = math.sqrt(math.pi / 2.0)
DEFAULT_PROJ_SEED: int = 202601
DEFAULT_K_SIGN_SEED: int = 12345
DEFAULT_V_SIGN_SEED: int = 67890


@dataclass
class QJLSketchTensor:
    """Simulated 1-bit packed QJL sign sketch of a 4D KV or residual tensor.

    The projection matrix ``S ~ N(0, 1)`` of shape ``(sketch_dim, head_dim)`` is
    fixed/shared per layer (reproducible from ``proj_seed``) and therefore is
    not counted in per-token dynamic KV bytes.
    """

    sign_bits: torch.Tensor  # uint8 in {0, 1}; 1 -> +1, 0 -> -1, shape (B, H, T_q, m)
    norms: torch.Tensor  # float16 L2 norm per (b, h, t) vector, shape (B, H, T_q)
    residual: torch.Tensor  # float16 unquantized trailing tokens (B, H, T_res, D)
    sketch_dim: int
    proj_seed: int
    residual_window: int
    orig_shape: tuple[int, int, int, int]
    quant_tokens: int
    residual_tokens: int
    orig_dtype: torch.dtype

    def packed_bytes(self, include_residual: bool = True) -> int:
        """Exact bit-packed storage bytes (1-bit signs + FP16 norm + optional FP16 window)."""
        bsz, n_heads, _, head_dim = self.orig_shape
        sign_bits_total = bsz * self.quant_tokens * n_heads * self.sketch_dim
        sign_bytes = (sign_bits_total + 7) // 8
        norm_bytes = bsz * self.quant_tokens * n_heads * 2
        res_bytes = (
            bsz * self.residual_tokens * n_heads * head_dim * 2
            if include_residual
            else 0
        )
        return sign_bytes + norm_bytes + res_bytes

    @property
    def effective_bits_per_element(self) -> float:
        bsz, n_heads, seq_len, head_dim = self.orig_shape
        total_elems = bsz * n_heads * seq_len * head_dim
        if total_elems == 0:
            return 0.0
        return (self.packed_bytes() * 8.0) / total_elems


@dataclass
class TurboQuantProdKeyTensor:
    """Two-stage TurboQuant-prod key cache: TurboQuant-MSE + 1-bit QJL residual."""

    mse: RotatedKVTensor
    qjl: QJLSketchTensor

    def packed_bytes(self, include_residual: bool = True) -> int:
        """Exact bit-packed bytes combining MSE stage, QJL residual, and FP16 window once."""
        return self.mse.packed_bytes(include_residual=include_residual) + (
            self.qjl.packed_bytes(include_residual=False)
        )

    @property
    def effective_bits_per_element(self) -> float:
        bsz, n_heads, seq_len, head_dim = self.mse.orig_shape
        total_elems = bsz * n_heads * seq_len * head_dim
        if total_elems == 0:
            return 0.0
        return (self.packed_bytes() * 8.0) / total_elems


@dataclass(frozen=True)
class QJLMemoryBreakdown:
    """Exact bit-packed KV memory accounting for one layer (K + V combined)."""

    scheme: str
    seq_len: int
    n_kv_heads: int
    head_dim: int
    n_layers: int
    quant_tokens: int
    residual_tokens: int
    k_bytes_per_layer: int
    v_bytes_per_layer: int
    residual_bytes_per_layer: int
    static_proj_bytes_per_layer: int
    total_bytes_per_layer: int
    k_bpe: float
    v_bpe: float
    bytes_per_token_layer: float
    effective_bpe: float
    compression_vs_fp16: float
    total_bytes_all_layers: int


@dataclass(frozen=True)
class InnerProductStats:
    """Empirical inner-product bias, variance, and error statistics across trials."""

    label: str
    mean_bias: float
    mean_abs_pair_bias: float
    max_abs_pair_bias: float
    mean_rel_bias: float
    rmse: float
    empirical_var: float
    theoretical_var: float | None
    var_ratio: float | None
    max_abs_error: float
    mean_pair_se: float


@dataclass(frozen=True)
class AttentionEvalMetrics:
    """Attention-level fidelity, logit bias/error, and exact KV memory metrics."""

    label: str
    k_scheme: str
    v_scheme: str
    k_bpe: float
    v_bpe: float
    eff_bpe: float
    bytes_per_token_layer: float
    compression_vs_fp16: float
    logit_bias: float
    top_logit_bias: float
    logit_rmse: float
    max_logit_error: float
    mean_logit_abs_error: float
    attn_cosine_sim: float
    attn_sqnr_db: float
    v_sqnr_db: float


def make_gaussian_projection(
    sketch_dim: int,
    head_dim: int,
    seed: int = DEFAULT_PROJ_SEED,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Sample deterministic i.i.d. standard Gaussian projection ``S`` of shape ``(m, d)``."""
    if sketch_dim <= 0 or head_dim <= 0:
        raise ValueError(
            f"sketch_dim and head_dim must be positive, got sketch_dim={sketch_dim}, head_dim={head_dim}"
        )
    gen = torch.Generator(device="cpu").manual_seed(seed)
    proj = torch.randn((sketch_dim, head_dim), generator=gen, dtype=torch.float32)
    return proj.to(device=device, dtype=dtype)


def _resolve_projection(
    sketch_dim: int | None,
    head_dim: int,
    proj_seed: int,
    proj: torch.Tensor | None,
    device: torch.device,
) -> tuple[torch.Tensor, int]:
    if proj is not None:
        if proj.ndim != 2 or proj.shape[1] != head_dim:
            raise ValueError(
                f"proj must have shape (sketch_dim, {head_dim}), got {tuple(proj.shape)}"
            )
        m = int(proj.shape[0])
        if m <= 0:
            raise ValueError(f"proj sketch_dim must be positive, got {m}")
        if sketch_dim is not None and sketch_dim != m:
            raise ValueError(f"sketch_dim={sketch_dim} does not match proj.shape[0]={m}")
        return proj.to(device=device, dtype=torch.float32), m

    m = head_dim if sketch_dim is None else sketch_dim
    if m <= 0:
        raise ValueError(f"sketch_dim must be positive, got {m}")
    return (
        make_gaussian_projection(m, head_dim, seed=proj_seed, device=device, dtype=torch.float32),
        m,
    )


def qjl_encode(
    x: torch.Tensor,
    sketch_dim: int | None = None,
    residual_window: int = 0,
    proj_seed: int = DEFAULT_PROJ_SEED,
    proj: torch.Tensor | None = None,
) -> QJLSketchTensor:
    """Encode a 4D KV/residual tensor into a 1-bit QJL sign sketch + FP16 L2 norms."""
    bsz, n_heads, seq_len, head_dim = _validate_4d(x, "x")
    if residual_window < 0:
        raise ValueError(f"residual_window must be >= 0, got {residual_window}")
    proj_f, m = _resolve_projection(sketch_dim, head_dim, proj_seed, proj, x.device)

    orig_shape = (bsz, n_heads, seq_len, head_dim)
    orig_dtype = x.dtype
    xf = x.to(dtype=torch.float32)

    residual_tokens = min(residual_window, seq_len)
    quant_tokens = seq_len - residual_tokens
    residual = xf[:, :, quant_tokens:, :].to(dtype=torch.float16)

    if quant_tokens == 0 or head_dim == 0 or n_heads == 0 or bsz == 0:
        return QJLSketchTensor(
            sign_bits=torch.empty((bsz, n_heads, 0, m), dtype=torch.uint8, device=x.device),
            norms=torch.empty((bsz, n_heads, 0), dtype=torch.float16, device=x.device),
            residual=residual,
            sketch_dim=m,
            proj_seed=proj_seed,
            residual_window=residual_window,
            orig_shape=orig_shape,
            quant_tokens=0,
            residual_tokens=residual_tokens,
            orig_dtype=orig_dtype,
        )

    prefix = xf[:, :, :quant_tokens, :]
    norms_f = torch.linalg.vector_norm(prefix, dim=-1)
    norms = norms_f.to(dtype=torch.float16)
    sr = torch.matmul(prefix, proj_f.transpose(0, 1))
    # Map >= 0 to bit 1 (+1) and < 0 to bit 0 (-1); zero vectors have norm 0 so contribution vanishes.
    sign_bits = (sr >= 0.0).to(dtype=torch.uint8)

    return QJLSketchTensor(
        sign_bits=sign_bits,
        norms=norms,
        residual=residual,
        sketch_dim=m,
        proj_seed=proj_seed,
        residual_window=residual_window,
        orig_shape=orig_shape,
        quant_tokens=quant_tokens,
        residual_tokens=residual_tokens,
        orig_dtype=orig_dtype,
    )


def qjl_estimate_inner_products(
    q: torch.Tensor,
    sketch: QJLSketchTensor,
    proj: torch.Tensor | None = None,
) -> torch.Tensor:
    """Estimate ``<q, x>`` using ``(sqrt(pi/2)/m) * ||x||_2 * <S q, sign(S x)>``."""
    q_bsz, q_heads, n_queries, q_dim = _validate_4d(q, "q")
    s_bsz, s_heads, _, s_dim = sketch.orig_shape
    if (q_bsz, q_heads, q_dim) != (s_bsz, s_heads, s_dim):
        raise ValueError(
            f"q shape {(q_bsz, q_heads, n_queries, q_dim)} incompatible with sketch orig_shape {sketch.orig_shape}"
        )

    qf = q.to(dtype=torch.float32)
    parts: list[torch.Tensor] = []

    if sketch.quant_tokens > 0:
        proj_f, m = _resolve_projection(
            sketch.sketch_dim, s_dim, sketch.proj_seed, proj, qf.device
        )
        sq = torch.matmul(qf, proj_f.transpose(0, 1))
        signs = sketch.sign_bits.to(device=qf.device, dtype=torch.float32) * 2.0 - 1.0
        dots = torch.matmul(sq, signs.transpose(-2, -1))
        norms = sketch.norms.to(device=qf.device, dtype=torch.float32).unsqueeze(-2)
        scale = SQRT_PI_OVER_2 / float(m)
        parts.append(scale * norms * dots)

    if sketch.residual_tokens > 0:
        res_f = sketch.residual.to(device=qf.device, dtype=torch.float32)
        parts.append(torch.matmul(qf, res_f.transpose(-2, -1)))

    if not parts:
        return torch.empty(
            (q_bsz, q_heads, n_queries, 0), dtype=torch.float32, device=qf.device
        )
    return parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)


def qjl_theoretical_variance(
    q: torch.Tensor,
    r: torch.Tensor,
    sketch_dim: int,
) -> torch.Tensor:
    """Exact theoretical variance of the i.i.d. Gaussian QJL inner-product estimator.

    For ``S_{ij} ~ N(0, 1)`` with ``m`` rows:
    ``Var[<q, r>_hat] = (1 / m) * ((pi / 2) * ||q||^2 * ||r||^2 - <q, r>^2)``.
    """
    _validate_4d(q, "q")
    _validate_4d(r, "r")
    if sketch_dim <= 0:
        raise ValueError(f"sketch_dim must be positive, got {sketch_dim}")
    qf = q.to(dtype=torch.float64)
    rf = r.to(dtype=torch.float64)
    q_norm_sq = (qf * qf).sum(dim=-1, keepdim=True)
    r_norm_sq = (rf * rf).sum(dim=-1).unsqueeze(-2)
    exact_ip = torch.matmul(qf, rf.transpose(-2, -1))
    var = ((math.pi / 2.0) * q_norm_sq * r_norm_sq - exact_ip * exact_ip) / float(sketch_dim)
    return var.clamp(min=0.0)


def quantize_turboquant_prod_keys(
    k: torch.Tensor,
    mse_bits: int = 2,
    sketch_dim: int | None = None,
    residual_window: int = 0,
    sign_seed: int = DEFAULT_K_SIGN_SEED,
    proj_seed: int = DEFAULT_PROJ_SEED,
    proj: torch.Tensor | None = None,
) -> TurboQuantProdKeyTensor:
    """Quantize keys with Stage-1 TurboQuant-MSE + Stage-2 1-bit QJL residual sketch."""
    mse = quantize_turboquant_mse(
        k, bits=mse_bits, residual_window=residual_window, sign_seed=sign_seed
    )
    k_mse_hat = dequantize_turboquant_mse(mse).to(dtype=torch.float32)
    kf = k.to(dtype=torch.float32)
    prefix_res = kf[:, :, : mse.quant_tokens, :] - k_mse_hat[:, :, : mse.quant_tokens, :]
    qjl = qjl_encode(
        prefix_res,
        sketch_dim=sketch_dim,
        residual_window=0,
        proj_seed=proj_seed,
        proj=proj,
    )
    return TurboQuantProdKeyTensor(mse=mse, qjl=qjl)


def estimate_turboquant_prod_inner_products(
    q: torch.Tensor,
    qk: TurboQuantProdKeyTensor,
    proj: torch.Tensor | None = None,
) -> torch.Tensor:
    """Estimate ``<q, k>`` as ``<q, k_mse_hat> + QJL(<q, r>)`` (FP16 exact on residual tail)."""
    k_mse_hat = dequantize_turboquant_mse(qk.mse).to(dtype=torch.float32)
    dots = torch.matmul(q.to(dtype=torch.float32), k_mse_hat.transpose(-2, -1))
    if qk.qjl.quant_tokens > 0:
        corr = qjl_estimate_inner_products(q, qk.qjl, proj=proj)
        dots = dots.clone()
        dots[:, :, :, : qk.qjl.quant_tokens] = dots[:, :, :, : qk.qjl.quant_tokens] + corr
    return dots


def attention_from_inner_products(
    q: torch.Tensor,
    inner_products: torch.Tensor,
    v_hat: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute scaled softmax logits and attention output from precomputed ``Q K^T``."""
    scale = 1.0 / math.sqrt(float(q.shape[-1]))
    logits = inner_products.to(dtype=torch.float32) * scale
    probs = F.softmax(logits, dim=-1)
    out = torch.matmul(probs, v_hat.to(dtype=torch.float32))
    return logits, out


def _single_tensor_qjl_bytes(
    seq_len: int,
    n_kv_heads: int,
    head_dim: int,
    sketch_dim: int,
    residual_window: int,
    include_residual: bool,
) -> tuple[int, int, int, int]:
    """Return ``(quant_tokens, res_tokens, qjl_bytes_no_res, res_bytes)`` for one tensor."""
    r_tok = min(residual_window, seq_len)
    q_tok = seq_len - r_tok
    sign_bytes = (q_tok * n_kv_heads * sketch_dim + 7) // 8
    norm_bytes = q_tok * n_kv_heads * 2
    res_bytes = r_tok * n_kv_heads * head_dim * 2 if include_residual else 0
    return q_tok, r_tok, sign_bytes + norm_bytes, res_bytes


def _single_tensor_tq_mse_bytes(
    seq_len: int,
    n_kv_heads: int,
    head_dim: int,
    bits: int,
    residual_window: int,
) -> tuple[int, int, int, int]:
    """Return ``(quant_tokens, res_tokens, mse_bytes_no_res, res_bytes)`` for one tensor."""
    r_tok = min(residual_window, seq_len)
    q_tok = seq_len - r_tok
    code_bytes = (q_tok * n_kv_heads * head_dim * bits + 7) // 8
    norm_bytes = q_tok * n_kv_heads * 2
    res_bytes = r_tok * n_kv_heads * head_dim * 2
    return q_tok, r_tok, code_bytes + norm_bytes, res_bytes


def qjl_kv_memory_breakdown(
    scheme: QJLSchemeName,
    seq_len: int,
    n_kv_heads: int = 8,
    head_dim: int = 128,
    n_layers: int = 1,
    k_bits: int = 2,
    v_bits: int = 2,
    sketch_dim: int | None = None,
    group_size: int = 64,
    residual_window: int = 0,
) -> QJLMemoryBreakdown:
    """Exact analytical bit-packed KV memory accounting (K + V combined)."""
    if seq_len <= 0 or n_kv_heads <= 0 or head_dim <= 0 or n_layers <= 0:
        raise ValueError("seq_len, n_kv_heads, head_dim, and n_layers must be positive")
    if residual_window < 0:
        raise ValueError(f"residual_window must be >= 0, got {residual_window}")
    m = head_dim if sketch_dim is None else sketch_dim
    if m <= 0:
        raise ValueError(f"sketch_dim must be positive, got {m}")

    half_fp16 = seq_len * n_kv_heads * head_dim * 2
    fp16_total = 2 * half_fp16
    static_proj_bytes = 0

    if scheme == "fp16":
        q_tok, r_tok = 0, seq_len
        k_no_res, v_no_res = 0, 0
        res_k, res_v = half_fp16, half_fp16
    elif scheme == "kivi":
        if k_bits != v_bits:
            raise ValueError("kivi memory breakdown expects k_bits == v_bits")
        mb = kv_memory_breakdown(
            scheme="kivi",
            seq_len=seq_len,
            n_kv_heads=n_kv_heads,
            head_dim=head_dim,
            n_layers=n_layers,
            bits=k_bits,
            group_size=group_size,
            residual_window=residual_window,
        )
        qk, rk, pk, mk, resk = _kivi_tensor_bytes(
            seq_len, n_kv_heads, head_dim, k_bits, group_size, residual_window, "per_channel"
        )
        qv, rv, pv, mv, resv = _kivi_tensor_bytes(
            seq_len, n_kv_heads, head_dim, v_bits, group_size, residual_window, "per_token"
        )
        q_tok, r_tok = min(qk, qv), max(rk, rv)
        k_total_b, v_total_b = pk + mk + resk, pv + mv + resv
        total_b = mb.total_bytes_per_layer
        return QJLMemoryBreakdown(
            scheme=scheme,
            seq_len=seq_len,
            n_kv_heads=n_kv_heads,
            head_dim=head_dim,
            n_layers=n_layers,
            quant_tokens=q_tok,
            residual_tokens=r_tok,
            k_bytes_per_layer=k_total_b,
            v_bytes_per_layer=v_total_b,
            residual_bytes_per_layer=resk + resv,
            static_proj_bytes_per_layer=0,
            total_bytes_per_layer=total_b,
            k_bpe=(k_total_b * 8.0) / float(seq_len * n_kv_heads * head_dim),
            v_bpe=(v_total_b * 8.0) / float(seq_len * n_kv_heads * head_dim),
            bytes_per_token_layer=total_b / float(seq_len),
            effective_bpe=(total_b * 8.0) / float(2 * seq_len * n_kv_heads * head_dim),
            compression_vs_fp16=fp16_total / float(total_b),
            total_bytes_all_layers=total_b * n_layers,
        )
    elif scheme == "turboquant_mse":
        if k_bits not in (2, 3, 4) or v_bits not in (2, 3, 4):
            raise ValueError(f"TurboQuant-MSE bits must be in (2, 3, 4), got k={k_bits}, v={v_bits}")
        q_tok, r_tok, k_no_res, res_k = _single_tensor_tq_mse_bytes(
            seq_len, n_kv_heads, head_dim, k_bits, residual_window
        )
        _, _, v_no_res, res_v = _single_tensor_tq_mse_bytes(
            seq_len, n_kv_heads, head_dim, v_bits, residual_window
        )
    elif scheme == "qjl_standalone":
        if v_bits not in (2, 3, 4):
            raise ValueError(f"v_bits must be in (2, 3, 4), got {v_bits}")
        q_tok, r_tok, k_no_res, res_k = _single_tensor_qjl_bytes(
            seq_len, n_kv_heads, head_dim, m, residual_window, include_residual=True
        )
        _, _, v_no_res, res_v = _single_tensor_tq_mse_bytes(
            seq_len, n_kv_heads, head_dim, v_bits, residual_window
        )
        static_proj_bytes = m * head_dim * 2  # FP16 S matrix shared across heads & tokens
    elif scheme == "turboquant_prod":
        if k_bits not in (2, 3, 4) or v_bits not in (2, 3, 4):
            raise ValueError(f"bits must be in (2, 3, 4), got k_mse={k_bits}, v={v_bits}")
        q_tok, r_tok, k_mse_no_res, res_k = _single_tensor_tq_mse_bytes(
            seq_len, n_kv_heads, head_dim, k_bits, residual_window
        )
        _, _, k_qjl_no_res, _ = _single_tensor_qjl_bytes(
            seq_len, n_kv_heads, head_dim, m, residual_window, include_residual=False
        )
        _, _, v_no_res, res_v = _single_tensor_tq_mse_bytes(
            seq_len, n_kv_heads, head_dim, v_bits, residual_window
        )
        k_no_res = k_mse_no_res + k_qjl_no_res
        static_proj_bytes = m * head_dim * 2  # FP16 S matrix shared across heads & tokens
    else:
        raise ValueError(f"Unsupported scheme: {scheme!r}")

    res_b = res_k + res_v
    k_total = k_no_res + res_k
    v_total = v_no_res + res_v
    total_b = k_total + v_total
    elem_per_tensor = float(seq_len * n_kv_heads * head_dim)
    return QJLMemoryBreakdown(
        scheme=scheme,
        seq_len=seq_len,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        n_layers=n_layers,
        quant_tokens=q_tok,
        residual_tokens=r_tok,
        k_bytes_per_layer=k_total,
        v_bytes_per_layer=v_total,
        residual_bytes_per_layer=res_b,
        static_proj_bytes_per_layer=static_proj_bytes,
        total_bytes_per_layer=total_b,
        k_bpe=(k_total * 8.0) / elem_per_tensor,
        v_bpe=(v_total * 8.0) / elem_per_tensor,
        bytes_per_token_layer=total_b / float(seq_len),
        effective_bpe=(total_b * 8.0) / float(2.0 * elem_per_tensor),
        compression_vs_fp16=fp16_total / float(total_b),
        total_bytes_all_layers=total_b * n_layers,
    )


def _summarize_trial_errors(
    label: str,
    est_trials: torch.Tensor,
    exact_ip: torch.Tensor,
    theo_var_tensor: torch.Tensor | None = None,
) -> InnerProductStats:
    """Aggregate inner-product estimation statistics over ``(num_trials, B, H, Q, T)``."""
    exact_f64 = exact_ip.to(dtype=torch.float64)
    errs = est_trials.to(dtype=torch.float64) - exact_f64
    pair_mean_bias = errs.mean(dim=0)
    pair_var = errs.var(dim=0, unbiased=False)
    num_trials = float(errs.shape[0])

    mean_bias = float(pair_mean_bias.mean().item())
    mean_abs_pair_bias = float(pair_mean_bias.abs().mean().item())
    max_abs_pair_bias = float(pair_mean_bias.abs().max().item())
    ref_abs_mean = float(exact_f64.abs().mean().item())
    mean_rel_bias = mean_bias / ref_abs_mean if ref_abs_mean > 0.0 else 0.0
    rmse = float(torch.sqrt((errs * errs).mean()).item())
    emp_var = float(pair_var.mean().item())
    max_abs_err = float(errs.abs().max().item())
    mean_pair_se = float(torch.sqrt(pair_var.mean() / num_trials).item())

    theo_var: float | None = None
    var_ratio: float | None = None
    if theo_var_tensor is not None:
        theo_var = float(theo_var_tensor.to(dtype=torch.float64).mean().item())
        var_ratio = emp_var / theo_var if theo_var > 0.0 else None

    return InnerProductStats(
        label=label,
        mean_bias=mean_bias,
        mean_abs_pair_bias=mean_abs_pair_bias,
        max_abs_pair_bias=max_abs_pair_bias,
        mean_rel_bias=mean_rel_bias,
        rmse=rmse,
        empirical_var=emp_var,
        theoretical_var=theo_var,
        var_ratio=var_ratio,
        max_abs_error=max_abs_err,
        mean_pair_se=mean_pair_se,
    )


def measure_unbiasedness_experiment(
    num_trials: int = 128,
    head_dim: int = 128,
    sketch_dim: int | None = None,
    n_pairs: int = 128,
    seed: int = 77,
    mode: Literal["aligned", "synthetic"] = "aligned",
) -> list[InnerProductStats]:
    """Empirically verify inner-product unbiasedness and variance over random ``S`` seeds."""
    if num_trials < 2:
        raise ValueError(f"num_trials must be >= 2, got {num_trials}")
    m = head_dim if sketch_dim is None else sketch_dim

    gen = torch.Generator().manual_seed(seed)
    if mode == "aligned":
        # Positively aligned pairs (cos ~= 0.8) prevent +/- sign cancellation so MSE shrinkage bias stands out.
        k = torch.randn((1, 1, n_pairs, head_dim), generator=gen, dtype=torch.float32)
        k_unit = F.normalize(k, dim=-1)
        noise = torch.randn((1, 1, n_pairs, head_dim), generator=gen, dtype=torch.float32)
        noise = noise - (noise * k_unit).sum(dim=-1, keepdim=True) * k_unit
        noise_unit = F.normalize(noise, dim=-1)
        q_dir = 0.8 * k_unit + 0.6 * noise_unit
        q_scales = 6.0 + 4.0 * torch.rand((1, 1, n_pairs, 1), generator=gen)
        q = q_dir * q_scales
        exact_ip = (q * k).sum(dim=-1)  # (1, 1, n_pairs)
    elif mode == "synthetic":
        q_s, k_s, _ = generate_synthetic_kv_workload(
            batch_size=1, n_kv_heads=2, seq_len=64, n_queries=8, head_dim=head_dim, seed=seed
        )
        q = q_s.to(dtype=torch.float32)
        k = k_s.to(dtype=torch.float32)
        exact_ip = torch.matmul(q, k.transpose(-2, -1))
    else:
        raise ValueError(f"Unsupported mode: {mode!r}")

    def _compute_dots(
        q_t: torch.Tensor, k_t: torch.Tensor, mode_str: str
    ) -> torch.Tensor:
        if mode_str == "aligned":
            return (q_t * k_t).sum(dim=-1)
        return torch.matmul(q_t, k_t.transpose(-2, -1))

    def _qjl_dots_single_trial(
        q_t: torch.Tensor, sketch: QJLSketchTensor, proj_mat: torch.Tensor
    ) -> torch.Tensor:
        if mode == "aligned":
            sq = torch.matmul(q_t, proj_mat.transpose(0, 1))
            signs = sketch.sign_bits.to(dtype=torch.float32) * 2.0 - 1.0
            norms = sketch.norms.to(dtype=torch.float32)
            return (SQRT_PI_OVER_2 / float(sketch.sketch_dim)) * norms * (sq * signs).sum(dim=-1)
        return qjl_estimate_inner_products(q_t, sketch, proj=proj_mat)

    def _theo_var_tensor(q_t: torch.Tensor, r_t: torch.Tensor) -> torch.Tensor:
        if mode == "aligned":
            qf = q_t.to(dtype=torch.float64)
            rf = r_t.to(dtype=torch.float64)
            qn2 = (qf * qf).sum(dim=-1)
            rn2 = (rf * rf).sum(dim=-1)
            ip = (qf * rf).sum(dim=-1)
            return (((math.pi / 2.0) * qn2 * rn2 - ip * ip) / float(m)).clamp(min=0.0)
        return qjl_theoretical_variance(q_t, r_t, sketch_dim=m)

    results: list[InnerProductStats] = []

    # Standalone QJL-1b across random projection matrices S.
    qjl_est = []
    for t in range(num_trials):
        proj_t = make_gaussian_projection(m, head_dim, seed=DEFAULT_PROJ_SEED + t)
        sk = qjl_encode(k, sketch_dim=m, residual_window=0, proj_seed=DEFAULT_PROJ_SEED + t, proj=proj_t)
        qjl_est.append(_qjl_dots_single_trial(q, sk, proj_t))
    results.append(
        _summarize_trial_errors(
            f"QJL-1b standalone (m={m})",
            torch.stack(qjl_est, dim=0),
            exact_ip,
            theo_var_tensor=_theo_var_tensor(q, k),
        )
    )

    # TurboQuant-MSE (2/3/4b) vs TurboQuant-MSE + QJL-1b residual (fixed RHT sign seed vs varying S).
    for bits in (2, 3, 4):
        mse_q = quantize_turboquant_mse(k, bits=bits, residual_window=0, sign_seed=DEFAULT_K_SIGN_SEED)
        k_mse_hat = dequantize_turboquant_mse(mse_q).to(dtype=torch.float32)
        mse_dots = _compute_dots(q, k_mse_hat, mode)
        res = k - k_mse_hat
        # MSE alone is deterministic for fixed RHT seed; also record random RHT trials for clean comparison.
        mse_trials = []
        for t in range(num_trials):
            mq_t = quantize_turboquant_mse(k, bits=bits, residual_window=0, sign_seed=DEFAULT_K_SIGN_SEED + t)
            kh_t = dequantize_turboquant_mse(mq_t).to(dtype=torch.float32)
            mse_trials.append(_compute_dots(q, kh_t, mode))
        results.append(
            _summarize_trial_errors(
                f"TQ-MSE {bits}b",
                torch.stack(mse_trials, dim=0),
                exact_ip,
                theo_var_tensor=None,
            )
        )

        # Hold Stage-1 MSE fixed and vary Stage-2 random QJL projection S to verify conditional unbiasedness.
        prod_trials = []
        for t in range(num_trials):
            proj_t = make_gaussian_projection(m, head_dim, seed=DEFAULT_PROJ_SEED + t)
            sk_r = qjl_encode(res, sketch_dim=m, residual_window=0, proj_seed=DEFAULT_PROJ_SEED + t, proj=proj_t)
            prod_trials.append(mse_dots + _qjl_dots_single_trial(q, sk_r, proj_t))
        results.append(
            _summarize_trial_errors(
                f"TQ-MSE {bits}b + QJL-1b (m={m})",
                torch.stack(prod_trials, dim=0),
                exact_ip,
                theo_var_tensor=_theo_var_tensor(q, res),
            )
        )

    return results


def evaluate_attention_scheme(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    label: str,
    scheme: QJLSchemeName,
    k_bits: int = 2,
    v_bits: int = 2,
    sketch_dim: int | None = None,
    group_size: int = 64,
    residual_window: int = 0,
    proj_seed: int = DEFAULT_PROJ_SEED,
    k_sign_seed: int = DEFAULT_K_SIGN_SEED,
    v_sign_seed: int = DEFAULT_V_SIGN_SEED,
) -> AttentionEvalMetrics:
    """Evaluate attention logits, bias (including top-1% aligned logits), output fidelity, and memory."""
    _, n_heads, seq_len, head_dim = _validate_4d(k, "k")
    m = head_dim if sketch_dim is None else sketch_dim
    logits_ref, out_ref = _attention_ref(q, k, v)
    k_f = k.to(dtype=torch.float32)
    q_f = q.to(dtype=torch.float32)

    if scheme == "fp16":
        k_hat = k.to(dtype=torch.float16)
        v_hat = v.to(dtype=torch.float16)
        logits_hat, out_hat = _attention_ref(q, k_hat, v_hat)
        k_scheme_str, v_scheme_str = "fp16", "fp16"
    elif scheme == "kivi":
        qk = quantize_groupwise_asymmetric(
            k, bits=k_bits, group_size=group_size, granularity="per_channel",
            residual_window=residual_window,
        )
        qv = quantize_groupwise_asymmetric(
            v, bits=v_bits, group_size=group_size, granularity="per_token",
            residual_window=residual_window,
        )
        k_hat = dequantize_groupwise_asymmetric(qk)
        v_hat = dequantize_groupwise_asymmetric(qv)
        logits_hat, out_hat = _attention_ref(q, k_hat, v_hat)
        k_scheme_str = f"kivi-{k_bits}(g={group_size})"
        v_scheme_str = f"kivi-{v_bits}(g={group_size})"
    elif scheme == "turboquant_mse":
        qk = quantize_turboquant_mse(k, bits=k_bits, residual_window=residual_window, sign_seed=k_sign_seed)
        qv = quantize_turboquant_mse(v, bits=v_bits, residual_window=residual_window, sign_seed=v_sign_seed)
        k_hat = dequantize_turboquant_mse(qk)
        v_hat = dequantize_turboquant_mse(qv)
        logits_hat, out_hat = _attention_ref(q, k_hat, v_hat)
        k_scheme_str = f"tq-mse-{k_bits}b"
        v_scheme_str = f"tq-mse-{v_bits}b"
    elif scheme == "qjl_standalone":
        qk = qjl_encode(k_f, sketch_dim=m, residual_window=residual_window, proj_seed=proj_seed)
        qv = quantize_turboquant_mse(v, bits=v_bits, residual_window=residual_window, sign_seed=v_sign_seed)
        v_hat = dequantize_turboquant_mse(qv)
        dots = qjl_estimate_inner_products(q_f, qk)
        logits_hat, out_hat = attention_from_inner_products(q_f, dots, v_hat)
        k_scheme_str = f"qjl-1b(m={m})"
        v_scheme_str = f"tq-mse-{v_bits}b"
    elif scheme == "turboquant_prod":
        qk = quantize_turboquant_prod_keys(
            k_f, mse_bits=k_bits, sketch_dim=m, residual_window=residual_window,
            sign_seed=k_sign_seed, proj_seed=proj_seed,
        )
        qv = quantize_turboquant_mse(v, bits=v_bits, residual_window=residual_window, sign_seed=v_sign_seed)
        v_hat = dequantize_turboquant_mse(qv)
        dots = estimate_turboquant_prod_inner_products(q_f, qk)
        logits_hat, out_hat = attention_from_inner_products(q_f, dots, v_hat)
        k_scheme_str = f"tq-mse-{k_bits}b+qjl-1b(m={m})"
        v_scheme_str = f"tq-mse-{v_bits}b"
    else:
        raise ValueError(f"Unsupported scheme: {scheme!r}")

    diff = logits_hat - logits_ref
    abs_diff = diff.abs()
    logit_bias = float(diff.mean().item())
    logit_rmse = float(torch.sqrt((diff * diff).mean()).item())
    max_logit_err = float(abs_diff.max().item())
    mean_logit_mae = float(abs_diff.mean().item())

    # Top-1% largest true logits per query capture softmax-dominating keys where shrinkage bias hurts most.
    top_k = max(1, int(math.ceil(0.01 * seq_len)))
    _, top_idx = torch.topk(logits_ref, k=top_k, dim=-1)
    top_diff = torch.gather(diff, dim=-1, index=top_idx)
    top_logit_bias = float(top_diff.mean().item())

    cos = F.cosine_similarity(
        out_ref.reshape(-1, head_dim).float(),
        out_hat.reshape(-1, head_dim).float(),
        dim=-1,
    )
    attn_cos = float(cos.mean().item())

    mb = qjl_kv_memory_breakdown(
        scheme=scheme,
        seq_len=seq_len,
        n_kv_heads=n_heads,
        head_dim=head_dim,
        n_layers=1,
        k_bits=k_bits,
        v_bits=v_bits,
        sketch_dim=m,
        group_size=group_size,
        residual_window=residual_window,
    )

    return AttentionEvalMetrics(
        label=label,
        k_scheme=k_scheme_str,
        v_scheme=v_scheme_str,
        k_bpe=mb.k_bpe,
        v_bpe=mb.v_bpe,
        eff_bpe=mb.effective_bpe,
        bytes_per_token_layer=mb.bytes_per_token_layer,
        compression_vs_fp16=mb.compression_vs_fp16,
        logit_bias=logit_bias,
        top_logit_bias=top_logit_bias,
        logit_rmse=logit_rmse,
        max_logit_error=max_logit_err,
        mean_logit_abs_error=mean_logit_mae,
        attn_cosine_sim=attn_cos,
        attn_sqnr_db=_sqnr_db(out_ref, out_hat),
        v_sqnr_db=_sqnr_db(v.float(), v_hat.float()),
    )


def estimate_qjl_serving_economics(
    ctx_len: int,
    usable_kv_gib: float = 60.0,
    gpu_hourly_usd: float = DEFAULT_H200_USD_PER_HR,
    model_key: str = MODEL_REF_KEY,
    hw_key: str = HW_REF_KEY,
) -> list[dict[str, Any]]:
    """Analytical roofline capacity/cost simulation (NOT hardware measurement)."""
    model = MODEL_PRESETS[model_key]
    hw = HARDWARE_PRESETS[hw_key]
    weights_bytes = model.total_params_b * 1e9  # FP8 weights = 1 B/param
    usable_kv_bytes = usable_kv_gib * (1024**3)
    eff_bw_bytes_s = hw.hbm_bw_gbs * 1e9 * MEMORY_EFFICIENCY
    eff_fp8_flops = (hw.fp8_tflops or hw.bf16_tflops) * 1e12 * COMPUTE_EFFICIENCY
    eff_bf16_flops = hw.bf16_tflops * 1e12 * COMPUTE_EFFICIENCY
    n_q_heads = model.d_model // model.head_dim

    configs: list[tuple[str, QJLSchemeName, int, int, int, int, int]] = [
        ("FP16", "fp16", 16, 16, model.head_dim, 0, 0),
        ("KIVI-4 (g=64, R=128)", "kivi", 4, 4, model.head_dim, 64, 128),
        ("KIVI-2 (g=64, R=128)", "kivi", 2, 2, model.head_dim, 64, 128),
        ("TQ-MSE 3b (R=0)", "turboquant_mse", 3, 3, model.head_dim, 0, 0),
        ("TQ-MSE 2b + QJL-1b / V=3b (R=0)", "turboquant_prod", 2, 3, model.head_dim, 0, 0),
        ("TQ-MSE 2b + QJL-1b / V=3b (R=128)", "turboquant_prod", 2, 3, model.head_dim, 0, 128),
        ("TQ-MSE 3b + QJL-1b / V=4b (R=0)", "turboquant_prod", 3, 4, model.head_dim, 0, 0),
        ("TQ-MSE 4b (R=0)", "turboquant_mse", 4, 4, model.head_dim, 0, 0),
    ]

    rows: list[dict[str, Any]] = []
    for label, scheme, kb, vb, m, g, r in configs:
        mb = qjl_kv_memory_breakdown(
            scheme=scheme,
            seq_len=ctx_len,
            n_kv_heads=model.n_kv_heads,
            head_dim=model.head_dim,
            n_layers=model.n_layers,
            k_bits=kb,
            v_bits=vb,
            sketch_dim=m,
            group_size=max(g, 1),
            residual_window=r,
        )
        kv_bytes_seq = mb.total_bytes_all_layers
        kv_gib_seq = kv_bytes_seq / float(1024**3)
        b_max = int(usable_kv_bytes // kv_bytes_seq)
        if b_max < 1:
            rows.append(
                {
                    "label": label,
                    "ctx_len": ctx_len,
                    "eff_bpe": mb.effective_bpe,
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
                "eff_bpe": mb.effective_bpe,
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


def _fmt_opt(val: float | None, fmt: str) -> str:
    return "-" if val is None else format(val, fmt)


def run_benchmark() -> str:
    """Run CPU QJL-1b & TurboQuant-prod benchmarks and return markdown tables."""
    torch.set_num_threads(1)

    lines: list[str] = []

    # 1. Empirical unbiasedness & variance verification over random Gaussian projections.
    lines.append(
        "### 1. Empirical Inner-Product Unbiasedness & Variance (128 Random Seeds, `d=128`, `m=128`, CPU 1-thread)"
    )
    lines.append("")
    lines.append(
        "Aligned workload: 128 positively aligned `(q, k)` pairs (`cos ~= 0.8`, zero sign cancellation) expose "
        "deterministic MSE shrinkage bias. `TQ-MSE` varies RHT seed across 128 trials; `QJL-1b` and "
        "`TQ-MSE + QJL-1b` hold Stage-1 fixed and vary i.i.d. Gaussian projection `S ~ N(0, 1)` across 128 trials."
    )
    lines.append("")
    lines.append(
        "| Estimator (aligned pairs) | Mean Bias | Mean Rel Bias | Mean Pair |Bias| | Mean Pair SE | Emp Var | Theo Var | Emp/Theo | RMSE | Max Abs Err |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for st in measure_unbiasedness_experiment(
        num_trials=128, head_dim=128, sketch_dim=128, n_pairs=128, seed=77, mode="aligned"
    ):
        lines.append(
            f"| {st.label} | {st.mean_bias:+.4f} | {st.mean_rel_bias:+.4f} | "
            f"{st.mean_abs_pair_bias:.4f} | {st.mean_pair_se:.4f} | "
            f"{st.empirical_var:.4f} | {_fmt_opt(st.theoretical_var, '.4f')} | "
            f"{_fmt_opt(st.var_ratio, '.3f')} | {st.rmse:.4f} | {st.max_abs_error:.4f} |"
        )

    lines.append("")
    lines.append(
        "| Estimator (synthetic KV keys) | Mean Bias | Mean Rel Bias | Mean Pair |Bias| | Mean Pair SE | Emp Var | Theo Var | Emp/Theo | RMSE | Max Abs Err |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for st in measure_unbiasedness_experiment(
        num_trials=128, head_dim=128, sketch_dim=128, seed=77, mode="synthetic"
    ):
        lines.append(
            f"| {st.label} | {st.mean_bias:+.4f} | {st.mean_rel_bias:+.4f} | "
            f"{st.mean_abs_pair_bias:.4f} | {st.mean_pair_se:.4f} | "
            f"{st.empirical_var:.4f} | {_fmt_opt(st.theoretical_var, '.4f')} | "
            f"{_fmt_opt(st.var_ratio, '.3f')} | {st.rmse:.4f} | {st.max_abs_error:.4f} |"
        )

    # 2. Full synthetic KV attention comparison.
    q, k, v = generate_synthetic_kv_workload(
        batch_size=1, n_kv_heads=8, seq_len=2048, n_queries=32, head_dim=128, seed=42
    )
    attn_specs: list[tuple[str, QJLSchemeName, int, int, int, int, int]] = [
        ("FP16 (baseline)", "fp16", 16, 16, 128, 0, 0),
        ("KIVI-4 (g=64, R=0)", "kivi", 4, 4, 128, 64, 0),
        ("KIVI-4 (g=64, R=128)", "kivi", 4, 4, 128, 64, 128),
        ("KIVI-2 (g=64, R=0)", "kivi", 2, 2, 128, 64, 0),
        ("KIVI-2 (g=64, R=128)", "kivi", 2, 2, 128, 64, 128),
        ("TQ-MSE 4b (R=0)", "turboquant_mse", 4, 4, 128, 0, 0),
        ("TQ-MSE 3b (R=0)", "turboquant_mse", 3, 3, 128, 0, 0),
        ("TQ-MSE 2b (R=0)", "turboquant_mse", 2, 2, 128, 0, 0),
        ("QJL-1b K / TQ-MSE 2b V (R=0)", "qjl_standalone", 1, 2, 128, 0, 0),
        ("TQ-MSE 2b + QJL-1b K / TQ-MSE 2b V (R=0)", "turboquant_prod", 2, 2, 128, 0, 0),
        ("TQ-MSE 2b + QJL-1b K / TQ-MSE 3b V (R=0)", "turboquant_prod", 2, 3, 128, 0, 0),
        ("TQ-MSE 2b + QJL-1b K / TQ-MSE 3b V (R=128)", "turboquant_prod", 2, 3, 128, 0, 128),
        ("TQ-MSE 3b + QJL-1b K / TQ-MSE 3b V (R=0)", "turboquant_prod", 3, 3, 128, 0, 0),
        ("TQ-MSE 3b + QJL-1b K / TQ-MSE 4b V (R=0)", "turboquant_prod", 3, 4, 128, 0, 0),
        ("TQ-MSE 4b + QJL-1b K / TQ-MSE 4b V (R=0)", "turboquant_prod", 4, 4, 128, 0, 0),
    ]

    lines.append("")
    lines.append(
        "### 2. Synthetic KV Attention Fidelity & Memory (`seq=2048`, `H_kv=8`, `d=128`, `Q=32`, CPU 1-thread)"
    )
    lines.append("")
    lines.append(
        "Includes 1-bit sign sketch + FP16 L2 norm (`+1.125 bpe` on K at `m=d=128`) and FP16 residual window when `R>0`. "
        "`Top-1% Bias` is mean `logit_hat - logit_ref` over each query's top-1% largest true logits."
    )
    lines.append("")
    lines.append(
        "| Scheme | K bpe | Eff. bpe | B/tok/L | Ratio | Top-1% Bias | Logit RMSE | Max Logit Err | Attn Cos Sim | Attn SQNR (dB) |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for label, scheme, kb, vb, m, g, r in attn_specs:
        em = evaluate_attention_scheme(
            q, k, v, label=label, scheme=scheme, k_bits=kb, v_bits=vb,
            sketch_dim=m, group_size=max(g, 1), residual_window=r,
        )
        lines.append(
            f"| {em.label} | {em.k_bpe:.3f} | {em.eff_bpe:.3f} | "
            f"{em.bytes_per_token_layer:.1f} | {em.compression_vs_fp16:.2f}x | "
            f"{em.top_logit_bias:+.4f} | {em.logit_rmse:.4f} | "
            f"{em.max_logit_error:.4f} | {em.attn_cosine_sim:.5f} | {_fmt_sqnr(em.attn_sqnr_db)} |"
        )

    # 3. Sketch dimension sweep (m = d/2, d, 2d) on TQ-MSE 2b + QJL-1b.
    lines.append("")
    lines.append(
        "### 3. QJL Sketch Dimension Sweep (`TQ-MSE 2b + QJL-1b K`, `V=TQ-MSE 2b`, `R=0`, `d=128`)"
    )
    lines.append("")
    lines.append(
        "| Sketch Dim `m` | K bpe | Eff. bpe | B/tok/L | Top-1% Bias | Logit RMSE | Max Logit Err | Attn Cos Sim | Attn SQNR (dB) |"
    )
    lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for m in (64, 128, 256):
        em = evaluate_attention_scheme(
            q, k, v, label=f"m={m}", scheme="turboquant_prod",
            k_bits=2, v_bits=2, sketch_dim=m, residual_window=0,
        )
        lines.append(
            f"| {m} | {em.k_bpe:.3f} | {em.eff_bpe:.3f} | "
            f"{em.bytes_per_token_layer:.1f} | {em.top_logit_bias:+.4f} | "
            f"{em.logit_rmse:.4f} | {em.max_logit_error:.4f} | "
            f"{em.attn_cosine_sim:.5f} | {_fmt_sqnr(em.attn_sqnr_db)} |"
        )

    # 4. Exact memory amortization (analytical simulation, not hardware measurement).
    lines.append("")
    lines.append(
        "### 4. Exact Memory Amortization — Analytical Simulation, NOT Hardware Measurement (`Llama-3 70B`: `80` L, `H_kv=8`, `d=128`)"
    )
    lines.append("")
    lines.append(
        "Exact bit-packed K+V dynamic bytes including MSE codes, FP16 MSE norm, 1-bit QJL sign sketch, "
        "FP16 residual norm, and FP16 residual window amortization. Static projection matrix `S` "
        "(`m=128, d=128` in FP16 = `32 KiB/layer`, `2.5 MiB` total across 80 layers) is shared across all batches/tokens."
    )
    lines.append("")
    lines.append(
        "| Scheme | 4K B/tok/L | 4K bpe | 4K GiB/seq | 32K B/tok/L | 32K bpe | 32K GiB/seq | 128K B/tok/L | 128K bpe | 128K GiB/seq |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    mem_specs: list[tuple[str, QJLSchemeName, int, int, int, int, int]] = [
        ("FP16", "fp16", 16, 16, 128, 0, 0),
        ("KIVI-4 (g=64, R=128)", "kivi", 4, 4, 128, 64, 128),
        ("KIVI-2 (g=64, R=128)", "kivi", 2, 2, 128, 64, 128),
        ("TQ-MSE 3b (R=0)", "turboquant_mse", 3, 3, 128, 0, 0),
        ("TQ-MSE 4b (R=0)", "turboquant_mse", 4, 4, 128, 0, 0),
        ("TQ-MSE 2b + QJL-1b / V=2b (R=0)", "turboquant_prod", 2, 2, 128, 0, 0),
        ("TQ-MSE 2b + QJL-1b / V=3b (R=0)", "turboquant_prod", 2, 3, 128, 0, 0),
        ("TQ-MSE 2b + QJL-1b / V=3b (R=128)", "turboquant_prod", 2, 3, 128, 0, 128),
        ("TQ-MSE 3b + QJL-1b / V=4b (R=0)", "turboquant_prod", 3, 4, 128, 0, 0),
        ("TQ-MSE 4b + QJL-1b / V=4b (R=0)", "turboquant_prod", 4, 4, 128, 0, 0),
    ]
    for label, scheme, kb, vb, m, g, r in mem_specs:
        cells = [label]
        for ctx in (4096, 32768, 131072):
            mb = qjl_kv_memory_breakdown(
                scheme=scheme, seq_len=ctx, n_kv_heads=8, head_dim=128, n_layers=80,
                k_bits=kb, v_bits=vb, sketch_dim=m, group_size=max(g, 1), residual_window=r,
            )
            gib_seq = mb.total_bytes_all_layers / float(1024**3)
            cells.extend([f"{mb.bytes_per_token_layer:.1f}", f"{mb.effective_bpe:.3f}", f"{gib_seq:.2f}"])
        lines.append("| " + " | ".join(cells) + " |")

    # 5. Serving capacity & cost projection (analytical simulation, not hardware measurement).
    lines.append("")
    lines.append(
        "### 5. Serving Capacity & Cost Projection — Analytical Simulation, NOT Hardware Measurement"
    )
    lines.append("")
    lines.append(
        f"Model: `Llama-3 70B` (FP8 weights = `70.6 GB`, `60.0 GiB` usable KV budget) on "
        f"`1x H200 SXM` (`141 GB`, `4.8 TB/s`, eff. BW `0.80`, eff. compute `0.60`, "
        f"illustrative RunPod on-demand list price `${DEFAULT_H200_USD_PER_HR:.2f}/GPU-hr`, Dec 2026). "
        f"Omits QJL/RHT kernel overhead, block fragmentation, and prefill interference."
    )
    lines.append("")
    lines.append(
        "| Context | Scheme | Eff. bpe | KV GiB/seq | Max Batch | Decode tok/s | $/1M Out Tokens | Regime |"
    )
    lines.append("|---:|---|---:|---:|---:|---:|---:|---|")
    for ctx in (32768, 131072):
        for row in estimate_qjl_serving_economics(ctx_len=ctx):
            lines.append(
                f"| {ctx // 1024}K | {row['label']} | {row['eff_bpe']:.3f} | "
                f"{row['kv_gib_seq']:.2f} | {row['max_batch']} | "
                f"{row['decode_tok_s']:.1f} | ${row['usd_per_1m_tok']:.2f} | `{row['regime']}` |"
            )

    return "\n".join(lines)


if __name__ == "__main__":
    print(run_benchmark())
