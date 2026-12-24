"""Low-bit (4/3/2-bit) weight-only quantization: RTN, AWQ, GPTQ, and HQQ.

Implements CPU-verifiable reference versions of four weight-only post-training
quantization (PTQ) algorithms using uniform asymmetric groupwise integer codes
with FP16 group scales and FP16 continuous zero-points:

- RTN: groupwise asymmetric min-max round-to-nearest.
- AWQ (Lin et al., MLSys 2024, arXiv:2306.00978): activation-aware per-channel
  scaling searched via a grid over ``s = s_x ** alpha``.
- GPTQ (Frantar et al., ICLR 2023, arXiv:2210.17323): blocked Cholesky
  inverse-Hessian second-order error compensation across input columns.
- HQQ (Badri & Shaji, Mobius Labs, 2023): calibration-free half-quadratic
  splitting with generalized L_p (p < 1) proximal shrinkage and closed-form
  zero-point and scale refinement.

Note on scope:
    All benchmarks in this module measure synthetic CPU linear layers
    ``Y = X @ W^T`` (not full LLM perplexity or physical GPU kernel speed).
    Memory-footprint and GPU-tier tables are analytical estimates, not
    hardware measurements.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any, Callable, Dict, Literal, Sequence, Tuple

import torch
import torch.nn.functional as F

MethodName = Literal["rtn", "awq", "gptq", "hqq"]
SUPPORTED_BITS: Tuple[int, ...] = (4, 3, 2)


@dataclass
class QuantizedWeight:
    """Groupwise asymmetric integer-quantized weight matrix.

    Values are dequantized via ``W_hat = scales * (q_int - zeros)`` per group,
    matching the parameterization used in HQQ (continuous zero-point ``z``).
    Both ``scales`` and ``zeros`` are rounded to and stored as FP16.
    """

    q_int: torch.Tensor  # uint8, shape (out_features, n_groups, group_size)
    scales: torch.Tensor  # float16, shape (out_features, n_groups)
    zeros: torch.Tensor  # float16, shape (out_features, n_groups)
    bits: int
    group_size: int
    orig_shape: Tuple[int, int]
    orig_dtype: torch.dtype
    method: str
    input_scales: torch.Tensor | None = None  # float32, shape (in_features,) for AWQ
    perm: torch.Tensor | None = None  # int64, shape (in_features,) for GPTQ actorder
    scale_bits: int = 16
    zero_bits: int = 16
    extra_bits_total: int = 0

    @property
    def num_weights(self) -> int:
        return self.orig_shape[0] * self.orig_shape[1]

    @property
    def effective_bits_per_weight(self) -> float:
        """Effective bits/weight including FP16 group scale and zero-point overhead."""
        base = float(self.bits) + float(self.scale_bits + self.zero_bits) / float(
            self.group_size
        )
        if self.extra_bits_total > 0 and self.num_weights > 0:
            base += float(self.extra_bits_total) / float(self.num_weights)
        return base

    @property
    def compression_vs_fp16(self) -> float:
        return 16.0 / self.effective_bits_per_weight


def _validate_weight_and_params(
    w: torch.Tensor, bits: int, group_size: int
) -> Tuple[int, int, int]:
    if w.ndim != 2:
        raise ValueError(f"Expected 2D weight matrix (out, in), got shape {tuple(w.shape)}")
    if bits not in (2, 3, 4, 8):
        raise ValueError(f"Unsupported bitwidth {bits}; expected one of (2, 3, 4, 8)")
    if group_size <= 0:
        raise ValueError(f"group_size must be positive, got {group_size}")
    return w.shape[0], w.shape[1], (1 << bits) - 1


def _pad_cols_to_groups(
    w: torch.Tensor, group_size: int
) -> Tuple[torch.Tensor, int]:
    """Reshape 2D matrix (out, in) into (out, n_groups, group_size) with zero-padding."""
    out_features, in_features = w.shape
    rem = in_features % group_size
    if rem != 0:
        pad = group_size - rem
        w = F.pad(w, (0, pad), value=0.0)
    n_groups = w.shape[1] // group_size
    return w.view(out_features, n_groups, group_size), n_groups


def _minmax_group_params(
    groups: torch.Tensor, q_max: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute float32 asymmetric min-max (scale, zero) for shape (..., group_size)."""
    w_min = groups.amin(dim=-1)
    w_max = groups.amax(dim=-1)
    span = w_max - w_min

    is_const = span <= 1e-12
    is_zero = is_const & (w_min.abs() <= 1e-12)

    safe_span = torch.where(is_const, torch.ones_like(span), span)
    scales = safe_span / float(q_max)
    zeros = -w_min / scales

    # Constant non-zero group: scale=1, zero=-val, q=0 reconstructs val exactly.
    # Zero group: scale=0, zero=0, q=0 reconstructs 0 exactly.
    scales = torch.where(is_const, torch.ones_like(scales), scales)
    zeros = torch.where(is_const, -w_min, zeros)
    scales = torch.where(is_zero, torch.zeros_like(scales), scales)
    zeros = torch.where(is_zero, torch.zeros_like(zeros), zeros)
    return scales, zeros


def _quantize_groups_with_params(
    groups: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    q_max: int,
) -> torch.Tensor:
    """Quantize grouped float32 weights into uint8 codes using (scales, zeros)."""
    s_fp16 = scales.to(dtype=torch.float16).to(dtype=torch.float32)
    z_fp16 = zeros.to(dtype=torch.float16).to(dtype=torch.float32)
    is_zero = s_fp16 == 0.0
    safe_s = torch.where(is_zero, torch.ones_like(s_fp16), s_fp16)
    q = torch.round(groups / safe_s.unsqueeze(-1) + z_fp16.unsqueeze(-1)).clamp(
        0.0, float(q_max)
    )
    q = torch.where(is_zero.unsqueeze(-1), torch.zeros_like(q), q)
    return q.to(dtype=torch.uint8)


def _dequantize_groups(
    q_int: torch.Tensor, scales: torch.Tensor, zeros: torch.Tensor
) -> torch.Tensor:
    s = scales.to(dtype=torch.float32).unsqueeze(-1)
    z = zeros.to(dtype=torch.float32).unsqueeze(-1)
    return s * (q_int.to(dtype=torch.float32) - z)


def dequantize_weight(q: QuantizedWeight) -> torch.Tensor:
    """Dequantize a ``QuantizedWeight`` back to shape ``(out_features, in_features)``."""
    out_features, in_features = q.orig_shape
    w_hat = _dequantize_groups(q.q_int, q.scales, q.zeros).reshape(out_features, -1)
    w_hat = w_hat[:, :in_features]
    if q.perm is not None:
        inv_perm = torch.argsort(q.perm)
        w_hat = w_hat[:, inv_perm]
    if q.input_scales is not None:
        w_hat = w_hat / q.input_scales.to(device=w_hat.device, dtype=torch.float32).unsqueeze(0)
    return w_hat.to(dtype=q.orig_dtype)


def quantized_linear(x: torch.Tensor, q: QuantizedWeight) -> torch.Tensor:
    """Simulated weight-only quantized linear forward: ``Y = X @ W_hat^T``."""
    w_hat = dequantize_weight(q).to(device=x.device, dtype=x.dtype)
    return F.linear(x, w_hat)


def quantize_rtn(
    w: torch.Tensor, bits: int = 4, group_size: int = 128
) -> QuantizedWeight:
    """Groupwise asymmetric min-max round-to-nearest (RTN) weight quantization."""
    out_features, in_features, q_max = _validate_weight_and_params(w, bits, group_size)
    groups, _ = _pad_cols_to_groups(w.to(dtype=torch.float32), group_size)
    scales, zeros = _minmax_group_params(groups, q_max)
    # Round scales/zeros to FP16 before coding so integer assignments match stored metadata.
    scales_fp16 = scales.to(dtype=torch.float16)
    zeros_fp16 = zeros.to(dtype=torch.float16)
    q_int = _quantize_groups_with_params(groups, scales_fp16, zeros_fp16, q_max)
    return QuantizedWeight(
        q_int=q_int,
        scales=scales_fp16,
        zeros=zeros_fp16,
        bits=bits,
        group_size=group_size,
        orig_shape=(out_features, in_features),
        orig_dtype=w.dtype,
        method="rtn",
    )


def quantize_awq(
    w: torch.Tensor,
    x_cal: torch.Tensor,
    bits: int = 4,
    group_size: int = 128,
    n_grid: int = 20,
    unfused_scale_overhead: bool = False,
) -> QuantizedWeight:
    """AWQ-style activation-aware per-channel scaling quantization (arXiv:2306.00978).

    Searches ``alpha in [0, 1]`` on a uniform grid to pick per-input-channel
    scales ``s = s_x ** alpha`` (normalized by ``sqrt(min * max)``) that minimize
    calibration output MSE ``|| X_cal @ W^T - X_cal @ (Q(W * s) / s)^T ||_F^2``.
    In transformer blocks, ``s`` is folded into the preceding normalization or
    linear layer; set ``unfused_scale_overhead=True`` to count FP16 ``s`` storage.
    """
    out_features, in_features, q_max = _validate_weight_and_params(w, bits, group_size)
    if x_cal.ndim != 2 or x_cal.shape[1] != in_features:
        raise ValueError(
            f"x_cal must have shape (n_tokens, {in_features}), got {tuple(x_cal.shape)}"
        )
    if n_grid < 1:
        raise ValueError(f"n_grid must be >= 1, got {n_grid}")

    wf = w.to(dtype=torch.float32)
    xf = x_cal.to(device=wf.device, dtype=torch.float32)
    y_ref = xf @ wf.T

    # Per-channel mean absolute activation magnitude (AWQ saliency proxy).
    s_x = xf.abs().mean(dim=0).clamp_min(1e-8)

    best_loss = float("inf")
    best_qw: QuantizedWeight | None = None

    for i in range(n_grid + 1):
        alpha = float(i) / float(n_grid)
        scales_c = s_x.pow(alpha)
        denom = torch.sqrt(scales_c.max() * scales_c.min()).clamp_min(1e-8)
        scales_c = (scales_c / denom).clamp_min(1e-8)

        w_scaled = wf * scales_c.unsqueeze(0)
        groups, _ = _pad_cols_to_groups(w_scaled, group_size)
        g_scales, g_zeros = _minmax_group_params(groups, q_max)
        g_scales_fp16 = g_scales.to(dtype=torch.float16)
        g_zeros_fp16 = g_zeros.to(dtype=torch.float16)
        q_int = _quantize_groups_with_params(groups, g_scales_fp16, g_zeros_fp16, q_max)

        w_deq = _dequantize_groups(q_int, g_scales_fp16, g_zeros_fp16).reshape(
            out_features, -1
        )[:, :in_features]
        w_eff = w_deq / scales_c.unsqueeze(0)
        y_hat = xf @ w_eff.T
        loss = float((y_ref - y_hat).pow(2).mean().item())

        if loss < best_loss:
            best_loss = loss
            best_qw = QuantizedWeight(
                q_int=q_int,
                scales=g_scales_fp16,
                zeros=g_zeros_fp16,
                bits=bits,
                group_size=group_size,
                orig_shape=(out_features, in_features),
                orig_dtype=w.dtype,
                method="awq",
                input_scales=scales_c.detach(),
                extra_bits_total=(16 * in_features) if unfused_scale_overhead else 0,
            )

    assert best_qw is not None
    return best_qw


def _cholesky_hessian_inv_upper(
    x_cal: torch.Tensor, percdamp: float
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build damped empirical Hessian H = (2/N) X^T X and upper Cholesky of H^-1."""
    n_tokens, in_features = x_cal.shape
    xf = x_cal.to(dtype=torch.float64)
    h = (2.0 / float(max(n_tokens, 1))) * (xf.T @ xf)
    diag = torch.diag(h)
    dead = diag == 0.0
    if dead.any():
        h[dead, dead] = 1.0

    diag_mean = float(torch.mean(torch.diag(h)).item())
    if diag_mean == 0.0:
        diag_mean = 1.0

    # Increase damping geometrically if finite-sample rank deficiency prevents Cholesky.
    damp_factor = percdamp
    eye = torch.eye(in_features, dtype=torch.float64, device=h.device)
    for _ in range(8):
        h_damped = h + (damp_factor * diag_mean) * eye
        try:
            l_fac = torch.linalg.cholesky(h_damped)
            h_inv = torch.cholesky_inverse(l_fac)
            h_inv_upper = torch.linalg.cholesky(h_inv, upper=True)
            return h_inv_upper, dead
        except RuntimeError:
            damp_factor = max(damp_factor * 10.0, 1e-2)

    h_damped = h + diag_mean * eye
    l_fac = torch.linalg.cholesky(h_damped)
    h_inv = torch.cholesky_inverse(l_fac)
    h_inv_upper = torch.linalg.cholesky(h_inv, upper=True)
    return h_inv_upper, dead


def quantize_gptq(
    w: torch.Tensor,
    x_cal: torch.Tensor,
    bits: int = 4,
    group_size: int = 128,
    block_size: int = 128,
    percdamp: float = 0.01,
    act_order: bool = True,
) -> QuantizedWeight:
    """GPTQ blocked Cholesky inverse-Hessian quantization (arXiv:2210.17323).

    When ``act_order=True`` (default), input columns are reordered by descending
    Hessian diagonal so high-activation salient columns are quantized first and
    their rounding errors are absorbed by lower-sensitivity columns.
    """
    out_features, in_features, q_max = _validate_weight_and_params(w, bits, group_size)
    if x_cal.ndim != 2 or x_cal.shape[1] != in_features:
        raise ValueError(
            f"x_cal must have shape (n_tokens, {in_features}), got {tuple(x_cal.shape)}"
        )
    if block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")

    wf = w.to(dtype=torch.float64).clone()
    xf = x_cal.to(device=wf.device, dtype=torch.float64)

    h_diag = (xf * xf).sum(dim=0)
    dead = h_diag == 0.0
    if dead.any():
        wf[:, dead] = 0.0

    perm: torch.Tensor | None = None
    if act_order:
        perm = torch.argsort(h_diag, descending=True)
        wf = wf[:, perm]
        xf = xf[:, perm]

    h_inv_u, _ = _cholesky_hessian_inv_upper(xf, percdamp=percdamp)

    rem = in_features % group_size
    padded_in = in_features if rem == 0 else in_features + (group_size - rem)
    n_groups = padded_in // group_size

    q_int = torch.zeros((out_features, padded_in), dtype=torch.uint8, device=wf.device)
    scales_fp16 = torch.zeros(
        (out_features, n_groups), dtype=torch.float16, device=wf.device
    )
    zeros_fp16 = torch.zeros(
        (out_features, n_groups), dtype=torch.float16, device=wf.device
    )

    cur_s = torch.ones(out_features, dtype=torch.float64, device=wf.device)
    cur_z = torch.zeros(out_features, dtype=torch.float64, device=wf.device)
    cur_is_zero = torch.zeros(out_features, dtype=torch.bool, device=wf.device)

    for i1 in range(0, in_features, block_size):
        i2 = min(i1 + block_size, in_features)
        count = i2 - i1
        w1 = wf[:, i1:i2].clone()
        err1 = torch.zeros((out_features, count), dtype=torch.float64, device=wf.device)
        h_inv1 = h_inv_u[i1:i2, i1:i2]

        for i in range(count):
            col = i1 + i
            if col % group_size == 0:
                g_idx = col // group_size
                g_end = min(col + group_size, in_features)
                # First column of a group sees updated weights in w1; rest live in wf.
                if g_end <= i2:
                    g_slice = w1[:, i : i + (g_end - col)]
                else:
                    g_slice = torch.cat([w1[:, i:], wf[:, i2:g_end]], dim=1)
                s_g, z_g = _minmax_group_params(g_slice.to(dtype=torch.float32), q_max)
                s_h = s_g.to(dtype=torch.float16)
                z_h = z_g.to(dtype=torch.float16)
                scales_fp16[:, g_idx] = s_h
                zeros_fp16[:, g_idx] = z_h
                cur_s = s_h.to(dtype=torch.float64)
                cur_z = z_h.to(dtype=torch.float64)
                cur_is_zero = cur_s == 0.0

            w_col = w1[:, i]
            d = h_inv1[i, i]
            safe_s = torch.where(cur_is_zero, torch.ones_like(cur_s), cur_s)
            q_col = torch.round(w_col / safe_s + cur_z).clamp(0.0, float(q_max))
            q_col = torch.where(cur_is_zero, torch.zeros_like(q_col), q_col)
            q_hat = torch.where(
                cur_is_zero, torch.zeros_like(w_col), safe_s * (q_col - cur_z)
            )

            q_int[:, col] = q_col.to(dtype=torch.uint8)
            err_col = (w_col - q_hat) / d
            err1[:, i] = err_col
            if i + 1 < count:
                w1[:, i + 1 :] -= err_col.unsqueeze(1) * h_inv1[i, i + 1 :].unsqueeze(0)

        if i2 < in_features:
            wf[:, i2:] -= err1 @ h_inv_u[i1:i2, i2:]

    return QuantizedWeight(
        q_int=q_int.view(out_features, n_groups, group_size),
        scales=scales_fp16,
        zeros=zeros_fp16,
        bits=bits,
        group_size=group_size,
        orig_shape=(out_features, in_features),
        orig_dtype=w.dtype,
        method="gptq",
        perm=perm,
    )


def _shrink_lp(x: torch.Tensor, beta: float, lp_norm: float) -> torch.Tensor:
    """Generalized soft-thresholding proximal operator for ||x||_p^p (0 < p <= 1).

    Matches Badri & Shaji (2023): ``sign(x) * relu(|x| - |x|^(p - 1) / beta)``,
    guarding ``x == 0`` against ``0^(p - 1) = inf``.
    """
    abs_x = x.abs()
    is_zero = abs_x <= 1e-12
    safe_abs = torch.where(is_zero, torch.ones_like(abs_x), abs_x)
    out = torch.sign(x) * F.relu(abs_x - safe_abs.pow(lp_norm - 1.0) / beta)
    return torch.where(is_zero, torch.zeros_like(out), out)


def quantize_hqq(
    w: torch.Tensor,
    bits: int = 4,
    group_size: int = 128,
    lp_norm: float = 0.7,
    beta: float = 1.0,
    kappa: float = 1.01,
    iters: int = 20,
    refine_scale: bool = True,
) -> QuantizedWeight:
    """HQQ-style calibration-free half-quadratic splitting (Badri & Shaji, 2023).

    Minimizes the sparsity-promoting hyper-Laplacian objective
    ``|| W - W_hat ||_p^p`` (``0 < p <= 1``) via alternating updates:
      1. ``W_e <- shrink_{L_p}((W - W_hat) / s, beta) * s`` (scale-invariant units)
      2. ``z <- mean(W_q - (W - W_e) / s)``
      3. Optional closed-form ``s <- <W_q - z, W - W_e> / ||W_q - z||_2^2``

    Tracks the best per-group ``(s, z)`` by exact ``L_p`` loss so the solver
    never degrades relative to its min-max initialization.
    """
    out_features, in_features, q_max = _validate_weight_and_params(w, bits, group_size)
    if not (0.0 < lp_norm <= 1.0):
        raise ValueError(f"lp_norm must be in (0, 1], got {lp_norm}")
    if beta <= 0.0 or kappa < 1.0 or iters < 0:
        raise ValueError(
            f"Invalid solver params: beta={beta}, kappa={kappa}, iters={iters}"
        )

    groups, _ = _pad_cols_to_groups(w.to(dtype=torch.float32), group_size)
    s, z = _minmax_group_params(groups, q_max)
    s_init = s.clone()
    is_fixed = s <= 0.0  # exact-zero groups

    def _eval_lp_loss(s_cur: torch.Tensor, z_cur: torch.Tensor) -> torch.Tensor:
        safe_s = torch.where(is_fixed, torch.ones_like(s_cur), s_cur)
        q_cur = torch.round(groups / safe_s.unsqueeze(-1) + z_cur.unsqueeze(-1)).clamp(
            0.0, float(q_max)
        )
        w_hat = torch.where(
            is_fixed.unsqueeze(-1),
            torch.zeros_like(groups),
            safe_s.unsqueeze(-1) * (q_cur - z_cur.unsqueeze(-1)),
        )
        return (groups - w_hat).abs().pow(lp_norm).sum(dim=-1)

    best_s = s.clone()
    best_z = z.clone()
    best_loss = _eval_lp_loss(s, z)

    cur_beta = float(beta)
    min_s = (0.05 * s_init).clamp_min(1e-8)
    max_s = (1.50 * s_init).clamp_min(1e-8)

    for _ in range(iters):
        safe_s = torch.where(is_fixed, torch.ones_like(s), s)
        s_u = safe_s.unsqueeze(-1)
        z_u = z.unsqueeze(-1)

        w_q = torch.round(groups / s_u + z_u).clamp(0.0, float(q_max))
        w_hat = s_u * (w_q - z_u)

        # Apply proximal L_p shrinkage in grid units so beta is invariant to weight scale.
        err_grid = (groups - w_hat) / s_u
        w_e_grid = _shrink_lp(err_grid, beta=cur_beta, lp_norm=lp_norm)
        target = groups - w_e_grid * s_u

        z_new = (w_q - target / s_u).mean(dim=-1)
        if refine_scale:
            centered = w_q - z_new.unsqueeze(-1)
            denom = (centered * centered).sum(dim=-1).clamp_min(1e-12)
            numer = (centered * target).sum(dim=-1)
            s_new = torch.minimum(torch.maximum(numer / denom, min_s), max_s)
        else:
            s_new = s

        s = torch.where(is_fixed, s, s_new)
        z = torch.where(is_fixed, z, z_new)

        loss = _eval_lp_loss(s, z)
        improved = loss < best_loss
        if improved.any():
            best_s = torch.where(improved, s, best_s)
            best_z = torch.where(improved, z, best_z)
            best_loss = torch.where(improved, loss, best_loss)

        cur_beta *= kappa

    scales_fp16 = best_s.to(dtype=torch.float16)
    zeros_fp16 = best_z.to(dtype=torch.float16)
    q_int = _quantize_groups_with_params(groups, scales_fp16, zeros_fp16, q_max)
    return QuantizedWeight(
        q_int=q_int,
        scales=scales_fp16,
        zeros=zeros_fp16,
        bits=bits,
        group_size=group_size,
        orig_shape=(out_features, in_features),
        orig_dtype=w.dtype,
        method="hqq",
    )


def generate_synthetic_layer(
    out_features: int = 512,
    in_features: int = 512,
    n_cal: int = 1024,
    n_eval: int = 512,
    outlier_frac: float = 0.015,
    outlier_var_range: Tuple[float, float] = (10.0, 20.0),
    weight_df: float = 3.5,
    act_rank_frac: float | None = 0.25,
    act_noise_std: float = 0.25,
    seed: int = 0,
) -> Dict[str, torch.Tensor]:
    """Generate a synthetic linear layer with activation outliers and heavy-tailed weights.

    - ``X_cal`` and ``X_eval`` share a fixed set of ``outlier_frac`` (default 1.5%)
      salient channels whose variance is scaled uniformly in ``outlier_var_range``
      (default 10x-20x), simulating structured LLM activation-channel outliers.
    - When ``act_rank_frac`` is set (default ``0.25``), activations come from a
      correlated low-rank factor model ``Z @ U + eps`` (modeling cross-channel
      redundancy in transformer hidden states) before applying outlier channel
      scaling. Set ``act_rank_frac=None`` for independent isotropic channels.
    - ``W`` is drawn from a scaled Student-t distribution (default ``df=3.5``)
      with standard deviation ``1 / sqrt(in_features)``, producing heavy tails
      representative of transformer projection weights.
    """
    gen = torch.Generator(device="cpu").manual_seed(seed)

    # Isolate global RNG state while sampling Student-t denominator via Gamma.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        gamma = torch.distributions.Gamma(
            concentration=torch.tensor(weight_df / 2.0),
            rate=torch.tensor(0.5),
        )
        chi2 = gamma.sample((out_features, in_features)).clamp_min(1e-4)
    z_w = torch.randn((out_features, in_features), generator=gen, dtype=torch.float32)
    w_raw = z_w / torch.sqrt(chi2 / weight_df)
    w_target_std = 1.0 / math.sqrt(float(in_features))
    w = w_raw * (w_target_std / w_raw.std().clamp_min(1e-8))

    n_outliers = max(1, int(round(in_features * outlier_frac)))
    perm = torch.randperm(in_features, generator=gen)
    outlier_idx = perm[:n_outliers]
    ch_var = torch.ones(in_features, dtype=torch.float32)
    lo, hi = outlier_var_range
    u = torch.rand(n_outliers, generator=gen, dtype=torch.float32)
    ch_var[outlier_idx] = lo + (hi - lo) * u
    ch_std = torch.sqrt(ch_var)

    if act_rank_frac is None:
        x_cal = torch.randn((n_cal, in_features), generator=gen, dtype=torch.float32) * ch_std
        x_eval = (
            torch.randn((n_eval, in_features), generator=gen, dtype=torch.float32) * ch_std
        )
    else:
        if not (0.0 < act_rank_frac <= 1.0):
            raise ValueError(f"act_rank_frac must be in (0, 1], got {act_rank_frac}")
        rank = max(1, int(round(in_features * act_rank_frac)))
        basis = torch.randn((rank, in_features), generator=gen, dtype=torch.float32) / math.sqrt(
            float(rank)
        )
        z_cal = torch.randn((n_cal, rank), generator=gen, dtype=torch.float32)
        e_cal = (
            torch.randn((n_cal, in_features), generator=gen, dtype=torch.float32)
            * act_noise_std
        )
        z_eval = torch.randn((n_eval, rank), generator=gen, dtype=torch.float32)
        e_eval = (
            torch.randn((n_eval, in_features), generator=gen, dtype=torch.float32)
            * act_noise_std
        )
        x_cal = (z_cal @ basis + e_cal) * ch_std
        x_eval = (z_eval @ basis + e_eval) * ch_std

    return {
        "w": w,
        "x_cal": x_cal,
        "x_eval": x_eval,
        "outlier_idx": outlier_idx,
        "channel_std": ch_std,
    }


def compute_error_metrics(ref: torch.Tensor, approx: torch.Tensor) -> Dict[str, float]:
    """Compute SQNR (dB), relative L2 error, and MSE in float64."""
    rf = ref.reshape(-1).to(dtype=torch.float64)
    af = approx.reshape(-1).to(dtype=torch.float64)
    diff = rf - af
    sig_pow = float((rf * rf).sum().item())
    err_pow = float((diff * diff).sum().item())
    mse = err_pow / float(max(rf.numel(), 1))
    if err_pow == 0.0:
        return {"sqnr_db": float("inf"), "rel_l2_error": 0.0, "mse": 0.0}
    if sig_pow == 0.0:
        return {"sqnr_db": float("-inf"), "rel_l2_error": float("inf"), "mse": mse}
    sqnr_db = 10.0 * math.log10(sig_pow / err_pow)
    rel_l2 = math.sqrt(err_pow / sig_pow)
    return {"sqnr_db": sqnr_db, "rel_l2_error": rel_l2, "mse": mse}


def evaluate_method(
    method: MethodName,
    w: torch.Tensor,
    x_cal: torch.Tensor,
    x_eval: torch.Tensor,
    bits: int,
    group_size: int,
    **kwargs: Any,
) -> Dict[str, Any]:
    """Quantize ``w`` with ``method``, time quantization, and score on ``x_eval``."""
    dispatch: Dict[str, Callable[[], QuantizedWeight]] = {
        "rtn": lambda: quantize_rtn(w, bits=bits, group_size=group_size),
        "awq": lambda: quantize_awq(
            w, x_cal, bits=bits, group_size=group_size, **kwargs
        ),
        "gptq": lambda: quantize_gptq(
            w, x_cal, bits=bits, group_size=group_size, **kwargs
        ),
        "hqq": lambda: quantize_hqq(w, bits=bits, group_size=group_size, **kwargs),
    }
    if method not in dispatch:
        raise ValueError(f"Unknown quantization method: {method!r}")

    t0 = time.perf_counter()
    qw = dispatch[method]()
    quant_ms = (time.perf_counter() - t0) * 1000.0

    w_hat = dequantize_weight(qw)
    y_ref = F.linear(x_eval, w)
    y_hat = F.linear(x_eval, w_hat)

    w_metrics = compute_error_metrics(w, w_hat)
    y_metrics = compute_error_metrics(y_ref, y_hat)

    return {
        "method": method,
        "bits": bits,
        "group_size": group_size,
        "effective_bpw": qw.effective_bits_per_weight,
        "compression_vs_fp16": qw.compression_vs_fp16,
        "weight_sqnr_db": w_metrics["sqnr_db"],
        "output_sqnr_db": y_metrics["sqnr_db"],
        "output_rel_l2": y_metrics["rel_l2_error"],
        "quant_ms": quant_ms,
        "calibration_free": method in ("rtn", "hqq"),
    }


def estimate_weight_memory_gb(
    params_b: float, bits: int, group_size: int, scale_bits: int = 16, zero_bits: int = 16
) -> float:
    """Analytical decimal-GB weight footprint including group metadata."""
    bpw = float(bits) + float(scale_bits + zero_bits) / float(group_size)
    return params_b * 1e9 * (bpw / 8.0) / 1e9


def _pick_min_gpu_tier(weights_gb: float, headroom_ratio: float = 0.80) -> str:
    """Map weight-only GB to smallest illustrative single-GPU VRAM tier (analytical)."""
    tiers = (
        (12.0, "12 GB (RTX 4070-class)"),
        (24.0, "24 GB (RTX 4090-class)"),
        (48.0, "48 GB (L40S/A6000-class)"),
        (80.0, "80 GB (A100/H100 80GB)"),
        (141.0, "141 GB (H200 SXM)"),
        (192.0, "192 GB (GB200/B200)"),
    )
    for cap_gb, label in tiers:
        if weights_gb <= cap_gb * headroom_ratio:
            return label
    return ">192 GB (multi-GPU / offload)"


def run_benchmark(
    out_features: int = 512,
    in_features: int = 512,
    n_cal: int = 1024,
    n_eval: int = 512,
    bit_widths: Sequence[int] = (4, 3, 2),
    group_sizes: Sequence[int] = (128, 64),
    seed: int = 0,
) -> str:
    """Run CPU benchmark across RTN, AWQ, GPTQ, and HQQ and return markdown tables."""
    torch.set_num_threads(1)
    layer = generate_synthetic_layer(
        out_features=out_features,
        in_features=in_features,
        n_cal=n_cal,
        n_eval=n_eval,
        act_rank_frac=0.25,
        act_noise_std=0.25,
        seed=seed,
    )
    w = layer["w"]
    x_cal = layer["x_cal"]
    x_eval = layer["x_eval"]
    n_out = int(layer["outlier_idx"].numel())

    methods: Tuple[MethodName, ...] = ("rtn", "awq", "gptq", "hqq")
    rows = []
    for bits in bit_widths:
        for group_size in group_sizes:
            for method in methods:
                rows.append(
                    evaluate_method(
                        method=method,
                        w=w,
                        x_cal=x_cal,
                        x_eval=x_eval,
                        bits=bits,
                        group_size=group_size,
                    )
                )

    lines = [
        "### Synthetic Weight-Only Quantization Benchmark (CPU, 1 Thread)",
        "",
        "> **Scope note:** Measured on a synthetic PyTorch CPU linear layer "
        f"`Y = X @ W^T` with `W` shape `({out_features}, {in_features})` "
        f"(heavy-tailed Student-t `df=3.5`), `{n_cal}` calibration / `{n_eval}` "
        f"held-out evaluation tokens, correlated activations (rank "
        f"`{max(1, int(round(in_features * 0.25)))}` + noise `0.25`), and `{n_out}` "
        f"salient activation channels (`{100.0 * n_out / in_features:.2f}%`) at "
        "`10x-20x` variance. These are **not** full-LLM perplexity or GPU kernel "
        "latency measurements.",
        "> Effective bits/weight assume FP16 group scale + FP16 continuous zero-point "
        "(`+32 / group_size` bpw). AWQ per-channel scales are assumed fused into the "
        "preceding layer (`0` extra storage); GPTQ uses `act_order=True` (note: runtime "
        "kernels may incur a small `g_idx` index overhead if not permuted offline).",
        "",
        "| Method | Calib | Bits | Group | Eff. bpw | Weight SQNR (dB) | Output SQNR (dB) | Rel. L2 Out | Quant (ms) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for r in rows:
        calib_label = "No" if r["calibration_free"] else "Yes"
        lines.append(
            f"| `{r['method'].upper()}` | {calib_label} | {r['bits']} | {r['group_size']} "
            f"| {r['effective_bpw']:.2f} | {r['weight_sqnr_db']:.2f} "
            f"| {r['output_sqnr_db']:.2f} | {r['output_rel_l2']:.4f} | {r['quant_ms']:.1f} |"
        )

    # Diagnostic ablation: underdetermined isotropic calibration exposes GPTQ overfitting.
    iso_layer = generate_synthetic_layer(
        out_features=out_features,
        in_features=in_features,
        n_cal=max(1, in_features // 4),
        n_eval=n_eval,
        act_rank_frac=None,
        seed=seed,
    )
    lines.extend(
        [
            "",
            "### Calibration Regime Diagnostic: Isotropic & Underdetermined (W4, g=128)",
            "",
            f"> Same `W` shape `({out_features}, {in_features})`, independent Gaussian "
            f"channels with `10x-20x` outlier variance, and underdetermined calibration "
            f"`n_cal={iso_layer['x_cal'].shape[0]} < in_features={in_features}`. "
            "Empirical off-diagonal Hessian entries are sampling noise, causing GPTQ to "
            "overfit `X_cal` while calibration-free `HQQ` and low-DOF `AWQ` generalize.",
            "",
            "| Method | Weight SQNR (dB) | Calib Out SQNR (dB) | Eval Out SQNR (dB) | Eval Rel. L2 |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    y_cal_iso = F.linear(iso_layer["x_cal"], iso_layer["w"])
    y_eval_iso = F.linear(iso_layer["x_eval"], iso_layer["w"])
    for method in methods:
        qw = (
            quantize_rtn(iso_layer["w"], bits=4, group_size=128)
            if method == "rtn"
            else quantize_awq(iso_layer["w"], iso_layer["x_cal"], bits=4, group_size=128)
            if method == "awq"
            else quantize_gptq(iso_layer["w"], iso_layer["x_cal"], bits=4, group_size=128)
            if method == "gptq"
            else quantize_hqq(iso_layer["w"], bits=4, group_size=128)
        )
        wh = dequantize_weight(qw)
        mw = compute_error_metrics(iso_layer["w"], wh)["sqnr_db"]
        mc = compute_error_metrics(y_cal_iso, F.linear(iso_layer["x_cal"], wh))["sqnr_db"]
        me = compute_error_metrics(y_eval_iso, F.linear(iso_layer["x_eval"], wh))
        lines.append(
            f"| `{method.upper()}` | {mw:.2f} | {mc:.2f} | {me['sqnr_db']:.2f} "
            f"| {me['rel_l2_error']:.4f} |"
        )

    # Analytical memory-footprint and GPU-tier table (explicitly labeled).
    lines.extend(
        [
            "",
            "### Analytical Weight Footprint & Minimum Single-GPU Tier",
            "",
            "> **Analytical simulation, not hardware measurement.** Decimal GB = "
            "`params_B * effective_bpw / 8` (weights + FP16 scale/zero metadata only; "
            "excludes KV cache, activations, and runtime workspace). Tier selection "
            "reserves 20% VRAM headroom (80% weight budget).",
            "",
            "| Format | Eff. bpw | Ratio vs FP16 | 8B Weights (GB) | 32B Weights (GB) | 70B Weights (GB) | Min Tier (70B, 80% budget) |",
            "|---|---:|---:|---:|---:|---:|---|",
            f"| FP16/BF16 | 16.00 | 1.00x | {8.0 * 2:.1f} | {32.0 * 2:.1f} | {70.0 * 2:.1f} | {_pick_min_gpu_tier(70.0 * 2)} |",
        ]
    )

    for bits in (4, 3, 2):
        for g in (128, 64):
            bpw = float(bits) + 32.0 / float(g)
            ratio = 16.0 / bpw
            gb_8 = estimate_weight_memory_gb(8.0, bits, g)
            gb_32 = estimate_weight_memory_gb(32.0, bits, g)
            gb_70 = estimate_weight_memory_gb(70.0, bits, g)
            lines.append(
                f"| W{bits} (g={g}) | {bpw:.2f} | {ratio:.2f}x "
                f"| {gb_8:.2f} | {gb_32:.2f} | {gb_70:.2f} | {_pick_min_gpu_tier(gb_70)} |"
            )

    return "\n".join(lines)
