"""Randomized Hadamard rotation preprocessing (QuaRot / SpinQuant-style).

Implements an orthonormal Fast Walsh-Hadamard Transform (FWHT), explicit
randomized orthogonal Hadamard matrices ``Q = H @ diag(s)`` with Rademacher
signs ``s in {-1, +1}^d``, and row-major rotation helpers that preserve linear
layer outputs identically up to floating-point rounding.

Reuses the weight-only quantizers from ``inference_frontier.weight_quant``
(``RTN``, ``GPTQ``) and the Blackwell/OCP 4-bit microscaling quantizers from
``inference_frontier.nvfp4`` (``NVFP4``, ``MXFP4``, ``MixFP4``) to evaluate
quantization WITH vs. WITHOUT Hadamard rotation preprocessing.

Note on scope:
    All benchmarks in this module measure a synthetic PyTorch CPU linear layer
    ``Y = X @ W^T`` (not full-LLM perplexity or physical GPU kernel latency).
    CPU wall-clock timings for eager FWHT reflect Python dispatch overhead and
    are explicitly separated from analytical FLOP ratios.
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Literal, Sequence, Tuple

import torch
import torch.nn.functional as F

from inference_frontier.nvfp4 import (
    dequantize_mixfp4,
    dequantize_mxfp4,
    dequantize_nvfp4,
    quantize_mixfp4,
    quantize_mxfp4,
    quantize_nvfp4,
)
from inference_frontier.weight_quant import (
    compute_error_metrics,
    dequantize_weight,
    generate_synthetic_layer,
    quantize_gptq,
    quantize_rtn,
)

DEFAULT_ROTATION_SEED: int = 42
RotationMethod = Literal["rtn", "gptq", "nvfp4", "mxfp4", "mixfp4"]


def is_power_of_two(n: int) -> bool:
    """Return True if ``n`` is a positive power of two."""
    return n > 0 and (n & (n - 1)) == 0


def make_rademacher_signs(
    dim: int,
    seed: int = DEFAULT_ROTATION_SEED,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Generate a deterministic ``{-1, +1}`` Rademacher sign vector of length ``dim``."""
    if not is_power_of_two(dim):
        raise ValueError(f"dim must be a positive power of 2, got {dim}")
    gen = torch.Generator(device="cpu").manual_seed(seed)
    bits = torch.randint(0, 2, (dim,), generator=gen)
    return (bits.to(dtype=torch.float32) * 2.0 - 1.0).to(device=device, dtype=dtype)


def fwht(x: torch.Tensor) -> torch.Tensor:
    """Orthonormal Fast Walsh-Hadamard Transform along the last dimension.

    Computes ``x @ H_d`` where ``H_d = H_d^T`` is the normalized Sylvester
    Walsh-Hadamard matrix (``H_d^2 = I``). Preserves ``float64`` precision when
    given ``float64`` inputs; computes in ``float32`` for lower-precision floats
    and casts back to ``x.dtype``.
    """
    if x.ndim == 0:
        raise ValueError("Input tensor must have at least 1 dimension")
    dim = x.shape[-1]
    if not is_power_of_two(dim):
        raise ValueError(f"Last dimension must be a positive power of 2, got {dim}")

    orig_dtype = x.dtype
    work_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
    orig_shape = x.shape

    out = x.to(dtype=work_dtype).reshape(-1, dim).contiguous()
    h = 1
    while h < dim:
        out = out.view(-1, dim // (2 * h), 2, h)
        a = out[:, :, 0, :]
        b = out[:, :, 1, :]
        out = torch.cat((a + b, a - b), dim=2).reshape(-1, dim)
        h *= 2
    out = out / math.sqrt(float(dim))
    return out.view(orig_shape).to(dtype=orig_dtype)


def hadamard_matrix(
    dim: int,
    dtype: torch.dtype = torch.float64,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Build the explicit normalized Sylvester Walsh-Hadamard matrix ``H``."""
    if not is_power_of_two(dim):
        raise ValueError(f"dim must be a positive power of 2, got {dim}")
    eye = torch.eye(dim, dtype=dtype, device=device)
    return fwht(eye)


def build_hadamard_rotation(
    dim: int,
    signs: torch.Tensor | None = None,
    seed: int = DEFAULT_ROTATION_SEED,
    dtype: torch.dtype = torch.float64,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Build the explicit randomized orthogonal matrix ``Q = H @ diag(s)``.

    Satisfies ``Q^T @ Q = Q @ Q^T = I`` for ``s in {-1, +1}^dim``.
    """
    if signs is None:
        s = make_rademacher_signs(dim, seed=seed, device=device, dtype=dtype)
    else:
        if signs.ndim != 1 or signs.shape[0] != dim:
            raise ValueError(
                f"signs must be 1D of length {dim}, got shape {tuple(signs.shape)}"
            )
        s = signs.to(device=device, dtype=dtype)
    h = hadamard_matrix(dim, dtype=dtype, device=device)
    return h * s.unsqueeze(0)


def apply_hadamard_rotation(x: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    """Apply input-side randomized Hadamard rotation ``x @ Q^T = fwht(x * s)``.

    Equivalently applies ``Q = H @ diag(s)`` to each row vector viewed as a
    column vector (``v -> H (s * v)``), matching QuaRot's convention so that
    Rademacher signs randomize channels before Walsh-Hadamard mixing and break
    alignment with Walsh basis vectors (e.g. constant vectors).
    """
    if x.ndim == 0 or signs.ndim != 1 or signs.shape[0] != x.shape[-1]:
        raise ValueError(
            f"Expected 1D signs matching last dim of x ({x.shape[-1] if x.ndim else None}), "
            f"got x={tuple(x.shape)}, signs={tuple(signs.shape)}"
        )
    orig_dtype = x.dtype
    work_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
    s = signs.to(device=x.device, dtype=work_dtype)
    return fwht(x.to(dtype=work_dtype) * s).to(dtype=orig_dtype)


def unrotate_hadamard(y: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    """Exact inverse of ``apply_hadamard_rotation``: ``y @ Q = fwht(y) * s``."""
    if y.ndim == 0 or signs.ndim != 1 or signs.shape[0] != y.shape[-1]:
        raise ValueError(
            f"Expected 1D signs matching last dim of y ({y.shape[-1] if y.ndim else None}), "
            f"got y={tuple(y.shape)}, signs={tuple(signs.shape)}"
        )
    orig_dtype = y.dtype
    work_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
    s = signs.to(device=y.device, dtype=work_dtype)
    return (fwht(y.to(dtype=work_dtype)) * s).to(dtype=orig_dtype)


def apply_hadamard_q_right(x: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    """Apply ``x @ Q = fwht(x) * s`` directly on the right for ``Q = H @ diag(s)``.

    Note that unlike ``apply_hadamard_rotation`` (``x @ Q^T``), signs are
    applied after ``H`` and therefore only flip output signs without breaking
    Walsh-aligned input patterns. Provided to verify ``(X Q) @ (W Q)^T = X @ W^T``
    directly against ``build_hadamard_rotation``.
    """
    return unrotate_hadamard(x, signs)


def compute_distribution_stats(t: torch.Tensor) -> Dict[str, float]:
    """Compute kurtosis (Pearson, Gaussian=3), excess kurtosis, and crest factor."""
    xf = t.reshape(-1).to(dtype=torch.float64)
    mu = xf.mean()
    centered = xf - mu
    var = (centered * centered).mean()
    if float(var.item()) <= 1e-30:
        kurt = float("nan")
        excess_kurt = float("nan")
    else:
        kurt = float(((centered**4).mean() / (var * var)).item())
        excess_kurt = kurt - 3.0

    rms = float(torch.sqrt((xf * xf).mean()).item())
    max_abs = float(xf.abs().max().item()) if xf.numel() > 0 else 0.0
    crest = max_abs / rms if rms > 1e-30 else 0.0

    if t.ndim >= 2:
        rows = t.reshape(-1, t.shape[-1]).to(dtype=torch.float64)
        r_mu = rows.mean(dim=-1, keepdim=True)
        r_c = rows - r_mu
        r_var = (r_c * r_c).mean(dim=-1)
        valid = r_var > 1e-30
        if valid.any():
            r_kurt = (r_c[valid] ** 4).mean(dim=-1) / (r_var[valid] * r_var[valid])
            mean_row_kurt = float(r_kurt.mean().item())
        else:
            mean_row_kurt = float("nan")
    else:
        mean_row_kurt = kurt

    return {
        "kurtosis": kurt,
        "excess_kurtosis": excess_kurt,
        "mean_row_kurtosis": mean_row_kurt,
        "crest_factor": crest,
        "max_abs": max_abs,
        "rms": rms,
    }


def verify_orthogonality_invariance(
    dim: int = 512,
    n_tokens: int = 64,
    out_features: int = 128,
    seed: int = DEFAULT_ROTATION_SEED,
) -> Dict[str, float]:
    """Verify orthogonality of ``Q = H @ diag(s)`` and linear-layer invariance."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    x64 = torch.randn((n_tokens, dim), generator=gen, dtype=torch.float64)
    w64 = torch.randn((out_features, dim), generator=gen, dtype=torch.float64)
    s64 = make_rademacher_signs(dim, seed=seed, dtype=torch.float64)

    q64 = build_hadamard_rotation(dim, signs=s64, dtype=torch.float64)
    eye = torch.eye(dim, dtype=torch.float64)
    qt_q_err = float((q64.T @ q64 - eye).abs().max().item())
    q_qt_err = float((q64 @ q64.T - eye).abs().max().item())

    y_ref64 = x64 @ w64.T
    y_norm64 = float(torch.linalg.norm(y_ref64).item())

    # Direct right multiplication by Q = H @ diag(s): (X @ Q) @ (W @ Q)^T == X @ W^T.
    xq_r = apply_hadamard_q_right(x64, s64)
    wq_r = apply_hadamard_q_right(w64, s64)
    y_q_right = xq_r @ wq_r.T
    y_q_right_explicit = (x64 @ q64) @ (w64 @ q64).T
    inv_right_f64 = float(torch.linalg.norm(y_q_right - y_ref64).item()) / y_norm64
    inv_right_exp_f64 = (
        float(torch.linalg.norm(y_q_right_explicit - y_ref64).item()) / y_norm64
    )

    # Input-side rotation: (X @ Q^T) @ (W @ Q^T)^T == X @ W^T (fwht(X * s)).
    xr64 = apply_hadamard_rotation(x64, s64)
    wr64 = apply_hadamard_rotation(w64, s64)
    y_row64 = xr64 @ wr64.T
    inv_row_f64 = float(torch.linalg.norm(y_row64 - y_ref64).item()) / y_norm64

    xq_exp64 = x64 @ q64.T
    fwht_vs_exp_f64 = float(
        torch.linalg.norm(xr64 - xq_exp64).item() / torch.linalg.norm(xq_exp64).item()
    )
    x_rec64 = unrotate_hadamard(xr64, s64)
    roundtrip_f64 = float(
        torch.linalg.norm(x_rec64 - x64).item() / torch.linalg.norm(x64).item()
    )

    # Float32 precision check (deployment / simulation dtype).
    x32 = x64.to(dtype=torch.float32)
    w32 = w64.to(dtype=torch.float32)
    s32 = s64.to(dtype=torch.float32)
    y_ref32 = x32 @ w32.T
    y_row32 = apply_hadamard_rotation(x32, s32) @ apply_hadamard_rotation(w32, s32).T
    inv_row_f32 = float(
        (torch.linalg.norm(y_row32 - y_ref32) / torch.linalg.norm(y_ref32)).item()
    )

    return {
        "qt_q_max_err_f64": qt_q_err,
        "q_qt_max_err_f64": q_qt_err,
        "invariance_rel_l2_right_f64": inv_right_f64,
        "invariance_rel_l2_right_explicit_f64": inv_right_exp_f64,
        "invariance_rel_l2_row_f64": inv_row_f64,
        "fwht_vs_explicit_rel_l2_f64": fwht_vs_exp_f64,
        "roundtrip_rel_l2_f64": roundtrip_f64,
        "invariance_rel_l2_row_f32": inv_row_f32,
    }


def _quantize_and_dequantize(
    w: torch.Tensor,
    method: RotationMethod,
    bits: int,
    group_size: int,
    x_cal: torch.Tensor | None = None,
    act_order: bool = True,
) -> Tuple[torch.Tensor, float, float | None]:
    """Dispatch to reused quantizers in weight_quant.py and nvfp4.py.

    Returns ``(dequantized_tensor, effective_bpw, int4_fraction_or_none)``.
    """
    if method == "rtn":
        qw = quantize_rtn(w, bits=bits, group_size=group_size)
        return dequantize_weight(qw), qw.effective_bits_per_weight, None
    if method == "gptq":
        if x_cal is None:
            raise ValueError("x_cal is required for GPTQ quantization")
        qw = quantize_gptq(
            w, x_cal, bits=bits, group_size=group_size, act_order=act_order
        )
        return dequantize_weight(qw), qw.effective_bits_per_weight, None
    if method == "nvfp4":
        if bits != 4:
            raise ValueError(f"NVFP4 is a fixed 4-bit E2M1 format, got bits={bits}")
        q_nv = quantize_nvfp4(w, block_size=group_size)
        return dequantize_nvfp4(q_nv), q_nv.bits_per_element, None
    if method == "mxfp4":
        if bits != 4:
            raise ValueError(f"MXFP4 is a fixed 4-bit E2M1 format, got bits={bits}")
        q_mx = quantize_mxfp4(w, block_size=group_size)
        return dequantize_mxfp4(q_mx), q_mx.bits_per_element, None
    if method == "mixfp4":
        if bits != 4:
            raise ValueError(f"MixFP4 is a fixed 4-bit format, got bits={bits}")
        q_mix = quantize_mixfp4(w, block_size=group_size)
        return dequantize_mixfp4(q_mix), q_mix.bits_per_element, q_mix.int4_fraction
    raise ValueError(f"Unknown method: {method!r}")


def evaluate_rotation_comparison(
    method: RotationMethod,
    w: torch.Tensor,
    x_cal: torch.Tensor,
    x_eval: torch.Tensor,
    bits: int,
    group_size: int,
    signs: torch.Tensor,
    rotate: bool,
    quantize_activations: bool = False,
    act_order: bool = True,
) -> Dict[str, Any]:
    """Evaluate a quantization method with or without randomized Hadamard rotation."""
    y_ref = F.linear(x_eval, w)

    if rotate:
        w_q_in = apply_hadamard_rotation(w, signs)
        x_cal_q_in = apply_hadamard_rotation(x_cal, signs)
        x_eval_in = apply_hadamard_rotation(x_eval, signs)
    else:
        w_q_in = w
        x_cal_q_in = x_cal
        x_eval_in = x_eval

    t0 = time.perf_counter()
    w_hat_space, eff_bpw, int4_frac = _quantize_and_dequantize(
        w_q_in,
        method=method,
        bits=bits,
        group_size=group_size,
        x_cal=x_cal_q_in,
        act_order=act_order,
    )
    quant_ms = (time.perf_counter() - t0) * 1000.0

    # Because Q is orthogonal, ||W - unrotate(W_r_hat)||_F == ||W_r - W_r_hat||_F.
    w_hat_orig = unrotate_hadamard(w_hat_space, signs) if rotate else w_hat_space
    w_metrics = compute_error_metrics(w, w_hat_orig)

    act_sqnr_db: float | None = None
    if quantize_activations:
        act_method: RotationMethod = "rtn" if method == "gptq" else method
        x_hat_in, _, _ = _quantize_and_dequantize(
            x_eval_in,
            method=act_method,
            bits=bits,
            group_size=group_size,
            x_cal=None,
        )
        act_sqnr_db = compute_error_metrics(x_eval_in, x_hat_in)["sqnr_db"]
        y_hat = F.linear(x_hat_in, w_hat_space)
    else:
        y_hat = F.linear(x_eval_in, w_hat_space)

    y_metrics = compute_error_metrics(y_ref, y_hat)

    return {
        "method": method,
        "bits": bits,
        "group_size": group_size,
        "rotate": rotate,
        "quantize_activations": quantize_activations,
        "act_order": act_order,
        "effective_bpw": eff_bpw,
        "int4_fraction": int4_frac,
        "weight_sqnr_db": w_metrics["sqnr_db"],
        "act_sqnr_db": act_sqnr_db,
        "output_sqnr_db": y_metrics["sqnr_db"],
        "output_rel_l2": y_metrics["rel_l2_error"],
        "quant_ms": quant_ms,
    }


def measure_fwht_overhead(
    batch_sizes: Sequence[int] = (1, 16, 128, 512),
    in_features: int = 512,
    out_features: int = 512,
    seed: int = DEFAULT_ROTATION_SEED,
    warmup: int = 5,
    repeats: int = 30,
) -> List[Dict[str, float]]:
    """Measure eager CPU PyTorch FWHT wall-clock time vs. ``F.linear`` and FLOP ratio."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    w = torch.randn((out_features, in_features), generator=gen, dtype=torch.float32) / math.sqrt(
        float(in_features)
    )
    signs = make_rademacher_signs(in_features, seed=seed, dtype=torch.float32)
    analytical_flop_pct = (
        100.0 * math.log2(float(in_features)) / (2.0 * float(out_features))
    )

    results: List[Dict[str, float]] = []
    for n_tok in batch_sizes:
        x = torch.randn((n_tok, in_features), generator=gen, dtype=torch.float32)
        iters = repeats if n_tok <= 128 else max(10, repeats // 2)
        for _ in range(warmup):
            _ = apply_hadamard_rotation(x, signs)
            _ = F.linear(x, w)

        t0 = time.perf_counter()
        for _ in range(iters):
            _ = apply_hadamard_rotation(x, signs)
        fwht_ms = (time.perf_counter() - t0) * 1000.0 / float(iters)

        t0 = time.perf_counter()
        for _ in range(iters):
            _ = F.linear(x, w)
        linear_ms = (time.perf_counter() - t0) * 1000.0 / float(iters)

        results.append(
            {
                "n_tokens": float(n_tok),
                "fwht_ms": fwht_ms,
                "linear_ms": linear_ms,
                "cpu_eager_ratio_pct": (100.0 * fwht_ms / linear_ms) if linear_ms > 0 else 0.0,
                "analytical_flop_pct": analytical_flop_pct,
            }
        )
    return results


def run_benchmark(
    out_features: int = 512,
    in_features: int = 512,
    n_cal: int = 1024,
    n_eval: int = 512,
    seed: int = 0,
    rotation_seed: int = DEFAULT_ROTATION_SEED,
) -> str:
    """Run CPU benchmark comparing quantization WITH vs. WITHOUT Hadamard rotation.

    Returns clean markdown tables using ``### `` headings (never ``## ``).
    """
    torch.set_num_threads(1)
    if not is_power_of_two(in_features):
        raise ValueError(
            f"in_features must be a power of 2 for FWHT benchmark, got {in_features}"
        )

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
    signs = make_rademacher_signs(in_features, seed=rotation_seed, dtype=torch.float32)

    ortho = verify_orthogonality_invariance(
        dim=in_features,
        n_tokens=min(64, n_eval),
        out_features=min(128, out_features),
        seed=rotation_seed,
    )

    # Distribution stats before vs. after rotation.
    w_rot = apply_hadamard_rotation(w, signs)
    x_rot = apply_hadamard_rotation(x_eval, signs)
    ones = torch.ones((1, in_features), dtype=torch.float32)
    ones_right = apply_hadamard_q_right(ones, signs)
    ones_row = apply_hadamard_rotation(ones, signs)

    w_stats = compute_distribution_stats(w)
    wr_stats = compute_distribution_stats(w_rot)
    x_stats = compute_distribution_stats(x_eval)
    xr_stats = compute_distribution_stats(x_rot)
    ones_stats = compute_distribution_stats(ones)
    ones_right_stats = compute_distribution_stats(ones_right)
    ones_row_stats = compute_distribution_stats(ones_row)

    lines: List[str] = [
        "### Synthetic Hadamard Rotation Benchmark (CPU, 1 Thread)",
        "",
        "> **Scope note:** Measured on a synthetic PyTorch CPU linear layer "
        f"`Y = X @ W^T` with `W` shape `({out_features}, {in_features})` "
        f"(heavy-tailed Student-t `df=3.5`), `{n_cal}` calibration / `{n_eval}` "
        f"held-out evaluation tokens, correlated activations (rank "
        f"`{max(1, int(round(in_features * 0.25)))}` + noise `0.25`), and `{n_out}` "
        f"salient activation channels (`{100.0 * n_out / in_features:.2f}%`) at "
        "`10x-20x` variance. Randomized Hadamard rotation uses "
        f"`Q = H @ diag(s)` (`seed={rotation_seed}`). These are **not** full-LLM "
        "perplexity or physical GPU kernel latency measurements.",
        "> `RTN` and `GPTQ` reuse `weight_quant.py` (`group_size=128`, FP16 scale + "
        "FP16 continuous zero-point, `act_order=True` for GPTQ). `NVFP4` "
        "(`block_size=16`, FP8 E4M3 + FP32 tensor scale) and `MXFP4` (`block_size=32`, "
        "power-of-two E8M0 scale) reuse `nvfp4.py` and are fixed 4-bit `E2M1` "
        "formats (no 3-bit or 2-bit variant exists in OCP MX v1.0 or Blackwell).",
        "",
        "### Orthogonality and Linear-Layer Invariance Check",
        "",
        "| Check | Dtype | Error |",
        "|---|---|---:|",
        f"| `max |Q^T Q - I|` | float64 | `{ortho['qt_q_max_err_f64']:.2e}` |",
        f"| `max |Q Q^T - I|` | float64 | `{ortho['q_qt_max_err_f64']:.2e}` |",
        f"| `||(X Q)(W Q)^T - X W^T||_F / ||X W^T||_F` (FWHT) | float64 | `{ortho['invariance_rel_l2_right_f64']:.2e}` |",
        f"| `||(X Q)(W Q)^T - X W^T||_F / ||X W^T||_F` (explicit `Q`) | float64 | `{ortho['invariance_rel_l2_right_explicit_f64']:.2e}` |",
        f"| `||(X Q^T)(W Q^T)^T - X W^T||_F / ||X W^T||_F` (`fwht(X*s)`) | float64 | `{ortho['invariance_rel_l2_row_f64']:.2e}` |",
        f"| `||fwht(X*s) - X Q^T||_F / ||X Q^T||_F` | float64 | `{ortho['fwht_vs_explicit_rel_l2_f64']:.2e}` |",
        f"| `||unrotate(rotate(X)) - X||_F / ||X||_F` | float64 | `{ortho['roundtrip_rel_l2_f64']:.2e}` |",
        f"| `||(X Q^T)(W Q^T)^T - X W^T||_F / ||X W^T||_F` (`fwht(X*s)`) | float32 | `{ortho['invariance_rel_l2_row_f32']:.2e}` |",
        "",
        "### Distribution Statistics Before vs. After Rotation",
        "",
        "> Pearson kurtosis (`Gaussian = 3.0`), excess kurtosis (`Gaussian = 0.0`), "
        "and crest factor (`max |x| / RMS`). The constant all-ones check illustrates "
        "why input-side sign flipping (`x @ Q^T = fwht(x * s)`) is required to break "
        "alignment with Walsh basis vectors, whereas post-`H` signing (`x @ Q = fwht(x) * s`) does not.",
        "",
        "| Tensor | Stage | Kurtosis (Gauss=3) | Excess Kurtosis | Mean Row Kurt. | Crest Factor |",
        "|---|---|---:|---:|---:|---:|",
        f"| `W` | Raw | {w_stats['kurtosis']:.2f} | {w_stats['excess_kurtosis']:.2f} | {w_stats['mean_row_kurtosis']:.2f} | {w_stats['crest_factor']:.2f} |",
        f"| `W` | Rotated (`fwht(W*s)`) | {wr_stats['kurtosis']:.2f} | {wr_stats['excess_kurtosis']:.2f} | {wr_stats['mean_row_kurtosis']:.2f} | {wr_stats['crest_factor']:.2f} |",
        f"| `X_eval` | Raw | {x_stats['kurtosis']:.2f} | {x_stats['excess_kurtosis']:.2f} | {x_stats['mean_row_kurtosis']:.2f} | {x_stats['crest_factor']:.2f} |",
        f"| `X_eval` | Rotated (`fwht(X*s)`) | {xr_stats['kurtosis']:.2f} | {xr_stats['excess_kurtosis']:.2f} | {xr_stats['mean_row_kurtosis']:.2f} | {xr_stats['crest_factor']:.2f} |",
        f"| `ones(1, {in_features})` | Raw | N/A (const) | N/A (const) | N/A (const) | {ones_stats['crest_factor']:.2f} |",
        f"| `ones(1, {in_features})` | `fwht(x)*s` (`x @ Q`) | {ones_right_stats['kurtosis']:.2f} | {ones_right_stats['excess_kurtosis']:.2f} | {ones_right_stats['mean_row_kurtosis']:.2f} | {ones_right_stats['crest_factor']:.2f} |",
        f"| `ones(1, {in_features})` | `fwht(x*s)` (`x @ Q^T`) | {ones_row_stats['kurtosis']:.2f} | {ones_row_stats['excess_kurtosis']:.2f} | {ones_row_stats['mean_row_kurtosis']:.2f} | {ones_row_stats['crest_factor']:.2f} |",
        "",
        "### Weight-Only Quantization: Baseline vs. Randomized Hadamard Rotation",
        "",
        "| Method | Bits | Group | Eff. bpw | Weight SQNR (dB): Raw -> Rot | Output SQNR (dB): Raw -> Rot | Delta Out (dB) | Rel. L2 Out: Raw -> Rot | Quant ms (Raw / Rot) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    wo_specs: Sequence[Tuple[RotationMethod, int, int]] = (
        ("rtn", 4, 128),
        ("gptq", 4, 128),
        ("nvfp4", 4, 16),
        ("mxfp4", 4, 32),
        ("rtn", 3, 128),
        ("gptq", 3, 128),
        ("rtn", 2, 128),
        ("gptq", 2, 128),
    )
    for method, bits, group_size in wo_specs:
        r0 = evaluate_rotation_comparison(
            method, w, x_cal, x_eval, bits, group_size, signs, rotate=False
        )
        r1 = evaluate_rotation_comparison(
            method, w, x_cal, x_eval, bits, group_size, signs, rotate=True
        )
        delta_y = r1["output_sqnr_db"] - r0["output_sqnr_db"]
        lines.append(
            f"| `{method.upper()}` | {bits} | {group_size} | {r0['effective_bpw']:.2f} "
            f"| {r0['weight_sqnr_db']:.2f} -> {r1['weight_sqnr_db']:.2f} "
            f"| {r0['output_sqnr_db']:.2f} -> {r1['output_sqnr_db']:.2f} "
            f"| {delta_y:+.2f} "
            f"| {r0['output_rel_l2']:.4f} -> {r1['output_rel_l2']:.4f} "
            f"| {r0['quant_ms']:.1f} / {r1['quant_ms']:.1f} |"
        )

    lines.extend(
        [
            "",
            "### Joint Weight + Activation Quantization: Baseline vs. Rotation",
            "",
            "> Both `W` and `X_eval` are quantized (for `GPTQ`, weights use GPTQ while "
            "`X_eval` uses `RTN` at the same bitwidth and `group_size=128`). "
            "`NVFP4` (`bs=16`) and `MXFP4` (`bs=32`) are evaluated at 4-bit (`W4A4`) only.",
            "",
            "| Method | Mode | Group | Act SQNR (dB): Raw -> Rot | Weight SQNR (dB): Raw -> Rot | Output SQNR (dB): Raw -> Rot | Delta Out (dB) |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )

    wa_specs: Sequence[Tuple[RotationMethod, int, int, str]] = (
        ("rtn", 4, 128, "W4A4"),
        ("gptq", 4, 128, "W4A4 (GPTQ+RTN-A)"),
        ("nvfp4", 4, 16, "W4A4"),
        ("mxfp4", 4, 32, "W4A4"),
        ("rtn", 3, 128, "W3A3"),
        ("rtn", 2, 128, "W2A2"),
    )
    for method, bits, group_size, mode in wa_specs:
        r0 = evaluate_rotation_comparison(
            method,
            w,
            x_cal,
            x_eval,
            bits,
            group_size,
            signs,
            rotate=False,
            quantize_activations=True,
        )
        r1 = evaluate_rotation_comparison(
            method,
            w,
            x_cal,
            x_eval,
            bits,
            group_size,
            signs,
            rotate=True,
            quantize_activations=True,
        )
        delta_y = r1["output_sqnr_db"] - r0["output_sqnr_db"]
        lines.append(
            f"| `{method.upper()}` | {mode} | {group_size} "
            f"| {r0['act_sqnr_db']:.2f} -> {r1['act_sqnr_db']:.2f} "
            f"| {r0['weight_sqnr_db']:.2f} -> {r1['weight_sqnr_db']:.2f} "
            f"| {r0['output_sqnr_db']:.2f} -> {r1['output_sqnr_db']:.2f} "
            f"| {delta_y:+.2f} |"
        )

    # Diagnostic ablation: why NVFP4 (bs=16) vs MXFP4 (bs=32) vs MixFP4 respond differently.
    lines.extend(
        [
            "",
            "### Microscaling Block-Size, Codebook, and GPTQ `act_order` Diagnostics (4-bit, Weight-Only)",
            "",
            "| Config | Block/Group | Weight SQNR (dB): Raw -> Rot | Output SQNR (dB): Raw -> Rot | Delta Out (dB) | Note |",
            "|---|---:|---:|---:|---:|---|",
        ]
    )
    for bs in (16, 32, 64, 128):
        r0 = evaluate_rotation_comparison("nvfp4", w, x_cal, x_eval, 4, bs, signs, rotate=False)
        r1 = evaluate_rotation_comparison("nvfp4", w, x_cal, x_eval, 4, bs, signs, rotate=True)
        delta_y = r1["output_sqnr_db"] - r0["output_sqnr_db"]
        note = "FP8 E4M3 + E2M1" if bs == 16 else "non-standard NVFP4 block"
        lines.append(
            f"| `NVFP4` | {bs} | {r0['weight_sqnr_db']:.2f} -> {r1['weight_sqnr_db']:.2f} "
            f"| {r0['output_sqnr_db']:.2f} -> {r1['output_sqnr_db']:.2f} | {delta_y:+.2f} | {note} |"
        )
    mx0 = evaluate_rotation_comparison("mixfp4", w, x_cal, x_eval, 4, 16, signs, rotate=False)
    mx1 = evaluate_rotation_comparison("mixfp4", w, x_cal, x_eval, 4, 16, signs, rotate=True)
    lines.append(
        f"| `MIXFP4` | 16 | {mx0['weight_sqnr_db']:.2f} -> {mx1['weight_sqnr_db']:.2f} "
        f"| {mx0['output_sqnr_db']:.2f} -> {mx1['output_sqnr_db']:.2f} "
        f"| {mx1['output_sqnr_db'] - mx0['output_sqnr_db']:+.2f} "
        f"| INT4 blocks: {100.0 * mx0['int4_fraction']:.1f}% -> {100.0 * mx1['int4_fraction']:.1f}% |"
    )
    for ao in (True, False):
        g0 = evaluate_rotation_comparison(
            "gptq", w, x_cal, x_eval, 4, 128, signs, rotate=False, act_order=ao
        )
        g1 = evaluate_rotation_comparison(
            "gptq", w, x_cal, x_eval, 4, 128, signs, rotate=True, act_order=ao
        )
        lines.append(
            f"| `GPTQ` (`act_order={ao}`) | 128 "
            f"| {g0['weight_sqnr_db']:.2f} -> {g1['weight_sqnr_db']:.2f} "
            f"| {g0['output_sqnr_db']:.2f} -> {g1['output_sqnr_db']:.2f} "
            f"| {g1['output_sqnr_db'] - g0['output_sqnr_db']:+.2f} "
            f"| {'descending diag(H)' if ao else 'no g_idx permutation'} |"
        )

    # FWHT overhead table.
    fwht_rows = measure_fwht_overhead(
        batch_sizes=(1, 16, 128, n_eval),
        in_features=in_features,
        out_features=out_features,
        seed=rotation_seed,
    )
    lines.extend(
        [
            "",
            "### FWHT Rotation Overhead vs. Linear Layer (CPU Eager Reference, 1 Thread)",
            "",
            "> **Analytical vs. eager CPU note:** Offline weight rotation `fwht(W * s)` "
            "is precomputed once before serving (`0` runtime cost). Online activation "
            "FWHT adds `N * d * log2(d)` additions/subtractions versus `2 * N * d * d_out` "
            "FLOPs for the GEMM (`analytical_flop_pct`). Measured eager PyTorch CPU times "
            "are dominated by `log2(d)` kernel/tensor-allocation dispatches and do **not** "
            "represent fused CUDA/SIMD FWHT latency.",
            "",
            "| Tokens (`N`) | FWHT (ms) | `F.linear` (ms) | Eager CPU Ratio (%) | Analytical FLOP Ratio (%) |",
            "|---:|---:|---:|---:|---:|",
        ]
    )
    for row in fwht_rows:
        lines.append(
            f"| {int(row['n_tokens'])} | {row['fwht_ms']:.3f} | {row['linear_ms']:.3f} "
            f"| {row['cpu_eager_ratio_pct']:.1f}% | {row['analytical_flop_pct']:.2f}% |"
        )

    return "\n".join(lines)
