"""Head-to-head synthetic linear layer comparison: weight-only INT4 vs. microscaling FP4.

Compares seven 4-bit-class formats at ~4.25-4.56 effective bits/weight on the
same synthetic linear layer ``Y = X @ W^T`` across three data regimes:

- Weight-only PTQ (reusing ``inference_frontier.weight_quant`` exactly):
  - ``RTN``: groupwise asymmetric min-max round-to-nearest (calibration-free)
  - ``AWQ`` (arXiv:2306.00978): activation-aware per-channel scaling
  - ``GPTQ`` (arXiv:2210.17323): blocked Cholesky OBS error compensation (``act_order=True``)
  - ``HQQ`` (Badri & Shaji, 2023): calibration-free L_0.7 half-quadratic splitting
  Evaluated at both ``group_size=128`` (``4.2500`` bpw, matching ``MXFP4``) and
  ``group_size=64`` (``4.5000`` bpw, matching ``NVFP4`` block metadata).

- Microscaling FP4 (reusing ``inference_frontier.nvfp4`` exactly):
  - ``MXFP4``: OCP E2M1, ``block_size=32``, power-of-two E8M0 scale (``4.2500`` bpw)
  - ``NVFP4`` (arXiv:2509.25149): E2M1, ``block_size=16``, FP8 E4M3 block scale
    + FP32 tensor scale (``4.5000 + 32/N`` bpw)
  - ``MixFP4`` (arXiv:2605.31035): adaptive per-block E2M1 vs. symmetric INT4/E1M2
    with explicit 1-bit tag + FP8 E4M3 + FP32 tensor scale (``4.5625 + 32/N`` bpw)

Three synthetic regimes (default ``(512, 512)``, ``n_cal=1024``, ``n_eval=512``):
  (a) Gaussian weights + isotropic activations
  (b) Heavy-tailed Student-t weights (df=3.5) + correlated salient-channel activations
  (c) Uniform weights + activation channel outliers

Both weight-only (``W4A32``) and activation-quantized (``W4A4`` / ``NVFP4``-act)
evaluations are reported and clearly separated.

Scope note:
    All measurements are synthetic PyTorch CPU linear-layer checks (1 thread),
    NOT full-LLM perplexity evaluations or physical GPU Tensor Core latencies.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import platform
import sys
import time
from typing import Any, Callable, Dict, List, Literal, Sequence, Tuple

import torch
import torch.nn.functional as F

from inference_frontier.nvfp4 import (
    MXFP4Tensor,
    MixFP4Tensor,
    NVFP4Tensor,
    dequantize_mixfp4,
    dequantize_mxfp4,
    dequantize_nvfp4,
    quantize_mixfp4,
    quantize_mxfp4,
    quantize_nvfp4,
)
from inference_frontier.weight_quant import (
    QuantizedWeight,
    compute_error_metrics,
    dequantize_weight,
    generate_synthetic_layer,
    quantize_awq,
    quantize_gptq,
    quantize_hqq,
    quantize_rtn,
)

RegimeName = Literal[
    "gaussian_isotropic",
    "heavy_tail_correlated",
    "uniform_outliers",
]
REGIME_ORDER: Tuple[RegimeName, ...] = (
    "gaussian_isotropic",
    "heavy_tail_correlated",
    "uniform_outliers",
)
REGIME_TITLES: Dict[RegimeName, str] = {
    "gaussian_isotropic": "Regime (a): Gaussian Weights + Isotropic Activations",
    "heavy_tail_correlated": (
        "Regime (b): Heavy-Tailed Student-t Weights + Correlated Salient Channels"
    ),
    "uniform_outliers": "Regime (c): Uniform Weights + Activation Outliers",
}
REGIME_SHORT: Dict[RegimeName, str] = {
    "gaussian_isotropic": "(a) Gaussian + Iso",
    "heavy_tail_correlated": "(b) Student-t + Corr",
    "uniform_outliers": "(c) Uniform + Outliers",
}


@dataclass(frozen=True)
class MetadataBreakdown:
    """Exact bit-per-weight accounting for a quantized weight matrix."""

    label: str
    family: str
    group_or_block: int
    code_bpw: float
    scale_bpw: float
    zero_bpw: float
    tag_bpw: float
    tensor_scale_bpw: float
    padding_bpw: float
    extra_bpw: float
    calib_required: bool
    note: str

    @property
    def total_bpw(self) -> float:
        return (
            self.code_bpw
            + self.scale_bpw
            + self.zero_bpw
            + self.tag_bpw
            + self.tensor_scale_bpw
            + self.padding_bpw
            + self.extra_bpw
        )

    @property
    def compression_vs_fp16(self) -> float:
        return 16.0 / self.total_bpw


def weight_quant_effective_bpw(qw: QuantizedWeight) -> float:
    """Exact effective bpw for ``QuantizedWeight``, including group padding if any."""
    n = float(qw.num_weights)
    if n <= 0.0:
        return 0.0
    code_bits = float(qw.q_int.numel() * qw.bits)
    scale_bits = float(qw.scales.numel() * qw.scale_bits)
    zero_bits = float(qw.zeros.numel() * qw.zero_bits)
    extra_bits = float(qw.extra_bits_total)
    return (code_bits + scale_bits + zero_bits + extra_bits) / n


def fp4_effective_bpw(q: MXFP4Tensor | NVFP4Tensor | MixFP4Tensor) -> float:
    """Exact effective bpw for microscaling FP4 tensors, including tensor scale and tag."""
    if not isinstance(q, (MXFP4Tensor, NVFP4Tensor, MixFP4Tensor)):
        raise TypeError(f"Unsupported FP4 tensor type: {type(q).__name__}")
    n = float(q.orig_numel)
    if n <= 0.0:
        return 0.0
    code_bits = float(q.indices.numel() * 4)
    if isinstance(q, MXFP4Tensor):
        meta_bits = float(q.scales.numel() * 8)
    elif isinstance(q, NVFP4Tensor):
        meta_bits = float(q.block_scales.numel() * 8 + 32)
    else:
        meta_bits = float(q.block_scales.numel() * 8 + q.format_tag.numel() + 32)
    return (code_bits + meta_bits) / n


def describe_metadata_accounting(
    out_features: int = 512,
    in_features: int = 512,
    group_sizes: Sequence[int] = (128, 64),
) -> List[MetadataBreakdown]:
    """Compute exact analytical metadata breakdown for all seven formats."""
    if out_features <= 0 or in_features <= 0:
        raise ValueError("out_features and in_features must be positive")
    n = float(out_features * in_features)
    rows: List[MetadataBreakdown] = []

    for g in group_sizes:
        if g <= 0:
            raise ValueError(f"group_size must be positive, got {g}")
        n_groups_row = math.ceil(in_features / g)
        padded_numel = float(out_features * n_groups_row * g)
        n_groups_total = float(out_features * n_groups_row)
        pad_bpw = 4.0 * (padded_numel - n) / n
        scale_bpw = 16.0 * n_groups_total / n
        zero_bpw = 16.0 * n_groups_total / n
        rows.append(
            MetadataBreakdown(
                label=f"INT4 asym (g={g})",
                family="RTN / AWQ / GPTQ / HQQ",
                group_or_block=g,
                code_bpw=4.0,
                scale_bpw=scale_bpw,
                zero_bpw=zero_bpw,
                tag_bpw=0.0,
                tensor_scale_bpw=0.0,
                padding_bpw=pad_bpw,
                extra_bpw=0.0,
                calib_required=False,
                note="FP16 scale + FP16 zero; AWQ/GPTQ use X_cal",
            )
        )

    for label, block_size, has_tag, has_global, note in (
        ("MXFP4 (b=32)", 32, False, False, "E2M1 + E8M0 pow2 scale"),
        ("NVFP4 (b=16)", 16, False, True, "E2M1 + E4M3 scale + FP32 s_32"),
        ("MixFP4 (b=16)", 16, True, True, "E2M1/INT4 + 1b tag + E4M3 + FP32 s_32"),
    ):
        n_blocks = math.ceil((out_features * in_features) / block_size)
        padded_numel = float(n_blocks * block_size)
        pad_bpw = 4.0 * (padded_numel - n) / n
        scale_bpw = 8.0 * float(n_blocks) / n
        tag_bpw = float(n_blocks) / n if has_tag else 0.0
        global_bpw = 32.0 / n if has_global else 0.0
        rows.append(
            MetadataBreakdown(
                label=label,
                family="Microscaling FP4",
                group_or_block=block_size,
                code_bpw=4.0,
                scale_bpw=scale_bpw,
                zero_bpw=0.0,
                tag_bpw=tag_bpw,
                tensor_scale_bpw=global_bpw,
                padding_bpw=pad_bpw,
                extra_bpw=0.0,
                calib_required=False,
                note=note,
            )
        )

    return rows


def generate_regime_layer(
    regime: RegimeName,
    out_features: int = 512,
    in_features: int = 512,
    n_cal: int = 1024,
    n_eval: int = 512,
    outlier_frac: float = 0.015,
    outlier_var_range: Tuple[float, float] = (10.0, 20.0),
    weight_df: float = 3.5,
    act_rank_frac: float = 0.25,
    act_noise_std: float = 0.25,
    seed: int = 0,
) -> Dict[str, Any]:
    """Generate a deterministic synthetic linear layer for the requested regime.

    All three regimes normalize weights to ``std = 1 / sqrt(in_features)`` so
    output variance is comparable across regimes:
      - ``gaussian_isotropic``: Gaussian weights, independent N(0, 1) activations.
      - ``heavy_tail_correlated``: Delegates directly to
        ``weight_quant.generate_synthetic_layer`` (Student-t weights, low-rank
        correlated activations, salient channel outliers).
      - ``uniform_outliers``: Zero-mean uniform weights matched to
        ``std = 1 / sqrt(in_features)``, independent Gaussian activations with
        structured outlier-channel variance scaling.
    """
    if min(out_features, in_features, n_cal, n_eval) <= 0:
        raise ValueError("Layer dimensions and token counts must be positive")

    if regime == "heavy_tail_correlated":
        layer = generate_synthetic_layer(
            out_features=out_features,
            in_features=in_features,
            n_cal=n_cal,
            n_eval=n_eval,
            outlier_frac=outlier_frac,
            outlier_var_range=outlier_var_range,
            weight_df=weight_df,
            act_rank_frac=act_rank_frac,
            act_noise_std=act_noise_std,
            seed=seed,
        )
        return {"regime": regime, **layer}

    gen = torch.Generator(device="cpu").manual_seed(seed)
    w_std = 1.0 / math.sqrt(float(in_features))

    if regime == "gaussian_isotropic":
        w = torch.randn((out_features, in_features), generator=gen, dtype=torch.float32) * w_std
        x_cal = torch.randn((n_cal, in_features), generator=gen, dtype=torch.float32)
        x_eval = torch.randn((n_eval, in_features), generator=gen, dtype=torch.float32)
        return {
            "regime": regime,
            "w": w,
            "x_cal": x_cal,
            "x_eval": x_eval,
            "outlier_idx": torch.empty(0, dtype=torch.long),
            "channel_std": torch.ones(in_features, dtype=torch.float32),
        }

    if regime == "uniform_outliers":
        half_width = math.sqrt(3.0) * w_std
        w = (
            torch.rand((out_features, in_features), generator=gen, dtype=torch.float32) * 2.0
            - 1.0
        ) * half_width
        n_outliers = max(1, int(round(in_features * outlier_frac)))
        perm = torch.randperm(in_features, generator=gen)
        outlier_idx = perm[:n_outliers]
        ch_var = torch.ones(in_features, dtype=torch.float32)
        lo, hi = outlier_var_range
        u = torch.rand(n_outliers, generator=gen, dtype=torch.float32)
        ch_var[outlier_idx] = lo + (hi - lo) * u
        ch_std = torch.sqrt(ch_var)
        x_cal = torch.randn((n_cal, in_features), generator=gen, dtype=torch.float32) * ch_std
        x_eval = torch.randn((n_eval, in_features), generator=gen, dtype=torch.float32) * ch_std
        return {
            "regime": regime,
            "w": w,
            "x_cal": x_cal,
            "x_eval": x_eval,
            "outlier_idx": outlier_idx,
            "channel_std": ch_std,
        }

    raise ValueError(f"Unknown regime {regime!r}; expected one of {REGIME_ORDER}")


def _time_call(fn: Callable[[], Any]) -> Tuple[Any, float]:
    t0 = time.perf_counter()
    out = fn()
    return out, (time.perf_counter() - t0) * 1000.0


def evaluate_regime(
    regime: RegimeName,
    out_features: int = 512,
    in_features: int = 512,
    n_cal: int = 1024,
    n_eval: int = 512,
    group_sizes: Sequence[int] = (128, 64),
    seed: int = 0,
) -> Dict[str, Any]:
    """Evaluate all 7 formats (weight-only + W4A4/NVFP4-act) on one regime."""
    if not group_sizes:
        raise ValueError("group_sizes must be non-empty")

    layer = generate_regime_layer(
        regime=regime,
        out_features=out_features,
        in_features=in_features,
        n_cal=n_cal,
        n_eval=n_eval,
        seed=seed,
    )
    w: torch.Tensor = layer["w"]
    x_cal: torch.Tensor = layer["x_cal"]
    x_eval: torch.Tensor = layer["x_eval"]
    y_ref = F.linear(x_eval, w)

    weight_only_rows: List[Dict[str, Any]] = []
    hybrid_w_cache: Dict[str, Tuple[torch.Tensor, float, float]] = {}
    hybrid_group = min(group_sizes)

    for g in group_sizes:
        wq_specs: Tuple[Tuple[str, bool, Callable[[], QuantizedWeight]], ...] = (
            ("RTN", False, lambda g=g: quantize_rtn(w, bits=4, group_size=g)),
            ("AWQ", True, lambda g=g: quantize_awq(w, x_cal, bits=4, group_size=g)),
            ("GPTQ", True, lambda g=g: quantize_gptq(w, x_cal, bits=4, group_size=g)),
            ("HQQ", False, lambda g=g: quantize_hqq(w, bits=4, group_size=g)),
        )
        for method, uses_calib, fn in wq_specs:
            qw, quant_ms = _time_call(fn)
            w_hat = dequantize_weight(qw)
            wm = compute_error_metrics(w, w_hat)
            ym = compute_error_metrics(y_ref, F.linear(x_eval, w_hat))
            eff_bpw = weight_quant_effective_bpw(qw)
            note = "FP16 s+z"
            if method == "AWQ":
                note = "FP16 s+z; s_c fused"
            elif method == "GPTQ":
                note = "FP16 s+z; act_order"
            row = {
                "format": f"{method} (g={g})",
                "method": method.lower(),
                "family": "weight_quant",
                "mode": "W4A32",
                "calib": uses_calib,
                "group_or_block": g,
                "effective_bpw": eff_bpw,
                "compression_vs_fp16": 16.0 / eff_bpw,
                "weight_sqnr_db": wm["sqnr_db"],
                "output_sqnr_db": ym["sqnr_db"],
                "output_rel_l2": ym["rel_l2_error"],
                "quant_ms": quant_ms,
                "note": note,
            }
            weight_only_rows.append(row)
            if g == hybrid_group:
                hybrid_w_cache[method] = (w_hat, eff_bpw, quant_ms)

    fp4_specs: Tuple[
        Tuple[
            str,
            int,
            Callable[[torch.Tensor], MXFP4Tensor | NVFP4Tensor | MixFP4Tensor],
            Callable[[Any], torch.Tensor],
            str,
        ],
        ...,
    ] = (
        (
            "MXFP4",
            32,
            lambda t: quantize_mxfp4(t, block_size=32),
            dequantize_mxfp4,
            "E2M1 + E8M0",
        ),
        (
            "NVFP4",
            16,
            lambda t: quantize_nvfp4(t, block_size=16),
            dequantize_nvfp4,
            "E2M1 + E4M3 + FP32",
        ),
        (
            "MixFP4",
            16,
            lambda t: quantize_mixfp4(t, block_size=16),
            dequantize_mixfp4,
            "E2M1/INT4 + 1b tag",
        ),
    )

    w4a4_rows: List[Dict[str, Any]] = []
    nvfp4_x_hat: torch.Tensor | None = None
    nvfp4_act_sqnr = 0.0
    nvfp4_act_ms = 0.0

    for name, block_size, q_fn, dq_fn, base_note in fp4_specs:
        qw, w_ms = _time_call(lambda q_fn=q_fn: q_fn(w))
        w_hat = dq_fn(qw)
        wm = compute_error_metrics(w, w_hat)
        ym = compute_error_metrics(y_ref, F.linear(x_eval, w_hat))
        eff_bpw = fp4_effective_bpw(qw)
        row_note = base_note
        int4_frac: float | None = None
        if isinstance(qw, MixFP4Tensor):
            int4_frac = qw.int4_fraction
            row_note = f"{base_note} ({100.0 * int4_frac:.1f}% INT4)"

        wo_row: Dict[str, Any] = {
            "format": f"{name} (b={block_size})",
            "method": name.lower(),
            "family": "microscaling_fp4",
            "mode": "W4A32",
            "calib": False,
            "group_or_block": block_size,
            "effective_bpw": eff_bpw,
            "compression_vs_fp16": 16.0 / eff_bpw,
            "weight_sqnr_db": wm["sqnr_db"],
            "output_sqnr_db": ym["sqnr_db"],
            "output_rel_l2": ym["rel_l2_error"],
            "quant_ms": w_ms,
            "note": row_note,
        }
        if int4_frac is not None:
            wo_row["int4_fraction"] = int4_frac
        weight_only_rows.append(wo_row)

        # Quantize held-out activations dynamically with the matching FP4 format.
        qx, a_ms = _time_call(lambda q_fn=q_fn: q_fn(x_eval))
        x_hat = dq_fn(qx)
        am = compute_error_metrics(x_eval, x_hat)
        ym_a4 = compute_error_metrics(y_ref, F.linear(x_hat, w_hat))

        if name == "NVFP4":
            nvfp4_x_hat = x_hat
            nvfp4_act_sqnr = am["sqnr_db"]
            nvfp4_act_ms = a_ms
            ym_ao = compute_error_metrics(y_ref, F.linear(x_hat, w))
            w4a4_rows.append(
                {
                    "regime": regime,
                    "format": "FP32 W + NVFP4 A",
                    "activation": "NVFP4 (b=16)",
                    "mode": "W32A4-ref",
                    "effective_bpw_w": 32.0,
                    "act_sqnr_db": am["sqnr_db"],
                    "output_sqnr_db": ym_ao["sqnr_db"],
                    "output_rel_l2": ym_ao["rel_l2_error"],
                    "w_quant_ms": 0.0,
                    "act_quant_ms": a_ms,
                }
            )

        w4a4_rows.append(
            {
                "regime": regime,
                "format": f"{name} (W+A, b={block_size})",
                "activation": f"{name} (b={block_size})",
                "mode": "W4A4-FP4",
                "effective_bpw_w": eff_bpw,
                "act_sqnr_db": am["sqnr_db"],
                "output_sqnr_db": ym_a4["sqnr_db"],
                "output_rel_l2": ym_a4["rel_l2_error"],
                "w_quant_ms": w_ms,
                "act_quant_ms": a_ms,
            }
        )

    assert nvfp4_x_hat is not None
    # Simulated hybrid check: INT4 weight-only weights paired with NVFP4 activations.
    for method in ("RTN", "AWQ", "GPTQ", "HQQ"):
        w_hat, eff_bpw, w_ms = hybrid_w_cache[method]
        ym_hy = compute_error_metrics(y_ref, F.linear(nvfp4_x_hat, w_hat))
        w4a4_rows.append(
            {
                "regime": regime,
                "format": f"{method} (g={hybrid_group}) + NVFP4 A",
                "activation": "NVFP4 (b=16)",
                "mode": "W4A4-hybrid",
                "effective_bpw_w": eff_bpw,
                "act_sqnr_db": nvfp4_act_sqnr,
                "output_sqnr_db": ym_hy["sqnr_db"],
                "output_rel_l2": ym_hy["rel_l2_error"],
                "w_quant_ms": w_ms,
                "act_quant_ms": nvfp4_act_ms,
            }
        )

    return {
        "regime": regime,
        "meta": {
            "out_features": out_features,
            "in_features": in_features,
            "n_cal": n_cal,
            "n_eval": n_eval,
            "seed": seed,
            "n_outliers": int(layer["outlier_idx"].numel()),
            "hybrid_group": hybrid_group,
        },
        "weight_only": weight_only_rows,
        "w4a4": w4a4_rows,
    }


def compare_all_regimes(
    out_features: int = 512,
    in_features: int = 512,
    n_cal: int = 1024,
    n_eval: int = 512,
    group_sizes: Sequence[int] = (128, 64),
    seed: int = 0,
) -> Dict[RegimeName, Dict[str, Any]]:
    """Run head-to-head comparison across all three synthetic regimes."""
    return {
        regime: evaluate_regime(
            regime=regime,
            out_features=out_features,
            in_features=in_features,
            n_cal=n_cal,
            n_eval=n_eval,
            group_sizes=group_sizes,
            seed=seed,
        )
        for regime in REGIME_ORDER
    }


def _format_weight_only_table(rows: Sequence[Dict[str, Any]]) -> List[str]:
    lines = [
        "| Format | Mode | Calib | Group/Block | Eff. bpw | Weight SQNR (dB) | Output SQNR (dB) | Rel. L2 Out | W Quant (ms) | Notes |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        calib = "Yes" if r["calib"] else "No"
        lines.append(
            f"| `{r['format']}` | `{r['mode']}` | {calib} | {r['group_or_block']} "
            f"| {r['effective_bpw']:.4f} | {r['weight_sqnr_db']:.2f} "
            f"| {r['output_sqnr_db']:.2f} | {r['output_rel_l2']:.4f} "
            f"| {r['quant_ms']:.1f} | {r['note']} |"
        )
    return lines


def run_benchmark(
    out_features: int = 512,
    in_features: int = 512,
    n_cal: int = 1024,
    n_eval: int = 512,
    group_sizes: Sequence[int] = (128, 64),
    seed: int = 0,
) -> str:
    """Run single-thread CPU benchmark across all 7 formats and 3 regimes."""
    torch.set_num_threads(1)
    t_start = time.perf_counter()
    results = compare_all_regimes(
        out_features=out_features,
        in_features=in_features,
        n_cal=n_cal,
        n_eval=n_eval,
        group_sizes=group_sizes,
        seed=seed,
    )
    meta_rows = describe_metadata_accounting(
        out_features=out_features,
        in_features=in_features,
        group_sizes=group_sizes,
    )
    total_s = time.perf_counter() - t_start

    py_ver = sys.version.split()[0]
    awq_unfused_extra = 16.0 / float(out_features)
    gptq_gidx_extra = 32.0 / float(out_features)
    n_out_corr = results["heavy_tail_correlated"]["meta"]["n_outliers"]
    n_out_unif = results["uniform_outliers"]["meta"]["n_outliers"]
    hybrid_group = min(group_sizes)

    lines: List[str] = [
        "### Head-to-Head: Weight-Only INT4 vs. Microscaling FP4 (CPU, 1 Thread)",
        "",
        f"> Environment: `{platform.machine()}`, `Python {py_ver}`, "
        f"`PyTorch {torch.__version__}`, CPU-only (1 thread), runtime `{total_s:.2f}s`.",
        ">",
        "> **Scope note:** Synthetic PyTorch CPU linear-layer check "
        f"`Y = X @ W^T` on `W` shape `({out_features}, {in_features})` with `n_cal={n_cal}` "
        f"and held-out `n_eval={n_eval}` (`seed={seed}`), reusing the exact quantizers from "
        "`weight_quant.py` and `nvfp4.py`. These are **not** full-LLM perplexity evaluations "
        "or physical GPU Tensor Core latency measurements. `NVFP4`/`MixFP4` row-major flattening "
        "keeps blocks contiguous along `in_features` whenever `in_features` is divisible by 16/32.",
        "",
        f"### Exact Metadata & Effective BPW Accounting (`({out_features}, {in_features})` Weight Matrix)",
        "",
        "| Format | Family | G/B | Code | Block Scale | Zero-Pt | Tag | Tensor Scale | Pad | Eff. bpw | vs. FP16 | Notes |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for m in meta_rows:
        lines.append(
            f"| `{m.label}` | {m.family} | {m.group_or_block} | {m.code_bpw:.4f} "
            f"| {m.scale_bpw:.4f} | {m.zero_bpw:.4f} | {m.tag_bpw:.4f} "
            f"| {m.tensor_scale_bpw:.6f} | {m.padding_bpw:.4f} | {m.total_bpw:.4f} "
            f"| {m.compression_vs_fp16:.2f}x | {m.note} |"
        )

    lines.extend(
        [
            "",
            "> **Accounting notes:** `MixFP4Tensor` in `nvfp4.py` stores an explicit 1-bit "
            "`format_tag` per 16-element block (`+0.0625` bpw) plus one FP32 `global_scale` "
            f"(`+32/{out_features * in_features} = +{32.0 / (out_features * in_features):.6f}` bpw); "
            "`NVFP4Tensor` adds the same FP32 `global_scale` (excluded from its `.bits_per_element` "
            "property). `AWQ` assumes `s_c` is fused into the preceding layer (unfused FP16 adds "
            f"`+{awq_unfused_extra:.4f}` bpw). `GPTQ` uses `act_order=True` (unpermuted `int32 g_idx` "
            f"adds `+{gptq_gidx_extra:.4f}` bpw). Packing INT4 zero-points instead of FP16 reduces "
            "`INT4 asym` to `4.1563` bpw (`g=128`) / `4.3125` bpw (`g=64`).",
        ]
    )

    for regime in REGIME_ORDER:
        res = results[regime]
        lines.extend(["", f"### {REGIME_TITLES[regime]} (Weight-Only, W4A32)", ""])
        if regime == "gaussian_isotropic":
            lines.append(
                "> `W ~ N(0, 1/in_features)`, `X_cal, X_eval ~ N(0, 1)` (no outliers, "
                "isotropic well-conditioned Hessian)."
            )
        elif regime == "heavy_tail_correlated":
            rank = max(1, int(round(in_features * 0.25)))
            lines.append(
                f"> Delegates to `weight_quant.generate_synthetic_layer`: Student-t `W` "
                f"(`df=3.5`), correlated low-rank `X` (rank `{rank}`, noise `0.25`), and "
                f"`{n_out_corr}` salient channels (`{100.0 * n_out_corr / in_features:.2f}%`) "
                "at `10x-20x` variance."
            )
        else:
            lines.append(
                f"> `W ~ U(-sqrt(3/in_features), +sqrt(3/in_features))` (matched variance "
                f"`1/in_features`), independent Gaussian `X` with `{n_out_unif}` salient "
                f"channels (`{100.0 * n_out_unif / in_features:.2f}%`) at `10x-20x` variance."
            )
        lines.append("")
        lines.extend(_format_weight_only_table(res["weight_only"]))

    lines.extend(
        [
            "",
            "### W4A4 & NVFP4-Activation Comparison (Quantized Activations — Not Weight-Only)",
            "",
            f"> `W4A4-FP4` quantizes both `W` and held-out `X_eval` with the matching microscaling "
            f"format (`MXFP4`/`NVFP4`/`MixFP4`); `W4A4-hybrid` pairs `weight_quant` (`g={hybrid_group}`) "
            "weights with `NVFP4` (`b=16`) activations in simulated FP32 matmul (NOT a fused hardware "
            "kernel). `W32A4-ref` isolates `NVFP4` activation quantization error with exact FP32 weights. "
            "`Act Quant (ms)` is dynamic per-batch `X_eval` quantization time, separate from offline `W Quant (ms)`.",
            "",
            "| Regime | Format | Mode | W Eff. bpw | Act SQNR (dB) | Output SQNR (dB) | Rel. L2 Out | W Quant (ms) | Act Quant (ms) |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for regime in REGIME_ORDER:
        label = REGIME_SHORT[regime]
        for r in results[regime]["w4a4"]:
            w_bpw_str = f"{r['effective_bpw_w']:.4f}" if r["effective_bpw_w"] < 16.0 else "32.0000"
            lines.append(
                f"| {label} | `{r['format']}` | `{r['mode']}` | {w_bpw_str} "
                f"| {r['act_sqnr_db']:.2f} | {r['output_sqnr_db']:.2f} "
                f"| {r['output_rel_l2']:.4f} | {r['w_quant_ms']:.1f} | {r['act_quant_ms']:.1f} |"
            )

    lines.extend(
        [
            "",
            "### Cross-Regime Summary (Best Output SQNR by Bit Budget & Mode)",
            "",
            "| Regime | Best W4A32 @ <=4.25 bpw | Best W4A32 @ 4.50-4.56 bpw | Best W4A4 (incl. hybrid) | Best W4A4-FP4 (symmetric) |",
            "|---|---|---|---|---|",
        ]
    )
    for regime in REGIME_ORDER:
        wo = results[regime]["weight_only"]
        a4 = results[regime]["w4a4"]
        low_bpw = [r for r in wo if r["effective_bpw"] <= 4.25 + 1e-6]
        hi_bpw = [r for r in wo if r["effective_bpw"] >= 4.50 - 1e-6]
        best_low = max(low_bpw, key=lambda r: r["output_sqnr_db"]) if low_bpw else max(wo, key=lambda r: r["output_sqnr_db"])
        best_hi = max(hi_bpw, key=lambda r: r["output_sqnr_db"]) if hi_bpw else max(wo, key=lambda r: r["output_sqnr_db"])
        best_a4_all = max(
            (r for r in a4 if r["mode"] != "W32A4-ref"), key=lambda r: r["output_sqnr_db"]
        )
        best_a4_fp4 = max(
            (r for r in a4 if r["mode"] == "W4A4-FP4"), key=lambda r: r["output_sqnr_db"]
        )
        lines.append(
            f"| {REGIME_SHORT[regime]} "
            f"| `{best_low['format']}` ({best_low['output_sqnr_db']:.2f} dB) "
            f"| `{best_hi['format']}` ({best_hi['output_sqnr_db']:.2f} dB) "
            f"| `{best_a4_all['format']}` ({best_a4_all['output_sqnr_db']:.2f} dB) "
            f"| `{best_a4_fp4['format']}` ({best_a4_fp4['output_sqnr_db']:.2f} dB) |"
        )

    return "\n".join(lines)


if __name__ == "__main__":
    print(run_benchmark())
