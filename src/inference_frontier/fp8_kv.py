"""FP8 (E4M3fn / E5M2) KV-cache quantization vs. MLA compression benchmark.

Reuses ``FP8_E4M3_MAX`` / ``FP8_E4M3_POS_TABLE`` from ``nvfp4.py``,
``MLAAttention`` / ``apply_rope`` from ``mla_kv.py``, and interconnect specs
from ``hw_sim.py`` (``HARDWARE_PRESETS``).

Formats follow the OCP 8-bit Floating Point (OFP8) / Micikevicius et al.
(arXiv:2209.05433) encodings:
  - ``e4m3`` (``torch.float8_e4m3fn``): 1 sign, 4 exponent (bias 7), 3 mantissa.
    No infinities; ``exp=15, mant=7`` encodes NaN. Max finite normal is ``448.0``,
    min normal is ``2^-6 = 0.015625``, min subnormal is ``2^-9 = 0.001953125``.
  - ``e5m2`` (``torch.float8_e5m2``): 1 sign, 5 exponent (bias 15), 2 mantissa.
    IEEE-like specials: ``exp=31, mant=0`` encodes ``+-inf`` and ``mant!=0``
    encodes NaN. Max finite normal is ``57344.0``, min normal is ``2^-14``,
    min subnormal is ``2^-16``.

DISCLAIMER:
    KV-cache footprints and P/D transfer latencies produced by this module are
    **analytical simulation, not hardware measurement**, derived from published
    interconnect specs in ``hw_sim.HARDWARE_PRESETS``. Attention cosine
    similarity, logit error, and relative L2 error are **CPU-measured tensor
    metrics** on a deterministic synthetic sequence with outlier spikes.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import platform
import time
from typing import Any, Literal, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from inference_frontier.hw_sim import HARDWARE_PRESETS
from inference_frontier.mla_kv import MLAAttention, apply_rope
from inference_frontier.nvfp4 import FP8_E4M3_MAX, FP8_E4M3_POS_TABLE

FP8Format = Literal["e4m3", "e5m2"]
ScaleMode = Literal["per_tensor", "per_head", "per_token", "per_token_head"]
KVScheme = Literal[
    "gqa_fp16",
    "gqa_fp8_e4m3",
    "gqa_fp8_e5m2",
    "mla_fp16",
    "mla_fp8_e4m3",
    "mla_fp8_e5m2",
]

FP8_E4M3_MIN_NORMAL: float = 2.0**-6
FP8_E4M3_MIN_SUBNORMAL: float = 2.0**-9
FP8_E5M2_MAX: float = 57344.0
FP8_E5M2_MIN_NORMAL: float = 2.0**-14
FP8_E5M2_MIN_SUBNORMAL: float = 2.0**-16


def _build_fp8_e5m2_pos_table() -> torch.Tensor:
    """Build exact sorted non-negative finite FP8 E5M2 representable values."""
    vals = []
    # Subnormals: exp=0, mant=0..3 -> (m / 4) * 2^-14
    for m in range(4):
        vals.append((m / 4.0) * (2.0**-14))
    # Normals: exp=1..30, mant=0..3 -> (1 + m / 4) * 2^(exp - 15)
    for e in range(1, 31):
        scale = 2.0 ** (e - 15)
        for m in range(4):
            vals.append((1.0 + m / 4.0) * scale)
    return torch.tensor(vals, dtype=torch.float32)


FP8_E5M2_POS_TABLE: torch.Tensor = _build_fp8_e5m2_pos_table()


@dataclass(frozen=True)
class FP8FormatSpec:
    """Numerical parameters of an FP8 binary interchange format."""

    name: FP8Format
    dtype: torch.dtype
    max_normal: float
    min_normal: float
    min_subnormal: float
    exp_bits: int
    mant_bits: int
    exp_bias: int
    pos_table: torch.Tensor


FP8_SPECS: dict[FP8Format, FP8FormatSpec] = {
    "e4m3": FP8FormatSpec(
        name="e4m3",
        dtype=torch.float8_e4m3fn,
        max_normal=FP8_E4M3_MAX,
        min_normal=FP8_E4M3_MIN_NORMAL,
        min_subnormal=FP8_E4M3_MIN_SUBNORMAL,
        exp_bits=4,
        mant_bits=3,
        exp_bias=7,
        pos_table=FP8_E4M3_POS_TABLE,
    ),
    "e5m2": FP8FormatSpec(
        name="e5m2",
        dtype=torch.float8_e5m2,
        max_normal=FP8_E5M2_MAX,
        min_normal=FP8_E5M2_MIN_NORMAL,
        min_subnormal=FP8_E5M2_MIN_SUBNORMAL,
        exp_bits=5,
        mant_bits=2,
        exp_bias=15,
        pos_table=FP8_E5M2_POS_TABLE,
    ),
}


@dataclass(frozen=True)
class KVModelGeometry:
    """Matched model dimensions for analytical GQA vs. MLA KV-cache sizing."""

    label: str
    n_layers: int
    n_heads: int
    n_kv_heads: int
    gqa_head_dim: int
    kv_lora_rank: int
    qk_rope_head_dim: int
    qk_nope_head_dim: int
    v_head_dim: int


# DeepSeek-V3 published MLA geometry (61L, d_c=512, d_R=64, 128 heads) paired
# against a GQA-8 baseline with the same layer count and head_dim=128.
DEFAULT_KV_GEOMETRY = KVModelGeometry(
    label="DeepSeek-V3-class 61L (GQA-8 d=128 vs. MLA d_c=512 + d_R=64)",
    n_layers=61,
    n_heads=128,
    n_kv_heads=8,
    gqa_head_dim=128,
    kv_lora_rank=512,
    qk_rope_head_dim=64,
    qk_nope_head_dim=128,
    v_head_dim=128,
)

DEFAULT_CONTEXT_LENGTHS: tuple[int, ...] = (8192, 32768, 65536, 131072)

ALL_SCHEMES: tuple[KVScheme, ...] = (
    "gqa_fp16",
    "gqa_fp8_e4m3",
    "gqa_fp8_e5m2",
    "mla_fp16",
    "mla_fp8_e4m3",
    "mla_fp8_e5m2",
)


@dataclass
class FP8KVCacheTensor:
    """Packed 1-byte/element FP8 KV-cache payload paired with FP32 scale factors."""

    data: torch.Tensor
    scales: torch.Tensor
    fmt: FP8Format
    scale_mode: ScaleMode
    orig_dtype: torch.dtype

    @property
    def payload_bytes(self) -> int:
        return self.data.numel() * self.data.element_size()

    @property
    def scale_bytes(self) -> int:
        return self.scales.numel() * self.scales.element_size()

    @property
    def total_bytes(self) -> int:
        return self.payload_bytes + self.scale_bytes

    @property
    def bits_per_element(self) -> float:
        if self.data.numel() == 0:
            return 0.0
        return (8.0 * self.total_bytes) / self.data.numel()


def _get_spec(fmt: FP8Format) -> FP8FormatSpec:
    if fmt not in FP8_SPECS:
        raise ValueError(f"Unsupported FP8 format {fmt!r}; expected 'e4m3' or 'e5m2'.")
    return FP8_SPECS[fmt]


def quantize_fp8_values(
    x: torch.Tensor,
    fmt: FP8Format = "e4m3",
    flush_subnormals: bool = False,
) -> torch.Tensor:
    """Quantize tensor ``x`` element-wise to 1-byte FP8 (``e4m3fn`` or ``e5m2``).

    Uses PyTorch's IEEE round-to-nearest-even FP8 casts after clamping to
    ``[-max_normal, max_normal]`` (rather than ``nvfp4.quantize_fp8_e4m3``,
    which uses round-down ``bucketize`` and maps NaN to ``0.0``):
      - Finite values above ``max_normal`` (and ``+-inf``) saturate to
        ``+-max_normal`` (``+-448.0`` for E4M3fn, ``+-57344.0`` for E5M2) so
        saturated KV entries never turn softmax logits into ``inf - inf = NaN``.
      - ``NaN`` entries remain ``NaN`` (never collapsed to zero).
      - Subnormals are preserved by default per OFP8/IEEE 754; setting
        ``flush_subnormals=True`` flushes ``|x| < min_normal`` to ``0.0``
        while leaving ``NaN`` untouched.
    """
    spec = _get_spec(fmt)
    xf = x.to(dtype=torch.float32)
    # torch.clamp preserves NaN and clamps +-inf / finite overflows to +-max_normal.
    clamped = xf.clamp(min=-spec.max_normal, max=spec.max_normal)
    if flush_subnormals:
        # NaN < min_normal evaluates to False, so NaN is preserved.
        clamped = torch.where(
            clamped.abs() < spec.min_normal,
            torch.zeros_like(clamped),
            clamped,
        )
    return clamped.to(dtype=spec.dtype)


def _reduction_dims(
    ndim: int,
    scale_mode: ScaleMode,
    head_dim: int | None,
    token_dim: int | None,
) -> tuple[int, ...]:
    if ndim < 1:
        raise ValueError(f"Expected tensor with ndim >= 1, got shape ndim={ndim}")
    if scale_mode == "per_tensor":
        return tuple(range(ndim))
    if scale_mode == "per_token_head":
        return (ndim - 1,)
    if scale_mode == "per_head":
        if head_dim is None:
            # Shared-head latent (e.g., MLA (B, T, R)): keep batch dim 0 if ndim >= 2.
            return tuple(range(1, ndim)) if ndim >= 2 else (0,)
        hd = head_dim % ndim
        if hd == ndim - 1:
            raise ValueError(f"head_dim={head_dim} collides with channel dim -1")
        return tuple(d for d in range(ndim) if d != 0 and d != hd)
    if scale_mode == "per_token":
        if token_dim is None:
            raise ValueError("token_dim cannot be None for scale_mode='per_token'")
        td = token_dim % ndim
        if td == ndim - 1:
            raise ValueError(f"token_dim={token_dim} collides with channel dim -1")
        return tuple(d for d in range(ndim) if d != 0 and d != td)
    raise ValueError(
        f"Unsupported scale_mode {scale_mode!r}; expected one of "
        "'per_tensor', 'per_head', 'per_token', 'per_token_head'."
    )


def quantize_fp8(
    x: torch.Tensor,
    fmt: FP8Format = "e4m3",
    scale_mode: ScaleMode = "per_head",
    head_dim: int | None = -3,
    token_dim: int | None = -2,
    flush_subnormals: bool = False,
    fixed_scale: float | None = None,
) -> FP8KVCacheTensor:
    """Simulate FP8 KV-cache quantization with dynamic or static FP32 scaling.

    For 4D GQA/MHA tensors ``(B, H, T, D)``, pass ``head_dim=1, token_dim=2``
    (matching the defaults ``-3, -2``). For 3D MLA latent tensors ``(B, T, R)``
    pass ``head_dim=None, token_dim=1``; MLA has a single shared latent head, so
    ``per_head`` keeps one scale per batch element and ``per_token_head``
    coincides with ``per_token``.

    Non-finite values (``NaN`` / ``+-inf``) are excluded from the dynamic
    ``amax`` reduction so a single bad value cannot poison sibling elements in
    the same scaling slice. All-zero (or all-non-finite) slices receive
    ``scale = 1.0`` so zeros stay zero, ``NaN`` stays ``NaN``, and ``+-inf``
    saturates to ``+-max_normal``.
    """
    spec = _get_spec(fmt)
    xf = x.to(dtype=torch.float32)

    if fixed_scale is not None:
        if not math.isfinite(fixed_scale) or fixed_scale <= 0.0:
            raise ValueError(f"fixed_scale must be positive and finite, got {fixed_scale}")
        scales = torch.tensor(float(fixed_scale), dtype=torch.float32, device=xf.device)
    else:
        dims = _reduction_dims(xf.ndim, scale_mode, head_dim=head_dim, token_dim=token_dim)
        finite_abs = torch.where(torch.isfinite(xf), xf.abs(), torch.zeros_like(xf))
        amax = finite_abs.amax(dim=dims, keepdim=True)
        raw_scale = amax / spec.max_normal
        scales = torch.where(raw_scale > 0.0, raw_scale, torch.ones_like(raw_scale))

    scaled = xf / scales
    data = quantize_fp8_values(scaled, fmt=fmt, flush_subnormals=flush_subnormals)
    return FP8KVCacheTensor(
        data=data,
        scales=scales,
        fmt=fmt,
        scale_mode=scale_mode,
        orig_dtype=x.dtype,
    )


def dequantize_fp8(q: FP8KVCacheTensor) -> torch.Tensor:
    """Dequantize an ``FP8KVCacheTensor`` back to its original dtype."""
    return (q.data.to(dtype=torch.float32) * q.scales).to(dtype=q.orig_dtype)


def fake_quantize_fp8(
    x: torch.Tensor,
    fmt: FP8Format = "e4m3",
    scale_mode: ScaleMode = "per_head",
    head_dim: int | None = -3,
    token_dim: int | None = -2,
    flush_subnormals: bool = False,
    fixed_scale: float | None = None,
) -> torch.Tensor:
    """Roundtrip quantize-then-dequantize simulation returning ``x.dtype``."""
    return dequantize_fp8(
        quantize_fp8(
            x,
            fmt=fmt,
            scale_mode=scale_mode,
            head_dim=head_dim,
            token_dim=token_dim,
            flush_subnormals=flush_subnormals,
            fixed_scale=fixed_scale,
        )
    )


def _scale_tensor_count_per_layer(
    seq_len: int,
    is_mla: bool,
    scale_mode: ScaleMode,
    geom: KVModelGeometry,
) -> int:
    """Count FP32 (4-byte) scale values stored per layer for batch_size=1."""
    if scale_mode == "per_tensor":
        return 2  # K + V for GQA; c_kv + k_r for MLA
    if scale_mode == "per_head":
        return 2 if is_mla else 2 * geom.n_kv_heads
    if scale_mode == "per_token":
        return 2 * seq_len
    if scale_mode == "per_token_head":
        return 2 * seq_len if is_mla else 2 * geom.n_kv_heads * seq_len
    raise ValueError(f"Unsupported scale_mode {scale_mode!r}")


def compute_kv_storage_stats(
    seq_len: int,
    scheme: KVScheme,
    scale_mode: ScaleMode = "per_token_head",
    geom: KVModelGeometry = DEFAULT_KV_GEOMETRY,
    hw_keys: Sequence[str] = ("h200", "gb200_nvl72_gpu"),
) -> dict[str, Any]:
    """Analytical KV-cache footprint and P/D transfer latency (NOT measured).

    Uses decimal GB (``1e9`` bytes) and unidirectional ``interconnect_gbs``
    from ``hw_sim.HARDWARE_PRESETS``, matching ``hw_sim.estimate_roofline``.
    """
    if seq_len < 1:
        raise ValueError(f"seq_len must be >= 1, got {seq_len}")
    if scheme not in ALL_SCHEMES:
        raise ValueError(f"Unsupported scheme {scheme!r}; expected one of {ALL_SCHEMES}")

    is_mla = scheme.startswith("mla_")
    is_fp16 = scheme.endswith("_fp16")
    elem_bytes = 2 if is_fp16 else 1

    gqa_elems_per_tok_layer = 2 * geom.n_kv_heads * geom.gqa_head_dim
    mla_elems_per_tok_layer = geom.kv_lora_rank + geom.qk_rope_head_dim
    elems_per_tok_layer = mla_elems_per_tok_layer if is_mla else gqa_elems_per_tok_layer

    payload_bytes = seq_len * geom.n_layers * elems_per_tok_layer * elem_bytes
    scale_bytes = (
        0
        if is_fp16
        else _scale_tensor_count_per_layer(seq_len, is_mla, scale_mode, geom)
        * geom.n_layers
        * 4
    )
    total_bytes = payload_bytes + scale_bytes
    gqa_fp16_total_bytes = seq_len * geom.n_layers * gqa_elems_per_tok_layer * 2

    total_gb = total_bytes / 1e9
    ratio = gqa_fp16_total_bytes / total_bytes
    transfer_ms: dict[str, float] = {}
    for hw_key in hw_keys:
        spec = HARDWARE_PRESETS[hw_key]
        transfer_ms[hw_key] = (
            (total_gb / spec.interconnect_gbs) * 1000.0 if spec.interconnect_gbs > 0 else 0.0
        )

    return {
        "scheme": scheme,
        "seq_len": seq_len,
        "scale_mode": "none" if is_fp16 else scale_mode,
        "elems_per_tok_per_layer": elems_per_tok_layer,
        "payload_bytes": payload_bytes,
        "scale_bytes": scale_bytes,
        "total_bytes": total_bytes,
        "bytes_per_tok_per_layer": total_bytes / (seq_len * geom.n_layers),
        "total_gb": total_gb,
        "ratio_vs_gqa_fp16": ratio,
        "savings_pct_vs_gqa_fp16": (1.0 - 1.0 / ratio) * 100.0,
        "transfer_ms": transfer_ms,
        "simulation_tag": "analytical_simulation_not_hardware_measurement",
    }


def _cosine_similarity(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.reshape(-1).to(dtype=torch.float64)
    bf = b.reshape(-1).to(dtype=torch.float64)
    denom = float(af.norm().item() * bf.norm().item())
    if denom == 0.0:
        return 1.0 if float((af - bf).abs().max().item()) == 0.0 else 0.0
    return float((af @ bf).item() / denom)


def _error_metrics(
    ref_logits: torch.Tensor,
    ref_out: torch.Tensor,
    cand_logits: torch.Tensor,
    cand_out: torch.Tensor,
) -> dict[str, float]:
    logit_diff = (cand_logits - ref_logits).to(dtype=torch.float64)
    ref_norm = float(ref_out.to(dtype=torch.float64).norm().item())
    out_diff_norm = float((cand_out - ref_out).to(dtype=torch.float64).norm().item())
    return {
        "output_cosine_sim": _cosine_similarity(ref_out, cand_out),
        "max_logit_err": float(logit_diff.abs().max().item()),
        "logit_rmse": float(logit_diff.pow(2).mean().sqrt().item()),
        "ref_logit_std": float(ref_logits.to(dtype=torch.float64).std().item()),
        "rel_l2_err": out_diff_norm / ref_norm if ref_norm > 0.0 else 0.0,
    }


def _build_synthetic_kv(
    seq_len: int,
    mla: MLAAttention,
    w_gk: nn.Linear,
    w_gv: nn.Linear,
    w_gq: nn.Linear,
    n_heads: int,
    n_kv_heads: int,
    seed: int = 42,
    outlier_prob: float = 0.01,
    outlier_channel_frac: float = 0.15,
    outlier_scale: float = 30.0,
    sink_tokens: int = 4,
    sink_scale: float = 8.0,
    chunk_size: int = 16384,
) -> dict[str, torch.Tensor]:
    """Generate a reproducible synthetic sequence with sinks and outlier spikes."""
    d_model = mla.d_model
    qk_dim = mla.qk_head_dim
    v_dim = mla.v_head_dim
    gen = torch.Generator().manual_seed(seed)
    x_q = torch.randn((1, 1, d_model), generator=gen)

    c_kv_parts: list[torch.Tensor] = []
    kr_parts: list[torch.Tensor] = []
    gk_parts: list[torch.Tensor] = []
    gv_parts: list[torch.Tensor] = []

    with torch.no_grad():
        for start in range(0, seq_len, chunk_size):
            end = min(seq_len, start + chunk_size)
            length = end - start
            xc = torch.randn((1, length, d_model), generator=gen)
            if start == 0 and sink_tokens > 0:
                s = min(sink_tokens, length)
                xc[:, :s, :] *= sink_scale
            tok_mask = torch.rand((1, length, 1), generator=gen) < outlier_prob
            ch_mask = torch.rand((1, 1, d_model), generator=gen) < outlier_channel_frac
            spikes = torch.randn((1, length, d_model), generator=gen) * outlier_scale
            xc = xc + (tok_mask & ch_mask).to(dtype=xc.dtype) * spikes

            pos = torch.arange(start, end)
            ck, kr = mla.compress_kv(xc, positions=pos)
            c_kv_parts.append(ck)
            kr_parts.append(kr)

            gk = w_gk(xc).view(1, length, n_kv_heads, qk_dim).transpose(1, 2)
            gk_parts.append(apply_rope(gk, positions=pos, base=mla.rope_base))
            gv_parts.append(w_gv(xc).view(1, length, n_kv_heads, v_dim).transpose(1, 2))

        q_pos = torch.tensor([seq_len - 1])
        q_nope, q_rope = mla._project_q(x_q, positions=q_pos)
        w_uk = mla.w_uk.weight.view(n_heads, mla.qk_nope_head_dim, mla.kv_lora_rank)
        w_uv = mla.w_uv.weight.view(n_heads, v_dim, mla.kv_lora_rank)
        q_absorbed = torch.einsum("bhtd,hdr->bhtr", q_nope, w_uk)

        gq = w_gq(x_q).view(1, 1, n_heads, qk_dim).transpose(1, 2)
        gq = apply_rope(gq, positions=q_pos, base=mla.rope_base)

    return {
        "c_kv": torch.cat(c_kv_parts, dim=1),
        "k_r": torch.cat(kr_parts, dim=1),
        "q_absorbed": q_absorbed,
        "q_rope": q_rope,
        "w_uv": w_uv,
        "gk": torch.cat(gk_parts, dim=2),
        "gv": torch.cat(gv_parts, dim=2),
        "gq": gq,
    }


def _decode_gqa(
    gq: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    n_heads: int,
    n_kv_heads: int,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    rep = n_heads // n_kv_heads
    ke = k.repeat_interleave(rep, dim=1)
    ve = v.repeat_interleave(rep, dim=1)
    logits = torch.matmul(gq, ke.transpose(-2, -1)) * scale
    probs = F.softmax(logits, dim=-1)
    out = torch.matmul(probs, ve)
    return logits, out


def _decode_mla_absorbed(
    q_absorbed: torch.Tensor,
    q_rope: torch.Tensor,
    c_kv: torch.Tensor,
    k_r: torch.Tensor,
    w_uv: torch.Tensor,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    nope_scores = torch.einsum("bhtr,bsr->bhts", q_absorbed, c_kv)
    rope_scores = torch.einsum("bhtd,bsd->bhts", q_rope, k_r)
    logits = (nope_scores + rope_scores) * scale
    probs = F.softmax(logits, dim=-1)
    latent_out = torch.einsum("bhts,bsr->bhtr", probs, c_kv)
    out = torch.einsum("bhtr,hvr->bhtv", latent_out, w_uv)
    return logits, out


def evaluate_attention_quant_error(
    seq_len: int,
    scale_mode: ScaleMode = "per_token_head",
    seed: int = 42,
    d_model: int = 256,
    n_heads: int = 16,
    n_kv_heads: int = 4,
    kv_lora_rank: int = 32,
    qk_nope_head_dim: int = 16,
    qk_rope_head_dim: int = 8,
    v_head_dim: int = 16,
    fixed_scale: float | None = None,
    kr_fp16: bool = False,
) -> dict[KVScheme, dict[str, float]]:
    """Measure CPU single-token decode attention error vs. each architecture's FP16 KV.

    Uses ``MLAAttention`` and matched ``nn.Linear`` GQA projections (identical
    default Kaiming uniform initialization) over a synthetic sequence with
    attention-sink prefix tokens and sparse heavy-tailed channel outliers.
    """
    if n_heads % n_kv_heads != 0:
        raise ValueError(f"n_heads ({n_heads}) must be divisible by n_kv_heads ({n_kv_heads})")

    torch.manual_seed(seed)
    mla = MLAAttention(
        d_model=d_model,
        n_heads=n_heads,
        kv_lora_rank=kv_lora_rank,
        qk_nope_head_dim=qk_nope_head_dim,
        qk_rope_head_dim=qk_rope_head_dim,
        v_head_dim=v_head_dim,
    )
    qk_dim = qk_nope_head_dim + qk_rope_head_dim
    w_gk = nn.Linear(d_model, n_kv_heads * qk_dim, bias=False)
    w_gv = nn.Linear(d_model, n_kv_heads * v_head_dim, bias=False)
    w_gq = nn.Linear(d_model, n_heads * qk_dim, bias=False)

    data = _build_synthetic_kv(
        seq_len=seq_len,
        mla=mla,
        w_gk=w_gk,
        w_gv=w_gv,
        w_gq=w_gq,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        seed=seed + seq_len,
    )

    with torch.no_grad():
        gk_ref = data["gk"].to(torch.float16).to(torch.float32)
        gv_ref = data["gv"].to(torch.float16).to(torch.float32)
        c_kv_ref = data["c_kv"].to(torch.float16).to(torch.float32)
        k_r_ref = data["k_r"].to(torch.float16).to(torch.float32)

        gl_ref, go_ref = _decode_gqa(data["gq"], gk_ref, gv_ref, n_heads, n_kv_heads, mla.scale)
        ml_ref, mo_ref = _decode_mla_absorbed(
            data["q_absorbed"], data["q_rope"], c_kv_ref, k_r_ref, data["w_uv"], mla.scale
        )

        results: dict[KVScheme, dict[str, float]] = {
            "gqa_fp16": _error_metrics(gl_ref, go_ref, gl_ref, go_ref),
            "mla_fp16": _error_metrics(ml_ref, mo_ref, ml_ref, mo_ref),
        }

        for fmt in ("e4m3", "e5m2"):
            gk_q = fake_quantize_fp8(
                data["gk"], fmt=fmt, scale_mode=scale_mode, head_dim=1, token_dim=2, fixed_scale=fixed_scale
            )
            gv_q = fake_quantize_fp8(
                data["gv"], fmt=fmt, scale_mode=scale_mode, head_dim=1, token_dim=2, fixed_scale=fixed_scale
            )
            gl, go = _decode_gqa(data["gq"], gk_q, gv_q, n_heads, n_kv_heads, mla.scale)
            g_key: KVScheme = "gqa_fp8_e4m3" if fmt == "e4m3" else "gqa_fp8_e5m2"
            results[g_key] = _error_metrics(gl_ref, go_ref, gl, go)

            c_q = fake_quantize_fp8(
                data["c_kv"], fmt=fmt, scale_mode=scale_mode, head_dim=None, token_dim=1, fixed_scale=fixed_scale
            )
            r_q = (
                k_r_ref
                if kr_fp16
                else fake_quantize_fp8(
                    data["k_r"], fmt=fmt, scale_mode=scale_mode, head_dim=None, token_dim=1, fixed_scale=fixed_scale
                )
            )
            ml, mo = _decode_mla_absorbed(
                data["q_absorbed"], data["q_rope"], c_q, r_q, data["w_uv"], mla.scale
            )
            m_key: KVScheme = "mla_fp8_e4m3" if fmt == "e4m3" else "mla_fp8_e5m2"
            results[m_key] = _error_metrics(ml_ref, mo_ref, ml, mo)

    return results


def _fmt_ctx(seq_len: int) -> str:
    if seq_len % 1024 == 0:
        return f"{seq_len // 1024}K"
    return str(seq_len)


def run_benchmark(
    context_lengths: Sequence[int] = DEFAULT_CONTEXT_LENGTHS,
    scale_mode: ScaleMode = "per_token_head",
    hw_keys: Sequence[str] = ("h200", "gb200_nvl72_gpu"),
    ablation_seq_len: int = 32768,
) -> str:
    """Run FP8 KV-cache vs. MLA compression benchmark and return a markdown report.

    Sets ``torch.set_num_threads(1)`` for reproducible single-threaded CPU timing.
    Clearly labels analytical memory/transfer figures vs. CPU tensor metrics.
    """
    torch.set_num_threads(1)
    t0 = time.perf_counter()

    scheme_labels: dict[KVScheme, str] = {
        "gqa_fp16": "GQA-FP16",
        "gqa_fp8_e4m3": "GQA-FP8-E4M3",
        "gqa_fp8_e5m2": "GQA-FP8-E5M2",
        "mla_fp16": "MLA-FP16",
        "mla_fp8_e4m3": "MLA-FP8-E4M3",
        "mla_fp8_e5m2": "MLA-FP8-E5M2",
    }
    hw_short = {
        "h200": "H200 NVLink (450 GB/s)",
        "gb200_nvl72_gpu": "GB200 NVLink (900 GB/s)",
    }
    hw_headers = " | ".join(f"{hw_short.get(k, k)} ms*" for k in hw_keys)

    main_rows: list[str] = []
    ref_stds: dict[int, tuple[float, float]] = {}
    for seq_len in context_lengths:
        errs = evaluate_attention_quant_error(seq_len=seq_len, scale_mode=scale_mode)
        ref_stds[seq_len] = (
            errs["gqa_fp16"]["ref_logit_std"],
            errs["mla_fp16"]["ref_logit_std"],
        )
        for scheme in ALL_SCHEMES:
            st = compute_kv_storage_stats(
                seq_len=seq_len,
                scheme=scheme,
                scale_mode=scale_mode,
                geom=DEFAULT_KV_GEOMETRY,
                hw_keys=hw_keys,
            )
            em = errs[scheme]
            xfer_cells = " | ".join(f"{st['transfer_ms'][k]:.2f}" for k in hw_keys)
            main_rows.append(
                f"| {_fmt_ctx(seq_len)} | `{scheme_labels[scheme]}` "
                f"| {st['bytes_per_tok_per_layer']:.1f} "
                f"| {st['total_gb']:.2f} "
                f"| {st['ratio_vs_gqa_fp16']:.2f}x "
                f"| {xfer_cells} "
                f"| {em['output_cosine_sim']:.6f} "
                f"| {em['max_logit_err']:.4f} "
                f"| {em['logit_rmse']:.4f} "
                f"| {em['rel_l2_err']:.4f} |"
            )

    # Compact scaling-mode, uncalibrated scale=1.0, and MLA k_r FP16 ablation.
    ablation_rows: list[str] = []
    for mode in ("per_tensor", "per_head", "per_token", "per_token_head"):
        ae = evaluate_attention_quant_error(seq_len=ablation_seq_len, scale_mode=mode)
        g_st4 = compute_kv_storage_stats(ablation_seq_len, "gqa_fp8_e4m3", scale_mode=mode)
        m_st4 = compute_kv_storage_stats(ablation_seq_len, "mla_fp8_e4m3", scale_mode=mode)
        ablation_rows.append(
            f"| `{mode}` | {g_st4['bytes_per_tok_per_layer']:.1f} "
            f"| {ae['gqa_fp8_e4m3']['output_cosine_sim']:.6f} ({ae['gqa_fp8_e4m3']['max_logit_err']:.3f}) "
            f"| {ae['gqa_fp8_e5m2']['output_cosine_sim']:.6f} ({ae['gqa_fp8_e5m2']['max_logit_err']:.3f}) "
            f"| {m_st4['bytes_per_tok_per_layer']:.1f} "
            f"| {ae['mla_fp8_e4m3']['output_cosine_sim']:.6f} ({ae['mla_fp8_e4m3']['max_logit_err']:.3f}) "
            f"| {ae['mla_fp8_e5m2']['output_cosine_sim']:.6f} ({ae['mla_fp8_e5m2']['max_logit_err']:.3f}) |"
        )

    kr_ab = evaluate_attention_quant_error(
        seq_len=ablation_seq_len, scale_mode=scale_mode, kr_fp16=True
    )
    kr_scale_bptl = 4.0 if scale_mode in ("per_token", "per_token_head") else 4.0 / ablation_seq_len
    kr_fp16_bptl = (
        DEFAULT_KV_GEOMETRY.kv_lora_rank * 1
        + DEFAULT_KV_GEOMETRY.qk_rope_head_dim * 2
        + kr_scale_bptl
    )
    ablation_rows.append(
        f"| `{scale_mode}` (`k_r` FP16) | - | - | - "
        f"| {kr_fp16_bptl:.1f} "
        f"| {kr_ab['mla_fp8_e4m3']['output_cosine_sim']:.6f} ({kr_ab['mla_fp8_e4m3']['max_logit_err']:.3f}) "
        f"| {kr_ab['mla_fp8_e5m2']['output_cosine_sim']:.6f} ({kr_ab['mla_fp8_e5m2']['max_logit_err']:.3f}) |"
    )

    static_ab = evaluate_attention_quant_error(
        seq_len=ablation_seq_len, scale_mode="per_tensor", fixed_scale=1.0
    )
    ablation_rows.append(
        f"| `static scale=1.0` | {compute_kv_storage_stats(ablation_seq_len, 'gqa_fp8_e4m3', 'per_tensor')['bytes_per_tok_per_layer']:.1f} "
        f"| {static_ab['gqa_fp8_e4m3']['output_cosine_sim']:.6f} ({static_ab['gqa_fp8_e4m3']['max_logit_err']:.3f}) "
        f"| {static_ab['gqa_fp8_e5m2']['output_cosine_sim']:.6f} ({static_ab['gqa_fp8_e5m2']['max_logit_err']:.3f}) "
        f"| {compute_kv_storage_stats(ablation_seq_len, 'mla_fp8_e4m3', 'per_tensor')['bytes_per_tok_per_layer']:.1f} "
        f"| {static_ab['mla_fp8_e4m3']['output_cosine_sim']:.6f} ({static_ab['mla_fp8_e4m3']['max_logit_err']:.3f}) "
        f"| {static_ab['mla_fp8_e5m2']['output_cosine_sim']:.6f} ({static_ab['mla_fp8_e5m2']['max_logit_err']:.3f}) |"
    )

    # Compute extreme-range dynamic range test (1e5x spike within one slice).
    rng_x = torch.tensor([1e4, 0.1, -0.1, 0.05, 0.01], dtype=torch.float32)
    e4_sub = fake_quantize_fp8(rng_x, fmt="e4m3", scale_mode="per_tensor")
    e5_sub = fake_quantize_fp8(rng_x, fmt="e5m2", scale_mode="per_tensor")
    e4_small_err = float((e4_sub[1:] - rng_x[1:]).abs().div(rng_x[1:].abs()).max().item()) * 100.0
    e5_small_err = float((e5_sub[1:] - rng_x[1:]).abs().div(rng_x[1:].abs()).max().item()) * 100.0

    elapsed = time.perf_counter() - t0
    ref_std_note = ", ".join(
        f"{_fmt_ctx(k)}: GQA={v[0]:.3f}/MLA={v[1]:.3f}" for k, v in ref_stds.items()
    )
    hw_sep = "|---:" * len(hw_keys)

    lines = [
        "### FP8 KV-Cache Quantization vs. MLA Compression (8K-128K)",
        "",
        f"> Environment: `{platform.machine()}`, `Python {platform.python_version()}`, "
        f"`PyTorch {torch.__version__}`, CPU-only (1 thread), runtime `{elapsed:.2f}s`.",
        ">",
        "> **Methodology note:** Columns marked `*` (`B/tok/L`, `Total GB`, `Ratio`, and `H200`/`GB200` "
        "P/D transfer `ms`) are **analytical simulation, not hardware measurement** using "
        f"{DEFAULT_KV_GEOMETRY.label} (decimal `1e9` bytes/GB, FP32 scale metadata included, unidirectional "
        "NVLink bandwidth from `hw_sim.HARDWARE_PRESETS`, batch size 1). `Cos Sim`, `Max |dLogit|`, "
        "`Logit RMSE`, and `Out Rel L2` are **CPU-measured tensor metrics** from single-token decode "
        "attention on a synthetic sequence with attention sinks (`4` tokens, `8x`) and sparse outliers "
        "(`1%` tokens, `15%` channels, `30x` std), using `MLAAttention` (`d_model=256, H=16, d_c=32, "
        "d_nope=16, d_rope=8, d_v=16`) vs. matched `nn.Linear` GQA-4 (`H_kv=4`) against each "
        f"architecture's own FP16 KV reference. Reference logit stds: {ref_std_note}.",
        "",
        f"#### 1. Context Sweep (`scale_mode={scale_mode}`)",
        "",
        f"| Ctx | Variant | B/tok/L* | Total GB* | Ratio* | {hw_headers} | Cos Sim | Max \\|dLogit\\| | Logit RMSE | Out Rel L2 |",
        f"|---:|---|---:|---:|---:{hw_sep}|---:|---:|---:|---:|",
        *main_rows,
        "",
        f"#### 2. Scaling-Mode, `k_r` Precision, and Uncalibrated `scale=1.0` Ablation (`{_fmt_ctx(ablation_seq_len)}`)",
        "",
        "Cells show `Cos Sim (Max |dLogit|)` measured on CPU; `B/tok/L*` is analytical (includes FP32 scales).",
        "",
        "| Mode | GQA B/tok/L* | GQA-E4M3 | GQA-E5M2 | MLA B/tok/L* | MLA-E4M3 | MLA-E5M2 |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *ablation_rows,
        "",
        f"#### 3. Intra-Slice Extreme Dynamic Range Probe (`[1e4, 0.1, -0.1, 0.05, 0.01]`, `per_tensor`)",
        "",
        f"- Max relative error on the small entries (`0.01..0.1` alongside `1e4`, `1e6x` span): "
        f"**E4M3fn = `{e4_small_err:.1f}%`** (subnormal/underflow regime) vs. **E5M2 = `{e5_small_err:.1f}%`** (stays normal).",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    print(run_benchmark())
