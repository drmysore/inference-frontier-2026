"""Linear-attention / SSM hybrid architectures vs. full Transformer attention.

Combines two complementary checks:
1. **Executable CPU PyTorch verification** of Gated DeltaNet
   (``arXiv:2412.06464``, ``fla-org/flash-linear-attention``) chunkwise
   parallel WY-transform equivalence against the token-by-token recurrent
   update, including non-multiple sequence lengths, pure single-chunk parallel
   execution, non-zero initial states, and chunked-prefill -> recurrent-decode
   handoff.
2. **Analytical simulation (NOT hardware measurement)** comparing per-sequence
   state / KV-cache memory, crossover context lengths, decode FLOPs, HBM
   traffic, and max concurrent batch sizes across 4K--1M context lengths for
   GQA-8, MLA, Gated DeltaNet, Mamba-2 SSD, Titans-style Neural Memory + SWA,
   and 3:1 / 7:1 hybrid ratios on 80 GB and 141 GB GPU memory budgets.

DISCLAIMER:
    Every capacity, FLOPs, crossover, HBM-traffic, and batch-size figure in the
    second half of this module is an **analytical simulation, not hardware
    measurement**. No physical GPU benchmarks are reported here.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Literal

import torch

CONTEXT_LENGTHS: tuple[int, ...] = (
    4096,
    16384,
    65536,
    131072,
    524288,
    1048576,
)

# Standardized 64-layer, d_model=5120, n_q_heads=40, head_dim=128 iso-depth
# baseline (matching Qwen3-32B-class weight scale in hw_sim.py). 64 divides
# cleanly by both 4 (3:1 hybrid) and 8 (7:1 hybrid).
DEFAULT_N_LAYERS = 64
DEFAULT_D_MODEL = 5120
DEFAULT_N_Q_HEADS = 40
DEFAULT_N_KV_HEADS = 8
DEFAULT_HEAD_DIM = 128
DEFAULT_MLA_LORA_RANK = 512
DEFAULT_MLA_ROPE_DIM = 64
DEFAULT_FP8_WEIGHTS_GB = 32.8
DEFAULT_RUNTIME_OVERHEAD_GB = 4.0
DEFAULT_ACTIVE_PARAMS_B = 32.8

SIMULATION_LABEL = "analytical simulation, not hardware measurement"


def _compute_dtype_for(tensor: torch.Tensor) -> torch.dtype:
    """Use fp64 when inputs are fp64; otherwise accumulate in fp32."""
    return torch.float64 if tensor.dtype == torch.float64 else torch.float32


def _validate_gdn_inputs(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None,
) -> tuple[int, int, int, int, int]:
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("q, k, v must be 4D tensors of shape [B, T, H, D].")
    if g.ndim != 3 or beta.ndim != 3:
        raise ValueError("g and beta must be 3D tensors of shape [B, T, H].")
    bsz, seq_len, n_heads, d_k = q.shape
    if k.shape != (bsz, seq_len, n_heads, d_k):
        raise ValueError(f"k shape {tuple(k.shape)} must match q shape {tuple(q.shape)}.")
    if v.shape[:3] != (bsz, seq_len, n_heads):
        raise ValueError(
            f"v leading dims {tuple(v.shape[:3])} must match (B, T, H)={(bsz, seq_len, n_heads)}."
        )
    if g.shape != (bsz, seq_len, n_heads) or beta.shape != (bsz, seq_len, n_heads):
        raise ValueError(
            f"g and beta shapes must be {(bsz, seq_len, n_heads)}, "
            f"got {tuple(g.shape)} and {tuple(beta.shape)}."
        )
    d_v = v.shape[-1]
    if initial_state is not None and initial_state.shape != (bsz, n_heads, d_k, d_v):
        raise ValueError(
            f"initial_state shape must be {(bsz, n_heads, d_k, d_v)}, "
            f"got {tuple(initial_state.shape)}."
        )
    return bsz, seq_len, n_heads, d_k, d_v


def recurrent_gated_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Reference token-by-token Gated DeltaNet recurrence (decode form).

    Matches the formulation in ``arXiv:2412.06464`` and
    ``fla/ops/gated_delta_rule/naive.py``:
        S_t = exp(g_t) * S_{t-1}
        v_upd = beta_t * (v_t - S_t^T k_t)
        S_t = S_t + k_t v_upd^T
        o_t = S_t^T (scale * q_t)

    Args:
        q: Query tensor ``[B, T, H, K]``.
        k: Key tensor ``[B, T, H, K]`` (typically L2-normalized for stability).
        v: Value tensor ``[B, T, H, V]``.
        g: Scalar log-decay gate per head ``[B, T, H]`` (typically ``g <= 0``).
        beta: Write/erase step size per head ``[B, T, H]`` (typically in ``(0, 1]``).
        scale: Query scale; defaults to ``K ** -0.5``.
        initial_state: Optional initial recurrent matrix state ``[B, H, K, V]``.
        output_final_state: Whether to return the final state ``S_T``.
    """
    bsz, seq_len, n_heads, d_k, d_v = _validate_gdn_inputs(
        q, k, v, g, beta, initial_state
    )
    compute_dtype = _compute_dtype_for(q)
    if scale is None:
        scale = d_k**-0.5

    q_f = q.transpose(1, 2).contiguous().to(compute_dtype) * scale
    k_f = k.transpose(1, 2).contiguous().to(compute_dtype)
    v_f = v.transpose(1, 2).contiguous().to(compute_dtype)
    g_f = g.transpose(1, 2).contiguous().to(compute_dtype)
    beta_f = beta.transpose(1, 2).contiguous().to(compute_dtype)

    if initial_state is None:
        state = torch.zeros(bsz, n_heads, d_k, d_v, device=q.device, dtype=compute_dtype)
    else:
        state = initial_state.to(device=q.device, dtype=compute_dtype).clone()

    out = torch.empty(bsz, n_heads, seq_len, d_v, device=q.device, dtype=compute_dtype)
    for t in range(seq_len):
        q_t = q_f[:, :, t]
        k_t = k_f[:, :, t]
        v_t = v_f[:, :, t]
        alpha_t = g_f[:, :, t].exp()
        beta_t = beta_f[:, :, t]

        state = state * alpha_t[..., None, None]
        v_pred = (state * k_t.unsqueeze(-1)).sum(dim=-2)
        v_upd = (v_t - v_pred) * beta_t.unsqueeze(-1)
        state = state + k_t.unsqueeze(-1) * v_upd.unsqueeze(-2)
        out[:, :, t] = torch.einsum("bhk,bhkv->bhv", q_t, state)

    out = out.transpose(1, 2).contiguous()
    return out, (state if output_final_state else None)


def chunk_gated_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 32,
    *,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Chunkwise parallel WY-representation Gated DeltaNet forward pass.

    Within each chunk of length ``C = chunk_size``, solves the unit lower-
    triangular WY system ``(I + strict_tril(diag(beta) K K^T * Gamma))^{-1}``
    in parallel via ``torch.linalg.solve_triangular`` and computes intra-chunk
    outputs via batched GEMMs. Setting ``chunk_size >= seq_len`` reduces the
    entire sequence to a single parallel chunk.

    Zero-padding ``(q, k, v, g, beta)`` for non-multiples of ``chunk_size``
    preserves ``final_state`` exactly because ``exp(0) = 1`` and ``beta = 0``.
    """
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}.")
    bsz, seq_len, n_heads, d_k, d_v = _validate_gdn_inputs(
        q, k, v, g, beta, initial_state
    )
    compute_dtype = _compute_dtype_for(q)
    if scale is None:
        scale = d_k**-0.5

    if seq_len == 0:
        out = torch.empty(bsz, 0, n_heads, d_v, device=q.device, dtype=compute_dtype)
        state = None
        if output_final_state:
            state = (
                torch.zeros(bsz, n_heads, d_k, d_v, device=q.device, dtype=compute_dtype)
                if initial_state is None
                else initial_state.to(device=q.device, dtype=compute_dtype).clone()
            )
        return out, state

    q_f = q.transpose(1, 2).contiguous().to(compute_dtype) * scale
    k_f = k.transpose(1, 2).contiguous().to(compute_dtype)
    v_f = v.transpose(1, 2).contiguous().to(compute_dtype)
    g_f = g.transpose(1, 2).contiguous().to(compute_dtype)
    beta_f = beta.transpose(1, 2).contiguous().to(compute_dtype)

    pad_len = (chunk_size - (seq_len % chunk_size)) % chunk_size
    if pad_len > 0:
        q_f = torch.nn.functional.pad(q_f, (0, 0, 0, pad_len))
        k_f = torch.nn.functional.pad(k_f, (0, 0, 0, pad_len))
        v_f = torch.nn.functional.pad(v_f, (0, 0, 0, pad_len))
        g_f = torch.nn.functional.pad(g_f, (0, pad_len))
        beta_f = torch.nn.functional.pad(beta_f, (0, pad_len))

    padded_len = seq_len + pad_len
    n_chunks = padded_len // chunk_size

    v_beta = v_f * beta_f.unsqueeze(-1)
    k_beta = k_f * beta_f.unsqueeze(-1)

    q_c = q_f.view(bsz, n_heads, n_chunks, chunk_size, d_k)
    k_c = k_f.view(bsz, n_heads, n_chunks, chunk_size, d_k)
    v_c = v_beta.view(bsz, n_heads, n_chunks, chunk_size, d_v)
    kb_c = k_beta.view(bsz, n_heads, n_chunks, chunk_size, d_k)
    decay = g_f.view(bsz, n_heads, n_chunks, chunk_size).cumsum(dim=-1)

    # Mask strict upper triangle to -inf before exp() to prevent inf * 0 = NaN.
    tril_mask = torch.tril(
        torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=q.device)
    )
    strict_tril_mask = torch.tril(
        torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=q.device),
        diagonal=-1,
    )
    decay_diff = (decay.unsqueeze(-1) - decay.unsqueeze(-2)).masked_fill(
        ~tril_mask, float("-inf")
    )
    l_mask = decay_diff.exp()

    eye = torch.eye(chunk_size, dtype=compute_dtype, device=q.device)
    system = eye + (kb_c @ k_c.transpose(-1, -2)) * l_mask.masked_fill(
        ~strict_tril_mask, 0.0
    )
    # Solve (I + M) U = V_beta and (I + M) W = (K_beta * exp(decay)) jointly.
    rhs = torch.cat((v_c, kb_c * decay.exp().unsqueeze(-1)), dim=-1)
    solved = torch.linalg.solve_triangular(
        system, rhs, upper=False, unitriangular=True
    )
    u_all = solved[..., :d_v]
    w_all = solved[..., d_v:]

    if initial_state is None:
        state = torch.zeros(bsz, n_heads, d_k, d_v, device=q.device, dtype=compute_dtype)
    else:
        state = initial_state.to(device=q.device, dtype=compute_dtype).clone()

    out_chunks = torch.empty_like(u_all)
    intra_attn_all = (q_c @ k_c.transpose(-1, -2)) * l_mask
    decay_exp_all = decay.exp().unsqueeze(-1)
    tail_decay_all = decay[..., -1]
    k_decayed_all = (
        k_c * (tail_decay_all.unsqueeze(-1) - decay).exp().unsqueeze(-1)
    ).transpose(-1, -2)

    for c_idx in range(n_chunks):
        q_i = q_c[:, :, c_idx]
        u_i = u_all[:, :, c_idx]
        w_i = w_all[:, :, c_idx]
        v_new = u_i - (w_i @ state)
        o_inter = (q_i * decay_exp_all[:, :, c_idx]) @ state
        out_chunks[:, :, c_idx] = o_inter + (intra_attn_all[:, :, c_idx] @ v_new)
        state = (
            state * tail_decay_all[:, :, c_idx].exp()[..., None, None]
            + k_decayed_all[:, :, c_idx] @ v_new
        )

    out = out_chunks.reshape(bsz, n_heads, padded_len, d_v)[:, :, :seq_len]
    out = out.transpose(1, 2).contiguous()
    return out, (state if output_final_state else None)


@dataclass(frozen=True)
class ParityResult:
    """Numerical parity metrics from an actual CPU PyTorch Gated DeltaNet run."""

    name: str
    dtype: str
    batch_size: int
    seq_len: int
    n_heads: int
    head_dim: int
    chunk_size: int
    max_abs_diff_out: float
    max_abs_diff_state: float
    rel_l2_diff_out: float
    cosine_sim_out: float
    elapsed_ms_ref: float
    elapsed_ms_cand: float


def _make_gdn_test_inputs(
    batch_size: int,
    seq_len: int,
    n_heads: int,
    head_dim: int,
    dtype: torch.dtype,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    q = torch.randn(batch_size, seq_len, n_heads, head_dim, generator=gen, dtype=dtype)
    k = torch.randn(batch_size, seq_len, n_heads, head_dim, generator=gen, dtype=dtype)
    # L2-normalize k and q (matching FLA/Qwen3-Next practice) for contractive updates.
    q = torch.nn.functional.normalize(q, dim=-1)
    k = torch.nn.functional.normalize(k, dim=-1)
    v = torch.randn(batch_size, seq_len, n_heads, head_dim, generator=gen, dtype=dtype)
    alpha = 0.85 + 0.145 * torch.rand(
        batch_size, seq_len, n_heads, generator=gen, dtype=dtype
    )
    g = alpha.log()  # negative log-decay in [log(0.85), log(0.995)]
    beta = 0.05 + 0.90 * torch.rand(
        batch_size, seq_len, n_heads, generator=gen, dtype=dtype
    )
    init_state = (
        0.2
        * torch.randn(batch_size, n_heads, head_dim, head_dim, generator=gen, dtype=dtype)
    )
    return q, k, v, g, beta, init_state


def _summarize_parity(
    name: str,
    dtype: torch.dtype,
    batch_size: int,
    seq_len: int,
    n_heads: int,
    head_dim: int,
    chunk_size: int,
    o_ref: torch.Tensor,
    s_ref: torch.Tensor,
    o_cand: torch.Tensor,
    s_cand: torch.Tensor,
    elapsed_ms_ref: float,
    elapsed_ms_cand: float,
) -> ParityResult:
    diff_o = (o_ref - o_cand).abs()
    diff_s = (s_ref - s_cand).abs()
    rel_l2 = float((o_ref - o_cand).norm() / o_ref.norm().clamp_min(1e-12))
    cos_sim = float(
        torch.nn.functional.cosine_similarity(o_ref.flatten(), o_cand.flatten(), dim=0)
    )
    return ParityResult(
        name=name,
        dtype=str(dtype).replace("torch.", ""),
        batch_size=batch_size,
        seq_len=seq_len,
        n_heads=n_heads,
        head_dim=head_dim,
        chunk_size=chunk_size,
        max_abs_diff_out=float(diff_o.max()),
        max_abs_diff_state=float(diff_s.max()),
        rel_l2_diff_out=rel_l2,
        cosine_sim_out=cos_sim,
        elapsed_ms_ref=elapsed_ms_ref,
        elapsed_ms_cand=elapsed_ms_cand,
    )


def verify_gated_delta_parity(
    *,
    name: str = "chunk_vs_recurrent",
    batch_size: int = 2,
    seq_len: int = 128,
    n_heads: int = 4,
    head_dim: int = 64,
    chunk_size: int = 32,
    dtype: torch.dtype = torch.float32,
    seed: int = 42,
    with_initial_state: bool = True,
) -> ParityResult:
    """Measure CPU PyTorch numerical parity between chunk and recurrent GDN."""
    q, k, v, g, beta, init_state = _make_gdn_test_inputs(
        batch_size, seq_len, n_heads, head_dim, dtype, seed
    )
    s0 = init_state if with_initial_state else None

    t0 = time.perf_counter()
    o_rec, s_rec = recurrent_gated_delta_rule(
        q, k, v, g, beta, initial_state=s0, output_final_state=True
    )
    t1 = time.perf_counter()
    o_chk, s_chk = chunk_gated_delta_rule(
        q,
        k,
        v,
        g,
        beta,
        chunk_size=chunk_size,
        initial_state=s0,
        output_final_state=True,
    )
    t2 = time.perf_counter()

    assert s_rec is not None and s_chk is not None
    return _summarize_parity(
        name=name,
        dtype=dtype,
        batch_size=batch_size,
        seq_len=seq_len,
        n_heads=n_heads,
        head_dim=head_dim,
        chunk_size=chunk_size,
        o_ref=o_rec,
        s_ref=s_rec,
        o_cand=o_chk,
        s_cand=s_chk,
        elapsed_ms_ref=(t1 - t0) * 1000.0,
        elapsed_ms_cand=(t2 - t1) * 1000.0,
    )


def verify_prefill_then_decode_parity(
    *,
    batch_size: int = 2,
    seq_len: int = 128,
    prefill_len: int = 99,
    n_heads: int = 4,
    head_dim: int = 64,
    chunk_size: int = 32,
    dtype: torch.dtype = torch.float32,
    seed: int = 7,
) -> ParityResult:
    """Verify chunked prefill -> recurrent decode handoff vs. full recurrence."""
    q, k, v, g, beta, init_state = _make_gdn_test_inputs(
        batch_size, seq_len, n_heads, head_dim, dtype, seed
    )

    t0 = time.perf_counter()
    o_ref, s_ref = recurrent_gated_delta_rule(
        q, k, v, g, beta, initial_state=init_state, output_final_state=True
    )
    t1 = time.perf_counter()
    o_pre, s_pre = chunk_gated_delta_rule(
        q[:, :prefill_len],
        k[:, :prefill_len],
        v[:, :prefill_len],
        g[:, :prefill_len],
        beta[:, :prefill_len],
        chunk_size=chunk_size,
        initial_state=init_state,
        output_final_state=True,
    )
    o_dec, s_dec = recurrent_gated_delta_rule(
        q[:, prefill_len:],
        k[:, prefill_len:],
        v[:, prefill_len:],
        g[:, prefill_len:],
        beta[:, prefill_len:],
        initial_state=s_pre,
        output_final_state=True,
    )
    t2 = time.perf_counter()

    o_cand = torch.cat((o_pre, o_dec), dim=1)
    assert s_ref is not None and s_dec is not None
    return _summarize_parity(
        name=f"prefill({prefill_len})+decode({seq_len - prefill_len})",
        dtype=dtype,
        batch_size=batch_size,
        seq_len=seq_len,
        n_heads=n_heads,
        head_dim=head_dim,
        chunk_size=chunk_size,
        o_ref=o_ref,
        s_ref=s_ref,
        o_cand=o_cand,
        s_cand=s_dec,
        elapsed_ms_ref=(t1 - t0) * 1000.0,
        elapsed_ms_cand=(t2 - t1) * 1000.0,
    )


@dataclass(frozen=True)
class HybridArchSpec:
    """Analytical per-layer memory and decode compute specification."""

    key: str
    label: str
    n_layers: int
    n_linear_layers: int
    n_attn_layers: int
    linear_type: Literal["none", "gdn", "mamba2", "titans_mac"]
    attn_type: Literal["none", "gqa8", "mla"]
    linear_state_bytes_per_layer: int
    linear_decode_rw_bytes_per_layer: int
    linear_decode_flops_per_layer: int
    attn_kv_bytes_per_tok_per_layer: int
    attn_decode_flops_per_tok_per_layer: int
    swa_window: int | None = None
    notes: str = ""

    def __post_init__(self) -> None:
        if self.n_linear_layers + self.n_attn_layers != self.n_layers:
            raise ValueError(
                f"{self.key}: n_linear_layers ({self.n_linear_layers}) + "
                f"n_attn_layers ({self.n_attn_layers}) != n_layers ({self.n_layers})."
            )

    @property
    def fixed_bytes_per_seq(self) -> int:
        return self.n_linear_layers * self.linear_state_bytes_per_layer

    @property
    def slope_bytes_per_tok(self) -> int:
        return self.n_attn_layers * self.attn_kv_bytes_per_tok_per_layer

    @property
    def fixed_mixer_flops_per_tok(self) -> int:
        return self.n_linear_layers * self.linear_decode_flops_per_layer

    @property
    def slope_mixer_flops_per_tok(self) -> int:
        return self.n_attn_layers * self.attn_decode_flops_per_tok_per_layer


def build_default_architectures(
    *,
    n_layers: int = DEFAULT_N_LAYERS,
    d_model: int = DEFAULT_D_MODEL,
    n_q_heads: int = DEFAULT_N_Q_HEADS,
    n_kv_heads: int = DEFAULT_N_KV_HEADS,
    head_dim: int = DEFAULT_HEAD_DIM,
    mla_lora_rank: int = DEFAULT_MLA_LORA_RANK,
    mla_rope_dim: int = DEFAULT_MLA_ROPE_DIM,
    kv_dtype_bytes: int = 2,
    state_dtype_bytes: int = 4,
    gdn_n_heads: int = 32,
    gdn_head_dim: int = 128,
    mamba_expand: int = 2,
    mamba_head_dim: int = 64,
    mamba_d_state: int = 128,
    conv_kernel: int = 4,
    titans_d_mem: int = 64,
    titans_n_heads: int = 32,
    titans_swa_window: int = 4096,
) -> dict[str, HybridArchSpec]:
    """Build standardized iso-depth (64-layer) architecture specs for simulation.

    Default parameters align with a 32B-class dense width (d_model=5120,
    n_q_heads=40, head_dim=128) with BF16 KV cache (2 B/elem) and FP32
    recurrent state (4 B/elem). ``n_layers`` must be divisible by 8 so 3:1 and
    7:1 ratios map cleanly to integer layer counts.
    """
    if n_layers % 8 != 0:
        raise ValueError(f"n_layers must be divisible by 8 for 3:1/7:1 ratios, got {n_layers}.")

    # GQA-8 per-layer KV cache and decode attention core FLOPs (2 * QK^T + 2 * PV).
    gqa_kv_b_per_tok = 2 * n_kv_heads * head_dim * kv_dtype_bytes
    gqa_flops_per_tok = 4 * n_q_heads * head_dim

    # Matrix-absorbed MLA per-layer latent cache (c_kv, k_r) and decode FLOPs.
    # Note: bytes drop 3.56x vs GQA-8, while d_lora=512 increases score/value FLOPs.
    mla_kv_b_per_tok = (mla_lora_rank + mla_rope_dim) * kv_dtype_bytes
    mla_flops_per_tok = 4 * n_q_heads * mla_lora_rank + 2 * n_q_heads * mla_rope_dim

    # Gated DeltaNet per-layer FP32 matrix state [H, d_k, d_v] + BF16 conv buffer.
    gdn_mat_bytes = gdn_n_heads * gdn_head_dim * gdn_head_dim * state_dtype_bytes
    gdn_conv_dim = 3 * gdn_n_heads * gdn_head_dim  # Q, K, V short causal conv1d
    gdn_conv_bytes = (conv_kernel - 1) * gdn_conv_dim * kv_dtype_bytes
    gdn_state_bytes = gdn_mat_bytes + gdn_conv_bytes
    gdn_rw_bytes = 2 * gdn_state_bytes  # read + write updated recurrent state
    # Decay (1) + retrieve S^T k (2) + outer update (2) + readout S^T q (2) = 7 * H * K * V.
    gdn_flops = 7 * gdn_n_heads * gdn_head_dim * gdn_head_dim

    # Mamba-2 SSD per-layer FP32 state [H, p, N] + BF16 conv buffer (configuration_mamba2.py).
    mamba_d_inner = mamba_expand * d_model
    mamba_n_heads = mamba_d_inner // mamba_head_dim
    mamba_ssm_bytes = mamba_n_heads * mamba_head_dim * mamba_d_state * state_dtype_bytes
    mamba_conv_dim = mamba_d_inner + 2 * mamba_d_state  # n_groups = 1
    mamba_conv_bytes = (conv_kernel - 1) * mamba_conv_dim * kv_dtype_bytes
    mamba_state_bytes = mamba_ssm_bytes + mamba_conv_bytes
    mamba_rw_bytes = 2 * mamba_state_bytes
    # Decay + B*x update (3) + C readout (2) = 5 * H * p * N.
    mamba_flops = 5 * mamba_n_heads * mamba_head_dim * mamba_d_state

    # Illustrative Titans-style MAC layer (arXiv:2501.00663): 2-layer MLP neural
    # memory (2 weight + 2 momentum matrices per head in FP32) + local SWA GQA-8.
    titans_mat_count = 4  # W1, W2 and their momentum buffers
    titans_state_bytes = (
        titans_n_heads * titans_mat_count * titans_d_mem * titans_d_mem * state_dtype_bytes
    )
    titans_rw_bytes = 2 * titans_state_bytes
    # Forward + grad wrt W1/W2 + momentum update + readout ~= 18 * H * d_mem^2.
    titans_flops = 18 * titans_n_heads * titans_d_mem * titans_d_mem

    l3_lin, l3_att = (3 * n_layers) // 4, n_layers // 4
    l7_lin, l7_att = (7 * n_layers) // 8, n_layers // 8

    specs = [
        HybridArchSpec(
            key="gqa8_full",
            label="Full GQA-8 (baseline)",
            n_layers=n_layers,
            n_linear_layers=0,
            n_attn_layers=n_layers,
            linear_type="none",
            attn_type="gqa8",
            linear_state_bytes_per_layer=0,
            linear_decode_rw_bytes_per_layer=0,
            linear_decode_flops_per_layer=0,
            attn_kv_bytes_per_tok_per_layer=gqa_kv_b_per_tok,
            attn_decode_flops_per_tok_per_layer=gqa_flops_per_tok,
            notes="64x GQA-8 softmax attention (BF16 KV).",
        ),
        HybridArchSpec(
            key="mla_full",
            label="Full MLA (r=512, d_r=64)",
            n_layers=n_layers,
            n_linear_layers=0,
            n_attn_layers=n_layers,
            linear_type="none",
            attn_type="mla",
            linear_state_bytes_per_layer=0,
            linear_decode_rw_bytes_per_layer=0,
            linear_decode_flops_per_layer=0,
            attn_kv_bytes_per_tok_per_layer=mla_kv_b_per_tok,
            attn_decode_flops_per_tok_per_layer=mla_flops_per_tok,
            notes="64x DeepSeek-V2/V3-style matrix-absorbed MLA (BF16 latent cache).",
        ),
        HybridArchSpec(
            key="gdn_pure",
            label="Pure Gated DeltaNet",
            n_layers=n_layers,
            n_linear_layers=n_layers,
            n_attn_layers=0,
            linear_type="gdn",
            attn_type="none",
            linear_state_bytes_per_layer=gdn_state_bytes,
            linear_decode_rw_bytes_per_layer=gdn_rw_bytes,
            linear_decode_flops_per_layer=gdn_flops,
            attn_kv_bytes_per_tok_per_layer=0,
            attn_decode_flops_per_tok_per_layer=0,
            notes="64x GDN (32x128x128 FP32 state + BF16 conv4).",
        ),
        HybridArchSpec(
            key="mamba2_pure",
            label="Pure Mamba-2 SSD",
            n_layers=n_layers,
            n_linear_layers=n_layers,
            n_attn_layers=0,
            linear_type="mamba2",
            attn_type="none",
            linear_state_bytes_per_layer=mamba_state_bytes,
            linear_decode_rw_bytes_per_layer=mamba_rw_bytes,
            linear_decode_flops_per_layer=mamba_flops,
            attn_kv_bytes_per_tok_per_layer=0,
            attn_decode_flops_per_tok_per_layer=0,
            notes="64x Mamba-2 (expand=2, hdim=64, d_state=128 FP32 + conv4).",
        ),
        # Each Titans MAC layer hosts both neural memory and a local SWA window.
        _build_titans_spec(
            n_layers=n_layers,
            titans_state_bytes=titans_state_bytes,
            titans_rw_bytes=titans_rw_bytes,
            titans_flops=titans_flops,
            gqa_kv_b_per_tok=gqa_kv_b_per_tok,
            gqa_flops_per_tok=gqa_flops_per_tok,
            swa_window=titans_swa_window,
        ),
        HybridArchSpec(
            key="hybrid_3_1_gdn_gqa",
            label="Hybrid 3:1 GDN:GQA-8",
            n_layers=n_layers,
            n_linear_layers=l3_lin,
            n_attn_layers=l3_att,
            linear_type="gdn",
            attn_type="gqa8",
            linear_state_bytes_per_layer=gdn_state_bytes,
            linear_decode_rw_bytes_per_layer=gdn_rw_bytes,
            linear_decode_flops_per_layer=gdn_flops,
            attn_kv_bytes_per_tok_per_layer=gqa_kv_b_per_tok,
            attn_decode_flops_per_tok_per_layer=gqa_flops_per_tok,
            notes="Qwen3-Next-style 3:1 ratio (48 GDN + 16 GQA-8).",
        ),
        HybridArchSpec(
            key="hybrid_7_1_gdn_gqa",
            label="Hybrid 7:1 GDN:GQA-8",
            n_layers=n_layers,
            n_linear_layers=l7_lin,
            n_attn_layers=l7_att,
            linear_type="gdn",
            attn_type="gqa8",
            linear_state_bytes_per_layer=gdn_state_bytes,
            linear_decode_rw_bytes_per_layer=gdn_rw_bytes,
            linear_decode_flops_per_layer=gdn_flops,
            attn_kv_bytes_per_tok_per_layer=gqa_kv_b_per_tok,
            attn_decode_flops_per_tok_per_layer=gqa_flops_per_tok,
            notes="7:1 ratio (56 GDN + 8 GQA-8).",
        ),
        HybridArchSpec(
            key="hybrid_7_1_mamba2_gqa",
            label="Hybrid 7:1 Mamba2:GQA-8",
            n_layers=n_layers,
            n_linear_layers=l7_lin,
            n_attn_layers=l7_att,
            linear_type="mamba2",
            attn_type="gqa8",
            linear_state_bytes_per_layer=mamba_state_bytes,
            linear_decode_rw_bytes_per_layer=mamba_rw_bytes,
            linear_decode_flops_per_layer=mamba_flops,
            attn_kv_bytes_per_tok_per_layer=gqa_kv_b_per_tok,
            attn_decode_flops_per_tok_per_layer=gqa_flops_per_tok,
            notes="Jamba-style 7:1 ratio (56 Mamba-2 + 8 GQA-8).",
        ),
        HybridArchSpec(
            key="hybrid_3_1_gdn_mla",
            label="Hybrid 3:1 GDN:MLA",
            n_layers=n_layers,
            n_linear_layers=l3_lin,
            n_attn_layers=l3_att,
            linear_type="gdn",
            attn_type="mla",
            linear_state_bytes_per_layer=gdn_state_bytes,
            linear_decode_rw_bytes_per_layer=gdn_rw_bytes,
            linear_decode_flops_per_layer=gdn_flops,
            attn_kv_bytes_per_tok_per_layer=mla_kv_b_per_tok,
            attn_decode_flops_per_tok_per_layer=mla_flops_per_tok,
            notes="Kimi Linear-style 3:1 ratio (48 GDN + 16 MLA).",
        ),
        HybridArchSpec(
            key="hybrid_7_1_gdn_mla",
            label="Hybrid 7:1 GDN:MLA",
            n_layers=n_layers,
            n_linear_layers=l7_lin,
            n_attn_layers=l7_att,
            linear_type="gdn",
            attn_type="mla",
            linear_state_bytes_per_layer=gdn_state_bytes,
            linear_decode_rw_bytes_per_layer=gdn_rw_bytes,
            linear_decode_flops_per_layer=gdn_flops,
            attn_kv_bytes_per_tok_per_layer=mla_kv_b_per_tok,
            attn_decode_flops_per_tok_per_layer=mla_flops_per_tok,
            notes="7:1 ratio (56 GDN + 8 MLA).",
        ),
    ]
    return {s.key: s for s in specs}


class _TitansLayerHybridSpec(HybridArchSpec):
    """Spec where each layer hosts *both* neural memory and a local SWA window."""

    @property
    def slope_bytes_per_tok(self) -> int:
        # Capped at swa_window; slope is 0 beyond the local attention window.
        return self.n_layers * self.attn_kv_bytes_per_tok_per_layer

    @property
    def slope_mixer_flops_per_tok(self) -> int:
        return self.n_layers * self.attn_decode_flops_per_tok_per_layer


def _build_titans_spec(
    *,
    n_layers: int,
    titans_state_bytes: int,
    titans_rw_bytes: int,
    titans_flops: int,
    gqa_kv_b_per_tok: int,
    gqa_flops_per_tok: int,
    swa_window: int,
) -> HybridArchSpec:
    return _TitansLayerHybridSpec(
        key="titans_mac_swa4k",
        label="Titans-style Mem+SWA-4K",
        n_layers=n_layers,
        n_linear_layers=n_layers,
        n_attn_layers=0,
        linear_type="titans_mac",
        attn_type="gqa8",
        linear_state_bytes_per_layer=titans_state_bytes,
        linear_decode_rw_bytes_per_layer=titans_rw_bytes,
        linear_decode_flops_per_layer=titans_flops,
        attn_kv_bytes_per_tok_per_layer=gqa_kv_b_per_tok,
        attn_decode_flops_per_tok_per_layer=gqa_flops_per_tok,
        swa_window=swa_window,
        notes="Illustrative Titans MAC: 2-layer MLP mem (d=64, 32 heads) + W=4096 SWA GQA-8 per layer.",
    )


def _effective_attn_len(arch: HybridArchSpec, seq_len: int) -> int:
    if seq_len < 0:
        raise ValueError(f"seq_len must be >= 0, got {seq_len}.")
    if arch.swa_window is not None:
        return min(seq_len, arch.swa_window)
    return seq_len


def bytes_per_sequence(arch: HybridArchSpec, seq_len: int) -> int:
    """Analytical state + KV cache bytes held per active sequence at ``seq_len``."""
    eff_len = _effective_attn_len(arch, seq_len)
    return arch.fixed_bytes_per_seq + eff_len * arch.slope_bytes_per_tok


def decode_mixer_hbm_bytes_per_token(arch: HybridArchSpec, seq_len: int) -> int:
    """Analytical HBM bytes read+written by sequence-mixer layers per decode token."""
    eff_len = _effective_attn_len(arch, seq_len)
    linear_rw = arch.n_linear_layers * arch.linear_decode_rw_bytes_per_layer
    attn_read = eff_len * arch.slope_bytes_per_tok
    attn_write = arch.slope_bytes_per_tok  # append 1 new token KV entry
    return linear_rw + attn_read + attn_write


def decode_mixer_flops_per_token(arch: HybridArchSpec, seq_len: int) -> int:
    """Analytical sequence-mixer decode FLOPs per token (excludes FFN & projections)."""
    eff_len = _effective_attn_len(arch, seq_len)
    return arch.fixed_mixer_flops_per_tok + eff_len * arch.slope_mixer_flops_per_tok


def decode_total_flops_per_token(
    arch: HybridArchSpec,
    seq_len: int,
    active_params_b: float = DEFAULT_ACTIVE_PARAMS_B,
) -> float:
    """Analytical total decode FLOPs/token: linear projections/FFN (~2P) + mixer core."""
    dense_flops = 2.0 * active_params_b * 1e9
    return dense_flops + float(decode_mixer_flops_per_token(arch, seq_len))


def crossover_context_len(
    low_slope_arch: HybridArchSpec,
    high_slope_arch: HybridArchSpec,
    *,
    metric: Literal["memory", "flops", "decode_bw"] = "memory",
) -> float | None:
    """Exact context length L* where ``low_slope_arch`` <= ``high_slope_arch``.

    Assumes unbounded attention (no sliding-window cap). Returns ``None`` if
    slopes are equal or no positive finite crossover exists.
    """
    if low_slope_arch.swa_window is not None or high_slope_arch.swa_window is not None:
        return None
    if metric == "memory":
        a0, a1 = low_slope_arch.fixed_bytes_per_seq, low_slope_arch.slope_bytes_per_tok
        b0, b1 = high_slope_arch.fixed_bytes_per_seq, high_slope_arch.slope_bytes_per_tok
    elif metric == "flops":
        a0, a1 = (
            low_slope_arch.fixed_mixer_flops_per_tok,
            low_slope_arch.slope_mixer_flops_per_tok,
        )
        b0, b1 = (
            high_slope_arch.fixed_mixer_flops_per_tok,
            high_slope_arch.slope_mixer_flops_per_tok,
        )
    elif metric == "decode_bw":
        a0 = (
            low_slope_arch.n_linear_layers * low_slope_arch.linear_decode_rw_bytes_per_layer
            + low_slope_arch.slope_bytes_per_tok
        )
        a1 = low_slope_arch.slope_bytes_per_tok
        b0 = (
            high_slope_arch.n_linear_layers * high_slope_arch.linear_decode_rw_bytes_per_layer
            + high_slope_arch.slope_bytes_per_tok
        )
        b1 = high_slope_arch.slope_bytes_per_tok
    else:
        raise ValueError(f"Unsupported metric {metric!r}; expected 'memory', 'flops', or 'decode_bw'.")

    slope_diff = b1 - a1
    if slope_diff <= 0:
        return None
    intercept_diff = a0 - b0
    if intercept_diff <= 0:
        return 0.0
    return float(intercept_diff / slope_diff)


def max_concurrent_batch_size(
    arch: HybridArchSpec,
    seq_len: int,
    gpu_total_gb: float,
    *,
    weights_gb: float = DEFAULT_FP8_WEIGHTS_GB,
    runtime_overhead_gb: float = DEFAULT_RUNTIME_OVERHEAD_GB,
) -> int:
    """Analytical max concurrent sequences fitting in GPU HBM (decimal GB = 1e9 B)."""
    budget_bytes = (gpu_total_gb - weights_gb - runtime_overhead_gb) * 1e9
    if budget_bytes <= 0:
        return 0
    per_seq = bytes_per_sequence(arch, seq_len)
    if per_seq <= 0:
        return 0
    return int(budget_bytes // per_seq)


def _fmt_bytes(num_bytes: float) -> str:
    if num_bytes >= 1e9:
        return f"{num_bytes / 1e9:.2f} GB"
    if num_bytes >= 1e6:
        return f"{num_bytes / 1e6:.1f} MB"
    return f"{num_bytes / 1e3:.1f} KB"


def _fmt_ctx(seq_len: int) -> str:
    if seq_len >= 1048576:
        return f"{seq_len // 1048576}M"
    return f"{seq_len // 1024}K"


def run_benchmark() -> str:
    """Run CPU Gated DeltaNet parity checks and analytical hybrid scaling tables."""
    torch.set_num_threads(1)

    parity_cases = [
        verify_gated_delta_parity(
            name="fp32 multi-chunk (T=128, C=32)",
            seq_len=128,
            chunk_size=32,
            dtype=torch.float32,
            seed=42,
        ),
        verify_gated_delta_parity(
            name="fp32 single-chunk parallel (T=64, C=64)",
            seq_len=64,
            chunk_size=64,
            dtype=torch.float32,
            seed=11,
        ),
        verify_gated_delta_parity(
            name="fp32 unaligned tail (T=113, C=32)",
            seq_len=113,
            chunk_size=32,
            dtype=torch.float32,
            seed=99,
        ),
        verify_gated_delta_parity(
            name="fp64 multi-chunk (T=128, C=32)",
            seq_len=128,
            chunk_size=32,
            dtype=torch.float64,
            seed=42,
        ),
        verify_prefill_then_decode_parity(
            seq_len=128,
            prefill_len=99,
            chunk_size=32,
            dtype=torch.float32,
            seed=7,
        ),
    ]

    archs = build_default_architectures()
    ordered_keys = [
        "gqa8_full",
        "mla_full",
        "gdn_pure",
        "mamba2_pure",
        "titans_mac_swa4k",
        "hybrid_3_1_gdn_gqa",
        "hybrid_7_1_gdn_gqa",
        "hybrid_7_1_mamba2_gqa",
        "hybrid_3_1_gdn_mla",
        "hybrid_7_1_gdn_mla",
    ]
    ordered = [archs[k] for k in ordered_keys]

    lines: list[str] = []
    lines.append("# Hybrid Linear-Attention / SSM Benchmark & Analytical Scaling Report")
    lines.append("")
    lines.append("## 1. Executable CPU PyTorch Parity Check: Gated DeltaNet (`arXiv:2412.06464`)")
    lines.append("")
    lines.append(
        "Measured on CPU (`torch.set_num_threads(1)`, `B=2`, `H=4`, `d_k=d_v=64`, "
        "L2-normalized `q`/`k`, negative log-decay `g` in `[log(0.85), log(0.995)]`, "
        "`beta` in `[0.05, 0.95]`, non-zero initial state):"
    )
    lines.append("")
    lines.append(
        "| Case | Dtype | Max |Δout| | Max |Δstate| | Rel L2 | Cosine Sim | Ref (ms) | Chunk/Handoff (ms) |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for r in parity_cases:
        lines.append(
            f"| {r.name} | `{r.dtype}` | `{r.max_abs_diff_out:.2e}` | "
            f"`{r.max_abs_diff_state:.2e}` | `{r.rel_l2_diff_out:.2e}` | "
            f"`{r.cosine_sim_out:.8f}` | {r.elapsed_ms_ref:.2f} | {r.elapsed_ms_cand:.2f} |"
        )

    lines.append("")
    lines.append(
        f"## 2. Per-Sequence State + KV Cache Memory ({SIMULATION_LABEL})"
    )
    lines.append("")
    lines.append(
        "> **Note:** Sections 2--5 are **"
        f"{SIMULATION_LABEL}** for an iso-depth 64-layer model "
        "(`d_model=5120`, `n_q=40`, `n_kv=8`, `head_dim=128`, BF16 KV cache = 2 B/elem, "
        "FP32 recurrent state = 4 B/elem, `MLA r=512 + d_r=64`). "
        "Decimal units (`1 MB = 1e6 B`, `1 GB = 1e9 B`)."
    )
    lines.append("")
    ctx_hdr = " | ".join(_fmt_ctx(c) for c in CONTEXT_LENGTHS)
    lines.append(
        f"| Architecture | Fixed State | KV Slope (B/tok) | {ctx_hdr} |"
    )
    lines.append("|---|---:|---:|" + "---:|" * len(CONTEXT_LENGTHS))
    for a in ordered:
        slope_str = (
            f"{a.slope_bytes_per_tok:,} (cap {a.swa_window // 1024}K)"
            if a.swa_window is not None
            else f"{a.slope_bytes_per_tok:,}"
        )
        vals = " | ".join(_fmt_bytes(bytes_per_sequence(a, c)) for c in CONTEXT_LENGTHS)
        lines.append(
            f"| {a.label} | {_fmt_bytes(a.fixed_bytes_per_seq)} | {slope_str} | {vals} |"
        )

    lines.append("")
    lines.append(f"## 3. Exact Crossover Context Lengths ({SIMULATION_LABEL})")
    lines.append("")
    lines.append(
        "| Comparison (lower-slope vs. baseline) | Memory Crossover (tok) | "
        "Decode HBM-Traffic Crossover (tok) | Mixer-FLOPs Crossover (tok) |"
    )
    lines.append("|---|---:|---:|---:|")
    pairs = [
        ("gdn_pure", "gqa8_full"),
        ("gdn_pure", "mla_full"),
        ("mamba2_pure", "gqa8_full"),
        ("mamba2_pure", "mla_full"),
        ("hybrid_3_1_gdn_gqa", "gqa8_full"),
        ("hybrid_7_1_gdn_gqa", "gqa8_full"),
        ("hybrid_7_1_mamba2_gqa", "gqa8_full"),
        ("hybrid_3_1_gdn_gqa", "mla_full"),
        ("hybrid_7_1_gdn_gqa", "mla_full"),
        ("hybrid_3_1_gdn_mla", "mla_full"),
        ("hybrid_7_1_gdn_mla", "mla_full"),
    ]
    for low_k, high_k in pairs:
        low_a, high_a = archs[low_k], archs[high_k]
        m_x = crossover_context_len(low_a, high_a, metric="memory")
        bw_x = crossover_context_len(low_a, high_a, metric="decode_bw")
        f_x = crossover_context_len(low_a, high_a, metric="flops")
        fmt_x = lambda v: "N/A" if v is None else f"{math.ceil(v):,}"
        lines.append(
            f"| {low_a.label} vs. {high_a.label} | {fmt_x(m_x)} | {fmt_x(bw_x)} | {fmt_x(f_x)} |"
        )

    lines.append("")
    lines.append(
        f"## 4. Decode Sequence-Mixer & Total FLOPs / Token ({SIMULATION_LABEL})"
    )
    lines.append("")
    lines.append(
        "Total FLOPs/tok adds dense projection + FFN baseline `2 * 32.8B = 65.6 GFLOPs/tok` "
        "to sequence-mixer FLOPs (1 MAC = 2 FLOPs; excludes O(1) MLA weight-absorption GEMMs):"
    )
    lines.append("")
    lines.append(
        "| Architecture | 4K Mixer (GF) | 128K Mixer (GF) | 1M Mixer (GF) | "
        "128K Total (GF) | 1M Total (GF) | 1M Mix/Total |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for a in ordered:
        m4 = decode_mixer_flops_per_token(a, 4096) / 1e9
        m128 = decode_mixer_flops_per_token(a, 131072) / 1e9
        m1m = decode_mixer_flops_per_token(a, 1048576) / 1e9
        t128 = decode_total_flops_per_token(a, 131072) / 1e9
        t1m = decode_total_flops_per_token(a, 1048576) / 1e9
        pct_1m = (m1m / t1m) * 100.0
        lines.append(
            f"| {a.label} | {m4:.2f} | {m128:.2f} | {m1m:.2f} | "
            f"{t128:.2f} | {t1m:.2f} | {pct_1m:.1f}% |"
        )

    lines.append("")
    lines.append(
        f"## 5. Max Concurrent Batch Size on 80 GB & 141 GB GPUs ({SIMULATION_LABEL})"
    )
    lines.append("")
    lines.append(
        f"Budget assumes `{DEFAULT_FP8_WEIGHTS_GB:.1f} GB` FP8 weights + "
        f"`{DEFAULT_RUNTIME_OVERHEAD_GB:.1f} GB` activation/CUDA overhead "
        f"-> `43.2 GB` cache budget on 80 GB (H100-class) and `104.2 GB` on 141 GB (H200-class)."
    )
    lines.append("")
    lines.append(
        "| Architecture | 80GB: 4K | 16K | 64K | 128K | 512K | 1M | "
        "141GB: 4K | 16K | 64K | 128K | 512K | 1M |"
    )
    lines.append("|---|" + "---:|" * (2 * len(CONTEXT_LENGTHS)))
    for a in ordered:
        b80 = " | ".join(
            str(max_concurrent_batch_size(a, c, 80.0)) for c in CONTEXT_LENGTHS
        )
        b141 = " | ".join(
            str(max_concurrent_batch_size(a, c, 141.0)) for c in CONTEXT_LENGTHS
        )
        lines.append(f"| {a.label} | {b80} | {b141} |")

    return "\n".join(lines)


if __name__ == "__main__":
    print(run_benchmark())
