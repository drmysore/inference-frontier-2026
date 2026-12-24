"""Joint DSA/NSA Sparse Token Budget + KIVI 2/4-Bit KV Compression with Recall Guardrails.

Wave-2 composite module implementing Idea 9 from ``docs/research/inference_innovations.md``,
reusing Wave-1 and core primitives without duplicating them:
  - ``sparse_attn``: ``LightningIndexer``, ``dense_causal_attention``,
    ``dsa_lightning_indexer_attention``, ``nsa_sparse_attention``,
    ``make_synthetic_needle_task``, ``DECODE_COST_SPECS``.
  - ``kv_lowbit``: ``quantize_groupwise_asymmetric``, ``dequantize_groupwise_asymmetric``,
    ``quantize_fp8_kv``, ``dequantize_fp8_kv``, ``kv_memory_breakdown``.
  - ``kv_eviction``: ``evict_kv_cache`` (sink/recent eviction baseline & protection).
  - ``mla_kv``: ``apply_rope``, ``MLAAttention`` (pre-RoPE K & decoupled ``k_r`` protection).
  - ``hw_sim``: ``HARDWARE_PRESETS``, ``MODEL_PRESETS``, ``MEMORY_EFFICIENCY``.

DISCLAIMER:
    HBM bandwidth, resident cache capacity, and latency numbers produced by
    ``estimate_joint_kv_costs`` are an **analytical simulation, not hardware
    measurement**. Accuracy, Recall@k, Spearman rank correlation, needle/fact
    recall, and adaptive-k trigger rates are measured in real single-thread CPU
    PyTorch on synthetic workloads without trained checkpoints; the DSA indexer
    uses a Johnson-Lindenstrauss low-dim projection proxy rather than a
    KL-warmed-up LightningIndexer.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal, Sequence

import torch
import torch.nn.functional as F

from inference_frontier.hw_sim import (
    HARDWARE_PRESETS,
    MEMORY_EFFICIENCY,
    MODEL_PRESETS,
    HardwareSpec,
)
from inference_frontier.kv_eviction import evict_kv_cache
from inference_frontier.kv_lowbit import (
    Granularity,
    dequantize_fp8_kv,
    dequantize_groupwise_asymmetric,
    kv_memory_breakdown,
    quantize_fp8_kv,
    quantize_groupwise_asymmetric,
)
from inference_frontier.mla_kv import MLAAttention, apply_rope
from inference_frontier.sparse_attn import (
    DECODE_COST_SPECS,
    LightningIndexer,
    dense_causal_attention,
    dsa_lightning_indexer_attention,
    make_synthetic_needle_task,
    nsa_sparse_attention,
)

IndexerPrecision = Literal["fp16", "fp8", "int4", "int2"]
TaskKind = Literal["single_needle", "multi_needle", "dense_32fact"]
ArchLayoutKey = Literal["llama3_70b_gqa8", "deepseek_v3_2_mla"]


@dataclass(frozen=True)
class GuardrailConfig:
    """Recall guardrails for joint sparse selection + low-bit KV storage."""

    num_sinks: int = 4
    residual_window: int = 64
    k_ladder: tuple[int, ...] = (64, 128, 256, 512)
    entropy_threshold: float = 0.35
    coverage_threshold: float = 0.95
    score_temperature: float = 2.0
    pre_rope_k: bool = True
    protect_mla_kr: bool = True


@dataclass(frozen=True)
class JointEvalMetrics:
    """Measured CPU PyTorch recall, rank fidelity, and error metrics for one run."""

    task: str
    method: str
    seq_len: int
    k_budget: int
    mean_k_used: float
    kv_bits: int
    idx_precision: str
    residual_window: int
    num_sinks: int
    recall_at_k: float
    needle_or_fact_recall: float
    mass_recall: float
    spearman_rank: float
    attn_cosine_sim: float
    l2_error: float
    adaptive_trigger_rate: float
    indexer_entropy_mean: float
    indexer_coverage_mean: float


@dataclass(frozen=True)
class IndexerAblationRow:
    """Measured CPU sensitivity to LightningIndexer key quantization precision."""

    task: str
    idx_precision: str
    recall_at_k: float
    needle_or_fact_recall: float
    spearman_vs_fp16_idx: float
    spearman_vs_dense_attn: float
    attn_cosine_sim: float
    indexer_bytes_per_tok_layer: float


@dataclass(frozen=True)
class ResidualAblationRow:
    """Measured CPU sensitivity to FP16 residual window R and sink protection."""

    task: str
    residual_window: int
    num_sinks: int
    recall_at_k: float
    needle_or_fact_recall: float
    spearman_rank: float
    attn_cosine_sim: float
    l2_error: float
    effective_bpe: float


@dataclass(frozen=True)
class RoPEAndMLAAblationRow:
    """Measured CPU RoPE smearing & MLA decoupled k_r protection ablation."""

    arch: str
    mode: str
    attn_cosine_sim: float
    spearman_rank: float
    l2_error: float
    max_logit_error: float
    bytes_per_tok_layer: float
    compression_vs_fp16: float


@dataclass(frozen=True)
class JointCostRow:
    """Analytical decode cache capacity vs. step read-BW simulation (NOT measured)."""

    arch_key: str
    hardware_key: str
    method: str
    seq_len: int
    top_k: int
    kv_scheme: str
    kv_bits: int
    group_size: int
    residual_window: int
    num_sinks: int
    idx_precision: str
    dense_fp16_cache_gb: float
    main_kv_cache_gb: float
    aux_cache_gb: float
    total_cache_gb: float
    fits_kv_in_hbm: bool
    quant_only_saving_vs_fp16: float
    capacity_saving_main_vs_fp16: float
    capacity_saving_total_vs_fp16: float
    read_main_quant_gb: float
    read_protected_fp16_gb: float
    read_indexer_gb: float
    read_compressed_gb: float
    read_per_step_gb: float
    read_bw_saving_vs_fp16: float
    naive_compound_factor: float
    hbm_time_ms: float
    simulation_tag: str = "analytical_simulation"


# ---------------------------------------------------------------------------
# Rank correlation & synthetic workload helpers
# ---------------------------------------------------------------------------


def _average_ranks_1d(x: torch.Tensor) -> torch.Tensor:
    """Compute 1-based average ranks with exact tie handling for a 1D tensor."""
    n = x.numel()
    if n == 0:
        return x.float()
    xf = x.detach().to(dtype=torch.float64)
    order = torch.argsort(xf, stable=True)
    sorted_vals = xf[order]
    _, inverse, counts = torch.unique_consecutive(
        sorted_vals, return_inverse=True, return_counts=True
    )
    ends = torch.cumsum(counts, dim=0).to(dtype=torch.float64)
    starts = ends - counts.to(dtype=torch.float64) + 1.0
    group_avg_ranks = 0.5 * (starts + ends)
    ranks = torch.empty(n, dtype=torch.float64, device=x.device)
    ranks[order] = group_avg_ranks[inverse]
    return ranks


def spearman_rank_correlation(x: torch.Tensor, y: torch.Tensor) -> float:
    """Compute Spearman rank correlation between flattened tensors ``x`` and ``y``."""
    xf = x.detach().reshape(-1).to(dtype=torch.float64)
    yf = y.detach().reshape(-1).to(dtype=torch.float64)
    if xf.numel() != yf.numel():
        raise ValueError(f"Input lengths must match, got {xf.numel()} vs {yf.numel()}")
    if xf.numel() < 2:
        return 1.0

    # Replace -inf with a strictly smaller finite sentinel so masked entries tie at the bottom.
    def _clean_neginf(t: torch.Tensor) -> torch.Tensor:
        finite = torch.isfinite(t)
        if finite.all():
            return t
        if not finite.any():
            return torch.zeros_like(t)
        min_fin = t[finite].min()
        return torch.where(finite, t, min_fin - 1.0)

    rx = _average_ranks_1d(_clean_neginf(xf))
    ry = _average_ranks_1d(_clean_neginf(yf))
    dx = rx - rx.mean()
    dy = ry - ry.mean()
    denom = torch.sqrt((dx * dx).sum() * (dy * dy).sum()).item()
    if denom == 0.0:
        return 0.0
    return float((dx * dy).sum().item() / denom)


def _mean_head_spearman(ref_scores: torch.Tensor, cand_scores: torch.Tensor) -> float:
    """Average Spearman rank correlation across batch and head rows of ``(B, H, T)``."""
    r = ref_scores.reshape(-1, ref_scores.shape[-1])
    c = cand_scores.reshape(-1, cand_scores.shape[-1])
    if r.shape[0] != c.shape[0]:
        raise ValueError(f"Leading batch/head dims differ: {r.shape[0]} vs {c.shape[0]}")
    vals = [spearman_rank_correlation(r[i], c[i]) for i in range(r.shape[0])]
    return float(sum(vals) / len(vals))


def make_dense_32fact_task(
    seq_len: int = 2048,
    n_facts: int = 32,
    n_q_heads: int = 8,
    n_kv_heads: int = 1,
    head_dim: int = 64,
    num_sinks: int = 4,
    residual_margin: int = 64,
    fact_logit: float = 10.0,
    sink_logit: float = 6.0,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[int]]:
    """Create a diffuse multi-fact extraction haystack (arXiv:2604.08426 proxy).

    Plants ``n_facts`` distinct key directions evenly across the non-sink,
    non-residual middle region. Each query head attends broadly to a disjoint
    subset of ``n_facts // n_q_heads`` facts (all ``n_facts`` matter jointly),
    producing high-entropy attention mass that defeats tight fixed top-k budgets.
    """
    if seq_len < 128:
        raise ValueError(f"seq_len must be >= 128, got {seq_len}")
    if head_dim < n_facts + 2:
        raise ValueError(
            f"head_dim ({head_dim}) must be >= n_facts + 2 ({n_facts + 2}) for orthogonal facts"
        )
    if n_facts % n_q_heads != 0:
        raise ValueError(f"n_facts ({n_facts}) must be divisible by n_q_heads ({n_q_heads})")

    gen = torch.Generator().manual_seed(seed)
    scale = 1.0 / math.sqrt(head_dim)

    k = F.normalize(torch.randn(1, n_kv_heads, seq_len, head_dim, generator=gen), dim=-1)
    v = F.normalize(torch.randn(1, n_kv_heads, seq_len, head_dim, generator=gen), dim=-1)

    # Orthonormal basis for sink + local + n_facts via QR decomposition.
    rand_mat = torch.randn(head_dim, n_facts + 2, generator=gen)
    q_ortho, _ = torch.linalg.qr(rand_mat, mode="reduced")
    sink_dir = q_ortho[:, 0]
    local_dir = q_ortho[:, 1]
    fact_dirs = [q_ortho[:, 2 + i] for i in range(n_facts)]

    k[:, :, :num_sinks, :] = F.normalize(sink_dir + 0.05 * k[:, :, :num_sinks, :], dim=-1)
    k[:, :, -8:, :] = F.normalize(k[:, :, -8:, :] + 0.45 * local_dir, dim=-1)

    lo = num_sinks + 8
    hi = max(lo + n_facts, seq_len - max(residual_margin, 16) - 8)
    span = max(1, hi - lo)
    fact_positions = [lo + int(round((i + 0.5) * span / n_facts)) for i in range(n_facts)]
    fact_positions = [min(seq_len - 16, max(num_sinks + 2, p)) for p in fact_positions]

    for i, pos in enumerate(fact_positions):
        k[:, :, pos, :] = fact_dirs[i]
        v[:, :, pos, :] = F.normalize(torch.randn(head_dim, generator=gen), dim=-1)

    facts_per_head = n_facts // n_q_heads
    q_heads: list[torch.Tensor] = []
    for h in range(n_q_heads):
        subset = fact_dirs[h * facts_per_head : (h + 1) * facts_per_head]
        fact_sum = torch.stack(subset, dim=0).sum(dim=0)
        qh = (fact_sum * fact_logit + sink_dir * sink_logit + local_dir * 3.5) / scale
        q_heads.append(qh)
    q = torch.stack(q_heads, dim=0).unsqueeze(0).unsqueeze(2)  # (1, H_q, 1, D)
    return q, k, v, fact_positions


def _build_task(
    task: TaskKind,
    seq_len: int,
    head_dim: int,
    n_q_heads: int,
    num_sinks: int,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[int]]:
    if task in ("single_needle", "multi_needle"):
        return make_synthetic_needle_task(
            seq_len=seq_len,
            task=task,
            n_q_heads=n_q_heads,
            n_kv_heads=1,
            head_dim=head_dim,
            num_sinks=num_sinks,
            seed=seed,
        )
    if task == "dense_32fact":
        return make_dense_32fact_task(
            seq_len=seq_len,
            n_facts=32,
            n_q_heads=n_q_heads,
            n_kv_heads=1,
            head_dim=head_dim,
            num_sinks=num_sinks,
            seed=seed,
        )
    raise ValueError(f"Unsupported task: {task!r}")


# ---------------------------------------------------------------------------
# Guardrailed KIVI quantization & quantized LightningIndexer
# ---------------------------------------------------------------------------


def quantize_dequantize_kivi_guarded(
    k: torch.Tensor,
    v: torch.Tensor,
    bits: int = 2,
    group_size: int = 64,
    num_sinks: int = 4,
    residual_window: int = 64,
    k_granularity: Granularity = "per_channel",
    v_granularity: Granularity = "per_token",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize/dequantize KV with optional FP16 sink and residual guardrails.

    Reuses ``kv_lowbit.quantize_groupwise_asymmetric`` and
    ``dequantize_groupwise_asymmetric`` on the non-sink slice ``[:, :, num_sinks:, :]``.
    """
    seq_len = k.shape[2]
    n_sinks = min(max(num_sinks, 0), seq_len)

    if n_sinks == 0:
        qk = quantize_groupwise_asymmetric(
            k, bits=bits, group_size=group_size, granularity=k_granularity,
            residual_window=residual_window,
        )
        qv = quantize_groupwise_asymmetric(
            v, bits=bits, group_size=group_size, granularity=v_granularity,
            residual_window=residual_window,
        )
        return dequantize_groupwise_asymmetric(qk), dequantize_groupwise_asymmetric(qv)

    k_sink = k[:, :, :n_sinks, :].to(dtype=torch.float16).to(dtype=k.dtype)
    v_sink = v[:, :, :n_sinks, :].to(dtype=torch.float16).to(dtype=v.dtype)
    k_mid = k[:, :, n_sinks:, :]
    v_mid = v[:, :, n_sinks:, :]
    if k_mid.shape[2] == 0:
        return k_sink, v_sink

    qk = quantize_groupwise_asymmetric(
        k_mid, bits=bits, group_size=group_size, granularity=k_granularity,
        residual_window=residual_window,
    )
    qv = quantize_groupwise_asymmetric(
        v_mid, bits=bits, group_size=group_size, granularity=v_granularity,
        residual_window=residual_window,
    )
    k_hat = torch.cat((k_sink, dequantize_groupwise_asymmetric(qk)), dim=2)
    v_hat = torch.cat((v_sink, dequantize_groupwise_asymmetric(qv)), dim=2)
    return k_hat, v_hat


def quantize_indexer_keys(
    k_idx: torch.Tensor,
    precision: IndexerPrecision = "int4",
    group_size: int = 32,
) -> torch.Tensor:
    """Quantize/dequantize shared MQA indexer keys ``(B, L, d_idx)``."""
    if precision == "fp16":
        return k_idx.to(dtype=torch.float16).to(dtype=k_idx.dtype)
    k4 = k_idx.unsqueeze(1)  # (B, 1, L, d_idx)
    if precision == "fp8":
        q = quantize_fp8_kv(k4, per_token=True)
        return dequantize_fp8_kv(q).squeeze(1)
    if precision in ("int4", "int2"):
        bits = 4 if precision == "int4" else 2
        q = quantize_groupwise_asymmetric(
            k4, bits=bits, group_size=group_size, granularity="per_token", residual_window=0
        )
        return dequantize_groupwise_asymmetric(q).squeeze(1)
    raise ValueError(f"Unsupported idx_precision: {precision!r}")


def indexer_bytes_per_tok_layer(
    precision: IndexerPrecision,
    index_dim: int = 128,
    group_size: int = 64,
) -> float:
    """Exact bytes/token/layer for shared MQA indexer keys + scale/zp metadata."""
    if precision == "fp16":
        return float(index_dim * 2)
    if precision == "fp8":
        if index_dim == 128:
            # Matches DECODE_COST_SPECS['deepseek_v3_2_mla_fp8'].indexer_bytes_per_tok_layer (132 B).
            return float(DECODE_COST_SPECS["deepseek_v3_2_mla_fp8"].indexer_bytes_per_tok_layer)
        n_blocks = math.ceil(index_dim / 128)
        return float(index_dim + n_blocks * 4)
    if precision in ("int4", "int2"):
        bits = 4 if precision == "int4" else 2
        code_bytes = (index_dim * bits + 7) // 8
        n_groups = math.ceil(index_dim / group_size)
        meta_bytes = n_groups * 4  # FP16 scale (2 B) + FP16 zero-point (2 B)
        return float(code_bytes + meta_bytes)
    raise ValueError(f"Unsupported idx_precision: {precision!r}")


def _compute_indexer_scores(
    q: torch.Tensor,
    k: torch.Tensor,
    index_dim: int = 32,
    idx_precision: IndexerPrecision = "fp16",
    idx_group_size: int = 32,
    seed: int = 0,
) -> torch.Tensor:
    """Compute MQA LightningIndexer scores ``(B, q_len, kv_len)`` using JL proxy."""
    _, h_q, q_len, d_head = q.shape
    kv_len = k.shape[2]
    gen = torch.Generator(device=q.device).manual_seed(seed)
    proj = torch.randn(d_head, index_dim, generator=gen, device=q.device, dtype=q.dtype)
    proj = proj / math.sqrt(d_head)

    k_shared = k.mean(dim=1)  # (B, kv_len, d_head)
    k_idx = torch.matmul(k_shared, proj)
    k_idx_q = quantize_indexer_keys(k_idx, precision=idx_precision, group_size=idx_group_size)
    q_idx = torch.matmul(q, proj)  # (B, H_q, q_len, index_dim)

    indexer = LightningIndexer(d_model=d_head, n_index_heads=h_q, index_dim=index_dim)
    q_pos = torch.arange(kv_len - q_len, kv_len, device=q.device, dtype=torch.long)
    return indexer.score_from_qk(q_idx, k_idx_q, q_positions=q_pos)


def _indexer_pool_stats(
    idx_scores_1d: torch.Tensor,
    num_sinks: int,
    residual_window: int,
    k_mid: int,
    score_temperature: float,
) -> tuple[torch.Tensor, float, float]:
    """Return ``(probs, entropy_norm, coverage_at_k_mid)`` over the middle pool."""
    seq_len = idx_scores_1d.numel()
    n_sinks = min(max(num_sinks, 0), seq_len)
    n_res = min(max(residual_window, 0), seq_len - n_sinks)
    cand = idx_scores_1d[n_sinks : seq_len - n_res].float()
    n_cand = cand.numel()
    if n_cand <= 1:
        return torch.ones(max(n_cand, 1), device=idx_scores_1d.device), 0.0, 1.0
    finite_mask = torch.isfinite(cand)
    finite_vals = cand[finite_mask]
    mean = finite_vals.mean()
    std = finite_vals.std().clamp_min(1e-6)
    z = torch.where(finite_mask, (cand - mean) / std, torch.full_like(cand, float("-inf")))
    probs = F.softmax(z * score_temperature, dim=-1)
    log_probs = torch.log(probs.clamp_min(1e-12))
    entropy_norm = float(-(probs * log_probs).sum().item() / math.log(float(n_cand)))
    k_eff = min(n_cand, max(1, k_mid))
    cov = float(torch.topk(probs, k=k_eff).values.sum().item())
    return probs, entropy_norm, cov


def _select_adaptive_k(
    idx_scores_1d: torch.Tensor,
    k_ladder: Sequence[int],
    num_sinks: int,
    residual_window: int,
    entropy_threshold: float,
    coverage_threshold: float,
    score_temperature: float,
) -> tuple[int, bool, float, float]:
    """Choose middle-pool sparse top-k strictly from indexer scores (zero oracle leakage).

    Stage 1 (peaked query gate): stay at ``k_ladder[0]`` if normalized z-scored
    entropy is at or below ``entropy_threshold`` AND coverage meets
    ``coverage_threshold``. Stage 2 (diffuse query widening): step up
    ``k_ladder`` until coverage reaches ``coverage_threshold`` (or max ladder).
    """
    ordered_ladder = sorted(set(int(k) for k in k_ladder if k >= 1))
    if not ordered_ladder:
        raise ValueError("k_ladder must contain at least one positive integer")

    probs, entropy_norm, cov_at_k0 = _indexer_pool_stats(
        idx_scores_1d, num_sinks, residual_window, ordered_ladder[0], score_temperature
    )
    n_cand = probs.numel()
    if n_cand <= 1:
        return ordered_ladder[0], False, entropy_norm, cov_at_k0

    if entropy_norm <= entropy_threshold and cov_at_k0 >= coverage_threshold:
        return ordered_ladder[0], False, entropy_norm, cov_at_k0

    k_chosen = ordered_ladder[-1]
    for k_step in ordered_ladder[1:]:
        cov = float(torch.topk(probs, k=min(n_cand, k_step)).values.sum().item())
        if cov >= coverage_threshold:
            k_chosen = k_step
            break
    return k_chosen, k_chosen > ordered_ladder[0], entropy_norm, cov_at_k0


def sparse_kivi_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    top_k: int = 64,
    kv_bits: int | None = 2,
    group_size: int = 64,
    idx_precision: IndexerPrecision = "int4",
    idx_group_size: int = 32,
    index_dim: int = 32,
    guardrails: GuardrailConfig | None = None,
    use_adaptive_k: bool = False,
    protect_sinks_and_window: bool = False,
    seed: int = 0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor | float | int | bool]]:
    """Run joint DSA sparse selection + optional KIVI quantization + guardrails.

    When ``protect_sinks_and_window=True``, sinks ``[0 : num_sinks]`` and the
    trailing ``residual_window`` tokens stay in FP16 and are always retained via
    ``kv_eviction.evict_kv_cache(..., policy='sink_recent')`` **in addition to**
    ``top_k`` sparse tokens chosen from the KIVI-quantized middle pool, matching
    the cost equation ``B_step = L*b_idx + k*b_kv_q + (sinks+R)*b_fp16``.
    """
    cfg = guardrails if guardrails is not None else GuardrailConfig()
    _, h_q, q_len, d_head = q.shape
    kv_len = k.shape[2]
    if q_len != 1:
        raise ValueError(f"Decode path expects q_len=1, got {q_len}")
    if top_k < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}")

    n_sinks = min(cfg.num_sinks, kv_len) if protect_sinks_and_window else 0
    res_win = min(cfg.residual_window, kv_len - n_sinks) if protect_sinks_and_window else 0

    if kv_bits is None:
        k_store, v_store = k, v
    else:
        k_store, v_store = quantize_dequantize_kivi_guarded(
            k,
            v,
            bits=kv_bits,
            group_size=group_size,
            num_sinks=n_sinks,
            residual_window=res_win,
        )

    idx_scores = _compute_indexer_scores(
        q,
        k,
        index_dim=index_dim,
        idx_precision=idx_precision,
        idx_group_size=idx_group_size,
        seed=seed,
    )  # (B, 1, kv_len)

    if use_adaptive_k:
        k_mid_budget, triggered, ent_norm, cov_k0 = _select_adaptive_k(
            idx_scores[0, 0],
            k_ladder=cfg.k_ladder,
            num_sinks=n_sinks,
            residual_window=res_win,
            entropy_threshold=cfg.entropy_threshold,
            coverage_threshold=cfg.coverage_threshold,
            score_temperature=cfg.score_temperature,
        )
    else:
        k_mid_budget = top_k
        triggered = False
        _, ent_norm, cov_k0 = _indexer_pool_stats(
            idx_scores[0, 0], n_sinks, res_win, top_k, cfg.score_temperature
        )

    if protect_sinks_and_window and (n_sinks > 0 or res_win > 0):
        # Reuse kv_eviction.evict_kv_cache (sink_recent) to get exact protected sink+recent indices.
        dummy_k = torch.zeros(1, kv_len, 1, device=q.device)
        dummy_scores = torch.zeros(kv_len, device=q.device)
        _, _, prot_idx = evict_kv_cache(
            dummy_k,
            dummy_k,
            dummy_scores,
            budget=min(kv_len, n_sinks + res_win),
            num_sinks=n_sinks,
            recent_window=res_win,
            policy="sink_recent",
        )
        n_mid_avail = kv_len - int(prot_idx.numel())
        n_mid_sel = min(k_mid_budget, n_mid_avail)
        if n_mid_sel >= n_mid_avail:
            selected_idx = torch.arange(kv_len, device=q.device, dtype=torch.long)
        elif n_mid_sel > 0:
            mid_scores = idx_scores[0, 0].clone()
            mid_scores[prot_idx] = float("-inf")
            mid_top = torch.topk(mid_scores, k=n_mid_sel).indices
            selected_idx = torch.cat((prot_idx, mid_top)).sort().values
        else:
            selected_idx = prot_idx.sort().values
    else:
        k_eff = min(k_mid_budget, kv_len)
        if k_eff >= kv_len:
            selected_idx = torch.arange(kv_len, device=q.device, dtype=torch.long)
        else:
            indexer = LightningIndexer(d_model=d_head, n_index_heads=h_q, index_dim=index_dim)
            selected_idx = indexer.select_topk(idx_scores, top_k=k_eff)[0, 0]

    selected_mask = torch.zeros(kv_len, dtype=torch.bool, device=q.device)
    selected_mask[selected_idx] = True

    k_sel = k_store[:, :, selected_idx, :]
    v_sel = v_store[:, :, selected_idx, :]
    k_exp = k_sel.repeat_interleave(h_q // k_sel.shape[1], dim=1)
    v_exp = v_sel.repeat_interleave(h_q // v_sel.shape[1], dim=1)
    scale = 1.0 / math.sqrt(d_head)
    sel_scores = torch.matmul(q, k_exp.transpose(-2, -1)) * scale
    sel_probs = F.softmax(sel_scores, dim=-1)
    out = torch.matmul(sel_probs, v_exp)

    return out, {
        "selected_idx": selected_idx,
        "selected_mask": selected_mask,
        "idx_scores": idx_scores[0, 0],
        "k_mid_used": int(k_mid_budget),
        "k_used": int(selected_idx.numel()),
        "triggered": triggered,
        "indexer_entropy": ent_norm,
        "indexer_coverage": cov_k0,
    }


# ---------------------------------------------------------------------------
# CPU PyTorch evaluation suites
# ---------------------------------------------------------------------------


def _score_recall_at_k(ref_scores_1d: torch.Tensor, selected_mask: torch.Tensor, k_ref: int) -> float:
    k_eff = min(k_ref, ref_scores_1d.numel())
    true_top = torch.topk(ref_scores_1d, k=k_eff).indices
    return float(selected_mask[true_top].float().mean().item())


def _score_run_metrics(
    out_dense: torch.Tensor,
    attn_dense: torch.Tensor,
    logits_dense: torch.Tensor,
    out_cand: torch.Tensor,
    selected_mask: torch.Tensor,
    rank_scores_cand: torch.Tensor,
    target_positions: list[int],
    k_ref: int,
) -> tuple[float, float, float, float, float, float]:
    """Return ``(recall@k, target_recall, mass_recall, spearman, cos_sim, l2_err)``."""
    ref_mean_attn = attn_dense.mean(dim=1).squeeze(0).squeeze(0)  # (kv_len,)
    ref_mean_logits = logits_dense.mean(dim=1).squeeze(0).squeeze(0)
    rec_k = _score_recall_at_k(ref_mean_attn, selected_mask, k_ref=k_ref)
    target_idx = torch.tensor(target_positions, dtype=torch.long)
    target_rec = float(selected_mask[target_idx].float().mean().item())
    mass_rec = float((attn_dense * selected_mask.to(attn_dense.dtype)).sum(dim=-1).mean().item())
    sp = spearman_rank_correlation(ref_mean_logits, rank_scores_cand)
    cos = float(F.cosine_similarity(out_cand, out_dense, dim=-1).mean().item())
    l2 = float(torch.linalg.vector_norm(out_cand - out_dense, dim=-1).mean().item())
    return rec_k, target_rec, mass_rec, sp, cos, l2


def evaluate_joint_methods(
    tasks: Sequence[TaskKind] = ("single_needle", "multi_needle", "dense_32fact"),
    seq_len: int = 2048,
    head_dim: int = 64,
    n_q_heads: int = 8,
    index_dim: int = 64,
    k_tight: int = 64,
    k_wide: int = 256,
    num_trials: int = 5,
    guardrails: GuardrailConfig | None = None,
) -> list[JointEvalMetrics]:
    """Evaluate dense FP16, sparse-only, KIVI-2-only, and joint sparse+KIVI-2+guardrails."""
    torch.set_num_threads(1)
    cfg = guardrails if guardrails is not None else GuardrailConfig(
        num_sinks=4,
        residual_window=64,
        k_ladder=(k_tight, 128, 256, 512),
    )
    scale = 1.0 / math.sqrt(head_dim)
    rows: list[JointEvalMetrics] = []

    for task in tasks:
        buckets: dict[str, list[tuple[float, ...]]] = {
            "dense_fp16": [],
            "dense_kivi2_no_guard": [],
            "dsa_fp16_k64": [],
            "dsa_kivi2_int4idx_no_guard": [],
            "dsa_kivi2_int4idx_guarded": [],
            "dsa_kivi2_int4idx_adaptive": [],
            "nsa_fp16_k64": [],
            "dsa_kivi4_int4idx_adaptive": [],
            "sink_recent_evict_k64": [],
        }
        for trial in range(num_trials):
            seed = 1000 * seq_len + trial
            q, k, v, targets = _build_task(
                task, seq_len=seq_len, head_dim=head_dim, n_q_heads=n_q_heads,
                num_sinks=cfg.num_sinks, seed=seed,
            )
            out_dense, attn_dense = dense_causal_attention(q, k, v, return_attn=True)
            k_exp = k.repeat_interleave(n_q_heads // k.shape[1], dim=1)
            logits_dense = torch.matmul(q, k_exp.transpose(-2, -1)) * scale
            full_mask = torch.ones(seq_len, dtype=torch.bool)
            ref_mean_logits = logits_dense.mean(dim=1).squeeze(0).squeeze(0)

            # 1. Dense FP16 reference
            buckets["dense_fp16"].append((
                seq_len, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0
            ))

            # 2. Dense KIVI-2b (no guardrail: R=0, sinks=0)
            k_k2, v_k2 = quantize_dequantize_kivi_guarded(
                k, v, bits=2, group_size=64, num_sinks=0, residual_window=0
            )
            out_k2, _ = dense_causal_attention(q, k_k2, v_k2, return_attn=True)
            k2_exp = k_k2.repeat_interleave(n_q_heads // k_k2.shape[1], dim=1)
            logits_k2 = torch.matmul(q, k2_exp.transpose(-2, -1)) * scale
            k2_mean_logits = logits_k2.mean(dim=1).squeeze(0).squeeze(0)
            k2_mask = torch.zeros(seq_len, dtype=torch.bool)
            k2_mask[torch.topk(k2_mean_logits, k=min(k_tight, seq_len)).indices] = True
            r_k2 = _score_run_metrics(
                out_dense, attn_dense, logits_dense, out_k2, full_mask, k2_mean_logits, targets, k_tight
            )
            # For dense_kivi2, Recall@k measures top-k ranking preservation vs FP16 logits.
            k2_rank_rec = _score_recall_at_k(ref_mean_logits, k2_mask, k_tight)
            buckets["dense_kivi2_no_guard"].append((
                seq_len, k2_rank_rec, r_k2[1], r_k2[2], r_k2[3], r_k2[4], r_k2[5], 0.0, 0.0, 1.0
            ))

            # 3. Sparse DSA-FP16 (fixed k_tight, FP16 indexer)
            out_sf, meta_sf = sparse_kivi_attention(
                q, k, v, top_k=k_tight, kv_bits=None, idx_precision="fp16",
                index_dim=index_dim, guardrails=cfg, protect_sinks_and_window=False, seed=5000 + trial,
            )
            r_sf = _score_run_metrics(
                out_dense, attn_dense, logits_dense, out_sf,
                meta_sf["selected_mask"], meta_sf["idx_scores"], targets, k_tight,  # type: ignore[arg-type]
            )
            buckets["dsa_fp16_k64"].append((
                float(meta_sf["k_used"]), *r_sf, 0.0,
                float(meta_sf["indexer_entropy"]), float(meta_sf["indexer_coverage"]),
            ))

            # 4. Joint DSA + KIVI-2b + 4-bit indexer (NO guardrail)
            out_ng, meta_ng = sparse_kivi_attention(
                q, k, v, top_k=k_tight, kv_bits=2, group_size=64, idx_precision="int4",
                index_dim=index_dim, guardrails=cfg, protect_sinks_and_window=False, seed=5000 + trial,
            )
            r_ng = _score_run_metrics(
                out_dense, attn_dense, logits_dense, out_ng,
                meta_ng["selected_mask"], meta_ng["idx_scores"], targets, k_tight,  # type: ignore[arg-type]
            )
            buckets["dsa_kivi2_int4idx_no_guard"].append((
                float(meta_ng["k_used"]), *r_ng, 0.0,
                float(meta_ng["indexer_entropy"]), float(meta_ng["indexer_coverage"]),
            ))

            # 5. Joint DSA + KIVI-2b + 4-bit indexer (sinks + R=64 guardrail, fixed k_wide)
            out_g, meta_g = sparse_kivi_attention(
                q, k, v, top_k=k_wide, kv_bits=2, group_size=64, idx_precision="int4",
                index_dim=index_dim, guardrails=cfg, protect_sinks_and_window=True, seed=5000 + trial,
            )
            r_g = _score_run_metrics(
                out_dense, attn_dense, logits_dense, out_g,
                meta_g["selected_mask"], meta_g["idx_scores"], targets, k_tight,  # type: ignore[arg-type]
            )
            buckets["dsa_kivi2_int4idx_guarded"].append((
                float(meta_g["k_used"]), *r_g, 0.0,
                float(meta_g["indexer_entropy"]), float(meta_g["indexer_coverage"]),
            ))

            # 6. Joint DSA + KIVI-2b + 4-bit indexer + full guardrails (sinks + R=64 + adaptive-k)
            out_ad, meta_ad = sparse_kivi_attention(
                q, k, v, top_k=k_tight, kv_bits=2, group_size=64, idx_precision="int4",
                index_dim=index_dim, guardrails=cfg, use_adaptive_k=True,
                protect_sinks_and_window=True, seed=5000 + trial,
            )
            r_ad = _score_run_metrics(
                out_dense, attn_dense, logits_dense, out_ad,
                meta_ad["selected_mask"], meta_ad["idx_scores"], targets, k_tight,  # type: ignore[arg-type]
            )
            buckets["dsa_kivi2_int4idx_adaptive"].append((
                float(meta_ad["k_used"]), *r_ad, float(bool(meta_ad["triggered"])),
                float(meta_ad["indexer_entropy"]), float(meta_ad["indexer_coverage"]),
            ))

            # 7. NSA-FP16 baseline (reuse sparse_attn.nsa_sparse_attention)
            win_nsa = min(16, k_tight)
            n_sel_blocks = max(0, (k_tight - win_nsa) // 16)
            out_nsa, meta_nsa = nsa_sparse_attention(
                q, k, v, block_size=16, compress_stride=16, select_block_size=16,
                num_select_blocks=n_sel_blocks, window_size=win_nsa, return_metadata=True,
            )
            nsa_union = meta_nsa["fine_mask"].any(dim=1).squeeze(0).squeeze(0)  # type: ignore[union-attr]
            r_nsa = _score_run_metrics(
                out_dense, attn_dense, logits_dense, out_nsa,
                nsa_union, nsa_union.float(), targets, k_tight,
            )
            buckets["nsa_fp16_k64"].append((
                float(meta_nsa["raw_kv_tokens_read"]), *r_nsa, 0.0, 0.0, 0.0
            ))

            # 8. Joint DSA + KIVI-4b + 4-bit indexer + full guardrails
            out_ad4, meta_ad4 = sparse_kivi_attention(
                q, k, v, top_k=k_tight, kv_bits=4, group_size=64, idx_precision="int4",
                index_dim=index_dim, guardrails=cfg, use_adaptive_k=True,
                protect_sinks_and_window=True, seed=5000 + trial,
            )
            r_ad4 = _score_run_metrics(
                out_dense, attn_dense, logits_dense, out_ad4,
                meta_ad4["selected_mask"], meta_ad4["idx_scores"], targets, k_tight,  # type: ignore[arg-type]
            )
            buckets["dsa_kivi4_int4idx_adaptive"].append((
                float(meta_ad4["k_used"]), *r_ad4, float(bool(meta_ad4["triggered"])),
                float(meta_ad4["indexer_entropy"]), float(meta_ad4["indexer_coverage"]),
            ))

            # 9. Sink+recent eviction baseline (reuses kv_eviction.evict_kv_cache)
            k_ev, v_ev, kept_ev = evict_kv_cache(
                k, v, attn_dense, budget=k_tight, num_sinks=cfg.num_sinks,
                recent_window=k_tight - cfg.num_sinks, policy="sink_recent",
            )
            k_ev_exp = k_ev.repeat_interleave(n_q_heads // k_ev.shape[1], dim=1)
            v_ev_exp = v_ev.repeat_interleave(n_q_heads // v_ev.shape[1], dim=1)
            out_ev = torch.matmul(F.softmax(torch.matmul(q, k_ev_exp.transpose(-2, -1)) * scale, dim=-1), v_ev_exp)
            ev_mask = torch.zeros(seq_len, dtype=torch.bool)
            ev_mask[kept_ev] = True
            r_ev = _score_run_metrics(
                out_dense, attn_dense, logits_dense, out_ev, ev_mask, ev_mask.float(), targets, k_tight
            )
            buckets["sink_recent_evict_k64"].append((
                float(kept_ev.numel()), *r_ev, 0.0, 0.0, 0.0
            ))

        meta_map = {
            "dense_fp16": (16, "none", 0, 0, seq_len),
            "dense_kivi2_no_guard": (2, "none", 0, 0, seq_len),
            "dsa_fp16_k64": (16, "fp16", 0, 0, k_tight),
            "dsa_kivi2_int4idx_no_guard": (2, "int4", 0, 0, k_tight),
            "dsa_kivi2_int4idx_guarded": (2, "int4", cfg.residual_window, cfg.num_sinks, k_wide),
            "dsa_kivi2_int4idx_adaptive": (2, "int4", cfg.residual_window, cfg.num_sinks, k_tight),
            "nsa_fp16_k64": (16, "nsa_cmp", 16, 0, k_tight),
            "dsa_kivi4_int4idx_adaptive": (4, "int4", cfg.residual_window, cfg.num_sinks, k_tight),
            "sink_recent_evict_k64": (16, "none", k_tight - cfg.num_sinks, cfg.num_sinks, k_tight),
        }
        for method, vals in buckets.items():
            n = float(len(vals))
            bits, idx_p, res_w, n_s, k_b = meta_map[method]
            rows.append(
                JointEvalMetrics(
                    task=task,
                    method=method,
                    seq_len=seq_len,
                    k_budget=k_b,
                    mean_k_used=sum(v[0] for v in vals) / n,
                    kv_bits=bits,
                    idx_precision=idx_p,
                    residual_window=res_w,
                    num_sinks=n_s,
                    recall_at_k=sum(v[1] for v in vals) / n,
                    needle_or_fact_recall=sum(v[2] for v in vals) / n,
                    mass_recall=sum(v[3] for v in vals) / n,
                    spearman_rank=sum(v[4] for v in vals) / n,
                    attn_cosine_sim=sum(v[5] for v in vals) / n,
                    l2_error=sum(v[6] for v in vals) / n,
                    adaptive_trigger_rate=sum(v[7] for v in vals) / n,
                    indexer_entropy_mean=sum(v[8] for v in vals) / n,
                    indexer_coverage_mean=sum(v[9] for v in vals) / n,
                )
            )
    return rows


def evaluate_indexer_precision_ablation(
    tasks: Sequence[TaskKind] = ("multi_needle", "dense_32fact"),
    seq_len: int = 2048,
    head_dim: int = 64,
    index_dim: int = 64,
    top_k: int = 128,
    num_trials: int = 5,
    guardrails: GuardrailConfig | None = None,
) -> list[IndexerAblationRow]:
    """Ablate LightningIndexer key precision across ``{fp16, fp8, int4, int2}``."""
    torch.set_num_threads(1)
    cfg = guardrails if guardrails is not None else GuardrailConfig(num_sinks=4, residual_window=64)
    scale = 1.0 / math.sqrt(head_dim)
    n_q_heads = 8
    rows: list[IndexerAblationRow] = []

    for task in tasks:
        for prec in ("fp16", "fp8", "int4", "int2"):
            acc: list[tuple[float, float, float, float, float]] = []
            for trial in range(num_trials):
                seed = 1000 * seq_len + trial
                q, k, v, targets = _build_task(
                    task, seq_len=seq_len, head_dim=head_dim, n_q_heads=n_q_heads,
                    num_sinks=cfg.num_sinks, seed=seed,
                )
                out_dense, attn_dense = dense_causal_attention(q, k, v, return_attn=True)
                k_exp = k.repeat_interleave(n_q_heads // k.shape[1], dim=1)
                logits_dense = torch.matmul(q, k_exp.transpose(-2, -1)) * scale

                fp16_idx_scores = _compute_indexer_scores(
                    q, k, index_dim=index_dim, idx_precision="fp16", seed=5000 + trial
                )[0, 0]
                out_cand, meta = sparse_kivi_attention(
                    q, k, v, top_k=top_k, kv_bits=2, group_size=64, idx_precision=prec,  # type: ignore[arg-type]
                    index_dim=index_dim, guardrails=cfg, protect_sinks_and_window=True, seed=5000 + trial,
                )
                r = _score_run_metrics(
                    out_dense, attn_dense, logits_dense, out_cand,
                    meta["selected_mask"], meta["idx_scores"], targets, top_k,  # type: ignore[arg-type]
                )
                sp_idx = spearman_rank_correlation(fp16_idx_scores, meta["idx_scores"])  # type: ignore[arg-type]
                acc.append((r[0], r[1], sp_idx, r[3], r[4]))
            n = float(len(acc))
            rows.append(
                IndexerAblationRow(
                    task=task,
                    idx_precision=prec,
                    recall_at_k=sum(x[0] for x in acc) / n,
                    needle_or_fact_recall=sum(x[1] for x in acc) / n,
                    spearman_vs_fp16_idx=sum(x[2] for x in acc) / n,
                    spearman_vs_dense_attn=sum(x[3] for x in acc) / n,
                    attn_cosine_sim=sum(x[4] for x in acc) / n,
                    indexer_bytes_per_tok_layer=indexer_bytes_per_tok_layer(prec, index_dim=128, group_size=64),  # type: ignore[arg-type]
                )
            )
    return rows


def evaluate_residual_ablation(
    tasks: Sequence[TaskKind] = ("multi_needle",),
    residual_windows: Sequence[int] = (0, 32, 64),
    seq_len: int = 2048,
    head_dim: int = 64,
    top_k: int = 128,
    num_trials: int = 5,
    num_sinks: int = 4,
) -> list[ResidualAblationRow]:
    """Ablate FP16 residual window ``R in {0, 32, 64}`` (with FP16 sinks)."""
    torch.set_num_threads(1)
    scale = 1.0 / math.sqrt(head_dim)
    n_q_heads = 8
    rows: list[ResidualAblationRow] = []

    for task in tasks:
        for res_w in residual_windows:
            cfg = GuardrailConfig(num_sinks=num_sinks, residual_window=res_w)
            acc: list[tuple[float, float, float, float, float]] = []
            for trial in range(num_trials):
                seed = 1000 * seq_len + trial
                q, k, v, targets = _build_task(
                    task, seq_len=seq_len, head_dim=head_dim, n_q_heads=n_q_heads,
                    num_sinks=num_sinks, seed=seed,
                )
                out_dense, attn_dense = dense_causal_attention(q, k, v, return_attn=True)
                k_exp = k.repeat_interleave(n_q_heads // k.shape[1], dim=1)
                logits_dense = torch.matmul(q, k_exp.transpose(-2, -1)) * scale
                out_c, meta = sparse_kivi_attention(
                    q, k, v, top_k=top_k, kv_bits=2, group_size=64, idx_precision="int4",
                    index_dim=head_dim, guardrails=cfg, protect_sinks_and_window=True, seed=5000 + trial,
                )
                r = _score_run_metrics(
                    out_dense, attn_dense, logits_dense, out_c,
                    meta["selected_mask"], meta["idx_scores"], targets, top_k,  # type: ignore[arg-type]
                )
                acc.append((r[0], r[1], r[3], r[4], r[5]))
            mid_mb = kv_memory_breakdown(
                scheme="kivi", seq_len=seq_len - num_sinks, n_kv_heads=1,
                head_dim=head_dim, n_layers=1, bits=2, group_size=64, residual_window=res_w,
            )
            sink_bytes = 2 * num_sinks * 1 * head_dim * 2
            eff_bpe = ((sink_bytes + mid_mb.total_bytes_per_layer) * 8.0) / float(2 * seq_len * head_dim)
            n = float(len(acc))
            rows.append(
                ResidualAblationRow(
                    task=task,
                    residual_window=res_w,
                    num_sinks=num_sinks,
                    recall_at_k=sum(x[0] for x in acc) / n,
                    needle_or_fact_recall=sum(x[1] for x in acc) / n,
                    spearman_rank=sum(x[2] for x in acc) / n,
                    attn_cosine_sim=sum(x[3] for x in acc) / n,
                    l2_error=sum(x[4] for x in acc) / n,
                    effective_bpe=eff_bpe,
                )
            )
    return rows


def evaluate_rope_and_mla_ablation(
    seq_len: int = 1024,
    seed: int = 7,
) -> list[RoPEAndMLAAblationRow]:
    """Compare post-RoPE vs. pre-RoPE KIVI-2b (GQA) and protected vs. quantized k_r (MLA).

    Reuses ``mla_kv.apply_rope`` and ``mla_kv.MLAAttention`` directly to demonstrate
    Pitfall #3 from ``docs/research/inference_innovations.md`` (RoPE smearing).
    """
    torch.set_num_threads(1)
    rows: list[RoPEAndMLAAblationRow] = []

    # --- Part A: GQA-style RoPE smearing (pre-RoPE vs post-RoPE KIVI-2b) ---
    gen = torch.Generator().manual_seed(seed)
    h_q, h_kv, head_dim = 4, 1, 64
    scale = 1.0 / math.sqrt(head_dim)
    pos = torch.arange(seq_len, dtype=torch.long)

    # Smooth low-variance pre-RoPE keys with persistent channel offsets (real LLM trait).
    k_pre = torch.randn(1, h_kv, seq_len, head_dim, generator=gen) * 0.5
    ch_offsets = torch.randn(1, h_kv, 1, head_dim, generator=gen) * 3.0
    k_pre = k_pre + ch_offsets
    v = torch.randn(1, h_kv, seq_len, head_dim, generator=gen)
    q_pre = torch.randn(1, h_q, 1, head_dim, generator=gen) + ch_offsets * 0.5

    q_rope = apply_rope(q_pre, positions=torch.tensor([seq_len - 1]))
    k_rope = apply_rope(k_pre, positions=pos)

    out_ref = dense_causal_attention(q_rope, k_rope, v)
    logits_ref = torch.matmul(q_rope, k_rope.repeat_interleave(h_q, dim=1).transpose(-2, -1)) * scale

    gqa_fp16_b = float(2 * h_kv * head_dim * 2)
    gqa_k2_mb = kv_memory_breakdown("kivi", seq_len, n_kv_heads=h_kv, head_dim=head_dim, bits=2, group_size=64, residual_window=0)
    gqa_k2_g_mb = kv_memory_breakdown("kivi", seq_len - 4, n_kv_heads=h_kv, head_dim=head_dim, bits=2, group_size=64, residual_window=64)
    gqa_k2_g_b = (2 * 4 * h_kv * head_dim * 2 + gqa_k2_g_mb.total_bytes_per_layer) / float(seq_len)

    # Post-RoPE KIVI-2b: quantizes sinusoidally rotated keys across tokens (smears channels).
    k_post_hat, v_post_hat = quantize_dequantize_kivi_guarded(k_rope, v, bits=2, group_size=64, num_sinks=0, residual_window=0)
    # Pre-RoPE KIVI-2b: quantizes smooth pre-RoPE K, then rotates with RoPE on dequant.
    k_pre_hat, v_pre_hat = quantize_dequantize_kivi_guarded(k_pre, v, bits=2, group_size=64, num_sinks=0, residual_window=0)
    k_pre_then_rope = apply_rope(k_pre_hat, positions=pos)
    # Pre-RoPE KIVI-2b + FP16 sinks(4) + R=64.
    k_preg_hat, v_preg_hat = quantize_dequantize_kivi_guarded(k_pre, v, bits=2, group_size=64, num_sinks=4, residual_window=64)
    k_preg_then_rope = apply_rope(k_preg_hat, positions=pos)

    for mode, kh, vh, b_tok in (
        ("fp16_ref", k_rope, v, gqa_fp16_b),
        ("post_rope_kivi2_R0", k_post_hat, v_post_hat, gqa_k2_mb.bytes_per_token_layer),
        ("pre_rope_kivi2_R0", k_pre_then_rope, v_pre_hat, gqa_k2_mb.bytes_per_token_layer),
        ("pre_rope_kivi2_sinks4_R64", k_preg_then_rope, v_preg_hat, gqa_k2_g_b),
    ):
        out_h = dense_causal_attention(q_rope, kh, vh)
        logits_h = torch.matmul(q_rope, kh.repeat_interleave(h_q, dim=1).transpose(-2, -1)) * scale
        cos = float(F.cosine_similarity(out_h, out_ref, dim=-1).mean().item())
        sp = _mean_head_spearman(logits_ref, logits_h)
        l2 = float(torch.linalg.vector_norm(out_h - out_ref, dim=-1).mean().item())
        max_err = float((logits_h - logits_ref).abs().max().item())
        rows.append(
            RoPEAndMLAAblationRow(
                arch="gqa_rope_d64",
                mode=mode,
                attn_cosine_sim=cos,
                spearman_rank=sp,
                l2_error=l2,
                max_logit_error=max_err,
                bytes_per_tok_layer=b_tok,
                compression_vs_fp16=gqa_fp16_b / b_tok,
            )
        )

    # --- Part B: MLA stacked ablation (c_kv KIVI-2b + decoupled k_r FP16 vs quantized) ---
    torch.manual_seed(seed + 100)
    mla = MLAAttention(
        d_model=128,
        n_heads=4,
        kv_lora_rank=128,
        qk_nope_head_dim=32,
        qk_rope_head_dim=16,  # 16 / 144 = 11.1% (mirrors DeepSeek 64 / 576)
        v_head_dim=32,
    )
    x = torch.randn(1, seq_len, 128)
    x_q = x[:, -1:, :]
    q_nope, q_rope_mla = mla._project_q(x_q, positions=torch.tensor([seq_len - 1]))
    c_kv, k_r = mla.compress_kv(x, positions=pos)  # (1, L, 128), (1, L, 16)
    w_uk = mla.w_uk.weight.view(mla.n_heads, mla.qk_nope_head_dim, mla.kv_lora_rank)
    w_uv = mla.w_uv.weight.view(mla.n_heads, mla.v_head_dim, mla.kv_lora_rank)
    q_abs = torch.einsum("bhtd,hdr->bhtr", q_nope, w_uk)

    def _mla_decode(c_hat: torch.Tensor, kr_hat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        sc = (
            torch.einsum("bhtr,bsr->bhts", q_abs, c_hat)
            + torch.einsum("bhtd,bsd->bhts", q_rope_mla, kr_hat)
        ) * mla.scale
        probs = F.softmax(sc, dim=-1)
        lat = torch.einsum("bhts,bsr->bhtr", probs, c_hat)
        out = torch.einsum("bhtr,hvr->bhtv", lat, w_uv)
        return out, sc

    out_mla_ref, sc_mla_ref = _mla_decode(c_kv, k_r)

    # Exact MLA single-tensor byte accounting (reusing kv_memory_breakdown).
    mla_fp16_b = float((mla.kv_lora_rank + mla.qk_rope_head_dim) * 2)
    c_k2_mb = kv_memory_breakdown(
        "kivi", seq_len, n_kv_heads=1, head_dim=mla.kv_lora_rank, bits=2, group_size=64,
        residual_window=0, k_granularity="per_channel", v_granularity="per_channel",
    )
    kr_k2_mb = kv_memory_breakdown(
        "kivi", seq_len, n_kv_heads=1, head_dim=mla.qk_rope_head_dim, bits=2, group_size=16,
        residual_window=0, k_granularity="per_channel", v_granularity="per_channel",
    )
    c_k2_b = c_k2_mb.bytes_per_token_layer / 2.0
    kr_k2_b = kr_k2_mb.bytes_per_token_layer / 2.0
    kr_fp16_b = float(mla.qk_rope_head_dim * 2)

    c_hat = dequantize_groupwise_asymmetric(
        quantize_groupwise_asymmetric(c_kv.unsqueeze(1), bits=2, group_size=64, granularity="per_channel", residual_window=0)
    ).squeeze(1)
    kr_hat_q = dequantize_groupwise_asymmetric(
        quantize_groupwise_asymmetric(k_r.unsqueeze(1), bits=2, group_size=16, granularity="per_channel", residual_window=0)
    ).squeeze(1)
    kr_fp16 = k_r.to(dtype=torch.float16).to(dtype=k_r.dtype)

    # Also test sparse DSA top-128 + KIVI-2b c_kv + FP16 k_r (with sinks=4, R=64).
    c_g_hat, _ = quantize_dequantize_kivi_guarded(
        c_kv.unsqueeze(1), c_kv.unsqueeze(1), bits=2, group_size=64, num_sinks=4, residual_window=64
    )
    c_g_hat = c_g_hat.squeeze(1)
    # Build absorbed full-Q & full-K for LightningIndexer selection.
    q_full_mla = torch.cat((q_abs, q_rope_mla), dim=-1)
    k_full_mla = torch.cat((c_kv, k_r), dim=-1).unsqueeze(1)
    mla_idx_sc = _compute_indexer_scores(q_full_mla, k_full_mla, index_dim=64, idx_precision="int4", seed=17)[0, 0]
    prot = torch.cat((torch.arange(4), torch.arange(seq_len - 64, seq_len)))
    mla_idx_sc[prot] = float("-inf")
    mid_top = torch.topk(mla_idx_sc, k=60).indices
    sel_mla = torch.cat((prot, mid_top)).sort().values
    out_sp_mla, _ = _mla_decode(c_g_hat[:, sel_mla, :], kr_fp16[:, sel_mla, :])
    # Compute full-sequence dequantized logits for Spearman on the selected path too.
    _, sc_sp_full = _mla_decode(c_g_hat, kr_fp16)

    c_g_mb = kv_memory_breakdown(
        "kivi", seq_len - 4, n_kv_heads=1, head_dim=mla.kv_lora_rank, bits=2, group_size=64,
        residual_window=64, k_granularity="per_channel", v_granularity="per_channel",
    )
    c_g_b = (4 * mla.kv_lora_rank * 2 + c_g_mb.total_bytes_per_layer / 2.0) / float(seq_len)

    for mode, oh, sch, b_tok in (
        ("mla_fp16_ref", out_mla_ref, sc_mla_ref, mla_fp16_b),
        ("mla_kivi2_quant_kr", *_mla_decode(c_hat, kr_hat_q), c_k2_b + kr_k2_b),
        ("mla_kivi2_protect_kr_fp16", *_mla_decode(c_hat, kr_fp16), c_k2_b + kr_fp16_b),
        ("mla_dsa128_kivi2_protect_kr", out_sp_mla, sc_sp_full, c_g_b + kr_fp16_b),
    ):
        cos = float(F.cosine_similarity(oh, out_mla_ref, dim=-1).mean().item())
        sp = _mean_head_spearman(sc_mla_ref, sch)
        l2 = float(torch.linalg.vector_norm(oh - out_mla_ref, dim=-1).mean().item())
        max_err = float((sch - sc_mla_ref).abs().max().item())
        rows.append(
            RoPEAndMLAAblationRow(
                arch="mla_r128_kr16",
                mode=mode,
                attn_cosine_sim=cos,
                spearman_rank=sp,
                l2_error=l2,
                max_logit_error=max_err,
                bytes_per_tok_layer=b_tok,
                compression_vs_fp16=mla_fp16_b / b_tok,
            )
        )
    return rows


# ---------------------------------------------------------------------------
# Analytical HBM capacity vs. read-BW model (NOT hardware measurement)
# ---------------------------------------------------------------------------


def _main_kv_storage_bytes_per_layer(
    arch_key: ArchLayoutKey,
    seq_len: int,
    kv_scheme: Literal["fp16", "fp8", "kivi"],
    kv_bits: int,
    group_size: int,
    residual_window: int,
    num_sinks: int,
    protect_mla_kr: bool = True,
) -> tuple[int, int, int, float, float]:
    """Return ``(total_bytes_per_layer, quant_tokens, fp16_prot_tokens, b_per_quant_tok, b_per_fp16_tok)``.

    Reuses ``kv_lowbit.kv_memory_breakdown`` for exact bit-packed code + scale/zp +
    residual accounting, keeping FP16 sinks and residual window disjoint.
    """
    n_sinks = min(max(num_sinks, 0), seq_len)
    mid_len = seq_len - n_sinks

    if arch_key == "llama3_70b_gqa8":
        m = MODEL_PRESETS["llama3_70b"]
        b_fp16_tok = float(2 * m.n_kv_heads * m.head_dim * 2)  # 4096 B/tok/L
        if kv_scheme == "fp16":
            total_b = int(seq_len * b_fp16_tok)
            return total_b, 0, seq_len, 0.0, b_fp16_tok
        if kv_scheme == "fp8":
            mb = kv_memory_breakdown("fp8", seq_len, m.n_kv_heads, m.head_dim, n_layers=1)
            return mb.total_bytes_per_layer, seq_len, 0, mb.bytes_per_token_layer, b_fp16_tok
        if mid_len == 0:
            return int(n_sinks * b_fp16_tok), 0, n_sinks, 0.0, b_fp16_tok
        mb = kv_memory_breakdown(
            "kivi", mid_len, m.n_kv_heads, m.head_dim, n_layers=1,
            bits=kv_bits, group_size=group_size, residual_window=min(residual_window, mid_len),
        )
        sink_b = int(n_sinks * b_fp16_tok)
        prot_tok = n_sinks + mb.residual_tokens
        total_b = sink_b + mb.total_bytes_per_layer
        b_quant_tok = (
            (mb.payload_bytes_per_layer + mb.metadata_bytes_per_layer) / float(mb.quant_tokens)
            if mb.quant_tokens > 0
            else 0.0
        )
        return total_b, mb.quant_tokens, prot_tok, b_quant_tok, b_fp16_tok

    if arch_key == "deepseek_v3_2_mla":
        # DeepSeek-V3.2 MLA: c_kv=512 latent + k_r=64 decoupled RoPE (single shared cache).
        c_dim, kr_dim = 512, 64
        b_fp16_tok = float((c_dim + kr_dim) * 2)  # 1152 B/tok/L
        if kv_scheme == "fp16":
            return int(seq_len * b_fp16_tok), 0, seq_len, 0.0, b_fp16_tok
        if kv_scheme == "fp8":
            # Matches DECODE_COST_SPECS['deepseek_v3_2_mla_fp8'].main_kv_bytes_per_tok_layer (656 B).
            b_tok = float(DECODE_COST_SPECS["deepseek_v3_2_mla_fp8"].main_kv_bytes_per_tok_layer)
            return int(round(seq_len * b_tok)), seq_len, 0, b_tok, b_fp16_tok
        if mid_len == 0:
            return int(n_sinks * b_fp16_tok), 0, n_sinks, 0.0, b_fp16_tok
        # Use identical per_channel granularity for K/V so // 2 gives exact single-tensor c_kv bytes.
        c_mb = kv_memory_breakdown(
            "kivi", mid_len, n_kv_heads=1, head_dim=c_dim, n_layers=1,
            bits=kv_bits, group_size=group_size, residual_window=min(residual_window, mid_len),
            k_granularity="per_channel", v_granularity="per_channel",
        )
        c_payload_meta = (c_mb.payload_bytes_per_layer + c_mb.metadata_bytes_per_layer) // 2
        c_res_b = c_mb.residual_bytes_per_layer // 2
        sink_b = int(n_sinks * b_fp16_tok)
        prot_tok = n_sinks + c_mb.residual_tokens
        if protect_mla_kr:
            kr_mid_b = mid_len * kr_dim * 2
            kr_per_quant = float(kr_dim * 2)
        else:
            kr_mb = kv_memory_breakdown(
                "kivi", mid_len, n_kv_heads=1, head_dim=kr_dim, n_layers=1,
                bits=kv_bits, group_size=min(group_size, kr_dim),
                residual_window=min(residual_window, mid_len),
                k_granularity="per_channel", v_granularity="per_channel",
            )
            kr_mid_b = (kr_mb.payload_bytes_per_layer + kr_mb.metadata_bytes_per_layer) // 2
            kr_per_quant = (
                kr_mid_b / float(c_mb.quant_tokens) if c_mb.quant_tokens > 0 else 0.0
            )
        total_b = sink_b + c_payload_meta + c_res_b + kr_mid_b
        b_quant_tok = (
            (c_payload_meta / float(c_mb.quant_tokens) + kr_per_quant)
            if c_mb.quant_tokens > 0
            else 0.0
        )
        return total_b, c_mb.quant_tokens, prot_tok, b_quant_tok, b_fp16_tok

    raise KeyError(f"Unknown arch_key: {arch_key!r}")


def estimate_joint_kv_costs(
    seq_lens: Sequence[int] = (8192, 65536, 131072, 1048576),
    hw_keys: Sequence[str] = ("gb200_nvl72_gpu", "h200"),
    arch_key: ArchLayoutKey = "llama3_70b_gqa8",
    batch_size: int = 1,
    memory_efficiency: float = MEMORY_EFFICIENCY,
    index_dim: int = 128,
    nsa_compress_stride: int = 16,
    nsa_select_block_size: int = 64,
    nsa_num_select_blocks: int = 16,
) -> list[JointCostRow]:
    """Analytical HBM capacity vs. decode read-BW simulation (NOT hardware measurement).

    Strictly separates resident cache capacity (determined by quantization +
    optional auxiliary indexer / compressed blocks, NEVER divided by sparsity)
    from decode KV bytes read per step (sparsity * quantized main KV + FP16
    sinks/residual + linear-L indexer scan or compressed-block scan).
    """
    if batch_size < 1 or not (0.0 < memory_efficiency <= 1.0):
        raise ValueError("batch_size must be >= 1 and memory_efficiency in (0, 1]")

    n_layers = (
        MODEL_PRESETS["llama3_70b"].n_layers
        if arch_key == "llama3_70b_gqa8"
        else DECODE_COST_SPECS["deepseek_v3_2_mla_fp8"].n_layers
    )

    # (method, kv_scheme, kv_bits, group_size, R, sinks, sparse_mode, top_k_frac_or_abs, idx_prec)
    configs: list[tuple[str, Literal["fp16", "fp8", "kivi"], int, int, int, int, str, int, IndexerPrecision | None]] = [
        ("dense_fp16", "fp16", 16, 0, 0, 0, "dense", 0, None),
        ("dense_kivi2_g64_R0", "kivi", 2, 64, 0, 0, "dense", 0, None),
        ("dense_kivi2_g64_R64_s4", "kivi", 2, 64, 64, 4, "dense", 0, None),
        ("dsa_fp16_k2048_fp8idx", "fp16", 16, 0, 0, 0, "dsa", 2048, "fp8"),
        ("dsa_kivi2_k2048_R0_no_idx", "kivi", 2, 64, 0, 0, "dsa_ideal_no_idx", 2048, None),
        ("dsa_kivi2_k2048_R64_s4_fp8idx", "kivi", 2, 64, 64, 4, "dsa", 2048, "fp8"),
        ("dsa_kivi2_k2048_R64_s4_int4idx", "kivi", 2, 64, 64, 4, "dsa", 2048, "int4"),
        ("dsa_kivi2_k2048_R64_s4_int2idx", "kivi", 2, 64, 64, 4, "dsa", 2048, "int2"),
        ("dsa_kivi4_k2048_R64_s4_int4idx", "kivi", 4, 64, 64, 4, "dsa", 2048, "int4"),
        ("nsa_kivi2_b64_R64_s4", "kivi", 2, 64, 64, 4, "nsa", nsa_num_select_blocks * nsa_select_block_size, None),
    ]

    rows: list[JointCostRow] = []
    for hw_key in hw_keys:
        if hw_key not in HARDWARE_PRESETS:
            raise KeyError(f"Unknown hardware key: {hw_key!r}")
        hw: HardwareSpec = HARDWARE_PRESETS[hw_key]
        eff_bw_gbs = hw.hbm_bw_gbs * memory_efficiency

        for seq_len in seq_lens:
            scale_l = float(batch_size * n_layers)
            dense_b_layer, _, _, _, b_fp16_tok = _main_kv_storage_bytes_per_layer(
                arch_key, seq_len, "fp16", 16, 0, 0, 0
            )
            dense_gb = (dense_b_layer * scale_l) / 1e9

            for name, kv_scheme, kv_bits, gs, res_w, n_sinks, sp_mode, k_abs, idx_p in configs:
                main_b_layer, q_tok, prot_tok, b_q_tok, b_f_tok = _main_kv_storage_bytes_per_layer(
                    arch_key, seq_len, kv_scheme, kv_bits, max(gs, 1), res_w, n_sinks,
                    protect_mla_kr=True,
                )
                main_gb = (main_b_layer * scale_l) / 1e9

                aux_idx_b_layer = 0.0
                aux_cmp_b_layer = 0.0
                read_idx_b_layer = 0.0
                read_cmp_b_layer = 0.0

                if sp_mode == "dense":
                    read_q_b = q_tok * b_q_tok
                    read_prot_b = prot_tok * b_f_tok
                    eff_k = seq_len
                elif sp_mode in ("dsa", "dsa_ideal_no_idx"):
                    # Keep top_k scaled reasonably on 8K (256 at 8K vs 2048 at >=64K? Keep fixed 2048 or min).
                    k_sel = min(k_abs, seq_len)
                    sel_q_tok = min(q_tok, k_sel) if kv_scheme != "fp16" else 0
                    if kv_scheme == "fp16":
                        read_q_b = 0.0
                        read_prot_b = k_sel * b_f_tok
                    else:
                        read_q_b = sel_q_tok * b_q_tok
                        read_prot_b = prot_tok * b_f_tok
                    eff_k = min(seq_len, sel_q_tok + prot_tok) if kv_scheme != "fp16" else k_sel
                    if sp_mode == "dsa" and idx_p is not None:
                        b_idx = indexer_bytes_per_tok_layer(idx_p, index_dim=index_dim, group_size=64)
                        aux_idx_b_layer = seq_len * b_idx
                        read_idx_b_layer = aux_idx_b_layer
                elif sp_mode == "nsa":
                    k_sel = min(k_abs, seq_len)
                    sel_q_tok = min(q_tok, k_sel)
                    read_q_b = sel_q_tok * b_q_tok
                    read_prot_b = prot_tok * b_f_tok
                    eff_k = min(seq_len, sel_q_tok + prot_tok)
                    n_cmp = math.ceil(seq_len / nsa_compress_stride)
                    # Compressed summary blocks stored at the same quantized rate (or b_q_tok).
                    aux_cmp_b_layer = n_cmp * b_q_tok
                    read_cmp_b_layer = aux_cmp_b_layer
                else:
                    raise ValueError(f"Unsupported sparse mode: {sp_mode!r}")

                aux_gb = ((aux_idx_b_layer + aux_cmp_b_layer) * scale_l) / 1e9
                total_cache_gb = main_gb + aux_gb
                read_q_gb = (read_q_b * scale_l) / 1e9
                read_prot_gb = (read_prot_b * scale_l) / 1e9
                read_idx_gb = (read_idx_b_layer * scale_l) / 1e9
                read_cmp_gb = (read_cmp_b_layer * scale_l) / 1e9
                read_step_gb = read_q_gb + read_prot_gb + read_idx_gb + read_cmp_gb

                quant_saving = dense_gb / main_gb
                cap_saving_main = dense_gb / main_gb
                cap_saving_total = dense_gb / total_cache_gb
                bw_saving = dense_gb / read_step_gb
                naive_compound = cap_saving_main * (seq_len / float(max(eff_k, 1)))
                hbm_ms = (read_step_gb / eff_bw_gbs) * 1000.0

                rows.append(
                    JointCostRow(
                        arch_key=arch_key,
                        hardware_key=hw_key,
                        method=name,
                        seq_len=seq_len,
                        top_k=eff_k,
                        kv_scheme=kv_scheme,
                        kv_bits=kv_bits,
                        group_size=gs,
                        residual_window=res_w,
                        num_sinks=n_sinks,
                        idx_precision=idx_p if idx_p is not None else "none",
                        dense_fp16_cache_gb=dense_gb,
                        main_kv_cache_gb=main_gb,
                        aux_cache_gb=aux_gb,
                        total_cache_gb=total_cache_gb,
                        fits_kv_in_hbm=total_cache_gb <= hw.hbm_capacity_gb,
                        quant_only_saving_vs_fp16=quant_saving,
                        capacity_saving_main_vs_fp16=cap_saving_main,
                        capacity_saving_total_vs_fp16=cap_saving_total,
                        read_main_quant_gb=read_q_gb,
                        read_protected_fp16_gb=read_prot_gb,
                        read_indexer_gb=read_idx_gb,
                        read_compressed_gb=read_cmp_gb,
                        read_per_step_gb=read_step_gb,
                        read_bw_saving_vs_fp16=bw_saving,
                        naive_compound_factor=naive_compound,
                        hbm_time_ms=hbm_ms,
                    )
                )
    return rows


# ---------------------------------------------------------------------------
# Benchmark formatting
# ---------------------------------------------------------------------------


def _fmt_ctx(seq_len: int) -> str:
    if seq_len >= 1048576 and seq_len % 1048576 == 0:
        return f"{seq_len // 1048576}M"
    if seq_len % 1024 == 0:
        return f"{seq_len // 1024}K"
    return str(seq_len)


def run_benchmark() -> str:
    """Run CPU PyTorch evaluations and analytical GB200/H200 simulations.

    Returns markdown tables using ``### `` headings (never ``## ``).
    """
    torch.set_num_threads(1)

    joint_rows = evaluate_joint_methods(
        tasks=("single_needle", "multi_needle", "dense_32fact"),
        seq_len=2048,
        head_dim=64,
        n_q_heads=8,
        index_dim=64,
        k_tight=64,
        k_wide=256,
        num_trials=5,
    )
    idx_rows = evaluate_indexer_precision_ablation(
        tasks=("multi_needle", "dense_32fact"),
        seq_len=2048,
        head_dim=64,
        index_dim=64,
        top_k=128,
        num_trials=5,
    )
    res_rows = evaluate_residual_ablation(
        tasks=("multi_needle",),
        residual_windows=(0, 32, 64),
        seq_len=2048,
        head_dim=64,
        top_k=128,
        num_trials=5,
    )
    rope_rows = evaluate_rope_and_mla_ablation(seq_len=1024, seed=7)

    lines: list[str] = [
        "### 1. Real CPU PyTorch: Dense vs. Sparse vs. KIVI-2 vs. Joint Sparse+KIVI-2+Guardrails",
        "",
        "Config: `L=2048`, `H_q=8`, `H_kv=1` (GQA-8), `d_head=64`, `d_index=64` (JL proxy), "
        "`g=64`, `sinks=4`, `R=64`, `k_ladder=(64,128,256,512)`, 5 seeds/cell (CPU, 1 thread).",
        "Notes: For guarded methods, `top_k` selects from the KIVI-quantized middle pool while "
        "FP16 `sinks+R` are kept in addition (`Mean k = k_mid + sinks + R`), matching "
        "`B_step = L*b_idx + k*b_kv_q + (sinks+R)*b_fp16`. `Recall@k` measures fraction of dense "
        "FP16 head-mean top-64 recovered (for `dense_kivi2`, top-64 logit preservation). "
        "`Target Rec` is planted needle hit rate or 32-fact extraction recall. `Spearman` correlates "
        "dense FP16 head-mean logits vs. candidate indexer/quantized logits. `Trig%` is adaptive-k "
        "widening rate above `k_mid=64`.",
        "",
        "| Task | Method | Mean k | KV b | Idx | R | Recall@k | Target Rec | Mass Rec | Spearman | Cos Sim | L2 Err | Trig% |",
        "|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in joint_rows:
        lines.append(
            f"| {r.task} | {r.method} | {r.mean_k_used:.1f} | {r.kv_bits} | {r.idx_precision} "
            f"| {r.residual_window} | {r.recall_at_k:.4f} | {r.needle_or_fact_recall:.2f} "
            f"| {r.mass_recall:.4f} | {r.spearman_rank:.4f} | {r.attn_cosine_sim:.4f} "
            f"| {r.l2_error:.4f} | {r.adaptive_trigger_rate * 100.0:.0f}% |"
        )

    lines.extend([
        "",
        "### 2. Ablation: LightningIndexer Key Precision (`L=2048`, `k=128`, KIVI-2b + `sinks=4, R=64`)",
        "",
        "| Task | Idx Prec | Idx B/tok/L (d=128) | Recall@k | Target Rec | Spearman vs FP16-idx | Spearman vs Dense | Cos Sim |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for r in idx_rows:
        lines.append(
            f"| {r.task} | {r.idx_precision} | {r.indexer_bytes_per_tok_layer:.0f} "
            f"| {r.recall_at_k:.4f} | {r.needle_or_fact_recall:.2f} "
            f"| {r.spearman_vs_fp16_idx:.4f} | {r.spearman_vs_dense_attn:.4f} | {r.attn_cosine_sim:.4f} |"
        )

    lines.extend([
        "",
        "### 3. Ablation: FP16 Residual Window `R` (`multi_needle`, `L=2048`, `k=128`, `sinks=4`, KIVI-2b + INT4 idx)",
        "",
        "| Task | R | Sinks | Eff. bpe | Recall@k | Target Rec | Spearman | Cos Sim | L2 Err |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for r in res_rows:
        lines.append(
            f"| {r.task} | {r.residual_window} | {r.num_sinks} | {r.effective_bpe:.3f} "
            f"| {r.recall_at_k:.4f} | {r.needle_or_fact_recall:.2f} | {r.spearman_rank:.4f} "
            f"| {r.attn_cosine_sim:.4f} | {r.l2_error:.4f} |"
        )

    lines.extend([
        "",
        "### 4. Ablation: RoPE Smearing (GQA pre- vs. post-RoPE) & MLA Decoupled `k_r` Protection (`L=1024`)",
        "",
        "| Arch | Mode | B/tok/L | Comp vs FP16 | Cos Sim | Spearman | L2 Err | Max Logit Err |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for r in rope_rows:
        lines.append(
            f"| {r.arch} | {r.mode} | {r.bytes_per_tok_layer:.1f} | {r.compression_vs_fp16:.2f}x "
            f"| {r.attn_cosine_sim:.4f} | {r.spearman_rank:.4f} | {r.l2_error:.4f} | {r.max_logit_error:.4f} |"
        )

    gb200 = HARDWARE_PRESETS["gb200_nvl72_gpu"]
    h200 = HARDWARE_PRESETS["h200"]
    lines.extend([
        "",
        "### 5. Analytical Capacity vs. Read-BW Simulation (GB200 / H200) — analytical simulation, not hardware measurement",
        "",
        f"Uses `hw_sim.HARDWARE_PRESETS` (`GB200`: {gb200.hbm_bw_gbs:.0f} GB/s peak, "
        f"{gb200.hbm_bw_gbs * MEMORY_EFFICIENCY:.0f} GB/s eff.; `H200`: {h200.hbm_bw_gbs:.0f} GB/s peak, "
        f"{h200.hbm_bw_gbs * MEMORY_EFFICIENCY:.0f} GB/s eff. at `MEMORY_EFFICIENCY={MEMORY_EFFICIENCY:.2f}`). "
        "`Main GB` excludes auxiliary indexer/compressed blocks (`Cap Main` = quant-only saving, never "
        "`sparsity * quant`). `Read GB` includes selected quantized KV + FP16 sinks/residual + linear-L "
        "indexer/compressed scan (excludes weights, compute, launch overhead, and random-gather coalescing "
        "penalties). `*` = resident total cache exceeds single-GPU HBM.",
        "",
    ])

    for arch_key, title in (
        ("llama3_70b_gqa8", "Llama-3 70B GQA-8 (80L, H_kv=8, d=128, FP16=4096 B/tok/L, d_idx=128)"),
        ("deepseek_v3_2_mla", "DeepSeek-V3.2-class MLA (61L, c_kv=512 + FP16 k_r=64, FP16=1152 B/tok/L, d_idx=128)"),
    ):
        cost_rows = estimate_joint_kv_costs(
            seq_lens=(8192, 65536, 131072, 1048576),
            hw_keys=("gb200_nvl72_gpu", "h200"),
            arch_key=arch_key,  # type: ignore[arg-type]
        )
        by_key = {(c.hardware_key, c.seq_len, c.method): c for c in cost_rows}
        lines.extend([
            f"#### {title}",
            "",
            "| Context | Method | Main GB | Aux GB | Total GB | Cap Main | Cap Tot | Read GB | Idx/Cmp GB | Net BW Cut | Naive Q*L/k | GB200 ms | H200 ms |",
            "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        methods = (
            "dense_fp16",
            "dense_kivi2_g64_R0",
            "dense_kivi2_g64_R64_s4",
            "dsa_fp16_k2048_fp8idx",
            "dsa_kivi2_k2048_R0_no_idx",
            "dsa_kivi2_k2048_R64_s4_fp8idx",
            "dsa_kivi2_k2048_R64_s4_int4idx",
            "dsa_kivi2_k2048_R64_s4_int2idx",
            "dsa_kivi4_k2048_R64_s4_int4idx",
            "nsa_kivi2_b64_R64_s4",
        )
        for ctx in (8192, 65536, 131072, 1048576):
            for m_name in methods:
                g = by_key[("gb200_nvl72_gpu", ctx, m_name)]
                h = by_key[("h200", ctx, m_name)]
                flag = ""
                if not g.fits_kv_in_hbm and not h.fits_kv_in_hbm:
                    flag = "* (OOM)"
                elif not h.fits_kv_in_hbm:
                    flag = "* (H200)"
                idx_cmp = g.read_indexer_gb + g.read_compressed_gb
                lines.append(
                    f"| {_fmt_ctx(ctx)} | {m_name} | {g.main_kv_cache_gb:.3f} | {g.aux_cache_gb:.3f} "
                    f"| {g.total_cache_gb:.3f}{flag} | {g.capacity_saving_main_vs_fp16:.2f}x "
                    f"| {g.capacity_saving_total_vs_fp16:.2f}x | {g.read_per_step_gb:.3f} "
                    f"| {idx_cmp:.3f} | {g.read_bw_saving_vs_fp16:.2f}x "
                    f"| {g.naive_compound_factor:.1f}x | {g.hbm_time_ms:.3f} | {h.hbm_time_ms:.3f} |"
                )
        lines.append("")

    return "\n".join(lines).rstrip()


if __name__ == "__main__":
    print(run_benchmark())
