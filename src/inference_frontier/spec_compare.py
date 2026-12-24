"""Analytical roofline & toy-model comparison of speculative decoding families.

Compares four speculative decoding families against standard autoregressive (AR)
decoding across batch sizes ``B in {1, 4, 16, 32, 64, 128}`` on datacenter GPU
rooflines (H200 and GB200 classes from :mod:`inference_frontier.hw_sim`):

- ``ngram``: Prompt Lookup / n-gram retrieval decoding (Saxena, 2023).
- ``medusa``: Parallel decoding heads with sparse tree verification
  (Cai et al., 2024, ``arXiv:2401.10774``).
- ``eagle3``: Single-layer serial autoregressive draft tree with multi-layer
  target feature fusion (Li et al., 2025, ``arXiv:2503.01840``).
- ``dflash``: Parallel block-diffusion drafter with target hidden-state KV
  injection (Chen et al., 2026, ``arXiv:2602.06036``).

DISCLAIMER:
    All throughput, latency, crossover, and cost numbers produced by the
    roofline simulator are **analytical simulation, not hardware measurement**.
    Per-position acceptance rates (``alpha_base``, ``alpha_decay``,
    ``match_prob``) are illustrative modeling assumptions, not measured
    acceptance rates from target checkpoints. The CPU toy verification check
    runs exact lossless rejection sampling on synthetic distributions only.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, replace
from typing import Literal, Sequence

import torch

from inference_frontier.dflash_spec import (
    _normalize_probs,
    exact_speculative_verify,
    expected_accepted_length,
)
from inference_frontier.hw_sim import (
    HARDWARE_PRESETS,
    KV_BYTES_PER_ELEM,
    MODEL_PRESETS,
    WEIGHT_BYTES_PER_PARAM,
    HardwareSpec,
    ModelSpec,
    Precision,
    estimate_roofline,
)

WorkloadKey = Literal["general", "grounded"]
VerifyRegime = Literal["compute_bound", "memory_bound"]

DEFAULT_BATCH_SIZES: tuple[int, ...] = (1, 4, 16, 32, 64, 128)
DEFAULT_VOCAB_SIZE: int = 128_256
SIMULATION_TAG: str = "analytical_roofline_simulation"


@dataclass(frozen=True)
class SpecMethodConfig:
    """Analytical architecture & acceptance parameters for a spec-decode family."""

    key: str
    label: str
    family: str
    citation: str
    draft_depth: int
    draft_tokens_verified: int
    serial_draft_passes: int
    draft_layers: int
    draft_beam_tokens: int
    match_prob: float
    alpha_base: float
    alpha_decay: float
    draft_head_count: int = 0
    draft_fused_target_layers: int = 0
    draft_uses_lm_head: bool = False
    tree_mask_attn_factor: float = 1.0
    kernel_launch_ms: float = 0.03
    host_draft_base_ms: float = 0.0
    host_draft_per_seq_ms: float = 0.0
    ragged_verify: bool = True
    notes: str = ""


@dataclass(frozen=True)
class SpecSimResult:
    """Analytical roofline simulation output for one method/batch configuration."""

    method: str
    label: str
    workload: str
    model: str
    hardware: str
    precision: str
    batch_size: int
    seq_len: int
    expected_tau: float
    avg_verify_tokens: float
    draft_params_b: float
    draft_ms: float
    verify_ms: float
    cycle_ms: float
    ar_baseline_ms: float
    speedup_vs_ar: float
    effective_tok_s: float
    per_stream_tok_s: float
    verify_ai: float
    ridge_point: float
    verify_regime: VerifyRegime
    draft_overhead_frac: float
    cost_multiplier_vs_ar: float
    flops_per_token_ratio: float
    requires_offload: bool
    simulation_tag: str = SIMULATION_TAG


# Illustrative analytical presets (NOT measured checkpoint acceptance rates).
# Structural parameters follow published designs where specified:
# - Prompt Lookup: 0 learned params, short continuation (K=5).
# - Medusa: 4 parallel heads, depth 4, sparse tree (24 candidate nodes).
# - EAGLE-3: 1-layer AR drafter, depth 6, 48 draft tree tokens (70B setting in
#   arXiv:2503.01840), fusing 3 target layers, top-8 active beam per step.
# - DFlash: 5-layer parallel block-diffusion drafter, block size 16, 1 forward
#   pass, 5 fused target layers (arXiv:2602.06036 default config).
WORKLOAD_CONFIGS: dict[str, dict[str, SpecMethodConfig]] = {
    "general": {
        "none": SpecMethodConfig(
            key="none",
            label="Baseline AR",
            family="autoregressive",
            citation="Standard decode",
            draft_depth=0,
            draft_tokens_verified=0,
            serial_draft_passes=0,
            draft_layers=0,
            draft_beam_tokens=0,
            match_prob=1.0,
            alpha_base=0.0,
            alpha_decay=1.0,
            kernel_launch_ms=0.0,
            notes="Single-token autoregressive decoding (no drafting).",
        ),
        "ngram": SpecMethodConfig(
            key="ngram",
            label="Prompt Lookup",
            family="n-gram / lookup",
            citation="Saxena (2023)",
            draft_depth=5,
            draft_tokens_verified=5,
            serial_draft_passes=0,
            draft_layers=0,
            draft_beam_tokens=0,
            match_prob=0.12,
            alpha_base=0.58,
            alpha_decay=0.92,
            kernel_launch_ms=0.02,
            host_draft_base_ms=0.02,
            host_draft_per_seq_ms=0.008,
            ragged_verify=True,
            notes="Zero-param prompt n-gram matching; low hit rate on open-ended text.",
        ),
        "medusa": SpecMethodConfig(
            key="medusa",
            label="Medusa (4H tree)",
            family="parallel heads",
            citation="arXiv:2401.10774",
            draft_depth=4,
            draft_tokens_verified=24,
            serial_draft_passes=1,
            draft_layers=0,
            draft_beam_tokens=1,
            match_prob=1.0,
            alpha_base=0.68,
            alpha_decay=0.84,
            draft_head_count=4,
            tree_mask_attn_factor=1.10,
            kernel_launch_ms=0.03,
            notes="4 independent parallel heads + 24-node sparse tree verify.",
        ),
        "eagle3": SpecMethodConfig(
            key="eagle3",
            label="EAGLE-3 (tree-48)",
            family="serial AR tree",
            citation="arXiv:2503.01840",
            draft_depth=6,
            draft_tokens_verified=48,
            serial_draft_passes=6,
            draft_layers=1,
            draft_beam_tokens=8,
            match_prob=1.0,
            alpha_base=0.85,
            alpha_decay=0.96,
            draft_fused_target_layers=3,
            draft_uses_lm_head=True,
            tree_mask_attn_factor=1.12,
            kernel_launch_ms=0.03,
            notes="1-layer serial AR drafter (6 passes, depth 6, 48-token tree for 70B).",
        ),
        "dflash": SpecMethodConfig(
            key="dflash",
            label="DFlash (blk-16)",
            family="block diffusion",
            citation="arXiv:2602.06036",
            draft_depth=16,
            draft_tokens_verified=16,
            serial_draft_passes=1,
            draft_layers=5,
            draft_beam_tokens=16,
            match_prob=1.0,
            alpha_base=0.80,
            alpha_decay=0.96,
            draft_fused_target_layers=5,
            draft_uses_lm_head=True,
            tree_mask_attn_factor=1.0,
            kernel_launch_ms=0.03,
            notes="5-layer parallel block-diffusion drafter (1 pass, block=16, target KV injection).",
        ),
    },
    "grounded": {
        "none": SpecMethodConfig(
            key="none",
            label="Baseline AR",
            family="autoregressive",
            citation="Standard decode",
            draft_depth=0,
            draft_tokens_verified=0,
            serial_draft_passes=0,
            draft_layers=0,
            draft_beam_tokens=0,
            match_prob=1.0,
            alpha_base=0.0,
            alpha_decay=1.0,
            kernel_launch_ms=0.0,
            notes="Single-token autoregressive decoding (no drafting).",
        ),
        "ngram": SpecMethodConfig(
            key="ngram",
            label="Prompt Lookup",
            family="n-gram / lookup",
            citation="Saxena (2023)",
            draft_depth=8,
            draft_tokens_verified=8,
            serial_draft_passes=0,
            draft_layers=0,
            draft_beam_tokens=0,
            match_prob=0.72,
            alpha_base=0.88,
            alpha_decay=0.97,
            kernel_launch_ms=0.02,
            host_draft_base_ms=0.02,
            host_draft_per_seq_ms=0.010,
            ragged_verify=True,
            notes="Input-grounded RAG / code-edit / copy regime with frequent n-gram hits.",
        ),
        "medusa": SpecMethodConfig(
            key="medusa",
            label="Medusa (4H tree)",
            family="parallel heads",
            citation="arXiv:2401.10774",
            draft_depth=4,
            draft_tokens_verified=24,
            serial_draft_passes=1,
            draft_layers=0,
            draft_beam_tokens=1,
            match_prob=1.0,
            alpha_base=0.74,
            alpha_decay=0.88,
            draft_head_count=4,
            tree_mask_attn_factor=1.10,
            kernel_launch_ms=0.03,
            notes="4 independent parallel heads + 24-node sparse tree verify.",
        ),
        "eagle3": SpecMethodConfig(
            key="eagle3",
            label="EAGLE-3 (tree-48)",
            family="serial AR tree",
            citation="arXiv:2503.01840",
            draft_depth=6,
            draft_tokens_verified=48,
            serial_draft_passes=6,
            draft_layers=1,
            draft_beam_tokens=8,
            match_prob=1.0,
            alpha_base=0.90,
            alpha_decay=0.97,
            draft_fused_target_layers=3,
            draft_uses_lm_head=True,
            tree_mask_attn_factor=1.12,
            kernel_launch_ms=0.03,
            notes="1-layer serial AR drafter (6 passes, depth 6, 48-token tree for 70B).",
        ),
        "dflash": SpecMethodConfig(
            key="dflash",
            label="DFlash (blk-16)",
            family="block diffusion",
            citation="arXiv:2602.06036",
            draft_depth=16,
            draft_tokens_verified=16,
            serial_draft_passes=1,
            draft_layers=5,
            draft_beam_tokens=16,
            match_prob=1.0,
            alpha_base=0.86,
            alpha_decay=0.97,
            draft_fused_target_layers=5,
            draft_uses_lm_head=True,
            tree_mask_attn_factor=1.0,
            kernel_launch_ms=0.03,
            notes="5-layer parallel block-diffusion drafter (1 pass, block=16, target KV injection).",
        ),
    },
}

DEFAULT_METHOD_ORDER: tuple[str, ...] = ("none", "ngram", "medusa", "eagle3", "dflash")


def _resolve_model(model: ModelSpec | str) -> ModelSpec:
    if isinstance(model, ModelSpec):
        return model
    if model in MODEL_PRESETS:
        return MODEL_PRESETS[model]
    raise KeyError(f"Unknown model preset {model!r}. Available: {sorted(MODEL_PRESETS)}")


def _resolve_hw(hw: HardwareSpec | str) -> HardwareSpec:
    if isinstance(hw, HardwareSpec):
        return hw
    if hw in HARDWARE_PRESETS:
        return HARDWARE_PRESETS[hw]
    raise KeyError(f"Unknown hardware preset {hw!r}. Available: {sorted(HARDWARE_PRESETS)}")


def get_method_config(
    method: str,
    workload: WorkloadKey = "general",
) -> SpecMethodConfig:
    """Look up a speculative decoding preset for the given workload."""
    if workload not in WORKLOAD_CONFIGS:
        raise ValueError(f"Unknown workload {workload!r}; expected {sorted(WORKLOAD_CONFIGS)}")
    table = WORKLOAD_CONFIGS[workload]
    if method not in table:
        raise KeyError(f"Unknown spec method {method!r}. Available: {sorted(table)}")
    return table[method]


def compute_expected_tau(cfg: SpecMethodConfig) -> float:
    """Expected emitted tokens per verify step (including correction/bonus token).

    Reuses :func:`inference_frontier.dflash_spec.expected_accepted_length` when
    per-position acceptance is uniform (``alpha_decay == 1.0``). When acceptance
    decays across draft slots, evaluates ``1 + sum_{k=1..D} prod_{j=0..k-1} alpha_j``.
    For retrieval methods with ``match_prob < 1.0``, blends with ``1.0`` (miss).
    """
    if cfg.draft_depth <= 0 or cfg.alpha_base <= 0.0:
        return 1.0
    if not (0.0 <= cfg.match_prob <= 1.0):
        raise ValueError(f"match_prob must be in [0, 1], got {cfg.match_prob}")
    if not (0.0 <= cfg.alpha_base <= 1.0):
        raise ValueError(f"alpha_base must be in [0, 1], got {cfg.alpha_base}")
    if not (0.0 <= cfg.alpha_decay <= 1.0):
        raise ValueError(f"alpha_decay must be in [0, 1], got {cfg.alpha_decay}")

    if cfg.alpha_decay == 1.0:
        tau_hit = expected_accepted_length(cfg.draft_depth, cfg.alpha_base)
    else:
        tau_hit = 1.0
        survival = 1.0
        for pos in range(cfg.draft_depth):
            alpha_pos = cfg.alpha_base * (cfg.alpha_decay ** pos)
            survival *= alpha_pos
            tau_hit += survival

    return (1.0 - cfg.match_prob) * 1.0 + cfg.match_prob * tau_hit


def compute_avg_verify_tokens(cfg: SpecMethodConfig) -> float:
    """Average tokens per sequence submitted to the target verify pass."""
    if cfg.draft_tokens_verified <= 0:
        return 1.0
    if cfg.ragged_verify and cfg.match_prob < 1.0:
        return 1.0 + cfg.match_prob * cfg.draft_tokens_verified
    return 1.0 + float(cfg.draft_tokens_verified)


def estimate_draft_params_b(
    model: ModelSpec,
    cfg: SpecMethodConfig,
    vocab_size: int = DEFAULT_VOCAB_SIZE,
) -> float:
    """Estimate drafter parameter count (billions) from target ``ModelSpec``."""
    if cfg.serial_draft_passes == 0:
        return 0.0

    d = float(model.d_model)
    v = float(vocab_size)
    embed_lm_b = (2.0 * d * v) / 1e9
    lm_head_b = (d * v) / 1e9

    if cfg.draft_head_count > 0:
        # Medusa head: residual projection (d x d) + per-head LM projection (d x V).
        per_head_b = (d * d) / 1e9 + lm_head_b
        return cfg.draft_head_count * per_head_b

    # Dense-equivalent single transformer layer derived from active target params.
    # Clamped below by 12 * d^2 for extreme sparse models where active_params < embed.
    raw_per_layer_b = (model.active_params_b - embed_lm_b) / max(1, model.n_layers)
    dense_fallback_b = (12.0 * d * d) / 1e9
    per_layer_b = raw_per_layer_b if raw_per_layer_b > 0.0 else dense_fallback_b

    fuse_proj_b = (cfg.draft_fused_target_layers * d * d) / 1e9
    head_b = lm_head_b if cfg.draft_uses_lm_head else 0.0
    return cfg.draft_layers * per_layer_b + fuse_proj_b + head_b


def _estimate_draft_cost(
    model: ModelSpec,
    cfg: SpecMethodConfig,
    precision: Precision,
    batch_size: int,
    seq_len: int,
    eff_tflops: float,
    eff_bw_gbs: float,
    mla_ratio: float,
    vocab_size: int,
) -> tuple[float, float, float]:
    """Return ``(draft_ms, draft_params_b, draft_flops)`` for one verify cycle."""
    host_ms = cfg.host_draft_base_ms + cfg.host_draft_per_seq_ms * batch_size
    if cfg.serial_draft_passes == 0:
        # Prompt Lookup: zero GPU draft weights/FLOPs, CPU scan + tiny launch overhead.
        launch_ms = cfg.kernel_launch_ms if cfg.draft_tokens_verified > 0 else 0.0
        return host_ms + launch_ms, 0.0, 0.0

    w_bytes = WEIGHT_BYTES_PER_PARAM[precision]
    kv_elem_bytes = KV_BYTES_PER_ELEM[precision]
    draft_params_b = estimate_draft_params_b(model, cfg, vocab_size=vocab_size)
    draft_weight_bytes = draft_params_b * w_bytes * 1e9

    draft_kv_per_tok = (
        2.0 * cfg.draft_layers * model.n_kv_heads * model.head_dim * kv_elem_bytes
    ) / mla_ratio
    draft_kv_bytes_per_pass = batch_size * seq_len * draft_kv_per_tok

    # Each serial pass reads drafter weights + draft KV cache and executes linear +
    # attention FLOPs across `batch_size * draft_beam_tokens` tokens.
    total_draft_ms = host_ms
    total_draft_flops = 0.0
    for step in range(cfg.serial_draft_passes):
        tokens_in_pass = batch_size * cfg.draft_beam_tokens
        lin_flops = 2.0 * (draft_params_b * 1e9) * tokens_in_pass
        if cfg.draft_layers > 0:
            ctx_len = seq_len + (step + 1) * cfg.draft_beam_tokens
            attn_flops = 2.0 * cfg.draft_layers * tokens_in_pass * ctx_len * model.d_model
            kv_bytes = draft_kv_bytes_per_pass + tokens_in_pass * draft_kv_per_tok
        else:
            attn_flops = 0.0
            kv_bytes = 0.0
        pass_flops = lin_flops + attn_flops
        pass_bytes = draft_weight_bytes + kv_bytes
        pass_s = max(
            pass_flops / (eff_tflops * 1e12),
            pass_bytes / (eff_bw_gbs * 1e9),
        )
        total_draft_flops += pass_flops
        total_draft_ms += pass_s * 1000.0 + cfg.kernel_launch_ms

    return total_draft_ms, draft_params_b, total_draft_flops


def simulate_spec_method(
    method: str,
    model: ModelSpec | str = "llama3_70b",
    hw: HardwareSpec | str = "h200",
    precision: Precision = "fp8",
    batch_size: int = 1,
    seq_len: int = 2048,
    workload: WorkloadKey = "general",
    mla_ratio: float = 1.0,
    disagg_pd: bool = True,
    vocab_size: int = DEFAULT_VOCAB_SIZE,
    config_override: SpecMethodConfig | None = None,
) -> SpecSimResult:
    """Run an analytical roofline simulation for one speculative decoding method.

    Reuses :func:`inference_frontier.hw_sim.estimate_roofline` for baseline
    effective TFLOPS, effective memory bandwidth, offload flags, and memory
    footprint. All outputs are analytical simulations, not hardware measurements.
    """
    m = _resolve_model(model)
    h = _resolve_hw(hw)
    cfg = config_override if config_override is not None else get_method_config(method, workload)

    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if seq_len < 1:
        raise ValueError(f"seq_len must be >= 1, got {seq_len}")
    if vocab_size < 1:
        raise ValueError(f"vocab_size must be >= 1, got {vocab_size}")

    base = estimate_roofline(
        model=m,
        hw=h,
        precision=precision,
        batch_size=batch_size,
        seq_len=seq_len,
        mla_ratio=mla_ratio,
        spec_speedup=1.0,
        disagg_pd=disagg_pd,
    )
    eff_tflops = base.effective_tflops
    eff_bw_gbs = base.effective_bw_gbs
    ridge_point = base.ridge_point
    ar_baseline_ms = base.tpot_ms

    kv_elem_bytes = KV_BYTES_PER_ELEM[precision]
    kv_bytes_per_tok = (
        2.0 * m.n_layers * m.n_kv_heads * m.head_dim * kv_elem_bytes
    ) / mla_ratio

    # Baseline 1-token FLOPs per step for relative FLOPs/token energy accounting.
    ar_flops = base.decode_flops

    if cfg.key == "none":
        return SpecSimResult(
            method=cfg.key,
            label=cfg.label,
            workload=workload,
            model=m.key,
            hardware=h.key,
            precision=precision,
            batch_size=batch_size,
            seq_len=seq_len,
            expected_tau=1.0,
            avg_verify_tokens=1.0,
            draft_params_b=0.0,
            draft_ms=0.0,
            verify_ms=ar_baseline_ms,
            cycle_ms=ar_baseline_ms,
            ar_baseline_ms=ar_baseline_ms,
            speedup_vs_ar=1.0,
            effective_tok_s=base.decode_tok_s,
            per_stream_tok_s=base.per_stream_tok_s,
            verify_ai=base.decode_ai,
            ridge_point=ridge_point,
            verify_regime=base.decode_regime,
            draft_overhead_frac=0.0,
            cost_multiplier_vs_ar=1.0,
            flops_per_token_ratio=1.0,
            requires_offload=base.requires_offload,
        )

    tau = compute_expected_tau(cfg)
    avg_v = compute_avg_verify_tokens(cfg)

    # Target verify pass: weights and prefix KV cache read once; all `avg_v`
    # query tokens per sequence execute linear GEMMs + attention + KV write.
    verify_lin_flops = 2.0 * (m.active_params_b * 1e9) * (batch_size * avg_v)
    verify_attn_flops = (
        2.0
        * m.n_layers
        * batch_size
        * avg_v
        * (seq_len + avg_v)
        * m.d_model
        * cfg.tree_mask_attn_factor
    )
    verify_flops = verify_lin_flops + verify_attn_flops
    verify_bytes = (
        base.active_weights_gb * 1e9
        + base.kv_cache_gb * 1e9
        + batch_size * avg_v * kv_bytes_per_tok
    )
    verify_ai = verify_flops / verify_bytes
    verify_regime: VerifyRegime = (
        "compute_bound" if verify_ai >= ridge_point else "memory_bound"
    )

    decode_contention = 1.0 if disagg_pd else min(2.5, 1.0 + 0.03 * max(0, batch_size - 1))
    verify_s = max(
        verify_flops / (eff_tflops * 1e12),
        verify_bytes / (eff_bw_gbs * 1e9),
    )
    verify_ms = verify_s * decode_contention * 1000.0

    draft_ms, draft_params_b, draft_flops = _estimate_draft_cost(
        model=m,
        cfg=cfg,
        precision=precision,
        batch_size=batch_size,
        seq_len=seq_len,
        eff_tflops=eff_tflops,
        eff_bw_gbs=eff_bw_gbs,
        mla_ratio=mla_ratio,
        vocab_size=vocab_size,
    )
    cycle_ms = draft_ms + verify_ms
    tpot_ms = cycle_ms / tau
    speedup = ar_baseline_ms / tpot_ms
    effective_tok_s = (batch_size * 1000.0) / tpot_ms
    per_stream_tok_s = 1000.0 / tpot_ms
    cost_mult = 1.0 / speedup
    flops_ratio = (verify_flops + draft_flops) / (tau * ar_flops)

    return SpecSimResult(
        method=cfg.key,
        label=cfg.label,
        workload=workload,
        model=m.key,
        hardware=h.key,
        precision=precision,
        batch_size=batch_size,
        seq_len=seq_len,
        expected_tau=tau,
        avg_verify_tokens=avg_v,
        draft_params_b=draft_params_b,
        draft_ms=draft_ms,
        verify_ms=verify_ms,
        cycle_ms=cycle_ms,
        ar_baseline_ms=ar_baseline_ms,
        speedup_vs_ar=speedup,
        effective_tok_s=effective_tok_s,
        per_stream_tok_s=per_stream_tok_s,
        verify_ai=verify_ai,
        ridge_point=ridge_point,
        verify_regime=verify_regime,
        draft_overhead_frac=draft_ms / cycle_ms if cycle_ms > 0.0 else 0.0,
        cost_multiplier_vs_ar=cost_mult,
        flops_per_token_ratio=flops_ratio,
        requires_offload=base.requires_offload,
    )


def compare_spec_methods(
    model: ModelSpec | str = "llama3_70b",
    hw: HardwareSpec | str = "h200",
    precision: Precision = "fp8",
    batch_sizes: Sequence[int] = DEFAULT_BATCH_SIZES,
    seq_len: int = 2048,
    workload: WorkloadKey = "general",
    mla_ratio: float = 1.0,
    disagg_pd: bool = True,
    methods: Sequence[str] = DEFAULT_METHOD_ORDER,
) -> list[SpecSimResult]:
    """Sweep speculative decoding methods across batch sizes on a target roofline."""
    results: list[SpecSimResult] = []
    for b in batch_sizes:
        for method in methods:
            results.append(
                simulate_spec_method(
                    method=method,
                    model=model,
                    hw=hw,
                    precision=precision,
                    batch_size=b,
                    seq_len=seq_len,
                    workload=workload,
                    mla_ratio=mla_ratio,
                    disagg_pd=disagg_pd,
                )
            )
    return results


def optimal_spec_method(
    batch_size: int,
    model: ModelSpec | str = "llama3_70b",
    hw: HardwareSpec | str = "h200",
    precision: Precision = "fp8",
    seq_len: int = 2048,
    workload: WorkloadKey = "general",
    mla_ratio: float = 1.0,
    disagg_pd: bool = True,
    min_speedup_threshold: float = 1.0,
    allow_ngram: bool = True,
) -> str:
    """Select the speculative decoding method with highest analytical speedup.

    Returns ``"none"`` when no speculative method meets or exceeds
    ``min_speedup_threshold`` (default ``1.0``, i.e. strictly faster than AR
    once ``> 1.0``).
    """
    candidates = ("ngram", "medusa", "eagle3", "dflash") if allow_ngram else (
        "medusa", "eagle3", "dflash"
    )
    best_key = "none"
    best_speedup = min_speedup_threshold
    for method in candidates:
        res = simulate_spec_method(
            method=method,
            model=model,
            hw=hw,
            precision=precision,
            batch_size=batch_size,
            seq_len=seq_len,
            workload=workload,
            mla_ratio=mla_ratio,
            disagg_pd=disagg_pd,
        )
        if res.speedup_vs_ar > best_speedup:
            best_speedup = res.speedup_vs_ar
            best_key = method
    return best_key


def find_crossover_batch_size(
    method: str,
    model: ModelSpec | str = "llama3_70b",
    hw: HardwareSpec | str = "h200",
    precision: Precision = "fp8",
    seq_len: int = 2048,
    workload: WorkloadKey = "general",
    mla_ratio: float = 1.0,
    disagg_pd: bool = True,
    max_batch: int = 512,
    config_override: SpecMethodConfig | None = None,
) -> int | None:
    """Find smallest batch size ``B in [1, max_batch]`` with ``speedup_vs_ar < 1.0``."""
    if method == "none":
        return None
    for b in range(1, max_batch + 1):
        res = simulate_spec_method(
            method=method,
            model=model,
            hw=hw,
            precision=precision,
            batch_size=b,
            seq_len=seq_len,
            workload=workload,
            mla_ratio=mla_ratio,
            disagg_pd=disagg_pd,
            config_override=config_override,
        )
        if res.speedup_vs_ar < 1.0:
            return b
    return None


def exact_tree_verify_step(
    p_target: torch.Tensor,
    q_branches: torch.Tensor,
    generator: torch.Generator | None = None,
) -> tuple[int, bool, int | None]:
    """Lossless multi-branch node verification via sequential residual rejection.

    Implements SpecInfer-style multi-draft rejection at one tree node:
    each branch ``m`` proposes a token from ``q_branches[m]``, accepts w.p.
    ``min(1, p_res[tok] / q_m[tok])``, and otherwise updates the residual
    ``p_res <- norm(max(0, p_res - q_m))``. If all branches reject, samples
    the correction token from the final residual distribution.

    Returns ``(emitted_token, accepted_any_branch, accepted_branch_index)``.
    """
    if p_target.ndim != 1:
        raise ValueError(f"p_target must be 1D (vocab,), got {tuple(p_target.shape)}")
    if q_branches.ndim != 2 or q_branches.shape[1] != p_target.shape[0]:
        raise ValueError(
            f"q_branches must be 2D (num_branches, {p_target.shape[0]}), "
            f"got {tuple(q_branches.shape)}"
        )

    p_res = _normalize_probs(p_target.unsqueeze(0), "p_target").squeeze(0)
    q_all = _normalize_probs(q_branches, "q_branches")

    for branch_idx in range(q_all.shape[0]):
        q_m = q_all[branch_idx]
        tok = int(torch.multinomial(q_m, num_samples=1, generator=generator).item())
        p_tok = float(p_res[tok].item())
        q_tok = float(q_m[tok].item())
        alpha = min(1.0, p_tok / q_tok) if q_tok > 0.0 else 0.0
        u = float(torch.rand((), generator=generator, device=p_res.device, dtype=torch.float64).item())
        if u <= alpha:
            return tok, True, branch_idx

        residual = (p_res - q_m).clamp_min(0.0)
        res_sum = float(residual.sum().item())
        if res_sum <= 0.0:
            # Target mass completely covered; resample safely from current residual.
            fallback = int(torch.multinomial(p_res, num_samples=1, generator=generator).item())
            return fallback, False, None
        p_res = residual / res_sum

    corr = int(torch.multinomial(p_res, num_samples=1, generator=generator).item())
    return corr, False, None


def exact_tree_node_accept_prob(
    p_target: torch.Tensor,
    q_branches: torch.Tensor,
) -> float:
    """Exact closed-form probability that any branch at a node is accepted."""
    p_res = _normalize_probs(p_target.unsqueeze(0), "p_target").squeeze(0)
    q_all = _normalize_probs(q_branches, "q_branches")
    reject_all = 1.0
    for branch_idx in range(q_all.shape[0]):
        q_m = q_all[branch_idx]
        beta_m = float(torch.minimum(p_res, q_m).sum().item())
        reject_all *= max(0.0, 1.0 - beta_m)
        if reject_all <= 0.0:
            return 1.0
        residual = (p_res - q_m).clamp_min(0.0)
        res_sum = float(residual.sum().item())
        if res_sum <= 0.0:
            return 1.0
        p_res = residual / res_sum
    return 1.0 - reject_all


def run_toy_verification_check(
    n_trials: int = 8000,
    seed: int = 2026,
) -> dict[str, float]:
    """Run CPU toy Monte Carlo checks for chain and tree-node lossless verification."""
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    gen = torch.Generator().manual_seed(seed)

    # 1. Chain check reusing dflash_spec.exact_speculative_verify (block K=4, V=6).
    p_chain = torch.tensor(
        [
            [0.50, 0.25, 0.12, 0.07, 0.04, 0.02],
            [0.45, 0.30, 0.10, 0.08, 0.05, 0.02],
            [0.10, 0.55, 0.15, 0.10, 0.06, 0.04],
            [0.35, 0.15, 0.30, 0.10, 0.06, 0.04],
            [0.40, 0.20, 0.15, 0.10, 0.10, 0.05],  # bonus slot
        ],
        dtype=torch.float64,
    )
    q_chain = torch.tensor(
        [
            [0.42, 0.28, 0.15, 0.08, 0.05, 0.02],
            [0.38, 0.32, 0.12, 0.10, 0.05, 0.03],
            [0.15, 0.45, 0.20, 0.10, 0.06, 0.04],
            [0.30, 0.20, 0.25, 0.12, 0.08, 0.05],
        ],
        dtype=torch.float64,
    )
    slot_alphas = [
        float(torch.minimum(p_chain[k], q_chain[k]).sum().item()) for k in range(4)
    ]
    tau_chain_formula = 1.0
    surv = 1.0
    for a in slot_alphas:
        surv *= a
        tau_chain_formula += surv

    # Also verify uniform-alpha helper identity on constant alpha=0.8.
    tau_uniform_expected = expected_accepted_length(4, 0.8)
    tau_uniform_closed = (1.0 - 0.8**5) / (1.0 - 0.8)

    vocab = p_chain.shape[1]
    slot0_counts = torch.zeros(vocab, dtype=torch.float64)
    emitted_total = 0.0
    for _ in range(n_trials):
        draft = torch.multinomial(q_chain, num_samples=1, generator=gen).squeeze(-1)
        res = exact_speculative_verify(p_chain, q_chain, draft, generator=gen)
        slot0_counts[int(res.tokens[0].item())] += 1.0
        emitted_total += float(res.tokens.numel())

    chain_tv_slot0 = 0.5 * float((slot0_counts / n_trials - p_chain[0]).abs().sum().item())
    tau_chain_empirical = emitted_total / n_trials

    # 2. Multi-branch tree-node check (3 draft branches covering top-3 target modes).
    p_node = torch.tensor([0.45, 0.25, 0.15, 0.08, 0.05, 0.02], dtype=torch.float64)
    q_tree = torch.tensor(
        [
            [0.70, 0.15, 0.05, 0.04, 0.04, 0.02],
            [0.05, 0.70, 0.15, 0.05, 0.03, 0.02],
            [0.05, 0.10, 0.65, 0.10, 0.05, 0.05],
        ],
        dtype=torch.float64,
    )
    single_branch_accept = exact_tree_node_accept_prob(p_node, q_tree[:1])
    tree_accept_formula = exact_tree_node_accept_prob(p_node, q_tree)

    tree_counts = torch.zeros(vocab, dtype=torch.float64)
    tree_accepts = 0
    for _ in range(n_trials):
        tok, accepted, _ = exact_tree_verify_step(p_node, q_tree, generator=gen)
        tree_counts[tok] += 1.0
        if accepted:
            tree_accepts += 1

    tree_tv = 0.5 * float((tree_counts / n_trials - p_node).abs().sum().item())
    tree_accept_empirical = tree_accepts / n_trials
    elapsed_s = time.perf_counter() - t0

    return {
        "n_trials": float(n_trials),
        "chain_tv_slot0": chain_tv_slot0,
        "chain_tau_formula": tau_chain_formula,
        "chain_tau_empirical": tau_chain_empirical,
        "chain_tau_abs_err": abs(tau_chain_empirical - tau_chain_formula),
        "uniform_tau_err": abs(tau_uniform_expected - tau_uniform_closed),
        "tree_tv": tree_tv,
        "tree_single_branch_accept": single_branch_accept,
        "tree_accept_formula": tree_accept_formula,
        "tree_accept_empirical": tree_accept_empirical,
        "tree_accept_abs_err": abs(tree_accept_empirical - tree_accept_formula),
        "elapsed_s": elapsed_s,
    }


def _fmt_regime(regime: VerifyRegime) -> str:
    return "C" if regime == "compute_bound" else "M"


def _fmt_crossover(cross: int | None, max_batch: int = 512) -> str:
    return f"B={cross}" if cross is not None else f">{max_batch}"


def run_benchmark(toy_trials: int = 4000) -> str:
    """Return markdown report comparing spec-decode families + CPU toy check.

    All roofline numbers are labeled as analytical simulations, not physical
    hardware measurements.
    """
    torch.set_num_threads(1)
    lines: list[str] = []
    lines.append("## Speculative Decoding Family Comparison")
    lines.append("")
    lines.append(
        "> **Disclaimer:** Every throughput, latency, crossover, and cost number below is an "
        "**analytical simulation, not hardware measurement**, derived from approximate published "
        "hardware/model specs in `hw_sim.py` (`COMPUTE_EFFICIENCY=0.60`, `MEMORY_EFFICIENCY=0.80`) "
        "and illustrative acceptance-rate assumptions. Only the final table reports an executed "
        "CPU toy Monte Carlo verification check."
    )
    lines.append("")

    # Table 1: Method architecture & illustrative assumption matrix.
    lines.append("### 1. Modeled Family Presets & Expected `tau` (`llama3_70b`, `vocab=128256`)")
    lines.append("")
    lines.append(
        "| Method | Family | Draft Passes | Layers | Depth | Verify Draft Toks | "
        "Draft Params (B) | Gen `alpha` / `p_hit` | Gen `tau` | Grd `tau` | Citation |"
    )
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | --- |")
    l3 = MODEL_PRESETS["llama3_70b"]
    for key in DEFAULT_METHOD_ORDER:
        cg = get_method_config(key, "general")
        cd = get_method_config(key, "grounded")
        dp = estimate_draft_params_b(l3, cg)
        alpha_str = (
            "-"
            if key == "none"
            else f"{cg.alpha_base:.2f} (x{cg.alpha_decay:.2f}/pos), p={cg.match_prob:.2f}"
        )
        lines.append(
            f"| `{key}` | {cg.family} | {cg.serial_draft_passes} | {cg.draft_layers} | "
            f"{cg.draft_depth} | {cg.draft_tokens_verified} | {dp:.2f} | {alpha_str} | "
            f"{compute_expected_tau(cg):.2f} | {compute_expected_tau(cd):.2f} | {cg.citation} |"
        )
    lines.append("")

    # Table 2 & 3: Main batch sweep on H200 and GB200 (`llama3_70b`, FP8, seq_len=2048, general).
    for hw_key, hw_title in (
        ("h200", "H200 SXM"),
        ("gb200_nvl72_gpu", "GB200/B200 (1 GPU)"),
    ):
        ridge = estimate_roofline(
            "llama3_70b", hw_key, precision="fp8", batch_size=1, seq_len=2048, disagg_pd=True
        ).ridge_point
        lines.append(
            f"### Batch Sweep — `llama3_70b` FP8, `seq_len=2048`, `general` on {hw_title} "
            f"(analytical simulation; ridge={ridge:.1f} FLOPs/byte)"
        )
        lines.append("")
        lines.append(
            "| B | AR (ms) | `ngram` | `medusa` | `eagle3` | `dflash` | Optimal | Best `$/tok` vs AR |"
        )
        lines.append("| ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |")
        for b in DEFAULT_BATCH_SIZES:
            row = {
                m: simulate_spec_method(
                    m, "llama3_70b", hw_key, precision="fp8", batch_size=b, seq_len=2048,
                    workload="general", disagg_pd=True,
                )
                for m in DEFAULT_METHOD_ORDER
            }
            opt = optimal_spec_method(
                b, "llama3_70b", hw_key, precision="fp8", seq_len=2048,
                workload="general", disagg_pd=True,
            )
            best_cost = row[opt].cost_multiplier_vs_ar

            def _cell(r: SpecSimResult) -> str:
                return f"{r.speedup_vs_ar:.2f}x ({_fmt_regime(r.verify_regime)})"

            lines.append(
                f"| {b} | {row['none'].ar_baseline_ms:.2f} | {_cell(row['ngram'])} | "
                f"{_cell(row['medusa'])} | {_cell(row['eagle3'])} | {_cell(row['dflash'])} | "
                f"`{opt}` | {best_cost:.2f}x |"
            )
        lines.append("")

    # Table 4: Grounded workload on H200 FP8 (`seq_len=2048`).
    lines.append(
        "### Grounded Workload Sweep — `llama3_70b` FP8, `seq_len=2048`, `grounded` on H200 SXM "
        "(analytical simulation)"
    )
    lines.append("")
    lines.append(
        "| B | AR (ms) | `ngram` | `medusa` | `eagle3` | `dflash` | Optimal | Best `$/tok` vs AR |"
    )
    lines.append("| ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |")
    for b in DEFAULT_BATCH_SIZES:
        row = {
            m: simulate_spec_method(
                m, "llama3_70b", "h200", precision="fp8", batch_size=b, seq_len=2048,
                workload="grounded", disagg_pd=True,
            )
            for m in DEFAULT_METHOD_ORDER
        }
        opt = optimal_spec_method(
            b, "llama3_70b", "h200", precision="fp8", seq_len=2048,
            workload="grounded", disagg_pd=True,
        )
        lines.append(
            f"| {b} | {row['none'].ar_baseline_ms:.2f} | "
            f"{row['ngram'].speedup_vs_ar:.2f}x ({_fmt_regime(row['ngram'].verify_regime)}) | "
            f"{row['medusa'].speedup_vs_ar:.2f}x ({_fmt_regime(row['medusa'].verify_regime)}) | "
            f"{row['eagle3'].speedup_vs_ar:.2f}x ({_fmt_regime(row['eagle3'].verify_regime)}) | "
            f"{row['dflash'].speedup_vs_ar:.2f}x ({_fmt_regime(row['dflash'].verify_regime)}) | "
            f"`{opt}` | {row[opt].cost_multiplier_vs_ar:.2f}x |"
        )
    lines.append("")

    # Table 5: Crossover summary across H200 FP8, GB200 FP8, GB200 FP4.
    lines.append(
        "### Crossover Batch Size `B*` (first `B` where `speedup < 1.0x`, `llama3_70b`, "
        "`seq_len=2048`, `general`; analytical simulation)"
    )
    lines.append("")
    lines.append(
        "| Hardware / Prec | Method | `B=1` Speedup | `B=1` `$/tok` | `B=1` FLOPs/tok | "
        "`B=64` Speedup | `B=64` `$/tok` | Crossover `B*` |"
    )
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for hw_key, prec, label in (
        ("h200", "fp8", "H200 FP8"),
        ("gb200_nvl72_gpu", "fp8", "GB200 FP8"),
        ("gb200_nvl72_gpu", "fp4", "GB200 FP4"),
    ):
        for method in ("ngram", "medusa", "eagle3", "dflash"):
            r1 = simulate_spec_method(
                method, "llama3_70b", hw_key, precision=prec, batch_size=1, seq_len=2048,
                workload="general", disagg_pd=True,
            )
            r64 = simulate_spec_method(
                method, "llama3_70b", hw_key, precision=prec, batch_size=64, seq_len=2048,
                workload="general", disagg_pd=True,
            )
            cross = find_crossover_batch_size(
                method, "llama3_70b", hw_key, precision=prec, seq_len=2048,
                workload="general", disagg_pd=True, max_batch=512,
            )
            lines.append(
                f"| {label} | `{method}` | {r1.speedup_vs_ar:.2f}x | {r1.cost_multiplier_vs_ar:.2f}x | "
                f"{r1.flops_per_token_ratio:.2f}x | {r64.speedup_vs_ar:.2f}x | "
                f"{r64.cost_multiplier_vs_ar:.2f}x | {_fmt_crossover(cross)} |"
            )
    lines.append("")

    # Table 6: Sensitivity check — ragged vs padded ngram & EAGLE-3 tree budget.
    lines.append(
        "### Sensitivity — Padded vs Ragged `ngram` & Compact `eagle3` Tree "
        "(H200 FP8, `llama3_70b`, `seq_len=2048`, `general`; analytical simulation)"
    )
    lines.append("")
    lines.append("| Variant | `B=1` | `B=16` | `B=32` | `B=64` | `B=128` | Crossover `B*` |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    ng_pad = replace(get_method_config("ngram", "general"), ragged_verify=False)
    eg_compact = replace(
        get_method_config("eagle3", "general"),
        label="EAGLE-3 (compact-8)",
        draft_depth=4,
        draft_tokens_verified=8,
        serial_draft_passes=4,
        draft_beam_tokens=2,
        alpha_base=0.80,
        alpha_decay=0.95,
    )
    df_blk8 = replace(
        get_method_config("dflash", "general"),
        label="DFlash (blk-8)",
        draft_depth=8,
        draft_tokens_verified=8,
        draft_beam_tokens=8,
    )
    for name, base_key, ov in (
        ("`ngram` (ragged avg V=1.60)", "ngram", None),
        ("`ngram` (padded V=6.00)", "ngram", ng_pad),
        ("`eagle3` (static tree-48)", "eagle3", None),
        ("`eagle3` (compact tree-8)", "eagle3", eg_compact),
        ("`dflash` (block-16)", "dflash", None),
        ("`dflash` (block-8)", "dflash", df_blk8),
    ):
        vals = [
            f"{simulate_spec_method(base_key, 'llama3_70b', 'h200', 'fp8', b, 2048, 'general', config_override=ov).speedup_vs_ar:.2f}x"
            for b in (1, 16, 32, 64, 128)
        ]
        cross = find_crossover_batch_size(
            base_key, "llama3_70b", "h200", "fp8", 2048, "general",
            max_batch=512, config_override=ov,
        )
        lines.append(
            f"| {name} | " + " | ".join(vals) + f" | {_fmt_crossover(cross)} |"
        )
    lines.append("")

    # Table 7: Actual CPU toy verification check.
    toy = run_toy_verification_check(n_trials=toy_trials, seed=2026)
    lines.append(
        f"### CPU Toy Verification Check (executed locally, `n_trials={int(toy['n_trials'])}`, "
        f"`elapsed={toy['elapsed_s']:.2f}s`)"
    )
    lines.append("")
    lines.append("| Check | Formula / Target | Empirical | Error / TV |")
    lines.append("| --- | ---: | ---: | ---: |")
    lines.append(
        f"| Chain `exact_speculative_verify` slot-0 marginal | `p[0]` | MC hist | TV={toy['chain_tv_slot0']:.4f} |"
    )
    lines.append(
        f"| Chain expected `tau` (`K=4`, non-uniform `alpha`) | {toy['chain_tau_formula']:.4f} | "
        f"{toy['chain_tau_empirical']:.4f} | |err|={toy['chain_tau_abs_err']:.4f} |"
    )
    lines.append(
        f"| Uniform `expected_accepted_length(4, 0.8)` identity | {(1.0 - 0.8**5)/(1.0 - 0.8):.4f} | "
        f"{expected_accepted_length(4, 0.8):.4f} | |err|={toy['uniform_tau_err']:.2e} |"
    )
    lines.append(
        f"| Tree-node `exact_tree_verify_step` marginal (`b=3`) | `p_node` | MC hist | TV={toy['tree_tv']:.4f} |"
    )
    lines.append(
        f"| Tree-node accept prob (`b=3` vs single `b=1`={toy['tree_single_branch_accept']:.4f}) | "
        f"{toy['tree_accept_formula']:.4f} | {toy['tree_accept_empirical']:.4f} | "
        f"|err|={toy['tree_accept_abs_err']:.4f} |"
    )
    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    print(run_benchmark())
