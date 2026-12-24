"""Cost-aware adaptive speculative decoding switcher (Wave-2 composite module).

Composes Wave-1 and core modules without duplicating their primitives:
- ``spec_compare``: ``SpecMethodConfig``, ``SpecSimResult``, ``simulate_spec_method``,
  ``get_method_config``, ``exact_tree_verify_step``, ``optimal_spec_method``,
  ``find_crossover_batch_size``.
- ``dflash_online``: ``DomainRegime``, ``CostModel``, ``expected_accepted_length_vec``,
  ``regime_acceptance_vector``, ``optimal_block_size``, ``make_default_regimes``,
  ``exponential_position_profile``, ``_build_verify_result``.
- ``cost_model``: ``COST_HARDWARE_PRESETS``, ``HARDWARE_COST_META``, ``TokenCostResult``,
  ``estimate_token_cost``.
- ``dflash_spec``: ``SpecVerifyResult``, ``exact_speculative_verify``,
  ``expected_accepted_length``.
- ``hw_sim``: ``MODEL_PRESETS``, ``HardwareSpec``, ``ModelSpec``, ``Precision``,
  ``estimate_roofline``.

DISCLAIMER:
    Every latency, throughput, crossover, SLO, and $/1M-token metric produced by
    this module is an **analytical simulation, not hardware measurement**.
    Per-position acceptance vectors, domain transitions, and MoE active-expert
    union routing parameters are illustrative modeling assumptions, not measured
    checkpoint telemetry. Only ``verify_multiswitch_lossless`` executes live
    PyTorch rejection sampling on synthetic CPU distributions (``V=16``).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import math
import platform
import time
from typing import Sequence

import torch

from inference_frontier.cost_model import (
    COST_HARDWARE_PRESETS,
    DEFAULT_INPUT_OUTPUT_RATIO,
    HARDWARE_COST_META,
    TokenCostResult,
    estimate_token_cost,
)
from inference_frontier.dflash_online import (
    CostModel as OnlineCycleCostModel,
    DomainRegime,
    _build_verify_result,
    expected_accepted_length_vec,
    exponential_position_profile,
    make_default_regimes,
    optimal_block_size,
    regime_acceptance_vector,
)
from inference_frontier.dflash_spec import (
    SpecVerifyResult,
    exact_speculative_verify,
    expected_accepted_length,
)
from inference_frontier.hw_sim import (
    KV_BYTES_PER_ELEM,
    MODEL_PRESETS,
    HardwareSpec,
    ModelSpec,
    Precision,
    estimate_roofline,
)
from inference_frontier.spec_compare import (
    DEFAULT_METHOD_ORDER,
    DEFAULT_VOCAB_SIZE,
    SpecMethodConfig,
    SpecSimResult,
    WorkloadKey,
    exact_tree_verify_step,
    find_crossover_batch_size,
    get_method_config,
    optimal_spec_method,
    simulate_spec_method,
)

SIMULATION_TAG = "analytical_adaptive_spec_router"
ALL_METHODS: tuple[str, ...] = DEFAULT_METHOD_ORDER

# Discrete CUDA-graph-friendly candidate buckets (avoids recompilation on arbitrary L).
DEFAULT_DFLASH_BUCKETS: tuple[int, ...] = (2, 4, 8, 16)
DEFAULT_EAGLE3_BUCKETS: tuple[int, ...] = (4, 6)
DEFAULT_MEDUSA_BUCKETS: tuple[int, ...] = (4,)
DEFAULT_NGRAM_DEPTH: int = 5

DEFAULT_SLO_MS_DENSE: float = 35.0
DEFAULT_SLO_MS_MOE_OFFLOAD: float = 500.0
DEFAULT_UTILIZATION: float = 1.0
DEFAULT_HIGH_BATCH_THRESHOLD: int = 64

# All policies evaluated in comparative sweeps.
STATIC_POLICIES: tuple[str, ...] = (
    "static_none",
    "static_ngram",
    "static_medusa",
    "static_eagle3",
    "static_dflash",
)
ABLATION_POLICIES: tuple[str, ...] = (
    "ablation_acceptance_only",
    "ablation_zero_hysteresis",
    "ablation_fixed_depth",
)


@dataclass(frozen=True)
class SpecArm:
    """Discrete (method, draft_depth) arm available to the router."""

    method: str
    draft_depth: int
    draft_tokens_verified: int
    serial_draft_passes: int
    draft_beam_tokens: int
    label: str

    @property
    def key(self) -> str:
        return self.method if self.draft_depth == 0 else f"{self.method}_{self.draft_depth}"


@dataclass(frozen=True)
class MoEUnionConfig:
    """Illustrative active-expert union penalty for sparse MoE verification.

    Verifying ``avg_v > 1`` tokens per stream on a sparse MoE activates a union
    of routed experts beyond the 1-token AR step (Pitfall #4 in
    ``docs/research/inference_innovations.md``). At ``avg_v == 1`` or on dense
    models, the multiplier is identically ``1.0``.
    """

    enabled: bool = False
    n_experts: int = 256
    top_k: int | None = None
    shared_frac: float = 0.20
    rho_batch: float = 0.30
    rho_seq: float = 0.30

    def __post_init__(self) -> None:
        if self.n_experts < 1:
            raise ValueError(f"n_experts must be >= 1, got {self.n_experts}")
        if self.top_k is not None and not (1 <= self.top_k <= self.n_experts):
            raise ValueError(f"top_k must be in [1, {self.n_experts}], got {self.top_k}")
        if not (0.0 <= self.shared_frac <= 1.0):
            raise ValueError(f"shared_frac must be in [0, 1], got {self.shared_frac}")
        if not (0.0 <= self.rho_batch <= 1.0):
            raise ValueError(f"rho_batch must be in [0, 1], got {self.rho_batch}")
        if not (0.0 <= self.rho_seq <= 1.0):
            raise ValueError(f"rho_seq must be in [0, 1], got {self.rho_seq}")


@dataclass(frozen=True)
class RouterConfig:
    """Configuration for the cost-aware adaptive speculative decoding switcher."""

    hysteresis_delta: float = 0.03
    min_dwell_cycles: int = 12
    ewma_alpha: float = 0.14
    probe_interval: int = 32
    tpot_slo_ms: float | None = DEFAULT_SLO_MS_DENSE
    tpot_p99_factor: float = 1.0
    utilization: float = DEFAULT_UTILIZATION
    cloud_usd_per_hr: float | None = None
    allow_depth_trim: bool = True
    acceptance_only: bool = False
    enforce_ar_floor: bool = True
    allow_ngram: bool = True
    high_batch_threshold: int = DEFAULT_HIGH_BATCH_THRESHOLD
    moe_union: MoEUnionConfig = field(default_factory=MoEUnionConfig)

    def __post_init__(self) -> None:
        if not (0.0 <= self.hysteresis_delta < 1.0):
            raise ValueError(f"hysteresis_delta must be in [0, 1), got {self.hysteresis_delta}")
        if self.min_dwell_cycles < 0:
            raise ValueError(f"min_dwell_cycles must be >= 0, got {self.min_dwell_cycles}")
        if not (0.0 < self.ewma_alpha <= 1.0):
            raise ValueError(f"ewma_alpha must be in (0, 1], got {self.ewma_alpha}")
        if self.probe_interval < 0:
            raise ValueError(f"probe_interval must be >= 0, got {self.probe_interval}")
        if self.tpot_slo_ms is not None and self.tpot_slo_ms <= 0.0:
            raise ValueError(f"tpot_slo_ms must be > 0 or None, got {self.tpot_slo_ms}")
        if self.tpot_p99_factor < 1.0:
            raise ValueError(f"tpot_p99_factor must be >= 1.0, got {self.tpot_p99_factor}")
        if not (0.0 < self.utilization <= 1.0):
            raise ValueError(f"utilization must be in (0, 1], got {self.utilization}")


@dataclass(frozen=True)
class WorkloadSegment:
    """One deterministic segment of a batch-ramp / domain-drift stream."""

    regime: DomainRegime
    batch_size: int
    num_cycles: int
    ngram_match_prob: float
    ngram_alpha_base: float = 0.85
    ngram_alpha_decay: float = 0.96
    label: str = ""

    def __post_init__(self) -> None:
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size}")
        if self.num_cycles < 1:
            raise ValueError(f"num_cycles must be >= 1, got {self.num_cycles}")
        if not (0.0 <= self.ngram_match_prob <= 1.0):
            raise ValueError(f"ngram_match_prob must be in [0, 1], got {self.ngram_match_prob}")


@dataclass(frozen=True)
class ArmEvalResult:
    """Analytical evaluation of one ``SpecArm`` at a fixed 4-coordinate point."""

    arm: SpecArm
    model: str
    hardware: str
    precision: str
    batch_size: int
    seq_len: int
    expected_tau: float
    avg_verify_tokens: float
    draft_ms: float
    verify_ms: float
    cycle_ms: float
    ar_baseline_ms: float
    tpot_ms: float
    tpot_p99_est_ms: float
    speedup_vs_ar: float
    effective_tok_s: float
    per_stream_tok_s: float
    output_usd_per_1m: float
    blended_usd_per_1m: float
    energy_j_per_output_token: float
    verify_ai: float
    ridge_point: float
    verify_regime: str
    moe_union_mult: float
    slo_compliant: bool
    requires_offload: bool
    cloud_usd_per_hr: float
    utilization: float
    input_output_ratio: float
    simulation_tag: str = SIMULATION_TAG


@dataclass(frozen=True)
class RouterSimResult:
    """Aggregate metrics over a multi-cycle adaptive switching simulation."""

    policy: str
    workload: str
    model: str
    hardware: str
    precision: str
    seq_len: int
    total_cycles: int
    total_tokens_emitted: float
    total_time_s: float
    total_cost_usd: float
    usd_per_1m_tokens: float
    effective_tok_s: float
    tpot_mean_ms: float
    tpot_p99_ms: float
    slo_compliance_pct: float
    high_batch_min_speedup: float | None
    high_batch_slowdown_cycles: int
    oracle_cost_ratio: float
    oracle_regret_pct: float
    switches: int
    switches_per_1k_cycles: float
    method_share: dict[str, float]
    arm_share: dict[str, float]
    tpot_slo_ms: float | None
    cloud_usd_per_hr: float
    simulation_tag: str = SIMULATION_TAG


@dataclass(frozen=True)
class MultiSwitchTVResult:
    """Result of live CPU Monte Carlo lossless rejection check with mid-stream switches."""

    n_trials: int
    vocab_size: int
    num_switches: int
    method_counts: dict[str, int]
    total_variation: float
    expected_noise_tv: float
    max_single_method_tv: float
    per_method_tv: dict[str, float]
    elapsed_s: float
    seed: int


@dataclass(frozen=True)
class _RooflineCacheEntry:
    ar_baseline_ms: float
    ar_output_usd_per_1m: float
    ar_blended_usd_per_1m: float
    ar_energy_j_per_output_token: float
    draft_ms: float
    verify_ms: float
    avg_verify_tokens: float
    verify_ai: float
    ridge_point: float
    verify_regime: str
    moe_union_mult: float
    requires_offload: bool
    cloud_usd_per_hr: float


def _resolve_model(model: ModelSpec | str) -> ModelSpec:
    if isinstance(model, ModelSpec):
        return model
    if model in MODEL_PRESETS:
        return MODEL_PRESETS[model]
    raise KeyError(f"Unknown model preset {model!r}. Available: {sorted(MODEL_PRESETS)}")


def _resolve_hw(hw: HardwareSpec | str) -> HardwareSpec:
    if isinstance(hw, HardwareSpec):
        return hw
    if hw in COST_HARDWARE_PRESETS:
        return COST_HARDWARE_PRESETS[hw]
    raise KeyError(f"Unknown hardware preset {hw!r}. Available: {sorted(COST_HARDWARE_PRESETS)}")


def _default_mla_ratio(model: ModelSpec, mla_ratio: float | None) -> float:
    return model.default_mla_ratio if mla_ratio is None else mla_ratio


def build_default_arms(
    allow_depth_trim: bool = True,
    allow_ngram: bool = True,
    methods: Sequence[str] = ALL_METHODS,
    ngram_depth: int = DEFAULT_NGRAM_DEPTH,
) -> tuple[SpecArm, ...]:
    """Build discrete CUDA-graph-friendly ``(method, draft_depth)`` candidate arms."""
    arms: list[SpecArm] = []
    if "none" in methods:
        arms.append(SpecArm("none", 0, 0, 0, 0, "Baseline AR"))
    if allow_ngram and "ngram" in methods:
        arms.append(
            SpecArm("ngram", ngram_depth, ngram_depth, 0, 0, f"Prompt Lookup (K={ngram_depth})")
        )
    if "medusa" in methods:
        # Lossless rejection-sampled Medusa-RS (NOT relaxed typical acceptance).
        if allow_depth_trim:
            arms.append(SpecArm("medusa", 2, 6, 1, 1, "Medusa-RS (2H compact)"))
        arms.append(SpecArm("medusa", 4, 24, 1, 1, "Medusa-RS (4H tree)"))
    if "eagle3" in methods:
        if allow_depth_trim:
            arms.append(SpecArm("eagle3", 4, 8, 4, 2, "EAGLE-3 (compact-8)"))
        arms.append(SpecArm("eagle3", 6, 48, 6, 8, "EAGLE-3 (tree-48)"))
    if "dflash" in methods:
        buckets = DEFAULT_DFLASH_BUCKETS if allow_depth_trim else (16,)
        for blk in buckets:
            arms.append(SpecArm("dflash", blk, blk, 1, blk, f"DFlash (blk-{blk})"))
    if not arms:
        raise ValueError("Candidate arm pool cannot be empty")
    return tuple(arms)


def resolve_arm_config(
    arm: SpecArm,
    workload: WorkloadKey = "general",
    alpha_base: float | None = None,
    alpha_decay: float | None = None,
    match_prob: float | None = None,
) -> SpecMethodConfig:
    """Instantiate a ``spec_compare.SpecMethodConfig`` for ``arm`` via ``replace``."""
    base = get_method_config(arm.method, workload)
    updates: dict[str, object] = {
        "label": arm.label,
        "draft_depth": arm.draft_depth,
        "draft_tokens_verified": arm.draft_tokens_verified,
        "serial_draft_passes": arm.serial_draft_passes,
        "draft_beam_tokens": arm.draft_beam_tokens,
    }
    if arm.method == "medusa" and arm.draft_depth < base.draft_depth:
        updates["draft_head_count"] = max(1, arm.draft_depth)
    if alpha_base is not None:
        updates["alpha_base"] = alpha_base
    if alpha_decay is not None:
        updates["alpha_decay"] = alpha_decay
    if match_prob is not None:
        updates["match_prob"] = match_prob
    return replace(base, **updates)


def moe_expert_union_multiplier(
    model: ModelSpec,
    batch_size: int,
    avg_verify_tokens: float,
    cfg: MoEUnionConfig,
) -> float:
    """Compute routed+shared active-weight read multiplier from MoE expert union.

    Uses correlation-adjusted coupon-collector occupancy relative to 1-token AR:
    ``f(n) = 1 - (1 - k/E)^n``. Clamped to ``[1.0, total_params_b / active_params_b]``.
    """
    if not cfg.enabled or not model.is_moe or avg_verify_tokens <= 1.0:
        return 1.0
    if model.total_params_b <= model.active_params_b:
        return 1.0

    ratio = model.active_params_b / model.total_params_b
    top_k = cfg.top_k if cfg.top_k is not None else max(1, round(cfg.n_experts * ratio))
    f_exp = min(1.0, max(1e-6, top_k / cfg.n_experts))

    n_ar = 1.0 + (1.0 - cfg.rho_batch) * max(0, batch_size - 1)
    n_ver = n_ar + (1.0 - cfg.rho_seq) * n_ar * (avg_verify_tokens - 1.0)
    occ_ar = 1.0 - (1.0 - f_exp) ** n_ar
    occ_ver = 1.0 - (1.0 - f_exp) ** n_ver
    routed_mult = occ_ver / max(occ_ar, 1e-12)

    mult = cfg.shared_frac + (1.0 - cfg.shared_frac) * routed_mult
    cap = model.total_params_b / model.active_params_b
    return min(cap, max(1.0, mult))


def _clamp_prob(x: float) -> float:
    return min(0.99, max(0.02, float(x)))


def derive_family_acceptance(
    regime: DomainRegime,
    aligned_to: str | None = None,
    gamma: float = 4.0,
    ref_gamma: float = 4.0,
    logit_strength: float = 0.35,
    max_depth: int = 16,
    ngram_alpha_base: float = 0.85,
    ngram_alpha_decay: float = 0.96,
) -> dict[str, tuple[float, ...]]:
    """Derive per-position acceptance vectors for all speculative families.

    Reuses ``dflash_online.regime_acceptance_vector`` directly for ``dflash``,
    then applies illustrative structural offsets matching Idea 1
    (``eagle3``: ``alpha + 0.02`` serial AR conditioning; ``medusa``:
    ``alpha - 0.12`` with steeper decay for independent parallel heads).
    """
    base_dflash = list(
        regime_acceptance_vector(
            regime=regime,
            aligned_to=regime.name if aligned_to is None else aligned_to,
            gamma=gamma,
            ref_gamma=ref_gamma,
            logit_strength=logit_strength,
        )
    )
    while len(base_dflash) < max_depth:
        base_dflash.append(_clamp_prob(base_dflash[-1] * 0.96))
    dflash_vec = tuple(base_dflash[:max_depth])

    eagle_vec = tuple(_clamp_prob(a + 0.02) for a in dflash_vec)
    medusa_vec = tuple(_clamp_prob((a - 0.12) * (0.95 ** k)) for k, a in enumerate(dflash_vec))
    ngram_vec = tuple(
        _clamp_prob(ngram_alpha_base * (ngram_alpha_decay ** k)) for k in range(max_depth)
    )
    return {
        "none": (),
        "ngram": ngram_vec,
        "medusa": medusa_vec,
        "eagle3": eagle_vec,
        "dflash": dflash_vec,
    }


def _compute_arm_tau(method: str, depth: int, alpha_vec: Sequence[float], match_prob: float) -> float:
    """Expected emitted tokens per verify step reusing ``expected_accepted_length_vec``."""
    if method == "none" or depth <= 0 or not alpha_vec:
        return 1.0
    sub = alpha_vec[:depth]
    tau_hit = expected_accepted_length_vec(sub)
    if method == "ngram":
        return (1.0 - match_prob) * 1.0 + match_prob * tau_hit
    return tau_hit


def _compute_roofline_entry(
    arm: SpecArm,
    model: ModelSpec,
    hw: HardwareSpec,
    precision: Precision,
    batch_size: int,
    seq_len: int,
    mla_ratio: float,
    disagg_pd: bool,
    moe_union: MoEUnionConfig,
    utilization: float,
    cloud_usd_per_hr: float | None,
    input_output_ratio: float,
    workload: WorkloadKey,
    vocab_size: int,
) -> _RooflineCacheEntry:
    cfg = resolve_arm_config(arm, workload=workload)
    sim: SpecSimResult = simulate_spec_method(
        method=arm.method,
        model=model,
        hw=hw,
        precision=precision,
        batch_size=batch_size,
        seq_len=seq_len,
        workload=workload,
        mla_ratio=mla_ratio,
        disagg_pd=disagg_pd,
        vocab_size=vocab_size,
        config_override=cfg,
    )
    ar_cost: TokenCostResult = estimate_token_cost(
        hardware=hw,
        model=model,
        precision=precision,
        batch_size=batch_size,
        seq_len=seq_len,
        mla_ratio=mla_ratio,
        spec_speedup=1.0,
        utilization=utilization,
        cloud_usd_per_hr=cloud_usd_per_hr,
        input_output_ratio=input_output_ratio,
        disagg_pd=disagg_pd,
    )

    verify_ms = sim.verify_ms
    verify_ai = sim.verify_ai
    verify_regime = sim.verify_regime
    union_mult = 1.0

    if moe_union.enabled and model.is_moe and sim.avg_verify_tokens > 1.0:
        union_mult = moe_expert_union_multiplier(model, batch_size, sim.avg_verify_tokens, moe_union)
        rf = estimate_roofline(
            model=model,
            hw=hw,
            precision=precision,
            batch_size=batch_size,
            seq_len=seq_len,
            mla_ratio=mla_ratio,
            spec_speedup=1.0,
            disagg_pd=disagg_pd,
        )
        kv_elem_bytes = KV_BYTES_PER_ELEM[precision]
        kv_bytes_per_tok = (
            2.0 * model.n_layers * model.n_kv_heads * model.head_dim * kv_elem_bytes
        ) / mla_ratio
        avg_v = sim.avg_verify_tokens
        verify_lin_flops = 2.0 * (model.active_params_b * 1e9) * (batch_size * avg_v)
        verify_attn_flops = (
            2.0
            * model.n_layers
            * batch_size
            * avg_v
            * (seq_len + avg_v)
            * model.d_model
            * cfg.tree_mask_attn_factor
        )
        verify_flops = verify_lin_flops + verify_attn_flops
        verify_bytes = (
            rf.active_weights_gb * union_mult * 1e9
            + rf.kv_cache_gb * 1e9
            + batch_size * avg_v * kv_bytes_per_tok
        )
        verify_ai = verify_flops / verify_bytes
        verify_regime = "compute_bound" if verify_ai >= rf.ridge_point else "memory_bound"
        decode_contention = 1.0 if disagg_pd else min(2.5, 1.0 + 0.03 * max(0, batch_size - 1))
        verify_s = max(
            verify_flops / (rf.effective_tflops * 1e12),
            verify_bytes / (rf.effective_bw_gbs * 1e9),
        )
        verify_ms = verify_s * decode_contention * 1000.0

    return _RooflineCacheEntry(
        ar_baseline_ms=sim.ar_baseline_ms,
        ar_output_usd_per_1m=ar_cost.output_usd_per_1m,
        ar_blended_usd_per_1m=ar_cost.blended_usd_per_1m,
        ar_energy_j_per_output_token=ar_cost.energy_j_per_output_token,
        draft_ms=sim.draft_ms,
        verify_ms=verify_ms,
        avg_verify_tokens=sim.avg_verify_tokens,
        verify_ai=verify_ai,
        ridge_point=sim.ridge_point,
        verify_regime=verify_regime,
        moe_union_mult=union_mult,
        requires_offload=sim.requires_offload,
        cloud_usd_per_hr=ar_cost.cloud_usd_per_hr,
    )


def evaluate_arm(
    arm: SpecArm,
    model: ModelSpec | str = "llama3_70b",
    hw: HardwareSpec | str = "h200",
    precision: Precision = "fp8",
    batch_size: int = 1,
    seq_len: int = 2048,
    alpha_vec: Sequence[float] = (),
    match_prob: float = 1.0,
    workload: WorkloadKey = "general",
    mla_ratio: float | None = None,
    disagg_pd: bool = True,
    router_cfg: RouterConfig | None = None,
    vocab_size: int = DEFAULT_VOCAB_SIZE,
    input_output_ratio: float = DEFAULT_INPUT_OUTPUT_RATIO,
) -> ArmEvalResult:
    """Evaluate one speculative arm using ``spec_compare``, ``dflash_online``, and ``cost_model``."""
    m = _resolve_model(model)
    h = _resolve_hw(hw)
    rc = RouterConfig() if router_cfg is None else router_cfg
    mla = _default_mla_ratio(m, mla_ratio)

    entry = _compute_roofline_entry(
        arm=arm,
        model=m,
        hw=h,
        precision=precision,
        batch_size=batch_size,
        seq_len=seq_len,
        mla_ratio=mla,
        disagg_pd=disagg_pd,
        moe_union=rc.moe_union,
        utilization=rc.utilization,
        cloud_usd_per_hr=rc.cloud_usd_per_hr,
        input_output_ratio=input_output_ratio,
        workload=workload,
        vocab_size=vocab_size,
    )
    tau = _compute_arm_tau(arm.method, arm.draft_depth, alpha_vec, match_prob)
    cycle_ms = entry.ar_baseline_ms if arm.method == "none" else entry.draft_ms + entry.verify_ms
    tpot_ms = cycle_ms / tau
    tpot_p99_est_ms = tpot_ms * rc.tpot_p99_factor
    speedup = entry.ar_baseline_ms / tpot_ms

    # Delegate final $/1M and J/tok accounting directly to cost_model.estimate_token_cost.
    cost_res = estimate_token_cost(
        hardware=h,
        model=m,
        precision=precision,
        batch_size=batch_size,
        seq_len=seq_len,
        mla_ratio=mla,
        spec_speedup=speedup,
        utilization=rc.utilization,
        cloud_usd_per_hr=rc.cloud_usd_per_hr,
        input_output_ratio=input_output_ratio,
        disagg_pd=disagg_pd,
    )
    slo_ok = True if rc.tpot_slo_ms is None else (tpot_p99_est_ms <= rc.tpot_slo_ms)

    return ArmEvalResult(
        arm=arm,
        model=m.key,
        hardware=h.key,
        precision=precision,
        batch_size=batch_size,
        seq_len=seq_len,
        expected_tau=tau,
        avg_verify_tokens=entry.avg_verify_tokens,
        draft_ms=entry.draft_ms,
        verify_ms=entry.verify_ms,
        cycle_ms=cycle_ms,
        ar_baseline_ms=entry.ar_baseline_ms,
        tpot_ms=tpot_ms,
        tpot_p99_est_ms=tpot_p99_est_ms,
        speedup_vs_ar=speedup,
        effective_tok_s=cost_res.decode_tok_s,
        per_stream_tok_s=1000.0 / tpot_ms,
        output_usd_per_1m=cost_res.output_usd_per_1m,
        blended_usd_per_1m=cost_res.blended_usd_per_1m,
        energy_j_per_output_token=cost_res.energy_j_per_output_token,
        verify_ai=entry.verify_ai,
        ridge_point=entry.ridge_point,
        verify_regime=entry.verify_regime,
        moe_union_mult=entry.moe_union_mult,
        slo_compliant=slo_ok,
        requires_offload=entry.requires_offload,
        cloud_usd_per_hr=cost_res.cloud_usd_per_hr,
        utilization=rc.utilization,
        input_output_ratio=input_output_ratio,
    )


def build_diurnal_batch_schedule(
    num_cycles: int = 10_000,
    peak_a: int = 128,
    valley: int = 4,
    peak_b: int = 64,
) -> list[int]:
    """Build deterministic diurnal ramp ``1 -> peak_a -> valley -> peak_b -> 1``."""
    if num_cycles < 4:
        raise ValueError(f"num_cycles must be >= 4, got {num_cycles}")
    waypoints = (1, peak_a, valley, peak_b, 1)
    n_legs = len(waypoints) - 1
    out: list[int] = []
    for i in range(num_cycles):
        pos = (i / (num_cycles - 1)) * n_legs
        leg = min(n_legs - 1, int(pos))
        frac = pos - leg
        b_val = round(waypoints[leg] + frac * (waypoints[leg + 1] - waypoints[leg]))
        out.append(max(1, int(b_val)))
    return out


def _build_regimes_with_grounded(max_block_size: int = 16) -> dict[str, tuple[DomainRegime, float]]:
    """Reuse ``dflash_online.make_default_regimes`` plus a copy/RAG ``grounded_rag`` regime."""
    regimes = {r.name: r for r in make_default_regimes(max_block_size=max_block_size)}
    grounded_alpha = exponential_position_profile(max_block_size, alpha_0=0.90, pos_decay=26.0)
    grounded = DomainRegime(
        name="grounded_rag",
        aligned_alpha=grounded_alpha,
        unaligned_scale=0.88,
        unaligned_extra_decay=0.03,
        token_budget=1600,
    )
    return {
        "code": (regimes["code"], 0.12),
        "grounded_rag": (grounded, 0.72),
        "prose": (regimes["prose"], 0.10),
        "json": (regimes["json"], 0.18),
        "math": (regimes["math"], 0.08),
        "noisy_chat": (regimes["noisy_chat"], 0.05),
    }


def _compress_schedule_to_segments(
    batches: Sequence[int],
    regime_cycle: Sequence[tuple[DomainRegime, float, str]],
) -> list[WorkloadSegment]:
    segments: list[WorkloadSegment] = []
    total = len(batches)
    n_reg = len(regime_cycle)
    for idx, b in enumerate(batches):
        reg_idx = min(n_reg - 1, (idx * n_reg) // total)
        regime, p_hit, label = regime_cycle[reg_idx]
        if (
            segments
            and segments[-1].batch_size == b
            and segments[-1].regime.name == regime.name
            and segments[-1].ngram_match_prob == p_hit
        ):
            prev = segments[-1]
            segments[-1] = replace(prev, num_cycles=prev.num_cycles + 1)
        else:
            segments.append(
                WorkloadSegment(
                    regime=regime,
                    batch_size=b,
                    num_cycles=1,
                    ngram_match_prob=p_hit,
                    label=label,
                )
            )
    return segments


def build_diurnal_only_stream(
    num_cycles: int = 10_000,
    regime_name: str = "code",
    max_block_size: int = 16,
    ngram_match_prob: float | None = None,
) -> list[WorkloadSegment]:
    """Build a 10,000-cycle diurnal batch ramp ``1 -> 128 -> 4 -> 64 -> 1`` on one regime."""
    catalog = _build_regimes_with_grounded(max_block_size=max_block_size)
    if regime_name not in catalog:
        raise ValueError(f"Unknown regime {regime_name!r}; expected {sorted(catalog)}")
    regime, default_hit = catalog[regime_name]
    p_hit = default_hit if ngram_match_prob is None else ngram_match_prob
    batches = build_diurnal_batch_schedule(num_cycles=num_cycles)
    return _compress_schedule_to_segments(batches, [(regime, p_hit, regime_name)])


def build_mixed_drift_stream(
    num_cycles: int = 10_000,
    max_block_size: int = 16,
) -> list[WorkloadSegment]:
    """Build a 10,000-cycle stream combining diurnal batch ramps with domain acceptance drift."""
    cat = _build_regimes_with_grounded(max_block_size=max_block_size)
    order = (
        "code",
        "grounded_rag",
        "math",
        "noisy_chat",
        "code",
        "grounded_rag",
        "prose",
        "json",
        "noisy_chat",
        "grounded_rag",
    )
    regime_cycle = [(cat[name][0], cat[name][1], name) for name in order]
    batches = build_diurnal_batch_schedule(num_cycles=num_cycles)
    return _compress_schedule_to_segments(batches, regime_cycle)


class AdaptiveSpecRouter:
    """Causal online cost-aware switcher across ``none/ngram/medusa/eagle3/dflash``.

    Observes only past right-censored per-position verification outcomes from the
    executed learned drafter (plus zero-GPU CPU prompt n-gram lookup hits) and
    selects the lowest predicted ``$/1M`` arm obeying ``TPOT p99 <= T_SLO`` and
    optional hysteresis ``delta`` + minimum dwell cycles.
    """

    def __init__(
        self,
        arms: Sequence[SpecArm],
        config: RouterConfig,
        prior_alpha_vec: Sequence[float] | None = None,
        prior_ngram_hit: float = 0.12,
    ) -> None:
        self.arms = tuple(arms)
        self.config = config
        self.max_depth = max(1, max((a.draft_depth for a in self.arms), default=16))
        self.prior_ref: list[float] = (
            list(exponential_position_profile(self.max_depth, 0.85, 22.0))
            if prior_alpha_vec is None
            else [float(x) for x in prior_alpha_vec[: self.max_depth]]
        )
        if not self.prior_ref:
            self.prior_ref = list(exponential_position_profile(self.max_depth, 0.85, 22.0))
        while len(self.prior_ref) < self.max_depth:
            self.prior_ref.append(_clamp_prob(self.prior_ref[-1] * 0.96))

        # Causal EWMA state (never peeks at ground-truth regime labels).
        self.ewma_dflash: list[float] = list(self.prior_ref)
        self.alpha_scale_hat: float = 1.0
        self.ewma_ngram_hit: float = float(prior_ngram_hit)
        self.ewma_ngram_vec: list[float] = list(
            exponential_position_profile(self.max_depth, 0.85, 24.0)
        )
        self.current_arm: SpecArm = self.arms[0]
        self.dwell_cycles: int = 0
        self.step_count: int = 0
        self.switches: int = 0
        self.cycles_since_learned_obs: int = 0
        self.reprobe_warmup_remaining: int = 0
        self._last_was_probe: bool = False
        self._has_learned_arm: bool = any(a.method not in ("none", "ngram") for a in self.arms)

    def _estimated_family_vectors(
        self,
        dflash_override: Sequence[float] | None = None,
    ) -> dict[str, tuple[float, ...]]:
        src = self.ewma_dflash if dflash_override is None else dflash_override
        df = tuple(_clamp_prob(a) for a in src)
        eg = tuple(_clamp_prob(a + 0.02) for a in df)
        med = tuple(_clamp_prob((a - 0.12) * (0.95 ** k)) for k, a in enumerate(df))
        ng = tuple(_clamp_prob(a) for a in self.ewma_ngram_vec)
        return {
            "none": (),
            "ngram": ng,
            "medusa": med,
            "eagle3": eg,
            "dflash": df,
        }

    def _score_arm_fast(
        self,
        arm: SpecArm,
        entry: _RooflineCacheEntry,
        family_vecs: dict[str, tuple[float, ...]],
    ) -> tuple[float, float, float, bool]:
        """Return ``(usd_per_1m, tpot_p99_est_ms, speedup_vs_ar, slo_ok)``."""
        tau = _compute_arm_tau(
            arm.method, arm.draft_depth, family_vecs[arm.method], self.ewma_ngram_hit
        )
        cycle_ms = entry.ar_baseline_ms if arm.method == "none" else entry.draft_ms + entry.verify_ms
        tpot_ms = cycle_ms / tau
        tpot_p99_est = tpot_ms * self.config.tpot_p99_factor
        speedup = entry.ar_baseline_ms / tpot_ms
        usd_per_1m = entry.ar_output_usd_per_1m / speedup
        slo_ok = True if self.config.tpot_slo_ms is None else (tpot_p99_est <= self.config.tpot_slo_ms)
        return usd_per_1m, tpot_p99_est, speedup, slo_ok

    def _maybe_select_exploration_probe(
        self,
        batch_entries: dict[str, _RooflineCacheEntry],
        cur_usd: float,
    ) -> SpecArm | None:
        """Return a safe learned-drafter probe arm when stale under ``none``/``ngram``."""
        if (
            not self._has_learned_arm
            or self.config.acceptance_only
            or self.config.probe_interval <= 0
            or self.current_arm.method not in ("none", "ngram")
            or self.cycles_since_learned_obs < self.config.probe_interval
        ):
            return None

        prior_vecs = self._estimated_family_vectors(dflash_override=self.prior_ref)
        probe_candidates: list[tuple[SpecArm, float]] = []
        for arm in self.arms:
            if arm.method in ("none", "ngram"):
                continue
            entry = batch_entries[arm.key]
            # Avoid blind speculative probes once verification is compute-bound (protects high-B AR floor).
            if entry.verify_regime == "compute_bound":
                continue
            usd, _, speedup, slo_ok = self._score_arm_fast(arm, entry, prior_vecs)
            if slo_ok and speedup >= 1.0 - 1e-12 and usd < cur_usd * (1.0 - self.config.hysteresis_delta):
                probe_candidates.append((arm, usd))
        if not probe_candidates:
            return None
        probe_candidates.sort(key=lambda x: x[1])
        return probe_candidates[0][0]

    def select_arm_from_cache(
        self,
        batch_entries: dict[str, _RooflineCacheEntry],
        low_batch_entries: dict[str, _RooflineCacheEntry] | None = None,
    ) -> SpecArm:
        """Select next ``SpecArm`` using only causal EWMA estimates and roofline table."""
        vecs = self._estimated_family_vectors()
        eval_entries = low_batch_entries if (self.config.acceptance_only and low_batch_entries) else batch_entries

        # Determine best candidate (under SLO + optional AR floor when not acceptance_only).
        scored: dict[str, tuple[SpecArm, float, float, float, bool]] = {}
        for arm in self.arms:
            entry = eval_entries[arm.key]
            usd, tpot_p99, speedup, slo_ok = self._score_arm_fast(arm, entry, vecs)
            scored[arm.key] = (arm, usd, tpot_p99, speedup, slo_ok)

        candidates = list(scored.values())
        if not self.config.acceptance_only:
            if self.config.enforce_ar_floor:
                floor_ok = [c for c in candidates if c[3] >= 1.0 - 1e-12]
                if floor_ok:
                    candidates = floor_ok
            feasible = [c for c in candidates if c[4]]
            if feasible:
                candidates = feasible
                candidates.sort(key=lambda c: c[1])  # Lowest $/1M among SLO-feasible
            else:
                # No arm meets SLO: minimize TPOT to reduce violation magnitude.
                candidates.sort(key=lambda c: c[2])
        else:
            # Acceptance-only ablation ignores batch-size crossover and SLO gating.
            candidates.sort(key=lambda c: c[1])

        best_arm, best_usd, best_tpot_p99, best_speedup, best_slo = candidates[0]

        if self.step_count == 0:
            self.current_arm = best_arm
            self.dwell_cycles = 1
            return best_arm

        cur = scored.get(self.current_arm.key)
        if cur is not None:
            probe_arm = self._maybe_select_exploration_probe(batch_entries, cur[1])
            if probe_arm is not None:
                self.current_arm = probe_arm
                self.dwell_cycles = 1
                self.cycles_since_learned_obs = 0
                self._last_was_probe = True
                self.switches += 1
                return self.current_arm

        if cur is None or best_arm.key == self.current_arm.key:
            self.dwell_cycles += 1
            return self.current_arm

        _, cur_usd, cur_tpot_p99, cur_speedup, cur_slo = cur

        # Immediate safety override if current arm breaches SLO or AR floor.
        safety_override = False
        if not self.config.acceptance_only:
            if not cur_slo and (best_slo or best_tpot_p99 < cur_tpot_p99):
                safety_override = True
            if self.config.enforce_ar_floor and cur_speedup < 1.0 - 1e-12 and best_speedup >= 1.0 - 1e-12:
                safety_override = True

        can_switch = safety_override or (
            self.dwell_cycles >= self.config.min_dwell_cycles
            and best_usd < cur_usd * (1.0 - self.config.hysteresis_delta)
        )
        if can_switch:
            self.current_arm = best_arm
            self.dwell_cycles = 1
            self.switches += 1
        else:
            self.dwell_cycles += 1
        return self.current_arm

    def observe(
        self,
        arm: SpecArm,
        verify_result: SpecVerifyResult | None,
        observed_ngram_hit: float,
    ) -> None:
        """Update right-censored causal EWMA state after one verification cycle."""
        self.step_count += 1
        base_rate = self.config.ewma_alpha
        self.ewma_ngram_hit = (1.0 - base_rate) * self.ewma_ngram_hit + base_rate * observed_ngram_hit

        if verify_result is None or arm.method in ("none", "ngram"):
            self.cycles_since_learned_obs += 1
            return

        was_stale = self._last_was_probe or (
            self.config.probe_interval > 0 and self.cycles_since_learned_obs >= self.config.probe_interval
        )
        self.cycles_since_learned_obs = 0
        self._last_was_probe = False
        if was_stale:
            rate = min(0.65, max(base_rate, 0.50))
            self.reprobe_warmup_remaining = 4
        elif self.reprobe_warmup_remaining > 0:
            rate = min(0.55, max(base_rate, 0.40))
            self.reprobe_warmup_remaining -= 1
        else:
            rate = base_rate

        block_size = arm.draft_depth
        if block_size <= 0:
            return
        if verify_result.accepted_all:
            observed_end = block_size - 1
        else:
            assert verify_result.reject_index is not None
            observed_end = min(verify_result.reject_index, block_size - 1)

        # Compute uncensored ratio vs reference to update unobserved tail slots causally
        # so block trimming does not blind the router to domain recovery.
        obs_sum = 0.0
        ref_sum = 0.0
        offset = 0.02 if arm.method == "eagle3" else 0.0
        for k in range(observed_end + 1):
            y_k = 1.0 if (verify_result.accepted_all or k < observed_end) else 0.0
            if arm.method == "medusa":
                mapped_y = _clamp_prob(y_k / max(0.25, 0.95 ** k) + 0.12)
            else:
                mapped_y = _clamp_prob(y_k - offset)
            self.ewma_dflash[k] = (1.0 - rate) * self.ewma_dflash[k] + rate * mapped_y
            obs_sum += mapped_y
            ref_sum += self.prior_ref[k]

        if ref_sum > 0.0:
            step_scale = min(1.15, max(0.20, obs_sum / ref_sum))
            self.alpha_scale_hat = (1.0 - rate) * self.alpha_scale_hat + rate * step_scale
            tail_rate = rate if was_stale else 0.5 * rate
            for k in range(observed_end + 1, self.max_depth):
                implied = _clamp_prob(self.prior_ref[k] * self.alpha_scale_hat)
                self.ewma_dflash[k] = (1.0 - tail_rate) * self.ewma_dflash[k] + tail_rate * implied

    def select_block_for_dflash(self, cost_model: OnlineCycleCostModel) -> int:
        """Helper reusing ``dflash_online.optimal_block_size`` on current EWMA state."""
        return optimal_block_size(
            self.ewma_dflash,
            cost_model=cost_model,
            min_block_size=1,
            max_block_size=self.max_depth,
        )


def _compute_percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil(q * len(ordered)) - 1))
    return ordered[idx]


def simulate_router_stream(
    segments: Sequence[WorkloadSegment],
    policy: str,
    model: ModelSpec | str = "llama3_70b",
    hw: HardwareSpec | str = "h200",
    precision: Precision = "fp8",
    seq_len: int = 2048,
    router_cfg: RouterConfig | None = None,
    mla_ratio: float | None = None,
    disagg_pd: bool = True,
    seed: int = 2026,
    workload_name: str = "mixed",
    oracle_usd_per_1m: float | None = None,
    input_output_ratio: float = DEFAULT_INPUT_OUTPUT_RATIO,
) -> RouterSimResult:
    """Simulate a routing policy over a deterministic stream of ``WorkloadSegment``s.

    The online ``adaptive`` policy and its ablations observe causal stochastic
    Bernoulli verification draws (right-censored) via ``dflash_online._build_verify_result``.
    Token/cost accounting uses exact expected per-cycle ``tau`` so comparisons
    across policies stay variance-free and directly match ``cost_model.estimate_token_cost``.
    """
    if not segments:
        raise ValueError("segments must be non-empty")
    m = _resolve_model(model)
    h = _resolve_hw(hw)
    base_cfg = RouterConfig() if router_cfg is None else router_cfg
    mla = _default_mla_ratio(m, mla_ratio)

    if policy == "ablation_acceptance_only":
        cfg = replace(base_cfg, acceptance_only=True, enforce_ar_floor=False)
    elif policy == "ablation_zero_hysteresis":
        cfg = replace(base_cfg, hysteresis_delta=0.0, min_dwell_cycles=0)
    elif policy == "ablation_fixed_depth":
        cfg = replace(base_cfg, allow_depth_trim=False)
    else:
        cfg = base_cfg

    if policy == "static_none":
        arms = build_default_arms(allow_depth_trim=False, allow_ngram=False, methods=("none",))
    elif policy == "static_ngram":
        arms = build_default_arms(allow_depth_trim=False, allow_ngram=True, methods=("ngram",))
    elif policy == "static_medusa":
        arms = build_default_arms(allow_depth_trim=False, allow_ngram=False, methods=("medusa",))
    elif policy == "static_eagle3":
        arms = build_default_arms(allow_depth_trim=False, allow_ngram=False, methods=("eagle3",))
    elif policy == "static_dflash":
        arms = build_default_arms(allow_depth_trim=False, allow_ngram=False, methods=("dflash",))
    elif policy in (
        "adaptive",
        "oracle",
        "ablation_acceptance_only",
        "ablation_zero_hysteresis",
        "ablation_fixed_depth",
    ):
        arms = build_default_arms(
            allow_depth_trim=cfg.allow_depth_trim,
            allow_ngram=cfg.allow_ngram,
            methods=ALL_METHODS,
        )
    else:
        raise ValueError(f"Unknown routing policy {policy!r}")

    arm_by_key = {a.key: a for a in arms}
    max_depth = max((a.draft_depth for a in arms), default=16)
    max_depth = max(max_depth, 16)

    # Precompute roofline table per unique batch size in the stream (exact Wave-1 reuse).
    unique_batches = sorted({seg.batch_size for seg in segments})
    if cfg.acceptance_only and 1 not in unique_batches:
        unique_batches_with_1 = [1] + unique_batches
    else:
        unique_batches_with_1 = unique_batches

    roofline_cache: dict[int, dict[str, _RooflineCacheEntry]] = {}
    for b in unique_batches_with_1:
        roofline_cache[b] = {
            arm.key: _compute_roofline_entry(
                arm=arm,
                model=m,
                hw=h,
                precision=precision,
                batch_size=b,
                seq_len=seq_len,
                mla_ratio=mla,
                disagg_pd=disagg_pd,
                moe_union=cfg.moe_union,
                utilization=cfg.utilization,
                cloud_usd_per_hr=cfg.cloud_usd_per_hr,
                input_output_ratio=input_output_ratio,
                workload="general",
                vocab_size=DEFAULT_VOCAB_SIZE,
            )
            for arm in arms
        }

    # Precompute true family acceptance vectors per distinct segment regime signature.
    vec_cache: dict[tuple[str, float, float], dict[str, tuple[float, ...]]] = {}
    for seg in segments:
        sig = (seg.regime.name, seg.ngram_alpha_base, seg.ngram_alpha_decay)
        if sig not in vec_cache:
            vec_cache[sig] = derive_family_acceptance(
                regime=seg.regime,
                aligned_to=seg.regime.name,
                max_depth=max_depth,
                ngram_alpha_base=seg.ngram_alpha_base,
                ngram_alpha_decay=seg.ngram_alpha_decay,
            )

    init_sig = (segments[0].regime.name, segments[0].ngram_alpha_base, segments[0].ngram_alpha_decay)
    router = AdaptiveSpecRouter(
        arms=arms,
        config=cfg,
        prior_alpha_vec=vec_cache[init_sig]["dflash"],
        prior_ngram_hit=segments[0].ngram_match_prob,
    )
    gen = torch.Generator().manual_seed(seed)
    rand_buf: list[float] = []
    rand_idx = 0
    buf_len = 8192

    def _draw_uniforms(k: int) -> list[float]:
        nonlocal rand_buf, rand_idx
        if rand_idx + k > len(rand_buf):
            rand_buf = torch.rand(buf_len, generator=gen, dtype=torch.float64).tolist()
            rand_idx = 0
        vals = rand_buf[rand_idx : rand_idx + k]
        rand_idx += k
        return vals

    total_cycles = 0
    total_tokens = 0.0
    total_time_s = 0.0
    total_cost_usd = 0.0
    slo_ok_cycles = 0
    tpot_samples: list[float] = []
    high_batch_min_sp: float | None = None
    high_batch_slowdowns = 0
    method_counts: dict[str, int] = {k: 0 for k in ALL_METHODS}
    arm_counts: dict[str, int] = {}
    prev_arm_key: str | None = None
    oracle_switches = 0
    cloud_usd_per_hr = roofline_cache[unique_batches[0]][arms[0].key].cloud_usd_per_hr

    is_static = policy.startswith("static_")
    is_oracle = policy == "oracle"

    for seg in segments:
        b = seg.batch_size
        b_entries = roofline_cache[b]
        low_entries = roofline_cache[1] if cfg.acceptance_only else None
        true_vecs = vec_cache[(seg.regime.name, seg.ngram_alpha_base, seg.ngram_alpha_decay)]
        p_hit = seg.ngram_match_prob

        # Precompute true per-arm metrics for this segment (used by oracle & true accounting).
        seg_true: dict[str, tuple[float, float, float, float, bool]] = {}
        for arm in arms:
            entry = b_entries[arm.key]
            tau_t = _compute_arm_tau(arm.method, arm.draft_depth, true_vecs[arm.method], p_hit)
            cyc_ms = entry.ar_baseline_ms if arm.method == "none" else entry.draft_ms + entry.verify_ms
            tpot_ms = cyc_ms / tau_t
            tpot_p99_est = tpot_ms * cfg.tpot_p99_factor
            sp = entry.ar_baseline_ms / tpot_ms
            slo_ok = True if cfg.tpot_slo_ms is None else (tpot_p99_est <= cfg.tpot_slo_ms)
            seg_true[arm.key] = (tau_t, cyc_ms, tpot_p99_est, sp, slo_ok)

        oracle_arm: SpecArm | None = None
        if is_oracle:
            feas = [
                (arm, seg_true[arm.key][2], b_entries[arm.key].ar_output_usd_per_1m / seg_true[arm.key][3])
                for arm in arms
                if seg_true[arm.key][4]
            ]
            if feas:
                feas.sort(key=lambda x: x[2])
                oracle_arm = feas[0][0]
            else:
                all_c = [(arm, seg_true[arm.key][2]) for arm in arms]
                all_c.sort(key=lambda x: x[1])
                oracle_arm = all_c[0][0]

        for _ in range(seg.num_cycles):
            if is_static:
                chosen = arms[0]
            elif is_oracle:
                assert oracle_arm is not None
                chosen = oracle_arm
                if prev_arm_key is not None and chosen.key != prev_arm_key:
                    oracle_switches += 1
            else:
                chosen = router.select_arm_from_cache(b_entries, low_batch_entries=low_entries)

            prev_arm_key = chosen.key
            tau_true, cyc_ms, tpot_p99_ms, sp_true, slo_ok = seg_true[chosen.key]

            # Exact token-weighted cost consistent with cost_model.estimate_token_cost.
            dt_s = cyc_ms / 1000.0
            tokens_step = b * tau_true
            cost_step_usd = (cloud_usd_per_hr / 3600.0) * dt_s / cfg.utilization

            total_cycles += 1
            total_tokens += tokens_step
            total_time_s += dt_s
            total_cost_usd += cost_step_usd
            if slo_ok:
                slo_ok_cycles += 1
            tpot_samples.append(tpot_p99_ms)
            method_counts[chosen.method] = method_counts.get(chosen.method, 0) + 1
            arm_counts[chosen.key] = arm_counts.get(chosen.key, 0) + 1

            if b >= cfg.high_batch_threshold:
                if high_batch_min_sp is None or sp_true < high_batch_min_sp:
                    high_batch_min_sp = sp_true
                if sp_true < 1.0 - 1e-12:
                    high_batch_slowdowns += 1

            # Feed causal noisy observation back to the adaptive router.
            if not is_static and not is_oracle:
                ng_draw = 1.0 if _draw_uniforms(1)[0] <= p_hit else 0.0
                if chosen.method in ("none", "ngram"):
                    router.observe(chosen, verify_result=None, observed_ngram_hit=ng_draw)
                else:
                    alpha_true = true_vecs[chosen.method][: chosen.draft_depth]
                    draws = _draw_uniforms(chosen.draft_depth)
                    vres = _build_verify_result(alpha_true, draws)
                    router.observe(chosen, verify_result=vres, observed_ngram_hit=ng_draw)

    usd_per_1m = (1e6 * total_cost_usd) / total_tokens
    effective_tok_s = (total_tokens / total_time_s) * cfg.utilization
    switches = oracle_switches if is_oracle else (0 if is_static else router.switches)
    oracle_cost_ref = usd_per_1m if is_oracle else (oracle_usd_per_1m or usd_per_1m)
    oracle_ratio = usd_per_1m / oracle_cost_ref
    oracle_regret = (oracle_ratio - 1.0) * 100.0

    # Ensure deterministic key order for arm_share.
    method_share = {k: method_counts.get(k, 0) / total_cycles for k in ALL_METHODS}
    arm_share = {k: v / total_cycles for k, v in sorted(arm_counts.items())}

    return RouterSimResult(
        policy=policy,
        workload=workload_name,
        model=m.key,
        hardware=h.key,
        precision=precision,
        seq_len=seq_len,
        total_cycles=total_cycles,
        total_tokens_emitted=total_tokens,
        total_time_s=total_time_s,
        total_cost_usd=total_cost_usd,
        usd_per_1m_tokens=usd_per_1m,
        effective_tok_s=effective_tok_s,
        tpot_mean_ms=sum(tpot_samples) / len(tpot_samples),
        tpot_p99_ms=_compute_percentile(tpot_samples, 0.99),
        slo_compliance_pct=100.0 * slo_ok_cycles / total_cycles,
        high_batch_min_speedup=high_batch_min_sp,
        high_batch_slowdown_cycles=high_batch_slowdowns,
        oracle_cost_ratio=oracle_ratio,
        oracle_regret_pct=oracle_regret,
        switches=switches,
        switches_per_1k_cycles=1000.0 * switches / total_cycles,
        method_share=method_share,
        arm_share=arm_share,
        tpot_slo_ms=cfg.tpot_slo_ms,
        cloud_usd_per_hr=cloud_usd_per_hr,
    )


def verify_multiswitch_lossless(
    n_trials: int = 20_000,
    vocab_size: int = 16,
    switch_interval: int = 500,
    seed: int = 2026,
) -> MultiSwitchTVResult:
    """Verify exact target-marginal preservation across mid-stream method switches.

    Cycles across ``none`` (direct AR), ``ngram`` (chain), ``medusa`` (lossless
    Medusa-RS multi-branch tree node via ``spec_compare.exact_tree_verify_step``),
    ``eagle3`` (chain), and ``dflash`` (chain via ``dflash_spec.exact_speculative_verify``)
    every ``switch_interval`` trials against a shared ``V=vocab_size`` target.
    """
    torch.set_num_threads(1)
    if n_trials < 1 or vocab_size < 2 or switch_interval < 1:
        raise ValueError("Invalid trial/vocab/switch_interval parameters")

    t0 = time.perf_counter()
    gen = torch.Generator().manual_seed(seed)
    idx = torch.arange(vocab_size, dtype=torch.float64)
    p0 = torch.softmax(-0.52 * idx, dim=0)

    # Distinct mismatched drafters per family sharing the exact same target marginal p0.
    q_ng = torch.softmax(-0.32 * idx, dim=0)
    q_eg = torch.softmax(-0.46 * idx - 0.18 * torch.cos(idx), dim=0)
    q_df = torch.softmax(-0.40 * idx + 0.28 * torch.sin(idx), dim=0)
    q_med = torch.stack(
        [
            torch.softmax(-0.62 * idx, dim=0),
            torch.softmax(-0.48 * (idx - 1.0).abs(), dim=0),
            torch.softmax(-0.48 * (idx - 2.0).abs(), dim=0),
        ]
    )

    p_chain4 = p0.unsqueeze(0).repeat(5, 1)
    p_chain3 = p0.unsqueeze(0).repeat(4, 1)
    q_df_m = q_df.unsqueeze(0).repeat(4, 1)
    q_eg_m = q_eg.unsqueeze(0).repeat(4, 1)
    q_ng_m = q_ng.unsqueeze(0).repeat(3, 1)

    order = ALL_METHODS
    pooled_counts = torch.zeros(vocab_size, dtype=torch.float64)
    per_counts = {m: torch.zeros(vocab_size, dtype=torch.float64) for m in order}
    method_counts = {m: 0 for m in order}
    prev_m: str | None = None
    num_switches = 0

    for i in range(n_trials):
        m = order[(i // switch_interval) % len(order)]
        if prev_m is not None and m != prev_m:
            num_switches += 1
        prev_m = m

        if m == "none":
            tok = int(torch.multinomial(p0, num_samples=1, generator=gen).item())
        elif m == "medusa":
            tok, _, _ = exact_tree_verify_step(p0, q_med, generator=gen)
        elif m == "ngram":
            draft = torch.multinomial(q_ng_m, num_samples=1, generator=gen).squeeze(-1)
            tok = int(exact_speculative_verify(p_chain3, q_ng_m, draft, generator=gen).tokens[0].item())
        elif m == "eagle3":
            draft = torch.multinomial(q_eg_m, num_samples=1, generator=gen).squeeze(-1)
            tok = int(exact_speculative_verify(p_chain4, q_eg_m, draft, generator=gen).tokens[0].item())
        else:
            draft = torch.multinomial(q_df_m, num_samples=1, generator=gen).squeeze(-1)
            tok = int(exact_speculative_verify(p_chain4, q_df_m, draft, generator=gen).tokens[0].item())

        pooled_counts[tok] += 1.0
        per_counts[m][tok] += 1.0
        method_counts[m] += 1

    pooled_tv = 0.5 * float((pooled_counts / n_trials - p0).abs().sum().item())
    per_tv = {
        m: 0.5 * float((per_counts[m] / method_counts[m] - p0).abs().sum().item())
        for m in order
        if method_counts[m] > 0
    }
    expected_noise_tv = 0.5 * sum(
        math.sqrt((2.0 / math.pi) * float(pi * (1.0 - pi)) / n_trials) for pi in p0
    )
    elapsed_s = time.perf_counter() - t0
    return MultiSwitchTVResult(
        n_trials=n_trials,
        vocab_size=vocab_size,
        num_switches=num_switches,
        method_counts=method_counts,
        total_variation=pooled_tv,
        expected_noise_tv=expected_noise_tv,
        max_single_method_tv=max(per_tv.values()),
        per_method_tv=per_tv,
        elapsed_s=elapsed_s,
        seed=seed,
    )


def _fmt_speedup(val: float | None) -> str:
    return "-" if val is None else f"{val:.2f}x"


def _fmt_share(share: dict[str, float]) -> str:
    parts = [f"{k}:{v * 100:.1f}%" for k, v in share.items() if v >= 0.005]
    return ", ".join(parts) if parts else "-"


def run_benchmark(num_cycles: int = 10_000, tv_trials: int = 20_000) -> str:
    """Run the adaptive speculative router benchmark and return markdown tables.

    All headings use ``### `` (no ``## `` headings). All throughput, latency,
    and cost figures are labeled as **analytical simulation, not hardware measurement**.
    """
    torch.set_num_threads(1)

    dense_cfg = RouterConfig(tpot_slo_ms=DEFAULT_SLO_MS_DENSE, utilization=DEFAULT_UTILIZATION)
    moe_no_union_cfg = RouterConfig(
        tpot_slo_ms=DEFAULT_SLO_MS_MOE_OFFLOAD,
        utilization=DEFAULT_UTILIZATION,
        moe_union=MoEUnionConfig(enabled=False),
    )
    moe_union_cfg = RouterConfig(
        tpot_slo_ms=DEFAULT_SLO_MS_MOE_OFFLOAD,
        utilization=DEFAULT_UTILIZATION,
        moe_union=MoEUnionConfig(enabled=True, n_experts=256, top_k=6, shared_frac=0.20, rho_batch=0.30, rho_seq=0.30),
    )

    h200_meta = HARDWARE_COST_META["h200"]
    gb200_meta = HARDWARE_COST_META["gb200_nvl72_gpu"]

    diurnal_dense = build_diurnal_only_stream(num_cycles=num_cycles, regime_name="code")
    mixed_dense = build_mixed_drift_stream(num_cycles=num_cycles)
    mixed_moe = build_mixed_drift_stream(num_cycles=num_cycles)

    def _run_suite(
        segs: Sequence[WorkloadSegment],
        model: str,
        hw: str,
        seq_len: int,
        rcfg: RouterConfig,
        policies: Sequence[str],
        wname: str,
    ) -> dict[str, RouterSimResult]:
        oracle_res = simulate_router_stream(
            segs, "oracle", model=model, hw=hw, precision="fp8", seq_len=seq_len,
            router_cfg=rcfg, workload_name=wname, seed=2026,
        )
        out: dict[str, RouterSimResult] = {"oracle": oracle_res}
        for pol in policies:
            if pol == "oracle":
                continue
            out[pol] = simulate_router_stream(
                segs, pol, model=model, hw=hw, precision="fp8", seq_len=seq_len,
                router_cfg=rcfg, workload_name=wname, seed=2026,
                oracle_usd_per_1m=oracle_res.usd_per_1m_tokens,
            )
        return out

    main_policies = (*STATIC_POLICIES, "adaptive", "oracle")
    ablation_list = ("adaptive", "ablation_acceptance_only", "ablation_zero_hysteresis", "ablation_fixed_depth", "oracle")

    res_diurnal_h200 = _run_suite(diurnal_dense, "llama3_70b", "h200", 2048, dense_cfg, main_policies, "diurnal_code")
    res_mixed_h200 = _run_suite(mixed_dense, "llama3_70b", "h200", 2048, dense_cfg, main_policies, "mixed_drift")
    res_mixed_gb200 = _run_suite(mixed_dense, "llama3_70b", "gb200_nvl72_gpu", 2048, dense_cfg, ("static_none", "static_dflash", "adaptive", "oracle"), "mixed_drift_gb200")
    res_abl = _run_suite(mixed_dense, "llama3_70b", "h200", 2048, dense_cfg, ablation_list, "mixed_ablations")
    res_moe_no = _run_suite(mixed_moe, "deepseek_v4_1_flash_763b_a16b", "h200", 4096, moe_no_union_cfg, ("static_none", "static_ngram", "static_dflash", "adaptive", "oracle"), "moe_no_union")
    res_moe_yes = _run_suite(mixed_moe, "deepseek_v4_1_flash_763b_a16b", "h200", 4096, moe_union_cfg, ("static_none", "static_ngram", "static_eagle3", "static_dflash", "adaptive", "oracle"), "moe_with_union")

    # Sanity reference cross-checks against Wave-1 primitives.
    cross_dflash_h200 = find_crossover_batch_size("dflash", "llama3_70b", "h200", "fp8", 2048, "general", disagg_pd=True)
    opt_b1_wave1 = optimal_spec_method(1, "llama3_70b", "h200", "fp8", 2048, "general", disagg_pd=True)
    tau_ref = expected_accepted_length(8, 0.78)

    # Low-B cycle check table matching Idea 1 analytical sanity (dflash_spec formula).
    switch_interval = max(1, min(500, tv_trials // len(ALL_METHODS)))
    tv_res = verify_multiswitch_lossless(
        n_trials=tv_trials, vocab_size=16, switch_interval=switch_interval, seed=2026
    )

    def _result_rows(res_map: dict[str, RouterSimResult], keys: Sequence[str]) -> list[str]:
        rows: list[str] = []
        for k in keys:
            r = res_map[k]
            rows.append(
                f"| `{r.policy}` | ${r.usd_per_1m_tokens:.4f} | {r.oracle_cost_ratio:.3f}x | "
                f"{r.effective_tok_s:,.0f} | {r.tpot_p99_ms:.2f} | {r.slo_compliance_pct:.1f}% | "
                f"{_fmt_speedup(r.high_batch_min_speedup)} ({r.high_batch_slowdown_cycles}) | "
                f"{r.switches_per_1k_cycles:.2f} |"
            )
        return rows

    # Pass/fail evaluation strictly from computed metrics.
    best_static_mixed = min(res_mixed_h200[p].usd_per_1m_tokens for p in STATIC_POLICIES)
    adap_mixed = res_mixed_h200["adaptive"]
    zero_hyst = res_abl["ablation_zero_hysteresis"]
    pf_oracle = adap_mixed.oracle_cost_ratio <= 1.05 and adap_mixed.usd_per_1m_tokens < best_static_mixed
    pf_high_b = (adap_mixed.high_batch_slowdown_cycles == 0) and (res_diurnal_h200["adaptive"].high_batch_slowdown_cycles == 0)
    pf_slo = adap_mixed.slo_compliance_pct >= 99.0
    pf_tv = tv_res.total_variation <= 0.01
    switch_cut_pct = (
        100.0 * (1.0 - adap_mixed.switches / zero_hyst.switches)
        if zero_hyst.switches > 0
        else 0.0
    )
    hyst_cost_penalty_pct = 100.0 * (adap_mixed.usd_per_1m_tokens / zero_hyst.usd_per_1m_tokens - 1.0)
    pf_hyst = (switch_cut_pct >= 50.0) and (hyst_cost_penalty_pct <= 2.0)

    lines: list[str] = [
        "### Cost-Aware Adaptive Speculative Decoding Router",
        "",
        f"> **Disclaimer:** Every throughput, latency, crossover, SLO, and `$/1M` token figure below is an "
        f"**analytical simulation, not hardware measurement** (`{platform.machine()}`, `Python {platform.python_version()}`, "
        f"`PyTorch {torch.__version__}`, CPU-only, 1 thread). Only Section 5 executes live PyTorch rejection sampling. "
        f"Four-coordinate cost basis: `TPOT p99 <= {DEFAULT_SLO_MS_DENSE:.0f} ms` (dense `llama3_70b`) / "
        f"`{DEFAULT_SLO_MS_MOE_OFFLOAD:.0f} ms` (single-GPU offloaded `deepseek_v4_1_flash_763b_a16b`), "
        f"`seq_len=2048` / `4096` decode output pricing (`utilization=1.0`, `3:1` in:out noted in `cost_model.py`), "
        f"`H200=${h200_meta.cloud_usd_per_hr:.2f}/hr`, `GB200=${gb200_meta.cloud_usd_per_hr:.2f}/hr`, "
        f"`B(t): 1 -> 128 -> 4 -> 64 -> 1` across `{num_cycles:,}` cycles. "
        f"Wave-1 anchors: `opt(B=1)={opt_b1_wave1}`, `dflash B*={cross_dflash_h200}`, `tau(8,0.78)={tau_ref:.2f}`.",
        "",
        "### 1. Adaptive Router vs Static Baselines & Oracle — Dense `llama3_70b` FP8 (H200, `seq=2048`; analytical simulation)",
        "",
        "#### Diurnal Batch Ramp Only (`code` regime, `1 -> 128 -> 4 -> 64 -> 1`)",
        "",
        "| Policy | `$/1M` Out | vs Oracle | Eff tok/s | TPOT p99 (ms) | SLO % | Min `B>=64` Spd (slow cycles) | Switches / 1k |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        *_result_rows(res_diurnal_h200, main_policies),
        "",
        "#### Mixed Diurnal + Domain-Drift Stream (`code / grounded_rag / math / noisy_chat / prose / json`)",
        "",
        "| Policy | `$/1M` Out | vs Oracle | Eff tok/s | TPOT p99 (ms) | SLO % | Min `B>=64` Spd (slow cycles) | Switches / 1k |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        *_result_rows(res_mixed_h200, main_policies),
        "",
        "#### GB200/B200 FP8 Cross-Check (Mixed Diurnal + Drift, `seq=2048`; analytical simulation)",
        "",
        "| Policy | `$/1M` Out | vs Oracle | Eff tok/s | TPOT p99 (ms) | SLO % | Min `B>=64` Spd (slow cycles) | Switches / 1k |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        *_result_rows(res_mixed_gb200, ("static_none", "static_dflash", "adaptive", "oracle")),
        "",
        "### 2. Ablation Study — `llama3_70b` FP8 (H200, Mixed 10,000-Cycle Stream; analytical simulation)",
        "",
        "| Policy | `$/1M` Out | vs Oracle | Eff tok/s | TPOT p99 (ms) | SLO % | Min `B>=64` Spd (slow cycles) | Switches / 1k |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        *_result_rows(res_abl, ablation_list),
        "",
        "### 3. MoE Active-Expert Union Penalty — `deepseek_v4_1_flash_763b_a16b` FP8 (H200, `seq=4096`, `mla=8.0`; analytical simulation)",
        "",
        "*Note: Single-GPU H200 (`141 GB`) offloads `763B` FP8 via `hw_sim` harmonic RAM/NVMe tiering (`requires_offload=True`).*",
        "",
        "| Mode | Policy | `$/1M` Out | vs Oracle | Eff tok/s | TPOT p99 (ms) | SLO % | Min `B>=64` Spd (slow cycles) | Switches / 1k |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        *[
            f"| No union penalty | `{r.policy}` | ${r.usd_per_1m_tokens:.4f} | {r.oracle_cost_ratio:.3f}x | "
            f"{r.effective_tok_s:,.0f} | {r.tpot_p99_ms:.1f} | {r.slo_compliance_pct:.1f}% | "
            f"{_fmt_speedup(r.high_batch_min_speedup)} ({r.high_batch_slowdown_cycles}) | {r.switches_per_1k_cycles:.2f} |"
            for r in (res_moe_no[k] for k in ("static_none", "static_ngram", "static_dflash", "adaptive", "oracle"))
        ],
        *[
            f"| MoE union (`E=256,k=6`) | `{r.policy}` | ${r.usd_per_1m_tokens:.4f} | {r.oracle_cost_ratio:.3f}x | "
            f"{r.effective_tok_s:,.0f} | {r.tpot_p99_ms:.1f} | {r.slo_compliance_pct:.1f}% | "
            f"{_fmt_speedup(r.high_batch_min_speedup)} ({r.high_batch_slowdown_cycles}) | {r.switches_per_1k_cycles:.2f} |"
            for r in (res_moe_yes[k] for k in ("static_none", "static_ngram", "static_eagle3", "static_dflash", "adaptive", "oracle"))
        ],
        "",
        "### 4. Routing Method & Bucket Share (Mixed Diurnal + Drift; analytical simulation)",
        "",
        "| Workload | Policy | Method Share | Top Discrete Arms |",
        "| --- | --- | --- | --- |",
        f"| `llama3_70b` H200 | `adaptive` | {_fmt_share(adap_mixed.method_share)} | {_fmt_share(adap_mixed.arm_share)} |",
        f"| `llama3_70b` H200 | `oracle` | {_fmt_share(res_mixed_h200['oracle'].method_share)} | {_fmt_share(res_mixed_h200['oracle'].arm_share)} |",
        f"| `deepseek_v4.1` H200 (union) | `adaptive` | {_fmt_share(res_moe_yes['adaptive'].method_share)} | {_fmt_share(res_moe_yes['adaptive'].arm_share)} |",
        f"| `deepseek_v4.1` H200 (union) | `oracle` | {_fmt_share(res_moe_yes['oracle'].method_share)} | {_fmt_share(res_moe_yes['oracle'].arm_share)} |",
        "",
        f"### 5. Lossless Multi-Switch Rejection Sampling Check (executed locally on CPU, `V={tv_res.vocab_size}`, `n_trials={tv_res.n_trials:,}`, `{tv_res.num_switches}` switches, `{tv_res.elapsed_s:.2f}s`)",
        "",
        "| Scope | Trials | Empirical TV | Expected Sampling Noise `E[TV]` | Status (`<= 0.01` pooled) |",
        "| --- | ---: | ---: | ---: | --- |",
        f"| Pooled (5 methods, mid-stream switches) | {tv_res.n_trials:,} | {tv_res.total_variation:.4f} | {tv_res.expected_noise_tv:.4f} | {'PASS' if pf_tv else 'FAIL'} |",
        *[
            f"| `{m}` (subset) | {tv_res.method_counts[m]:,} | {tv_res.per_method_tv[m]:.4f} | - | subset check |"
            for m in ALL_METHODS
            if m in tv_res.per_method_tv
        ],
        "",
        "### 6. Pass/Fail Summary (Idea 1 Criteria — Mixed `llama3_70b` H200 FP8)",
        "",
        "| Criterion | Target | Observed | Status |",
        "| --- | --- | --- | --- |",
        f"| Oracle cost ratio & beats all statics | `<= 1.050x` & `< ${best_static_mixed:.4f}` | `{adap_mixed.oracle_cost_ratio:.3f}x` (`${adap_mixed.usd_per_1m_tokens:.4f}`) | {'PASS' if pf_oracle else 'FAIL'} |",
        f"| Dense high-`B` (`B >= 64`) regression vs AR | `0` slow cycles (`>= 1.00x`) | `{adap_mixed.high_batch_slowdown_cycles}` mixed / `{res_diurnal_h200['adaptive'].high_batch_slowdown_cycles}` diurnal (`min={_fmt_speedup(adap_mixed.high_batch_min_speedup)}`) | {'PASS' if pf_high_b else 'FAIL'} |",
        f"| `TPOT p99` SLO compliance (`<= {DEFAULT_SLO_MS_DENSE:.0f} ms`) | `>= 99.0%` | `{adap_mixed.slo_compliance_pct:.2f}%` | {'PASS' if pf_slo else 'FAIL'} |",
        f"| Lossless multi-switch TV (`V=16`, `20k`) | `<= 0.0100` | `{tv_res.total_variation:.4f}` | {'PASS' if pf_tv else 'FAIL'} |",
        f"| Hysteresis switch reduction vs `delta=0` | `>= 50%` cut & `<= 2%` cost penalty | `{switch_cut_pct:.1f}%` cut (`{zero_hyst.switches} -> {adap_mixed.switches}`), `{hyst_cost_penalty_pct:+.2f}%` cost | {'PASS' if pf_hyst else 'FAIL'} |",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    print(run_benchmark())
