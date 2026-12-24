"""Wave-2 composite module: Edge-to-Cloud Cost-Optimal Cascade & Split SD Router.

Implements Idea 10 from ``docs/research/inference_innovations.md`` by composing:
- ``edge_planner.py``: local device fit, TTFT/TPOT, and quantized edge speeds.
- ``cost_model.py``: cloud GPU $/1M tokens, utilization scaling, and hardware pricing.
- ``spec_compare.py``: target verify latency ``t_v``, AR baseline ``t_AR``, and
  batch saturation regimes.
- ``dflash_spec.py``: exact accepted length ``tau(K, alpha)`` and lossless
  rejection sampling (``exact_speculative_verify``).
- ``pd_scheduler.py``: ``Request`` workload dataclass.

Two unified modes are modeled:
- **Mode A (Path 0 / Path 1 — Confidence-Calibrated Edge SLM Cascade):**
  Hard local routing for ``privacy_local_only`` turns (strictly 0% cloud leakage),
  confidence-gated escalation with explicit duplicated-prefill + WAN egress cost
  accounting, cloud-spend Pareto curve, duplicate-prefill ablation, and
  miscalibrated-gate ablation (AUC < 0.70).
- **Mode B (Path 2 — Distributed Edge-Draft / Cloud-Verify Speculative Decoding):**
  Exact non-overlapped WAN RTT crossover ``RTT* = tau(K, alpha) * t_AR - (K * t_d + t_v)``
  (minus optional framing/jitter overhead), automatic Path 2 disable when
  ``RTT >= RTT*`` or ``RTT* <= 0``, multi-tenant capacity factor
  ``(1 + K * t_d / t_v)`` (citing ``arXiv:2606.25091`` Prop. 9 as noted in Idea 10),
  and CPU-executed lossless rejection sampling reusing ``exact_speculative_verify``.

DISCLAIMER:
    All latency, throughput, spend, quality, and capacity figures produced by this
    module are **analytical simulation, not hardware measurement**. Only the toy
    ``simulate_split_sd_verify`` Monte Carlo check executes tensor sampling on CPU.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
import time
from typing import Literal, Sequence

import numpy as np
import torch

from inference_frontier.cost_model import (
    HARDWARE_COST_META,
    TokenCostResult,
    estimate_token_cost,
)
from inference_frontier.dflash_spec import (
    _normalize_probs,
    exact_speculative_verify,
    expected_accepted_length,
)
from inference_frontier.edge_planner import (
    EdgePlanResult,
    plan_edge_deployment,
)
from inference_frontier.hw_sim import Precision
from inference_frontier.pd_scheduler import Request
from inference_frontier.spec_compare import (
    compute_expected_tau,
    get_method_config,
    simulate_spec_method,
)

SIMULATION_TAG = "analytical_edge_cloud_cascade_simulation"
DEFAULT_RTT_GRID_MS: tuple[float, ...] = (5.0, 20.0, 45.0, 80.0, 150.0)
DEFAULT_COST_RATIOS: tuple[float, ...] = (5.0, 10.0, 30.0, 100.0)
DEFAULT_BYTES_PER_TOKEN = 4.0
DEFAULT_EGRESS_USD_PER_GB = 0.09  # Illustrative cloud egress proxy (analytical).

Difficulty = Literal["easy", "medium", "hard"]
CalibrationMode = Literal["calibrated", "miscalibrated"]
RoutePath = Literal["path0_edge", "path1_cascade", "path2_dsd"]
PolicyName = Literal[
    "unified",
    "cascade_only",
    "always_local",
    "always_cloud",
    "always_cloud_compliant",
    "always_dsd",
    "naive_static_cascade",
]

_VALID_POLICIES: tuple[str, ...] = (
    "unified",
    "cascade_only",
    "always_local",
    "always_cloud",
    "always_cloud_compliant",
    "always_dsd",
    "naive_static_cascade",
)


@dataclass(frozen=True)
class CascadeTurn:
    """One synthetic multi-turn request wrapping ``pd_scheduler.Request``."""

    request: Request
    difficulty: Difficulty
    privacy_local_only: bool
    edge_confidence: float
    edge_quality: float
    cloud_quality: float
    turn_index: int = 0

    def __post_init__(self) -> None:
        for name, val in (
            ("edge_confidence", self.edge_confidence),
            ("edge_quality", self.edge_quality),
            ("cloud_quality", self.cloud_quality),
        ):
            if not (0.0 <= val <= 1.0):
                raise ValueError(f"{name} must be in [0, 1], got {val}")


@dataclass(frozen=True)
class EdgeCloudConfig:
    """Configuration for Mode A cascade and Mode B split speculative decoding."""

    edge_device: str = "m4_max_128gb"
    edge_model: str = "qwen2_5_1_5b"
    edge_quant: str = "q4_nvfp4"
    edge_utilization: float = 0.50
    edge_usd_per_hr: float | None = None
    cloud_hw: str = "h200"
    cloud_model: str = "llama3_70b"
    cloud_precision: Precision = "fp8"
    cloud_batch_size: int = 16
    cloud_utilization: float = 0.50
    cloud_prefix_hit_rate: float = 0.0
    cloud_disagg_pd: bool = True
    wan_rtt_ms: float = 20.0
    egress_usd_per_gb: float = DEFAULT_EGRESS_USD_PER_GB
    bytes_per_token: float = DEFAULT_BYTES_PER_TOKEN
    conf_threshold: float = 0.72
    edge_probe_tokens: int | None = None
    include_duplicate_prefill: bool = True
    enable_dsd: bool = True
    dsd_k: int = 4
    dsd_alpha: float = 0.80
    dsd_alpha_decay: float = 1.0
    dsd_t_d_override_ms: float | None = None
    dsd_t_ar_override_ms: float | None = None
    dsd_t_v_override_ms: float | None = None
    dsd_framing_jitter_ms: float = 0.0
    cloud_edge_cost_ratio: float | None = None
    enforce_privacy: bool = True
    quality_gap_tol: float = 0.05
    simulation_tag: str = SIMULATION_TAG


@dataclass(frozen=True)
class RttCrossoverResult:
    """Exact non-overlapped WAN RTT break-even analysis for edge-draft/cloud-verify."""

    t_d_ms: float
    t_ar_ms: float
    t_v_ms: float
    k: int
    alpha: float
    alpha_decay: float
    tau: float
    framing_jitter_ms: float
    rtt_star_ms: float
    colocated_ceiling_ms: float
    wan_rtt_ms: float
    dsd_cycle_ms: float
    dsd_tpot_ms: float
    speedup_vs_ar: float
    dsd_viable: bool
    multi_tenant_capacity_factor: float
    verify_regime: str
    verdict: str
    simulation_tag: str = SIMULATION_TAG


@dataclass(frozen=True)
class RouteDecision:
    """Per-turn routing, privacy, quality, cost, and latency outcome."""

    req_id: int
    path: RoutePath
    reason: str
    escalated: bool
    privacy_local_only: bool
    privacy_violated: bool
    quality: float
    cloud_quality: float
    edge_cost_usd: float
    cloud_prefill_cost_usd: float
    cloud_decode_cost_usd: float
    egress_cost_usd: float
    duplicate_prefill_cost_usd: float
    total_cost_usd: float
    ttft_ms: float
    tpot_ms: float
    total_latency_ms: float


@dataclass(frozen=True)
class CascadeSimResult:
    """Aggregate metrics for one edge-cloud routing policy (analytical simulation)."""

    policy: str
    num_requests: int
    num_private: int
    frac_path0_edge: float
    frac_path1_cascade: float
    frac_path2_dsd: float
    escalation_rate: float
    privacy_leakage_rate: float
    privacy_compliant: bool
    mean_quality: float
    mean_cloud_quality: float
    quality_drop_vs_cloud: float
    non_private_quality_drop: float
    edge_usd_per_1m: float
    cloud_prefill_usd_per_1m: float
    cloud_decode_usd_per_1m: float
    egress_usd_per_1m: float
    duplicate_prefill_usd_per_1m: float
    cloud_plus_egress_usd_per_1m: float
    total_usd_per_1m: float
    expected_cost_per_req_usd: float
    cloud_spend_savings_pct: float
    ttft_p50_ms: float
    ttft_p99_ms: float
    tpot_p50_ms: float
    tpot_p99_ms: float
    mean_total_latency_ms: float
    rtt_star_ms: float
    dsd_enabled_for_rtt: bool
    conf_threshold: float
    gate_auc: float
    total_tokens: int
    simulation_tag: str = SIMULATION_TAG


@dataclass(frozen=True)
class MultiTenantCapacityRow:
    """Multi-tenant server capacity row comparing draft offload across batch sizes."""

    batch_size: int
    t_ar_ms: float
    t_v_ms: float
    t_d_ms: float
    k: int
    tau: float
    verify_regime: str
    prop9_capacity_factor: float
    split_vs_colocated_factor: float
    split_vs_ar_tok_factor: float
    simulation_tag: str = SIMULATION_TAG


@dataclass(frozen=True)
class SplitSdVerifyResult:
    """Result of executed CPU toy lossless rejection sampling for split SD."""

    n_trials: int
    block_size: int
    vocab_size: int
    drafter_quality: str
    slot0_tv_distance: float
    tau_formula: float
    tau_empirical: float
    tau_abs_err: float
    bonus_rate_empirical: float
    mean_overlap_beta: float
    elapsed_s: float
    simulation_tag: str = "cpu_toy_exact_speculative_verify"


def _percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def compute_roc_auc(labels: Sequence[int], scores: Sequence[float]) -> float:
    """Exact ROC-AUC via average-rank Mann-Whitney U statistic (handles ties)."""
    if len(labels) != len(scores) or len(labels) == 0:
        raise ValueError("labels and scores must be non-empty and equal length")
    y = np.asarray(labels, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5

    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=np.float64)
    i = 0
    while i < len(s):
        j = i + 1
        while j < len(s) and s[order[j]] == s[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j

    pos_rank_sum = float(ranks[y == 1].sum())
    return (pos_rank_sum - 0.5 * n_pos * (n_pos + 1)) / (n_pos * n_neg)


def _compute_gate_auc(turns: Sequence[CascadeTurn], quality_gap_tol: float) -> float:
    labels = [1 if (t.cloud_quality - t.edge_quality) <= quality_gap_tol else 0 for t in turns]
    scores = [t.edge_confidence for t in turns]
    return compute_roc_auc(labels, scores)


def generate_cascade_workload(
    num_requests: int = 500,
    *,
    easy_frac: float = 0.50,
    medium_frac: float = 0.30,
    hard_frac: float = 0.20,
    privacy_frac: float = 0.10,
    num_sessions: int = 25,
    base_prompt_tokens: int = 512,
    turn_growth_tokens: int = 256,
    output_tokens: int = 128,
    calibration: CalibrationMode = "calibrated",
    quality_gap_tol: float = 0.05,
    seed: int = 2026,
) -> list[CascadeTurn]:
    """Generate synthetic multi-turn requests using ``pd_scheduler.Request``.

    Default mix matches Idea 10: 50% easy, 30% medium, 20% hard, 10%
    ``privacy_local_only``. When ``calibration="miscalibrated"``, the edge
    confidence gate exhibits high noise and overconfidence on hard turns so
    empirical ROC-AUC drops below ``0.70``.
    """
    if num_requests <= 0:
        raise ValueError(f"num_requests must be > 0, got {num_requests}")
    if abs((easy_frac + medium_frac + hard_frac) - 1.0) > 1e-6:
        raise ValueError("easy_frac + medium_frac + hard_frac must sum to 1.0")
    if not (0.0 <= privacy_frac <= 1.0):
        raise ValueError(f"privacy_frac must be in [0, 1], got {privacy_frac}")
    if num_sessions <= 0:
        raise ValueError(f"num_sessions must be > 0, got {num_sessions}")
    if calibration not in ("calibrated", "miscalibrated"):
        raise ValueError(f"Unknown calibration mode {calibration!r}")

    rng = np.random.default_rng(seed)

    # Exact stratified counts for difficulty and privacy tag reproducibility.
    n_easy = int(round(num_requests * easy_frac))
    n_medium = int(round(num_requests * medium_frac))
    n_hard = num_requests - n_easy - n_medium
    diffs: list[Difficulty] = ["easy"] * n_easy + ["medium"] * n_medium + ["hard"] * n_hard
    rng.shuffle(diffs)

    n_priv = int(round(num_requests * privacy_frac))
    priv_flags = [True] * n_priv + [False] * (num_requests - n_priv)
    rng.shuffle(priv_flags)

    session_turn_counts = [0] * num_sessions
    session_lengths = [base_prompt_tokens] * num_sessions
    arrival_ms = 0.0
    turns: list[CascadeTurn] = []

    for req_id in range(num_requests):
        if req_id > 0:
            arrival_ms += float(rng.exponential(50.0))
        sid = int(rng.integers(0, num_sessions))
        turn_idx = session_turn_counts[sid]
        session_turn_counts[sid] += 1
        prompt_len = session_lengths[sid] + turn_growth_tokens
        session_lengths[sid] = prompt_len
        out_len = max(16, int(output_tokens + rng.integers(-32, 33)))

        diff = diffs[req_id]
        if diff == "easy":
            cloud_q = float(np.clip(rng.normal(0.97, 0.02), 0.88, 1.0))
            edge_q = float(min(cloud_q, np.clip(rng.normal(0.96, 0.025), 0.82, 1.0)))
        elif diff == "medium":
            cloud_q = float(np.clip(rng.normal(0.95, 0.03), 0.82, 1.0))
            edge_q = float(min(cloud_q, np.clip(rng.normal(0.78, 0.11), 0.35, 0.98)))
        else:
            cloud_q = float(np.clip(rng.normal(0.93, 0.035), 0.78, 1.0))
            edge_q = float(min(cloud_q, np.clip(rng.normal(0.42, 0.13), 0.05, 0.80)))

        gap = max(0.0, cloud_q - edge_q)
        if calibration == "calibrated":
            # Strongly tracks whether edge matches cloud quality within tolerance.
            signal = 1.0 - min(1.0, gap / max(quality_gap_tol * 4.0, 0.15))
            conf = float(np.clip(signal + rng.normal(0.0, 0.07), 0.0, 1.0))
        else:
            # Miscalibrated gate: overconfident on hard prompts + heavy noise (AUC < 0.70).
            base_conf = {"easy": 0.73, "medium": 0.69, "hard": 0.62}[diff]
            conf = float(np.clip(base_conf + rng.normal(0.0, 0.28), 0.0, 1.0))

        req = Request(
            req_id=req_id,
            arrival_ms=arrival_ms,
            prompt_tokens=prompt_len,
            output_tokens=out_len,
            shared_prefix_id=sid,
        )
        turns.append(
            CascadeTurn(
                request=req,
                difficulty=diff,
                privacy_local_only=bool(priv_flags[req_id]),
                edge_confidence=conf,
                edge_quality=edge_q,
                cloud_quality=cloud_q,
                turn_index=turn_idx,
            )
        )

    return turns


def derive_rtt_crossover(
    t_d_ms: float,
    t_ar_ms: float,
    t_v_ms: float,
    k: int = 4,
    alpha: float = 0.80,
    *,
    alpha_decay: float = 1.0,
    wan_rtt_ms: float = 0.0,
    framing_jitter_ms: float = 0.0,
    verify_regime: str = "override",
) -> RttCrossoverResult:
    """Derive exact non-overlapped WAN RTT break-even ``RTT*`` for split SD.

    Reuses ``dflash_spec.expected_accepted_length`` when ``alpha_decay == 1.0``
    and ``spec_compare.compute_expected_tau`` otherwise:
        RTT* = tau(K, alpha) * t_AR - (K * t_d + t_v) - framing_jitter_ms
    Co-located SD ceiling assumes ``RTT = 0``, ``t_d = 0``, and zero jitter:
        ceiling = tau(K, alpha) * t_AR - t_v
    """
    if t_d_ms < 0.0 or t_ar_ms <= 0.0 or t_v_ms <= 0.0:
        raise ValueError("t_d_ms must be >= 0 and t_ar_ms, t_v_ms must be > 0")
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    if not (0.0 <= alpha <= 1.0) or not (0.0 <= alpha_decay <= 1.0):
        raise ValueError("alpha and alpha_decay must be in [0, 1]")
    if wan_rtt_ms < 0.0 or framing_jitter_ms < 0.0:
        raise ValueError("wan_rtt_ms and framing_jitter_ms must be >= 0")

    if alpha_decay == 1.0:
        tau = expected_accepted_length(k, alpha)
    else:
        base_cfg = get_method_config("dflash", "general")
        cfg = replace(
            base_cfg,
            draft_depth=k,
            draft_tokens_verified=k,
            draft_beam_tokens=k,
            alpha_base=alpha,
            alpha_decay=alpha_decay,
            match_prob=1.0,
        )
        tau = compute_expected_tau(cfg)

    colocated_ceiling_ms = tau * t_ar_ms - t_v_ms
    rtt_star_ms = tau * t_ar_ms - (k * t_d_ms + t_v_ms) - framing_jitter_ms
    dsd_cycle_ms = k * t_d_ms + wan_rtt_ms + framing_jitter_ms + t_v_ms
    dsd_tpot_ms = dsd_cycle_ms / tau
    speedup_vs_ar = t_ar_ms / dsd_tpot_ms
    dsd_viable = (rtt_star_ms > 0.0) and (wan_rtt_ms < rtt_star_ms)
    prop9_factor = 1.0 + (k * t_d_ms) / t_v_ms

    if rtt_star_ms <= 0.0:
        verdict = "NEVER beats AR -> use Path 0/1"
    elif wan_rtt_ms < rtt_star_ms:
        verdict = "Viable (Path 2 active)"
    else:
        verdict = "RTT >= RTT* -> disable Path 2"

    return RttCrossoverResult(
        t_d_ms=t_d_ms,
        t_ar_ms=t_ar_ms,
        t_v_ms=t_v_ms,
        k=k,
        alpha=alpha,
        alpha_decay=alpha_decay,
        tau=tau,
        framing_jitter_ms=framing_jitter_ms,
        rtt_star_ms=rtt_star_ms,
        colocated_ceiling_ms=colocated_ceiling_ms,
        wan_rtt_ms=wan_rtt_ms,
        dsd_cycle_ms=dsd_cycle_ms,
        dsd_tpot_ms=dsd_tpot_ms,
        speedup_vs_ar=speedup_vs_ar,
        dsd_viable=dsd_viable,
        multi_tenant_capacity_factor=prop9_factor,
        verify_regime=verify_regime,
        verdict=verdict,
    )


def _build_split_sd_spec_config(k: int, alpha: float, alpha_decay: float):
    base_cfg = get_method_config("dflash", "general")
    return replace(
        base_cfg,
        label=f"Split-DSD (K={k})",
        draft_depth=k,
        draft_tokens_verified=k,
        draft_beam_tokens=k,
        alpha_base=alpha,
        alpha_decay=alpha_decay,
        match_prob=1.0,
        tree_mask_attn_factor=1.0,
    )


def evaluate_hardware_rtt_crossover(
    config: EdgeCloudConfig,
    seq_len: int = 2048,
    batch_size: int | None = None,
) -> RttCrossoverResult:
    """Derive ``RTT*`` directly from ``edge_planner`` and ``spec_compare``."""
    bs = 1 if batch_size is None else batch_size

    edge_plan = plan_edge_deployment(
        device=config.edge_device,
        model=config.edge_model,
        quant=config.edge_quant,
        context_len=seq_len,
        batch_size=1,
    )
    t_d_ms = edge_plan.tpot_ms if config.dsd_t_d_override_ms is None else config.dsd_t_d_override_ms

    spec_cfg = _build_split_sd_spec_config(config.dsd_k, config.dsd_alpha, config.dsd_alpha_decay)
    spec_res = simulate_spec_method(
        method="dflash",
        model=config.cloud_model,
        hw=config.cloud_hw,
        precision=config.cloud_precision,
        batch_size=bs,
        seq_len=seq_len,
        disagg_pd=config.cloud_disagg_pd,
        config_override=spec_cfg,
    )
    t_ar_ms = spec_res.ar_baseline_ms if config.dsd_t_ar_override_ms is None else config.dsd_t_ar_override_ms
    t_v_ms = spec_res.verify_ms if config.dsd_t_v_override_ms is None else config.dsd_t_v_override_ms
    regime = "override" if (config.dsd_t_ar_override_ms is not None or config.dsd_t_v_override_ms is not None) else spec_res.verify_regime

    return derive_rtt_crossover(
        t_d_ms=t_d_ms,
        t_ar_ms=t_ar_ms,
        t_v_ms=t_v_ms,
        k=config.dsd_k,
        alpha=config.dsd_alpha,
        alpha_decay=config.dsd_alpha_decay,
        wan_rtt_ms=config.wan_rtt_ms,
        framing_jitter_ms=config.dsd_framing_jitter_ms,
        verify_regime=regime,
    )


def resolve_tier_unit_costs(
    config: EdgeCloudConfig,
    mean_seq_len: int = 2048,
) -> tuple[dict[str, float], EdgePlanResult, TokenCostResult]:
    """Compute per-token USD unit costs by reusing ``edge_planner`` and ``cost_model``."""
    if not (0.0 < config.edge_utilization <= 1.0):
        raise ValueError(f"edge_utilization must be in (0, 1], got {config.edge_utilization}")

    edge_plan = plan_edge_deployment(
        device=config.edge_device,
        model=config.edge_model,
        quant=config.edge_quant,
        context_len=mean_seq_len,
        batch_size=1,
    )
    if config.edge_usd_per_hr is not None:
        edge_usd_hr = config.edge_usd_per_hr
    elif config.edge_device in HARDWARE_COST_META:
        edge_usd_hr = HARDWARE_COST_META[config.edge_device].cloud_usd_per_hr
    else:
        raise KeyError(
            f"No cost metadata for edge device {config.edge_device!r}; pass edge_usd_per_hr explicitly."
        )

    edge_prefill_tok_s = (mean_seq_len / (edge_plan.ttft_ms / 1000.0)) * config.edge_utilization
    edge_decode_tok_s = edge_plan.decode_tok_s * config.edge_utilization
    edge_usd_per_sec = edge_usd_hr / 3600.0
    edge_in_usd_per_tok = edge_usd_per_sec / edge_prefill_tok_s
    edge_out_usd_per_tok = edge_usd_per_sec / edge_decode_tok_s

    cloud_cost = estimate_token_cost(
        hardware=config.cloud_hw,
        model=config.cloud_model,
        precision=config.cloud_precision,
        batch_size=config.cloud_batch_size,
        seq_len=mean_seq_len,
        prefix_hit_rate=config.cloud_prefix_hit_rate,
        utilization=config.cloud_utilization,
        disagg_pd=config.cloud_disagg_pd,
    )
    # Use uncached raw cloud input rate; apply (1 - prefix_hit_rate) per turn explicitly.
    raw_cloud_in_per_1m = (
        cloud_cost.input_usd_per_1m / max(1.0 - config.cloud_prefix_hit_rate, 1e-12)
        if config.cloud_prefix_hit_rate < 1.0
        else (cloud_cost.cloud_usd_per_hr / 3600.0) * 1e6 / cloud_cost.prefill_tok_s
    )
    cloud_in_usd_per_tok = raw_cloud_in_per_1m / 1e6
    cloud_out_usd_per_tok = cloud_cost.output_usd_per_1m / 1e6

    if config.cloud_edge_cost_ratio is not None:
        if config.cloud_edge_cost_ratio <= 0.0:
            raise ValueError("cloud_edge_cost_ratio must be > 0")
        # Blend 3:1 in:out to preserve cost_model's relative prefill/decode ratio.
        edge_blend = 0.75 * edge_in_usd_per_tok + 0.25 * edge_out_usd_per_tok
        cloud_blend = 0.75 * cloud_in_usd_per_tok + 0.25 * cloud_out_usd_per_tok
        scale = (config.cloud_edge_cost_ratio * edge_blend) / max(cloud_blend, 1e-18)
        cloud_in_usd_per_tok *= scale
        cloud_out_usd_per_tok *= scale

    egress_usd_per_tok = (config.bytes_per_token / 1e9) * config.egress_usd_per_gb
    costs = {
        "edge_in_usd_per_tok": edge_in_usd_per_tok,
        "edge_out_usd_per_tok": edge_out_usd_per_tok,
        "cloud_in_usd_per_tok": cloud_in_usd_per_tok,
        "cloud_out_usd_per_tok": cloud_out_usd_per_tok,
        "egress_usd_per_tok": egress_usd_per_tok,
        "edge_usd_hr": edge_usd_hr,
    }
    return costs, edge_plan, cloud_cost


def _edge_probe_len(out_toks: int, config: EdgeCloudConfig) -> int:
    if config.edge_probe_tokens is None:
        return out_toks
    return max(0, min(out_toks, config.edge_probe_tokens))


def _evaluate_turn_on_path(
    turn: CascadeTurn,
    path: RoutePath,
    reason: str,
    config: EdgeCloudConfig,
    rtt_res: RttCrossoverResult,
    unit_costs: dict[str, float],
    edge_plan: EdgePlanResult,
    cloud_cost: TokenCostResult,
    *,
    pay_edge_on_cloud_direct: bool = True,
) -> RouteDecision:
    p_toks = turn.request.prompt_tokens
    o_toks = turn.request.output_tokens
    uncached_frac = 1.0 - config.cloud_prefix_hit_rate
    edge_in = unit_costs["edge_in_usd_per_tok"]
    edge_out = unit_costs["edge_out_usd_per_tok"]
    cloud_in = unit_costs["cloud_in_usd_per_tok"]
    cloud_out = unit_costs["cloud_out_usd_per_tok"]
    egress = unit_costs["egress_usd_per_tok"]

    # Scale TTFT linearly with prompt length relative to the baseline plan context.
    edge_ttft_scale = p_toks / max(edge_plan.context_len, 1)
    edge_ttft_ms = edge_plan.ttft_ms * edge_ttft_scale
    cloud_ttft_ms = cloud_cost.ttft_ms * (p_toks / max(cloud_cost.seq_len, 1)) * uncached_frac
    cloud_tpot_ms = cloud_cost.tpot_ms

    privacy_violated = turn.privacy_local_only and (path != "path0_edge")
    if path == "path0_edge":
        edge_cost = p_toks * edge_in + o_toks * edge_out
        ttft_ms = edge_ttft_ms
        tpot_ms = edge_plan.tpot_ms
        total_lat = ttft_ms + max(0, o_toks - 1) * tpot_ms
        return RouteDecision(
            req_id=turn.request.req_id,
            path=path,
            reason=reason,
            escalated=False,
            privacy_local_only=turn.privacy_local_only,
            privacy_violated=False,
            quality=turn.edge_quality,
            cloud_quality=turn.cloud_quality,
            edge_cost_usd=edge_cost,
            cloud_prefill_cost_usd=0.0,
            cloud_decode_cost_usd=0.0,
            egress_cost_usd=0.0,
            duplicate_prefill_cost_usd=0.0,
            total_cost_usd=edge_cost,
            ttft_ms=ttft_ms,
            tpot_ms=tpot_ms,
            total_latency_ms=total_lat,
        )

    if path == "path1_cascade":
        if pay_edge_on_cloud_direct:
            probe_toks = _edge_probe_len(o_toks, config)
            edge_cost = p_toks * edge_in + probe_toks * edge_out
            edge_probe_ms = edge_ttft_ms + probe_toks * edge_plan.tpot_ms
        else:
            edge_cost = 0.0
            edge_probe_ms = 0.0

        raw_cloud_prefill = p_toks * cloud_in * uncached_frac
        if pay_edge_on_cloud_direct and not config.include_duplicate_prefill:
            cloud_prefill = 0.0
            dup_prefill = 0.0
            cloud_prefill_ms = 0.0
        else:
            cloud_prefill = raw_cloud_prefill
            dup_prefill = raw_cloud_prefill if pay_edge_on_cloud_direct else 0.0
            cloud_prefill_ms = cloud_ttft_ms

        cloud_decode = o_toks * cloud_out
        egress_cost = (p_toks + o_toks) * egress
        total_cost = edge_cost + cloud_prefill + cloud_decode + egress_cost
        ttft_ms = edge_probe_ms + config.wan_rtt_ms + cloud_prefill_ms
        tpot_ms = cloud_tpot_ms
        total_lat = ttft_ms + max(0, o_toks - 1) * tpot_ms
        return RouteDecision(
            req_id=turn.request.req_id,
            path=path,
            reason=reason,
            escalated=True,
            privacy_local_only=turn.privacy_local_only,
            privacy_violated=privacy_violated,
            quality=turn.cloud_quality,
            cloud_quality=turn.cloud_quality,
            edge_cost_usd=edge_cost,
            cloud_prefill_cost_usd=cloud_prefill,
            cloud_decode_cost_usd=cloud_decode,
            egress_cost_usd=egress_cost,
            duplicate_prefill_cost_usd=dup_prefill,
            total_cost_usd=total_cost,
            ttft_ms=ttft_ms,
            tpot_ms=tpot_ms,
            total_latency_ms=total_lat,
        )

    # Path 2: Edge-draft / Cloud-verify (lossless target distribution == cloud_quality).
    cycles = o_toks / rtt_res.tau
    draft_toks = cycles * rtt_res.k
    edge_cost = p_toks * edge_in + draft_toks * edge_out
    cloud_prefill = p_toks * cloud_in * uncached_frac
    # Cloud spends t_v_ms per tau emitted tokens rather than t_ar_ms per token.
    cloud_decode_factor = rtt_res.t_v_ms / (rtt_res.tau * rtt_res.t_ar_ms)
    cloud_decode = o_toks * cloud_out * cloud_decode_factor
    # Egress: prompt + generated tokens + draft token metadata per cycle.
    egress_cost = (p_toks + o_toks + draft_toks) * egress
    total_cost = edge_cost + cloud_prefill + cloud_decode + egress_cost
    # Parallel prefill on edge/cloud when duplicate prefill is modeled.
    ttft_ms = (
        max(edge_ttft_ms, cloud_ttft_ms) + config.wan_rtt_ms
        if config.include_duplicate_prefill
        else cloud_ttft_ms + config.wan_rtt_ms
    )
    tpot_ms = rtt_res.dsd_tpot_ms
    total_lat = ttft_ms + max(0, o_toks - 1) * tpot_ms
    return RouteDecision(
        req_id=turn.request.req_id,
        path="path2_dsd",
        reason=reason,
        escalated=True,
        privacy_local_only=turn.privacy_local_only,
        privacy_violated=privacy_violated,
        quality=turn.cloud_quality,
        cloud_quality=turn.cloud_quality,
        edge_cost_usd=edge_cost,
        cloud_prefill_cost_usd=cloud_prefill,
        cloud_decode_cost_usd=cloud_decode,
        egress_cost_usd=egress_cost,
        duplicate_prefill_cost_usd=0.0,
        total_cost_usd=total_cost,
        ttft_ms=ttft_ms,
        tpot_ms=tpot_ms,
        total_latency_ms=total_lat,
    )


def route_turn(
    turn: CascadeTurn,
    config: EdgeCloudConfig,
    rtt_res: RttCrossoverResult,
    unit_costs: dict[str, float],
    edge_plan: EdgePlanResult,
    cloud_cost: TokenCostResult,
    policy: PolicyName = "unified",
) -> RouteDecision:
    """Route a single turn according to ``policy`` with hard privacy enforcement."""
    if policy not in _VALID_POLICIES:
        raise ValueError(f"Unknown policy {policy!r}; expected one of {_VALID_POLICIES}")

    # Hard privacy gate: strictly 0% cloud escalation when enforce_privacy is True.
    if turn.privacy_local_only and (config.enforce_privacy and policy != "always_cloud"):
        return _evaluate_turn_on_path(
            turn, "path0_edge", "privacy_local_only", config, rtt_res, unit_costs, edge_plan, cloud_cost
        )

    if policy == "always_local":
        return _evaluate_turn_on_path(
            turn, "path0_edge", "always_local", config, rtt_res, unit_costs, edge_plan, cloud_cost
        )

    if policy in ("always_cloud", "always_cloud_compliant"):
        return _evaluate_turn_on_path(
            turn,
            "path1_cascade",
            policy,
            config,
            rtt_res,
            unit_costs,
            edge_plan,
            cloud_cost,
            pay_edge_on_cloud_direct=False,
        )

    if policy == "always_dsd":
        return _evaluate_turn_on_path(
            turn, "path2_dsd", "always_dsd_ignores_rtt_star", config, rtt_res, unit_costs, edge_plan, cloud_cost
        )

    if policy == "naive_static_cascade":
        # Fixed uncalibrated 0.50 threshold ignoring duplicate prefill and RTT*.
        if turn.edge_confidence >= 0.50:
            return _evaluate_turn_on_path(
                turn, "path0_edge", "naive_conf_ge_0.50", config, rtt_res, unit_costs, edge_plan, cloud_cost
            )
        return _evaluate_turn_on_path(
            turn, "path1_cascade", "naive_conf_lt_0.50", config, rtt_res, unit_costs, edge_plan, cloud_cost
        )

    # Mode A ("cascade_only") or Unified 3-Path ("unified").
    if turn.edge_confidence >= config.conf_threshold:
        return _evaluate_turn_on_path(
            turn, "path0_edge", "conf_ge_threshold", config, rtt_res, unit_costs, edge_plan, cloud_cost
        )

    if policy == "unified" and config.enable_dsd and rtt_res.dsd_viable:
        return _evaluate_turn_on_path(
            turn, "path2_dsd", "dsd_rtt_lt_rtt_star", config, rtt_res, unit_costs, edge_plan, cloud_cost
        )

    reason = (
        "dsd_disabled_rtt_gt_star"
        if (policy == "unified" and config.enable_dsd and not rtt_res.dsd_viable)
        else "conf_lt_threshold_cascade"
    )
    return _evaluate_turn_on_path(
        turn, "path1_cascade", reason, config, rtt_res, unit_costs, edge_plan, cloud_cost
    )


def _aggregate_decisions(
    policy: str,
    decisions: Sequence[RouteDecision],
    turns: Sequence[CascadeTurn],
    rtt_res: RttCrossoverResult,
    config: EdgeCloudConfig,
    baseline_cloud_egress_usd: float,
    gate_auc: float,
) -> CascadeSimResult:
    n = len(decisions)
    total_tokens = sum(t.request.prompt_tokens + t.request.output_tokens for t in turns)
    tok_scale = 1e6 / max(total_tokens, 1)

    n_p0 = sum(1 for d in decisions if d.path == "path0_edge")
    n_p1 = sum(1 for d in decisions if d.path == "path1_cascade")
    n_p2 = sum(1 for d in decisions if d.path == "path2_dsd")
    n_priv = sum(1 for d in decisions if d.privacy_local_only)
    n_viol = sum(1 for d in decisions if d.privacy_violated)

    edge_usd = sum(d.edge_cost_usd for d in decisions)
    cp_usd = sum(d.cloud_prefill_cost_usd for d in decisions)
    cd_usd = sum(d.cloud_decode_cost_usd for d in decisions)
    eg_usd = sum(d.egress_cost_usd for d in decisions)
    dup_usd = sum(d.duplicate_prefill_cost_usd for d in decisions)
    cloud_eg_usd = cp_usd + cd_usd + eg_usd
    tot_usd = sum(d.total_cost_usd for d in decisions)

    mean_q = float(np.mean([d.quality for d in decisions]))
    mean_cq = float(np.mean([d.cloud_quality for d in decisions]))
    non_priv = [d for d in decisions if not d.privacy_local_only]
    np_drop = (
        float(np.mean([d.cloud_quality - d.quality for d in non_priv])) if non_priv else 0.0
    )

    savings_pct = (
        100.0 * (1.0 - cloud_eg_usd / baseline_cloud_egress_usd)
        if baseline_cloud_egress_usd > 0.0
        else 0.0
    )

    ttfts = [d.ttft_ms for d in decisions]
    tpots = [d.tpot_ms for d in decisions]
    totals = [d.total_latency_ms for d in decisions]

    return CascadeSimResult(
        policy=policy,
        num_requests=n,
        num_private=n_priv,
        frac_path0_edge=n_p0 / n,
        frac_path1_cascade=n_p1 / n,
        frac_path2_dsd=n_p2 / n,
        escalation_rate=(n_p1 + n_p2) / n,
        privacy_leakage_rate=(n_viol / n_priv) if n_priv > 0 else 0.0,
        privacy_compliant=(n_viol == 0),
        mean_quality=mean_q,
        mean_cloud_quality=mean_cq,
        quality_drop_vs_cloud=mean_cq - mean_q,
        non_private_quality_drop=np_drop,
        edge_usd_per_1m=edge_usd * tok_scale,
        cloud_prefill_usd_per_1m=cp_usd * tok_scale,
        cloud_decode_usd_per_1m=cd_usd * tok_scale,
        egress_usd_per_1m=eg_usd * tok_scale,
        duplicate_prefill_usd_per_1m=dup_usd * tok_scale,
        cloud_plus_egress_usd_per_1m=cloud_eg_usd * tok_scale,
        total_usd_per_1m=tot_usd * tok_scale,
        expected_cost_per_req_usd=tot_usd / n,
        cloud_spend_savings_pct=savings_pct,
        ttft_p50_ms=_percentile(ttfts, 50),
        ttft_p99_ms=_percentile(ttfts, 99),
        tpot_p50_ms=_percentile(tpots, 50),
        tpot_p99_ms=_percentile(tpots, 99),
        mean_total_latency_ms=float(np.mean(totals)),
        rtt_star_ms=rtt_res.rtt_star_ms,
        dsd_enabled_for_rtt=(policy in ("unified", "always_dsd") and config.enable_dsd and rtt_res.dsd_viable),
        conf_threshold=config.conf_threshold,
        gate_auc=gate_auc,
        total_tokens=total_tokens,
    )


def simulate_cascade(
    turns: Sequence[CascadeTurn],
    config: EdgeCloudConfig,
    policy: PolicyName = "unified",
    *,
    return_decisions: bool = False,
) -> CascadeSimResult | tuple[CascadeSimResult, list[RouteDecision]]:
    """Simulate an edge-cloud routing policy over ``turns``."""
    if not turns:
        raise ValueError("turns must be non-empty")
    if policy not in _VALID_POLICIES:
        raise ValueError(f"Unknown policy {policy!r}; expected one of {_VALID_POLICIES}")

    mean_seq_len = max(1, int(round(float(np.mean([t.request.prompt_tokens for t in turns])))))
    unit_costs, edge_plan, cloud_cost = resolve_tier_unit_costs(config, mean_seq_len=mean_seq_len)
    rtt_res = evaluate_hardware_rtt_crossover(
        config, seq_len=mean_seq_len, batch_size=config.cloud_batch_size
    )
    gate_auc = _compute_gate_auc(turns, config.quality_gap_tol)

    # Privacy-compliant Always-Cloud reference for cloud GPU spend savings accounting.
    ref_decisions = [
        route_turn(t, config, rtt_res, unit_costs, edge_plan, cloud_cost, policy="always_cloud_compliant")
        for t in turns
    ]
    baseline_cloud_eg_usd = sum(
        d.cloud_prefill_cost_usd + d.cloud_decode_cost_usd + d.egress_cost_usd for d in ref_decisions
    )

    decisions = [
        route_turn(t, config, rtt_res, unit_costs, edge_plan, cloud_cost, policy=policy)
        for t in turns
    ]
    agg = _aggregate_decisions(
        policy=policy,
        decisions=decisions,
        turns=turns,
        rtt_res=rtt_res,
        config=config,
        baseline_cloud_egress_usd=baseline_cloud_eg_usd,
        gate_auc=gate_auc,
    )
    if return_decisions:
        return agg, decisions
    return agg


def calibrate_confidence_threshold(
    turns: Sequence[CascadeTurn],
    config: EdgeCloudConfig,
    *,
    max_quality_drop: float = 0.02,
    num_grid: int = 101,
) -> float:
    """Choose confidence threshold minimizing total ``$/1M`` subject to ``Delta q <= max_quality_drop``.

    Evaluates ``non_private_quality_drop`` so private turns forced local do not
    render feasible constraints artificially impossible.
    """
    if not (0.0 <= max_quality_drop <= 1.0):
        raise ValueError(f"max_quality_drop must be in [0, 1], got {max_quality_drop}")
    thresholds = np.linspace(0.0, 1.01, num_grid)
    best_thresh = 1.01
    best_cost = math.inf
    for th in thresholds:
        cfg_th = replace(config, conf_threshold=float(th))
        res = simulate_cascade(turns, cfg_th, policy="cascade_only")
        if res.non_private_quality_drop <= max_quality_drop and res.total_usd_per_1m < best_cost:
            best_cost = res.total_usd_per_1m
            best_thresh = float(th)
    return best_thresh


def extract_pareto_frontier(
    points: Sequence[CascadeSimResult],
    *,
    cost_attr: str = "total_usd_per_1m",
    quality_attr: str = "mean_quality",
) -> list[CascadeSimResult]:
    """Return non-dominated points minimizing ``cost_attr`` and maximizing ``quality_attr``."""
    ordered = sorted(
        points,
        key=lambda p: (getattr(p, cost_attr), -getattr(p, quality_attr)),
    )
    frontier: list[CascadeSimResult] = []
    best_q = -math.inf
    for pt in ordered:
        q = float(getattr(pt, quality_attr))
        if q > best_q + 1e-12:
            frontier.append(pt)
            best_q = q
    return frontier


def is_pareto_dominated(
    candidate: CascadeSimResult,
    reference_points: Sequence[CascadeSimResult],
    *,
    cost_attr: str = "total_usd_per_1m",
    quality_attr: str = "mean_quality",
    eps: float = 1e-9,
) -> bool:
    """True iff some reference point achieves ``<= cost`` and ``>= quality`` with one strict."""
    c_cost = float(getattr(candidate, cost_attr))
    c_qual = float(getattr(candidate, quality_attr))
    for r in reference_points:
        r_cost = float(getattr(r, cost_attr))
        r_qual = float(getattr(r, quality_attr))
        if r_cost <= c_cost + eps and r_qual >= c_qual - eps:
            if r_cost < c_cost - eps or r_qual > c_qual + eps:
                return True
    return False


def build_pareto_curve(
    turns: Sequence[CascadeTurn],
    config: EdgeCloudConfig,
    thresholds: Sequence[float] | None = None,
) -> tuple[list[CascadeSimResult], list[CascadeSimResult]]:
    """Sweep Mode A confidence thresholds and return ``(all_points, pareto_frontier)``."""
    grid = (
        [0.0, 0.20, 0.35, 0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.01]
        if thresholds is None
        else list(thresholds)
    )
    points = [
        simulate_cascade(turns, replace(config, conf_threshold=float(th)), policy="cascade_only")
        for th in grid
    ]
    frontier = extract_pareto_frontier(points)
    return points, frontier


def sweep_multi_tenant_capacity(
    config: EdgeCloudConfig,
    batch_sizes: Sequence[int] = (1, 4, 16, 32, 64, 128),
    seq_len: int = 2048,
) -> list[MultiTenantCapacityRow]:
    """Sweep cloud verify regime & draft-offload capacity across batch sizes.

    Reports both the Prop. 9 factor ``(1 + K * t_d / t_v)`` cited in Idea 10
    (``arXiv:2606.25091``) and ``spec_compare`` cloud-side verify saturation.
    """
    edge_plan = plan_edge_deployment(
        device=config.edge_device,
        model=config.edge_model,
        quant=config.edge_quant,
        context_len=seq_len,
        batch_size=1,
    )
    t_d_ms = edge_plan.tpot_ms if config.dsd_t_d_override_ms is None else config.dsd_t_d_override_ms
    spec_cfg = _build_split_sd_spec_config(config.dsd_k, config.dsd_alpha, config.dsd_alpha_decay)
    tau = (
        expected_accepted_length(config.dsd_k, config.dsd_alpha)
        if config.dsd_alpha_decay == 1.0
        else compute_expected_tau(spec_cfg)
    )

    rows: list[MultiTenantCapacityRow] = []
    for bs in batch_sizes:
        res = simulate_spec_method(
            method="dflash",
            model=config.cloud_model,
            hw=config.cloud_hw,
            precision=config.cloud_precision,
            batch_size=bs,
            seq_len=seq_len,
            disagg_pd=config.cloud_disagg_pd,
            config_override=spec_cfg,
        )
        prop9 = 1.0 + (config.dsd_k * t_d_ms) / res.verify_ms
        # Cloud-side speedup from moving co-located draft compute off the cloud GPU.
        split_vs_coloc = (res.draft_ms + res.verify_ms) / res.verify_ms
        split_vs_ar = (tau * res.ar_baseline_ms) / res.verify_ms
        rows.append(
            MultiTenantCapacityRow(
                batch_size=bs,
                t_ar_ms=res.ar_baseline_ms,
                t_v_ms=res.verify_ms,
                t_d_ms=t_d_ms,
                k=config.dsd_k,
                tau=tau,
                verify_regime=res.verify_regime,
                prop9_capacity_factor=prop9,
                split_vs_colocated_factor=split_vs_coloc,
                split_vs_ar_tok_factor=split_vs_ar,
            )
        )
    return rows


def simulate_split_sd_verify(
    n_trials: int = 6000,
    block_size: int = 4,
    vocab_size: int = 8,
    drafter_quality: Literal["high", "low"] = "high",
    seed: int = 2026,
) -> SplitSdVerifyResult:
    """CPU toy check verifying lossless edge-draft / cloud-verify via ``exact_speculative_verify``."""
    torch.set_num_threads(1)
    if n_trials <= 0 or block_size <= 0 or vocab_size < 2:
        raise ValueError("n_trials and block_size must be > 0 and vocab_size >= 2")
    if drafter_quality not in ("high", "low"):
        raise ValueError(f"Unknown drafter_quality {drafter_quality!r}")

    t0 = time.perf_counter()
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)

    # Fixed synthetic target distributions for (block_size + 1) positions incl. bonus slot.
    target_logits = torch.randn((block_size + 1, vocab_size), generator=gen, dtype=torch.float64)
    p_target = torch.softmax(target_logits, dim=-1)

    # Edge drafter distribution: close to target ("high") vs noisier ("low", e.g., tiny/quantized SLM).
    noise_scale = 0.35 if drafter_quality == "high" else 1.85
    draft_logits = target_logits[:block_size] + noise_scale * torch.randn(
        (block_size, vocab_size), generator=gen, dtype=torch.float64
    )
    q_draft = torch.softmax(draft_logits, dim=-1)

    p_norm = _normalize_probs(p_target, "p_target")
    q_norm = _normalize_probs(q_draft, "q_draft")

    betas = [float(torch.minimum(p_norm[k], q_norm[k]).sum().item()) for k in range(block_size)]
    tau_formula = 1.0
    survival = 1.0
    for b in betas:
        survival *= b
        tau_formula += survival

    slot0_counts = torch.zeros(vocab_size, dtype=torch.float64)
    total_emitted = 0
    bonus_hits = 0

    for _ in range(n_trials):
        draft_toks = torch.multinomial(q_norm, num_samples=1, generator=gen).squeeze(-1)
        res = exact_speculative_verify(p_norm, q_norm, draft_toks, generator=gen)
        slot0_counts[int(res.tokens[0].item())] += 1.0
        total_emitted += int(res.tokens.numel())
        if res.bonus_token is not None:
            bonus_hits += 1

    emp_slot0 = slot0_counts / float(n_trials)
    tv_dist = 0.5 * float((emp_slot0 - p_norm[0]).abs().sum().item())
    tau_emp = total_emitted / float(n_trials)
    elapsed_s = time.perf_counter() - t0

    return SplitSdVerifyResult(
        n_trials=n_trials,
        block_size=block_size,
        vocab_size=vocab_size,
        drafter_quality=drafter_quality,
        slot0_tv_distance=tv_dist,
        tau_formula=tau_formula,
        tau_empirical=tau_emp,
        tau_abs_err=abs(tau_emp - tau_formula),
        bonus_rate_empirical=bonus_hits / float(n_trials),
        mean_overlap_beta=float(np.mean(betas)),
        elapsed_s=elapsed_s,
    )


def run_benchmark(verify_trials: int = 4000) -> str:
    """Return markdown report using ``### `` headings (analytical simulation, not measured)."""
    torch.set_num_threads(1)

    turns = generate_cascade_workload(num_requests=500, calibration="calibrated", seed=2026)
    turns_miscal = generate_cascade_workload(num_requests=500, calibration="miscalibrated", seed=2026)

    base_cfg = EdgeCloudConfig(
        edge_device="m4_max_128gb",
        edge_model="qwen2_5_1_5b",
        edge_quant="q4_nvfp4",
        cloud_hw="h200",
        cloud_model="llama3_70b",
        cloud_precision="fp8",
        cloud_batch_size=16,
        cloud_disagg_pd=True,
        wan_rtt_ms=20.0,
        dsd_k=4,
        dsd_alpha=0.80,
    )
    opt_thresh = calibrate_confidence_threshold(turns, base_cfg, max_quality_drop=0.02)
    cal_cfg = replace(base_cfg, conf_threshold=opt_thresh)

    lines: list[str] = [
        "### Edge-to-Cloud Cascade & Split SD Summary (Analytical Simulation)",
        "",
        "> **Disclaimer:** Every latency, spend, throughput, quality, and capacity number below "
        "is an **analytical simulation, not hardware measurement**, composing `edge_planner.py`, "
        "`cost_model.py`, `spec_compare.py`, `dflash_spec.py`, and `pd_scheduler.py`. "
        "Only the final table executes CPU toy Monte Carlo sampling with `exact_speculative_verify`.",
        "",
        f"Workload: 500 synthetic multi-turn turns (50% easy / 30% medium / 20% hard, 10% `privacy_local_only`), "
        f"edge=`{cal_cfg.edge_device}` + `{cal_cfg.edge_model}` (`{cal_cfg.edge_quant}`), "
        f"cloud=`{cal_cfg.cloud_hw}` + `{cal_cfg.cloud_model}` (`{cal_cfg.cloud_precision}`, `B={cal_cfg.cloud_batch_size}`), "
        f"calibrated threshold `conf_threshold={opt_thresh:.3f}`, `egress=${cal_cfg.egress_usd_per_gb:.2f}/GB` (proxy).",
        "",
        "### 1. Mode A & Unified Policy Comparison (`RTT=20 ms`, analytical simulation)",
        "",
        "| Policy | P0 Edge | P1 Casc | P2 DSD | Leak % | Mean q | Drop `Delta q` | Total $/1M | Cloud Save % | TTFT p99 (ms) | TPOT p50 (ms) | TPOT p99 (ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    policy_order: tuple[PolicyName, ...] = (
        "always_local",
        "always_cloud",
        "always_cloud_compliant",
        "naive_static_cascade",
        "cascade_only",
        "always_dsd",
        "unified",
    )
    policy_results: dict[str, CascadeSimResult] = {}
    for pol in policy_order:
        r = simulate_cascade(turns, cal_cfg, policy=pol)
        policy_results[pol] = r
        lines.append(
            f"| `{pol}` | {r.frac_path0_edge*100:.1f}% | {r.frac_path1_cascade*100:.1f}% | "
            f"{r.frac_path2_dsd*100:.1f}% | {r.privacy_leakage_rate*100:.1f}% | "
            f"{r.mean_quality:.4f} | {r.quality_drop_vs_cloud:+.4f} | "
            f"${r.total_usd_per_1m:.4f} | {r.cloud_spend_savings_pct:.1f}% | "
            f"{r.ttft_p99_ms:.1f} | {r.tpot_p50_ms:.2f} | {r.tpot_p99_ms:.2f} |"
        )

    lines.extend([
        "",
        "### 2. Mode A Pareto Curve & Duplicate Prefill Ablation (analytical simulation)",
        "",
        "| Threshold | Esc % | Leak % | Edge $/1M | Cloud+Eg $/1M | Dup Pre $/1M | Total $/1M | Mean q | Drop `Delta q` | Frontier |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ])
    curve_all, curve_frontier = build_pareto_curve(
        turns, cal_cfg, thresholds=[0.0, 0.25, 0.50, 0.65, 0.75, 0.85, 0.92, 1.01]
    )
    frontier_ids = {id(pt) for pt in curve_frontier}
    for pt in curve_all:
        on_f = "Yes" if id(pt) in frontier_ids else "No"
        lines.append(
            f"| {pt.conf_threshold:.2f} | {pt.escalation_rate*100:.1f}% | "
            f"{pt.privacy_leakage_rate*100:.1f}% | ${pt.edge_usd_per_1m:.4f} | "
            f"${pt.cloud_plus_egress_usd_per_1m:.4f} | ${pt.duplicate_prefill_usd_per_1m:.4f} | "
            f"${pt.total_usd_per_1m:.4f} | {pt.mean_quality:.4f} | {pt.quality_drop_vs_cloud:+.4f} | {on_f} |"
        )

    no_dup = simulate_cascade(turns, replace(cal_cfg, include_duplicate_prefill=False), policy="cascade_only")
    with_dup = policy_results["cascade_only"]
    lines.extend([
        "",
        f"Duplicate-prefill ablation (`cascade_only`, `conf_threshold={opt_thresh:.3f}`): "
        f"with penalty = `${with_dup.total_usd_per_1m:.4f}/1M` (`TTFT p99={with_dup.ttft_p99_ms:.1f} ms`) vs. "
        f"dropped penalty = `${no_dup.total_usd_per_1m:.4f}/1M` (`TTFT p99={no_dup.ttft_p99_ms:.1f} ms`), "
        f"understating cost by `${(with_dup.total_usd_per_1m - no_dup.total_usd_per_1m):.4f}/1M`.",
        "",
        "### 3. Cost-Ratio Sweep & Miscalibrated Gate Ablation (analytical simulation)",
        "",
        "| Case | Cloud:Edge Ratio | Gate AUC | Leak % | Esc % | Total $/1M | Cloud Save % | Drop `Delta q` | Non-Priv `Delta q` |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for ratio in DEFAULT_COST_RATIOS:
        rcfg = replace(cal_cfg, cloud_edge_cost_ratio=ratio)
        rr = simulate_cascade(turns, rcfg, policy="cascade_only")
        lines.append(
            f"| calibrated | {ratio:.0f}x | {rr.gate_auc:.3f} | {rr.privacy_leakage_rate*100:.1f}% | "
            f"{rr.escalation_rate*100:.1f}% | ${rr.total_usd_per_1m:.4f} | {rr.cloud_spend_savings_pct:.1f}% | "
            f"{rr.quality_drop_vs_cloud:+.4f} | {rr.non_private_quality_drop:+.4f} |"
        )
    mis_res = simulate_cascade(turns_miscal, cal_cfg, policy="cascade_only")
    lines.append(
        f"| miscalibrated (`AUC < 0.70`) | native | {mis_res.gate_auc:.3f} | "
        f"{mis_res.privacy_leakage_rate*100:.1f}% | {mis_res.escalation_rate*100:.1f}% | "
        f"${mis_res.total_usd_per_1m:.4f} | {mis_res.cloud_spend_savings_pct:.1f}% | "
        f"{mis_res.quality_drop_vs_cloud:+.4f} | {mis_res.non_private_quality_drop:+.4f} |"
    )

    lines.extend([
        "",
        "### 4. Mode B Exact `RTT*` Verification Table (Idea 10: `t_AR=20 ms`, `t_v=22 ms`, analytical simulation)",
        "",
        "| Edge `t_d` (ms) | `alpha` | `K` | `tau` | `RTT*` (ms) | Co-loc Ceiling (ms) | Prop. 9 `(1+Kt_d/t_v)` | Verdict |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ])
    for t_d, alpha, k in (
        (2.0, 0.70, 4),
        (2.0, 0.80, 4),
        (2.0, 0.85, 6),
        (12.0, 0.80, 4),
    ):
        rx = derive_rtt_crossover(t_d_ms=t_d, t_ar_ms=20.0, t_v_ms=22.0, k=k, alpha=alpha, wan_rtt_ms=10.0)
        lines.append(
            f"| {rx.t_d_ms:.1f} | {rx.alpha:.2f} | {rx.k} | {rx.tau:.2f} | "
            f"{rx.rtt_star_ms:.1f} | {rx.colocated_ceiling_ms:.1f} | "
            f"{rx.multi_tenant_capacity_factor:.2f}x | {rx.verdict} |"
        )

    lines.extend([
        "",
        "### 5. Mode B Hardware-Derived `RTT*` Matrix (`K=4`, `alpha=0.80`, `B=1`, analytical simulation)",
        "",
        "| Edge Device / Drafter | Cloud Target | `t_d` (ms) | `t_AR` (ms) | `t_v` (ms) | `RTT*` (ms) | Verdict (`RTT=20 ms`) |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- |",
    ])
    for e_dev, e_mod, c_hw, c_mod in (
        ("m4_max_128gb", "qwen2_5_1_5b", "h200", "llama3_70b"),
        ("rtx_a6000_48gb", "qwen2_5_1_5b", "h200", "llama3_70b"),
        ("m4_max_128gb", "llama3_1_8b", "h200", "llama3_70b"),
        ("m4_max_128gb", "qwen3_32b", "h200", "llama3_70b"),
        ("m4_max_128gb", "qwen2_5_1_5b", "gb200_nvl72_gpu", "llama3_70b"),
    ):
        hw_cfg = replace(
            cal_cfg,
            edge_device=e_dev,
            edge_model=e_mod,
            cloud_hw=c_hw,
            cloud_model=c_mod,
            wan_rtt_ms=20.0,
        )
        rx = evaluate_hardware_rtt_crossover(hw_cfg, seq_len=2048, batch_size=1)
        lines.append(
            f"| `{e_dev}` / `{e_mod}` | `{c_hw}` / `{c_mod}` | {rx.t_d_ms:.2f} | "
            f"{rx.t_ar_ms:.2f} | {rx.t_v_ms:.2f} | {rx.rtt_star_ms:.1f} | {rx.verdict} |"
        )

    lines.extend([
        "",
        "### 6. Mode B Multi-RTT Unified Router vs `always_dsd` (`m4_max_128gb` `qwen2_5_1_5b` -> `h200` `llama3_70b`, `B=16`, analytical simulation)",
        "",
        "| WAN RTT (ms) | `RTT*` (ms) | Path 2 Active | Unified TPOT p99 (ms) | Always-DSD TPOT p99 (ms) | Unified $/1M | Always-DSD $/1M | Leak % |",
        "| ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for rtt_ms in DEFAULT_RTT_GRID_MS:
        rcfg = replace(cal_cfg, wan_rtt_ms=rtt_ms, cloud_batch_size=16)
        u_res = simulate_cascade(turns, rcfg, policy="unified")
        d_res = simulate_cascade(turns, rcfg, policy="always_dsd")
        active = "Yes" if u_res.dsd_enabled_for_rtt else "No"
        lines.append(
            f"| {rtt_ms:.0f} | {u_res.rtt_star_ms:.1f} | {active} | {u_res.tpot_p99_ms:.2f} | "
            f"{d_res.tpot_p99_ms:.2f} | ${u_res.total_usd_per_1m:.4f} | ${d_res.total_usd_per_1m:.4f} | "
            f"{u_res.privacy_leakage_rate*100:.1f}% |"
        )

    lines.extend([
        "",
        "### 7. Multi-Tenant Cloud Capacity Sweep (`arXiv:2606.25091` Prop. 9 proxy, analytical simulation)",
        "",
        "| Batch `B` | `t_AR` (ms) | `t_v` (ms) | Verify Regime | Prop. 9 `(1+Kt_d/t_v)` | Split vs Co-loc | Split vs AR tok/s |",
        "| ---: | ---: | ---: | --- | ---: | ---: | ---: |",
    ])
    for row in sweep_multi_tenant_capacity(cal_cfg, batch_sizes=(1, 4, 16, 32, 64, 128), seq_len=2048):
        lines.append(
            f"| {row.batch_size} | {row.t_ar_ms:.2f} | {row.t_v_ms:.2f} | `{row.verify_regime}` | "
            f"{row.prop9_capacity_factor:.2f}x | {row.split_vs_colocated_factor:.2f}x | "
            f"{row.split_vs_ar_tok_factor:.2f}x |"
        )

    hi_ver = simulate_split_sd_verify(n_trials=verify_trials, block_size=4, vocab_size=8, drafter_quality="high", seed=2026)
    lo_ver = simulate_split_sd_verify(n_trials=verify_trials, block_size=4, vocab_size=8, drafter_quality="low", seed=2027)
    lines.extend([
        "",
        f"### 8. CPU Toy Lossless Rejection Sampling Check (`exact_speculative_verify`, `n_trials={verify_trials}`)",
        "",
        "| Edge Drafter | Mean Overlap `beta` | `tau` Formula | `tau` Empirical | `|err|` | Slot-0 TV vs Target | Bonus Rate |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for v in (hi_ver, lo_ver):
        lines.append(
            f"| `{v.drafter_quality}` quality | {v.mean_overlap_beta:.3f} | {v.tau_formula:.3f} | "
            f"{v.tau_empirical:.3f} | {v.tau_abs_err:.3f} | {v.slot0_tv_distance:.4f} | {v.bonus_rate_empirical:.3f} |"
        )

    return "\n".join(lines)


if __name__ == "__main__":
    print(run_benchmark())
