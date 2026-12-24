"""Chunked prefill and SLO-aware admission control discrete-event simulator.

DISCLAIMER:
    Every latency, throughput, and goodput figure produced by this module is an
    **analytical discrete-event simulation** driven by approximate published
    hardware and model specifications from ``hw_sim.py``. These are NOT physical
    GPU benchmark measurements.

References:
    - Sarathi-Serve (OSDI 2024, arXiv:2403.02310): chunked prefills and
      stall-free hybrid batching under a per-iteration token budget.
    - Orca (OSDI 2022): iteration-level (continuous) batching.
    - DistServe (OSDI 2024, arXiv:2401.09670): TTFT & TPOT goodput metric.
    - Llumnix (OSDI 2024, arXiv:2406.03243): priority/SLO-aware scheduling.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
from typing import Any, Literal, Sequence

import numpy as np

from inference_frontier.hw_sim import (
    COMPUTE_EFFICIENCY,
    HARDWARE_PRESETS,
    KV_BYTES_PER_ELEM,
    MEMORY_EFFICIENCY,
    MODEL_PRESETS,
    WEIGHT_BYTES_PER_PARAM,
    HardwareSpec,
    ModelSpec,
    Precision,
)

PolicyName = Literal["fcfs_unchunked", "sarathi_chunked", "slo_admit_chunked"]
LoadLevel = Literal["low", "medium", "overload"]
TPOTSLOMode = Literal["mean", "p95", "p99", "max"]

_VALID_POLICIES: tuple[PolicyName, ...] = (
    "fcfs_unchunked",
    "sarathi_chunked",
    "slo_admit_chunked",
)
_VALID_TPOT_MODES: tuple[TPOTSLOMode, ...] = ("mean", "p95", "p99", "max")

DEFAULT_HW_KEY = "h200"
DEFAULT_MODEL_KEY = "qwen3_32b"
DEFAULT_PRECISION: Precision = "fp8"
DEFAULT_SLO_TTFT_HIGH_MS = 600.0
DEFAULT_SLO_TTFT_LOW_MS = 1500.0
DEFAULT_SLO_TPOT_MS = 45.0


@dataclass(frozen=True)
class SLORequest:
    """Request record matching the ``traces.py`` schema plus optional SLO fields.

    Duck-typed records exposing ``timestamp_ms``, ``session_id``, ``prefix_hash``,
    ``prompt_tokens``, and ``output_tokens`` (with optional ``priority``,
    ``slo_ttft_ms``, and ``slo_tpot_ms``) are accepted directly by the simulator.
    """

    timestamp_ms: float
    session_id: str
    prefix_hash: str
    prompt_tokens: int
    output_tokens: int
    priority: int = 0
    slo_ttft_ms: float | None = None
    slo_tpot_ms: float | None = None


@dataclass(frozen=True)
class SchedulerConfig:
    """Single-GPU analytical hardware/model and scheduler configuration."""

    hw_key: str = DEFAULT_HW_KEY
    model_key: str = DEFAULT_MODEL_KEY
    precision: Precision = DEFAULT_PRECISION
    token_budget: int = 512
    max_num_seqs: int = 64
    default_slo_ttft_ms: float = DEFAULT_SLO_TTFT_LOW_MS
    default_slo_tpot_ms: float = DEFAULT_SLO_TPOT_MS
    tpot_slo_mode: TPOTSLOMode = "p95"
    kernel_overhead_ms: float = 0.5
    admission_safety_factor: float = 0.95
    kv_cache_capacity_tokens: int | None = None


@dataclass(frozen=True)
class GPUProfile:
    """Derived analytical roofline parameters for a single GPU + model pair."""

    hw: HardwareSpec
    model: ModelSpec
    precision: Precision
    compute_precision_used: str
    native_compute_supported: bool
    weights_gb: float
    active_weights_gb: float
    kv_bytes_per_token: float
    eff_tflops: float
    eff_bw_gbs: float
    max_kv_tokens: int
    fits_in_hbm: bool


@dataclass(frozen=True)
class SchedulingResult:
    """Summary metrics from an analytical discrete-event scheduling simulation."""

    policy: PolicyName
    token_budget: int | None
    hw_key: str
    model_key: str
    precision: Precision
    tpot_slo_mode: TPOTSLOMode
    total_requests: int
    completed_requests: int
    shed_requests: int
    shed_early_requests: int
    shed_expired_requests: int
    good_requests: int
    ttft_met_requests: int
    tpot_met_requests: int
    offered_req_s: float
    total_req_s: float
    goodput_req_s: float
    mean_tpot_goodput_req_s: float
    goodput_pct: float
    shed_pct: float
    ttft_p50_ms: float
    ttft_p99_ms: float
    tpot_p50_ms: float
    tpot_p99_ms: float
    high_prio_goodput_pct: float
    low_prio_goodput_pct: float
    makespan_ms: float
    iterations: int
    peak_decode_batch: int
    peak_kv_tokens: int
    simulation_tag: str = "analytical_discrete_event_simulation"


@dataclass
class _SimReq:
    """Mutable per-request simulation state."""

    req_idx: int
    arrival_ms: float
    session_id: str
    prefix_hash: str
    prompt_tokens: int
    output_tokens: int
    priority: int
    slo_ttft_ms: float
    slo_tpot_ms: float
    prefilled_tokens: int = 0
    generated_tokens: int = 0
    first_token_ms: float | None = None
    last_token_ms: float | None = None
    finish_ms: float | None = None
    shed: bool = False
    shed_reason: str = ""
    tbts_ms: list[float] = field(default_factory=list)

    @property
    def remaining_prefill(self) -> int:
        return self.prompt_tokens - self.prefilled_tokens

    @property
    def remaining_decode(self) -> int:
        return self.output_tokens - self.generated_tokens

    @property
    def deadline_ms(self) -> float:
        return self.arrival_ms + self.slo_ttft_ms

    @property
    def kv_tokens(self) -> int:
        return self.prefilled_tokens + self.generated_tokens


def _resolve_compute_tflops(hw: HardwareSpec, precision: Precision) -> tuple[float, str, bool]:
    if precision == "bf16":
        return hw.bf16_tflops, "bf16", True
    if precision == "fp8":
        if hw.fp8_tflops is not None and hw.fp8_tflops > 0:
            return hw.fp8_tflops, "fp8", True
        return hw.bf16_tflops, "bf16", False
    if precision == "fp4":
        if hw.fp4_tflops is not None and hw.fp4_tflops > 0:
            return hw.fp4_tflops, "fp4", True
        if hw.fp8_tflops is not None and hw.fp8_tflops > 0:
            return hw.fp8_tflops, "fp8", False
        return hw.bf16_tflops, "bf16", False
    raise ValueError(f"Unsupported precision {precision!r}; expected 'bf16', 'fp8', or 'fp4'.")


def build_gpu_profile(
    hw: HardwareSpec | str = DEFAULT_HW_KEY,
    model: ModelSpec | str = DEFAULT_MODEL_KEY,
    precision: Precision = DEFAULT_PRECISION,
    kv_cache_capacity_tokens: int | None = None,
) -> GPUProfile:
    """Derive single-GPU roofline parameters from ``hw_sim`` presets."""
    hw_spec = hw if isinstance(hw, HardwareSpec) else HARDWARE_PRESETS[hw]
    model_spec = model if isinstance(model, ModelSpec) else MODEL_PRESETS[model]
    if precision not in WEIGHT_BYTES_PER_PARAM:
        raise ValueError(f"Unsupported precision {precision!r}.")

    w_bytes = WEIGHT_BYTES_PER_PARAM[precision]
    kv_elem_bytes = KV_BYTES_PER_ELEM[precision]
    weights_gb = model_spec.total_params_b * w_bytes
    active_weights_gb = model_spec.active_params_b * w_bytes
    kv_bytes_per_token = (
        2.0 * model_spec.n_layers * model_spec.n_kv_heads * model_spec.head_dim * kv_elem_bytes
    )

    peak_tflops, compute_prec, native_supported = _resolve_compute_tflops(hw_spec, precision)
    eff_tflops = peak_tflops * COMPUTE_EFFICIENCY
    eff_bw_gbs = hw_spec.hbm_bw_gbs * MEMORY_EFFICIENCY
    fits_in_hbm = weights_gb < hw_spec.hbm_capacity_gb

    if kv_cache_capacity_tokens is not None:
        if kv_cache_capacity_tokens < 0:
            raise ValueError("kv_cache_capacity_tokens must be >= 0")
        max_kv_tokens = kv_cache_capacity_tokens
    elif fits_in_hbm:
        free_kv_bytes = (hw_spec.hbm_capacity_gb - weights_gb) * 1e9
        max_kv_tokens = int(free_kv_bytes // kv_bytes_per_token)
    else:
        max_kv_tokens = 0

    return GPUProfile(
        hw=hw_spec,
        model=model_spec,
        precision=precision,
        compute_precision_used=compute_prec,
        native_compute_supported=native_supported,
        weights_gb=weights_gb,
        active_weights_gb=active_weights_gb,
        kv_bytes_per_token=kv_bytes_per_token,
        eff_tflops=eff_tflops,
        eff_bw_gbs=eff_bw_gbs,
        max_kv_tokens=max_kv_tokens,
        fits_in_hbm=fits_in_hbm,
    )


def estimate_iteration_ms(
    profile: GPUProfile,
    prefill_chunks: Sequence[tuple[int, int]],
    decode_ctx_lens: Sequence[int],
    kernel_overhead_ms: float = 0.5,
) -> float:
    """Estimate duration (ms) of one hybrid prefill+decode iteration via roofline.

    Each element of ``prefill_chunks`` is ``(chunk_len, prior_prefilled_len)``.
    Prior KV cache for each chunked prefill is re-read on every chunk, modeling
    the exact KV re-read overhead discussed in Sarathi-Serve (OSDI 2024).
    Linear weights are read once per iteration and amortized across all tokens.
    """
    n_prefill_tok = sum(c for c, _ in prefill_chunks)
    n_decode_tok = len(decode_ctx_lens)
    total_tok = n_prefill_tok + n_decode_tok
    if total_tok == 0:
        return 0.0

    m = profile.model
    linear_flops = 2.0 * (m.active_params_b * 1e9) * total_tok
    attn_pairs = 0.0
    kv_tok_traffic = 0.0
    for chunk_len, prior_len in prefill_chunks:
        attn_pairs += prior_len * chunk_len + 0.5 * chunk_len * chunk_len
        kv_tok_traffic += prior_len + chunk_len
    for ctx_len in decode_ctx_lens:
        attn_pairs += ctx_len
        kv_tok_traffic += ctx_len

    # 4 FLOPs per (query, key) pair per layer per d_model: QK^T (2) + AV (2).
    # For full unchunked prefill (prior_len=0, chunk_len=S), matches hw_sim's 2*L*S^2*d.
    attn_flops = 4.0 * m.n_layers * m.d_model * attn_pairs
    total_flops = linear_flops + attn_flops

    # Match hw_sim MoE prefill heuristic: large batches touch most routed experts.
    weight_gb = (
        profile.weights_gb
        if (m.is_moe and total_tok >= 128)
        else profile.active_weights_gb
    )
    total_bytes = weight_gb * 1e9 + kv_tok_traffic * profile.kv_bytes_per_token

    t_compute_ms = (total_flops / (profile.eff_tflops * 1e12)) * 1000.0
    t_mem_ms = (total_bytes / (profile.eff_bw_gbs * 1e9)) * 1000.0
    return kernel_overhead_ms + max(t_compute_ms, t_mem_ms)


def _normalize_request(
    req: Any,
    idx: int,
    default_ttft_ms: float,
    default_tpot_ms: float,
) -> _SimReq:
    """Convert an ``SLORequest`` or duck-typed ``traces.py`` record to ``_SimReq``."""
    timestamp_ms = float(req.timestamp_ms)
    session_id = str(req.session_id)
    prefix_hash = str(req.prefix_hash)
    prompt_tokens = int(req.prompt_tokens)
    output_tokens = int(req.output_tokens)
    priority = int(getattr(req, "priority", 0))
    raw_ttft = getattr(req, "slo_ttft_ms", None)
    raw_tpot = getattr(req, "slo_tpot_ms", None)
    slo_ttft_ms = float(default_ttft_ms if raw_ttft is None else raw_ttft)
    slo_tpot_ms = float(default_tpot_ms if raw_tpot is None else raw_tpot)

    if not math.isfinite(timestamp_ms):
        raise ValueError(f"timestamp_ms must be finite, got {timestamp_ms}")
    if prompt_tokens < 1:
        raise ValueError(f"prompt_tokens must be >= 1, got {prompt_tokens}")
    if output_tokens < 1:
        raise ValueError(f"output_tokens must be >= 1, got {output_tokens}")
    if slo_ttft_ms <= 0 or slo_tpot_ms <= 0:
        raise ValueError("SLO thresholds must be > 0")

    return _SimReq(
        req_idx=idx,
        arrival_ms=timestamp_ms,
        session_id=session_id,
        prefix_hash=prefix_hash,
        prompt_tokens=prompt_tokens,
        output_tokens=output_tokens,
        priority=priority,
        slo_ttft_ms=slo_ttft_ms,
        slo_tpot_ms=slo_tpot_ms,
    )


def _percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def _slo_sort_key(sr: _SimReq) -> tuple[int, float, int]:
    return (-sr.priority, sr.deadline_ms, sr.req_idx)


def _predict_ttft_ms(
    profile: GPUProfile,
    req: _SimReq,
    now_ms: float,
    active_prefills: Sequence[_SimReq],
    waiting: Sequence[_SimReq],
    active_decodes: Sequence[_SimReq],
    token_budget: int,
    kernel_overhead_ms: float,
) -> float:
    """Predict TTFT (ms) from current queue backlog without future knowledge.

    Only uses already-queued/in-progress requests that have priority ahead of
    ``req`` and estimates iteration latency from the analytical roofline model.
    """
    key = _slo_sort_key(req)
    ahead_tokens = sum(
        p.remaining_prefill for p in active_prefills if _slo_sort_key(p) <= key
    )
    ahead_tokens += sum(
        w.remaining_prefill for w in waiting if w is not req and _slo_sort_key(w) < key
    )
    total_prefill_tokens = ahead_tokens + req.remaining_prefill

    b_dec = len(active_decodes)
    prefill_cap = max(1, token_budget - b_dec) if token_budget > b_dec else max(1, token_budget // 4)
    decode_ctxs = [d.kv_tokens for d in active_decodes]
    avg_prior = int(np.mean([p.prefilled_tokens for p in active_prefills])) if active_prefills else 0
    est_step_ms = estimate_iteration_ms(
        profile,
        prefill_chunks=[(prefill_cap, avg_prior)],
        decode_ctx_lens=decode_ctxs,
        kernel_overhead_ms=kernel_overhead_ms,
    )
    n_iters = math.ceil(total_prefill_tokens / prefill_cap)
    # Account for one extra decode drain step when the budget is completely full.
    drain_ms = est_step_ms if b_dec >= token_budget else 0.0
    return (now_ms - req.arrival_ms) + drain_ms + n_iters * est_step_ms


def _req_tpot_value(sr: _SimReq, mode: TPOTSLOMode) -> float:
    if not sr.tbts_ms:
        return 0.0
    if mode == "mean":
        return sum(sr.tbts_ms) / len(sr.tbts_ms)
    if mode == "p95":
        return _percentile(sr.tbts_ms, 95)
    if mode == "p99":
        return _percentile(sr.tbts_ms, 99)
    return max(sr.tbts_ms)


def _summarize(
    sim_reqs: Sequence[_SimReq],
    policy: PolicyName,
    token_budget: int | None,
    profile: GPUProfile,
    cfg: SchedulerConfig,
    iterations: int,
    peak_decode_batch: int,
    peak_kv_tokens: int,
) -> SchedulingResult:
    total = len(sim_reqs)
    first_arrival = min(r.arrival_ms for r in sim_reqs)
    last_arrival = max(r.arrival_ms for r in sim_reqs)
    arrival_span_s = max((last_arrival - first_arrival) / 1000.0, 1e-6)
    offered_req_s = total / arrival_span_s

    completed = [r for r in sim_reqs if not r.shed and r.finish_ms is not None]
    shed_early = sum(1 for r in sim_reqs if r.shed and r.shed_reason == "early_admission")
    shed_expired = sum(1 for r in sim_reqs if r.shed and r.shed_reason == "queue_expired")
    shed_total = sum(1 for r in sim_reqs if r.shed)

    last_finish = max((r.finish_ms for r in completed if r.finish_ms is not None), default=last_arrival)
    makespan_ms = max(last_arrival, last_finish) - first_arrival
    makespan_s = max(makespan_ms / 1000.0, 1e-6)

    ttfts = [
        (r.first_token_ms - r.arrival_ms)
        for r in completed
        if r.first_token_ms is not None
    ]
    all_tbts = [tbt for r in completed for tbt in r.tbts_ms]

    ttft_met = 0
    tpot_met = 0
    good = 0
    mean_tpot_good = 0
    hi_total = 0
    hi_good = 0
    lo_total = 0
    lo_good = 0

    for r in sim_reqs:
        is_hi = r.priority > 0
        if is_hi:
            hi_total += 1
        else:
            lo_total += 1
        if r.shed or r.first_token_ms is None or r.finish_ms is None:
            continue
        ok_ttft = (r.first_token_ms - r.arrival_ms) <= r.slo_ttft_ms
        ok_tpot = _req_tpot_value(r, cfg.tpot_slo_mode) <= r.slo_tpot_ms
        ok_tpot_mean = _req_tpot_value(r, "mean") <= r.slo_tpot_ms
        if ok_ttft:
            ttft_met += 1
        if ok_tpot:
            tpot_met += 1
        if ok_ttft and ok_tpot:
            good += 1
            if is_hi:
                hi_good += 1
            else:
                lo_good += 1
        if ok_ttft and ok_tpot_mean:
            mean_tpot_good += 1

    return SchedulingResult(
        policy=policy,
        token_budget=token_budget,
        hw_key=profile.hw.key,
        model_key=profile.model.key,
        precision=profile.precision,
        tpot_slo_mode=cfg.tpot_slo_mode,
        total_requests=total,
        completed_requests=len(completed),
        shed_requests=shed_total,
        shed_early_requests=shed_early,
        shed_expired_requests=shed_expired,
        good_requests=good,
        ttft_met_requests=ttft_met,
        tpot_met_requests=tpot_met,
        offered_req_s=offered_req_s,
        total_req_s=len(completed) / makespan_s,
        goodput_req_s=good / makespan_s,
        mean_tpot_goodput_req_s=mean_tpot_good / makespan_s,
        goodput_pct=(good / total) * 100.0,
        shed_pct=(shed_total / total) * 100.0,
        ttft_p50_ms=_percentile(ttfts, 50),
        ttft_p99_ms=_percentile(ttfts, 99),
        tpot_p50_ms=_percentile(all_tbts, 50),
        tpot_p99_ms=_percentile(all_tbts, 99),
        high_prio_goodput_pct=(hi_good / hi_total * 100.0) if hi_total else 0.0,
        low_prio_goodput_pct=(lo_good / lo_total * 100.0) if lo_total else 0.0,
        makespan_ms=makespan_ms,
        iterations=iterations,
        peak_decode_batch=peak_decode_batch,
        peak_kv_tokens=peak_kv_tokens,
    )


def simulate_slo_scheduling(
    requests: Sequence[Any],
    policy: PolicyName = "slo_admit_chunked",
    config: SchedulerConfig | None = None,
    *,
    token_budget: int | None = None,
) -> SchedulingResult:
    """Run a single-GPU discrete-event continuous batching simulation.

    Policies:
        - ``"fcfs_unchunked"``: Orca-style iteration-level batching executing
          ongoing decodes plus one full unchunked prefill in FCFS order.
        - ``"sarathi_chunked"``: Sarathi-Serve stall-free batching prioritizing
          ongoing decodes and filling leftover ``token_budget`` with chunked
          prefills in FCFS order.
        - ``"slo_admit_chunked"``: Sarathi-style chunked prefill combined with
          priority/EDF ordering, arrival-time TTFT admission control (early
          shedding), and unstarted queue-head expiration shedding.
    """
    if policy not in _VALID_POLICIES:
        raise ValueError(f"Unsupported policy {policy!r}; expected one of {_VALID_POLICIES}")

    cfg = config if config is not None else SchedulerConfig()
    if cfg.tpot_slo_mode not in _VALID_TPOT_MODES:
        raise ValueError(f"Unsupported tpot_slo_mode {cfg.tpot_slo_mode!r}")
    if cfg.max_num_seqs < 1:
        raise ValueError(f"max_num_seqs must be >= 1, got {cfg.max_num_seqs}")
    if cfg.kernel_overhead_ms < 0:
        raise ValueError("kernel_overhead_ms must be >= 0")
    if cfg.admission_safety_factor <= 0:
        raise ValueError("admission_safety_factor must be > 0")

    eff_budget: int | None
    if policy == "fcfs_unchunked":
        eff_budget = None
    else:
        eff_budget = cfg.token_budget if token_budget is None else int(token_budget)
        if eff_budget < 1:
            raise ValueError(f"token_budget must be >= 1, got {eff_budget}")

    profile = build_gpu_profile(
        hw=cfg.hw_key,
        model=cfg.model_key,
        precision=cfg.precision,
        kv_cache_capacity_tokens=cfg.kv_cache_capacity_tokens,
    )
    if not profile.fits_in_hbm:
        raise ValueError(
            f"Model {cfg.model_key!r} ({cfg.precision}, {profile.weights_gb:.1f} GB) "
            f"does not fit in {cfg.hw_key!r} HBM ({profile.hw.hbm_capacity_gb:.1f} GB)."
        )

    if len(requests) == 0:
        return SchedulingResult(
            policy=policy,
            token_budget=eff_budget,
            hw_key=profile.hw.key,
            model_key=profile.model.key,
            precision=profile.precision,
            tpot_slo_mode=cfg.tpot_slo_mode,
            total_requests=0,
            completed_requests=0,
            shed_requests=0,
            shed_early_requests=0,
            shed_expired_requests=0,
            good_requests=0,
            ttft_met_requests=0,
            tpot_met_requests=0,
            offered_req_s=0.0,
            total_req_s=0.0,
            goodput_req_s=0.0,
            mean_tpot_goodput_req_s=0.0,
            goodput_pct=0.0,
            shed_pct=0.0,
            ttft_p50_ms=0.0,
            ttft_p99_ms=0.0,
            tpot_p50_ms=0.0,
            tpot_p99_ms=0.0,
            high_prio_goodput_pct=0.0,
            low_prio_goodput_pct=0.0,
            makespan_ms=0.0,
            iterations=0,
            peak_decode_batch=0,
            peak_kv_tokens=0,
        )

    sim_reqs = [
        _normalize_request(r, i, cfg.default_slo_ttft_ms, cfg.default_slo_tpot_ms)
        for i, r in enumerate(requests)
    ]
    sim_reqs.sort(key=lambda r: (r.arrival_ms, r.req_idx))

    arrivals: deque[_SimReq] = deque(sim_reqs)
    waiting: list[_SimReq] = []
    active_prefills: list[_SimReq] = []
    active_decodes: list[_SimReq] = []

    kv_used = 0
    peak_kv_tokens = 0
    peak_decode_batch = 0
    iterations = 0
    t = arrivals[0].arrival_ms

    def _admit_arrivals(now_ms: float) -> None:
        nonlocal arrivals
        while arrivals and arrivals[0].arrival_ms <= now_ms:
            req = arrivals.popleft()
            if req.prompt_tokens + req.output_tokens > profile.max_kv_tokens:
                req.shed = True
                req.shed_reason = "early_admission"
                continue
            if policy == "slo_admit_chunked":
                assert eff_budget is not None
                pred_ttft = _predict_ttft_ms(
                    profile=profile,
                    req=req,
                    now_ms=now_ms,
                    active_prefills=active_prefills,
                    waiting=waiting,
                    active_decodes=active_decodes,
                    token_budget=eff_budget,
                    kernel_overhead_ms=cfg.kernel_overhead_ms,
                )
                if pred_ttft > req.slo_ttft_ms * cfg.admission_safety_factor:
                    req.shed = True
                    req.shed_reason = "early_admission"
                    continue
            waiting.append(req)

    def _expire_unstarted_waiting(now_ms: float) -> None:
        if policy != "slo_admit_chunked" or not waiting:
            return
        assert eff_budget is not None
        kept: list[_SimReq] = []
        # Check in priority order so higher-priority arrivals count ahead of lower ones.
        waiting.sort(key=_slo_sort_key)
        for req in waiting:
            pred_ttft = _predict_ttft_ms(
                profile=profile,
                req=req,
                now_ms=now_ms,
                active_prefills=active_prefills,
                waiting=kept,
                active_decodes=active_decodes,
                token_budget=eff_budget,
                kernel_overhead_ms=cfg.kernel_overhead_ms,
            )
            if pred_ttft > req.slo_ttft_ms:
                req.shed = True
                req.shed_reason = "queue_expired"
            else:
                kept.append(req)
        waiting[:] = kept

    while arrivals or waiting or active_prefills or active_decodes:
        _admit_arrivals(t)
        if not waiting and not active_prefills and not active_decodes:
            if not arrivals:
                break
            t = arrivals[0].arrival_ms
            _admit_arrivals(t)

        _expire_unstarted_waiting(t)
        if not waiting and not active_prefills and not active_decodes:
            if not arrivals:
                break
            t = arrivals[0].arrival_ms
            continue

        iterations += 1
        # Ongoing decodes run in every iteration (stall-free decoding).
        decode_batch = list(active_decodes)
        if len(decode_batch) > peak_decode_batch:
            peak_decode_batch = len(decode_batch)
        decode_ctxs = [d.kv_tokens for d in decode_batch]

        # Track KV slots for the upcoming iteration.
        kv_headroom = profile.max_kv_tokens - kv_used
        # Reserve 1 KV slot per active decode token emitted in this iteration.
        kv_decode_need = min(len(decode_batch), kv_headroom)
        kv_avail_for_prefill = max(0, kv_headroom - kv_decode_need)

        prefill_ops: list[tuple[_SimReq, int, int]] = []  # (req, chunk_len, prior_len)
        active_seqs_count = len(decode_batch) + len(active_prefills)

        if policy == "fcfs_unchunked":
            if waiting and active_seqs_count < cfg.max_num_seqs:
                cand = waiting[0]
                if cand.prompt_tokens <= kv_avail_for_prefill:
                    waiting.pop(0)
                    active_prefills.append(cand)
                    prefill_ops.append((cand, cand.prompt_tokens, 0))
                    kv_avail_for_prefill -= cand.prompt_tokens
                    kv_used += cand.prompt_tokens
                    active_seqs_count += 1
        else:
            assert eff_budget is not None
            budget_left = max(0, eff_budget - len(decode_batch))
            if policy == "slo_admit_chunked":
                # Allow urgent high-priority prefills to preempt between chunks of
                # lower-priority partial prefills without recomputing materialized KV.
                waiting.sort(key=_slo_sort_key)
                active_prefills.sort(key=_slo_sort_key)

                # Merge heads of active_prefills and waiting by priority/EDF key.
                while budget_left > 0 and kv_avail_for_prefill > 0:
                    best_active = next(
                        (
                            p
                            for p in active_prefills
                            if not any(op_req is p for op_req, _, _ in prefill_ops)
                        ),
                        None,
                    )
                    best_wait = (
                        waiting[0]
                        if (waiting and active_seqs_count < cfg.max_num_seqs)
                        else None
                    )
                    if best_active is None and best_wait is None:
                        break
                    if best_wait is not None and (
                        best_active is None or _slo_sort_key(best_wait) < _slo_sort_key(best_active)
                    ):
                        cand = waiting.pop(0)
                        active_prefills.append(cand)
                        active_seqs_count += 1
                    else:
                        assert best_active is not None
                        cand = best_active
                    chunk = min(cand.remaining_prefill, budget_left, kv_avail_for_prefill)
                    if chunk <= 0:
                        break
                    prefill_ops.append((cand, chunk, cand.prefilled_tokens))
                    budget_left -= chunk
                    kv_avail_for_prefill -= chunk
                    kv_used += chunk
            else:
                # Sarathi-Serve FCFS: continue active partial prefills first, then waiting.
                for p in active_prefills:
                    if budget_left <= 0 or kv_avail_for_prefill <= 0:
                        break
                    chunk = min(p.remaining_prefill, budget_left, kv_avail_for_prefill)
                    if chunk <= 0:
                        continue
                    prefill_ops.append((p, chunk, p.prefilled_tokens))
                    budget_left -= chunk
                    kv_avail_for_prefill -= chunk
                    kv_used += chunk
                while (
                    waiting
                    and budget_left > 0
                    and kv_avail_for_prefill > 0
                    and active_seqs_count < cfg.max_num_seqs
                ):
                    cand = waiting[0]
                    chunk = min(cand.remaining_prefill, budget_left, kv_avail_for_prefill)
                    if chunk <= 0:
                        break
                    waiting.pop(0)
                    active_prefills.append(cand)
                    active_seqs_count += 1
                    prefill_ops.append((cand, chunk, 0))
                    budget_left -= chunk
                    kv_avail_for_prefill -= chunk
                    kv_used += chunk

        prefill_chunks = [(c, prior) for _, c, prior in prefill_ops]
        if not prefill_chunks and not decode_batch:
            # Guard against extreme KV-full edge case where waiting request exceeds free KV.
            if arrivals:
                t = max(t + 1.0, arrivals[0].arrival_ms)
                continue
            break

        step_ms = estimate_iteration_ms(
            profile=profile,
            prefill_chunks=prefill_chunks,
            decode_ctx_lens=decode_ctxs,
            kernel_overhead_ms=cfg.kernel_overhead_ms,
        )
        t += step_ms

        kv_used += len(decode_batch)
        if kv_used > peak_kv_tokens:
            peak_kv_tokens = kv_used

        next_decodes: list[_SimReq] = []
        for d in decode_batch:
            assert d.last_token_ms is not None
            d.tbts_ms.append(t - d.last_token_ms)
            d.last_token_ms = t
            d.generated_tokens += 1
            if d.remaining_decode > 0:
                next_decodes.append(d)
            else:
                d.finish_ms = t
                kv_used -= d.kv_tokens

        finished_prefills: set[int] = set()
        for p, chunk, _ in prefill_ops:
            p.prefilled_tokens += chunk
            if p.remaining_prefill == 0:
                finished_prefills.add(p.req_idx)
                p.first_token_ms = t
                p.last_token_ms = t
                p.generated_tokens = 1
                if p.remaining_decode > 0:
                    next_decodes.append(p)
                else:
                    p.finish_ms = t
                    kv_used -= p.kv_tokens

        if finished_prefills:
            active_prefills = [p for p in active_prefills if p.req_idx not in finished_prefills]
        active_decodes = next_decodes

    return _summarize(
        sim_reqs=sim_reqs,
        policy=policy,
        token_budget=eff_budget,
        profile=profile,
        cfg=cfg,
        iterations=iterations,
        peak_decode_batch=peak_decode_batch,
        peak_kv_tokens=peak_kv_tokens,
    )


def generate_bursty_workload(
    load_level: LoadLevel = "medium",
    *,
    duration_ms: float = 15_000.0,
    seed: int = 2026,
    long_prompt_frac: float = 0.30,
    slo_ttft_high_ms: float = DEFAULT_SLO_TTFT_HIGH_MS,
    slo_ttft_low_ms: float = DEFAULT_SLO_TTFT_LOW_MS,
    slo_tpot_ms: float = DEFAULT_SLO_TPOT_MS,
) -> list[SLORequest]:
    """Generate a deterministic bursty mixed short/long prompt workload.

    Arrivals follow a two-state bursty Poisson/MMBP process (quiet baseline
    punctuated by sharp traffic bursts) with ~70% short interactive requests
    (``priority=1``) and ~30% long-context requests (``priority=0``).
    """
    if load_level == "low":
        mean_rps = 2.0
    elif load_level == "medium":
        mean_rps = 6.0
    elif load_level == "overload":
        mean_rps = 17.0
    else:
        raise ValueError(f"Unsupported load_level {load_level!r}; expected low/medium/overload")

    if duration_ms <= 0:
        raise ValueError("duration_ms must be > 0")
    if not (0.0 <= long_prompt_frac <= 1.0):
        raise ValueError("long_prompt_frac must be in [0, 1]")

    rng = np.random.default_rng(seed)
    # 20% of time in 3x burst mode -> weighted avg rate = 0.8*r_q + 0.2*(3*r_q) = 1.4*r_q.
    quiet_rps = mean_rps / 1.4
    burst_rps = 3.0 * quiet_rps

    burst_windows = [
        (0.15 * duration_ms, 0.25 * duration_ms),
        (0.50 * duration_ms, 0.60 * duration_ms),
    ]

    def _in_burst(ms: float) -> bool:
        return any(lo <= ms < hi for lo, hi in burst_windows)

    requests: list[SLORequest] = []
    t = 0.0
    num_sessions = 16
    while True:
        rate_ms = (burst_rps if _in_burst(t) else quiet_rps) / 1000.0
        dt = float(rng.exponential(1.0 / rate_ms))
        t += dt
        if t > duration_ms:
            break

        is_long = bool(rng.random() < long_prompt_frac)
        sess_id = f"sess_{int(rng.integers(0, num_sessions)):02d}"
        prefix_hash = f"pfx_{int(rng.integers(0, 8)):02d}"
        if is_long:
            prompt_tokens = int(rng.choice([2048, 3072, 4096, 6144], p=[0.25, 0.25, 0.35, 0.15]))
            output_tokens = int(rng.integers(48, 97))
            priority = 0
            slo_ttft = slo_ttft_low_ms
        else:
            prompt_tokens = int(rng.integers(128, 513))
            output_tokens = int(rng.integers(32, 81))
            priority = 1
            slo_ttft = slo_ttft_high_ms

        requests.append(
            SLORequest(
                timestamp_ms=t,
                session_id=sess_id,
                prefix_hash=prefix_hash,
                prompt_tokens=prompt_tokens,
                output_tokens=output_tokens,
                priority=priority,
                slo_ttft_ms=slo_ttft,
                slo_tpot_ms=slo_tpot_ms,
            )
        )

    return requests


def _policy_label(res: SchedulingResult) -> str:
    if res.policy == "fcfs_unchunked":
        return "FCFS Unchunked"
    if res.policy == "sarathi_chunked":
        return f"Sarathi Chunked (B={res.token_budget})"
    return f"SLO Admit + Chunked (B={res.token_budget})"


def _format_results_table(results: Sequence[SchedulingResult]) -> str:
    lines = [
        "| Policy | Total req/s | Goodput req/s | Goodput % | TTFT p50 (ms) | TTFT p99 (ms) | TPOT p50 (ms) | TPOT p99 (ms) | Shed % | Hi-Prio Good % | Lo-Prio Good % |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        lines.append(
            f"| {_policy_label(r)} "
            f"| {r.total_req_s:.2f} "
            f"| {r.goodput_req_s:.2f} "
            f"| {r.goodput_pct:.1f}% "
            f"| {r.ttft_p50_ms:.1f} "
            f"| {r.ttft_p99_ms:.1f} "
            f"| {r.tpot_p50_ms:.1f} "
            f"| {r.tpot_p99_ms:.1f} "
            f"| {r.shed_pct:.1f}% "
            f"| {r.high_prio_goodput_pct:.1f}% "
            f"| {r.low_prio_goodput_pct:.1f}% |"
        )
    return "\n".join(lines)


def run_benchmark(
    *,
    hw_key: str = DEFAULT_HW_KEY,
    model_key: str = DEFAULT_MODEL_KEY,
    precision: Precision = DEFAULT_PRECISION,
    duration_ms: float = 15_000.0,
    seed: int = 2026,
) -> str:
    """Run the SLO scheduling benchmark across load levels and return markdown.

    Calls ``torch.set_num_threads(1)`` to respect CPU-only VM constraints.
    All numbers are **analytical discrete-event simulation, not hardware measurement**.
    """
    import torch

    torch.set_num_threads(1)

    profile = build_gpu_profile(hw=hw_key, model=model_key, precision=precision)
    cfg = SchedulerConfig(hw_key=hw_key, model_key=model_key, precision=precision)

    sections: list[str] = [
        "# Chunked Prefill & SLO-Aware Admission Control Benchmark",
        "",
        "> **Disclaimer:** Analytical discrete-event simulation, not hardware measurement. "
        f"Profiled analytically from `hw_sim` specs for `{profile.model.label}` (`{precision}`) "
        f"on 1x `{profile.hw.label}` (weights `{profile.weights_gb:.1f} GB`, "
        f"KV capacity `{profile.max_kv_tokens:,}` tokens, "
        f"eff `{profile.eff_tflops:.1f} TFLOPS` / `{profile.eff_bw_gbs:.1f} GB/s`, "
        f"kernel overhead `{cfg.kernel_overhead_ms:.1f} ms`/iter).",
        "",
        f"Goodput definition: completed request meeting both `TTFT <= req.slo_ttft_ms` "
        f"(short/hi-prio `{DEFAULT_SLO_TTFT_HIGH_MS:.0f} ms`, long/lo-prio `{DEFAULT_SLO_TTFT_LOW_MS:.0f} ms`) "
        f"and per-request `{cfg.tpot_slo_mode}` TBT `<= {DEFAULT_SLO_TPOT_MS:.0f} ms`. "
        "Table `TPOT p50/p99` reports per-token decode inter-token latency (TBT).",
        "",
    ]

    overload_results: list[SchedulingResult] = []
    for load_level in ("low", "medium", "overload"):
        workload = generate_bursty_workload(
            load_level=load_level,
            duration_ms=duration_ms,
            seed=seed,
        )
        avg_prompt = float(np.mean([r.prompt_tokens for r in workload]))
        offered_tok_s = sum(r.prompt_tokens for r in workload) / (duration_ms / 1000.0)
        offered_rps = len(workload) / (duration_ms / 1000.0)

        results = [
            simulate_slo_scheduling(workload, policy="fcfs_unchunked", config=cfg),
            simulate_slo_scheduling(workload, policy="sarathi_chunked", config=cfg, token_budget=256),
            simulate_slo_scheduling(workload, policy="sarathi_chunked", config=cfg, token_budget=512),
            simulate_slo_scheduling(workload, policy="sarathi_chunked", config=cfg, token_budget=1024),
            simulate_slo_scheduling(workload, policy="slo_admit_chunked", config=cfg, token_budget=512),
        ]
        if load_level == "overload":
            overload_results = results

        sections.append(
            f"## Load: `{load_level}` ({len(workload)} requests over {duration_ms / 1000.0:.0f}s, "
            f"~{offered_rps:.2f} req/s offered, avg prompt {avg_prompt:.0f} tok, "
            f"~{offered_tok_s:,.0f} prefill tok/s)"
        )
        sections.append("")
        sections.append(_format_results_table(results))
        sections.append("")

    # Compact GPU-hour efficiency comparison derived directly from overload goodput.
    fcfs_ov = overload_results[0]
    sar_ov = overload_results[2]
    slo_ov = overload_results[4]

    sections.append("## Overload Goodput Efficiency (GPU-hours per 10,000 Goodput Requests)")
    sections.append("")
    sections.append("| Policy | Goodput req/s | GPU-hr / 10k good req | Relative GPUs Needed (vs. FCFS) |")
    sections.append("|---|---:|---:|---:|")
    for r in (fcfs_ov, sar_ov, slo_ov):
        gpu_hr_str = f"{(10_000.0 / (r.goodput_req_s * 3600.0)):.3f}" if r.goodput_req_s > 0 else "inf"
        if r.goodput_req_s > 0 and fcfs_ov.goodput_req_s > 0:
            rel_str = f"{fcfs_ov.goodput_req_s / r.goodput_req_s:.2f}x"
        elif r.goodput_req_s > 0:
            rel_str = "n/a (FCFS=0)"
        else:
            rel_str = "inf"
        sections.append(
            f"| {_policy_label(r)} | {r.goodput_req_s:.2f} | {gpu_hr_str} | {rel_str} |"
        )
    sections.append("")
    return "\n".join(sections)


if __name__ == "__main__":
    print(run_benchmark())
