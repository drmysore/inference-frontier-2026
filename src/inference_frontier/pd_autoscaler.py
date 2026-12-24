"""Trace-driven SLO-Goodput autoscaler and dynamic P:D pool rebalancer.

Composes:
  - ``traces.py``: ``TraceRecord``, ``generate_bursty_trace``, ``load_trace``,
    ``summarize_trace`` (plus token-id helpers).
  - ``pd_scheduler.py``: ``RadixPrefixCache``, ``Request``,
    ``_build_request_tokens`` (with per-worker radix caches and optional
    host-DRAM backing store).
  - ``slo_scheduler.py``: ``SLORequest``, ``SchedulerConfig``,
    ``build_gpu_profile``, ``TPOTSLOMode``, ``_req_tpot_value``.
  - ``cost_model.py``: ``HARDWARE_COST_META`` for cloud $/GPU-hr pricing
    (including heterogeneous P/D pools and elastic scale-to-off billing).
  - ``kv_transfer.py``: ``TRANSPORT_PRESETS``, ``simulate_kv_transfer`` for
    P->D RDMA transfer latency, live KV migration, and host-DRAM reload cost.

DISCLAIMER:
    Every latency, throughput, goodput, and cost figure produced by this module
    is an **analytical simulation, not hardware measurement**, derived from
    approximate published specifications and first-order queueing/transfer
    models.

References (as cited in docs/research/inference_innovations.md):
    - DistServe (OSDI 2024, arXiv:2401.09670): disaggregated P/D & goodput.
    - Splitwise (ISCA 2024, arXiv:2311.18677): split prefill/decode pools.
    - TaiChi (arXiv:2508.01989): hybrid colocated-overflow / latency shifting.
    - Workload-Router-Pool Architecture (arXiv:2603.21354, provisional
      preprint): two-pool P/D cost & rebalancing theory.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
import math
import platform
from typing import Any, Literal

import numpy as np
import torch

from inference_frontier.cost_model import HARDWARE_COST_META
from inference_frontier.hw_sim import Precision
from inference_frontier.kv_transfer import (
    TRANSPORT_PRESETS,
    TransportSpec,
    simulate_kv_transfer,
)
from inference_frontier.pd_scheduler import (
    RadixPrefixCache,
    Request,
    _build_request_tokens,
)
from inference_frontier.slo_scheduler import (
    DEFAULT_HW_KEY,
    DEFAULT_MODEL_KEY,
    DEFAULT_PRECISION,
    DEFAULT_SLO_TPOT_MS,
    DEFAULT_SLO_TTFT_LOW_MS,
    SLORequest,
    TPOTSLOMode,
    _req_tpot_value,
    build_gpu_profile,
)
from inference_frontier.traces import (
    TraceRecord,
    _gen_token_ids,
    _stable_seed,
    generate_bursty_trace,
    summarize_trace,
)

SIMULATION_TAG = "analytical_pd_autoscaler_simulation"

AutoscalerPolicy = Literal["static", "colocated_rr", "naive", "mpc", "oracle"]
WorkerRole = Literal["prefill", "decode", "colocated", "off"]
WorkerState = Literal[
    "active",
    "draining_to_d",
    "draining_to_p",
    "draining_to_off",
    "warming_p",
    "warming_d",
    "off",
]

_VALID_POLICIES: tuple[AutoscalerPolicy, ...] = (
    "static",
    "colocated_rr",
    "naive",
    "mpc",
    "oracle",
)
_DRAINING_STATES: frozenset[WorkerState] = frozenset(
    ("draining_to_d", "draining_to_p", "draining_to_off")
)
_WARMING_STATES: frozenset[WorkerState] = frozenset(("warming_p", "warming_d"))


@dataclass(frozen=True)
class AutoscalerRequest:
    """Unified request schema compatible with ``TraceRecord`` and ``SLORequest``."""

    timestamp_ms: float
    session_id: str
    prefix_hash: str
    prompt_tokens: int
    output_tokens: int
    priority: int = 0
    slo_ttft_ms: float | None = None
    slo_tpot_ms: float | None = None
    shared_prefix_tokens: int | None = None
    phase: str = ""
    token_ids: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        if not math.isfinite(self.timestamp_ms) or self.timestamp_ms < 0.0:
            raise ValueError(f"timestamp_ms must be finite and >= 0, got {self.timestamp_ms}")
        if self.prompt_tokens < 1:
            raise ValueError(f"prompt_tokens must be >= 1, got {self.prompt_tokens}")
        if self.output_tokens < 1:
            raise ValueError(f"output_tokens must be >= 1, got {self.output_tokens}")
        if self.slo_ttft_ms is not None and self.slo_ttft_ms <= 0.0:
            raise ValueError(f"slo_ttft_ms must be > 0, got {self.slo_ttft_ms}")
        if self.slo_tpot_ms is not None and self.slo_tpot_ms <= 0.0:
            raise ValueError(f"slo_tpot_ms must be > 0, got {self.slo_tpot_ms}")
        if self.shared_prefix_tokens is not None and self.shared_prefix_tokens < 0:
            raise ValueError("shared_prefix_tokens must be >= 0")
        if self.token_ids is not None and len(self.token_ids) != self.prompt_tokens:
            raise ValueError("len(token_ids) must equal prompt_tokens")


@dataclass(frozen=True)
class PhaseSpec:
    """Specification for one synthetic traffic phase generated via ``traces.generate_bursty_trace``."""

    name: str
    num_requests: int
    mean_arrival_rate_rps: float
    burst_rate_multiplier: float
    prompt_log_mean: float
    prompt_log_sigma: float
    output_log_mean: float
    output_log_sigma: float
    min_prompt_tokens: int
    max_prompt_tokens: int
    min_output_tokens: int
    max_output_tokens: int
    num_tenants: int
    num_shared_prefixes: int
    shared_prefix_prob: float
    shared_prefix_tokens: int | None
    slo_ttft_ms: float
    slo_tpot_ms: float
    burst_mean_stay_reqs: float = 16.0
    idle_mean_stay_reqs: float = 8.0


# 4-phase diurnal + agentic trace (1,000 requests total):
# Cold RAG -> Multi-turn Agent -> Long Reasoning -> Low-traffic Trough.
DEFAULT_PHASES: tuple[PhaseSpec, ...] = (
    PhaseSpec(
        name="cold_rag",
        num_requests=250,
        mean_arrival_rate_rps=7.0,
        burst_rate_multiplier=2.5,
        prompt_log_mean=9.55,
        prompt_log_sigma=0.25,
        output_log_mean=5.10,
        output_log_sigma=0.25,
        min_prompt_tokens=8192,
        max_prompt_tokens=24576,
        min_output_tokens=96,
        max_output_tokens=320,
        num_tenants=24,
        num_shared_prefixes=0,
        shared_prefix_prob=0.0,
        shared_prefix_tokens=0,
        slo_ttft_ms=1800.0,
        slo_tpot_ms=45.0,
    ),
    PhaseSpec(
        name="multiturn_agent",
        num_requests=250,
        mean_arrival_rate_rps=10.0,
        burst_rate_multiplier=2.5,
        prompt_log_mean=7.70,
        prompt_log_sigma=0.30,
        output_log_mean=5.75,
        output_log_sigma=0.25,
        min_prompt_tokens=1024,
        max_prompt_tokens=4096,
        min_output_tokens=192,
        max_output_tokens=512,
        num_tenants=16,
        num_shared_prefixes=4,
        shared_prefix_prob=0.85,
        shared_prefix_tokens=1536,
        slo_ttft_ms=1200.0,
        slo_tpot_ms=45.0,
    ),
    PhaseSpec(
        name="long_reasoning",
        num_requests=300,
        mean_arrival_rate_rps=4.5,
        burst_rate_multiplier=2.0,
        prompt_log_mean=8.20,
        prompt_log_sigma=0.25,
        output_log_mean=7.30,
        output_log_sigma=0.25,
        min_prompt_tokens=2048,
        max_prompt_tokens=6144,
        min_output_tokens=768,
        max_output_tokens=2560,
        num_tenants=16,
        num_shared_prefixes=4,
        shared_prefix_prob=0.85,
        shared_prefix_tokens=2048,
        slo_ttft_ms=1500.0,
        slo_tpot_ms=45.0,
    ),
    PhaseSpec(
        name="low_trough",
        num_requests=200,
        mean_arrival_rate_rps=1.2,
        burst_rate_multiplier=1.5,
        prompt_log_mean=7.40,
        prompt_log_sigma=0.35,
        output_log_mean=4.80,
        output_log_sigma=0.35,
        min_prompt_tokens=512,
        max_prompt_tokens=4096,
        min_output_tokens=64,
        max_output_tokens=256,
        num_tenants=16,
        num_shared_prefixes=4,
        shared_prefix_prob=0.80,
        shared_prefix_tokens=1024,
        slo_ttft_ms=1200.0,
        slo_tpot_ms=45.0,
    ),
)


@dataclass(frozen=True)
class AutoscalerConfig:
    """Configuration for trace-driven P:D pool autoscaling simulation."""

    policy: AutoscalerPolicy = "mpc"
    initial_prefill_workers: int = 4
    initial_decode_workers: int = 4
    min_workers: int = 8
    max_workers: int = 8
    min_prefill_workers: int = 1
    min_decode_workers: int = 1
    prefill_hw_key: str = DEFAULT_HW_KEY
    decode_hw_key: str = DEFAULT_HW_KEY
    model_key: str = DEFAULT_MODEL_KEY
    precision: Precision = DEFAULT_PRECISION
    transport_key: str = "ib_400g"
    dram_reload_transport_key: str = "pcie_gen5_x16"
    kv_format_key: str = "fp16"
    max_cache_tokens: int = 65536
    host_dram_cache_tokens: int = 262144
    prefill_tokens_per_ms: float = 32.0
    prefill_chunk_tokens: int = 512
    decode_step_ms: float = 12.0
    decode_batch_slope_ms: float = 0.6
    decode_max_batch: int = 64
    kv_bytes_per_token_mb: float = 0.08
    default_slo_ttft_ms: float = DEFAULT_SLO_TTFT_LOW_MS
    default_slo_tpot_ms: float = DEFAULT_SLO_TPOT_MS
    tpot_slo_mode: TPOTSLOMode = "p95"
    control_interval_ms: float = 500.0
    window_ms: float = 4000.0
    horizon_ms: float = 8000.0
    cooldown_ms: float = 5000.0
    hysteresis_margin: float = 0.08
    target_utilization: float = 0.78
    role_flip_warmup_ms: float = 250.0
    scale_up_warmup_ms: float = 1500.0
    warm_cache_persistence: bool = False
    live_kv_migration: bool = False
    enable_hybrid_overflow: bool = False
    overflow_prefill_threshold_ms: float = 400.0
    overflow_decode_batch_frac: float = 0.85
    max_concurrent_transitions: int = 1
    cache_eviction_penalty_weight: float = 1.0
    shared_prefix_ratio: float = 0.75
    oracle_phase_splits: tuple[tuple[str, int, int], ...] | None = None
    post_flip_window_ms: float = 5000.0

    def __post_init__(self) -> None:
        if self.policy not in _VALID_POLICIES:
            raise ValueError(f"Unsupported policy {self.policy!r}; expected one of {_VALID_POLICIES}")
        if self.initial_prefill_workers < 1 or self.initial_decode_workers < 1:
            raise ValueError("initial worker counts must be >= 1")
        init_total = self.initial_prefill_workers + self.initial_decode_workers
        if self.min_workers < self.min_prefill_workers + self.min_decode_workers:
            raise ValueError("min_workers must be >= min_prefill_workers + min_decode_workers")
        if self.max_workers < self.min_workers:
            raise ValueError("max_workers must be >= min_workers")
        if not (self.min_workers <= init_total <= self.max_workers):
            raise ValueError("initial total workers must lie in [min_workers, max_workers]")
        if self.min_prefill_workers < 1 or self.min_decode_workers < 1:
            raise ValueError("min_prefill_workers and min_decode_workers must be >= 1")
        if self.prefill_hw_key not in HARDWARE_COST_META:
            raise KeyError(f"Unknown prefill_hw_key {self.prefill_hw_key!r}")
        if self.decode_hw_key not in HARDWARE_COST_META:
            raise KeyError(f"Unknown decode_hw_key {self.decode_hw_key!r}")
        if self.transport_key not in TRANSPORT_PRESETS:
            raise KeyError(f"Unknown transport_key {self.transport_key!r}")
        if self.dram_reload_transport_key not in TRANSPORT_PRESETS:
            raise KeyError(f"Unknown dram_reload_transport_key {self.dram_reload_transport_key!r}")
        if self.prefill_tokens_per_ms <= 0 or self.prefill_chunk_tokens < 1:
            raise ValueError("prefill throughput and chunk size must be positive")
        if self.decode_step_ms <= 0 or self.decode_batch_slope_ms < 0 or self.decode_max_batch < 1:
            raise ValueError("invalid decode parameters")
        if self.kv_bytes_per_token_mb < 0.0:
            raise ValueError("kv_bytes_per_token_mb must be >= 0")
        if self.control_interval_ms <= 0 or self.window_ms <= 0 or self.horizon_ms <= 0:
            raise ValueError("controller intervals/windows/horizon must be > 0")
        if self.cooldown_ms < 0 or self.role_flip_warmup_ms < 0 or self.scale_up_warmup_ms < 0:
            raise ValueError("cooldown and warmup durations must be >= 0")
        if not (0.0 < self.target_utilization <= 1.0):
            raise ValueError("target_utilization must be in (0, 1]")
        if self.hysteresis_margin < 0.0:
            raise ValueError("hysteresis_margin must be >= 0")
        if self.max_concurrent_transitions < 1:
            raise ValueError("max_concurrent_transitions must be >= 1")
        if not (0.0 < self.overflow_decode_batch_frac <= 1.0):
            raise ValueError("overflow_decode_batch_frac must be in (0, 1]")
        if self.overflow_prefill_threshold_ms < 0.0:
            raise ValueError("overflow_prefill_threshold_ms must be >= 0")
        if self.post_flip_window_ms <= 0.0:
            raise ValueError("post_flip_window_ms must be > 0")


@dataclass(frozen=True)
class RoleTransitionEvent:
    """Audit record emitted for each dynamic worker flip or elastic scaling event."""

    time_ms: float
    worker_id: int
    from_role: WorkerRole
    to_role: WorkerRole
    reason: str
    drain_ms: float
    warmup_ms: float
    evicted_cache_tokens: int
    migrated_requests: int


@dataclass(frozen=True)
class AutoscalerResult:
    """Summary metrics from an analytical P:D autoscaling discrete-event simulation."""

    label: str
    policy: AutoscalerPolicy
    total_requests: int
    completed_requests: int
    dropped_requests: int
    stuck_requests: int
    good_requests: int
    ttft_met_requests: int
    tpot_met_requests: int
    joint_slo_pct: float
    goodput_req_s: float
    total_cost_usd: float
    goodput_per_dollar: float
    ttft_p50_ms: float
    ttft_p99_ms: float
    tpot_p50_ms: float
    tpot_p99_ms: float
    makespan_ms: float
    prefix_hit_rate: float
    dram_reload_hit_rate: float
    evicted_cache_tokens_on_flip: int
    total_cache_evictions: int
    flip_count: int
    scale_up_count: int
    scale_down_count: int
    migrated_requests: int
    overflow_prefill_requests: int
    overflow_decode_requests: int
    total_billed_gpu_seconds: float
    active_busy_gpu_seconds: float
    idle_active_gpu_seconds: float
    drain_gpu_seconds: float
    warmup_gpu_seconds: float
    off_gpu_seconds: float
    post_flip_hit_dip: float
    mean_kv_transfer_ms: float
    mean_dram_reload_ms: float
    transitions: tuple[RoleTransitionEvent, ...]
    phase_metrics: dict[str, dict[str, float]]
    simulation_tag: str = SIMULATION_TAG


@dataclass
class _InFlightReq:
    req_idx: int
    req: AutoscalerRequest
    token_ids: tuple[int, ...]
    slo_ttft_ms: float
    slo_tpot_ms: float
    remaining_prefill: int = 0
    remaining_output: int = 0
    prefill_started: bool = False
    prefill_worker_id: int | None = None
    decode_worker_id: int | None = None
    matched_hbm_tokens: int = 0
    matched_dram_tokens: int = 0
    dram_reload_ms: float = 0.0
    kv_transfer_ms: float = 0.0
    prefill_done_ms: float | None = None
    first_token_ms: float | None = None
    last_token_ms: float | None = None
    finish_ms: float | None = None
    overflow_prefill: bool = False
    overflow_decode: bool = False
    migrated: bool = False
    tbts_ms: list[float] = field(default_factory=list)


@dataclass
class _Worker:
    worker_id: int
    role: WorkerRole
    state: WorkerState
    cache: RadixPrefixCache
    prefill_q: deque[_InFlightReq] = field(default_factory=deque)
    active_prefill: _InFlightReq | None = None
    prefill_busy_until_ms: float = math.inf
    decode_wait: deque[_InFlightReq] = field(default_factory=deque)
    active_decode: list[_InFlightReq] = field(default_factory=list)
    decode_busy_until_ms: float = math.inf
    decode_step_batch: list[_InFlightReq] = field(default_factory=list)
    incoming_xfer_count: int = 0
    rdma_free_at_ms: float = 0.0
    state_ready_ms: float = math.inf
    drain_started_ms: float | None = None
    pending_target_role: WorkerRole | None = None
    pending_reason: str = ""
    pending_evicted_tokens: int = 0
    pending_migrated_reqs: int = 0
    last_was_prefill: bool = False
    total_query_tokens: int = 0
    total_matched_tokens: int = 0
    total_evictions: int = 0

    @property
    def in_flight_prefill_count(self) -> int:
        return len(self.prefill_q) + (1 if self.active_prefill is not None else 0)

    @property
    def in_flight_decode_count(self) -> int:
        return len(self.active_decode) + len(self.decode_wait) + self.incoming_xfer_count

    @property
    def has_in_flight(self) -> bool:
        return self.in_flight_prefill_count > 0 or self.in_flight_decode_count > 0

    @property
    def prefill_backlog_tokens(self) -> int:
        total = self.active_prefill.remaining_prefill if self.active_prefill is not None else 0
        for r in self.prefill_q:
            total += r.remaining_prefill if r.prefill_started else r.req.prompt_tokens
        return total

    @property
    def decode_backlog_tokens(self) -> int:
        return sum(r.remaining_output for r in self.active_decode) + sum(
            r.remaining_output for r in self.decode_wait
        )

    @property
    def is_busy(self) -> bool:
        return self.active_prefill is not None or bool(self.decode_step_batch)


@dataclass(frozen=True)
class _TransferEvent:
    ready_ms: float
    req: _InFlightReq
    target_worker_id: int
    is_migration: bool


def ideal_pd_split_for_regime(
    uncached_prompt_tokens: float,
    output_tokens: float,
    *,
    total_gpus: int = 8,
    prefill_tokens_per_ms: float = 32.0,
    decode_step_ms: float = 12.0,
    decode_batch_slope_ms: float = 0.6,
    decode_ref_batch: int = 16,
) -> dict[str, float]:
    """Compute first-order P/D load and ideal GPU share matching Idea 8 math."""
    if total_gpus < 2:
        raise ValueError("total_gpus must be >= 2")
    if uncached_prompt_tokens < 0.0 or output_tokens < 0.0:
        raise ValueError("token counts must be >= 0")
    mu_d = decode_ref_batch / (decode_step_ms + decode_batch_slope_ms * decode_ref_batch)
    p_load_ms = uncached_prompt_tokens / prefill_tokens_per_ms
    d_load_ms = output_tokens / mu_d
    total_ms = p_load_ms + d_load_ms
    p_share = (p_load_ms / total_ms) if total_ms > 0.0 else 0.5
    p_gpus_cont = p_share * total_gpus
    d_gpus_cont = total_gpus - p_gpus_cont
    p_gpus_int = max(1, min(total_gpus - 1, int(round(p_gpus_cont))))
    return {
        "mu_p_tok_ms": prefill_tokens_per_ms,
        "mu_d_tok_ms": mu_d,
        "p_load_ms": p_load_ms,
        "d_load_ms": d_load_ms,
        "p_share": p_share,
        "p_gpus_cont": p_gpus_cont,
        "d_gpus_cont": d_gpus_cont,
        "p_gpus_int": float(p_gpus_int),
        "d_gpus_int": float(total_gpus - p_gpus_int),
    }


def estimate_transport_transfer_ms(
    kv_size_mb: float,
    transport_key: str = "ib_400g",
    *,
    single_hop: bool = False,
) -> float:
    """Estimate KV transfer latency (ms) reusing ``kv_transfer.TRANSPORT_PRESETS``."""
    if kv_size_mb <= 0.0:
        return 0.0
    spec: TransportSpec = TRANSPORT_PRESETS[transport_key]
    chunks = max(1, math.ceil(kv_size_mb / spec.max_chunk_mb))
    handshake_ms = spec.handshake_us / 1000.0
    stages = (
        ((spec.effective_bw_gbs, spec.per_chunk_overhead_us),)
        if single_hop
        else spec.stages
    )
    transfer_ms = sum(
        ((kv_size_mb / 1e3) / bw_gbs) * 1000.0 + (chunks * ov_us) / 1000.0
        for bw_gbs, ov_us in stages
    )
    return handshake_ms + transfer_ms


def _build_token_ids(
    req_idx: int,
    req: AutoscalerRequest,
    shared_prefix_ratio: float,
) -> tuple[int, ...]:
    if req.token_ids is not None:
        return req.token_ids
    if req.shared_prefix_tokens is not None and req.prefix_hash != "":
        shared_len = min(req.prompt_tokens, req.shared_prefix_tokens)
        suffix_len = req.prompt_tokens - shared_len
        prefix = _gen_token_ids(
            _stable_seed("prefix", req.prefix_hash),
            shared_len,
            vocab_offset=1_000_000,
        )
        suffix = _gen_token_ids(
            _stable_seed("suffix", req.session_id, req_idx),
            suffix_len,
            vocab_offset=100,
        )
        return tuple(prefix + suffix)
    pd_req = Request(
        req_id=req_idx,
        arrival_ms=req.timestamp_ms,
        prompt_tokens=req.prompt_tokens,
        output_tokens=req.output_tokens,
        shared_prefix_id=req.prefix_hash if req.prefix_hash != "" else None,
    )
    return _build_request_tokens(pd_req, shared_prefix_ratio=shared_prefix_ratio)


def materialize_token_ids(
    requests: Sequence[AutoscalerRequest],
    *,
    shared_prefix_ratio: float = 0.75,
) -> list[AutoscalerRequest]:
    """Attach deterministic ``token_ids`` once so multi-policy sweeps avoid regenerating them."""
    return [
        r
        if r.token_ids is not None
        else AutoscalerRequest(
            timestamp_ms=r.timestamp_ms,
            session_id=r.session_id,
            prefix_hash=r.prefix_hash,
            prompt_tokens=r.prompt_tokens,
            output_tokens=r.output_tokens,
            priority=r.priority,
            slo_ttft_ms=r.slo_ttft_ms,
            slo_tpot_ms=r.slo_tpot_ms,
            shared_prefix_tokens=r.shared_prefix_tokens,
            phase=r.phase,
            token_ids=_build_token_ids(i, r, shared_prefix_ratio),
        )
        for i, r in enumerate(requests)
    ]


def generate_multiphase_trace(
    *,
    phases: Sequence[PhaseSpec] = DEFAULT_PHASES,
    seed: int = 2026,
) -> list[AutoscalerRequest]:
    """Generate a deterministic multi-phase bursty trace reusing ``traces.generate_bursty_trace``."""
    out: list[AutoscalerRequest] = []
    offset_ms = 0.0
    for phase_idx, phase in enumerate(phases):
        if phase.num_requests == 0:
            continue
        recs = generate_bursty_trace(
            num_requests=phase.num_requests,
            num_tenants=phase.num_tenants,
            num_shared_prefixes=phase.num_shared_prefixes,
            shared_prefix_prob=phase.shared_prefix_prob,
            arrival_process="mmbp",
            mean_arrival_rate_rps=phase.mean_arrival_rate_rps,
            burst_rate_multiplier=phase.burst_rate_multiplier,
            burst_mean_stay_reqs=phase.burst_mean_stay_reqs,
            idle_mean_stay_reqs=phase.idle_mean_stay_reqs,
            prompt_log_mean=phase.prompt_log_mean,
            prompt_log_sigma=phase.prompt_log_sigma,
            output_log_mean=phase.output_log_mean,
            output_log_sigma=phase.output_log_sigma,
            min_prompt_tokens=phase.min_prompt_tokens,
            max_prompt_tokens=phase.max_prompt_tokens,
            min_output_tokens=phase.min_output_tokens,
            max_output_tokens=phase.max_output_tokens,
            include_expert_ids=False,
            seed=seed + phase_idx * 101,
        )
        for rec in recs:
            prefix_hash = (
                f"{phase.name}:{rec.prefix_hash}" if rec.prefix_hash != "" else ""
            )
            out.append(
                AutoscalerRequest(
                    timestamp_ms=offset_ms + rec.timestamp_ms,
                    session_id=f"{phase.name}:{rec.session_id}",
                    prefix_hash=prefix_hash,
                    prompt_tokens=rec.prompt_tokens,
                    output_tokens=rec.output_tokens,
                    priority=0,
                    slo_ttft_ms=phase.slo_ttft_ms,
                    slo_tpot_ms=phase.slo_tpot_ms,
                    shared_prefix_tokens=phase.shared_prefix_tokens,
                    phase=phase.name,
                )
            )
        mean_iat_ms = 1000.0 / phase.mean_arrival_rate_rps
        offset_ms = out[-1].timestamp_ms + mean_iat_ms
    return out


def trace_records_to_autoscaler_requests(
    records: Sequence[Any],
    *,
    default_slo_ttft_ms: float = DEFAULT_SLO_TTFT_LOW_MS,
    default_slo_tpot_ms: float = DEFAULT_SLO_TPOT_MS,
    shared_prefix_tokens: int | None = None,
    phase: str = "",
) -> list[AutoscalerRequest]:
    """Convert ``TraceRecord`` / ``SLORequest`` / duck-typed records into ``AutoscalerRequest``."""
    out: list[AutoscalerRequest] = []
    for rec in records:
        if isinstance(rec, AutoscalerRequest):
            out.append(rec)
            continue
        raw_ttft = getattr(rec, "slo_ttft_ms", None)
        raw_tpot = getattr(rec, "slo_tpot_ms", None)
        out.append(
            AutoscalerRequest(
                timestamp_ms=float(rec.timestamp_ms),
                session_id=str(rec.session_id),
                prefix_hash=str(rec.prefix_hash),
                prompt_tokens=int(rec.prompt_tokens),
                output_tokens=int(rec.output_tokens),
                priority=int(getattr(rec, "priority", 0)),
                slo_ttft_ms=default_slo_ttft_ms if raw_ttft is None else float(raw_ttft),
                slo_tpot_ms=default_slo_tpot_ms if raw_tpot is None else float(raw_tpot),
                shared_prefix_tokens=shared_prefix_tokens,
                phase=str(getattr(rec, "phase", phase)),
            )
        )
    out.sort(key=lambda r: r.timestamp_ms)
    return out


def compute_oracle_phase_splits(
    requests: Sequence[AutoscalerRequest],
    cfg: AutoscalerConfig,
) -> tuple[tuple[str, int, int], ...]:
    """Compute hindsight per-phase integer (P, D) splits from exact phase demand."""
    phase_order: list[str] = []
    phase_buckets: dict[str, list[AutoscalerRequest]] = {}
    for req in requests:
        pname = req.phase or "all"
        if pname not in phase_buckets:
            phase_order.append(pname)
            phase_buckets[pname] = []
        phase_buckets[pname].append(req)

    # Approximate prefix reuse inside each phase using unique shared prefix hashes.
    splits: list[tuple[str, int, int]] = []
    for pname in phase_order:
        bucket = phase_buckets[pname]
        seen_prefixes: set[str] = set()
        uncached_sum = 0.0
        output_sum = 0.0
        for req in bucket:
            if req.prefix_hash and req.prefix_hash in seen_prefixes:
                if req.shared_prefix_tokens is not None:
                    matched = min(req.prompt_tokens, req.shared_prefix_tokens)
                else:
                    matched = int(req.prompt_tokens * cfg.shared_prefix_ratio)
            else:
                matched = 0
                if req.prefix_hash:
                    seen_prefixes.add(req.prefix_hash)
            uncached_sum += max(1, req.prompt_tokens - matched)
            output_sum += req.output_tokens

        mean_uncached = uncached_sum / len(bucket)
        mean_output = output_sum / len(bucket)
        # Estimate phase arrival rate and choose split maximizing feasibility/SLO ratio.
        span_s = max((bucket[-1].timestamp_ms - bucket[0].timestamp_ms) / 1000.0, 1e-3)
        lam = len(bucket) / span_s
        p_unit_s = mean_uncached / (cfg.prefill_tokens_per_ms * 1000.0)
        ref_b = max(16, int(round(cfg.decode_max_batch * 0.72)))
        mu_d = ref_b / (cfg.decode_step_ms + cfg.decode_batch_slope_ms * ref_b)
        d_unit_s = mean_output / (mu_d * 1000.0)

        need_p = lam * p_unit_s / cfg.target_utilization
        need_d = lam * d_unit_s / cfg.target_utilization
        total_need = need_p + need_d

        if cfg.min_workers < cfg.max_workers:
            ceil_p = max(cfg.min_prefill_workers, int(math.ceil(need_p)))
            ceil_d = max(cfg.min_decode_workers, int(math.ceil(need_d)))
            total_target = max(cfg.min_workers, min(cfg.max_workers, ceil_p + ceil_d))
            if ceil_p + ceil_d <= cfg.max_workers:
                p_gpus = ceil_p
                d_gpus = max(cfg.min_decode_workers, total_target - p_gpus)
            else:
                p_gpus = max(
                    cfg.min_prefill_workers,
                    min(total_target - cfg.min_decode_workers, int(round(total_target * need_p / total_need))),
                )
                d_gpus = max(cfg.min_decode_workers, total_target - p_gpus)
        else:
            total_target = cfg.max_workers
            if total_need > 0.0:
                p_gpus = max(
                    cfg.min_prefill_workers,
                    min(total_target - cfg.min_decode_workers, int(round(total_target * need_p / total_need))),
                )
            else:
                p_gpus = max(cfg.min_prefill_workers, total_target // 2)
            d_gpus = max(cfg.min_decode_workers, total_target - p_gpus)
        if p_gpus + d_gpus > cfg.max_workers:
            p_gpus = max(cfg.min_prefill_workers, cfg.max_workers - d_gpus)
        splits.append((pname, p_gpus, d_gpus))
    return tuple(splits)


def _percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def _slo_attainment_prob(value: float, limit: float, steepness: float = 4.0) -> float:
    if limit <= 0.0:
        return 0.0
    ratio = value / limit
    # Smooth logistic surrogate around ratio = 1.0 (steep drop above SLO).
    x = steepness * (ratio - 1.0)
    if x > 40.0:
        return 0.0
    if x < -40.0:
        return 1.0
    return 1.0 / (1.0 + math.exp(x))


def _retire_cache_tokens(worker: _Worker) -> int:
    evicted = worker.cache.cached_tokens
    worker.total_query_tokens += worker.cache.total_query_tokens
    worker.total_matched_tokens += worker.cache.total_matched_tokens
    worker.total_evictions += worker.cache.evictions
    worker.cache = RadixPrefixCache(max_tokens=worker.cache.max_tokens)
    return evicted


def _sync_worker_cache_stats(worker: _Worker) -> tuple[int, int, int]:
    return (
        worker.total_query_tokens + worker.cache.total_query_tokens,
        worker.total_matched_tokens + worker.cache.total_matched_tokens,
        worker.total_evictions + worker.cache.evictions,
    )


def simulate_pd_autoscaling(
    requests: Sequence[Any],
    config: AutoscalerConfig | None = None,
    *,
    label: str = "",
) -> AutoscalerResult:
    """Run an analytical discrete-event simulation of P:D autoscaling and rebalancing.

    Every latency, throughput, goodput, and cost figure returned is an
    **analytical simulation, not hardware measurement**.
    """
    cfg = config if config is not None else AutoscalerConfig()
    norm_reqs = trace_records_to_autoscaler_requests(
        requests,
        default_slo_ttft_ms=cfg.default_slo_ttft_ms,
        default_slo_tpot_ms=cfg.default_slo_tpot_ms,
    )
    run_label = label or f"{cfg.policy} ({cfg.initial_prefill_workers}P:{cfg.initial_decode_workers}D)"

    if not norm_reqs:
        return AutoscalerResult(
            label=run_label,
            policy=cfg.policy,
            total_requests=0,
            completed_requests=0,
            dropped_requests=0,
            stuck_requests=0,
            good_requests=0,
            ttft_met_requests=0,
            tpot_met_requests=0,
            joint_slo_pct=0.0,
            goodput_req_s=0.0,
            total_cost_usd=0.0,
            goodput_per_dollar=0.0,
            ttft_p50_ms=0.0,
            ttft_p99_ms=0.0,
            tpot_p50_ms=0.0,
            tpot_p99_ms=0.0,
            makespan_ms=0.0,
            prefix_hit_rate=0.0,
            dram_reload_hit_rate=0.0,
            evicted_cache_tokens_on_flip=0,
            total_cache_evictions=0,
            flip_count=0,
            scale_up_count=0,
            scale_down_count=0,
            migrated_requests=0,
            overflow_prefill_requests=0,
            overflow_decode_requests=0,
            total_billed_gpu_seconds=0.0,
            active_busy_gpu_seconds=0.0,
            idle_active_gpu_seconds=0.0,
            drain_gpu_seconds=0.0,
            warmup_gpu_seconds=0.0,
            off_gpu_seconds=0.0,
            post_flip_hit_dip=0.0,
            mean_kv_transfer_ms=0.0,
            mean_dram_reload_ms=0.0,
            transitions=(),
            phase_metrics={},
        )

    c_p_per_s = HARDWARE_COST_META[cfg.prefill_hw_key].cloud_usd_per_hr / 3600.0
    c_d_per_s = HARDWARE_COST_META[cfg.decode_hw_key].cloud_usd_per_hr / 3600.0

    oracle_splits: dict[str, tuple[int, int]] = {}
    if cfg.policy == "oracle":
        split_list = (
            cfg.oracle_phase_splits
            if cfg.oracle_phase_splits is not None
            else compute_oracle_phase_splits(norm_reqs, cfg)
        )
        oracle_splits = {name: (p, d) for name, p, d in split_list}

    sim_reqs = [
        _InFlightReq(
            req_idx=i,
            req=r,
            token_ids=_build_token_ids(i, r, cfg.shared_prefix_ratio),
            slo_ttft_ms=cfg.default_slo_ttft_ms if r.slo_ttft_ms is None else r.slo_ttft_ms,
            slo_tpot_ms=cfg.default_slo_tpot_ms if r.slo_tpot_ms is None else r.slo_tpot_ms,
            remaining_output=r.output_tokens,
        )
        for i, r in enumerate(norm_reqs)
    ]

    # Build worker pool up to max_workers.
    workers: list[_Worker] = []
    if cfg.policy == "colocated_rr":
        n_init = cfg.initial_prefill_workers + cfg.initial_decode_workers
        for wid in range(n_init):
            workers.append(
                _Worker(
                    worker_id=wid,
                    role="colocated",
                    state="active",
                    cache=RadixPrefixCache(max_tokens=cfg.max_cache_tokens),
                )
            )
    else:
        init_p = cfg.initial_prefill_workers
        init_d = cfg.initial_decode_workers
        if cfg.policy == "oracle" and sim_reqs[0].req.phase in oracle_splits:
            init_p, init_d = oracle_splits[sim_reqs[0].req.phase]
        for wid in range(cfg.max_workers):
            if wid < init_p:
                role: WorkerRole = "prefill"
                state: WorkerState = "active"
            elif wid < init_p + init_d:
                role = "decode"
                state = "active"
            else:
                role = "off"
                state = "off"
            workers.append(
                _Worker(
                    worker_id=wid,
                    role=role,
                    state=state,
                    cache=RadixPrefixCache(max_tokens=cfg.max_cache_tokens),
                )
            )

    host_dram_cache: RadixPrefixCache | None = (
        RadixPrefixCache(max_tokens=cfg.host_dram_cache_tokens)
        if cfg.warm_cache_persistence
        else None
    )

    arrivals: deque[_InFlightReq] = deque(sim_reqs)
    transfers: list[_TransferEvent] = []
    transitions: list[RoleTransitionEvent] = []
    flip_times_p_to_d: list[float] = []
    req_hit_log: list[tuple[float, int, int]] = []  # (arrival_ms, matched_tok, prompt_tok)
    recent_arrivals: deque[_InFlightReq] = deque()

    total_cost_usd = 0.0
    active_busy_gpu_s = 0.0
    idle_active_gpu_s = 0.0
    drain_gpu_s = 0.0
    warmup_gpu_s = 0.0
    off_gpu_s = 0.0
    evicted_cache_tokens_on_flip = 0
    flip_count = 0
    scale_up_count = 0
    scale_down_count = 0
    migrated_requests = 0
    overflow_prefill_requests = 0
    overflow_decode_requests = 0
    dram_reload_hits = 0
    dram_reload_ms_list: list[float] = []
    kv_transfer_ms_list: list[float] = []
    rr_cursor = 0

    first_arrival = sim_reqs[0].req.timestamp_ms
    t = first_arrival
    prev_t = first_arrival
    last_transition_ms = -math.inf
    next_control_ms = (
        first_arrival + cfg.control_interval_ms
        if cfg.policy in ("naive", "mpc")
        else math.inf
    )
    current_phase_seen = sim_reqs[0].req.phase

    # EWMA trackers updated only from observed requests (strictly non-oracle).
    ewma_uncached_tok = 0.0
    ewma_output_tok = 0.0
    ewma_prompt_tok = 0.0
    ewma_hit_rate = 0.0
    ewma_initialized = False

    def _charge_time(now_ms: float) -> None:
        nonlocal total_cost_usd, active_busy_gpu_s, idle_active_gpu_s
        nonlocal drain_gpu_s, warmup_gpu_s, off_gpu_s
        dt_s = max(0.0, (now_ms - prev_t) / 1000.0)
        if dt_s <= 0.0:
            return
        for w in workers:
            if w.state == "off":
                off_gpu_s += dt_s
                continue
            if w.role == "prefill" or w.state == "warming_p":
                rate = c_p_per_s
            elif w.role == "decode" or w.state == "warming_d":
                rate = c_d_per_s
            else:
                rate = 0.5 * (c_p_per_s + c_d_per_s)
            total_cost_usd += rate * dt_s
            if w.state in _DRAINING_STATES:
                drain_gpu_s += dt_s
            elif w.state in _WARMING_STATES:
                warmup_gpu_s += dt_s
            elif w.is_busy:
                active_busy_gpu_s += dt_s
            else:
                idle_active_gpu_s += dt_s

    def _active_prefill_workers() -> list[_Worker]:
        return [w for w in workers if w.state == "active" and w.role == "prefill"]

    def _active_decode_workers() -> list[_Worker]:
        return [w for w in workers if w.state == "active" and w.role == "decode"]

    def _committed_counts() -> tuple[int, int]:
        n_p = 0
        n_d = 0
        for w in workers:
            if w.state == "off" or w.state == "draining_to_off":
                continue
            if w.state == "draining_to_d" or w.state == "warming_d":
                n_d += 1
            elif w.state == "draining_to_p" or w.state == "warming_p":
                n_p += 1
            elif w.role == "prefill":
                n_p += 1
            elif w.role == "decode":
                n_d += 1
        return n_p, n_d

    def _active_transitions_count() -> int:
        return sum(1 for w in workers if w.state in _DRAINING_STATES or w.state in _WARMING_STATES)

    def _finish_drain_if_empty(w: _Worker, now_ms: float) -> None:
        nonlocal evicted_cache_tokens_on_flip
        if not w.state in _DRAINING_STATES or w.has_in_flight:
            return
        drain_ms = now_ms - (w.drain_started_ms if w.drain_started_ms is not None else now_ms)
        target = w.pending_target_role
        assert target is not None
        if w.role == "prefill" and target in ("decode", "off"):
            evicted = _retire_cache_tokens(w)
            w.pending_evicted_tokens = evicted
            evicted_cache_tokens_on_flip += evicted
            if target == "decode":
                flip_times_p_to_d.append(now_ms)
        if target == "off":
            transitions.append(
                RoleTransitionEvent(
                    time_ms=now_ms,
                    worker_id=w.worker_id,
                    from_role=w.role,
                    to_role="off",
                    reason=w.pending_reason,
                    drain_ms=drain_ms,
                    warmup_ms=0.0,
                    evicted_cache_tokens=w.pending_evicted_tokens,
                    migrated_requests=w.pending_migrated_reqs,
                )
            )
            w.role = "off"
            w.state = "off"
            w.state_ready_ms = math.inf
            w.drain_started_ms = None
            w.pending_target_role = None
            w.pending_evicted_tokens = 0
            w.pending_migrated_reqs = 0
            return

        w.state = "warming_d" if target == "decode" else "warming_p"
        w.state_ready_ms = now_ms + (
            cfg.scale_up_warmup_ms if w.role == "off" else cfg.role_flip_warmup_ms
        )

    def _try_live_migrate_decode_worker(w: _Worker, now_ms: float) -> int:
        nonlocal migrated_requests
        if not cfg.live_kv_migration or w.role != "decode":
            return 0
        peers = [p for p in _active_decode_workers() if p.worker_id != w.worker_id]
        if not peers:
            return 0

        # Wait until any in-flight decode step finishes cleanly before slicing out KV.
        candidates = list(w.decode_wait) + [
            r for r in w.active_decode if r not in w.decode_step_batch
        ]
        if not candidates:
            return 0
        moved = 0
        remaining_wait: deque[_InFlightReq] = deque()
        remaining_active: list[_InFlightReq] = []
        active_set = {r.req_idx for r in w.active_decode if r not in w.decode_step_batch}

        for r in candidates:
            best_peer = min(
                peers,
                key=lambda p: (
                    p.in_flight_decode_count >= cfg.decode_max_batch,
                    p.in_flight_decode_count,
                    p.rdma_free_at_ms,
                    p.worker_id,
                ),
            )
            if best_peer.in_flight_decode_count >= cfg.decode_max_batch:
                if r.req_idx in active_set:
                    remaining_active.append(r)
                else:
                    remaining_wait.append(r)
                continue
            kv_toks = r.req.prompt_tokens + (r.req.output_tokens - r.remaining_output)
            kv_mb = kv_toks * cfg.kv_bytes_per_token_mb
            xfer_dur = estimate_transport_transfer_ms(kv_mb, cfg.transport_key)
            xfer_start = max(now_ms, best_peer.rdma_free_at_ms)
            xfer_done = xfer_start + xfer_dur
            best_peer.rdma_free_at_ms = xfer_done
            best_peer.incoming_xfer_count += 1
            r.migrated = True
            r.decode_worker_id = best_peer.worker_id
            transfers.append(
                _TransferEvent(
                    ready_ms=xfer_done,
                    req=r,
                    target_worker_id=best_peer.worker_id,
                    is_migration=True,
                )
            )
            moved += 1
            migrated_requests += 1

        w.decode_wait = remaining_wait
        w.active_decode = [r for r in w.decode_step_batch] + remaining_active
        return moved

    def _start_transition(w: _Worker, target_role: WorkerRole, reason: str, now_ms: float) -> None:
        nonlocal flip_count, scale_up_count, scale_down_count, last_transition_ms
        if w.state == "off" and target_role in ("prefill", "decode"):
            scale_up_count += 1
            w.pending_target_role = target_role
            w.pending_reason = reason
            w.pending_evicted_tokens = 0
            w.pending_migrated_reqs = 0
            w.drain_started_ms = now_ms
            w.state = "warming_p" if target_role == "prefill" else "warming_d"
            w.state_ready_ms = now_ms + cfg.scale_up_warmup_ms
            last_transition_ms = now_ms
            return

        if target_role == "off":
            scale_down_count += 1
            w.state = "draining_to_off"
        elif target_role == "decode":
            flip_count += 1
            w.state = "draining_to_d"
        else:
            flip_count += 1
            w.state = "draining_to_p"
        w.pending_target_role = target_role
        w.pending_reason = reason
        w.pending_evicted_tokens = 0
        w.pending_migrated_reqs = 0
        w.drain_started_ms = now_ms
        last_transition_ms = now_ms
        if w.role == "decode" and cfg.live_kv_migration:
            w.pending_migrated_reqs += _try_live_migrate_decode_worker(w, now_ms)
        _finish_drain_if_empty(w, now_ms)

    def _pick_decode_worker(prefer_overflow_p: bool) -> tuple[_Worker, bool]:
        d_workers = _active_decode_workers()
        assert d_workers, "Invariant violation: no active decode workers available"
        best_d = min(
            d_workers,
            key=lambda w: (w.decode_backlog_tokens, w.in_flight_decode_count, w.rdma_free_at_ms, w.worker_id),
        )
        if prefer_overflow_p and cfg.enable_hybrid_overflow:
            batch_threshold = max(1, int(math.ceil(cfg.decode_max_batch * cfg.overflow_decode_batch_frac)))
            if best_d.in_flight_decode_count >= batch_threshold:
                p_workers = _active_prefill_workers()
                if p_workers:
                    idle_p = min(
                        p_workers,
                        key=lambda w: (w.prefill_backlog_tokens, w.in_flight_decode_count, w.worker_id),
                    )
                    est_p_wait_ms = idle_p.prefill_backlog_tokens / cfg.prefill_tokens_per_ms
                    if est_p_wait_ms <= 0.5 * cfg.overflow_prefill_threshold_ms and idle_p.in_flight_decode_count < cfg.decode_max_batch:
                        return idle_p, True
        return best_d, False

    def _route_new_request(sr: _InFlightReq, now_ms: float) -> None:
        nonlocal rr_cursor, overflow_prefill_requests
        recent_arrivals.append(sr)
        if cfg.policy == "colocated_rr":
            w = workers[rr_cursor % len(workers)]
            rr_cursor += 1
            sr.prefill_worker_id = w.worker_id
            sr.decode_worker_id = w.worker_id
            w.prefill_q.append(sr)
            return

        p_workers = _active_prefill_workers()
        assert p_workers, "Invariant violation: no active prefill workers available"

        # Side-effect-free KV-aware peek across active P workers.
        best_p = p_workers[0]
        best_key: tuple[float, float, int] | None = None
        best_queue_ms = math.inf
        for w in p_workers:
            matched_hbm = w.cache.match(sr.token_ids, update_stats=False, touch=False)
            matched_dram = (
                host_dram_cache.match(sr.token_ids, update_stats=False, touch=False)
                if host_dram_cache is not None and matched_hbm < sr.req.prompt_tokens
                else 0
            )
            eff_matched = max(matched_hbm, matched_dram)
            uncached = max(1, sr.req.prompt_tokens - eff_matched)
            reload_ms = (
                estimate_transport_transfer_ms(
                    (matched_dram - matched_hbm) * cfg.kv_bytes_per_token_mb,
                    cfg.dram_reload_transport_key,
                    single_hop=True,
                )
                if matched_dram > matched_hbm
                else 0.0
            )
            queue_ms = w.prefill_backlog_tokens / cfg.prefill_tokens_per_ms
            est_finish = now_ms + queue_ms + reload_ms + uncached / cfg.prefill_tokens_per_ms
            key = (est_finish, queue_ms, w.worker_id)
            if best_key is None or key < best_key:
                best_key = key
                best_p = w
                best_queue_ms = queue_ms

        if cfg.enable_hybrid_overflow:
            d_workers = _active_decode_workers()
            if best_queue_ms > cfg.overflow_prefill_threshold_ms and d_workers:
                cand_d = min(
                    d_workers,
                    key=lambda w: (w.prefill_backlog_tokens, w.in_flight_decode_count, w.worker_id),
                )
                if cand_d.in_flight_decode_count < int(cfg.decode_max_batch * cfg.overflow_decode_batch_frac):
                    sr.prefill_worker_id = cand_d.worker_id
                    sr.decode_worker_id = cand_d.worker_id
                    sr.overflow_prefill = True
                    overflow_prefill_requests += 1
                    cand_d.prefill_q.append(sr)
                    return

        sr.prefill_worker_id = best_p.worker_id
        best_p.prefill_q.append(sr)

    def _update_ewma(sr: _InFlightReq) -> None:
        nonlocal ewma_uncached_tok, ewma_output_tok, ewma_prompt_tok, ewma_hit_rate, ewma_initialized
        alpha = 0.15
        eff_matched = max(sr.matched_hbm_tokens, sr.matched_dram_tokens)
        uncached = max(1, sr.req.prompt_tokens - eff_matched)
        hit = eff_matched / sr.req.prompt_tokens
        if not ewma_initialized:
            ewma_uncached_tok = float(uncached)
            ewma_output_tok = float(sr.req.output_tokens)
            ewma_prompt_tok = float(sr.req.prompt_tokens)
            ewma_hit_rate = hit
            ewma_initialized = True
        else:
            ewma_uncached_tok = (1 - alpha) * ewma_uncached_tok + alpha * uncached
            ewma_output_tok = (1 - alpha) * ewma_output_tok + alpha * sr.req.output_tokens
            ewma_prompt_tok = (1 - alpha) * ewma_prompt_tok + alpha * sr.req.prompt_tokens
            ewma_hit_rate = (1 - alpha) * ewma_hit_rate + alpha * hit

    def _begin_prefill_job(w: _Worker, now_ms: float) -> None:
        nonlocal dram_reload_hits
        if w.active_prefill is None:
            if not w.prefill_q:
                return
            sr = w.prefill_q.popleft()
            w.active_prefill = sr
            if not sr.prefill_started:
                matched_hbm = w.cache.match(sr.token_ids, update_stats=True, touch=True)
                matched_dram = 0
                reload_ms = 0.0
                if host_dram_cache is not None and matched_hbm < sr.req.prompt_tokens:
                    dram_match = host_dram_cache.match(sr.token_ids, update_stats=True, touch=True)
                    if dram_match > matched_hbm:
                        matched_dram = dram_match
                        reload_ms = estimate_transport_transfer_ms(
                            (matched_dram - matched_hbm) * cfg.kv_bytes_per_token_mb,
                            cfg.dram_reload_transport_key,
                            single_hop=True,
                        )
                        dram_reload_hits += 1
                        dram_reload_ms_list.append(reload_ms)
                sr.matched_hbm_tokens = matched_hbm
                sr.matched_dram_tokens = matched_dram
                sr.dram_reload_ms = reload_ms
                eff_matched = max(matched_hbm, matched_dram)
                sr.remaining_prefill = max(1, sr.req.prompt_tokens - eff_matched)
                sr.prefill_started = True
                req_hit_log.append((sr.req.timestamp_ms, eff_matched, sr.req.prompt_tokens))
                _update_ewma(sr)
        else:
            sr = w.active_prefill

        is_hybrid = (w.role == "colocated") or bool(w.active_decode) or bool(w.decode_wait)
        chunk = min(cfg.prefill_chunk_tokens, sr.remaining_prefill) if is_hybrid else sr.remaining_prefill
        reload_charge = sr.dram_reload_ms if sr.dram_reload_ms > 0.0 else 0.0
        sr.dram_reload_ms = 0.0
        dur_ms = reload_charge + chunk / cfg.prefill_tokens_per_ms
        w.prefill_busy_until_ms = now_ms + dur_ms
        w.last_was_prefill = True
        sr.remaining_prefill -= chunk

    def _begin_decode_step(w: _Worker, now_ms: float) -> None:
        while w.decode_wait and len(w.active_decode) < cfg.decode_max_batch:
            sr = w.decode_wait.popleft()
            if sr.first_token_ms is None:
                sr.first_token_ms = now_ms
                sr.last_token_ms = now_ms
                sr.remaining_output -= 1
                if sr.remaining_output <= 0:
                    sr.finish_ms = now_ms
                    continue
            w.active_decode.append(sr)
        if not w.active_decode:
            if w.state in _DRAINING_STATES:
                _finish_drain_if_empty(w, now_ms)
            return
        batch = list(w.active_decode)
        w.decode_step_batch = batch
        dur_ms = cfg.decode_step_ms + cfg.decode_batch_slope_ms * len(batch)
        w.decode_busy_until_ms = now_ms + dur_ms
        w.last_was_prefill = False

    def _schedule_idle_workers(now_ms: float) -> None:
        for w in workers:
            if w.state == "off" or w.state in _WARMING_STATES:
                continue
            if w.active_prefill is not None or w.decode_step_batch:
                continue
            has_p = bool(w.prefill_q)
            has_d = bool(w.active_decode) or bool(w.decode_wait)
            if not has_p and not has_d:
                continue
            if has_p and has_d:
                if w.last_was_prefill:
                    _begin_decode_step(w, now_ms)
                else:
                    _begin_prefill_job(w, now_ms)
            elif has_p:
                _begin_prefill_job(w, now_ms)
            else:
                _begin_decode_step(w, now_ms)

    def _pick_victim(role: WorkerRole) -> _Worker | None:
        cands = [w for w in workers if w.state == "active" and w.role == role]
        min_keep = cfg.min_prefill_workers if role == "prefill" else cfg.min_decode_workers
        if len(cands) <= min_keep:
            return None
        if role == "prefill":
            return min(
                cands,
                key=lambda w: (
                    w.prefill_backlog_tokens,
                    0 if cfg.warm_cache_persistence else w.cache.cached_tokens,
                    w.worker_id,
                ),
            )
        return min(
            cands,
            key=lambda w: (
                w.decode_backlog_tokens,
                w.in_flight_decode_count,
                w.worker_id,
            ),
        )

    def _run_naive_controller(now_ms: float) -> None:
        if _active_transitions_count() >= cfg.max_concurrent_transitions:
            return
        p_act = _active_prefill_workers()
        d_act = _active_decode_workers()
        p_backlog_ms = sum(w.prefill_backlog_tokens for w in p_act) / cfg.prefill_tokens_per_ms
        ref_b = min(cfg.decode_max_batch, max(16, sum(w.in_flight_decode_count for w in d_act) // max(1, len(d_act))))
        mu_d = ref_b / (cfg.decode_step_ms + cfg.decode_batch_slope_ms * ref_b)
        d_backlog_ms = sum(w.decode_backlog_tokens for w in d_act) / mu_d

        p_pressure = p_backlog_ms / max(1, len(p_act))
        d_pressure = d_backlog_ms / max(1, len(d_act))
        if p_pressure > d_pressure * 1.15 and p_pressure > 100.0:
            victim = _pick_victim("decode")
            if victim is not None:
                _start_transition(victim, "prefill", "naive_p_pressure", now_ms)
        elif d_pressure > p_pressure * 1.15 and d_pressure > 100.0:
            victim = _pick_victim("prefill")
            if victim is not None:
                _start_transition(victim, "decode", "naive_d_pressure", now_ms)

    def _run_mpc_controller(now_ms: float) -> None:
        nonlocal recent_arrivals
        if _active_transitions_count() >= cfg.max_concurrent_transitions:
            return
        if now_ms - last_transition_ms < cfg.cooldown_ms:
            return

        cutoff = now_ms - cfg.window_ms
        while recent_arrivals and recent_arrivals[0].req.timestamp_ms < cutoff:
            recent_arrivals.popleft()
        eff_window_s = max(min(now_ms - first_arrival, cfg.window_ms) / 1000.0, 0.5)
        lam = len(recent_arrivals) / eff_window_s
        if not ewma_initialized:
            return

        p_act = _active_prefill_workers()
        d_act = _active_decode_workers()
        n_p, n_d = _committed_counts()
        n_tot = n_p + n_d

        p_backlog_ms = sum(w.prefill_backlog_tokens for w in p_act) / cfg.prefill_tokens_per_ms
        d_active_cnt = sum(w.in_flight_decode_count for w in d_act)
        ref_b = min(cfg.decode_max_batch, max(16, int(round(d_active_cnt / max(1, len(d_act))))))
        mu_d = ref_b / (cfg.decode_step_ms + cfg.decode_batch_slope_ms * ref_b)
        d_backlog_ms = sum(w.decode_backlog_tokens for w in d_act) / mu_d

        s_p_ms = ewma_uncached_tok / cfg.prefill_tokens_per_ms
        s_d_ms = ewma_output_tok / mu_d
        need_p_rate = (lam / 1000.0) * s_p_ms
        need_d_rate = (lam / 1000.0) * s_d_ms
        h_s = cfg.horizon_ms / 1000.0

        # Estimate reference TTFT/TPOT SLOs from recent arrivals.
        if recent_arrivals:
            slo_ttft = float(np.mean([r.slo_ttft_ms for r in recent_arrivals]))
            slo_tpot = float(np.mean([r.slo_tpot_ms for r in recent_arrivals]))
        else:
            slo_ttft = cfg.default_slo_ttft_ms
            slo_tpot = cfg.default_slo_tpot_ms

        def _score_candidate(
            cp: int,
            cd: int,
            action: str,
            victim: _Worker | None,
        ) -> float:
            rho_p = (need_p_rate / cfg.target_utilization) / max(1, cp)
            rho_d = (need_d_rate / cfg.target_utilization) / max(1, cd)
            est_batch = min(
                float(cfg.decode_max_batch),
                max(1.0, (lam * (ewma_output_tok / 1000.0) * (cfg.decode_step_ms + cfg.decode_batch_slope_ms * 16.0)) / max(1, cd)),
            )
            # More conservative batch estimate accounting for slope feedback.
            est_step_ms = cfg.decode_step_ms + cfg.decode_batch_slope_ms * est_batch
            est_d_cap_ms = (lam / 1000.0) * ewma_output_tok * est_step_ms / max(1, cd)
            if est_d_cap_ms > 0.0:
                est_batch = min(float(cfg.decode_max_batch) * 1.5, est_d_cap_ms)
                est_step_ms = cfg.decode_step_ms + cfg.decode_batch_slope_ms * min(est_batch, float(cfg.decode_max_batch))

            # Cold radix cache loss when flipping P -> D without host-DRAM persistence.
            cold_extra_s_p = 0.0
            drain_s = 0.0
            warmup_s = 0.0
            if action != "stay" and victim is not None:
                if victim.role == "prefill":
                    drain_s = (victim.prefill_backlog_tokens / cfg.prefill_tokens_per_ms) / 1000.0
                    if not cfg.warm_cache_persistence and victim.cache.cached_tokens > 0 and action == "flip_p_to_d":
                        frac_lost = 1.0 / max(1, len(p_act))
                        cold_extra_tok = ewma_prompt_tok * ewma_hit_rate * frac_lost
                        cold_extra_s_p = (
                            cfg.cache_eviction_penalty_weight
                            * (cold_extra_tok / cfg.prefill_tokens_per_ms)
                            * min(1.0, 4.0 / h_s)
                        )
                    warmup_s = 0.0 if action == "scale_down_p" else cfg.role_flip_warmup_ms / 1000.0
                elif victim.role == "decode":
                    if cfg.live_kv_migration:
                        drain_s = 0.05
                    else:
                        drain_s = min(h_s, (victim.decode_backlog_tokens / mu_d) / 1000.0)
                    warmup_s = 0.0 if action == "scale_down_d" else cfg.role_flip_warmup_ms / 1000.0
                else:
                    warmup_s = cfg.scale_up_warmup_ms / 1000.0

            down_frac = min(0.8, (drain_s + warmup_s) / h_s)
            eff_s_p = s_p_ms + cold_extra_s_p
            eff_need_p = (lam / 1000.0) * eff_s_p / cfg.target_utilization
            eff_cp = max(0.5, cp - (down_frac if action in ("flip_p_to_d", "scale_down_p") else 0.0))
            eff_cd = max(0.5, cd - (down_frac if action in ("flip_d_to_p", "scale_down_d") else 0.0))
            if action == "scale_up_p":
                eff_cp = max(0.5, cp - down_frac)
            if action == "scale_up_d":
                eff_cd = max(0.5, cd - down_frac)

            # Queueing latency proxies over horizon (bounded and monotone in backlog + util).
            p_util = eff_need_p / eff_cp
            p_wait_ms = max(0.0, (p_backlog_ms / eff_cp) * 0.5)
            if p_util >= 1.0:
                p_wait_ms += (p_util - 1.0) * cfg.horizon_ms * 0.5
            else:
                p_wait_ms += eff_s_p * (p_util / max(0.05, 1.0 - 0.85 * p_util))
            est_ttft = eff_s_p + p_wait_ms + estimate_transport_transfer_ms(
                ewma_prompt_tok * cfg.kv_bytes_per_token_mb, cfg.transport_key
            )

            d_util = (need_d_rate / cfg.target_utilization) / eff_cd
            d_wait_ms = max(0.0, (d_backlog_ms / eff_cd) * 0.25)
            if d_util >= 1.0:
                d_wait_ms += (d_util - 1.0) * cfg.horizon_ms * 0.5
            est_ttft += d_wait_ms

            p_ttft = _slo_attainment_prob(est_ttft, slo_ttft, steepness=3.5)
            p_tpot = _slo_attainment_prob(est_step_ms, slo_tpot, steepness=6.0)
            if d_util > 1.0:
                p_tpot *= _slo_attainment_prob(d_util, 1.0, steepness=4.0)

            good_reqs = max(lam, 0.05) * h_s * p_ttft * p_tpot * (1.0 - 0.15 * down_frac)
            # Bill transition drain + warmup cost for scale-down accurately.
            cost_usd = (cp * c_p_per_s + cd * c_d_per_s) * h_s
            if action == "scale_down_p":
                cost_usd += c_p_per_s * drain_s
            elif action == "scale_down_d":
                cost_usd += c_d_per_s * drain_s
            return good_reqs / max(cost_usd, 1e-9)

        best_stay_score = _score_candidate(n_p, n_d, "stay", None)
        best_action: tuple[str, _Worker, WorkerRole, str] | None = None
        best_score = best_stay_score * (1.0 + cfg.hysteresis_margin)

        v_p = _pick_victim("prefill")
        v_d = _pick_victim("decode")
        off_worker = next((w for w in workers if w.state == "off"), None)

        candidates: list[tuple[int, int, str, _Worker | None, WorkerRole, str]] = []
        if v_p is not None and n_p > cfg.min_prefill_workers:
            candidates.append((n_p - 1, n_d + 1, "flip_p_to_d", v_p, "decode", "mpc_flip_p_to_d"))
        if v_d is not None and n_d > cfg.min_decode_workers:
            candidates.append((n_p + 1, n_d - 1, "flip_d_to_p", v_d, "prefill", "mpc_flip_d_to_p"))
        if off_worker is not None and n_tot < cfg.max_workers:
            candidates.append((n_p + 1, n_d, "scale_up_p", off_worker, "prefill", "mpc_scale_up_p"))
            candidates.append((n_p, n_d + 1, "scale_up_d", off_worker, "decode", "mpc_scale_up_d"))
        if n_tot > cfg.min_workers:
            if v_p is not None and n_p > cfg.min_prefill_workers:
                candidates.append((n_p - 1, n_d, "scale_down_p", v_p, "off", "mpc_scale_down_p"))
            if v_d is not None and n_d > cfg.min_decode_workers:
                candidates.append((n_p, n_d - 1, "scale_down_d", v_d, "off", "mpc_scale_down_d"))

        for cp, cd, act, vic, target_role, reason in candidates:
            if vic is None:
                continue
            sc = _score_candidate(cp, cd, act, vic)
            if sc > best_score:
                best_score = sc
                best_action = (act, vic, target_role, reason)

        if best_action is not None:
            _, vic, target_role, reason = best_action
            _start_transition(vic, target_role, reason, now_ms)

    def _run_oracle_phase_rebalance(phase_name: str, now_ms: float) -> None:
        if phase_name not in oracle_splits:
            return
        target_p, target_d = oracle_splits[phase_name]
        n_p, n_d = _committed_counts()
        while n_p > target_p and n_d < target_d:
            vic = _pick_victim("prefill")
            if vic is None:
                break
            _start_transition(vic, "decode", f"oracle_{phase_name}", now_ms)
            n_p -= 1
            n_d += 1
        while n_d > target_d and n_p < target_p:
            vic = _pick_victim("decode")
            if vic is None:
                break
            _start_transition(vic, "prefill", f"oracle_{phase_name}", now_ms)
            n_d -= 1
            n_p += 1
        while n_p + n_d < target_p + target_d:
            off_w = next((w for w in workers if w.state == "off"), None)
            if off_w is None:
                break
            if n_p < target_p:
                _start_transition(off_w, "prefill", f"oracle_up_{phase_name}", now_ms)
                n_p += 1
            else:
                _start_transition(off_w, "decode", f"oracle_up_{phase_name}", now_ms)
                n_d += 1
        while n_p > target_p:
            vic = _pick_victim("prefill")
            if vic is None:
                break
            _start_transition(vic, "off", f"oracle_dn_{phase_name}", now_ms)
            n_p -= 1
        while n_d > target_d:
            vic = _pick_victim("decode")
            if vic is None:
                break
            _start_transition(vic, "off", f"oracle_dn_{phase_name}", now_ms)
            n_d -= 1

    def _has_pending_work() -> bool:
        if arrivals or transfers:
            return True
        for w in workers:
            if w.has_in_flight or w.state in _WARMING_STATES or w.state in _DRAINING_STATES:
                return True
        return False

    while _has_pending_work():
        # Determine next discrete event time.
        next_t = math.inf
        if arrivals:
            next_t = min(next_t, arrivals[0].req.timestamp_ms)
        if transfers:
            next_t = min(next_t, min(ev.ready_ms for ev in transfers))
        for w in workers:
            if w.active_prefill is not None:
                next_t = min(next_t, w.prefill_busy_until_ms)
            if w.decode_step_batch:
                next_t = min(next_t, w.decode_busy_until_ms)
            if w.state in _WARMING_STATES:
                next_t = min(next_t, w.state_ready_ms)
        if cfg.policy in ("naive", "mpc") and (arrivals or transfers or any(w.has_in_flight for w in workers)):
            next_t = min(next_t, next_control_ms)
        if not math.isfinite(next_t):
            break

        t = max(prev_t, next_t)
        _charge_time(t)
        prev_t = t

        # 1. Complete worker warmups.
        for w in workers:
            if w.state in _WARMING_STATES and w.state_ready_ms <= t:
                new_role = w.pending_target_role
                assert new_role in ("prefill", "decode")
                warmup_ms = (
                    cfg.scale_up_warmup_ms if w.role == "off" else cfg.role_flip_warmup_ms
                )
                drain_ms = (
                    (t - w.drain_started_ms - warmup_ms)
                    if w.drain_started_ms is not None
                    else 0.0
                )
                transitions.append(
                    RoleTransitionEvent(
                        time_ms=t,
                        worker_id=w.worker_id,
                        from_role=w.role,
                        to_role=new_role,
                        reason=w.pending_reason,
                        drain_ms=max(0.0, drain_ms),
                        warmup_ms=warmup_ms,
                        evicted_cache_tokens=w.pending_evicted_tokens,
                        migrated_requests=w.pending_migrated_reqs,
                    )
                )
                w.role = new_role
                w.state = "active"
                w.state_ready_ms = math.inf
                w.drain_started_ms = None
                w.pending_target_role = None
                w.pending_evicted_tokens = 0
                w.pending_migrated_reqs = 0

        # 2. Complete finished prefill chunks/requests.
        for w in workers:
            if w.active_prefill is not None and w.prefill_busy_until_ms <= t:
                sr = w.active_prefill
                w.active_prefill = None
                w.prefill_busy_until_ms = math.inf
                if sr.remaining_prefill > 0:
                    w.prefill_q.appendleft(sr)
                else:
                    w.cache.insert(sr.token_ids)
                    if host_dram_cache is not None:
                        host_dram_cache.insert(sr.token_ids)
                    sr.prefill_done_ms = t
                    if w.role == "colocated" or sr.overflow_prefill:
                        sr.kv_transfer_ms = 0.0
                        sr.decode_worker_id = w.worker_id
                        w.decode_wait.append(sr)
                    else:
                        target_d, is_ov = _pick_decode_worker(prefer_overflow_p=True)
                        if is_ov:
                            overflow_decode_requests += 1
                            sr.overflow_decode = True
                        kv_mb = sr.req.prompt_tokens * cfg.kv_bytes_per_token_mb
                        xfer_dur = estimate_transport_transfer_ms(kv_mb, cfg.transport_key)
                        xfer_start = max(t, target_d.rdma_free_at_ms)
                        xfer_done = xfer_start + xfer_dur
                        target_d.rdma_free_at_ms = xfer_done
                        target_d.incoming_xfer_count += 1
                        sr.kv_transfer_ms = xfer_done - t
                        sr.decode_worker_id = target_d.worker_id
                        kv_transfer_ms_list.append(sr.kv_transfer_ms)
                        transfers.append(
                            _TransferEvent(
                                ready_ms=xfer_done,
                                req=sr,
                                target_worker_id=target_d.worker_id,
                                is_migration=False,
                            )
                        )
                if w.state in _DRAINING_STATES:
                    _finish_drain_if_empty(w, t)

        # 3. Complete finished P->D transfers and live KV migrations.
        if transfers:
            still_pending: list[_TransferEvent] = []
            for ev in transfers:
                if ev.ready_ms <= t:
                    dst = workers[ev.target_worker_id]
                    dst.incoming_xfer_count -= 1
                    if ev.is_migration:
                        # Do not reset last_token_ms so migration pauses show honestly in TBT.
                        dst.decode_wait.append(ev.req)
                    else:
                        dst.decode_wait.append(ev.req)
                else:
                    still_pending.append(ev)
            transfers = still_pending

        # 4. Complete finished decode iterations.
        for w in workers:
            if w.decode_step_batch and w.decode_busy_until_ms <= t:
                batch = w.decode_step_batch
                w.decode_step_batch = []
                w.decode_busy_until_ms = math.inf
                batch_ids = {r.req_idx for r in batch}
                kept_active = [r for r in w.active_decode if r.req_idx not in batch_ids]
                for sr in batch:
                    assert sr.last_token_ms is not None
                    sr.tbts_ms.append(t - sr.last_token_ms)
                    sr.last_token_ms = t
                    sr.remaining_output -= 1
                    if sr.remaining_output > 0:
                        kept_active.append(sr)
                    else:
                        sr.finish_ms = t
                w.active_decode = kept_active
                if w.state in _DRAINING_STATES:
                    if w.role == "decode" and cfg.live_kv_migration:
                        w.pending_migrated_reqs += _try_live_migrate_decode_worker(w, t)
                    _finish_drain_if_empty(w, t)

        # 5. Admit new arrivals.
        while arrivals and arrivals[0].req.timestamp_ms <= t:
            sr = arrivals.popleft()
            if cfg.policy == "oracle" and sr.req.phase != current_phase_seen:
                current_phase_seen = sr.req.phase
                _run_oracle_phase_rebalance(current_phase_seen, t)
            _route_new_request(sr, t)

        # 6. Run autoscaler control tick if due.
        if cfg.policy in ("naive", "mpc") and t >= next_control_ms:
            if cfg.policy == "naive":
                _run_naive_controller(t)
            else:
                _run_mpc_controller(t)
            next_control_ms = t + cfg.control_interval_ms

        # 7. Dispatch idle workers (never assign new work to draining/warming/off; existing drain finishes).
        _schedule_idle_workers(t)

    # Compute request completion integrity checks and aggregate metrics.
    completed = [r for r in sim_reqs if r.finish_ms is not None and r.first_token_ms is not None]
    stuck = len(sim_reqs) - len(completed)
    dropped = 0

    first_arr = sim_reqs[0].req.timestamp_ms
    last_fin = max((r.finish_ms for r in completed if r.finish_ms is not None), default=first_arr)
    makespan_ms = max(last_fin - first_arr, 1e-6)
    makespan_s = makespan_ms / 1000.0

    ttfts = [r.first_token_ms - r.req.timestamp_ms for r in completed if r.first_token_ms is not None]
    all_tbts = [tbt for r in completed for tbt in r.tbts_ms]

    ttft_met = 0
    tpot_met = 0
    good = 0
    phase_buckets: dict[str, list[_InFlightReq]] = {}
    for r in sim_reqs:
        pname = r.req.phase or "all"
        phase_buckets.setdefault(pname, []).append(r)
        if r.finish_ms is None or r.first_token_ms is None:
            continue
        ok_ttft = (r.first_token_ms - r.req.timestamp_ms) <= r.slo_ttft_ms
        # Reuse slo_scheduler._req_tpot_value semantics.
        ok_tpot = _req_tpot_value(r, cfg.tpot_slo_mode) <= r.slo_tpot_ms  # type: ignore[arg-type]
        if ok_ttft:
            ttft_met += 1
        if ok_tpot:
            tpot_met += 1
        if ok_ttft and ok_tpot:
            good += 1

    phase_metrics: dict[str, dict[str, float]] = {}
    for pname, bucket in phase_buckets.items():
        b_comp = [r for r in bucket if r.finish_ms is not None and r.first_token_ms is not None]
        b_good = sum(
            1
            for r in b_comp
            if (r.first_token_ms - r.req.timestamp_ms) <= r.slo_ttft_ms  # type: ignore[operator]
            and _req_tpot_value(r, cfg.tpot_slo_mode) <= r.slo_tpot_ms  # type: ignore[arg-type]
        )
        b_ttfts = [r.first_token_ms - r.req.timestamp_ms for r in b_comp if r.first_token_ms is not None]
        b_tbts = [tbt for r in b_comp for tbt in r.tbts_ms]
        b_query = sum(r.req.prompt_tokens for r in bucket)
        b_match = sum(max(r.matched_hbm_tokens, r.matched_dram_tokens) for r in bucket)
        phase_metrics[pname] = {
            "requests": float(len(bucket)),
            "good_requests": float(b_good),
            "joint_slo_pct": (100.0 * b_good / len(bucket)) if bucket else 0.0,
            "ttft_p99_ms": _percentile(b_ttfts, 99),
            "tpot_p99_ms": _percentile(b_tbts, 99),
            "prefix_hit_rate": (b_match / b_query) if b_query > 0 else 0.0,
        }

    total_query_tok = 0
    total_matched_tok = 0
    total_evictions = 0
    for w in workers:
        qt, mt, ev = _sync_worker_cache_stats(w)
        total_query_tok += qt
        total_matched_tok += mt
        total_evictions += ev

    prefix_hit_rate = (total_matched_tok / total_query_tok) if total_query_tok > 0 else 0.0
    dram_reload_hit_rate = (
        (host_dram_cache.total_matched_tokens / host_dram_cache.total_query_tokens)
        if host_dram_cache is not None and host_dram_cache.total_query_tokens > 0
        else 0.0
    )

    # Measure mean hit-rate dip (pre - post; positive = dip after P -> D flip).
    dips: list[float] = []
    win = cfg.post_flip_window_ms
    for ft in flip_times_p_to_d:
        pre_q = sum(pt for ts, _, pt in req_hit_log if ft - win <= ts < ft)
        pre_m = sum(mt for ts, mt, _ in req_hit_log if ft - win <= ts < ft)
        post_q = sum(pt for ts, _, pt in req_hit_log if ft <= ts < ft + win)
        post_m = sum(mt for ts, mt, _ in req_hit_log if ft <= ts < ft + win)
        if pre_q > 0 and post_q > 0:
            dips.append((pre_m / pre_q) - (post_m / post_q))
    post_flip_hit_dip = float(np.mean(dips)) if dips else 0.0

    total_billed_gpu_s = active_busy_gpu_s + idle_active_gpu_s + drain_gpu_s + warmup_gpu_s
    goodput_per_dollar = (good / total_cost_usd) if total_cost_usd > 0.0 else 0.0

    return AutoscalerResult(
        label=run_label,
        policy=cfg.policy,
        total_requests=len(sim_reqs),
        completed_requests=len(completed),
        dropped_requests=dropped,
        stuck_requests=stuck,
        good_requests=good,
        ttft_met_requests=ttft_met,
        tpot_met_requests=tpot_met,
        joint_slo_pct=(100.0 * good / len(sim_reqs)),
        goodput_req_s=good / makespan_s,
        total_cost_usd=total_cost_usd,
        goodput_per_dollar=goodput_per_dollar,
        ttft_p50_ms=_percentile(ttfts, 50),
        ttft_p99_ms=_percentile(ttfts, 99),
        tpot_p50_ms=_percentile(all_tbts, 50),
        tpot_p99_ms=_percentile(all_tbts, 99),
        makespan_ms=makespan_ms,
        prefix_hit_rate=prefix_hit_rate,
        dram_reload_hit_rate=dram_reload_hit_rate,
        evicted_cache_tokens_on_flip=evicted_cache_tokens_on_flip,
        total_cache_evictions=total_evictions,
        flip_count=flip_count,
        scale_up_count=scale_up_count,
        scale_down_count=scale_down_count,
        migrated_requests=migrated_requests,
        overflow_prefill_requests=overflow_prefill_requests,
        overflow_decode_requests=overflow_decode_requests,
        total_billed_gpu_seconds=total_billed_gpu_s,
        active_busy_gpu_seconds=active_busy_gpu_s,
        idle_active_gpu_seconds=idle_active_gpu_s,
        drain_gpu_seconds=drain_gpu_s,
        warmup_gpu_seconds=warmup_gpu_s,
        off_gpu_seconds=off_gpu_s,
        post_flip_hit_dip=post_flip_hit_dip,
        mean_kv_transfer_ms=float(np.mean(kv_transfer_ms_list)) if kv_transfer_ms_list else 0.0,
        mean_dram_reload_ms=float(np.mean(dram_reload_ms_list)) if dram_reload_ms_list else 0.0,
        transitions=tuple(transitions),
        phase_metrics=phase_metrics,
    )


def _format_main_row(r: AutoscalerResult, best_static_gpd: float) -> str:
    delta_pct = (
        ((r.goodput_per_dollar - best_static_gpd) / best_static_gpd) * 100.0
        if best_static_gpd > 0.0
        else 0.0
    )
    return (
        f"| {r.label} | {r.goodput_per_dollar:,.1f} | {delta_pct:+.1f}% | "
        f"{r.joint_slo_pct:.1f}% | {r.ttft_p99_ms:,.0f} | {r.tpot_p99_ms:.1f} | "
        f"${r.total_cost_usd:.3f} | {r.prefix_hit_rate * 100:.1f}% | "
        f"{r.flip_count} ({r.scale_up_count}/{r.scale_down_count}) | "
        f"{r.drain_gpu_seconds + r.warmup_gpu_seconds:.1f} | {r.dropped_requests}/{r.stuck_requests} |"
    )


def run_benchmark() -> str:
    """Run the Wave-2 P:D autoscaler benchmark suite and return markdown tables.

    All headings use ``### `` (no ``## ``). All numbers are explicitly labeled
    as analytical simulation, not hardware measurement.
    """
    torch.set_num_threads(1)

    raw_trace = generate_multiphase_trace(seed=2026)
    trace_records = [
        TraceRecord(
            timestamp_ms=r.timestamp_ms,
            session_id=r.session_id,
            prefix_hash=r.prefix_hash,
            prompt_tokens=r.prompt_tokens,
            output_tokens=r.output_tokens,
        )
        for r in raw_trace
    ]
    t_stats = summarize_trace(trace_records)
    trace = materialize_token_ids(raw_trace)

    # Reuse slo_scheduler.build_gpu_profile & kv_transfer.simulate_kv_transfer for reference context.
    gpu_prof = build_gpu_profile(hw=DEFAULT_HW_KEY, model=DEFAULT_MODEL_KEY, precision=DEFAULT_PRECISION)
    kv_ref_blk = simulate_kv_transfer(
        model=DEFAULT_MODEL_KEY,
        hw=DEFAULT_HW_KEY,
        transport="ib_400g",
        kv_format="fp16",
        seq_len=16384,
        mode="blocking",
    )
    kv_ref_pip = simulate_kv_transfer(
        model=DEFAULT_MODEL_KEY,
        hw=DEFAULT_HW_KEY,
        transport="ib_400g",
        kv_format="fp16",
        seq_len=16384,
        mode="pipelined",
    )

    h200_hr = HARDWARE_COST_META[DEFAULT_HW_KEY].cloud_usd_per_hr

    # Idea 8 analytical regime table.
    regimes = [
        ("RAG Cold `20K:200` (0% hit)", 20000.0, 200.0),
        ("RAG Warm `20K:200` (50% hit)", 10000.0, 200.0),
        ("Multi-turn Chat `2K:300` (50% hit)", 1000.0, 300.0),
        ("Reasoning `4K:2K` (75% hit)", 1000.0, 2000.0),
    ]
    regime_rows = []
    for name, uncached, out_tok in regimes:
        s = ideal_pd_split_for_regime(uncached, out_tok, total_gpus=8)
        regime_rows.append(
            f"| {name} | {uncached:,.0f} | {out_tok:,.0f} | {s['p_load_ms']:.1f} | "
            f"{s['d_load_ms']:.1f} | {s['p_share'] * 100:.1f}% P (`{s['p_gpus_cont']:.1f}P:{s['d_gpus_cont']:.1f}D`) |"
        )

    # Core baselines + main MPC variants (all 8 GPUs fixed except elastic ablation).
    base_kw: dict[str, Any] = dict(
        min_workers=8,
        max_workers=8,
        prefill_hw_key=DEFAULT_HW_KEY,
        decode_hw_key=DEFAULT_HW_KEY,
        transport_key="ib_400g",
        dram_reload_transport_key="pcie_gen5_x16",
    )
    r_2p6d = simulate_pd_autoscaling(
        trace,
        AutoscalerConfig(policy="static", initial_prefill_workers=2, initial_decode_workers=6, **base_kw),
        label="Static `2P:6D`",
    )
    r_4p4d = simulate_pd_autoscaling(
        trace,
        AutoscalerConfig(policy="static", initial_prefill_workers=4, initial_decode_workers=4, **base_kw),
        label="Static `4P:4D`",
    )
    r_6p2d = simulate_pd_autoscaling(
        trace,
        AutoscalerConfig(policy="static", initial_prefill_workers=6, initial_decode_workers=2, **base_kw),
        label="Static `6P:2D`",
    )
    r_colo = simulate_pd_autoscaling(
        trace,
        AutoscalerConfig(policy="colocated_rr", initial_prefill_workers=4, initial_decode_workers=4, **base_kw),
        label="Colocated RR (8 GPU)",
    )
    r_naive = simulate_pd_autoscaling(
        trace,
        AutoscalerConfig(
            policy="naive",
            initial_prefill_workers=4,
            initial_decode_workers=4,
            cooldown_ms=0.0,
            hysteresis_margin=0.0,
            **base_kw,
        ),
        label="Naive Zero-Hysteresis",
    )
    r_mpc_cold = simulate_pd_autoscaling(
        trace,
        AutoscalerConfig(
            policy="mpc",
            initial_prefill_workers=4,
            initial_decode_workers=4,
            cooldown_ms=5000.0,
            warm_cache_persistence=False,
            **base_kw,
        ),
        label="MPC `5s` (cold radix)",
    )
    r_mpc_warm = simulate_pd_autoscaling(
        trace,
        AutoscalerConfig(
            policy="mpc",
            initial_prefill_workers=4,
            initial_decode_workers=4,
            cooldown_ms=5000.0,
            warm_cache_persistence=True,
            **base_kw,
        ),
        label="MPC `5s` (DRAM persist)",
    )
    r_mpc_elastic = simulate_pd_autoscaling(
        trace,
        AutoscalerConfig(
            policy="mpc",
            initial_prefill_workers=4,
            initial_decode_workers=4,
            min_workers=2,
            max_workers=8,
            cooldown_ms=5000.0,
            warm_cache_persistence=True,
            prefill_hw_key=DEFAULT_HW_KEY,
            decode_hw_key=DEFAULT_HW_KEY,
            transport_key="ib_400g",
            dram_reload_transport_key="pcie_gen5_x16",
        ),
        label="MPC `5s` Elastic `[2,8]` (DRAM)",
    )
    r_oracle = simulate_pd_autoscaling(
        trace,
        AutoscalerConfig(
            policy="oracle",
            initial_prefill_workers=4,
            initial_decode_workers=4,
            min_workers=8,
            max_workers=8,
            warm_cache_persistence=True,
            prefill_hw_key=DEFAULT_HW_KEY,
            decode_hw_key=DEFAULT_HW_KEY,
            transport_key="ib_400g",
            dram_reload_transport_key="pcie_gen5_x16",
        ),
        label="Oracle Phase Split (8 GPU, DRAM)",
    )

    static_results = (r_2p6d, r_4p4d, r_6p2d)
    best_static = max(static_results, key=lambda r: r.goodput_per_dollar)

    # Ablations.
    r_cd_1s = simulate_pd_autoscaling(
        trace,
        AutoscalerConfig(policy="mpc", initial_prefill_workers=4, initial_decode_workers=4, cooldown_ms=1000.0, warm_cache_persistence=False, **base_kw),
        label="Cooldown `1s` (cold)",
    )
    r_cd_20s = simulate_pd_autoscaling(
        trace,
        AutoscalerConfig(policy="mpc", initial_prefill_workers=4, initial_decode_workers=4, cooldown_ms=20000.0, warm_cache_persistence=False, **base_kw),
        label="Cooldown `20s` (cold)",
    )
    r_hybrid = simulate_pd_autoscaling(
        trace,
        AutoscalerConfig(
            policy="mpc",
            initial_prefill_workers=4,
            initial_decode_workers=4,
            cooldown_ms=5000.0,
            warm_cache_persistence=True,
            enable_hybrid_overflow=True,
            **base_kw,
        ),
        label="MPC `5s` DRAM + Hybrid Overflow",
    )
    r_livemig = simulate_pd_autoscaling(
        trace,
        AutoscalerConfig(
            policy="mpc",
            initial_prefill_workers=4,
            initial_decode_workers=4,
            cooldown_ms=5000.0,
            warm_cache_persistence=True,
            live_kv_migration=True,
            **base_kw,
        ),
        label="MPC `5s` DRAM + Live KV Mig",
    )
    r_oracle_elastic = simulate_pd_autoscaling(
        trace,
        AutoscalerConfig(
            policy="oracle",
            initial_prefill_workers=4,
            initial_decode_workers=4,
            min_workers=2,
            max_workers=8,
            warm_cache_persistence=True,
            prefill_hw_key=DEFAULT_HW_KEY,
            decode_hw_key=DEFAULT_HW_KEY,
            transport_key="ib_400g",
            dram_reload_transport_key="pcie_gen5_x16",
        ),
        label="Oracle Elastic `[2,8]` (DRAM)",
    )

    main_rows = [
        _format_main_row(r, best_static.goodput_per_dollar)
        for r in (
            r_2p6d,
            r_4p4d,
            r_6p2d,
            r_colo,
            r_naive,
            r_mpc_cold,
            r_mpc_warm,
            r_mpc_elastic,
            r_oracle,
            r_oracle_elastic,
        )
    ]

    ablation_rows = [
        f"| {r.label} | {r.goodput_per_dollar:,.1f} | {r.joint_slo_pct:.1f}% | "
        f"{r.flip_count} | {r.drain_gpu_seconds + r.warmup_gpu_seconds:.1f} | "
        f"{r.evicted_cache_tokens_on_flip:,} | {r.post_flip_hit_dip * 100:+.1f} pp | "
        f"{r.dram_reload_hit_rate * 100:.1f}% / {r.mean_dram_reload_ms:.1f} ms | "
        f"{r.migrated_requests} / ({r.overflow_prefill_requests}P,{r.overflow_decode_requests}D) |"
        for r in (r_naive, r_cd_1s, r_mpc_cold, r_cd_20s, r_mpc_warm, r_hybrid, r_livemig, r_mpc_elastic)
    ]

    phase_rows = []
    for r in (r_2p6d, r_4p4d, r_6p2d, r_mpc_cold, r_mpc_warm, r_mpc_elastic, r_oracle_elastic):
        cols = []
        for p in DEFAULT_PHASES:
            pm = r.phase_metrics[p.name]
            cols.append(f"{pm['joint_slo_pct']:.1f}% ({pm['ttft_p99_ms']:,.0f}/{pm['tpot_p99_ms']:.1f})")
        phase_rows.append(f"| {r.label} | " + " | ".join(cols) + " |")

    # Honest pass/fail assessment against Idea 8 criteria.
    mpc_1s_gain = (
        ((r_cd_1s.goodput_per_dollar - best_static.goodput_per_dollar) / best_static.goodput_per_dollar) * 100.0
    )
    mpc_fixed_gain = (
        ((r_mpc_cold.goodput_per_dollar - best_static.goodput_per_dollar) / best_static.goodput_per_dollar) * 100.0
    )
    mpc_warm_gain = (
        ((r_mpc_warm.goodput_per_dollar - best_static.goodput_per_dollar) / best_static.goodput_per_dollar) * 100.0
    )
    mpc_elastic_gain = (
        ((r_mpc_elastic.goodput_per_dollar - best_static.goodput_per_dollar) / best_static.goodput_per_dollar) * 100.0
    )
    all_zero_drop = all(
        r.dropped_requests == 0 and r.stuck_requests == 0
        for r in (r_2p6d, r_4p4d, r_6p2d, r_colo, r_naive, r_cd_1s, r_mpc_cold, r_cd_20s, r_mpc_warm, r_hybrid, r_livemig, r_mpc_elastic, r_oracle, r_oracle_elastic)
    )
    beats_naive_1s = (
        r_cd_1s.flip_count < r_naive.flip_count
        and r_cd_1s.goodput_per_dollar > r_naive.goodput_per_dollar
    )
    beats_naive_5s = (
        r_mpc_cold.flip_count < r_naive.flip_count
        and r_mpc_cold.goodput_per_dollar > r_naive.goodput_per_dollar
    )
    best_static_clean = best_static.label.replace("`", "")

    oracle_splits_fixed = compute_oracle_phase_splits(trace, AutoscalerConfig(min_workers=8, max_workers=8))
    oracle_splits_elastic = compute_oracle_phase_splits(trace, AutoscalerConfig(min_workers=2, max_workers=8))

    return "\n".join(
        [
            "### Trace-Driven SLO-Goodput P:D Autoscaler Benchmark (analytical simulation, not hardware measurement)",
            "",
            f"Environment: `{platform.machine()}`, `Python {platform.python_version()}`, "
            f"`PyTorch {torch.__version__}`, `NumPy {np.__version__}`, CPU-only, 1 thread. "
            f"Cluster pricing: `8x {DEFAULT_HW_KEY}` @ `${h200_hr:.2f}/GPU-hr` (`cost_model.HARDWARE_COST_META`). "
            f"Reference `slo_scheduler.build_gpu_profile`: `{gpu_prof.model.label}` `{DEFAULT_PRECISION}` "
            f"(`{gpu_prof.weights_gb:.1f} GB` weights, `{gpu_prof.max_kv_tokens:,}` KV tokens/GPU). "
            f"Reference `kv_transfer.simulate_kv_transfer` (`ib_400g`, `fp16`, `16K`, `{DEFAULT_MODEL_KEY}`): "
            f"blocking `{kv_ref_blk.transfer_ms:.2f} ms` vs. pipelined exposed `{kv_ref_pip.exposed_transfer_ms:.2f} ms` "
            f"(payload `{kv_ref_blk.payload_mb:.1f} MB`).",
            "",
            "### Analytical P:D Share Table (analytical simulation, not hardware measurement)",
            "",
            "| Workload Regime | Uncached Prompt | Output Tokens | P Load (ms) | D Load (ms) | Ideal P:D Share (8 GPUs) |",
            "|---|---:|---:|---:|---:|---:|",
            *regime_rows,
            "",
            "### 4-Phase Trace Summary (`traces.generate_bursty_trace`, 1,000 requests)",
            "",
            f"- Total requests: `{t_stats['num_requests']}`, unique sessions: `{t_stats['unique_sessions']}`, "
            f"unique prefixes: `{t_stats['unique_prefixes']}`, shared-prefix req %: `{t_stats['shared_prefix_req_frac'] * 100:.1f}%`, "
            f"IAT mean: `{t_stats['iat_mean_ms']:.1f} ms`, IAT CV: `{t_stats['iat_cv']:.2f}`",
            f"- Prompt p50/p95/max: `{t_stats['prompt_p50']:.0f} / {t_stats['prompt_p95']:.0f} / {t_stats['prompt_max']}` tok; "
            f"Output p50/p95/max: `{t_stats['output_p50']:.0f} / {t_stats['output_p95']:.0f} / {t_stats['output_max']}` tok",
            f"- Oracle hindsight fixed 8-GPU splits: `{oracle_splits_fixed}`",
            f"- Oracle hindsight elastic `[2,8]` splits: `{oracle_splits_elastic}`",
            "",
            "### Main Policy Comparison vs. Static P:D Splits (analytical simulation, not hardware measurement)",
            "",
            f"> Best static split: **{best_static_clean}** (`{best_static.goodput_per_dollar:,.1f}` good req/$). "
            "Delta % is vs. best static split. Goodput counts requests meeting both `TTFT <= req.slo_ttft_ms` and "
            f"`{DEFAULT_SLO_TPOT_MS:.0f} ms` `p95` TBT. Draining/warming GPUs remain billed; `off` GPUs bill `$0/hr`.",
            "",
            "| Policy | Goodput/$ | vs. Best Static | Joint SLO % | TTFT p99 (ms) | TPOT p99 (ms) | Cost ($) | HBM Hit % | Flips (Up/Dn) | Drain+Warm GPU-s | Drop/Stuck |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            *main_rows,
            "",
            "### Ablations: Cache Persistence, Cooldown, Hybrid Overflow & Live KV Migration (analytical simulation, not hardware measurement)",
            "",
            "| Variant | Goodput/$ | Joint SLO % | Flips | Drain+Warm GPU-s | Evicted Tok (P->D) | Post-Flip Hit Dip | DRAM Hit / Reload | Mig / Ovfl (P,D) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            *ablation_rows,
            "",
            "### Per-Phase Breakdown: Joint SLO % (TTFT p99 / TPOT p99 ms) (analytical simulation, not hardware measurement)",
            "",
            "| Policy | Cold RAG | Multi-turn Agent | Long Reasoning | Low Trough |",
            "|---|---:|---:|---:|---:|",
            *phase_rows,
            "",
            "### Idea 8 Criterion Check (analytical simulation, not hardware measurement)",
            "",
            f"- Best static split (`{best_static_clean}`): `{best_static.goodput_per_dollar:,.1f}` good req/$",
            f"- MPC `1s` (cold radix, 8 GPU) vs. best static: `{mpc_1s_gain:+.1f}%` "
            f"({'PASS' if mpc_1s_gain >= 15.0 else 'FAIL'} vs. >= +15% target)",
            f"- MPC `5s` (cold radix, 8 GPU) vs. best static: `{mpc_fixed_gain:+.1f}%` "
            f"({'PASS' if mpc_fixed_gain >= 15.0 else 'FAIL'} vs. >= +15% target)",
            f"- MPC `5s` (DRAM persist, 8 GPU) vs. best static: `{mpc_warm_gain:+.1f}%` "
            f"({'PASS' if mpc_warm_gain >= 15.0 else 'FAIL'} vs. >= +15% target)",
            f"- MPC `5s` Elastic `[2,8]` (DRAM persist) vs. best static: `{mpc_elastic_gain:+.1f}%` "
            f"({'PASS' if mpc_elastic_gain >= 15.0 else 'FAIL'} vs. >= +15% target)",
            f"- Drain/cache-loss MPC `1s` (cold) beats naive zero-hysteresis: "
            f"`{'PASS' if beats_naive_1s else 'FAIL'}` "
            f"({r_cd_1s.flip_count} vs. {r_naive.flip_count} flips; "
            f"`{r_cd_1s.goodput_per_dollar:,.1f}` vs. `{r_naive.goodput_per_dollar:,.1f}` good req/$)",
            f"- Drain/cache-loss MPC `5s` (cold) beats naive zero-hysteresis: "
            f"`{'PASS' if beats_naive_5s else 'FAIL'}` "
            f"({r_mpc_cold.flip_count} vs. {r_naive.flip_count} flips; "
            f"`{r_mpc_cold.goodput_per_dollar:,.1f}` vs. `{r_naive.goodput_per_dollar:,.1f}` good req/$)",
            f"- Zero dropped/stuck requests across all runs: `{'PASS' if all_zero_drop else 'FAIL'}`",
        ]
    )


if __name__ == "__main__":
    print(run_benchmark())
