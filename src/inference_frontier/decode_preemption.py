"""Paged-KV decode-pool preemption, host DDR5 swap, and recompute simulator.

Models a single decode worker managing a fixed-size ``PagedBlockTable`` under
heavy variable-length concurrency (long-output bursts hitting 100% physical page
exhaustion), comparing four memory-pressure policies:

- ``reject_only``: Admission-only control (no victim preemption; rejects new
  arrivals when the pool lacks headroom and aborts an active sequence on
  mid-decode OOM under optimistic admission).
- ``preempt_recompute``: Drop victim pages back to the pool and re-prefill the
  victim's prompt + emitted history later (reusing any surviving radix blocks).
- ``preempt_swap_cpu``: Page victim KV blocks out to pinned host DDR5 over PCIe
  Gen5 x16 and swap them back before resuming decode (falling back to recompute
  if the finite host DDR5 swap pool is full).
- ``adaptive_swap_or_recompute``: Select swap vs. recompute per victim using the
  analytical breakeven ``t_swap_ms < t_recompute_ms`` (accounting for surviving
  radix prefix hits, PCIe queueing delay, marginal batched recompute cost, and
  host DDR5 capacity).

Reuses primitives from:
- ``paged_kv.py`` (``KVPageLayout``, ``KVPageMode``, ``PagedBlockTable``)
- ``slo_scheduler.py`` (``GPUProfile``, ``SLORequest``, ``build_gpu_profile``,
  ``estimate_iteration_ms``, ``_percentile``, default SLO thresholds)
- ``kv_transfer.py`` (``TRANSPORT_PRESETS``, ``TransportSpec``)
- ``traces.py`` (``TraceRecord``, ``generate_bursty_trace``, ``_gen_token_ids``,
  ``_stable_seed``)

DISCLAIMER:
    Every latency, throughput, goodput, utilization, swap, and recompute figure
    produced by this module is an **analytical simulation, not hardware
    measurement**. No physical GPU, HBM, DDR5, or PCIe timings are measured here.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
import math
from typing import Any, Literal

import numpy as np
import torch

from inference_frontier.hw_sim import Precision
from inference_frontier.kv_transfer import TRANSPORT_PRESETS, TransportSpec
from inference_frontier.paged_kv import (
    KVPageLayout,
    KVPageMode,
    PagedBlockTable,
)
from inference_frontier.slo_scheduler import (
    DEFAULT_SLO_TPOT_MS,
    DEFAULT_SLO_TTFT_HIGH_MS,
    DEFAULT_SLO_TTFT_LOW_MS,
    GPUProfile,
    SLORequest,
    TPOTSLOMode,
    _percentile,
    build_gpu_profile,
    estimate_iteration_ms,
)
from inference_frontier.traces import (
    TraceRecord,
    _gen_token_ids,
    _stable_seed,
    generate_bursty_trace,
)

PreemptionPolicy = Literal[
    "reject_only",
    "preempt_recompute",
    "preempt_swap_cpu",
    "adaptive_swap_or_recompute",
]
VictimSelection = Literal["lowest_prio_lifo", "largest_kv"]
RecomputeCostMode = Literal["marginal", "solo"]
RejectReserveMode = Literal["prompt_plus_headroom", "prompt_plus_full_output"]

_VALID_POLICIES: tuple[PreemptionPolicy, ...] = (
    "reject_only",
    "preempt_recompute",
    "preempt_swap_cpu",
    "adaptive_swap_or_recompute",
)
_VALID_VICTIM_SELECTIONS: tuple[VictimSelection, ...] = ("lowest_prio_lifo", "largest_kv")
_VALID_RECOMP_MODES: tuple[RecomputeCostMode, ...] = ("marginal", "solo")
_VALID_REJECT_MODES: tuple[RejectReserveMode, ...] = (
    "prompt_plus_headroom",
    "prompt_plus_full_output",
)
_VALID_TPOT_MODES: tuple[TPOTSLOMode, ...] = ("mean", "p95", "p99", "max")

SIMULATION_TAG = "analytical_simulation_not_hardware_measurement"
DEFAULT_HW_KEY = "gb200_nvl72_gpu"
DEFAULT_MODEL_KEY = "llama3_70b"
DEFAULT_PRECISION: Precision = "fp8"
DEFAULT_TRANSPORT_KEY = "pcie_gen5_x16"


@dataclass(frozen=True)
class PreemptionConfig:
    """Analytical configuration for a single paged-KV decode worker."""

    hw_key: str = DEFAULT_HW_KEY
    model_key: str = DEFAULT_MODEL_KEY
    precision: Precision = DEFAULT_PRECISION
    kv_precision: Precision | None = None
    transport_key: str = DEFAULT_TRANSPORT_KEY
    token_budget: int = 1024
    max_num_seqs: int = 64
    high_watermark: float = 1.0
    low_watermark: float = 1.0
    host_swap_capacity_mb: float = 65_536.0
    swap_overlap_frac: float = 0.0
    default_slo_ttft_ms: float = DEFAULT_SLO_TTFT_LOW_MS
    default_slo_tpot_ms: float = DEFAULT_SLO_TPOT_MS
    tpot_slo_mode: TPOTSLOMode = "p95"
    kernel_overhead_ms: float = 0.5
    starvation_age_ms: float = 2_000.0
    max_preemptions_per_req: int = 8
    preemption_resume_headroom_blocks: int = 1
    victim_selection: VictimSelection = "lowest_prio_lifo"
    recompute_cost_mode: RecomputeCostMode = "marginal"
    reject_reserve_mode: RejectReserveMode = "prompt_plus_headroom"
    reject_headroom_tokens: int = 64
    shared_prefix_tokens: int = 0
    max_iters: int = 200_000

    def __post_init__(self) -> None:
        if self.token_budget < 1:
            raise ValueError(f"token_budget must be >= 1, got {self.token_budget}")
        if self.max_num_seqs < 1:
            raise ValueError(f"max_num_seqs must be >= 1, got {self.max_num_seqs}")
        if not (0.0 < self.low_watermark <= self.high_watermark <= 1.0):
            raise ValueError("watermarks must satisfy 0 < low_watermark <= high_watermark <= 1")
        if self.host_swap_capacity_mb < 0.0:
            raise ValueError("host_swap_capacity_mb must be >= 0")
        if not (0.0 <= self.swap_overlap_frac < 1.0):
            raise ValueError("swap_overlap_frac must be in [0, 1)")
        if self.default_slo_ttft_ms <= 0.0 or self.default_slo_tpot_ms <= 0.0:
            raise ValueError("default SLO thresholds must be > 0")
        if self.tpot_slo_mode not in _VALID_TPOT_MODES:
            raise ValueError(f"Unsupported tpot_slo_mode {self.tpot_slo_mode!r}")
        if self.kernel_overhead_ms < 0.0:
            raise ValueError("kernel_overhead_ms must be >= 0")
        if self.starvation_age_ms <= 0.0:
            raise ValueError("starvation_age_ms must be > 0")
        if self.max_preemptions_per_req < 1:
            raise ValueError("max_preemptions_per_req must be >= 1")
        if self.preemption_resume_headroom_blocks < 0:
            raise ValueError("preemption_resume_headroom_blocks must be >= 0")
        if self.victim_selection not in _VALID_VICTIM_SELECTIONS:
            raise ValueError(f"Unsupported victim_selection {self.victim_selection!r}")
        if self.recompute_cost_mode not in _VALID_RECOMP_MODES:
            raise ValueError(f"Unsupported recompute_cost_mode {self.recompute_cost_mode!r}")
        if self.reject_reserve_mode not in _VALID_REJECT_MODES:
            raise ValueError(f"Unsupported reject_reserve_mode {self.reject_reserve_mode!r}")
        if self.reject_headroom_tokens < 0:
            raise ValueError("reject_headroom_tokens must be >= 0")
        if self.shared_prefix_tokens < 0:
            raise ValueError("shared_prefix_tokens must be >= 0")
        if self.max_iters < 1:
            raise ValueError("max_iters must be >= 1")


@dataclass(frozen=True)
class BreakevenEstimate:
    """Analytical comparison between PCIe swap-out/in and KV recomputation."""

    seq_len: int
    uncached_tokens: int
    matched_prefix_tokens: int
    num_blocks: int
    swap_bytes: int
    h2d_bytes: int
    swap_out_ms: float
    swap_in_ms: float
    queue_delay_ms: float
    t_swap_ms: float
    t_recompute_ms: float
    chosen: Literal["swap", "recompute"]
    reason: str


@dataclass(frozen=True)
class PreemptionResult:
    """Summary metrics from an analytical decode-pool preemption simulation."""

    policy: PreemptionPolicy
    layout_label: str
    kv_mode: KVPageMode
    block_size: int
    bytes_per_token: int
    bytes_per_block: int
    pool_mb: float
    capacity_blocks: int
    capacity_tokens: int
    hw_key: str
    model_key: str
    precision: Precision
    transport_key: str
    total_requests: int
    admissible_requests: int
    completed_requests: int
    rejected_requests: int
    aborted_oom_requests: int
    good_requests: int
    goodput_pct: float
    goodput_req_s: float
    total_req_s: float
    output_tok_s: float
    ttft_p50_ms: float
    ttft_p99_ms: float
    tpot_p50_ms: float
    tpot_p99_ms: float
    max_wait_ms: float
    max_preemptions_single_req: int
    preemption_count: int
    swap_out_count: int
    swap_in_count: int
    recompute_count: int
    host_full_fallback_count: int
    total_swap_bytes: int
    total_recomputed_tokens: int
    total_swap_overhead_ms: float
    total_recompute_overhead_ms: float
    peak_block_utilization: float
    mean_block_utilization: float
    exhaustion_steps: int
    peak_host_swap_mb: float
    final_allocated_blocks: int
    final_free_blocks: int
    final_pinned_blocks: int
    final_cached_idle_blocks: int
    final_host_swap_bytes: int
    conservation_ok: bool
    zero_starvation_ok: bool
    makespan_ms: float
    iterations: int
    simulation_tag: str = SIMULATION_TAG


@dataclass
class _DecodeReq:
    """Mutable per-request state tracked across admission, decode, swap, and recompute."""

    req_idx: int
    arrival_ms: float
    session_id: str
    prefix_hash: str
    prompt_tokens: int
    output_tokens: int
    priority: int
    slo_ttft_ms: float
    slo_tpot_ms: float
    prompt_token_ids: tuple[int, ...]
    known_tokens: list[int] = field(default_factory=list)
    kv_prefilled_tokens: int = 0
    target_prefill_tokens: int = 0
    emitted_tokens: int = 0
    in_table: bool = False
    is_recompute_run: bool = False
    admitted_ms: float = 0.0
    last_progress_ms: float = 0.0
    first_token_ms: float | None = None
    last_token_ms: float | None = None
    finish_ms: float | None = None
    preemptions: int = 0
    swapped_bytes: int = 0
    rejected: bool = False
    aborted_oom: bool = False
    tbts_ms: list[float] = field(default_factory=list)
    max_pause_ms: float = 0.0

    def __post_init__(self) -> None:
        if not self.known_tokens:
            self.known_tokens = list(self.prompt_token_ids)
        if self.target_prefill_tokens == 0:
            self.target_prefill_tokens = self.prompt_tokens
        self.last_progress_ms = self.arrival_ms

    @property
    def next_generated_token_id(self) -> int:
        # Deterministic per-(req_idx, step) token ID outside shared prefix vocab range.
        seed = _stable_seed("decode_out", self.req_idx, len(self.known_tokens))
        return 10_000_000 + (seed & 0x3FFF_FFFF)


def estimate_swap_time_ms(
    num_bytes: int,
    transport: TransportSpec,
    host_ram_bw_gbs: float | None = None,
) -> float:
    """One-way DMA transfer latency (ms) over ``transport`` capped by host RAM bandwidth."""
    if num_bytes < 0:
        raise ValueError(f"num_bytes must be >= 0, got {num_bytes}")
    if num_bytes == 0:
        return 0.0
    payload_mb = num_bytes / 1e6
    eff_bw_gbs = transport.effective_bw_gbs
    if host_ram_bw_gbs is not None and host_ram_bw_gbs > 0.0:
        eff_bw_gbs = min(eff_bw_gbs, host_ram_bw_gbs)
    chunks = max(1, math.ceil(payload_mb / transport.max_chunk_mb))
    wire_ms = ((payload_mb / 1e3) / eff_bw_gbs) * 1000.0
    overhead_ms = (transport.handshake_us + chunks * transport.per_chunk_overhead_us) / 1000.0
    return overhead_ms + wire_ms


def _build_layout_aware_profile(config: PreemptionConfig, layout: KVPageLayout) -> GPUProfile:
    base = build_gpu_profile(hw=config.hw_key, model=config.model_key, precision=config.precision)
    if not base.fits_in_hbm:
        raise ValueError(
            f"Model {config.model_key!r} ({config.precision}, {base.weights_gb:.1f} GB) "
            f"does not fit in {config.hw_key!r} HBM ({base.hw.hbm_capacity_gb:.1f} GB)."
        )
    return replace(base, kv_bytes_per_token=float(layout.bytes_per_token))


def estimate_swap_vs_recompute(
    *,
    seq_len: int,
    layout: KVPageLayout,
    profile: GPUProfile,
    transport: TransportSpec,
    matched_prefix_tokens: int = 0,
    decode_ctx_lens: Sequence[int] = (),
    token_budget: int = 1024,
    kernel_overhead_ms: float = 0.5,
    queue_delay_ms: float = 0.0,
    host_swap_used_bytes: int = 0,
    host_swap_capacity_bytes: int = 65_536_000_000,
    recompute_cost_mode: RecomputeCostMode = "marginal",
    host_ram_bw_gbs: float | None = None,
) -> BreakevenEstimate:
    """Compare analytical round-trip PCIe swap latency against KV recomputation cost.

    Full physical blocks are snapshotted on D2H swap-out for durability even if
    other sequences referencing a shared prefix finish later; H2D swap-in skips
    still-cached block-aligned prefix blocks. Recompute charges incremental
    chunked-prefill latency over ``seq_len - matched_prefix_tokens`` uncached tokens.
    """
    if seq_len < 0:
        raise ValueError(f"seq_len must be >= 0, got {seq_len}")
    if matched_prefix_tokens < 0 or matched_prefix_tokens > seq_len:
        raise ValueError("matched_prefix_tokens must be in [0, seq_len]")
    if queue_delay_ms < 0.0:
        raise ValueError("queue_delay_ms must be >= 0")

    num_blocks = math.ceil(seq_len / layout.block_size) if seq_len > 0 else 0
    matched_blocks = matched_prefix_tokens // layout.block_size
    swap_bytes = num_blocks * layout.bytes_per_block
    h2d_bytes = max(0, num_blocks - matched_blocks) * layout.bytes_per_block

    ram_bw = profile.hw.ram_bw_gbs if host_ram_bw_gbs is None else host_ram_bw_gbs
    swap_out_ms = estimate_swap_time_ms(swap_bytes, transport, ram_bw)
    swap_in_ms = estimate_swap_time_ms(h2d_bytes, transport, ram_bw)
    t_swap_ms = queue_delay_ms + swap_out_ms + swap_in_ms

    uncached_tokens = seq_len - matched_prefix_tokens
    if uncached_tokens == 0:
        t_recompute_ms = 0.0
    elif recompute_cost_mode == "marginal" and len(decode_ctx_lens) > 0:
        b_dec = len(decode_ctx_lens)
        prefill_cap = max(1, token_budget - b_dec) if token_budget > b_dec else max(1, token_budget // 4)
        base_ms = estimate_iteration_ms(
            profile, (), decode_ctx_lens, kernel_overhead_ms=kernel_overhead_ms
        )
        t_recompute_ms = 0.0
        rem = uncached_tokens
        prior = matched_prefix_tokens
        while rem > 0:
            chunk = min(rem, prefill_cap)
            with_ms = estimate_iteration_ms(
                profile,
                ((chunk, prior),),
                decode_ctx_lens,
                kernel_overhead_ms=kernel_overhead_ms,
            )
            t_recompute_ms += max(0.0, with_ms - base_ms)
            prior += chunk
            rem -= chunk
    else:
        t_recompute_ms = estimate_iteration_ms(
            profile,
            ((uncached_tokens, matched_prefix_tokens),),
            (),
            kernel_overhead_ms=kernel_overhead_ms,
        )

    if host_swap_used_bytes + swap_bytes > host_swap_capacity_bytes:
        chosen: Literal["swap", "recompute"] = "recompute"
        reason = "host_ddr5_full"
    elif t_swap_ms < t_recompute_ms:
        chosen = "swap"
        reason = "t_swap_lt_t_recompute"
    else:
        chosen = "recompute"
        reason = "t_recompute_le_t_swap"

    return BreakevenEstimate(
        seq_len=seq_len,
        uncached_tokens=uncached_tokens,
        matched_prefix_tokens=matched_prefix_tokens,
        num_blocks=num_blocks,
        swap_bytes=swap_bytes,
        h2d_bytes=h2d_bytes,
        swap_out_ms=swap_out_ms,
        swap_in_ms=swap_in_ms,
        queue_delay_ms=queue_delay_ms,
        t_swap_ms=t_swap_ms,
        t_recompute_ms=t_recompute_ms,
        chosen=chosen,
        reason=reason,
    )


def generate_long_output_burst_workload(
    num_requests: int = 64,
    *,
    num_tenants: int = 12,
    num_shared_prefixes: int = 4,
    shared_prefix_prob: float = 0.70,
    mean_arrival_rate_rps: float = 28.0,
    burst_rate_multiplier: float = 5.0,
    long_output_frac: float = 0.40,
    short_prompt_range: tuple[int, int] = (128, 384),
    long_prompt_range: tuple[int, int] = (384, 1024),
    short_output_range: tuple[int, int] = (32, 96),
    long_output_range: tuple[int, int] = (384, 896),
    slo_ttft_high_ms: float = DEFAULT_SLO_TTFT_HIGH_MS,
    slo_ttft_low_ms: float = DEFAULT_SLO_TTFT_LOW_MS,
    slo_tpot_ms: float = DEFAULT_SLO_TPOT_MS,
    seed: int = 2026,
) -> list[SLORequest]:
    """Build a bursty variable-length workload driving long-output KV exhaustion.

    Reuses ``traces.generate_bursty_trace`` for MMBP arrivals, tenant IDs, and
    Zipf-weighted shared ``prefix_hash`` identifiers, then assigns bimodal
    short interactive (``priority=1``) vs. long-output burst (``priority=0``)
    lengths to reliably stress fixed paged-KV decode pools.
    """
    if num_requests < 0:
        raise ValueError("num_requests must be non-negative")
    if not (0.0 <= long_output_frac <= 1.0):
        raise ValueError("long_output_frac must be in [0, 1]")
    if num_requests == 0:
        return []

    base_trace: list[TraceRecord] = generate_bursty_trace(
        num_requests=num_requests,
        num_tenants=num_tenants,
        num_shared_prefixes=num_shared_prefixes,
        shared_prefix_prob=shared_prefix_prob,
        arrival_process="mmbp",
        mean_arrival_rate_rps=mean_arrival_rate_rps,
        burst_rate_multiplier=burst_rate_multiplier,
        burst_mean_stay_reqs=14.0,
        idle_mean_stay_reqs=6.0,
        include_expert_ids=False,
        seed=seed,
    )

    rng = np.random.default_rng(seed + 17)
    out: list[SLORequest] = []
    for rec in base_trace:
        is_long = bool(rng.random() < long_output_frac)
        if is_long:
            p_tok = int(rng.integers(long_prompt_range[0], long_prompt_range[1] + 1))
            o_tok = int(rng.integers(long_output_range[0], long_output_range[1] + 1))
            priority = 0
            slo_ttft = slo_ttft_low_ms
        else:
            p_tok = int(rng.integers(short_prompt_range[0], short_prompt_range[1] + 1))
            o_tok = int(rng.integers(short_output_range[0], short_output_range[1] + 1))
            priority = 1
            slo_ttft = slo_ttft_high_ms
        out.append(
            SLORequest(
                timestamp_ms=rec.timestamp_ms,
                session_id=rec.session_id,
                prefix_hash=rec.prefix_hash,
                prompt_tokens=p_tok,
                output_tokens=o_tok,
                priority=priority,
                slo_ttft_ms=slo_ttft,
                slo_tpot_ms=slo_tpot_ms,
            )
        )
    return out


def _normalize_request(
    req: Any,
    idx: int,
    config: PreemptionConfig,
) -> _DecodeReq:
    ts = float(req.timestamp_ms)
    session_id = str(req.session_id)
    prefix_hash = str(req.prefix_hash)
    prompt_tokens = int(req.prompt_tokens)
    output_tokens = int(req.output_tokens)
    priority = int(getattr(req, "priority", 0))
    raw_ttft = getattr(req, "slo_ttft_ms", None)
    raw_tpot = getattr(req, "slo_tpot_ms", None)
    slo_ttft_ms = float(config.default_slo_ttft_ms if raw_ttft is None else raw_ttft)
    slo_tpot_ms = float(config.default_slo_tpot_ms if raw_tpot is None else raw_tpot)

    if not math.isfinite(ts):
        raise ValueError(f"timestamp_ms must be finite, got {ts}")
    if prompt_tokens < 1 or output_tokens < 1:
        raise ValueError("prompt_tokens and output_tokens must be >= 1")
    if slo_ttft_ms <= 0.0 or slo_tpot_ms <= 0.0:
        raise ValueError("SLO thresholds must be > 0")

    shared_len = (
        min(prompt_tokens, config.shared_prefix_tokens)
        if (config.shared_prefix_tokens > 0 and prefix_hash != "")
        else 0
    )
    suffix_len = prompt_tokens - shared_len
    prefix_ids = (
        _gen_token_ids(_stable_seed("prefix", prefix_hash), shared_len, vocab_offset=1_000_000)
        if shared_len > 0
        else []
    )
    suffix_ids = (
        _gen_token_ids(_stable_seed("suffix", session_id, idx), suffix_len, vocab_offset=100)
        if suffix_len > 0
        else []
    )
    return _DecodeReq(
        req_idx=idx,
        arrival_ms=ts,
        session_id=session_id,
        prefix_hash=prefix_hash,
        prompt_tokens=prompt_tokens,
        output_tokens=output_tokens,
        priority=priority,
        slo_ttft_ms=slo_ttft_ms,
        slo_tpot_ms=slo_tpot_ms,
        prompt_token_ids=tuple(prefix_ids + suffix_ids),
    )


def _effective_priority(req: _DecodeReq, now_ms: float, cfg: PreemptionConfig) -> int:
    wait_age_ms = max(0.0, now_ms - req.last_progress_ms)
    age_boost = int(wait_age_ms // cfg.starvation_age_ms)
    shield_boost = 1000 if req.preemptions >= cfg.max_preemptions_per_req else 0
    return req.priority + age_boost + shield_boost


def _resume_eviction_priority(req: _DecodeReq, now_ms: float, cfg: PreemptionConfig) -> int:
    """Priority used when deciding if a queued waiter may preempt an active runner (no shield ratchet)."""
    wait_age_ms = max(0.0, now_ms - req.last_progress_ms)
    return req.priority + int(wait_age_ms // cfg.starvation_age_ms)


def _req_tpot_value(req: _DecodeReq, mode: TPOTSLOMode) -> float:
    if not req.tbts_ms:
        return 0.0
    if mode == "mean":
        return sum(req.tbts_ms) / len(req.tbts_ms)
    if mode == "p95":
        return _percentile(req.tbts_ms, 95)
    if mode == "p99":
        return _percentile(req.tbts_ms, 99)
    return max(req.tbts_ms)


def _resolve_capacity_blocks(
    layout: KVPageLayout,
    pool_mb: float | None,
    capacity_blocks: int | None,
) -> int:
    if capacity_blocks is not None:
        if capacity_blocks <= 0:
            raise ValueError("capacity_blocks must be positive")
        return capacity_blocks
    if pool_mb is None or pool_mb <= 0.0:
        raise ValueError("Provide either positive pool_mb or capacity_blocks")
    return max(1, int((pool_mb * 1e6) // layout.bytes_per_block))


def _available_blocks(table: PagedBlockTable) -> int:
    return table.free_blocks + table.cached_idle_blocks


def _has_blocks(table: PagedBlockTable, needed: int) -> bool:
    if table.free_blocks >= needed:
        return True
    return (table.free_blocks + table.cached_idle_blocks) >= needed


def _available_blocks_excluding(
    table: PagedBlockTable,
    matched_block_ids: Sequence[int],
    *,
    min_needed: int | None = None,
) -> int:
    """Return evictable/free blocks after reserving any cached-idle prefix blocks to be pinned."""
    if min_needed is not None and table.free_blocks >= min_needed:
        return table.free_blocks
    matched_idle = 0
    for bid in matched_block_ids:
        if table.get_page(bid).ref_count == 0:
            matched_idle += 1
    return max(0, table.free_blocks + table.cached_idle_blocks - matched_idle)


def _match_and_block_need(
    table: PagedBlockTable,
    token_ids: Sequence[int],
) -> tuple[int, tuple[int, ...], int]:
    """Side-effect-free prefix match returning ``(matched_tokens, matched_block_ids, new_blocks)``."""
    pm = table.match_prefix(token_ids, update_stats=False, touch=False)
    uncached = max(0, len(token_ids) - pm.matched_tokens)
    new_blks = math.ceil(uncached / table.block_size) if uncached > 0 else 0
    return pm.matched_tokens, pm.matched_block_ids, new_blks


def simulate_decode_preemption(
    requests: Sequence[Any],
    layout: KVPageLayout,
    policy: PreemptionPolicy = "adaptive_swap_or_recompute",
    config: PreemptionConfig | None = None,
    *,
    pool_mb: float | None = 2048.0,
    capacity_blocks: int | None = None,
) -> PreemptionResult:
    """Simulate a single decode worker's fixed paged-KV pool under memory pressure.

    This is an **analytical simulation, not hardware measurement**.
    Every step enforces pool conservation (``allocated + free == total``) and
    periodic full ``PagedBlockTable.verify_invariants()`` checks.
    """
    if policy not in _VALID_POLICIES:
        raise ValueError(f"Unsupported policy {policy!r}; expected {_VALID_POLICIES}")
    cfg = PreemptionConfig() if config is None else config
    if cfg.transport_key not in TRANSPORT_PRESETS:
        raise KeyError(
            f"Unknown transport preset {cfg.transport_key!r}; available: {sorted(TRANSPORT_PRESETS)}"
        )
    transport = TRANSPORT_PRESETS[cfg.transport_key]
    profile = _build_layout_aware_profile(cfg, layout)
    cap_blocks = _resolve_capacity_blocks(layout, pool_mb, capacity_blocks)
    eff_pool_mb = (cap_blocks * layout.bytes_per_block) / 1e6
    cap_tokens = cap_blocks * layout.block_size
    host_cap_bytes = int(cfg.host_swap_capacity_mb * 1e6)

    if not requests:
        return PreemptionResult(
            policy=policy,
            layout_label=layout.label,
            kv_mode=layout.mode,
            block_size=layout.block_size,
            bytes_per_token=layout.bytes_per_token,
            bytes_per_block=layout.bytes_per_block,
            pool_mb=eff_pool_mb,
            capacity_blocks=cap_blocks,
            capacity_tokens=cap_tokens,
            hw_key=profile.hw.key,
            model_key=profile.model.key,
            precision=profile.precision,
            transport_key=transport.key,
            total_requests=0,
            admissible_requests=0,
            completed_requests=0,
            rejected_requests=0,
            aborted_oom_requests=0,
            good_requests=0,
            goodput_pct=0.0,
            goodput_req_s=0.0,
            total_req_s=0.0,
            output_tok_s=0.0,
            ttft_p50_ms=0.0,
            ttft_p99_ms=0.0,
            tpot_p50_ms=0.0,
            tpot_p99_ms=0.0,
            max_wait_ms=0.0,
            max_preemptions_single_req=0,
            preemption_count=0,
            swap_out_count=0,
            swap_in_count=0,
            recompute_count=0,
            host_full_fallback_count=0,
            total_swap_bytes=0,
            total_recomputed_tokens=0,
            total_swap_overhead_ms=0.0,
            total_recompute_overhead_ms=0.0,
            peak_block_utilization=0.0,
            mean_block_utilization=0.0,
            exhaustion_steps=0,
            peak_host_swap_mb=0.0,
            final_allocated_blocks=0,
            final_free_blocks=cap_blocks,
            final_pinned_blocks=0,
            final_cached_idle_blocks=0,
            final_host_swap_bytes=0,
            conservation_ok=True,
            zero_starvation_ok=True,
            makespan_ms=0.0,
            iterations=0,
        )

    table = PagedBlockTable(
        layout=layout,
        capacity_blocks=cap_blocks,
        high_watermark=cfg.high_watermark,
        low_watermark=cfg.low_watermark,
        eviction_policy="lru",
    )

    sim_reqs = [_normalize_request(r, i, cfg) for i, r in enumerate(requests)]
    sim_reqs.sort(key=lambda r: (r.arrival_ms, r.req_idx))
    arrivals: deque[_DecodeReq] = deque(sim_reqs)

    waiting_new: list[_DecodeReq] = []
    swapped_out: list[_DecodeReq] = []
    recompute_pending: list[_DecodeReq] = []
    active_prefills: list[_DecodeReq] = []
    active_decodes: list[_DecodeReq] = []

    admissible_count = 0
    rejected_count = 0
    aborted_oom_count = 0
    preemption_count = 0
    swap_out_count = 0
    swap_in_count = 0
    recompute_count = 0
    host_full_fallback_count = 0
    total_swap_bytes = 0
    total_recomputed_tokens = 0
    total_swap_overhead_ms = 0.0
    total_recompute_overhead_ms = 0.0
    exhaustion_steps = 0

    host_swap_bytes = 0
    peak_host_swap_bytes = 0
    pcie_d2h_free_at = 0.0
    pcie_h2d_free_at = 0.0
    peak_util = 0.0
    util_sum = 0.0
    util_samples = 0
    conservation_ok = True

    t = arrivals[0].arrival_ms
    iterations = 0

    def _check_conservation(*, full: bool = False) -> None:
        nonlocal conservation_ok
        if table.allocated_blocks + table.free_blocks != table.capacity_blocks:
            conservation_ok = False
            raise AssertionError(
                f"Page pool leak: allocated={table.allocated_blocks}, "
                f"free={table.free_blocks}, capacity={table.capacity_blocks}"
            )
        if full:
            table.verify_invariants()

    def _admit_arrivals(now_ms: float) -> None:
        nonlocal admissible_count, rejected_count
        while arrivals and arrivals[0].arrival_ms <= now_ms:
            req = arrivals.popleft()
            max_req_blocks = math.ceil((req.prompt_tokens + req.output_tokens) / layout.block_size)
            if max_req_blocks > cap_blocks:
                req.rejected = True
                rejected_count += 1
                continue
            admissible_count += 1
            waiting_new.append(req)

    def _active_decode_ctxs() -> list[int]:
        return [len(d.known_tokens) for d in active_decodes if d.in_table]

    def _victim_sort_key(v: _DecodeReq, now_ms: float) -> tuple[int, int, float, int]:
        ep = _effective_priority(v, now_ms, cfg)
        kv_blks = len(table.get_sequence_blocks(v.req_idx)) if v.in_table else 0
        if cfg.victim_selection == "largest_kv":
            return (ep, -kv_blks, -v.arrival_ms, -v.req_idx)
        return (ep, 0, -v.arrival_ms, -v.req_idx)

    def _execute_preemption(victim: _DecodeReq, now_ms: float, *, from_list: list[_DecodeReq]) -> float:
        nonlocal preemption_count, swap_out_count, recompute_count, host_full_fallback_count
        nonlocal host_swap_bytes, peak_host_swap_bytes, pcie_d2h_free_at
        nonlocal total_swap_bytes, total_swap_overhead_ms

        from_list.remove(victim)
        seq_len = len(victim.known_tokens)
        victim_block_ids = table.get_sequence_blocks(victim.req_idx) if victim.in_table else ()
        num_blocks = len(victim_block_ids)
        swap_bytes = num_blocks * layout.bytes_per_block

        # Count prefix tokens pinned by *other* active sequences (surviving release).
        shared_pinned_blocks = 0
        for bid in victim_block_ids:
            if table.get_page(bid).ref_count > 1:
                shared_pinned_blocks += 1
            else:
                break
        matched_surviving_tokens = min(seq_len, shared_pinned_blocks * layout.block_size)

        if victim.in_table:
            table.release_sequence(victim.req_idx)
            victim.in_table = False

        victim.preemptions += 1
        victim.last_progress_ms = now_ms
        preemption_count += 1

        chosen_action: Literal["swap", "recompute"]
        if policy == "preempt_recompute":
            chosen_action = "recompute"
        elif policy == "preempt_swap_cpu":
            if host_swap_bytes + swap_bytes > host_cap_bytes:
                chosen_action = "recompute"
                host_full_fallback_count += 1
            else:
                chosen_action = "swap"
        else:
            q_delay = max(0.0, pcie_d2h_free_at - now_ms)
            est = estimate_swap_vs_recompute(
                seq_len=seq_len,
                layout=layout,
                profile=profile,
                transport=transport,
                matched_prefix_tokens=matched_surviving_tokens,
                decode_ctx_lens=_active_decode_ctxs(),
                token_budget=cfg.token_budget,
                kernel_overhead_ms=cfg.kernel_overhead_ms,
                queue_delay_ms=q_delay,
                host_swap_used_bytes=host_swap_bytes,
                host_swap_capacity_bytes=host_cap_bytes,
                recompute_cost_mode=cfg.recompute_cost_mode,
                host_ram_bw_gbs=profile.hw.ram_bw_gbs,
            )
            chosen_action = est.chosen
            if est.reason == "host_ddr5_full":
                host_full_fallback_count += 1

        exposed_ms = 0.0
        if chosen_action == "swap":
            t_d2h = estimate_swap_time_ms(swap_bytes, transport, profile.hw.ram_bw_gbs)
            start_dma = max(now_ms, pcie_d2h_free_at)
            pcie_d2h_free_at = start_dma + t_d2h
            exposed_ms = (pcie_d2h_free_at - now_ms) * (1.0 - cfg.swap_overlap_frac)
            host_swap_bytes += swap_bytes
            if host_swap_bytes > peak_host_swap_bytes:
                peak_host_swap_bytes = host_swap_bytes
            victim.swapped_bytes = swap_bytes
            swap_out_count += 1
            total_swap_bytes += swap_bytes
            total_swap_overhead_ms += exposed_ms
            swapped_out.append(victim)
        else:
            victim.kv_prefilled_tokens = 0
            victim.target_prefill_tokens = seq_len
            victim.is_recompute_run = True
            recompute_count += 1
            recompute_pending.append(victim)

        _check_conservation(full=True)
        return exposed_ms

    def _pick_victim(
        exclude: _DecodeReq,
        now_ms: float,
        *,
        allow_self: bool = False,
        only_below_prio: int | None = None,
    ) -> tuple[_DecodeReq | None, list[_DecodeReq]]:
        cands_dec: list[_DecodeReq] = [
            d for d in active_decodes if d is not exclude and d.in_table
        ]
        cands_pre: list[_DecodeReq] = [
            p for p in active_prefills if p is not exclude and p.in_table
        ]
        if only_below_prio is not None:
            cands_dec = [d for d in cands_dec if _effective_priority(d, now_ms, cfg) < only_below_prio]
            cands_pre = [p for p in cands_pre if _effective_priority(p, now_ms, cfg) < only_below_prio]

        if cands_dec:
            best = min(cands_dec, key=lambda v: _victim_sort_key(v, now_ms))
            if allow_self and exclude.in_table and _victim_sort_key(exclude, now_ms) < _victim_sort_key(best, now_ms):
                return exclude, (active_decodes if exclude in active_decodes else active_prefills)
            return best, active_decodes
        if cands_pre:
            best = min(cands_pre, key=lambda v: _victim_sort_key(v, now_ms))
            if allow_self and exclude.in_table and _victim_sort_key(exclude, now_ms) < _victim_sort_key(best, now_ms):
                return exclude, (active_decodes if exclude in active_decodes else active_prefills)
            return best, active_prefills
        return None, active_decodes

    while (
        arrivals
        or waiting_new
        or swapped_out
        or recompute_pending
        or active_prefills
        or active_decodes
    ):
        iterations += 1
        if iterations > cfg.max_iters:
            raise RuntimeError(
                f"Simulation exceeded max_iters={cfg.max_iters} (policy={policy}); possible livelock"
            )

        _admit_arrivals(t)
        if not (waiting_new or swapped_out or recompute_pending or active_prefills or active_decodes):
            if not arrivals:
                break
            t = arrivals[0].arrival_ms
            _admit_arrivals(t)

        extra_dma_ms = 0.0
        exhausted_this_step = False
        headroom = cfg.preemption_resume_headroom_blocks

        # Phase A1: Resume swapped-out and recompute-pending sequences before new arrivals.
        pending_reserved_blocks = sum(
            _match_and_block_need(table, p.known_tokens[: p.target_prefill_tokens])[2]
            for p in active_prefills
            if not p.in_table
        )
        if policy != "reject_only":
            resumable = [(r, "swap") for r in swapped_out] + [(r, "recomp") for r in recompute_pending]
            resumable.sort(key=lambda item: (-_effective_priority(item[0], t, cfg), item[0].last_progress_ms, item[0].req_idx))
            for cand, kind in resumable:
                active_cnt = len(active_prefills) + len(active_decodes)
                if active_cnt >= cfg.max_num_seqs:
                    break
                if kind == "swap":
                    matched_tok, matched_ids, need_blks = _match_and_block_need(table, cand.known_tokens)
                    req_blks = need_blks + (headroom if active_cnt > 0 else 0)
                    avail_excl = _available_blocks_excluding(
                        table, matched_ids, min_needed=req_blks + pending_reserved_blocks
                    ) - pending_reserved_blocks
                    if avail_excl < req_blks and active_cnt > 0:
                        cand_prio = _resume_eviction_priority(cand, t, cfg)
                        while avail_excl < req_blks:
                            victim, vlist = _pick_victim(cand, t, only_below_prio=cand_prio)
                            if victim is None:
                                break
                            exhausted_this_step = True
                            extra_dma_ms += _execute_preemption(victim, t, from_list=vlist)
                            matched_tok, matched_ids, need_blks = _match_and_block_need(table, cand.known_tokens)
                            req_blks = need_blks + (headroom if (len(active_prefills) + len(active_decodes)) > 0 else 0)
                            avail_excl = _available_blocks_excluding(
                                table, matched_ids, min_needed=req_blks + pending_reserved_blocks
                            ) - pending_reserved_blocks
                    active_cnt = len(active_prefills) + len(active_decodes)
                    if avail_excl >= req_blks or (
                        active_cnt == 0
                        and _available_blocks_excluding(table, matched_ids, min_needed=need_blks) >= need_blks
                    ):
                        swapped_out.remove(cand)
                        alloc = table.allocate_sequence(cand.req_idx, cand.known_tokens, update_stats=True)
                        cand.in_table = True
                        cand.admitted_ms = t
                        cand.last_progress_ms = t
                        matched_blks = matched_tok // layout.block_size
                        h2d_bytes = max(0, len(alloc.block_ids) - matched_blks) * layout.bytes_per_block
                        host_swap_bytes -= cand.swapped_bytes
                        cand.swapped_bytes = 0
                        assert host_swap_bytes >= 0
                        t_h2d = estimate_swap_time_ms(h2d_bytes, transport, profile.hw.ram_bw_gbs)
                        start_h2d = max(t, pcie_h2d_free_at)
                        pcie_h2d_free_at = start_h2d + t_h2d
                        exposed_h2d = (pcie_h2d_free_at - t) * (1.0 - cfg.swap_overlap_frac)
                        extra_dma_ms += exposed_h2d
                        swap_in_count += 1
                        total_swap_bytes += h2d_bytes
                        total_swap_overhead_ms += exposed_h2d
                        active_decodes.append(cand)
                        _check_conservation(full=True)
                else:
                    target_slice = cand.known_tokens[: cand.target_prefill_tokens]
                    matched_tok, matched_ids, _ = _match_and_block_need(table, target_slice)
                    uncached = max(0, cand.target_prefill_tokens - matched_tok)
                    need_blks = math.ceil(uncached / layout.block_size) if uncached > 0 else 0
                    req_blks = need_blks + (headroom if active_cnt > 0 else 0)
                    avail_excl = _available_blocks_excluding(
                        table, matched_ids, min_needed=req_blks + pending_reserved_blocks
                    ) - pending_reserved_blocks
                    if avail_excl < req_blks and active_cnt > 0:
                        cand_prio = _resume_eviction_priority(cand, t, cfg)
                        while avail_excl < req_blks:
                            victim, vlist = _pick_victim(cand, t, only_below_prio=cand_prio)
                            if victim is None:
                                break
                            exhausted_this_step = True
                            extra_dma_ms += _execute_preemption(victim, t, from_list=vlist)
                            matched_tok, matched_ids, _ = _match_and_block_need(table, target_slice)
                            uncached = max(0, cand.target_prefill_tokens - matched_tok)
                            need_blks = math.ceil(uncached / layout.block_size) if uncached > 0 else 0
                            req_blks = need_blks + (headroom if (len(active_prefills) + len(active_decodes)) > 0 else 0)
                            avail_excl = _available_blocks_excluding(
                                table, matched_ids, min_needed=req_blks + pending_reserved_blocks
                            ) - pending_reserved_blocks
                    active_cnt = len(active_prefills) + len(active_decodes)
                    if avail_excl >= req_blks or (
                        active_cnt == 0
                        and _available_blocks_excluding(table, matched_ids, min_needed=need_blks) >= need_blks
                    ):
                        recompute_pending.remove(cand)
                        cand.admitted_ms = t
                        cand.last_progress_ms = t
                        cand.in_table = False
                        cand.kv_prefilled_tokens = matched_tok
                        active_prefills.append(cand)
                        pending_reserved_blocks += need_blks

        # Phase A2: Admit new arrivals (strictly gated behind resuming preempted work).
        if policy == "reject_only" or (not swapped_out and not recompute_pending):
            waiting_new.sort(key=lambda r: (-_effective_priority(r, t, cfg), r.arrival_ms, r.req_idx))
            remaining_wait: list[_DecodeReq] = []
            for cand in waiting_new:
                active_cnt = len(active_prefills) + len(active_decodes)
                if policy == "reject_only":
                    if active_cnt >= cfg.max_num_seqs:
                        cand.rejected = True
                        rejected_count += 1
                        continue
                    _, matched_ids, prompt_blks = _match_and_block_need(table, cand.prompt_token_ids)
                    if cfg.reject_reserve_mode == "prompt_plus_full_output":
                        reserved = sum(
                            math.ceil((r.prompt_tokens + r.output_tokens) / layout.block_size)
                            for r in (*active_prefills, *active_decodes)
                        )
                        need_res = math.ceil((cand.prompt_tokens + cand.output_tokens) / layout.block_size)
                        can_admit = (reserved + need_res) <= cap_blocks
                    else:
                        hr_blks = math.ceil(cfg.reject_headroom_tokens / layout.block_size)
                        need_tot = prompt_blks + hr_blks
                        avail_excl = _available_blocks_excluding(
                            table, matched_ids, min_needed=need_tot + pending_reserved_blocks
                        ) - pending_reserved_blocks
                        can_admit = avail_excl >= need_tot
                    if can_admit:
                        cand.admitted_ms = t
                        cand.last_progress_ms = t
                        active_prefills.append(cand)
                        pending_reserved_blocks += prompt_blks
                    else:
                        exhausted_this_step = True
                        cand.rejected = True
                        rejected_count += 1
                else:
                    if active_cnt >= cfg.max_num_seqs:
                        remaining_wait.append(cand)
                        continue
                    _, matched_ids, need_blks = _match_and_block_need(table, cand.prompt_token_ids)
                    req_blks = need_blks + (headroom if active_cnt > 0 else 0)
                    avail_excl = _available_blocks_excluding(
                        table, matched_ids, min_needed=req_blks + pending_reserved_blocks
                    ) - pending_reserved_blocks
                    if avail_excl >= req_blks or (
                        active_cnt == 0
                        and _available_blocks_excluding(table, matched_ids, min_needed=need_blks) >= need_blks
                    ):
                        cand.admitted_ms = t
                        cand.last_progress_ms = t
                        active_prefills.append(cand)
                        pending_reserved_blocks += need_blks
                    else:
                        remaining_wait.append(cand)
            waiting_new[:] = remaining_wait

        # Phase B: Reserve 1 KV token growth per active decode (oldest / highest-priority first).
        active_decodes.sort(key=lambda d: (-_effective_priority(d, t, cfg), d.arrival_ms, d.req_idx))
        decode_batch: list[_DecodeReq] = []
        decode_ctxs: list[int] = []
        idx = 0
        while idx < len(active_decodes):
            d = active_decodes[idx]
            if not d.in_table:
                idx += 1
                continue
            b_ids = table.get_sequence_blocks(d.req_idx)
            tail_page = table.get_page(b_ids[-1])
            needs_new_block = tail_page.is_full or tail_page.ref_count > 1

            if needs_new_block and not _has_blocks(table, 1):
                exhausted_this_step = True
                if policy == "reject_only":
                    table.release_sequence(d.req_idx)
                    d.in_table = False
                    d.aborted_oom = True
                    aborted_oom_count += 1
                    active_decodes.pop(idx)
                    _check_conservation(full=True)
                    continue
                # Preempt lowest-priority/newest victim until a block is free or d itself is preempted.
                d_preempted = False
                while not _has_blocks(table, 1):
                    victim, vlist = _pick_victim(d, t, allow_self=True)
                    if victim is None:
                        # Only d remains in table; safety release if unreachable mismatch occurs.
                        extra_dma_ms += _execute_preemption(d, t, from_list=active_decodes)
                        d_preempted = True
                        break
                    extra_dma_ms += _execute_preemption(victim, t, from_list=vlist)
                    if victim is d:
                        d_preempted = True
                        break
                if d_preempted:
                    # Keep index stable after removal; refresh pointer if earlier item was removed.
                    idx = 0
                    while idx < len(active_decodes) and active_decodes[idx] in decode_batch:
                        idx += 1
                    continue

            next_tok = d.next_generated_token_id
            decode_ctxs.append(len(d.known_tokens))
            d.known_tokens.append(next_tok)
            table.append_tokens(d.req_idx, (next_tok,))
            decode_batch.append(d)
            # Re-find next index cleanly in case a preemption removed an element earlier in active_decodes.
            idx = active_decodes.index(d) + 1

        # Phase C: Fill leftover per-iteration token_budget with chunked prefills / recomputes.
        budget_left = max(0, cfg.token_budget - len(decode_batch))
        prefill_ops: list[tuple[_DecodeReq, int, int]] = []
        active_prefills.sort(key=lambda p: (-_effective_priority(p, t, cfg), p.arrival_ms, p.req_idx))
        scheduled_prefill_ids: set[int] = set()
        zero_block_done: list[_DecodeReq] = []

        while budget_left > 0:
            picked = False
            for p in list(active_prefills):
                if p.req_idx in scheduled_prefill_ids or p in zero_block_done:
                    continue
                if not p.in_table:
                    target_slice = p.known_tokens[: p.target_prefill_tokens]
                    matched_tok, matched_ids, _ = _match_and_block_need(table, target_slice)
                    p.kv_prefilled_tokens = matched_tok
                    remaining = p.target_prefill_tokens - p.kv_prefilled_tokens
                    if remaining == 0:
                        table.allocate_sequence(p.req_idx, target_slice, update_stats=True)
                        p.in_table = True
                        zero_block_done.append(p)
                        picked = True
                        break
                    chunk = min(remaining, budget_left)
                    need_c_blks = math.ceil(chunk / layout.block_size)
                    max_chunk_tok = (
                        _available_blocks_excluding(table, matched_ids, min_needed=need_c_blks)
                        * layout.block_size
                    )
                    if max_chunk_tok == 0:
                        if not decode_batch and not prefill_ops:
                            exhausted_this_step = True
                            if policy == "reject_only":
                                active_prefills.remove(p)
                                p.aborted_oom = True
                                aborted_oom_count += 1
                                picked = True
                                break
                            victim, vlist = _pick_victim(p, t, allow_self=False)
                            if victim is not None:
                                extra_dma_ms += _execute_preemption(victim, t, from_list=vlist)
                                picked = True
                                break
                        continue
                    chunk = min(chunk, max_chunk_tok)
                    end_pos = p.kv_prefilled_tokens + chunk
                    alloc_slice = p.known_tokens[:end_pos]
                    prior = p.kv_prefilled_tokens
                    table.allocate_sequence(p.req_idx, alloc_slice, update_stats=True)
                    p.in_table = True
                    prefill_ops.append((p, chunk, prior))
                    scheduled_prefill_ids.add(p.req_idx)
                    budget_left -= chunk
                    picked = True
                    break
                else:
                    remaining = p.target_prefill_tokens - p.kv_prefilled_tokens
                    if remaining == 0:
                        zero_block_done.append(p)
                        picked = True
                        break
                    chunk = min(remaining, budget_left)
                    tail_page = table.get_page(table.get_sequence_blocks(p.req_idx)[-1])
                    free_in_tail = (
                        0
                        if (tail_page.is_full or tail_page.ref_count > 1)
                        else (layout.block_size - tail_page.num_tokens)
                    )
                    need_extra_blks = math.ceil(max(0, chunk - free_in_tail) / layout.block_size)
                    extra_blks = (
                        table.free_blocks
                        if table.free_blocks >= need_extra_blks
                        else _available_blocks(table)
                    )
                    avail_tok = free_in_tail + extra_blks * layout.block_size
                    if avail_tok == 0:
                        if not decode_batch and not prefill_ops:
                            exhausted_this_step = True
                            if policy == "reject_only":
                                active_prefills.remove(p)
                                table.release_sequence(p.req_idx)
                                p.in_table = False
                                p.aborted_oom = True
                                aborted_oom_count += 1
                                picked = True
                                break
                            victim, vlist = _pick_victim(p, t, allow_self=False)
                            if victim is not None:
                                extra_dma_ms += _execute_preemption(victim, t, from_list=vlist)
                                picked = True
                                break
                        continue
                    chunk = min(chunk, avail_tok)
                    prior = p.kv_prefilled_tokens
                    append_slice = p.known_tokens[prior : prior + chunk]
                    table.append_tokens(p.req_idx, append_slice)
                    prefill_ops.append((p, chunk, prior))
                    scheduled_prefill_ids.add(p.req_idx)
                    budget_left -= chunk
                    picked = True
                    break
            if not picked:
                break

        # Handle zero-uncached-token radix-hit prefills (0 compute tokens, immediate finish).
        for p in zero_block_done:
            if p in active_prefills:
                active_prefills.remove(p)
            p.last_progress_ms = t
            if p.first_token_ms is None:
                p.first_token_ms = t
                p.last_token_ms = t
                p.emitted_tokens = 1
                p.is_recompute_run = False
                if p.emitted_tokens >= p.output_tokens:
                    p.finish_ms = t
                    table.release_sequence(p.req_idx)
                    p.in_table = False
                else:
                    active_decodes.append(p)
            else:
                p.is_recompute_run = False
                active_decodes.append(p)

        if not decode_batch and not prefill_ops and extra_dma_ms == 0.0:
            if zero_block_done:
                continue
            if arrivals and not (active_prefills or active_decodes or swapped_out or recompute_pending):
                t = max(t, arrivals[0].arrival_ms)
                continue
            raise RuntimeError(
                f"Deadlock detected at t={t:.2f} ms (policy={policy}, "
                f"alloc={table.allocated_blocks}/{cap_blocks}, wait={len(waiting_new)}, "
                f"swap={len(swapped_out)}, recomp={len(recompute_pending)}, "
                f"prefill={len(active_prefills)}, decode={len(active_decodes)})"
            )

        # Phase D: Step roofline clock and finalize tokens.
        prefill_chunks = [(c, pr) for _, c, pr in prefill_ops]
        step_ms = estimate_iteration_ms(
            profile=profile,
            prefill_chunks=prefill_chunks,
            decode_ctx_lens=decode_ctxs,
            kernel_overhead_ms=cfg.kernel_overhead_ms,
        )
        recomp_tok_now = sum(c for p, c, _ in prefill_ops if p.is_recompute_run)
        if recomp_tok_now > 0:
            total_recomputed_tokens += recomp_tok_now
            total_p_tok = sum(c for _, c, _ in prefill_ops)
            decode_only_ms = (
                estimate_iteration_ms(
                    profile=profile,
                    prefill_chunks=(),
                    decode_ctx_lens=decode_ctxs,
                    kernel_overhead_ms=cfg.kernel_overhead_ms,
                )
                if decode_ctxs
                else 0.0
            )
            total_recompute_overhead_ms += max(0.0, step_ms - decode_only_ms) * (recomp_tok_now / total_p_tok)

        t += step_ms + extra_dma_ms

        cur_util = table.allocated_blocks / cap_blocks
        if cur_util > peak_util:
            peak_util = cur_util
        util_sum += cur_util
        util_samples += 1
        if exhausted_this_step or table.allocated_blocks >= cap_blocks:
            exhaustion_steps += 1

        _check_conservation(full=(iterations % 100 == 0))

        for d in decode_batch:
            assert d.last_token_ms is not None
            tbt = t - d.last_token_ms
            d.tbts_ms.append(tbt)
            if tbt > d.max_pause_ms:
                d.max_pause_ms = tbt
            d.last_token_ms = t
            d.last_progress_ms = t
            d.emitted_tokens += 1
            if d.emitted_tokens >= d.output_tokens:
                d.finish_ms = t
                table.release_sequence(d.req_idx)
                d.in_table = False
                active_decodes.remove(d)

        for p, chunk, _ in prefill_ops:
            p.kv_prefilled_tokens += chunk
            p.last_progress_ms = t
            if p.kv_prefilled_tokens == p.target_prefill_tokens:
                active_prefills.remove(p)
                if p.first_token_ms is None:
                    p.first_token_ms = t
                    p.last_token_ms = t
                    p.emitted_tokens = 1
                    p.is_recompute_run = False
                    if p.emitted_tokens >= p.output_tokens:
                        p.finish_ms = t
                        table.release_sequence(p.req_idx)
                        p.in_table = False
                    else:
                        active_decodes.append(p)
                else:
                    p.is_recompute_run = False
                    active_decodes.append(p)

    # Final pool and host-swap conservation assertions.
    _check_conservation(full=True)
    final_alloc = table.allocated_blocks
    final_free = table.free_blocks
    final_pinned = table.pinned_blocks
    final_cached_idle = table.cached_idle_blocks
    conservation_ok = (
        conservation_ok
        and final_alloc + final_free == cap_blocks
        and final_pinned == 0
        and final_alloc == final_cached_idle
        and host_swap_bytes == 0
    )

    completed = [r for r in sim_reqs if not r.rejected and not r.aborted_oom and r.finish_ms is not None]
    if policy == "reject_only":
        zero_starvation_ok = (len(completed) + rejected_count + aborted_oom_count) == len(sim_reqs)
    else:
        zero_starvation_ok = (
            len(completed) == admissible_count
            and aborted_oom_count == 0
            and host_swap_bytes == 0
        )

    first_arrival = min(r.arrival_ms for r in sim_reqs)
    last_arrival = max(r.arrival_ms for r in sim_reqs)
    last_finish = max((r.finish_ms for r in completed if r.finish_ms is not None), default=last_arrival)
    makespan_ms = max(last_arrival, last_finish) - first_arrival
    makespan_s = max(makespan_ms / 1000.0, 1e-6)

    ttfts = [r.first_token_ms - r.arrival_ms for r in completed if r.first_token_ms is not None]
    all_tbts = [x for r in completed for x in r.tbts_ms]
    good = 0
    for r in completed:
        if r.first_token_ms is None:
            continue
        ok_ttft = (r.first_token_ms - r.arrival_ms) <= r.slo_ttft_ms
        ok_tpot = _req_tpot_value(r, cfg.tpot_slo_mode) <= r.slo_tpot_ms
        if ok_ttft and ok_tpot:
            good += 1

    total_output_tokens = sum(r.output_tokens for r in completed)
    max_wait_ms = max((r.max_pause_ms for r in completed), default=0.0)
    max_preemptions = max((r.preemptions for r in sim_reqs), default=0)

    return PreemptionResult(
        policy=policy,
        layout_label=layout.label,
        kv_mode=layout.mode,
        block_size=layout.block_size,
        bytes_per_token=layout.bytes_per_token,
        bytes_per_block=layout.bytes_per_block,
        pool_mb=eff_pool_mb,
        capacity_blocks=cap_blocks,
        capacity_tokens=cap_tokens,
        hw_key=profile.hw.key,
        model_key=profile.model.key,
        precision=profile.precision,
        transport_key=transport.key,
        total_requests=len(sim_reqs),
        admissible_requests=admissible_count,
        completed_requests=len(completed),
        rejected_requests=rejected_count,
        aborted_oom_requests=aborted_oom_count,
        good_requests=good,
        goodput_pct=(good / len(sim_reqs)) * 100.0,
        goodput_req_s=good / makespan_s,
        total_req_s=len(completed) / makespan_s,
        output_tok_s=total_output_tokens / makespan_s,
        ttft_p50_ms=_percentile(ttfts, 50),
        ttft_p99_ms=_percentile(ttfts, 99),
        tpot_p50_ms=_percentile(all_tbts, 50),
        tpot_p99_ms=_percentile(all_tbts, 99),
        max_wait_ms=max_wait_ms,
        max_preemptions_single_req=max_preemptions,
        preemption_count=preemption_count,
        swap_out_count=swap_out_count,
        swap_in_count=swap_in_count,
        recompute_count=recompute_count,
        host_full_fallback_count=host_full_fallback_count,
        total_swap_bytes=total_swap_bytes,
        total_recomputed_tokens=total_recomputed_tokens,
        total_swap_overhead_ms=total_swap_overhead_ms,
        total_recompute_overhead_ms=total_recompute_overhead_ms,
        peak_block_utilization=peak_util,
        mean_block_utilization=(util_sum / util_samples) if util_samples > 0 else 0.0,
        exhaustion_steps=exhaustion_steps,
        peak_host_swap_mb=peak_host_swap_bytes / 1e6,
        final_allocated_blocks=final_alloc,
        final_free_blocks=final_free,
        final_pinned_blocks=final_pinned,
        final_cached_idle_blocks=final_cached_idle,
        final_host_swap_bytes=host_swap_bytes,
        conservation_ok=conservation_ok,
        zero_starvation_ok=zero_starvation_ok,
        makespan_ms=makespan_ms,
        iterations=iterations,
    )


def _format_policy_table(results: Sequence[PreemptionResult]) -> list[str]:
    lines = [
        "| Layout | Policy | Comp/Rej/OOM | Goodput % (req/s) | TTFT p50/p99 (ms) | TPOT p50/p99 (ms) | Preempt (Sw/Rc/HF) | Swap OH (ms) | Recomp OH (ms) | Peak Util | Exh Steps |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        lines.append(
            f"| `{r.kv_mode.upper()}-b{r.block_size}` | `{r.policy}` | "
            f"{r.completed_requests}/{r.rejected_requests}/{r.aborted_oom_requests} | "
            f"{r.goodput_pct:.1f}% ({r.goodput_req_s:.2f}) | "
            f"{r.ttft_p50_ms:.1f}/{r.ttft_p99_ms:.1f} | "
            f"{r.tpot_p50_ms:.1f}/{r.tpot_p99_ms:.1f} | "
            f"{r.preemption_count} ({r.swap_out_count}/{r.recompute_count}/{r.host_full_fallback_count}) | "
            f"{r.total_swap_overhead_ms:.1f} | {r.total_recompute_overhead_ms:.1f} | "
            f"{r.peak_block_utilization * 100:.1f}% | {r.exhaustion_steps} |"
        )
    return lines


def run_benchmark() -> str:
    """Run analytical decode-pool preemption sweeps and return clean markdown tables.

    Uses ``### `` / ``#### `` headings and explicitly labels all metrics as
    analytical simulation, not hardware measurement.
    """
    torch.set_num_threads(1)

    cfg_base = PreemptionConfig(
        hw_key="gb200_nvl72_gpu",
        model_key="llama3_70b",
        precision="fp8",
        transport_key="pcie_gen5_x16",
        token_budget=1024,
        max_num_seqs=64,
        high_watermark=1.0,
        low_watermark=1.0,
        host_swap_capacity_mb=65_536.0,
        shared_prefix_tokens=0,
    )
    transport = TRANSPORT_PRESETS[cfg_base.transport_key]
    gqa16 = KVPageLayout.from_model_preset("llama3_70b", block_size=16, precision="fp8", mode="gqa")
    gqa64 = KVPageLayout.from_model_preset("llama3_70b", block_size=64, precision="fp8", mode="gqa")
    # Counterfactual 8.0x MLA latent ablation matching mla_kv.py / paged_kv.py ratios.
    mla16 = KVPageLayout.from_model_preset(
        "llama3_70b", block_size=16, precision="fp8", mode="mla", mla_ratio=8.0
    )
    mla64 = KVPageLayout.from_model_preset(
        "llama3_70b", block_size=64, precision="fp8", mode="mla", mla_ratio=8.0
    )

    gqa_prof = _build_layout_aware_profile(cfg_base, gqa16)
    mla_prof = _build_layout_aware_profile(cfg_base, mla16)

    # 1. Analytical breakeven table (marginal batched recompute vs PCIe Gen5 x16 swap).
    be_lines = [
        "| Layout | Seq Len | Matched Pfx | Swap (MB) | Swap Out/In (ms) | Recompute (ms) | Winner |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for layout, prof, pfx_frac in (
        (gqa16, gqa_prof, 0.0),
        (gqa16, gqa_prof, 0.75),
        (mla16, mla_prof, 0.0),
    ):
        for seq_len in (128, 256, 512, 1024, 2048, 4096):
            matched = (int(seq_len * pfx_frac) // layout.block_size) * layout.block_size
            est = estimate_swap_vs_recompute(
                seq_len=seq_len,
                layout=layout,
                profile=prof,
                transport=transport,
                matched_prefix_tokens=matched,
                decode_ctx_lens=[1024] * 8,
                token_budget=cfg_base.token_budget,
                kernel_overhead_ms=cfg_base.kernel_overhead_ms,
                recompute_cost_mode="marginal",
            )
            lbl = f"`{layout.mode.upper()}-b16`" + (f" (pfx {int(pfx_frac*100)}%)" if pfx_frac > 0 else "")
            be_lines.append(
                f"| {lbl} | {seq_len} | {matched} | {est.swap_bytes / 1e6:.1f} | "
                f"{est.t_swap_ms:.2f} | {est.t_recompute_ms:.2f} | `{est.chosen}` |"
            )

    workload = generate_long_output_burst_workload(
        num_requests=64,
        mean_arrival_rate_rps=28.0,
        burst_rate_multiplier=5.0,
        long_output_frac=0.40,
        seed=2026,
    )

    # 2. Fixed HBM KV-pool budget (2048 MB): GQA-8 hits heavy exhaustion while MLA-8.0x fits 8x more pages.
    fixed_pool_results: list[PreemptionResult] = []
    for layout in (gqa16, mla16):
        for policy in _VALID_POLICIES:
            fixed_pool_results.append(
                simulate_decode_preemption(
                    workload,
                    layout=layout,
                    policy=policy,
                    config=cfg_base,
                    pool_mb=2048.0,
                )
            )

    # 3. Equal-page-capacity stress test (512 blocks x 16 tok = 8,192 tokens): 100% exhaustion on BOTH GQA & MLA.
    eq_cap_results: list[PreemptionResult] = []
    for layout in (gqa16, mla16):
        for policy in _VALID_POLICIES:
            eq_cap_results.append(
                simulate_decode_preemption(
                    workload,
                    layout=layout,
                    policy=policy,
                    config=cfg_base,
                    capacity_blocks=512,
                )
            )

    # 4. Page-size & adaptive prefix-aware scenario (block_size 16 vs 64 + shared prefix 256 tok).
    cfg_pfx = replace(
        cfg_base,
        shared_prefix_tokens=256,
        host_swap_capacity_mb=4_096.0,
    )
    page_size_results: list[PreemptionResult] = []
    for layout, cap_blks in ((gqa16, 512), (gqa64, 128), (mla16, 512), (mla64, 128)):
        page_size_results.append(
            simulate_decode_preemption(
                workload,
                layout=layout,
                policy="adaptive_swap_or_recompute",
                config=cfg_pfx,
                capacity_blocks=cap_blks,
            )
        )

    all_ok = all(r.conservation_ok and r.zero_starvation_ok for r in (*fixed_pool_results, *eq_cap_results, *page_size_results))

    lines = [
        "### Decode-Pool Preemption, Swap & Recompute Simulation (analytical simulation, not hardware measurement)",
        "",
        f"Model: `llama3_70b` (`fp8`, `gb200_nvl72_gpu`, GQA-8 `{gqa16.bytes_per_token:,} B/tok` vs. "
        f"counterfactual MLA-8.0x `{mla16.bytes_per_token:,} B/tok` ablation). "
        f"Swap transport: `pcie_gen5_x16` (`{transport.effective_bw_gbs:.2f} GB/s` eff unidirectional, "
        f"`{transport.handshake_us:.0f} us` handshake, `{transport.per_chunk_overhead_us:.0f} us`/chunk, "
        f"`{transport.max_chunk_mb:.0f} MB` max chunk). "
        f"Workload: 64 MMBP bursty requests (`28 rps` mean, `5x` burst, `40%` long-output `384-896` tok). "
        f"Invariants across all runs: `conservation_ok & zero_starvation_ok = {all_ok}`.",
        "",
        "#### 1. Analytical Swap vs. Recompute Breakeven (`B_dec=8`, `ctx=1024`, marginal batched recompute)",
        "",
        *be_lines,
        "",
        "#### 2. Fixed HBM Pool Budget (`2048 MB`, `block_size=16`: `GQA` holds `781` blks / `12,496` tok; `MLA` holds `6,250` blks / `100,000` tok)",
        "",
        *_format_policy_table(fixed_pool_results),
        "",
        "#### 3. Equal-Capacity Exhaustion Stress (`8,192` token pool: `512` blks x `16` tok; 100% exhaustion on both `GQA` and `MLA`)",
        "",
        *_format_policy_table(eq_cap_results),
        "",
        "#### 4. Block Size & Prefix-Aware Adaptive Policy (`8,192` tok pool, `shared_prefix_tokens=256`, `4 GB` DDR5 swap cap)",
        "",
        *_format_policy_table(page_size_results),
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    print(run_benchmark())
