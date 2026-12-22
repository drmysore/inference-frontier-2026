"""Hierarchical GPU -> RAM -> NVMe MoE expert offloading simulator.

Inspired by practical CPU/NVMe/GPU MoE tiering engines such as
``JustVugg/colibri``, ``Niko1221/Strata``, and ``FareedKhan-dev/kimi-k3-in-c``.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

PolicyName = Literal["lru", "lfu", "frequency_prefetch"]
_VALID_POLICIES: tuple[PolicyName, ...] = ("lru", "lfu", "frequency_prefetch")


@dataclass(frozen=True)
class TierConfig:
    """Hardware capacities, bandwidths, and policy knobs for 3-tier MoE offloading.

    Bandwidth units are decimal GB/s and expert sizes are decimal MB, so
    ``expert_size_mb / bw_gbps`` yields transfer time directly in milliseconds.
    """

    num_experts: int = 384
    active_k: int = 6
    expert_size_mb: float = 48.0
    gpu_slots: int = 32
    ram_slots: int = 128
    gpu_bw_gbps: float = 1000.0
    pcie_bw_gbps: float = 32.0
    nvme_bw_gbps: float = 7.0
    compute_overhead_ms: float = 0.05
    ewma_alpha: float = 0.025
    fast_ewma_alpha: float = 0.2
    prefetch_depth: int = 1
    prefetch_hysteresis: float = 1.35

    def __post_init__(self) -> None:
        if self.num_experts <= 0:
            raise ValueError("num_experts must be positive")
        if not (1 <= self.active_k <= self.num_experts):
            raise ValueError("active_k must be in [1, num_experts]")
        if self.expert_size_mb <= 0:
            raise ValueError("expert_size_mb must be positive")
        if self.gpu_slots < 0 or self.ram_slots < 0:
            raise ValueError("tier slot capacities must be non-negative")
        if self.gpu_bw_gbps <= 0 or self.pcie_bw_gbps <= 0 or self.nvme_bw_gbps <= 0:
            raise ValueError("bandwidths must be positive")
        if self.compute_overhead_ms < 0:
            raise ValueError("compute_overhead_ms must be non-negative")
        if not (0.0 < self.ewma_alpha <= 1.0):
            raise ValueError("ewma_alpha must be in (0, 1]")
        if not (0.0 < self.fast_ewma_alpha <= 1.0):
            raise ValueError("fast_ewma_alpha must be in (0, 1]")
        if self.prefetch_depth < 0:
            raise ValueError("prefetch_depth must be non-negative")
        if self.prefetch_hysteresis < 1.0:
            raise ValueError("prefetch_hysteresis must be >= 1.0")

    @property
    def hbm_transfer_ms(self) -> float:
        return self.expert_size_mb / self.gpu_bw_gbps

    @property
    def pcie_transfer_ms(self) -> float:
        return self.expert_size_mb / self.pcie_bw_gbps

    @property
    def nvme_transfer_ms(self) -> float:
        return self.expert_size_mb / self.nvme_bw_gbps

    @property
    def expert_size_bytes(self) -> int:
        return int(round(self.expert_size_mb * 1_000_000))


@dataclass(frozen=True)
class TieringResult:
    """Summary metrics produced by :func:`simulate_moe_tiering`."""

    policy: PolicyName
    num_tokens: int
    total_lookups: int
    gpu_hits: int
    ram_hits: int
    nvme_misses: int
    gpu_hit_rate: float
    ram_hit_rate: float
    nvme_miss_rate: float
    fast_tier_hit_rate: float
    pcie_bytes: int
    nvme_bytes: int
    mean_step_latency_ms: float
    p95_step_latency_ms: float
    total_latency_ms: float
    tokens_per_sec: float
    max_gpu_occupancy: int
    max_ram_occupancy: int
    prefetch_issued: int = 0
    prefetch_hits: int = 0
    prefetch_wasted: int = 0

    @property
    def pcie_gb(self) -> float:
        return self.pcie_bytes / 1_000_000_000.0

    @property
    def nvme_gb(self) -> float:
        return self.nvme_bytes / 1_000_000_000.0


def generate_zipf_moe_trace(
    num_tokens: int = 400,
    num_experts: int = 384,
    active_k: int = 6,
    alpha: float = 1.25,
    seed: int = 0,
    topic_shift_at: int | None = None,
) -> list[list[int]]:
    """Generate a realistic skewed MoE router trace via Zipf sampling without replacement.

    Parameters
    ----------
    num_tokens:
        Number of decoding steps (tokens) to simulate.
    num_experts:
        Total number of routed experts in the MoE layer.
    active_k:
        Number of distinct experts activated per token.
    alpha:
        Zipf exponent controlling skewness (``0.0`` reduces to uniform random;
        typical MoE traces exhibit ``alpha`` in ``[1.0, 1.5]``).
    seed:
        Random seed for deterministic reproducibility.
    topic_shift_at:
        Optional token index at which the hot-expert ranking undergoes a random
        permutation to mimic a conversational domain/topic shift.
    """
    if num_tokens < 0:
        raise ValueError("num_tokens must be non-negative")
    if num_experts <= 0 or not (1 <= active_k <= num_experts):
        raise ValueError("invalid num_experts / active_k combination")
    if alpha < 0:
        raise ValueError("alpha must be non-negative")

    rng = np.random.default_rng(seed)
    ranks = np.arange(1, num_experts + 1, dtype=np.float64)
    weights = ranks ** (-alpha)
    probs = weights / weights.sum()

    expert_order = np.arange(num_experts, dtype=np.int64)
    shifted_order = rng.permutation(num_experts) if topic_shift_at is not None else expert_order

    trace: list[list[int]] = []
    for step in range(num_tokens):
        active_order = shifted_order if (topic_shift_at is not None and step >= topic_shift_at) else expert_order
        chosen_ranks = rng.choice(num_experts, size=active_k, replace=False, p=probs)
        trace.append([int(active_order[r]) for r in chosen_ranks])
    return trace


def generate_uniform_moe_trace(
    num_tokens: int = 400,
    num_experts: int = 384,
    active_k: int = 6,
    seed: int = 0,
) -> list[list[int]]:
    """Generate a uniform-random MoE router trace (baseline with zero skew)."""
    return generate_zipf_moe_trace(
        num_tokens=num_tokens,
        num_experts=num_experts,
        active_k=active_k,
        alpha=0.0,
        seed=seed,
    )


def _min_key_victim(
    tier: set[int],
    score_fn,
    exclude: set[int] | None = None,
) -> int | None:
    """Return the lowest-scoring resident expert in ``tier`` not in ``exclude``."""
    victim: int | None = None
    victim_key = None
    for eid in tier:
        if exclude is not None and eid in exclude:
            continue
        key = score_fn(eid)
        if victim_key is None or key < victim_key:
            victim = eid
            victim_key = key
    return victim


def simulate_moe_tiering(
    trace: Sequence[Sequence[int]] | np.ndarray,
    config: TierConfig | None = None,
    policy: PolicyName = "lru",
) -> TieringResult:
    """Simulate an exclusive 3-tier (GPU HBM / CPU DRAM / NVMe SSD) expert cache.

    Invariants enforced on every step:
    - ``len(gpu) <= config.gpu_slots``
    - ``len(ram) <= config.ram_slots``
    - ``gpu`` and ``ram`` are strictly disjoint (read-only weights backed by NVMe)

    Policies
    --------
    ``"lru"``:
        Standard least-recently-used promotion and eviction. Every missed expert
        is promoted into GPU, evicting the LRU GPU expert down to RAM and the
        LRU RAM expert out to NVMe.
    ``"lfu"``:
        Frequency-ordered placement with admission control (TinyLFU-inspired).
        Cold tail experts still pay their real PCIe/NVMe transfer latency, but
        only displace a resident GPU/RAM expert if their cumulative access count
        matches or exceeds the victim's (with recency tie-breaking).
    ``"frequency_prefetch"``:
        Short-horizon EWMA router heat with trend detection and asynchronous
        prefetching. After each step, rising experts outside GPU are prefetched
        (NVMe -> RAM or RAM -> GPU) while honoring real NVMe/PCIe engine busy
        timestamps so prefetches overlap idle bus slack rather than costing zero.
    """
    cfg = config if config is not None else TierConfig()
    if policy not in _VALID_POLICIES:
        raise ValueError(f"Unsupported policy {policy!r}; expected one of {_VALID_POLICIES}")

    num_tokens = len(trace)
    if num_tokens == 0:
        return TieringResult(
            policy=policy,
            num_tokens=0,
            total_lookups=0,
            gpu_hits=0,
            ram_hits=0,
            nvme_misses=0,
            gpu_hit_rate=0.0,
            ram_hit_rate=0.0,
            nvme_miss_rate=0.0,
            fast_tier_hit_rate=0.0,
            pcie_bytes=0,
            nvme_bytes=0,
            mean_step_latency_ms=0.0,
            p95_step_latency_ms=0.0,
            total_latency_ms=0.0,
            tokens_per_sec=0.0,
            max_gpu_occupancy=0,
            max_ram_occupancy=0,
        )

    expert_bytes = cfg.expert_size_bytes
    hbm_ms = cfg.hbm_transfer_ms
    pcie_ms = cfg.pcie_transfer_ms
    nvme_ms = cfg.nvme_transfer_ms
    alpha = cfg.ewma_alpha
    decay = 1.0 - alpha
    fast_alpha = cfg.fast_ewma_alpha
    fast_decay = 1.0 - fast_alpha

    # LRU maintains OrderedDicts for O(1) touch/eviction; frequency policies use sets + metadata.
    gpu_lru: OrderedDict[int, None] = OrderedDict()
    ram_lru: OrderedDict[int, None] = OrderedDict()
    gpu_set: set[int] = set()
    ram_set: set[int] = set()

    freq = np.zeros(cfg.num_experts, dtype=np.int64)
    last_used = np.full(cfg.num_experts, -1, dtype=np.int64)
    heat = np.zeros(cfg.num_experts, dtype=np.float64)
    fast_heat = np.zeros(cfg.num_experts, dtype=np.float64)

    # Track async prefetch arrival times so prefetches only help once completed.
    inflight_to_gpu: dict[int, float] = {}
    inflight_to_ram: dict[int, float] = {}
    prefetched_unconsumed: set[int] = set()

    gpu_hits = 0
    ram_hits = 0
    nvme_misses = 0
    pcie_bytes = 0
    nvme_bytes = 0
    prefetch_issued = 0
    prefetch_hits = 0
    prefetch_wasted = 0

    max_gpu_occ = 0
    max_ram_occ = 0

    sim_time_ms = 0.0
    pcie_free_at_ms = 0.0
    nvme_free_at_ms = 0.0
    step_latencies: list[float] = []

    def _lfu_key(eid: int) -> tuple[int, int]:
        return (int(freq[eid]), int(last_used[eid]))

    def _heat_key(eid: int) -> tuple[float, int]:
        return (float(heat[eid]), int(last_used[eid]))

    def _predicted_score(eid: int) -> float:
        rising = max(0.0, float(fast_heat[eid] - heat[eid]))
        return float(heat[eid] + 0.35 * rising)

    def _mark_evicted(eid: int) -> None:
        nonlocal prefetch_wasted
        if eid in prefetched_unconsumed:
            prefetched_unconsumed.discard(eid)
            prefetch_wasted += 1

    def _materialize_prefetches(now_ms: float) -> None:
        """Promote any async prefetches whose bus transfer completed by ``now_ms``."""
        done_ram = [eid for eid, ready in inflight_to_ram.items() if ready <= now_ms]
        for eid in done_ram:
            inflight_to_ram.pop(eid, None)
            if eid in gpu_set or eid in ram_set or cfg.ram_slots == 0:
                continue
            if len(ram_set) < cfg.ram_slots:
                ram_set.add(eid)
                prefetched_unconsumed.add(eid)
            else:
                victim = _min_key_victim(ram_set, _heat_key)
                if victim is not None and _predicted_score(eid) >= float(heat[victim]) * cfg.prefetch_hysteresis:
                    ram_set.remove(victim)
                    _mark_evicted(victim)
                    ram_set.add(eid)
                    prefetched_unconsumed.add(eid)

        done_gpu = [eid for eid, ready in inflight_to_gpu.items() if ready <= now_ms]
        for eid in done_gpu:
            inflight_to_gpu.pop(eid, None)
            if eid in gpu_set or cfg.gpu_slots == 0:
                continue
            if len(gpu_set) < cfg.gpu_slots:
                ram_set.discard(eid)
                gpu_set.add(eid)
                prefetched_unconsumed.add(eid)
            else:
                victim = _min_key_victim(gpu_set, _heat_key)
                if victim is not None and _predicted_score(eid) >= float(heat[victim]) * cfg.prefetch_hysteresis:
                    gpu_set.remove(victim)
                    _mark_evicted(victim)
                    gpu_set.add(eid)
                    if eid in ram_set:
                        ram_set.remove(eid)
                        ram_set.add(victim)
                    elif len(ram_set) < cfg.ram_slots:
                        ram_set.add(victim)
                    elif cfg.ram_slots > 0:
                        r_victim = _min_key_victim(ram_set, _heat_key)
                        if r_victim is not None and float(heat[victim]) >= float(heat[r_victim]):
                            ram_set.remove(r_victim)
                            _mark_evicted(r_victim)
                            ram_set.add(victim)
                    prefetched_unconsumed.add(eid)

    def _admit_with_score(eid: int, was_ram: bool, step_active: set[int], score_fn) -> None:
        """Admission-controlled exclusive GPU/RAM placement for frequency policies."""
        if eid in gpu_set:
            return
        incoming_key = score_fn(eid)

        # Step 1: Try inserting into GPU.
        if cfg.gpu_slots > 0:
            if len(gpu_set) < cfg.gpu_slots:
                if was_ram:
                    ram_set.discard(eid)
                gpu_set.add(eid)
                return
            gpu_victim = _min_key_victim(gpu_set, score_fn, exclude=step_active)
            if gpu_victim is not None and incoming_key >= score_fn(gpu_victim):
                gpu_set.remove(gpu_victim)
                gpu_set.add(eid)
                if was_ram:
                    # Swap victim directly into the RAM slot vacated by eid.
                    ram_set.discard(eid)
                    if cfg.ram_slots > 0:
                        ram_set.add(gpu_victim)
                elif cfg.ram_slots > 0:
                    if len(ram_set) < cfg.ram_slots:
                        ram_set.add(gpu_victim)
                    else:
                        ram_victim = _min_key_victim(ram_set, score_fn, exclude=step_active)
                        if ram_victim is not None and score_fn(gpu_victim) >= score_fn(ram_victim):
                            ram_set.remove(ram_victim)
                            _mark_evicted(ram_victim)
                            ram_set.add(gpu_victim)
                else:
                    _mark_evicted(gpu_victim)
                return

        # Step 2: Not admitted to GPU; if it came from NVMe, try admitting into RAM.
        if not was_ram and cfg.ram_slots > 0:
            if len(ram_set) < cfg.ram_slots:
                ram_set.add(eid)
                return
            ram_victim = _min_key_victim(ram_set, score_fn, exclude=step_active)
            if ram_victim is not None and incoming_key >= score_fn(ram_victim):
                ram_set.remove(ram_victim)
                _mark_evicted(ram_victim)
                ram_set.add(eid)

    for step_idx, raw_experts in enumerate(trace):
        experts = [int(e) for e in raw_experts]
        for eid in experts:
            if not (0 <= eid < cfg.num_experts):
                raise ValueError(f"expert id {eid} out of range [0, {cfg.num_experts})")

        if policy == "frequency_prefetch":
            _materialize_prefetches(sim_time_ms)

        step_active = set(experts)
        step_gpu_hits = 0
        step_ram_hits = 0
        step_nvme_misses = 0

        pending_nvme_ms = 0.0
        pending_pcie_ms = 0.0
        prefetch_wait_end_ms = sim_time_ms

        for eid in experts:
            in_gpu = (eid in gpu_lru) if policy == "lru" else (eid in gpu_set)
            in_ram = (eid in ram_lru) if policy == "lru" else (eid in ram_set)

            if in_gpu:
                step_gpu_hits += 1
                if policy == "lru":
                    gpu_lru.move_to_end(eid)
                elif policy == "frequency_prefetch" and eid in prefetched_unconsumed:
                    prefetch_hits += 1
                    prefetched_unconsumed.discard(eid)
                if eid in inflight_to_gpu:
                    inflight_to_gpu.pop(eid, None)
            elif in_ram:
                step_ram_hits += 1
                pcie_bytes += expert_bytes
                if policy == "frequency_prefetch" and eid in prefetched_unconsumed:
                    prefetch_hits += 1
                    prefetched_unconsumed.discard(eid)
                # If already being promoted asynchronously to GPU, wait only for remainder.
                if policy == "frequency_prefetch" and eid in inflight_to_gpu:
                    ready_at = inflight_to_gpu.pop(eid)
                    prefetch_wait_end_ms = max(prefetch_wait_end_ms, ready_at)
                else:
                    pending_pcie_ms += pcie_ms
            else:
                step_nvme_misses += 1
                if policy == "frequency_prefetch" and eid in inflight_to_ram:
                    # Wait for in-flight NVMe read to finish, then pull from RAM over PCIe.
                    ready_at = inflight_to_ram.pop(eid)
                    prefetch_wait_end_ms = max(prefetch_wait_end_ms, ready_at)
                    pending_pcie_ms += pcie_ms
                    pcie_bytes += expert_bytes
                else:
                    nvme_bytes += expert_bytes
                    pcie_bytes += expert_bytes
                    pending_nvme_ms += nvme_ms
                    pending_pcie_ms += pcie_ms

        # Update metadata and placement after classifying all active experts in this step.
        if policy == "lru":
            for eid in experts:
                if eid in gpu_lru:
                    continue
                was_ram = eid in ram_lru
                if was_ram:
                    ram_lru.pop(eid)
                if cfg.gpu_slots > 0:
                    if len(gpu_lru) >= cfg.gpu_slots:
                        evicted_gpu, _ = gpu_lru.popitem(last=False)
                        if cfg.ram_slots > 0:
                            if len(ram_lru) >= cfg.ram_slots:
                                ram_lru.popitem(last=False)
                            ram_lru[evicted_gpu] = None
                    gpu_lru[eid] = None
                elif cfg.ram_slots > 0 and not was_ram:
                    if len(ram_lru) >= cfg.ram_slots:
                        ram_lru.popitem(last=False)
                    ram_lru[eid] = None
            cur_gpu_occ = len(gpu_lru)
            cur_ram_occ = len(ram_lru)
        else:
            # Update router statistics for this step.
            if policy == "frequency_prefetch":
                heat *= decay
                fast_heat *= fast_decay
                for eid in experts:
                    heat[eid] += alpha
                    fast_heat[eid] += fast_alpha
            for eid in experts:
                freq[eid] += 1
                last_used[eid] = step_idx

            score_fn = _lfu_key if policy == "lfu" else _heat_key
            for eid in experts:
                if eid in gpu_set:
                    continue
                was_ram = eid in ram_set
                _admit_with_score(eid, was_ram=was_ram, step_active=step_active, score_fn=score_fn)
            cur_gpu_occ = len(gpu_set)
            cur_ram_occ = len(ram_set)

        # Track capacity invariants.
        if cur_gpu_occ > max_gpu_occ:
            max_gpu_occ = cur_gpu_occ
        if cur_ram_occ > max_ram_occ:
            max_ram_occ = cur_ram_occ

        # Advance pipelined bus clocks for demand transfers in this step.
        hbm_done_ms = sim_time_ms + cfg.compute_overhead_ms + len(experts) * hbm_ms

        nvme_done_ms = sim_time_ms
        if pending_nvme_ms > 0.0:
            nvme_start = max(sim_time_ms, nvme_free_at_ms)
            nvme_done_ms = nvme_start + pending_nvme_ms
            nvme_free_at_ms = nvme_done_ms

        pcie_done_ms = sim_time_ms
        if pending_pcie_ms > 0.0:
            pcie_start = max(sim_time_ms, pcie_free_at_ms)
            # When fetching from NVMe, PCIe staging overlaps all experts except the final tail.
            if pending_nvme_ms > 0.0:
                pcie_done_ms = max(pcie_start + pending_pcie_ms, nvme_done_ms + pcie_ms)
            else:
                pcie_done_ms = pcie_start + pending_pcie_ms
            pcie_free_at_ms = pcie_done_ms

        step_end_ms = max(hbm_done_ms, pcie_done_ms, prefetch_wait_end_ms)
        step_latencies.append(step_end_ms - sim_time_ms)
        sim_time_ms = step_end_ms

        gpu_hits += step_gpu_hits
        ram_hits += step_ram_hits
        nvme_misses += step_nvme_misses

        # Schedule asynchronous rising-expert prefetches for frequency_prefetch.
        if policy == "frequency_prefetch" and cfg.prefetch_depth > 0:
            gpu_victim = _min_key_victim(gpu_set, _heat_key) if len(gpu_set) >= cfg.gpu_slots and cfg.gpu_slots > 0 else None
            ram_victim = _min_key_victim(ram_set, _heat_key) if len(ram_set) >= cfg.ram_slots and cfg.ram_slots > 0 else None
            gpu_thresh = (float(heat[gpu_victim]) * cfg.prefetch_hysteresis) if gpu_victim is not None else 0.0
            ram_thresh = (float(heat[ram_victim]) * cfg.prefetch_hysteresis) if ram_victim is not None else 0.0

            candidates = []
            for eid in range(cfg.num_experts):
                if eid in gpu_set or eid in inflight_to_gpu or eid in inflight_to_ram:
                    continue
                if freq[eid] < 2 or fast_heat[eid] <= heat[eid]:
                    continue
                score = _predicted_score(eid)
                if score <= 0.0:
                    continue
                if eid in ram_set and cfg.gpu_slots > 0:
                    base_ok = (gpu_victim is None) or (float(heat[eid]) >= 0.75 * float(heat[gpu_victim]))
                    if base_ok and (gpu_victim is None or score >= gpu_thresh):
                        candidates.append((score - gpu_thresh, score, eid, "ram_to_gpu"))
                elif eid not in ram_set and cfg.ram_slots > 0:
                    base_ok = (ram_victim is None) or (float(heat[eid]) >= 0.75 * float(heat[ram_victim]))
                    if base_ok and (ram_victim is None or score >= ram_thresh):
                        candidates.append((score - ram_thresh, score, eid, "nvme_to_ram"))

            # Prefer rising experts with the largest margin over their target victim.
            candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
            issued_here = 0
            for _margin, _score, eid, action in candidates:
                if issued_here >= cfg.prefetch_depth:
                    break
                if action == "ram_to_gpu":
                    # Only issue when PCIe is idle so speculative copies don't block demand misses.
                    if pcie_free_at_ms <= sim_time_ms:
                        ready = sim_time_ms + pcie_ms
                        pcie_free_at_ms = ready
                        inflight_to_gpu[eid] = ready
                        pcie_bytes += expert_bytes
                        prefetch_issued += 1
                        issued_here += 1
                else:
                    if nvme_free_at_ms <= sim_time_ms:
                        ready = sim_time_ms + nvme_ms
                        nvme_free_at_ms = ready
                        inflight_to_ram[eid] = ready
                        nvme_bytes += expert_bytes
                        prefetch_issued += 1
                        issued_here += 1

    if policy == "frequency_prefetch":
        prefetch_wasted += len(prefetched_unconsumed) + len(inflight_to_gpu) + len(inflight_to_ram)

    total_lookups = gpu_hits + ram_hits + nvme_misses
    gpu_hit_rate = gpu_hits / total_lookups
    ram_hit_rate = ram_hits / total_lookups
    nvme_miss_rate = nvme_misses / total_lookups
    mean_lat = float(np.mean(step_latencies))
    p95_lat = float(np.percentile(step_latencies, 95))
    total_lat = float(sim_time_ms)
    tokens_per_sec = (num_tokens / (total_lat / 1000.0)) if total_lat > 0 else 0.0

    return TieringResult(
        policy=policy,
        num_tokens=num_tokens,
        total_lookups=total_lookups,
        gpu_hits=gpu_hits,
        ram_hits=ram_hits,
        nvme_misses=nvme_misses,
        gpu_hit_rate=gpu_hit_rate,
        ram_hit_rate=ram_hit_rate,
        nvme_miss_rate=nvme_miss_rate,
        fast_tier_hit_rate=gpu_hit_rate + ram_hit_rate,
        pcie_bytes=pcie_bytes,
        nvme_bytes=nvme_bytes,
        mean_step_latency_ms=mean_lat,
        p95_step_latency_ms=p95_lat,
        total_latency_ms=total_lat,
        tokens_per_sec=tokens_per_sec,
        max_gpu_occupancy=max_gpu_occ,
        max_ram_occupancy=max_ram_occ,
        prefetch_issued=prefetch_issued,
        prefetch_hits=prefetch_hits,
        prefetch_wasted=prefetch_wasted,
    )
