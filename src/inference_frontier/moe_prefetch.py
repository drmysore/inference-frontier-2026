"""Router-lookahead speculative expert prefetch over 3-tier GPU -> RAM -> NVMe MoE offloading.

Analytical discrete-event simulation (not hardware measurement) extending
:mod:`inference_frontier.moe_tiering` to a multi-layer MoE token stream where
layer ``L``'s hidden state / next-layer router predicts layer ``L + d``'s top-k
experts with configurable accuracy ``p_hit`` and lookahead depth ``d``.

Models:
- Dedicated per-layer speculative staging buffers (avoiding cache pollution and
  slot-pool data races, mirroring ``drumih/turbo-fieldfare``'s separate stage).
- Shared PCIe and NVMe bus queues across layers, capturing real head-of-line
  blocking / bus contention stalls from in-flight speculative transfers.
- Wasted-prefetch bandwidth penalties for mispredicted experts transferred over
  NVMe and/or PCIe and discarded unconsumed.
- Apples-to-apples comparison against :func:`inference_frontier.moe_tiering.simulate_moe_tiering`
  (``lru``, ``lfu``, ``frequency_prefetch``) on both Zipf and temporal-bursty traces.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch

from inference_frontier.moe_tiering import (
    TierConfig,
    TieringResult,
    generate_zipf_moe_trace,
    simulate_moe_tiering,
)

BasePolicy = Literal["lfu", "lru"]
MispredMode = Literal["uniform", "marginal"]
TraceType = Literal["zipf", "bursty"]


@dataclass(frozen=True)
class LookaheadConfig:
    """Knobs controlling router-lookahead speculative expert prefetch."""

    lookahead_depth: int = 1
    p_hit: float = 0.85
    max_prefetch_per_layer: int | None = None
    prefetch_nvme_to_gpu: bool = True
    bus_idle_only: bool = False
    base_policy: BasePolicy = "lfu"
    mispred_mode: MispredMode = "uniform"
    seed: int = 0

    def __post_init__(self) -> None:
        if self.lookahead_depth < 0:
            raise ValueError("lookahead_depth must be non-negative")
        if not (0.0 <= self.p_hit <= 1.0):
            raise ValueError("p_hit must be in [0.0, 1.0]")
        if self.max_prefetch_per_layer is not None and self.max_prefetch_per_layer < 0:
            raise ValueError("max_prefetch_per_layer must be non-negative or None")
        if self.base_policy not in ("lfu", "lru"):
            raise ValueError(f"Unsupported base_policy {self.base_policy!r}; expected 'lfu' or 'lru'")
        if self.mispred_mode not in ("uniform", "marginal"):
            raise ValueError(f"Unsupported mispred_mode {self.mispred_mode!r}; expected 'uniform' or 'marginal'")


@dataclass(frozen=True)
class PrefetchResult:
    """Summary metrics for a multi-layer 3-tier MoE simulation run."""

    policy: str
    num_tokens: int
    num_layers: int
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
    lookahead_depth: int = 0
    p_hit: float = 0.0
    base_policy: str = "lfu"
    router_predictions: int = 0
    router_correct: int = 0
    prefetch_issued: int = 0
    prefetch_hits: int = 0
    prefetch_wasted: int = 0
    prefetch_full_hits: int = 0
    prefetch_partial_hits: int = 0
    prefetch_pcie_bytes: int = 0
    prefetch_nvme_bytes: int = 0
    wasted_pcie_bytes: int = 0
    wasted_nvme_bytes: int = 0
    contention_stall_ms: float = 0.0
    notes: str = ""

    @property
    def pcie_gb(self) -> float:
        return self.pcie_bytes / 1_000_000_000.0

    @property
    def nvme_gb(self) -> float:
        return self.nvme_bytes / 1_000_000_000.0

    @property
    def total_bandwidth_gb(self) -> float:
        return (self.pcie_bytes + self.nvme_bytes) / 1_000_000_000.0

    @property
    def wasted_pcie_gb(self) -> float:
        return self.wasted_pcie_bytes / 1_000_000_000.0

    @property
    def wasted_nvme_gb(self) -> float:
        return self.wasted_nvme_bytes / 1_000_000_000.0

    @property
    def wasted_bandwidth_gb(self) -> float:
        return (self.wasted_pcie_bytes + self.wasted_nvme_bytes) / 1_000_000_000.0

    @property
    def router_recall(self) -> float:
        return (self.router_correct / self.router_predictions) if self.router_predictions > 0 else 0.0

    @property
    def prefetch_accuracy(self) -> float:
        return (self.prefetch_hits / self.prefetch_issued) if self.prefetch_issued > 0 else 0.0


def generate_bursty_moe_trace(
    num_tokens: int = 200,
    num_experts: int = 384,
    active_k: int = 6,
    burst_length: int = 24,
    hot_pool_size: int = 20,
    burst_prob: float = 0.85,
    seed: int = 0,
) -> list[list[int]]:
    """Generate a temporal-bursty single-layer MoE trace with phase switches.

    Each burst phase selects a distinct hot pool of ``hot_pool_size`` experts.
    On every token, each of the ``active_k`` draws hits the active hot pool with
    probability ``burst_prob`` and the remaining cold pool otherwise (without
    replacement). A new phase starts approximately every ``burst_length`` tokens.
    """
    if num_tokens < 0:
        raise ValueError("num_tokens must be non-negative")
    if num_experts <= 0 or not (1 <= active_k <= num_experts):
        raise ValueError("invalid num_experts / active_k combination")
    if burst_length <= 0:
        raise ValueError("burst_length must be positive")
    if not (1 <= hot_pool_size <= num_experts):
        raise ValueError("hot_pool_size must be in [1, num_experts]")
    if not (0.0 <= burst_prob <= 1.0):
        raise ValueError("burst_prob must be in [0.0, 1.0]")

    rng = np.random.default_rng(seed)
    all_experts = np.arange(num_experts, dtype=np.int64)
    switch_prob = 1.0 / burst_length

    def _new_hot_pool(prev_hot: set[int] | None = None) -> list[int]:
        if prev_hot is not None and num_experts - len(prev_hot) >= hot_pool_size:
            candidates = np.array([e for e in range(num_experts) if e not in prev_hot], dtype=np.int64)
            return [int(x) for x in rng.choice(candidates, size=hot_pool_size, replace=False)]
        return [int(x) for x in rng.choice(all_experts, size=hot_pool_size, replace=False)]

    hot_pool = _new_hot_pool()
    hot_set = set(hot_pool)
    cold_pool = [e for e in range(num_experts) if e not in hot_set]

    trace: list[list[int]] = []
    for step in range(num_tokens):
        if step > 0 and rng.random() < switch_prob:
            hot_pool = _new_hot_pool(hot_set)
            hot_set = set(hot_pool)
            cold_pool = [e for e in range(num_experts) if e not in hot_set]

        chosen: list[int] = []
        chosen_set: set[int] = set()
        avail_hot = list(hot_pool)
        avail_cold = list(cold_pool)

        for _ in range(active_k):
            want_hot = rng.random() < burst_prob
            if want_hot and avail_hot:
                idx = int(rng.integers(0, len(avail_hot)))
                eid = avail_hot.pop(idx)
            elif avail_cold:
                idx = int(rng.integers(0, len(avail_cold)))
                eid = avail_cold.pop(idx)
            else:
                idx = int(rng.integers(0, len(avail_hot)))
                eid = avail_hot.pop(idx)
            if eid not in chosen_set:
                chosen.append(eid)
                chosen_set.add(eid)
        trace.append(chosen)
    return trace


def generate_multilayer_moe_trace(
    num_tokens: int = 200,
    num_layers: int = 12,
    config: TierConfig | None = None,
    trace_type: TraceType = "zipf",
    alpha: float = 1.25,
    topic_shift_at: int | None = None,
    burst_length: int = 24,
    hot_pool_size: int = 20,
    burst_prob: float = 0.85,
    seed: int = 0,
) -> list[list[list[int]]]:
    """Generate a multi-layer MoE trace indexed as ``trace[token][layer] -> list[int]``."""
    cfg = config if config is not None else TierConfig()
    if num_tokens < 0:
        raise ValueError("num_tokens must be non-negative")
    if num_layers <= 0:
        raise ValueError("num_layers must be positive")
    if trace_type not in ("zipf", "bursty"):
        raise ValueError(f"Unsupported trace_type {trace_type!r}; expected 'zipf' or 'bursty'")

    per_layer: list[list[list[int]]] = []
    for layer_idx in range(num_layers):
        layer_seed = seed + layer_idx * 10007
        if trace_type == "zipf":
            per_layer.append(
                generate_zipf_moe_trace(
                    num_tokens=num_tokens,
                    num_experts=cfg.num_experts,
                    active_k=cfg.active_k,
                    alpha=alpha,
                    seed=layer_seed,
                    topic_shift_at=topic_shift_at,
                )
            )
        else:
            per_layer.append(
                generate_bursty_moe_trace(
                    num_tokens=num_tokens,
                    num_experts=cfg.num_experts,
                    active_k=cfg.active_k,
                    burst_length=burst_length,
                    hot_pool_size=hot_pool_size,
                    burst_prob=burst_prob,
                    seed=layer_seed,
                )
            )

    return [[per_layer[l_idx][t_idx] for l_idx in range(num_layers)] for t_idx in range(num_tokens)]


def aggregate_baseline_tiering(
    trace: Sequence[Sequence[Sequence[int]]],
    config: TierConfig | None = None,
    policy: Literal["lru", "lfu", "frequency_prefetch"] = "lru",
) -> PrefetchResult:
    """Run ``moe_tiering.simulate_moe_tiering`` per layer and aggregate across layers.

    Each ``frequency_prefetch`` transfer in :mod:`inference_frontier.moe_tiering`
    moves exactly one ``expert_size_bytes`` hop (either PCIe for ``ram_to_gpu``
    or NVMe for ``nvme_to_ram``). Unconsumed prefetches therefore waste
    ``(prefetch_issued - prefetch_hits) * expert_size_bytes`` in combined
    PCIe+NVMe bytes. Because ``TieringResult`` does not split wasted bytes by
    link, this combined total is recorded in ``wasted_pcie_bytes`` (with
    ``wasted_nvme_bytes=0``) and documented in ``notes``.
    """
    cfg = config if config is not None else TierConfig()
    num_tokens = len(trace)
    if num_tokens == 0:
        return PrefetchResult(
            policy=policy,
            num_tokens=0,
            num_layers=0,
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
            base_policy=policy,
        )

    num_layers = len(trace[0])
    if num_layers == 0:
        raise ValueError("trace must contain at least one layer")

    layer_results: list[TieringResult] = []
    for l_idx in range(num_layers):
        layer_trace = [trace[t_idx][l_idx] for t_idx in range(num_tokens)]
        layer_results.append(simulate_moe_tiering(layer_trace, cfg, policy=policy))

    gpu_hits = sum(r.gpu_hits for r in layer_results)
    ram_hits = sum(r.ram_hits for r in layer_results)
    nvme_misses = sum(r.nvme_misses for r in layer_results)
    total_lookups = sum(r.total_lookups for r in layer_results)
    pcie_bytes = sum(r.pcie_bytes for r in layer_results)
    nvme_bytes = sum(r.nvme_bytes for r in layer_results)
    total_latency_ms = sum(r.total_latency_ms for r in layer_results)
    max_gpu_occ = max(r.max_gpu_occupancy for r in layer_results)
    max_ram_occ = max(r.max_ram_occupancy for r in layer_results)
    pf_issued = sum(r.prefetch_issued for r in layer_results)
    pf_hits = sum(r.prefetch_hits for r in layer_results)
    pf_wasted = sum(r.prefetch_wasted for r in layer_results)

    # Every frequency_prefetch transfer in moe_tiering moves 1 hop = expert_size_bytes
    # across either PCIe or NVMe, without reporting the link split on wasted items.
    unconsumed_pf = pf_issued - pf_hits
    wasted_bytes_combined = unconsumed_pf * cfg.expert_size_bytes

    tokens_per_sec = (num_tokens / (total_latency_ms / 1000.0)) if total_latency_ms > 0.0 else 0.0
    mean_step_lat = total_latency_ms / (num_tokens * num_layers)
    p95_step_lat = float(np.mean([r.p95_step_latency_ms for r in layer_results]))

    note = ""
    if policy == "frequency_prefetch":
        note = "wasted_bytes combined (unsplit PCIe+NVMe) from (issued - hits) * expert_size_bytes"

    return PrefetchResult(
        policy=policy,
        num_tokens=num_tokens,
        num_layers=num_layers,
        total_lookups=total_lookups,
        gpu_hits=gpu_hits,
        ram_hits=ram_hits,
        nvme_misses=nvme_misses,
        gpu_hit_rate=gpu_hits / total_lookups,
        ram_hit_rate=ram_hits / total_lookups,
        nvme_miss_rate=nvme_misses / total_lookups,
        fast_tier_hit_rate=(gpu_hits + ram_hits) / total_lookups,
        pcie_bytes=pcie_bytes,
        nvme_bytes=nvme_bytes,
        mean_step_latency_ms=mean_step_lat,
        p95_step_latency_ms=p95_step_lat,
        total_latency_ms=total_latency_ms,
        tokens_per_sec=tokens_per_sec,
        max_gpu_occupancy=max_gpu_occ,
        max_ram_occupancy=max_ram_occ,
        base_policy=policy,
        prefetch_issued=pf_issued,
        prefetch_hits=pf_hits,
        prefetch_wasted=pf_wasted,
        wasted_pcie_bytes=wasted_bytes_combined,
        wasted_nvme_bytes=0,
        notes=note,
    )


def _min_key_victim(tier: set[int], score_fn, exclude: set[int] | None = None) -> int | None:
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


class _BusQueue:
    """Sorted non-overlapping busy-interval tracker for a single DMA or NVMe bus.

    Allows gap-filling so a short PCIe transfer can run during the idle window
    while a separate NVMe read has not yet reached its PCIe staging phase.
    """

    def __init__(self) -> None:
        self._intervals: list[tuple[float, float]] = []

    def prune(self, now_ms: float) -> None:
        # Keep only intervals that finish strictly after now_ms.
        kept: list[tuple[float, float]] = []
        for s, e in self._intervals:
            if e > now_ms:
                kept.append((s, e))
        self._intervals = kept

    def is_idle(self, now_ms: float, duration_ms: float) -> bool:
        if duration_ms <= 0.0:
            return True
        target_end = now_ms + duration_ms
        for s, e in self._intervals:
            if e <= now_ms:
                continue
            if s >= target_end:
                break
            return False
        return True

    def reserve(self, earliest_ms: float, duration_ms: float) -> tuple[float, float]:
        """Reserve the earliest free ``[start, start + duration_ms)`` interval >= ``earliest_ms``."""
        if duration_ms <= 0.0:
            return earliest_ms, earliest_ms
        start = earliest_ms
        idx = 0
        n = len(self._intervals)
        while idx < n:
            s, e = self._intervals[idx]
            if e <= start:
                idx += 1
                continue
            if start + duration_ms <= s + 1e-12:
                break
            start = e
            idx += 1
        end = start + duration_ms
        self._intervals.insert(idx, (start, end))
        return start, end


@dataclass
class _StagedEntry:
    """In-flight or completed speculative transfer targeting a specific ``(token, layer)``."""

    target_step: int
    expert_id: int
    target_tier: Literal["gpu", "ram"]
    ready_at_ms: float
    pcie_bytes: int
    nvme_bytes: int


def simulate_router_lookahead(
    trace: Sequence[Sequence[Sequence[int]]],
    config: TierConfig | None = None,
    lookahead: LookaheadConfig | None = None,
) -> PrefetchResult:
    """Simulate a multi-layer MoE token stream with router-lookahead prefetch.

    At linear step ``s = t * num_layers + l``, the simulator:
    1. Resolves demand lookups for ``trace[t][l]`` against layer ``l``'s resident
       GPU cache, any speculative staging entries targeting step ``s``, and
       layer ``l``'s resident RAM cache (falling back to NVMe).
    2. Computes layer latency under shared PCIe and NVMe interval queues
       (gap-filling enabled, no phantom PCIe blocking during NVMe reads),
       recording exact bus contention delay whenever demand waits behind
       speculative transfers.
    3. Discards unconsumed stage entries targeting step ``s`` (charging their
       transferred bytes to ``wasted_pcie_bytes`` / ``wasted_nvme_bytes``).
    4. Updates layer ``l``'s exclusive GPU/RAM caches (no pollution from wrong
       speculative predictions, mirroring ``turbo-fieldfare``'s separate stage).
    5. If ``lookahead.lookahead_depth > 0``, predicts step ``s + d``'s top-k
       experts with accuracy ``p_hit`` and enqueues non-resident candidates onto
       the shared NVMe/PCIe buses.
    """
    cfg = config if config is not None else TierConfig()
    lh = lookahead if lookahead is not None else LookaheadConfig()

    num_tokens = len(trace)
    if num_tokens == 0:
        return PrefetchResult(
            policy="router_lookahead",
            num_tokens=0,
            num_layers=0,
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
            lookahead_depth=lh.lookahead_depth,
            p_hit=lh.p_hit,
            base_policy=lh.base_policy,
        )

    num_layers = len(trace[0])
    if num_layers == 0:
        raise ValueError("trace must contain at least one layer")
    total_steps = num_tokens * num_layers

    # Validate trace bounds once up front.
    for t_idx in range(num_tokens):
        if len(trace[t_idx]) != num_layers:
            raise ValueError(f"token {t_idx} has {len(trace[t_idx])} layers; expected {num_layers}")
        for l_idx in range(num_layers):
            for eid in trace[t_idx][l_idx]:
                if not (0 <= int(eid) < cfg.num_experts):
                    raise ValueError(f"expert id {eid} out of range [0, {cfg.num_experts})")

    rng = np.random.default_rng(lh.seed)
    expert_bytes = cfg.expert_size_bytes
    hbm_ms = cfg.hbm_transfer_ms
    pcie_ms = cfg.pcie_transfer_ms
    nvme_ms = cfg.nvme_transfer_ms
    prefetch_cap = cfg.active_k if lh.max_prefetch_per_layer is None else lh.max_prefetch_per_layer

    # Per-layer exclusive resident cache state.
    gpu_lru: list[OrderedDict[int, None]] = [OrderedDict() for _ in range(num_layers)]
    ram_lru: list[OrderedDict[int, None]] = [OrderedDict() for _ in range(num_layers)]
    gpu_set: list[set[int]] = [set() for _ in range(num_layers)]
    ram_set: list[set[int]] = [set() for _ in range(num_layers)]
    freq = np.zeros((num_layers, cfg.num_experts), dtype=np.int64)
    last_used = np.full((num_layers, cfg.num_experts), -1, dtype=np.int64)

    # Precompute empirical per-layer CDFs for fast marginal misprediction sampling.
    marginal_cdfs: list[np.ndarray] | None = None
    if lh.mispred_mode == "marginal" and lh.lookahead_depth > 0:
        marginal_cdfs = []
        for l_idx in range(num_layers):
            counts = np.ones(cfg.num_experts, dtype=np.float64)  # Laplace smoothing
            for t_idx in range(num_tokens):
                for eid in trace[t_idx][l_idx]:
                    counts[int(eid)] += 1.0
            probs = counts / counts.sum()
            cdf = np.cumsum(probs)
            cdf[-1] = 1.0
            marginal_cdfs.append(cdf)

    staged_by_step: dict[int, dict[int, _StagedEntry]] = {}

    sim_time_ms = 0.0
    nvme_bus = _BusQueue()
    pcie_bus = _BusQueue()

    gpu_hits = 0
    ram_hits = 0
    nvme_misses = 0
    pcie_bytes = 0
    nvme_bytes = 0
    max_gpu_occ = 0
    max_ram_occ = 0

    router_predictions = 0
    router_correct = 0
    prefetch_issued = 0
    prefetch_hits = 0
    prefetch_wasted = 0
    prefetch_full_hits = 0
    prefetch_partial_hits = 0
    prefetch_pcie_bytes = 0
    prefetch_nvme_bytes = 0
    wasted_pcie_bytes = 0
    wasted_nvme_bytes = 0
    contention_stall_ms = 0.0

    step_latencies: list[float] = []

    def _admit_lfu(l_idx: int, eid: int, was_ram: bool, step_active: set[int]) -> None:
        g = gpu_set[l_idx]
        r = ram_set[l_idx]
        if eid in g:
            return

        def _score(x: int) -> tuple[int, int]:
            return (int(freq[l_idx, x]), int(last_used[l_idx, x]))

        incoming_key = _score(eid)
        if cfg.gpu_slots > 0:
            if len(g) < cfg.gpu_slots:
                if was_ram:
                    r.discard(eid)
                g.add(eid)
                return
            gpu_victim = _min_key_victim(g, _score, exclude=step_active)
            if gpu_victim is not None and incoming_key >= _score(gpu_victim):
                g.remove(gpu_victim)
                g.add(eid)
                if was_ram:
                    r.discard(eid)
                    if cfg.ram_slots > 0:
                        r.add(gpu_victim)
                elif cfg.ram_slots > 0:
                    if len(r) < cfg.ram_slots:
                        r.add(gpu_victim)
                    else:
                        ram_victim = _min_key_victim(r, _score, exclude=step_active)
                        if ram_victim is not None and _score(gpu_victim) >= _score(ram_victim):
                            r.remove(ram_victim)
                            r.add(gpu_victim)
                return

        if not was_ram and cfg.ram_slots > 0:
            if len(r) < cfg.ram_slots:
                r.add(eid)
                return
            ram_victim = _min_key_victim(r, _score, exclude=step_active)
            if ram_victim is not None and incoming_key >= _score(ram_victim):
                r.remove(ram_victim)
                r.add(eid)

    def _admit_lru(l_idx: int, eid: int) -> None:
        g = gpu_lru[l_idx]
        r = ram_lru[l_idx]
        if eid in g:
            return
        was_ram = eid in r
        if was_ram:
            r.pop(eid)
        if cfg.gpu_slots > 0:
            if len(g) >= cfg.gpu_slots:
                evicted_gpu, _ = g.popitem(last=False)
                if cfg.ram_slots > 0:
                    if len(r) >= cfg.ram_slots:
                        r.popitem(last=False)
                    r[evicted_gpu] = None
            g[eid] = None
        elif cfg.ram_slots > 0 and not was_ram:
            if len(r) >= cfg.ram_slots:
                r.popitem(last=False)
            r[eid] = None

    def _predict_experts(target_layer: int, true_experts: list[int]) -> list[int]:
        nonlocal router_predictions, router_correct
        true_set = set(true_experts)
        preds: list[int] = []
        pred_set: set[int] = set()
        k = len(true_experts)

        for eid in true_experts:
            router_predictions += 1
            if rng.random() < lh.p_hit:
                preds.append(eid)
                pred_set.add(eid)
                router_correct += 1
            else:
                preds.append(-1)

        need_wrong = preds.count(-1)
        if need_wrong > 0:
            exclude = set(true_set | pred_set)
            wrongs: list[int] = []
            max_avail = cfg.num_experts - len(exclude)
            target_wrongs = min(need_wrong, max_avail)

            if lh.mispred_mode == "marginal" and marginal_cdfs is not None:
                cdf = marginal_cdfs[target_layer]
                attempts = 0
                while len(wrongs) < target_wrongs and attempts < target_wrongs * 32 + 64:
                    cand = int(np.searchsorted(cdf, float(rng.random()), side="right"))
                    if cand >= cfg.num_experts:
                        cand = cfg.num_experts - 1
                    if cand not in exclude:
                        exclude.add(cand)
                        wrongs.append(cand)
                    attempts += 1
            else:
                attempts = 0
                while len(wrongs) < target_wrongs and attempts < target_wrongs * 32 + 64:
                    cand = int(rng.integers(0, cfg.num_experts))
                    if cand not in exclude:
                        exclude.add(cand)
                        wrongs.append(cand)
                    attempts += 1

            # Deterministic fallback if exclusion set is nearly the full expert table.
            if len(wrongs) < target_wrongs:
                for cand in range(cfg.num_experts):
                    if cand not in exclude:
                        exclude.add(cand)
                        wrongs.append(cand)
                        if len(wrongs) >= target_wrongs:
                            break

            w_idx = 0
            out: list[int] = []
            for p in preds:
                if p == -1:
                    if w_idx < len(wrongs):
                        out.append(wrongs[w_idx])
                        w_idx += 1
                else:
                    out.append(p)
            preds = out

        assert len(preds) <= k
        return preds

    for step in range(total_steps):
        t_idx = step // num_layers
        l_idx = step % num_layers
        experts = [int(e) for e in trace[t_idx][l_idx]]
        step_active = set(experts)

        step_start_ms = sim_time_ms
        nvme_bus.prune(step_start_ms)
        pcie_bus.prune(step_start_ms)
        stage = staged_by_step.pop(step, {})

        step_gpu_hits = 0
        step_ram_hits = 0
        step_nvme_misses = 0
        demand_ram_count = 0
        demand_nvme_count = 0
        prefetch_wait_end_ms = step_start_ms

        for eid in experts:
            in_gpu = (eid in gpu_lru[l_idx]) if lh.base_policy == "lru" else (eid in gpu_set[l_idx])
            in_ram = (eid in ram_lru[l_idx]) if lh.base_policy == "lru" else (eid in ram_set[l_idx])
            staged = stage.pop(eid, None)

            if in_gpu:
                step_gpu_hits += 1
                if lh.base_policy == "lru":
                    gpu_lru[l_idx].move_to_end(eid)
                if staged is not None:
                    prefetch_wasted += 1
                    wasted_pcie_bytes += staged.pcie_bytes
                    wasted_nvme_bytes += staged.nvme_bytes
            elif staged is not None and staged.target_tier == "gpu":
                step_gpu_hits += 1
                prefetch_hits += 1
                if staged.ready_at_ms <= step_start_ms:
                    prefetch_full_hits += 1
                else:
                    prefetch_partial_hits += 1
                    prefetch_wait_end_ms = max(prefetch_wait_end_ms, staged.ready_at_ms)
            elif staged is not None and staged.target_tier == "ram":
                step_ram_hits += 1
                prefetch_hits += 1
                if staged.ready_at_ms <= step_start_ms:
                    prefetch_full_hits += 1
                    demand_ram_count += 1
                else:
                    prefetch_partial_hits += 1
                    # Must wait until NVMe->RAM prefetch completes before pulling over PCIe.
                    _, p_end = pcie_bus.reserve(staged.ready_at_ms, pcie_ms)
                    prefetch_wait_end_ms = max(prefetch_wait_end_ms, p_end)
                pcie_bytes += expert_bytes
            elif in_ram:
                step_ram_hits += 1
                pcie_bytes += expert_bytes
                demand_ram_count += 1
            else:
                step_nvme_misses += 1
                nvme_bytes += expert_bytes
                pcie_bytes += expert_bytes
                demand_nvme_count += 1

        # Unconsumed staged entries for this (token, layer) are discarded: bandwidth wasted.
        for leftover in stage.values():
            prefetch_wasted += 1
            wasted_pcie_bytes += leftover.pcie_bytes
            wasted_nvme_bytes += leftover.nvme_bytes

        # Update persistent exclusive GPU/RAM caches after classifying all active experts.
        if lh.base_policy == "lru":
            for eid in experts:
                _admit_lru(l_idx, eid)
            cur_gpu_occ = len(gpu_lru[l_idx])
            cur_ram_occ = len(ram_lru[l_idx])
        else:
            for eid in experts:
                freq[l_idx, eid] += 1
                last_used[l_idx, eid] = t_idx
            for eid in experts:
                if eid in gpu_set[l_idx]:
                    continue
                _admit_lfu(l_idx, eid, was_ram=(eid in ram_set[l_idx]), step_active=step_active)
            cur_gpu_occ = len(gpu_set[l_idx])
            cur_ram_occ = len(ram_set[l_idx])

        if cur_gpu_occ > max_gpu_occ:
            max_gpu_occ = cur_gpu_occ
        if cur_ram_occ > max_ram_occ:
            max_ram_occ = cur_ram_occ

        # Advance shared NVMe/PCIe interval queues for demand transfers first.
        # Matches moe_tiering.py exactly in the uncontended case while allowing gap-filling.
        hbm_done_ms = step_start_ms + cfg.compute_overhead_ms + len(experts) * hbm_ms
        demand_done_ms = step_start_ms

        for _ in range(demand_ram_count):
            _, p_end = pcie_bus.reserve(step_start_ms, pcie_ms)
            if p_end > demand_done_ms:
                demand_done_ms = p_end

        for _ in range(demand_nvme_count):
            _, n_end = nvme_bus.reserve(step_start_ms, nvme_ms)
            _, p_end = pcie_bus.reserve(n_end, pcie_ms)
            if p_end > demand_done_ms:
                demand_done_ms = p_end

        if demand_ram_count > 0 or demand_nvme_count > 0:
            total_pcie_demand = (demand_ram_count + demand_nvme_count) * pcie_ms
            if demand_nvme_count > 0:
                uncontended_done_ms = step_start_ms + max(
                    total_pcie_demand,
                    demand_nvme_count * nvme_ms + pcie_ms,
                )
            else:
                uncontended_done_ms = step_start_ms + total_pcie_demand
            stall = demand_done_ms - uncontended_done_ms
            if stall > 1e-12:
                contention_stall_ms += stall

        step_end_ms = max(hbm_done_ms, demand_done_ms, prefetch_wait_end_ms)

        # Launch router-lookahead prefetches at step_start_ms so they overlap
        # layer l's compute and idle bus windows concurrently (after step s demand).
        target_step = step + lh.lookahead_depth
        if lh.lookahead_depth > 0 and prefetch_cap > 0 and target_step < total_steps:
            target_t = target_step // num_layers
            target_l = target_step % num_layers
            target_true = [int(e) for e in trace[target_t][target_l]]
            preds = _predict_experts(target_l, target_true)
            target_stage = staged_by_step.setdefault(target_step, {})

            issued_here = 0
            for eid in preds:
                if issued_here >= prefetch_cap:
                    break
                if eid in target_stage:
                    continue
                in_target_gpu = (eid in gpu_lru[target_l]) if lh.base_policy == "lru" else (eid in gpu_set[target_l])
                if in_target_gpu:
                    continue
                in_target_ram = (eid in ram_lru[target_l]) if lh.base_policy == "lru" else (eid in ram_set[target_l])

                if in_target_ram:
                    if cfg.gpu_slots == 0:
                        continue
                    if lh.bus_idle_only and not pcie_bus.is_idle(step_start_ms, pcie_ms):
                        continue
                    _, ready = pcie_bus.reserve(step_start_ms, pcie_ms)
                    target_stage[eid] = _StagedEntry(
                        target_step=target_step,
                        expert_id=eid,
                        target_tier="gpu",
                        ready_at_ms=ready,
                        pcie_bytes=expert_bytes,
                        nvme_bytes=0,
                    )
                    pcie_bytes += expert_bytes
                    prefetch_pcie_bytes += expert_bytes
                    prefetch_issued += 1
                    issued_here += 1
                else:
                    if lh.prefetch_nvme_to_gpu and cfg.gpu_slots > 0:
                        if lh.bus_idle_only and not nvme_bus.is_idle(step_start_ms, nvme_ms):
                            continue
                        _, n_end = nvme_bus.reserve(step_start_ms, nvme_ms)
                        _, ready = pcie_bus.reserve(n_end, pcie_ms)
                        target_stage[eid] = _StagedEntry(
                            target_step=target_step,
                            expert_id=eid,
                            target_tier="gpu",
                            ready_at_ms=ready,
                            pcie_bytes=expert_bytes,
                            nvme_bytes=expert_bytes,
                        )
                        nvme_bytes += expert_bytes
                        pcie_bytes += expert_bytes
                        prefetch_nvme_bytes += expert_bytes
                        prefetch_pcie_bytes += expert_bytes
                        prefetch_issued += 1
                        issued_here += 1
                    elif cfg.ram_slots > 0:
                        if lh.bus_idle_only and not nvme_bus.is_idle(step_start_ms, nvme_ms):
                            continue
                        _, ready = nvme_bus.reserve(step_start_ms, nvme_ms)
                        target_stage[eid] = _StagedEntry(
                            target_step=target_step,
                            expert_id=eid,
                            target_tier="ram",
                            ready_at_ms=ready,
                            pcie_bytes=0,
                            nvme_bytes=expert_bytes,
                        )
                        nvme_bytes += expert_bytes
                        prefetch_nvme_bytes += expert_bytes
                        prefetch_issued += 1
                        issued_here += 1

        step_latencies.append(step_end_ms - step_start_ms)
        sim_time_ms = step_end_ms

        gpu_hits += step_gpu_hits
        ram_hits += step_ram_hits
        nvme_misses += step_nvme_misses

    # Defensive tail cleanup if any staged entries were never reached.
    for leftover_map in staged_by_step.values():
        for leftover in leftover_map.values():
            prefetch_wasted += 1
            wasted_pcie_bytes += leftover.pcie_bytes
            wasted_nvme_bytes += leftover.nvme_bytes

    total_lookups = gpu_hits + ram_hits + nvme_misses
    gpu_hit_rate = gpu_hits / total_lookups
    ram_hit_rate = ram_hits / total_lookups
    nvme_miss_rate = nvme_misses / total_lookups
    mean_lat = float(np.mean(step_latencies))
    p95_lat = float(np.percentile(step_latencies, 95))
    total_lat = float(sim_time_ms)
    tokens_per_sec = (num_tokens / (total_lat / 1000.0)) if total_lat > 0.0 else 0.0

    return PrefetchResult(
        policy="router_lookahead",
        num_tokens=num_tokens,
        num_layers=num_layers,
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
        lookahead_depth=lh.lookahead_depth,
        p_hit=lh.p_hit,
        base_policy=lh.base_policy,
        router_predictions=router_predictions,
        router_correct=router_correct,
        prefetch_issued=prefetch_issued,
        prefetch_hits=prefetch_hits,
        prefetch_wasted=prefetch_wasted,
        prefetch_full_hits=prefetch_full_hits,
        prefetch_partial_hits=prefetch_partial_hits,
        prefetch_pcie_bytes=prefetch_pcie_bytes,
        prefetch_nvme_bytes=prefetch_nvme_bytes,
        wasted_pcie_bytes=wasted_pcie_bytes,
        wasted_nvme_bytes=wasted_nvme_bytes,
        contention_stall_ms=contention_stall_ms,
    )


def _format_table(title: str, rows: list[PrefetchResult], lru_tps: float) -> str:
    lines = [
        f"### {title}",
        "",
        "| Policy | d | p_hit | tok/s | vs LRU | GPU Hit | RAM Hit | NVMe Miss | Prefetch Acc | Wasted BW (GB) | Contention (ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        d_str = "-" if r.policy != "router_lookahead" else str(r.lookahead_depth)
        p_str = "-" if r.policy != "router_lookahead" else f"{r.p_hit:.2f}"
        rel = (r.tokens_per_sec / lru_tps) if lru_tps > 0 else 0.0
        pf_acc = "-" if r.prefetch_issued == 0 else f"{100.0 * r.prefetch_accuracy:.1f}%"
        wasted = f"{r.wasted_bandwidth_gb:.2f}"
        if r.policy == "frequency_prefetch" and r.prefetch_issued > 0:
            wasted += "*"
        stall = "-" if r.policy != "router_lookahead" else f"{r.contention_stall_ms:.1f}"
        lines.append(
            f"| `{r.policy}` | {d_str} | {p_str} | {r.tokens_per_sec:.2f} | {rel:.2f}x "
            f"| {100.0 * r.gpu_hit_rate:.1f}% | {100.0 * r.ram_hit_rate:.1f}% | {100.0 * r.nvme_miss_rate:.1f}% "
            f"| {pf_acc} | {wasted} | {stall} |"
        )
    return "\n".join(lines)


def run_benchmark() -> str:
    """Run analytical 3-tier MoE router-lookahead benchmarks and return markdown tables."""
    torch.set_num_threads(1)

    num_tokens = 200
    num_layers = 12
    seed = 0
    base_cfg = TierConfig()
    warm_ram_cfg = TierConfig(ram_slots=256, nvme_bw_gbps=14.0, compute_overhead_ms=1.50)

    zipf_trace = generate_multilayer_moe_trace(
        num_tokens=num_tokens,
        num_layers=num_layers,
        config=base_cfg,
        trace_type="zipf",
        alpha=1.25,
        seed=seed,
    )
    bursty_trace = generate_multilayer_moe_trace(
        num_tokens=num_tokens,
        num_layers=num_layers,
        config=base_cfg,
        trace_type="bursty",
        burst_length=24,
        hot_pool_size=20,
        burst_prob=0.85,
        seed=seed,
    )

    sections: list[str] = [
        "## Analytical 3-Tier MoE Router-Lookahead Simulation (not hardware measurement)",
        "",
        (
            f"Config: `num_experts={base_cfg.num_experts}`, `active_k={base_cfg.active_k}`, "
            f"`expert_size_mb={base_cfg.expert_size_mb}`, `gpu_slots={base_cfg.gpu_slots}` "
            f"({base_cfg.gpu_slots * base_cfg.expert_size_mb / 1000:.2f} GB/layer), "
            f"`ram_slots={base_cfg.ram_slots}` ({base_cfg.ram_slots * base_cfg.expert_size_mb / 1000:.2f} GB/layer), "
            f"`gpu_bw={base_cfg.gpu_bw_gbps:.0f}` GB/s, `pcie_bw={base_cfg.pcie_bw_gbps:.0f}` GB/s "
            f"({base_cfg.pcie_transfer_ms:.2f} ms/expert), `nvme_bw={base_cfg.nvme_bw_gbps:.0f}` GB/s "
            f"({base_cfg.nvme_transfer_ms:.2f} ms/expert), `num_layers={num_layers}`, "
            f"`num_tokens={num_tokens}`, `seed={seed}`. Backing cache for `router_lookahead`: `lfu`."
        ),
        "",
        (
            "Baselines (`lru`, `lfu`, `frequency_prefetch`) aggregate "
            "`moe_tiering.simulate_moe_tiering` independently per layer. "
            "Asterisk (`*`) on `frequency_prefetch` wasted BW indicates exact combined "
            "`(issued - hits) * expert_size_bytes` (unsplit across PCIe/NVMe). "
            "`p_hit=1.00` rows show the oracle router ceiling."
        ),
        "",
    ]

    p_hits = (0.50, 0.70, 0.85, 0.95, 1.00)
    depths = (1, 2)

    for label, trace, cfg in (
        ("Table 1: Zipf trace, NVMe-constrained (alpha=1.25, ram_slots=128, nvme_bw=7 GB/s, compute_overhead_ms=0.05)", zipf_trace, base_cfg),
        (
            "Table 2: Temporal-bursty trace, NVMe-constrained (burst_len=24, hot_pool=20, burst_prob=0.85, ram_slots=128, nvme_bw=7 GB/s, compute_overhead_ms=0.05)",
            bursty_trace,
            base_cfg,
        ),
    ):
        rows = [
            aggregate_baseline_tiering(trace, cfg, policy="lru"),
            aggregate_baseline_tiering(trace, cfg, policy="lfu"),
            aggregate_baseline_tiering(trace, cfg, policy="frequency_prefetch"),
        ]
        lru_tps = rows[0].tokens_per_sec
        for d in depths:
            for p_hit in p_hits:
                rows.append(
                    simulate_router_lookahead(
                        trace,
                        cfg,
                        LookaheadConfig(lookahead_depth=d, p_hit=p_hit, base_policy="lfu", seed=seed),
                    )
                )
        sections.append(_format_table(label, rows, lru_tps))
        sections.append("")

    # Table 3: Dual-NVMe warm-RAM compute-overlapped regime.
    warm_rows = [
        aggregate_baseline_tiering(zipf_trace, warm_ram_cfg, policy="lru"),
        aggregate_baseline_tiering(zipf_trace, warm_ram_cfg, policy="lfu"),
        aggregate_baseline_tiering(zipf_trace, warm_ram_cfg, policy="frequency_prefetch"),
    ]
    warm_lru = warm_rows[0].tokens_per_sec
    for d in (1, 2):
        for p_hit in (0.50, 0.70, 0.85, 0.95, 1.00):
            warm_rows.append(
                simulate_router_lookahead(
                    zipf_trace,
                    warm_ram_cfg,
                    LookaheadConfig(lookahead_depth=d, p_hit=p_hit, base_policy="lfu", seed=seed),
                )
            )
    sections.append(
        _format_table(
            "Table 3: Zipf trace, dual-NVMe warm-RAM compute-overlapped (ram_slots=256, nvme_bw=14 GB/s, compute_overhead_ms=1.50)",
            warm_rows,
            warm_lru,
        )
    )
    sections.append("")

    # Table 4: Mitigation ablations at d=1 (bus-idle gating, marginal mispredictions, RAM-only staging).
    ablation_lines = [
        "### Table 4: Zipf ablation at d=1 (ram_slots=128, compute_overhead_ms=0.05, vs eager uniform-mispred)",
        "",
        "| Variant | p_hit | tok/s | GPU Hit | RAM Hit | NVMe Miss | Prefetch Acc | Wasted BW (GB) | Contention (ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    variants = [
        ("eager / uniform", LookaheadConfig(lookahead_depth=1, p_hit=0.50, seed=seed)),
        ("bus_idle_only / uniform", LookaheadConfig(lookahead_depth=1, p_hit=0.50, bus_idle_only=True, seed=seed)),
        ("eager / marginal", LookaheadConfig(lookahead_depth=1, p_hit=0.50, mispred_mode="marginal", seed=seed)),
        ("nvme_to_ram only / uniform", LookaheadConfig(lookahead_depth=1, p_hit=0.50, prefetch_nvme_to_gpu=False, seed=seed)),
        ("eager / uniform", LookaheadConfig(lookahead_depth=1, p_hit=0.70, seed=seed)),
        ("bus_idle_only / uniform", LookaheadConfig(lookahead_depth=1, p_hit=0.70, bus_idle_only=True, seed=seed)),
        ("eager / marginal", LookaheadConfig(lookahead_depth=1, p_hit=0.70, mispred_mode="marginal", seed=seed)),
        ("nvme_to_ram only / uniform", LookaheadConfig(lookahead_depth=1, p_hit=0.70, prefetch_nvme_to_gpu=False, seed=seed)),
    ]
    for name, lh_cfg in variants:
        r = simulate_router_lookahead(zipf_trace, base_cfg, lh_cfg)
        ablation_lines.append(
            f"| {name} | {r.p_hit:.2f} | {r.tokens_per_sec:.2f} "
            f"| {100.0 * r.gpu_hit_rate:.1f}% | {100.0 * r.ram_hit_rate:.1f}% | {100.0 * r.nvme_miss_rate:.1f}% "
            f"| {100.0 * r.prefetch_accuracy:.1f}% | {r.wasted_bandwidth_gb:.2f} | {r.contention_stall_ms:.1f} |"
        )
    sections.append("\n".join(ablation_lines))
    return "\n".join(sections)


if __name__ == "__main__":
    print(run_benchmark())
