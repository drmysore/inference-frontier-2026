"""Cluster KV-Cache-Aware Router (llm-d / NVIDIA Dynamo) + Mooncake Tiered KV Store & Elastic EP.

Implements:
  1. Incremental refcounted BlockStored / BlockRemoved cluster KV index across
     heterogeneous vLLM & SGLang workers (preventing the over-refcounting bug class).
  2. Mooncake global tiered KV pool (Worker HBM <-> Cluster DRAM <-> NVMe/RDMA Store)
     with chained SHA-256 block-hash addressing.
  3. Weighted KV-cache-aware Endpoint Picker (EPP) balancing prefix locality, remote
     Mooncake hit acceleration, and queue depth to prevent hot-worker collapse.
  4. Mooncake EP elastic MoE expert replica rebalancing under skewed Zipf bursts.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
import hashlib
from typing import Literal

import numpy as np

from inference_frontier.pd_scheduler import Request, _build_request_tokens

RoutingPolicy = Literal["round_robin", "least_queue", "pure_kv_affinity", "dynamo_llmd_mooncake"]


def compute_chained_block_hashes(token_ids: Sequence[int], block_size: int = 64) -> list[str]:
    """Compute chained SHA-256 prefix block hashes (vLLM / Dynamo / Mooncake standard)."""
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    hashes: list[str] = []
    prev = b"GENESIS"
    for start in range(0, len(token_ids), block_size):
        chunk = token_ids[start : start + block_size]
        if len(chunk) < block_size:
            break
        h = hashlib.sha256()
        h.update(prev)
        h.update(b":")
        h.update(",".join(str(t) for t in chunk).encode("ascii"))
        digest = h.hexdigest()[:16]
        hashes.append(digest)
        prev = digest.encode("ascii")
    return hashes


class MooncakeGlobalKVStore:
    """Cluster-wide tiered KV store (DRAM + NVMe/RDMA pool) indexed by chained block hash."""

    def __init__(self, dram_blocks: int = 2048, nvme_blocks: int = 8192) -> None:
        self.dram_blocks = dram_blocks
        self.nvme_blocks = nvme_blocks
        self._dram: OrderedDict[str, None] = OrderedDict()
        self._nvme: OrderedDict[str, None] = OrderedDict()
        self.dram_hits = 0
        self.nvme_hits = 0

    def put_blocks(self, block_hashes: Sequence[str]) -> None:
        for bh in block_hashes:
            if bh in self._dram:
                self._dram.move_to_end(bh)
                continue
            self._nvme.pop(bh, None)
            if len(self._dram) >= self.dram_blocks and self.dram_blocks > 0:
                evicted, _ = self._dram.popitem(last=False)
                if self.nvme_blocks > 0:
                    if len(self._nvme) >= self.nvme_blocks:
                        self._nvme.popitem(last=False)
                    self._nvme[evicted] = None
            if self.dram_blocks > 0:
                self._dram[bh] = None

    def lookup_prefix(self, block_hashes: Sequence[str], *, start_idx: int = 0) -> tuple[int, int]:
        """Return ``(dram_matched_blocks, nvme_matched_blocks)`` starting from ``start_idx``."""
        d_hits = 0
        n_hits = 0
        for bh in block_hashes[start_idx:]:
            if bh in self._dram:
                self._dram.move_to_end(bh)
                d_hits += 1
            elif bh in self._nvme:
                self._nvme.move_to_end(bh)
                n_hits += 1
            else:
                break
        self.dram_hits += d_hits
        self.nvme_hits += n_hits
        return d_hits, n_hits


class _WorkerKVIndex:
    """Per-worker refcounted local HBM block cache matching incremental KV events."""

    def __init__(self, worker_id: int, engine: Literal["vllm", "sglang"], max_blocks: int = 256) -> None:
        self.worker_id = worker_id
        self.engine = engine
        self.max_blocks = max_blocks
        self._blocks: OrderedDict[str, int] = OrderedDict()  # hash -> refcount
        self.free_at_ms: float = 0.0
        self.routed_requests: int = 0

    def local_prefix_match(self, block_hashes: Sequence[str]) -> int:
        matched = 0
        for bh in block_hashes:
            if bh in self._blocks:
                matched += 1
            else:
                break
        return matched

    def on_block_stored(self, block_hashes: Sequence[str], *, incremental: bool = True) -> None:
        for bh in block_hashes:
            if bh in self._blocks:
                self._blocks.move_to_end(bh)
                if not incremental:
                    self._blocks[bh] += 1
                continue
            while len(self._blocks) >= self.max_blocks and self._blocks:
                self._blocks.popitem(last=False)
            self._blocks[bh] = 1


@dataclass(frozen=True)
class ClusterRoutingResult:
    """End-to-end cluster routing, Mooncake KV hit, load-balance, and TTFT telemetry."""

    policy: RoutingPolicy
    num_workers: int
    num_requests: int
    hbm_prefix_hit_rate: float
    mooncake_remote_hit_rate: float
    total_effective_hit_rate: float
    ttft_p50_ms: float
    ttft_p99_ms: float
    worker_load_imbalance: float  # max(requests)/mean(requests)


def simulate_kv_aware_cluster(
    requests: Sequence[Request],
    *,
    num_workers: int = 6,
    policy: RoutingPolicy = "dynamo_llmd_mooncake",
    block_size: int = 64,
    worker_hbm_blocks: int = 192,
    prefill_tok_per_ms: float = 36.0,
    rdma_block_ms: float = 0.045,
    nvme_block_ms: float = 0.16,
    alpha_hit: float = 1.0,
    beta_queue: float = 0.035,
    gamma_rdma: float = 0.15,
    enable_mooncake: bool = True,
) -> ClusterRoutingResult:
    """Simulate heterogeneous vLLM + SGLang cluster routing with Mooncake Global KV Store."""
    if num_workers <= 0:
        raise ValueError("num_workers must be positive")
    ordered = sorted(requests, key=lambda r: (r.arrival_ms, r.req_id))
    if not ordered:
        return ClusterRoutingResult(policy, num_workers, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)

    workers = [
        _WorkerKVIndex(i, engine="vllm" if i % 2 == 0 else "sglang", max_blocks=worker_hbm_blocks)
        for i in range(num_workers)
    ]
    mooncake = MooncakeGlobalKVStore(dram_blocks=worker_hbm_blocks * num_workers, nvme_blocks=worker_hbm_blocks * num_workers * 4)

    total_blocks = 0
    total_hbm_hits = 0
    total_remote_hits = 0
    ttfts: list[float] = []

    for idx, req in enumerate(ordered):
        toks = _build_request_tokens(req, shared_prefix_ratio=0.75)
        b_hashes = compute_chained_block_hashes(toks, block_size=block_size)
        n_blk = max(1, len(b_hashes))
        total_blocks += len(b_hashes)

        if policy == "round_robin":
            chosen = workers[idx % num_workers]
        elif policy == "least_queue":
            chosen = min(workers, key=lambda w: (max(0.0, w.free_at_ms - req.arrival_ms), w.worker_id))
        elif policy == "pure_kv_affinity":
            chosen = max(workers, key=lambda w: (w.local_prefix_match(b_hashes), -w.worker_id))
        else:
            # Dynamo / llm-d composite endpoint picker score
            best_w = workers[0]
            best_score = float("-inf")
            for w in workers:
                local_m = w.local_prefix_match(b_hashes)
                hit_ratio = local_m / float(n_blk)
                queue_ms = max(0.0, w.free_at_ms - req.arrival_ms)
                rdma_est = (n_blk - local_m) * rdma_block_ms if enable_mooncake else 0.0
                score = alpha_hit * hit_ratio - beta_queue * queue_ms - gamma_rdma * (rdma_est / 10.0)
                if score > best_score:
                    best_score = score
                    best_w = w
            chosen = best_w

        local_hits = chosen.local_prefix_match(b_hashes)
        dram_hits, nvme_hits = (0, 0)
        if enable_mooncake and policy == "dynamo_llmd_mooncake":
            dram_hits, nvme_hits = mooncake.lookup_prefix(b_hashes, start_idx=local_hits)

        remote_hits = dram_hits + nvme_hits
        total_hbm_hits += local_hits
        total_remote_hits += remote_hits

        cached_tokens = min(req.prompt_tokens, (local_hits + remote_hits) * block_size)
        uncached_tokens = max(1, req.prompt_tokens - cached_tokens)
        remote_xfer_ms = dram_hits * rdma_block_ms + nvme_hits * nvme_block_ms

        start_ms = max(req.arrival_ms, chosen.free_at_ms)
        prefill_ms = uncached_tokens / prefill_tok_per_ms + remote_xfer_ms
        done_ms = start_ms + prefill_ms
        chosen.free_at_ms = done_ms
        chosen.routed_requests += 1
        ttfts.append(done_ms - req.arrival_ms)

        chosen.on_block_stored(b_hashes, incremental=True)
        if enable_mooncake:
            mooncake.put_blocks(b_hashes)

    counts = np.asarray([w.routed_requests for w in workers], dtype=np.float64)
    imbalance = float(counts.max() / max(counts.mean(), 1e-9))
    denom = max(total_blocks, 1)
    hbm_rate = total_hbm_hits / denom
    rem_rate = total_remote_hits / denom
    return ClusterRoutingResult(
        policy=policy,
        num_workers=num_workers,
        num_requests=len(ordered),
        hbm_prefix_hit_rate=hbm_rate,
        mooncake_remote_hit_rate=rem_rate,
        total_effective_hit_rate=hbm_rate + rem_rate,
        ttft_p50_ms=float(np.percentile(ttfts, 50)),
        ttft_p99_ms=float(np.percentile(ttfts, 99)),
        worker_load_imbalance=imbalance,
    )


@dataclass(frozen=True)
class MooncakeEPResult:
    """Elastic Expert Parallelism (Mooncake EP) rebalancing metrics under Zipf skew."""

    num_ranks: int
    num_experts: int
    static_imbalance: float
    elastic_imbalance: float
    static_p99_step_ms: float
    elastic_p99_step_ms: float
    tail_speedup: float
    hot_experts_replicated: int


def simulate_mooncake_ep_rebalance(
    *,
    num_ranks: int = 8,
    num_experts: int = 128,
    active_k: int = 8,
    num_steps: int = 120,
    zipf_alpha: float = 1.35,
    extra_replica_budget: int = 16,
    seed: int = 0,
) -> MooncakeEPResult:
    """Simulate Mooncake Elastic EP replicating hot MoE experts over RDMA to eliminate straggler ranks."""
    rng = np.random.default_rng(seed)
    ranks = np.arange(1, num_experts + 1, dtype=np.float64)
    probs = (ranks ** (-zipf_alpha))
    probs /= probs.sum()

    # Static placement: contiguous expert shards per rank (concentrates hottest experts on rank 0!)
    per_rank = num_experts // num_ranks
    static_owner = [min(num_ranks - 1, e // per_rank) for e in range(num_experts)]

    # Elastic Mooncake EP: replicate hottest experts across least-loaded ranks
    replicas: dict[int, list[int]] = {e: [static_owner[e]] for e in range(num_experts)}
    rank_weight = np.zeros(num_ranks, dtype=np.float64)
    for e in range(num_experts):
        rank_weight[static_owner[e]] += probs[e]

    replicated = 0
    for e in range(min(extra_replica_budget, num_experts)):
        target_rank = int(np.argmin(rank_weight))
        if target_rank not in replicas[e]:
            replicas[e].append(target_rank)
            replicated += 1
            # Recompute expected rank loads with equal split across replicas
            rank_weight[:] = 0.0
            for eid in range(num_experts):
                share = probs[eid] / len(replicas[eid])
                for r in replicas[eid]:
                    rank_weight[r] += share

    static_step_ms: list[float] = []
    elastic_step_ms: list[float] = []
    static_imbs: list[float] = []
    elastic_imbs: list[float] = []

    batch_tokens = 64
    for _ in range(num_steps):
        s_loads = np.zeros(num_ranks, dtype=np.float64)
        e_loads = np.zeros(num_ranks, dtype=np.float64)
        # Sample batch_tokens * active_k routed expert activations
        chosen = rng.choice(num_experts, size=batch_tokens * active_k, replace=True, p=probs)
        for eid in chosen:
            e = int(eid)
            s_loads[static_owner[e]] += 1.0
            # Dispatch to least-loaded replica rank for this expert
            best_r = min(replicas[e], key=lambda r: e_loads[r])
            e_loads[best_r] += 1.0

        static_imbs.append(float(s_loads.max() / max(s_loads.mean(), 1e-9)))
        elastic_imbs.append(float(e_loads.max() / max(e_loads.mean(), 1e-9)))
        # Step latency dominated by slowest (straggler) EP rank
        static_step_ms.append(0.45 + 0.018 * float(s_loads.max()))
        elastic_step_ms.append(0.45 + 0.018 * float(e_loads.max()))

    s_p99 = float(np.percentile(static_step_ms, 99))
    e_p99 = float(np.percentile(elastic_step_ms, 99))
    return MooncakeEPResult(
        num_ranks=num_ranks,
        num_experts=num_experts,
        static_imbalance=float(np.mean(static_imbs)),
        elastic_imbalance=float(np.mean(elastic_imbs)),
        static_p99_step_ms=s_p99,
        elastic_p99_step_ms=e_p99,
        tail_speedup=s_p99 / max(e_p99, 1e-9),
        hot_experts_replicated=replicated,
    )
