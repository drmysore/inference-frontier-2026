"""Disaggregated Prefill/Decode scheduler with RadixAttention prefix cache.

Inspired by ``ai-dynamo/dynamo``, ``llm-d/llm-d``, ``cloudflareresearch/infire``,
``kvcache-ai/Mooncake``, and ``LMCache/LMCache``.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
import hashlib
from typing import Literal

import numpy as np

ServingMode = Literal["colocated_rr", "disagg_kv_aware"]
_VALID_MODES: tuple[ServingMode, ...] = ("colocated_rr", "disagg_kv_aware")

_MASK64 = (1 << 64) - 1


def _stable_seed(*parts: object) -> int:
    digest = hashlib.blake2b("::".join(str(p) for p in parts).encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little")


def _gen_tokens(seed: int, count: int, vocab_offset: int = 0) -> list[int]:
    """Fast deterministic SplitMix64 token-id sequence generator."""
    out = [0] * count
    state = seed & _MASK64
    for i in range(count):
        state = (state + 0x9E3779B97F4A7C15) & _MASK64
        z = state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
        z = z ^ (z >> 31)
        out[i] = vocab_offset + (z & 0x3FFF_FFFF)
    return out


class _RadixNode:
    """Internal node or leaf in the compressed radix prefix tree."""

    __slots__ = ("edge_tokens", "parent", "children", "last_access")

    def __init__(
        self,
        edge_tokens: tuple[int, ...],
        parent: _RadixNode | None = None,
        last_access: int = 0,
    ) -> None:
        self.edge_tokens: tuple[int, ...] = edge_tokens
        self.parent: _RadixNode | None = parent
        self.children: dict[int, _RadixNode] = {}
        self.last_access: int = last_access

    @property
    def is_leaf(self) -> bool:
        return len(self.children) == 0


class RadixPrefixCache:
    """Compressed radix tree (Patricia trie) for KV-cache prefix reuse with LRU eviction.

    Each non-root node stores a compressed tuple of token IDs along the edge from
    its parent. ``cached_tokens`` equals the exact sum of edge lengths stored in
    the tree and is strictly bounded by ``max_tokens`` via LRU leaf eviction.
    """

    def __init__(self, max_tokens: int = 16384) -> None:
        if max_tokens < 0:
            raise ValueError("max_tokens must be non-negative")
        self.max_tokens = max_tokens
        self._root = _RadixNode(edge_tokens=(), parent=None, last_access=0)
        self._num_tokens = 0
        self._tick = 0
        self._evictions = 0
        self._evicted_tokens = 0

        self.total_queries = 0
        self.total_query_tokens = 0
        self.total_matched_tokens = 0

    @property
    def cached_tokens(self) -> int:
        return self._num_tokens

    @property
    def evictions(self) -> int:
        return self._evictions

    @property
    def evicted_tokens(self) -> int:
        return self._evicted_tokens

    @property
    def prefix_hit_rate(self) -> float:
        if self.total_query_tokens == 0:
            return 0.0
        return self.total_matched_tokens / self.total_query_tokens

    def reset_stats(self) -> None:
        self.total_queries = 0
        self.total_query_tokens = 0
        self.total_matched_tokens = 0

    def _next_tick(self) -> int:
        self._tick += 1
        return self._tick

    def _split_edge(self, node: _RadixNode, split_idx: int) -> _RadixNode:
        """Split ``node`` at ``split_idx`` inside ``node.edge_tokens``.

        Returns the new intermediate parent node representing ``edge_tokens[:split_idx]``.
        """
        parent = node.parent
        assert parent is not None
        prefix_tokens = node.edge_tokens[:split_idx]
        suffix_tokens = node.edge_tokens[split_idx:]

        mid = _RadixNode(edge_tokens=prefix_tokens, parent=parent, last_access=node.last_access)
        parent.children[prefix_tokens[0]] = mid

        node.edge_tokens = suffix_tokens
        node.parent = mid
        mid.children[suffix_tokens[0]] = node
        return mid

    def _maybe_merge_with_child(self, node: _RadixNode) -> None:
        """Merge a non-root single-child internal node with its lone child."""
        if node is self._root or len(node.children) != 1 or node.parent is None:
            return
        only_child = next(iter(node.children.values()))
        node.edge_tokens = node.edge_tokens + only_child.edge_tokens
        node.children = only_child.children
        node.last_access = max(node.last_access, only_child.last_access)
        for grand in node.children.values():
            grand.parent = node

    def _iter_leaves(self) -> list[_RadixNode]:
        leaves: list[_RadixNode] = []
        stack = list(self._root.children.values())
        while stack:
            cur = stack.pop()
            if cur.is_leaf:
                leaves.append(cur)
            else:
                stack.extend(cur.children.values())
        return leaves

    def _evict_until(self, target_tokens: int, protected: _RadixNode | None = None) -> None:
        while self._num_tokens > target_tokens:
            leaves = [leaf for leaf in self._iter_leaves() if leaf is not protected]
            if not leaves:
                break
            victim = min(leaves, key=lambda n: n.last_access)
            parent = victim.parent
            assert parent is not None
            first_tok = victim.edge_tokens[0]
            del parent.children[first_tok]
            freed = len(victim.edge_tokens)
            self._num_tokens -= freed
            self._evictions += 1
            self._evicted_tokens += freed
            if parent is not self._root and len(parent.children) == 1:
                self._maybe_merge_with_child(parent)

    def match(
        self,
        token_ids: Sequence[int],
        *,
        update_stats: bool = True,
        touch: bool = True,
    ) -> int:
        """Return the length of the longest cached prefix matching ``token_ids``.

        Set ``update_stats=False, touch=False`` for side-effect-free router peeks.
        """
        n = len(token_ids)
        if update_stats:
            self.total_queries += 1
            self.total_query_tokens += n

        if n == 0:
            return 0

        tick = self._next_tick() if touch else 0
        matched = 0
        cur = self._root
        while matched < n:
            child = cur.children.get(token_ids[matched])
            if child is None:
                break
            edge = child.edge_tokens
            edge_len = len(edge)
            limit = min(edge_len, n - matched)
            i = 0
            while i < limit and edge[i] == token_ids[matched + i]:
                i += 1
            matched += i
            if touch:
                child.last_access = tick
            if i < edge_len:
                break
            cur = child

        if update_stats:
            self.total_matched_tokens += matched
        return matched

    def insert(self, token_ids: Sequence[int]) -> int:
        """Insert ``token_ids`` into the radix cache, evicting LRU leaves as needed.

        Returns the number of newly added tokens.
        """
        if self.max_tokens == 0 or len(token_ids) == 0:
            return 0

        tokens = tuple(token_ids)
        n = len(tokens)
        tick = self._next_tick()

        cur = self._root
        pos = 0
        added = 0
        last_touched: _RadixNode = self._root

        while pos < n:
            child = cur.children.get(tokens[pos])
            if child is None:
                remaining_tokens = tokens[pos:]
                if len(remaining_tokens) > self.max_tokens:
                    # A single suffix longer than max_tokens cannot fit entirely.
                    # Evict everything else and keep the longest prefix that fits.
                    keep = max(0, self.max_tokens - pos)
                    if keep == 0:
                        break
                    remaining_tokens = remaining_tokens[:keep]
                new_node = _RadixNode(edge_tokens=remaining_tokens, parent=cur, last_access=tick)
                cur.children[remaining_tokens[0]] = new_node
                self._num_tokens += len(remaining_tokens)
                added += len(remaining_tokens)
                last_touched = new_node
                pos += len(remaining_tokens)
                break

            edge = child.edge_tokens
            edge_len = len(edge)
            limit = min(edge_len, n - pos)
            i = 0
            while i < limit and edge[i] == tokens[pos + i]:
                i += 1

            child.last_access = tick
            last_touched = child
            pos += i

            if i < edge_len:
                # Partial match: split edge at divergence point.
                mid = self._split_edge(child, i)
                mid.last_access = tick
                last_touched = mid
                if pos < n:
                    remaining_tokens = tokens[pos:]
                    if len(remaining_tokens) > self.max_tokens:
                        keep = max(0, self.max_tokens - pos)
                        remaining_tokens = remaining_tokens[:keep]
                    if remaining_tokens:
                        new_leaf = _RadixNode(edge_tokens=remaining_tokens, parent=mid, last_access=tick)
                        mid.children[remaining_tokens[0]] = new_leaf
                        self._num_tokens += len(remaining_tokens)
                        added += len(remaining_tokens)
                        last_touched = new_leaf
                break

            cur = child

        if self._num_tokens > self.max_tokens:
            self._evict_until(self.max_tokens, protected=last_touched)
            # Final safeguard if the protected leaf itself plus shared ancestors exceeded max_tokens.
            if self._num_tokens > self.max_tokens:
                self._evict_until(self.max_tokens, protected=None)

        return added

    def verify_invariants(self) -> int:
        """Traverse the tree, assert structural invariants, and return total token count."""
        total = 0
        stack = [self._root]
        while stack:
            node = stack.pop()
            for first_tok, child in node.children.items():
                assert child.parent is node
                assert len(child.edge_tokens) > 0
                assert child.edge_tokens[0] == first_tok
                total += len(child.edge_tokens)
                stack.append(child)
        assert total == self._num_tokens
        assert self._num_tokens <= self.max_tokens
        return total


@dataclass(frozen=True)
class Request:
    """An incoming LLM inference request."""

    req_id: int
    arrival_ms: float
    prompt_tokens: int
    output_tokens: int
    shared_prefix_id: int | str | None = None
    token_ids: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        if self.prompt_tokens <= 0:
            raise ValueError("prompt_tokens must be positive")
        if self.output_tokens <= 0:
            raise ValueError("output_tokens must be positive")
        if self.arrival_ms < 0:
            raise ValueError("arrival_ms must be non-negative")
        if self.token_ids is not None and len(self.token_ids) != self.prompt_tokens:
            raise ValueError("len(token_ids) must equal prompt_tokens")


@dataclass(frozen=True)
class ServingResult:
    """Latency, cache, and throughput metrics from :func:`simulate_serving`."""

    mode: ServingMode
    num_requests: int
    num_prefill_workers: int
    num_decode_workers: int
    ttft_p50_ms: float
    ttft_p99_ms: float
    tpot_p50_ms: float
    tpot_p99_ms: float
    prefix_hit_rate: float
    throughput_tok_s: float
    total_time_ms: float
    total_output_tokens: int
    total_prompt_tokens: int
    mean_kv_transfer_ms: float
    total_evictions: int


@dataclass
class _SimReq:
    req: Request
    token_ids: tuple[int, ...]
    remaining_prefill: int = 0
    remaining_output: int = 0
    prefill_started: bool = False
    first_token_ms: float = 0.0
    last_token_ms: float = 0.0
    decode_ready_ms: float = 0.0
    kv_transfer_ms: float = 0.0
    finish_ms: float = 0.0


def _build_request_tokens(req: Request, shared_prefix_ratio: float) -> tuple[int, ...]:
    if req.token_ids is not None:
        return req.token_ids
    if req.shared_prefix_id is None or req.shared_prefix_id == -1:
        return tuple(_gen_tokens(_stable_seed("req", req.req_id), req.prompt_tokens, vocab_offset=100))

    shared_len = int(req.prompt_tokens * shared_prefix_ratio)
    shared_len = max(0, min(req.prompt_tokens, shared_len))
    suffix_len = req.prompt_tokens - shared_len
    prefix = _gen_tokens(_stable_seed("prefix", req.shared_prefix_id), shared_len, vocab_offset=1_000_000)
    suffix = _gen_tokens(_stable_seed("suffix", req.req_id), suffix_len, vocab_offset=100)
    return tuple(prefix + suffix)


def generate_agent_workload(
    num_requests: int = 64,
    num_sessions: int = 8,
    arrival_rate_rps: float = 16.0,
    base_prompt_tokens: int = 1536,
    turn_growth_tokens: int = 192,
    output_tokens: int = 64,
    seed: int = 0,
) -> list[Request]:
    """Generate bursty multi-turn shared-prefix agent traffic.

    Requests belonging to the same session share a growing conversation prefix
    (system prompt + tool schemas + prior turns), modeled explicitly via
    ``token_ids`` so prefix reuse reflects true multi-turn RadixAttention traffic.
    """
    rng = np.random.default_rng(seed)
    session_histories: list[list[int]] = [
        _gen_tokens(_stable_seed("session", sid, seed), base_prompt_tokens, vocab_offset=1_000_000 + sid * 100_000)
        for sid in range(num_sessions)
    ]

    requests: list[Request] = []
    t_ms = 0.0
    mean_iat_ms = 1000.0 / arrival_rate_rps
    for req_id in range(num_requests):
        if req_id > 0:
            t_ms += float(rng.exponential(mean_iat_ms))
        sid = int(rng.integers(0, num_sessions))
        turn_tokens = _gen_tokens(_stable_seed("turn", sid, req_id, seed), turn_growth_tokens, vocab_offset=100)
        # Keep the shared conversation prefix intact and append the new turn.
        prompt = tuple(session_histories[sid] + turn_tokens)
        session_histories[sid] = list(prompt)
        out_len = max(16, int(output_tokens + rng.integers(-16, 17)))
        requests.append(
            Request(
                req_id=req_id,
                arrival_ms=t_ms,
                prompt_tokens=len(prompt),
                output_tokens=out_len,
                shared_prefix_id=sid,
                token_ids=prompt,
            )
        )
    return requests


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def _simulate_colocated_rr(
    sim_reqs: list[_SimReq],
    num_workers: int,
    max_cache_tokens: int,
    prefill_tokens_per_ms: float,
    prefill_chunk_tokens: int,
    decode_step_ms: float,
    decode_batch_slope_ms: float,
    decode_max_batch: int,
) -> tuple[list[float], list[float], list[float], float, float, int]:
    """Run independent colocated workers with round-robin routing and chunked prefill."""
    # Split requests round-robin across all workers (no prefix affinity).
    worker_buckets: list[list[_SimReq]] = [[] for _ in range(num_workers)]
    for idx, sr in enumerate(sim_reqs):
        worker_buckets[idx % num_workers].append(sr)

    ttfts: list[float] = []
    tpots: list[float] = []
    total_query_tok = 0
    total_matched_tok = 0
    total_evictions = 0
    makespan_ms = 0.0
    first_arrival = min(sr.req.arrival_ms for sr in sim_reqs)

    # Colocated workers share HBM between active decode KV and radix prefix cache.
    colocated_cache_tokens = max(0, int(max_cache_tokens))

    for bucket in worker_buckets:
        if not bucket:
            continue
        cache = RadixPrefixCache(max_tokens=colocated_cache_tokens)
        arrivals = deque(bucket)
        prefill_q: deque[_SimReq] = deque()
        decode_wait: deque[_SimReq] = deque()
        active_decode: list[_SimReq] = []
        t = arrivals[0].req.arrival_ms

        def _admit_arrivals(now_ms: float) -> None:
            while arrivals and arrivals[0].req.arrival_ms <= now_ms:
                prefill_q.append(arrivals.popleft())

        def _fill_decode_batch() -> None:
            while decode_wait and len(active_decode) < decode_max_batch:
                active_decode.append(decode_wait.popleft())

        while arrivals or prefill_q or active_decode or decode_wait:
            _admit_arrivals(t)
            _fill_decode_batch()

            if not prefill_q and not active_decode and not decode_wait:
                t = arrivals[0].req.arrival_ms
                continue

            # Run a prefill chunk if queued; active decode requests stall during this chunk.
            if prefill_q:
                sr = prefill_q[0]
                if not sr.prefill_started:
                    matched = cache.match(sr.token_ids, update_stats=True, touch=True)
                    sr.remaining_prefill = max(1, sr.req.prompt_tokens - matched)
                    sr.prefill_started = True
                chunk = min(prefill_chunk_tokens, sr.remaining_prefill)
                t += chunk / prefill_tokens_per_ms
                sr.remaining_prefill -= chunk
                if sr.remaining_prefill == 0:
                    prefill_q.popleft()
                    cache.insert(sr.token_ids)
                    sr.first_token_ms = t
                    sr.last_token_ms = t
                    sr.remaining_output -= 1
                    ttfts.append(sr.first_token_ms - sr.req.arrival_ms)
                    if sr.remaining_output > 0:
                        decode_wait.append(sr)
                    else:
                        sr.finish_ms = t

            _admit_arrivals(t)
            _fill_decode_batch()

            # Fair chunked prefill: alternate one decode step after each prefill chunk.
            if active_decode:
                step_dur = decode_step_ms + decode_batch_slope_ms * len(active_decode)
                t += step_dur
                next_active: list[_SimReq] = []
                for sr in active_decode:
                    tpots.append(t - sr.last_token_ms)
                    sr.last_token_ms = t
                    sr.remaining_output -= 1
                    if sr.remaining_output > 0:
                        next_active.append(sr)
                    else:
                        sr.finish_ms = t
                active_decode = next_active

        total_query_tok += cache.total_query_tokens
        total_matched_tok += cache.total_matched_tokens
        total_evictions += cache.evictions
        if t > makespan_ms:
            makespan_ms = t

    hit_rate = (total_matched_tok / total_query_tok) if total_query_tok > 0 else 0.0
    total_time_ms = max(0.0, makespan_ms - first_arrival)
    return ttfts, tpots, [], hit_rate, total_time_ms, total_evictions


def _simulate_disagg_kv_aware(
    sim_reqs: list[_SimReq],
    num_prefill_workers: int,
    num_decode_workers: int,
    max_cache_tokens: int,
    prefill_tokens_per_ms: float,
    decode_step_ms: float,
    decode_batch_slope_ms: float,
    decode_max_batch: int,
    kv_bytes_per_token_mb: float,
    rdma_bw_gbps: float,
    rdma_base_latency_ms: float,
) -> tuple[list[float], list[float], list[float], float, float, int]:
    """Run disaggregated prefill & decode pools with KV-aware radix routing and RDMA KV transfer."""
    prefill_caches = [RadixPrefixCache(max_tokens=max_cache_tokens) for _ in range(num_prefill_workers)]
    prefill_free_at = [0.0 for _ in range(num_prefill_workers)]

    decode_rdma_free_at = [0.0 for _ in range(num_decode_workers)]
    decode_load_est = [0.0 for _ in range(num_decode_workers)]
    decode_buckets: list[list[_SimReq]] = [[] for _ in range(num_decode_workers)]

    ttfts: list[float] = []
    kv_transfers: list[float] = []
    first_arrival = sim_reqs[0].req.arrival_ms

    for sr in sim_reqs:
        arr = sr.req.arrival_ms

        # KV-aware routing: pick prefill worker minimizing estimated completion time.
        best_p = 0
        best_key: tuple[float, float, int] | None = None
        for pid in range(num_prefill_workers):
            matched = prefill_caches[pid].match(sr.token_ids, update_stats=False, touch=False)
            uncached = max(1, sr.req.prompt_tokens - matched)
            est_start = max(arr, prefill_free_at[pid])
            est_finish = est_start + uncached / prefill_tokens_per_ms
            key = (est_finish, prefill_free_at[pid], pid)
            if best_key is None or key < best_key:
                best_key = key
                best_p = pid

        matched = prefill_caches[best_p].match(sr.token_ids, update_stats=True, touch=True)
        prefill_caches[best_p].insert(sr.token_ids)
        uncached = max(1, sr.req.prompt_tokens - matched)
        p_start = max(arr, prefill_free_at[best_p])
        p_done = p_start + uncached / prefill_tokens_per_ms
        prefill_free_at[best_p] = p_done

        # Route KV cache to the least-loaded decode worker over async RDMA (Mooncake/NIXL style).
        best_d = min(range(num_decode_workers), key=lambda d: (decode_load_est[d], decode_rdma_free_at[d], d))
        kv_size_mb = sr.req.prompt_tokens * kv_bytes_per_token_mb
        xfer_dur = rdma_base_latency_ms + (kv_size_mb / rdma_bw_gbps)
        xfer_start = max(p_done, decode_rdma_free_at[best_d])
        xfer_done = xfer_start + xfer_dur
        decode_rdma_free_at[best_d] = xfer_done

        sr.kv_transfer_ms = xfer_done - p_done
        sr.first_token_ms = xfer_done
        sr.last_token_ms = xfer_done
        sr.decode_ready_ms = xfer_done
        sr.remaining_output -= 1
        ttfts.append(sr.first_token_ms - arr)
        kv_transfers.append(sr.kv_transfer_ms)

        if sr.remaining_output > 0:
            decode_load_est[best_d] += sr.remaining_output * decode_step_ms
            decode_buckets[best_d].append(sr)
        else:
            sr.finish_ms = xfer_done

    # Dedicated decode pool executes continuous batching with zero prefill interference.
    tpots: list[float] = []
    makespan_ms = max(sr.finish_ms for sr in sim_reqs)
    for bucket in decode_buckets:
        if not bucket:
            continue
        bucket.sort(key=lambda s: (s.decode_ready_ms, s.req.req_id))
        arrivals = deque(bucket)
        decode_wait: deque[_SimReq] = deque()
        active_decode: list[_SimReq] = []
        t = arrivals[0].decode_ready_ms

        while arrivals or decode_wait or active_decode:
            while arrivals and arrivals[0].decode_ready_ms <= t:
                decode_wait.append(arrivals.popleft())
            while decode_wait and len(active_decode) < decode_max_batch:
                active_decode.append(decode_wait.popleft())

            if not active_decode:
                t = arrivals[0].decode_ready_ms
                continue

            step_dur = decode_step_ms + decode_batch_slope_ms * len(active_decode)
            t += step_dur
            next_active: list[_SimReq] = []
            for sr in active_decode:
                tpots.append(t - sr.last_token_ms)
                sr.last_token_ms = t
                sr.remaining_output -= 1
                if sr.remaining_output > 0:
                    next_active.append(sr)
                else:
                    sr.finish_ms = t
            active_decode = next_active

        if t > makespan_ms:
            makespan_ms = t

    total_query_tok = sum(c.total_query_tokens for c in prefill_caches)
    total_matched_tok = sum(c.total_matched_tokens for c in prefill_caches)
    total_evictions = sum(c.evictions for c in prefill_caches)
    hit_rate = (total_matched_tok / total_query_tok) if total_query_tok > 0 else 0.0
    total_time_ms = max(0.0, makespan_ms - first_arrival)
    return ttfts, tpots, kv_transfers, hit_rate, total_time_ms, total_evictions


def simulate_serving(
    requests: Sequence[Request],
    mode: ServingMode = "disagg_kv_aware",
    num_prefill_workers: int = 2,
    num_decode_workers: int = 2,
    *,
    max_cache_tokens: int = 16384,
    prefill_tokens_per_ms: float = 32.0,
    prefill_chunk_tokens: int = 512,
    decode_step_ms: float = 12.0,
    decode_batch_slope_ms: float = 0.6,
    decode_max_batch: int = 64,
    kv_bytes_per_token_mb: float = 0.08,
    rdma_bw_gbps: float = 50.0,
    rdma_base_latency_ms: float = 0.15,
    shared_prefix_ratio: float = 0.75,
) -> ServingResult:
    """Simulate LLM serving under colocated round-robin or disaggregated KV-aware P/D.

    Both modes use the exact same total GPU count (``num_prefill_workers + num_decode_workers``)
    for an apples-to-apples comparison:
    - ``"colocated_rr"`` assigns requests round-robin across homogeneous workers that
      alternate chunked prefill and decode, inducing prefill-blocking-decode stalls
      and duplicating/scattering shared prompt prefixes across workers.
    - ``"disagg_kv_aware"`` dedicates ``num_prefill_workers`` to KV-aware radix-routed
      prefill and ``num_decode_workers`` to interference-free continuous decode,
      transferring KV caches over an async RDMA link (Mooncake/NIXL style).
    """
    if mode not in _VALID_MODES:
        raise ValueError(f"Unsupported mode {mode!r}; expected one of {_VALID_MODES}")
    if num_prefill_workers <= 0 or num_decode_workers <= 0:
        raise ValueError("worker counts must be positive")
    if prefill_tokens_per_ms <= 0 or prefill_chunk_tokens <= 0:
        raise ValueError("prefill throughput and chunk size must be positive")
    if decode_step_ms <= 0 or decode_batch_slope_ms < 0 or decode_max_batch <= 0:
        raise ValueError("invalid decode parameters")
    if kv_bytes_per_token_mb < 0 or rdma_bw_gbps <= 0 or rdma_base_latency_ms < 0:
        raise ValueError("invalid RDMA transfer parameters")

    if len(requests) == 0:
        return ServingResult(
            mode=mode,
            num_requests=0,
            num_prefill_workers=num_prefill_workers,
            num_decode_workers=num_decode_workers,
            ttft_p50_ms=0.0,
            ttft_p99_ms=0.0,
            tpot_p50_ms=0.0,
            tpot_p99_ms=0.0,
            prefix_hit_rate=0.0,
            throughput_tok_s=0.0,
            total_time_ms=0.0,
            total_output_tokens=0,
            total_prompt_tokens=0,
            mean_kv_transfer_ms=0.0,
            total_evictions=0,
        )

    ordered = sorted(requests, key=lambda r: (r.arrival_ms, r.req_id))
    sim_reqs = [
        _SimReq(
            req=r,
            token_ids=_build_request_tokens(r, shared_prefix_ratio=shared_prefix_ratio),
            remaining_output=r.output_tokens,
        )
        for r in ordered
    ]

    if mode == "colocated_rr":
        total_workers = num_prefill_workers + num_decode_workers
        ttfts, tpots, kv_transfers, hit_rate, total_time_ms, total_evictions = _simulate_colocated_rr(
            sim_reqs=sim_reqs,
            num_workers=total_workers,
            max_cache_tokens=max_cache_tokens,
            prefill_tokens_per_ms=prefill_tokens_per_ms,
            prefill_chunk_tokens=prefill_chunk_tokens,
            decode_step_ms=decode_step_ms,
            decode_batch_slope_ms=decode_batch_slope_ms,
            decode_max_batch=decode_max_batch,
        )
    else:
        ttfts, tpots, kv_transfers, hit_rate, total_time_ms, total_evictions = _simulate_disagg_kv_aware(
            sim_reqs=sim_reqs,
            num_prefill_workers=num_prefill_workers,
            num_decode_workers=num_decode_workers,
            max_cache_tokens=max_cache_tokens,
            prefill_tokens_per_ms=prefill_tokens_per_ms,
            decode_step_ms=decode_step_ms,
            decode_batch_slope_ms=decode_batch_slope_ms,
            decode_max_batch=decode_max_batch,
            kv_bytes_per_token_mb=kv_bytes_per_token_mb,
            rdma_bw_gbps=rdma_bw_gbps,
            rdma_base_latency_ms=rdma_base_latency_ms,
        )

    total_output_tokens = sum(r.output_tokens for r in ordered)
    total_prompt_tokens = sum(r.prompt_tokens for r in ordered)
    throughput = (total_output_tokens / (total_time_ms / 1000.0)) if total_time_ms > 0 else 0.0
    mean_kv = float(np.mean(kv_transfers)) if kv_transfers else 0.0

    return ServingResult(
        mode=mode,
        num_requests=len(ordered),
        num_prefill_workers=num_prefill_workers,
        num_decode_workers=num_decode_workers,
        ttft_p50_ms=_percentile(ttfts, 50),
        ttft_p99_ms=_percentile(ttfts, 99),
        tpot_p50_ms=_percentile(tpots, 50),
        tpot_p99_ms=_percentile(tpots, 99),
        prefix_hit_rate=hit_rate,
        throughput_tok_s=throughput,
        total_time_ms=total_time_ms,
        total_output_tokens=total_output_tokens,
        total_prompt_tokens=total_prompt_tokens,
        mean_kv_transfer_ms=mean_kv,
        total_evictions=total_evictions,
    )
