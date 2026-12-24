"""Fixed-size paged KV block table uniting Radix prefix caching, MLA pages, and eviction.

Integrates concepts from:
- ``pd_scheduler.py`` (``Request``, ``generate_agent_workload``, Radix prefix trees, P/D serving)
- ``mla_kv.py`` (``MLAAttention.kv_cache_bytes`` compressed latent sizing)
- ``kv_eviction.py`` (``evict_kv_cache`` sink / recent / H2O eviction semantics)
- ``hw_sim.py`` (``HARDWARE_PRESETS``, ``MODEL_PRESETS``, ``KV_BYTES_PER_ELEM`` interconnect & sizing)

DISCLAIMER:
    All throughput, latency, utilization, fragmentation, and KV-transfer numbers
    produced by this module come from an **analytical simulation, not hardware
    measurement**. No physical GPU, NVLink, RDMA, or HBM timings are measured here.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
import heapq
import math
from typing import Literal

import numpy as np
import torch

from inference_frontier.hw_sim import (
    HARDWARE_PRESETS,
    KV_BYTES_PER_ELEM,
    MODEL_PRESETS,
    Precision,
)
from inference_frontier.kv_eviction import EvictionPolicy, evict_kv_cache
from inference_frontier.mla_kv import MLAAttention
from inference_frontier.pd_scheduler import Request, _gen_tokens, _percentile, _stable_seed, generate_agent_workload

KVPageMode = Literal["gqa", "mla"]
EvictionHookPolicy = Literal["lru", "sink_recent", "sink_h2o"]

_VALID_KV_MODES: tuple[KVPageMode, ...] = ("gqa", "mla")
_VALID_EVICTION_POLICIES: tuple[EvictionHookPolicy, ...] = ("lru", "sink_recent", "sink_h2o")


@dataclass(frozen=True)
class KVPageLayout:
    """Physical KV-cache page geometry shared across radix caching and P/D transfer."""

    mode: KVPageMode
    block_size: int
    n_layers: int
    bytes_per_token: int
    bytes_per_block: int
    dtype_bytes: float
    label: str

    def __post_init__(self) -> None:
        if self.mode not in _VALID_KV_MODES:
            raise ValueError(f"Unsupported KV page mode {self.mode!r}; expected {_VALID_KV_MODES}")
        if self.block_size <= 0:
            raise ValueError("block_size must be positive")
        if self.n_layers <= 0:
            raise ValueError("n_layers must be positive")
        if self.bytes_per_token <= 0 or self.bytes_per_block <= 0:
            raise ValueError("bytes_per_token and bytes_per_block must be positive")
        if self.bytes_per_block != self.block_size * self.bytes_per_token:
            raise ValueError("bytes_per_block must equal block_size * bytes_per_token")

    @classmethod
    def from_mla_attention(
        cls,
        mla: MLAAttention,
        block_size: int = 16,
        n_layers: int = 32,
        dtype_bytes: int = 2,
        mode: KVPageMode = "mla",
        n_kv_heads: int | None = None,
        label: str | None = None,
    ) -> KVPageLayout:
        """Build a page layout using ``MLAAttention.kv_cache_bytes`` sizing."""
        stats = mla.kv_cache_bytes(seq_len=1, n_layers=n_layers, dtype_bytes=dtype_bytes)
        if mode == "mla":
            bpt = int(stats["mla_bytes"])
            default_label = f"MLA (r={mla.kv_lora_rank}+{mla.qk_rope_head_dim})"
        elif mode == "gqa":
            if n_kv_heads is None:
                bpt = int(stats["mha_bytes"])
                default_label = f"MHA ({mla.n_heads}h)"
            else:
                if n_kv_heads <= 0:
                    raise ValueError("n_kv_heads must be positive")
                elems = n_kv_heads * (mla.qk_head_dim + mla.v_head_dim)
                bpt = int(n_layers * elems * dtype_bytes)
                default_label = f"GQA ({n_kv_heads}kvh)"
        else:
            raise ValueError(f"Unsupported KV page mode {mode!r}; expected {_VALID_KV_MODES}")
        return cls(
            mode=mode,
            block_size=block_size,
            n_layers=n_layers,
            bytes_per_token=bpt,
            bytes_per_block=block_size * bpt,
            dtype_bytes=float(dtype_bytes),
            label=label or default_label,
        )

    @classmethod
    def from_model_preset(
        cls,
        model_key: str,
        block_size: int = 16,
        precision: Precision = "bf16",
        mode: KVPageMode = "gqa",
        mla_ratio: float | None = None,
        label: str | None = None,
    ) -> KVPageLayout:
        """Build a page layout matching ``hw_sim.MODEL_PRESETS`` KV sizing."""
        if model_key not in MODEL_PRESETS:
            raise KeyError(f"Unknown model preset {model_key!r}; available: {sorted(MODEL_PRESETS)}")
        if precision not in KV_BYTES_PER_ELEM:
            raise ValueError(f"Unsupported precision {precision!r}")
        if mode not in _VALID_KV_MODES:
            raise ValueError(f"Unsupported KV page mode {mode!r}; expected {_VALID_KV_MODES}")

        model = MODEL_PRESETS[model_key]
        elem_bytes = KV_BYTES_PER_ELEM[precision]
        base_bpt = 2.0 * model.n_layers * model.n_kv_heads * model.head_dim * elem_bytes

        if mode == "gqa":
            bpt = max(1, int(round(base_bpt)))
            default_label = f"{model.key}/GQA-{model.n_kv_heads}/{precision}"
        else:
            ratio = model.default_mla_ratio if mla_ratio is None else mla_ratio
            if ratio <= 0:
                raise ValueError("mla_ratio must be positive")
            bpt = max(1, int(round(base_bpt / ratio)))
            default_label = f"{model.key}/MLA-{ratio:.1f}x/{precision}"

        return cls(
            mode=mode,
            block_size=block_size,
            n_layers=model.n_layers,
            bytes_per_token=bpt,
            bytes_per_block=block_size * bpt,
            dtype_bytes=elem_bytes,
            label=label or default_label,
        )


class _PagedRadixNode:
    """Block-granularity radix tree node pointing to one physical KV page."""

    __slots__ = ("block_tokens", "block_id", "parent", "children", "depth_blocks")

    def __init__(
        self,
        block_tokens: tuple[int, ...],
        block_id: int,
        parent: _PagedRadixNode | None,
        depth_blocks: int,
    ) -> None:
        self.block_tokens: tuple[int, ...] = block_tokens
        self.block_id: int = block_id
        self.parent: _PagedRadixNode | None = parent
        self.children: dict[tuple[int, ...], _PagedRadixNode] = {}
        self.depth_blocks: int = depth_blocks

    @property
    def is_leaf(self) -> bool:
        return len(self.children) == 0


@dataclass
class PhysicalPage:
    """Metadata for a single fixed-size physical KV-cache page."""

    block_id: int
    block_size: int
    token_ids: tuple[int, ...] = ()
    num_tokens: int = 0
    ref_count: int = 0
    last_access_tick: int = 0
    access_count: int = 0
    attention_weight: float = 0.0
    seq_position: int = 0
    is_sink: bool = False
    cached_node: _PagedRadixNode | None = None

    @property
    def is_full(self) -> bool:
        return self.num_tokens == self.block_size

    @property
    def wasted_slots(self) -> int:
        return self.block_size - self.num_tokens

    def reset(self) -> None:
        self.token_ids = ()
        self.num_tokens = 0
        self.ref_count = 0
        self.last_access_tick = 0
        self.access_count = 0
        self.attention_weight = 0.0
        self.seq_position = 0
        self.is_sink = False
        self.cached_node = None


@dataclass(frozen=True)
class PrefixMatch:
    """Result of matching a token sequence against cached full KV pages."""

    matched_block_ids: tuple[int, ...]
    matched_tokens: int
    matched_nodes: tuple[_PagedRadixNode, ...]


@dataclass(frozen=True)
class AllocationResult:
    """Outcome of allocating or extending paged KV blocks for a sequence."""

    seq_id: int
    block_ids: tuple[int, ...]
    matched_tokens: int
    allocated_new_blocks: int
    dedup_hits: int
    cow_copies: int
    num_tokens: int
    reserved_slots: int
    wasted_slots: int
    allocated_bytes: int
    active_bytes: int


@dataclass(frozen=True)
class BlockTableStats:
    """Snapshot of pool utilization, fragmentation, hits, CoW, and evictions."""

    capacity_blocks: int
    allocated_blocks: int
    free_blocks: int
    pinned_blocks: int
    cached_idle_blocks: int
    utilization: float
    peak_utilization: float
    mean_utilization: float
    live_fragmentation_pct: float
    cumulative_fragmentation_pct: float
    prefix_hit_rate: float
    total_evictions: int
    eviction_hook_calls: int
    evicted_tokens: int
    evicted_sink_blocks: int
    cow_copies: int
    dedup_hits: int


@dataclass
class _SequenceState:
    """Live sequence owning ordered physical page references."""

    seq_id: int
    block_ids: list[int]
    num_tokens: int
    tail_node: _PagedRadixNode


class PagedBlockTable:
    """Fixed-size paged KV block table with block-aligned Radix caching and eviction.

    Each physical page holds up to ``layout.block_size`` tokens of either full GQA
    KV state or compressed MLA ``(c_kv, k_r)`` latents. Full blocks are indexed in
    a block-granularity radix tree so shared prefixes reuse identical physical pages
    via reference counting. Partial tail blocks stay private to the owning sequence
    until forked (triggering copy-on-write on the next append) or filled to
    ``block_size`` (triggering radix deduplication).

    When ``allocated_blocks >= ceil(capacity_blocks * high_watermark)``, a hysteresis
    eviction hook invokes ``kv_eviction.evict_kv_cache`` over unpinned radix leaf
    pages down to ``int(capacity_blocks * low_watermark)``.
    """

    def __init__(
        self,
        layout: KVPageLayout,
        capacity_blocks: int,
        *,
        high_watermark: float = 0.85,
        low_watermark: float = 0.65,
        eviction_policy: EvictionHookPolicy = "lru",
        num_sink_blocks: int = 4,
        recent_window_blocks: int = 4,
    ) -> None:
        if capacity_blocks <= 0:
            raise ValueError("capacity_blocks must be positive")
        if not (0.0 < low_watermark <= high_watermark <= 1.0):
            raise ValueError("watermarks must satisfy 0 < low_watermark <= high_watermark <= 1")
        if eviction_policy not in _VALID_EVICTION_POLICIES:
            raise ValueError(
                f"Unsupported eviction_policy {eviction_policy!r}; expected {_VALID_EVICTION_POLICIES}"
            )
        if num_sink_blocks < 0 or recent_window_blocks < 0:
            raise ValueError("num_sink_blocks and recent_window_blocks must be non-negative")

        self.layout = layout
        self.block_size = layout.block_size
        self.capacity_blocks = capacity_blocks
        self.high_watermark = high_watermark
        self.low_watermark = low_watermark
        self.eviction_policy: EvictionHookPolicy = eviction_policy
        self.num_sink_blocks = num_sink_blocks
        self.recent_window_blocks = recent_window_blocks

        self._high_watermark_blocks = max(1, math.ceil(capacity_blocks * high_watermark))
        self._low_watermark_blocks = min(
            self._high_watermark_blocks,
            int(capacity_blocks * low_watermark),
        )

        self._pages: list[PhysicalPage] = [
            PhysicalPage(block_id=i, block_size=self.block_size) for i in range(capacity_blocks)
        ]
        self._free_list: deque[int] = deque(range(capacity_blocks))
        self._sequences: dict[int, _SequenceState] = {}
        self._root = _PagedRadixNode(block_tokens=(), block_id=-1, parent=None, depth_blocks=0)
        self._tick = 0

        # Telemetry counters.
        self.total_queries = 0
        self.total_query_tokens = 0
        self.total_matched_tokens = 0
        self.total_evictions = 0
        self.eviction_hook_calls = 0
        self.evicted_tokens = 0
        self.evicted_sink_blocks = 0
        self.cow_copies = 0
        self.dedup_hits = 0

        self.peak_allocated_blocks = 0
        self._util_sum = 0.0
        self._util_samples = 0
        self._cum_reserved_slots = 0
        self._cum_wasted_slots = 0

    @property
    def free_blocks(self) -> int:
        return len(self._free_list)

    @property
    def allocated_blocks(self) -> int:
        return self.capacity_blocks - len(self._free_list)

    @property
    def pinned_blocks(self) -> int:
        return sum(1 for p in self._pages if p.ref_count > 0)

    @property
    def cached_idle_blocks(self) -> int:
        return sum(1 for p in self._pages if p.ref_count == 0 and p.cached_node is not None)

    @property
    def prefix_hit_rate(self) -> float:
        if self.total_query_tokens == 0:
            return 0.0
        return self.total_matched_tokens / self.total_query_tokens

    def get_page(self, block_id: int) -> PhysicalPage:
        return self._pages[block_id]

    def get_sequence_blocks(self, seq_id: int) -> tuple[int, ...]:
        if seq_id not in self._sequences:
            raise KeyError(f"Unknown sequence id {seq_id}")
        return tuple(self._sequences[seq_id].block_ids)

    def _next_tick(self) -> int:
        self._tick += 1
        return self._tick

    def _record_utilization(self) -> None:
        alloc = self.allocated_blocks
        if alloc > self.peak_allocated_blocks:
            self.peak_allocated_blocks = alloc
        self._util_sum += alloc / self.capacity_blocks
        self._util_samples += 1

    def match_prefix(
        self,
        token_ids: Sequence[int],
        *,
        update_stats: bool = True,
        touch: bool = True,
        hit_weight: float = 1.0,
    ) -> PrefixMatch:
        """Match the longest block-aligned prefix in the radix tree."""
        n = len(token_ids)
        if update_stats:
            self.total_queries += 1
            self.total_query_tokens += n

        n_full = n // self.block_size
        if n_full == 0:
            return PrefixMatch(matched_block_ids=(), matched_tokens=0, matched_nodes=())

        tick = self._next_tick() if touch else 0
        cur = self._root
        matched_ids: list[int] = []
        matched_nodes: list[_PagedRadixNode] = []

        for b_idx in range(n_full):
            start = b_idx * self.block_size
            chunk = tuple(token_ids[start : start + self.block_size])
            child = cur.children.get(chunk)
            if child is None:
                break
            matched_ids.append(child.block_id)
            matched_nodes.append(child)
            if touch:
                page = self._pages[child.block_id]
                page.last_access_tick = tick
                page.access_count += 1
                page.attention_weight += hit_weight
            cur = child

        matched_tokens = len(matched_ids) * self.block_size
        if update_stats:
            self.total_matched_tokens += matched_tokens
        return PrefixMatch(
            matched_block_ids=tuple(matched_ids),
            matched_tokens=matched_tokens,
            matched_nodes=tuple(matched_nodes),
        )

    def _iter_evictable_leaves(self) -> list[_PagedRadixNode]:
        leaves: list[_PagedRadixNode] = []
        stack = list(self._root.children.values())
        while stack:
            node = stack.pop()
            if node.is_leaf:
                if self._pages[node.block_id].ref_count == 0:
                    leaves.append(node)
            else:
                stack.extend(node.children.values())
        return leaves

    def _free_leaf_node(self, node: _PagedRadixNode) -> None:
        parent = node.parent
        assert parent is not None
        assert node.is_leaf
        page = self._pages[node.block_id]
        assert page.ref_count == 0
        del parent.children[node.block_tokens]
        freed_tokens = page.num_tokens
        was_sink = page.is_sink
        page.reset()
        self._free_list.append(node.block_id)
        self.total_evictions += 1
        self.evicted_tokens += freed_tokens
        if was_sink:
            self.evicted_sink_blocks += 1

    def _select_victims_via_kv_eviction(
        self,
        leaves: list[_PagedRadixNode],
        num_to_evict: int,
        allow_sink_evict: bool,
    ) -> list[_PagedRadixNode]:
        """Select leaf pages to evict by invoking ``kv_eviction.evict_kv_cache``."""
        if not leaves or num_to_evict <= 0:
            return []

        if self.eviction_policy == "lru" or allow_sink_evict:
            ordered = sorted(
                leaves,
                key=lambda n: (self._pages[n.block_id].last_access_tick, n.block_id),
            )
            kv_policy: EvictionPolicy = "fifo"
            actual_sinks = 0
            recent_win = 0
        else:
            sink_leaves = sorted(
                (n for n in leaves if self._pages[n.block_id].is_sink),
                key=lambda n: (
                    -self._pages[n.block_id].attention_weight,
                    -self._pages[n.block_id].last_access_tick,
                    n.block_id,
                ),
            )
            non_sink_leaves = sorted(
                (n for n in leaves if not self._pages[n.block_id].is_sink),
                key=lambda n: (self._pages[n.block_id].last_access_tick, n.block_id),
            )
            protected_sinks = sink_leaves[: self.num_sink_blocks]
            spill_sinks = sorted(
                sink_leaves[self.num_sink_blocks :],
                key=lambda n: (self._pages[n.block_id].last_access_tick, n.block_id),
            )
            # Keep protected sinks in front [0 : actual_sinks]; order rest oldest->newest.
            ordered = protected_sinks + spill_sinks + non_sink_leaves
            actual_sinks = len(protected_sinks)
            if self.eviction_policy == "sink_recent":
                kv_policy = "sink_recent"
                recent_win = 0
            else:
                kv_policy = "sink_h2o"
                recent_win = self.recent_window_blocks

        n_cand = len(ordered)
        # Peel one victim per round (capped at num_to_evict) when called from the tree loop
        # so newly exposed cold parents compete before hot heavy-hitter leaves are dropped.
        step_evict = min(num_to_evict, 1)
        keep_budget = max(0, n_cand - step_evict)
        if not allow_sink_evict and self.eviction_policy != "lru" and actual_sinks > 0:
            # Never ask evict_kv_cache to drop protected sink leaves during soft HWM eviction.
            keep_budget = max(keep_budget, actual_sinks)
        if keep_budget >= n_cand:
            return []

        k_idx = torch.arange(n_cand, dtype=torch.float32).unsqueeze(-1)
        scores = torch.tensor(
            [self._pages[n.block_id].attention_weight for n in ordered],
            dtype=torch.float32,
        )
        _, _, kept_indices = evict_kv_cache(
            k_idx,
            k_idx,
            scores,
            budget=keep_budget,
            num_sinks=actual_sinks,
            recent_window=recent_win,
            policy=kv_policy,
        )
        kept_set = set(kept_indices.tolist())
        return [ordered[i] for i in range(n_cand) if i not in kept_set]

    def _evict_to_target(self, target_blocks: int, *, allow_sink_evict: bool = False) -> int:
        evicted_now = 0
        if self.allocated_blocks <= target_blocks:
            return 0
        self.eviction_hook_calls += 1
        while self.allocated_blocks > target_blocks:
            leaves = self._iter_evictable_leaves()
            if not leaves:
                break
            needed = self.allocated_blocks - target_blocks
            victims = self._select_victims_via_kv_eviction(
                leaves=leaves,
                num_to_evict=needed,
                allow_sink_evict=allow_sink_evict,
            )
            if not victims:
                break
            for victim in victims:
                self._free_leaf_node(victim)
                evicted_now += 1
        return evicted_now

    def _acquire_free_block(self) -> int:
        """Pop one free physical block, invoking the high-watermark eviction hook first."""
        if self.allocated_blocks >= self._high_watermark_blocks or not self._free_list:
            self._evict_to_target(self._low_watermark_blocks, allow_sink_evict=False)
        if not self._free_list:
            # Hard pressure: evict one protected sink leaf if all remaining leaves are sinks.
            self._evict_to_target(max(0, self.capacity_blocks - 1), allow_sink_evict=True)
        if not self._free_list:
            raise MemoryError(
                f"PagedBlockTable exhausted: all {self.capacity_blocks} blocks are pinned by active sequences"
            )
        return self._free_list.popleft()

    def _init_page(
        self,
        block_id: int,
        token_ids: tuple[int, ...],
        seq_position: int,
        tick: int,
        attention_weight: float,
        cached_node: _PagedRadixNode | None = None,
    ) -> None:
        page = self._pages[block_id]
        page.token_ids = token_ids
        page.num_tokens = len(token_ids)
        page.ref_count = 1
        page.last_access_tick = tick
        page.access_count = 1
        page.is_sink = seq_position == 0
        page.seq_position = seq_position
        base_score = attention_weight + (0.5 if page.is_sink else 0.0)
        page.attention_weight = max(0.0, base_score)
        page.cached_node = cached_node

    def _page_score_from_tokens(
        self,
        attention_scores: Sequence[float] | None,
        start: int,
        end: int,
    ) -> float:
        if attention_scores is None:
            return 1.0
        chunk = attention_scores[start:end]
        return float(sum(chunk)) if chunk else 0.0

    def allocate_sequence(
        self,
        seq_id: int,
        token_ids: Sequence[int],
        *,
        attention_scores: Sequence[float] | None = None,
        update_stats: bool = True,
    ) -> AllocationResult:
        """Allocate paged KV blocks for a new sequence, sharing cached prefix blocks."""
        if seq_id in self._sequences:
            raise ValueError(f"Sequence {seq_id} is already active")
        n = len(token_ids)
        if n == 0:
            raise ValueError("token_ids must be non-empty")
        if attention_scores is not None and len(attention_scores) != n:
            raise ValueError("len(attention_scores) must equal len(token_ids)")

        tokens = tuple(token_ids)
        tick = self._next_tick()
        match = self.match_prefix(tokens, update_stats=update_stats, touch=True)

        block_ids: list[int] = list(match.matched_block_ids)
        for bid in block_ids:
            self._pages[bid].ref_count += 1

        tail_node = match.matched_nodes[-1] if match.matched_nodes else self._root
        pos = match.matched_tokens
        new_blocks = 0
        dedup_hits = 0

        while pos < n:
            end = min(pos + self.block_size, n)
            chunk = tokens[pos:end]
            page_score = self._page_score_from_tokens(attention_scores, pos, end)

            if len(chunk) == self.block_size:
                existing = tail_node.children.get(chunk)
                if existing is not None:
                    page = self._pages[existing.block_id]
                    page.ref_count += 1
                    page.last_access_tick = tick
                    page.access_count += 1
                    page.attention_weight += page_score
                    block_ids.append(existing.block_id)
                    tail_node = existing
                    dedup_hits += 1
                    self.dedup_hits += 1
                    pos = end
                    continue

                bid = self._acquire_free_block()
                new_node = _PagedRadixNode(
                    block_tokens=chunk,
                    block_id=bid,
                    parent=tail_node,
                    depth_blocks=tail_node.depth_blocks + 1,
                )
                tail_node.children[chunk] = new_node
                self._init_page(bid, chunk, pos, tick, page_score, cached_node=new_node)
                block_ids.append(bid)
                tail_node = new_node
                new_blocks += 1
            else:
                bid = self._acquire_free_block()
                self._init_page(bid, chunk, pos, tick, page_score, cached_node=None)
                block_ids.append(bid)
                new_blocks += 1
            pos = end

        self._sequences[seq_id] = _SequenceState(
            seq_id=seq_id,
            block_ids=block_ids,
            num_tokens=n,
            tail_node=tail_node,
        )

        reserved_slots = len(block_ids) * self.block_size
        wasted_slots = reserved_slots - n
        self._cum_reserved_slots += reserved_slots
        self._cum_wasted_slots += wasted_slots
        self._record_utilization()

        return AllocationResult(
            seq_id=seq_id,
            block_ids=tuple(block_ids),
            matched_tokens=match.matched_tokens,
            allocated_new_blocks=new_blocks,
            dedup_hits=dedup_hits,
            cow_copies=0,
            num_tokens=n,
            reserved_slots=reserved_slots,
            wasted_slots=wasted_slots,
            allocated_bytes=len(block_ids) * self.layout.bytes_per_block,
            active_bytes=n * self.layout.bytes_per_token,
        )

    def fork_sequence(self, src_seq_id: int, dst_seq_id: int) -> tuple[int, ...]:
        """Fork an active sequence zero-copy by sharing all pages via refcounting."""
        if src_seq_id not in self._sequences:
            raise KeyError(f"Unknown source sequence {src_seq_id}")
        if dst_seq_id in self._sequences:
            raise ValueError(f"Destination sequence {dst_seq_id} is already active")
        src = self._sequences[src_seq_id]
        tick = self._next_tick()
        for bid in src.block_ids:
            page = self._pages[bid]
            page.ref_count += 1
            page.last_access_tick = tick
        self._sequences[dst_seq_id] = _SequenceState(
            seq_id=dst_seq_id,
            block_ids=list(src.block_ids),
            num_tokens=src.num_tokens,
            tail_node=src.tail_node,
        )
        return tuple(src.block_ids)

    def append_tokens(
        self,
        seq_id: int,
        new_tokens: Sequence[int],
        *,
        attention_scores: Sequence[float] | None = None,
    ) -> AllocationResult:
        """Append tokens to an active sequence, using CoW on shared partial tail pages."""
        if seq_id not in self._sequences:
            raise KeyError(f"Unknown sequence {seq_id}")
        if attention_scores is not None and len(attention_scores) != len(new_tokens):
            raise ValueError("len(attention_scores) must equal len(new_tokens)")

        seq = self._sequences[seq_id]
        tick = self._next_tick()
        tokens = tuple(new_tokens)
        pos = 0
        new_blocks = 0
        cow_copies = 0
        dedup_hits = 0

        while pos < len(tokens):
            tail_bid = seq.block_ids[-1]
            tail_page = self._pages[tail_bid]

            if not tail_page.is_full:
                take = min(self.block_size - tail_page.num_tokens, len(tokens) - pos)
                add_chunk = tokens[pos : pos + take]
                add_score = self._page_score_from_tokens(attention_scores, pos, pos + take)
                merged = tail_page.token_ids + add_chunk
                page_pos = tail_page.seq_position

                if tail_page.ref_count > 1:
                    # Copy-on-write: fork the shared partial tail block before mutating.
                    new_bid = self._acquire_free_block()
                    tail_page.ref_count -= 1
                    merged_score = tail_page.attention_weight + add_score
                    self._init_page(new_bid, merged, page_pos, tick, merged_score, cached_node=None)
                    seq.block_ids[-1] = new_bid
                    tail_bid = new_bid
                    tail_page = self._pages[new_bid]
                    cow_copies += 1
                    self.cow_copies += 1
                    new_blocks += 1
                else:
                    tail_page.token_ids = merged
                    tail_page.num_tokens = len(merged)
                    tail_page.last_access_tick = tick
                    tail_page.access_count += 1
                    tail_page.attention_weight += add_score

                seq.num_tokens += take
                pos += take

                if tail_page.is_full:
                    existing = seq.tail_node.children.get(tail_page.token_ids)
                    if existing is not None:
                        # Deduplicate against an already-cached full block under the same prefix.
                        tail_page.reset()
                        self._free_list.append(tail_bid)
                        ex_page = self._pages[existing.block_id]
                        ex_page.ref_count += 1
                        ex_page.last_access_tick = tick
                        ex_page.access_count += 1
                        ex_page.attention_weight += add_score
                        seq.block_ids[-1] = existing.block_id
                        seq.tail_node = existing
                        dedup_hits += 1
                        self.dedup_hits += 1
                    else:
                        node = _PagedRadixNode(
                            block_tokens=tail_page.token_ids,
                            block_id=tail_bid,
                            parent=seq.tail_node,
                            depth_blocks=seq.tail_node.depth_blocks + 1,
                        )
                        seq.tail_node.children[tail_page.token_ids] = node
                        tail_page.cached_node = node
                        seq.tail_node = node
                continue

            # Tail is full: allocate or deduplicate a fresh block.
            take = min(self.block_size, len(tokens) - pos)
            chunk = tokens[pos : pos + take]
            page_score = self._page_score_from_tokens(attention_scores, pos, pos + take)
            page_pos = seq.num_tokens

            if len(chunk) == self.block_size:
                existing = seq.tail_node.children.get(chunk)
                if existing is not None:
                    ex_page = self._pages[existing.block_id]
                    ex_page.ref_count += 1
                    ex_page.last_access_tick = tick
                    ex_page.access_count += 1
                    ex_page.attention_weight += page_score
                    seq.block_ids.append(existing.block_id)
                    seq.tail_node = existing
                    seq.num_tokens += take
                    pos += take
                    dedup_hits += 1
                    self.dedup_hits += 1
                    continue

                bid = self._acquire_free_block()
                node = _PagedRadixNode(
                    block_tokens=chunk,
                    block_id=bid,
                    parent=seq.tail_node,
                    depth_blocks=seq.tail_node.depth_blocks + 1,
                )
                seq.tail_node.children[chunk] = node
                self._init_page(bid, chunk, page_pos, tick, page_score, cached_node=node)
                seq.block_ids.append(bid)
                seq.tail_node = node
            else:
                bid = self._acquire_free_block()
                self._init_page(bid, chunk, page_pos, tick, page_score, cached_node=None)
                seq.block_ids.append(bid)

            new_blocks += 1
            seq.num_tokens += take
            pos += take

        reserved_slots = len(seq.block_ids) * self.block_size
        wasted_slots = reserved_slots - seq.num_tokens
        self._record_utilization()

        return AllocationResult(
            seq_id=seq_id,
            block_ids=tuple(seq.block_ids),
            matched_tokens=seq.num_tokens - len(tokens),
            allocated_new_blocks=new_blocks,
            dedup_hits=dedup_hits,
            cow_copies=cow_copies,
            num_tokens=seq.num_tokens,
            reserved_slots=reserved_slots,
            wasted_slots=wasted_slots,
            allocated_bytes=len(seq.block_ids) * self.layout.bytes_per_block,
            active_bytes=seq.num_tokens * self.layout.bytes_per_token,
        )

    def release_sequence(self, seq_id: int) -> None:
        """Release sequence pins; cached full blocks remain eligible until evicted."""
        seq = self._sequences.pop(seq_id, None)
        if seq is None:
            raise KeyError(f"Unknown sequence {seq_id}")
        for bid in seq.block_ids:
            page = self._pages[bid]
            page.ref_count -= 1
            if page.ref_count < 0:
                raise RuntimeError(f"Negative ref_count on block {bid}")
            if page.ref_count == 0 and page.cached_node is None:
                page.reset()
                self._free_list.append(bid)

    def stats(self) -> BlockTableStats:
        """Return a snapshot of utilization, fragmentation, hits, CoW, and evictions."""
        alloc = self.allocated_blocks
        live_reserved = 0
        live_wasted = 0
        for p in self._pages:
            if p.ref_count > 0 or p.cached_node is not None:
                live_reserved += self.block_size
                live_wasted += p.wasted_slots
        live_frag = (live_wasted / live_reserved * 100.0) if live_reserved > 0 else 0.0
        cum_frag = (
            self._cum_wasted_slots / self._cum_reserved_slots * 100.0
            if self._cum_reserved_slots > 0
            else 0.0
        )
        mean_util = (self._util_sum / self._util_samples) if self._util_samples > 0 else 0.0
        return BlockTableStats(
            capacity_blocks=self.capacity_blocks,
            allocated_blocks=alloc,
            free_blocks=self.free_blocks,
            pinned_blocks=self.pinned_blocks,
            cached_idle_blocks=self.cached_idle_blocks,
            utilization=alloc / self.capacity_blocks,
            peak_utilization=self.peak_allocated_blocks / self.capacity_blocks,
            mean_utilization=mean_util,
            live_fragmentation_pct=live_frag,
            cumulative_fragmentation_pct=cum_frag,
            prefix_hit_rate=self.prefix_hit_rate,
            total_evictions=self.total_evictions,
            eviction_hook_calls=self.eviction_hook_calls,
            evicted_tokens=self.evicted_tokens,
            evicted_sink_blocks=self.evicted_sink_blocks,
            cow_copies=self.cow_copies,
            dedup_hits=self.dedup_hits,
        )

    def verify_invariants(self) -> int:
        """Assert pool, refcount, and radix-tree structural invariants; return allocated count."""
        free_set = set(self._free_list)
        assert len(free_set) == len(self._free_list), "duplicate block_id in free_list"

        expected_refs = [0] * self.capacity_blocks
        for seq in self._sequences.values():
            for bid in seq.block_ids:
                assert 0 <= bid < self.capacity_blocks
                assert bid not in free_set, f"active sequence holds free block {bid}"
                expected_refs[bid] += 1

        tree_blocks: set[int] = set()
        stack = [self._root]
        while stack:
            node = stack.pop()
            for key, child in node.children.items():
                assert child.parent is node
                assert child.block_tokens == key
                assert len(key) == self.block_size
                assert child.depth_blocks == node.depth_blocks + 1
                assert child.block_id not in tree_blocks
                assert child.block_id not in free_set
                page = self._pages[child.block_id]
                assert page.cached_node is child
                assert page.token_ids == key
                assert page.num_tokens == self.block_size
                tree_blocks.add(child.block_id)
                stack.append(child)

        allocated = 0
        for bid, page in enumerate(self._pages):
            assert page.ref_count == expected_refs[bid], f"ref_count mismatch on block {bid}"
            assert 0 <= page.num_tokens <= self.block_size
            if bid in free_set:
                assert page.ref_count == 0
                assert page.num_tokens == 0
                assert page.cached_node is None
            else:
                allocated += 1
                assert page.ref_count > 0 or bid in tree_blocks

        assert allocated + len(free_set) == self.capacity_blocks
        return allocated


@dataclass(frozen=True)
class PagedServingResult:
    """Analytical disaggregated P/D metrics backed by ``PagedBlockTable``."""

    layout_label: str
    mode: KVPageMode
    block_size: int
    pool_mb_per_worker: float
    capacity_blocks_per_worker: int
    high_watermark: float
    low_watermark: float
    eviction_policy: EvictionHookPolicy
    hw_key: str
    interconnect_bw_gbs: float
    num_requests: int
    num_prefill_workers: int
    num_decode_workers: int
    prefix_hit_rate: float
    peak_block_utilization: float
    mean_block_utilization: float
    frag_waste_pct: float
    kv_xfer_overhead_pct: float
    total_evictions: int
    eviction_hook_calls: int
    evicted_sink_blocks: int
    mean_kv_transfer_ms: float
    p99_kv_transfer_ms: float
    mean_allocated_kv_mb: float
    ttft_p50_ms: float
    ttft_p99_ms: float
    tpot_p99_ms: float
    throughput_tok_s: float
    simulation_tag: str = "analytical_simulation_not_hardware_measurement"


def _compute_capacity_blocks(
    layout: KVPageLayout,
    pool_mb_per_worker: float | None,
    capacity_blocks: int | None,
) -> int:
    if capacity_blocks is not None:
        if capacity_blocks <= 0:
            raise ValueError("capacity_blocks must be positive")
        return capacity_blocks
    if pool_mb_per_worker is None or pool_mb_per_worker <= 0:
        raise ValueError("Provide either positive pool_mb_per_worker or capacity_blocks")
    pool_bytes = pool_mb_per_worker * 1e6
    return max(1, int(pool_bytes // layout.bytes_per_block))


def simulate_paged_disagg_serving(
    requests: Sequence[Request],
    layout: KVPageLayout,
    *,
    pool_mb_per_worker: float | None = 2000.0,
    capacity_blocks: int | None = None,
    num_prefill_workers: int = 2,
    num_decode_workers: int = 2,
    high_watermark: float = 0.85,
    low_watermark: float = 0.65,
    eviction_policy: EvictionHookPolicy = "lru",
    num_sink_blocks: int = 4,
    recent_window_blocks: int = 4,
    hw_key: str = "gb200_nvl72_gpu",
    interconnect_bw_gbs: float | None = None,
    base_xfer_latency_ms: float = 0.15,
    prefill_tokens_per_ms: float = 32.0,
    decode_step_ms: float = 12.0,
    decode_batch_slope_ms: float = 0.6,
    decode_max_batch: int = 64,
    request_attention_weights: dict[int, float] | None = None,
) -> PagedServingResult:
    """Run an analytical disaggregated P/D simulation over ``PagedBlockTable`` workers.

    KV transfer latency is derived directly from allocated physical page bytes:
    ``base_xfer_latency_ms + (allocated_bytes / 1e9) / interconnect_bw_gbs * 1000.0``.
    """
    if num_prefill_workers <= 0 or num_decode_workers <= 0:
        raise ValueError("worker counts must be positive")
    if hw_key not in HARDWARE_PRESETS:
        raise KeyError(f"Unknown hardware preset {hw_key!r}; available: {sorted(HARDWARE_PRESETS)}")
    hw_spec = HARDWARE_PRESETS[hw_key]
    bw_gbs = hw_spec.interconnect_gbs if interconnect_bw_gbs is None else interconnect_bw_gbs
    if bw_gbs <= 0:
        raise ValueError(f"interconnect_bw_gbs must be positive, got {bw_gbs}")
    if base_xfer_latency_ms < 0:
        raise ValueError("base_xfer_latency_ms must be non-negative")

    cap_blocks = _compute_capacity_blocks(layout, pool_mb_per_worker, capacity_blocks)
    effective_pool_mb = (cap_blocks * layout.bytes_per_block) / 1e6

    if not requests:
        return PagedServingResult(
            layout_label=layout.label,
            mode=layout.mode,
            block_size=layout.block_size,
            pool_mb_per_worker=effective_pool_mb,
            capacity_blocks_per_worker=cap_blocks,
            high_watermark=high_watermark,
            low_watermark=low_watermark,
            eviction_policy=eviction_policy,
            hw_key=hw_key,
            interconnect_bw_gbs=bw_gbs,
            num_requests=0,
            num_prefill_workers=num_prefill_workers,
            num_decode_workers=num_decode_workers,
            prefix_hit_rate=0.0,
            peak_block_utilization=0.0,
            mean_block_utilization=0.0,
            frag_waste_pct=0.0,
            kv_xfer_overhead_pct=0.0,
            total_evictions=0,
            eviction_hook_calls=0,
            evicted_sink_blocks=0,
            mean_kv_transfer_ms=0.0,
            p99_kv_transfer_ms=0.0,
            mean_allocated_kv_mb=0.0,
            ttft_p50_ms=0.0,
            ttft_p99_ms=0.0,
            tpot_p99_ms=0.0,
            throughput_tok_s=0.0,
        )

    ordered = sorted(requests, key=lambda r: (r.arrival_ms, r.req_id))
    prefill_tables = [
        PagedBlockTable(
            layout=layout,
            capacity_blocks=cap_blocks,
            high_watermark=high_watermark,
            low_watermark=low_watermark,
            eviction_policy=eviction_policy,
            num_sink_blocks=num_sink_blocks,
            recent_window_blocks=recent_window_blocks,
        )
        for _ in range(num_prefill_workers)
    ]
    prefill_free_at = [0.0 for _ in range(num_prefill_workers)]
    # Per-worker min-heaps of (release_time_ms, req_id) so queued requests wait for p_start.
    pin_releases: list[list[tuple[float, int]]] = [[] for _ in range(num_prefill_workers)]

    decode_rdma_free_at = [0.0 for _ in range(num_decode_workers)]
    decode_load_est = [0.0 for _ in range(num_decode_workers)]
    decode_buckets: list[list[dict[str, float | int]]] = [[] for _ in range(num_decode_workers)]

    ttfts: list[float] = []
    kv_xfers: list[float] = []
    allocated_bytes_total = 0
    active_bytes_total = 0
    first_arrival = ordered[0].arrival_ms
    makespan_ms = 0.0

    for req in ordered:
        arr = req.arrival_ms
        for wid in range(num_prefill_workers):
            heap = pin_releases[wid]
            while heap and heap[0][0] <= arr:
                _, rid = heapq.heappop(heap)
                prefill_tables[wid].release_sequence(rid)

        tokens = (
            req.token_ids
            if req.token_ids is not None
            else tuple(_gen_tokens(_stable_seed("req", req.req_id), req.prompt_tokens, vocab_offset=100))
        )

        # KV-aware routing: peek block-aligned prefix matches across prefill workers.
        best_p = 0
        best_key: tuple[float, float, int] | None = None
        for pid in range(num_prefill_workers):
            pm = prefill_tables[pid].match_prefix(tokens, update_stats=False, touch=False)
            uncached = max(1, req.prompt_tokens - pm.matched_tokens)
            est_start = max(arr, prefill_free_at[pid])
            est_finish = est_start + uncached / prefill_tokens_per_ms
            key = (est_finish, prefill_free_at[pid], pid)
            if best_key is None or key < best_key:
                best_key = key
                best_p = pid

        p_start = max(arr, prefill_free_at[best_p])
        worker_heap = pin_releases[best_p]
        while worker_heap and worker_heap[0][0] <= p_start:
            _, rid = heapq.heappop(worker_heap)
            prefill_tables[best_p].release_sequence(rid)

        # Admission backpressure: if transferring pinned blocks crowd out this request,
        # wait until those transfers release on best_p (never peeking other workers ahead of arr).
        req_blocks = math.ceil(len(tokens) / layout.block_size)
        while worker_heap and prefill_tables[best_p].pinned_blocks + req_blocks > cap_blocks:
            rel_ms, rid = heapq.heappop(worker_heap)
            prefill_tables[best_p].release_sequence(rid)
            if rel_ms > p_start:
                p_start = rel_ms

        attn_scores: list[float] | None = None
        if request_attention_weights is not None and req.req_id in request_attention_weights:
            per_tok_w = request_attention_weights[req.req_id] / max(1, len(tokens))
            attn_scores = [per_tok_w] * len(tokens)

        alloc = prefill_tables[best_p].allocate_sequence(
            req.req_id,
            tokens,
            attention_scores=attn_scores,
            update_stats=True,
        )
        uncached = max(1, req.prompt_tokens - alloc.matched_tokens)
        p_done = p_start + uncached / prefill_tokens_per_ms
        prefill_free_at[best_p] = p_done

        best_d = min(range(num_decode_workers), key=lambda d: (decode_load_est[d], decode_rdma_free_at[d], d))
        xfer_dur_ms = base_xfer_latency_ms + ((alloc.allocated_bytes / 1e9) / bw_gbs) * 1000.0
        xfer_start = max(p_done, decode_rdma_free_at[best_d])
        xfer_done = xfer_start + xfer_dur_ms
        decode_rdma_free_at[best_d] = xfer_done

        heapq.heappush(worker_heap, (xfer_done, req.req_id))

        allocated_bytes_total += alloc.allocated_bytes
        active_bytes_total += alloc.active_bytes
        kv_xfers.append(xfer_done - p_done)
        ttfts.append(xfer_done - arr)
        if xfer_done > makespan_ms:
            makespan_ms = xfer_done

        rem_out = req.output_tokens - 1
        if rem_out > 0:
            decode_load_est[best_d] += rem_out * decode_step_ms
            decode_buckets[best_d].append(
                {
                    "req_id": req.req_id,
                    "ready_ms": xfer_done,
                    "last_ms": xfer_done,
                    "rem_out": rem_out,
                }
            )

    for wid in range(num_prefill_workers):
        heap = pin_releases[wid]
        while heap:
            _, rid = heapq.heappop(heap)
            prefill_tables[wid].release_sequence(rid)

    tpots: list[float] = []
    for bucket in decode_buckets:
        if not bucket:
            continue
        bucket.sort(key=lambda s: (float(s["ready_ms"]), int(s["req_id"])))
        arrivals = deque(bucket)
        decode_wait: deque[dict[str, float | int]] = deque()
        active_decode: list[dict[str, float | int]] = []
        t = float(arrivals[0]["ready_ms"])

        while arrivals or decode_wait or active_decode:
            while arrivals and float(arrivals[0]["ready_ms"]) <= t:
                decode_wait.append(arrivals.popleft())
            while decode_wait and len(active_decode) < decode_max_batch:
                active_decode.append(decode_wait.popleft())
            if not active_decode:
                t = float(arrivals[0]["ready_ms"])
                continue
            step_dur = decode_step_ms + decode_batch_slope_ms * len(active_decode)
            t += step_dur
            next_active: list[dict[str, float | int]] = []
            for item in active_decode:
                tpots.append(t - float(item["last_ms"]))
                item["last_ms"] = t
                rem = int(item["rem_out"]) - 1
                item["rem_out"] = rem
                if rem > 0:
                    next_active.append(item)
            active_decode = next_active

        if t > makespan_ms:
            makespan_ms = t

    total_query_tok = sum(t.total_query_tokens for t in prefill_tables)
    total_matched_tok = sum(t.total_matched_tokens for t in prefill_tables)
    hit_rate = (total_matched_tok / total_query_tok) if total_query_tok > 0 else 0.0

    table_stats = [t.stats() for t in prefill_tables]
    peak_util = max(s.peak_utilization for s in table_stats)
    mean_util = float(np.mean([s.mean_utilization for s in table_stats]))
    total_reserved = sum(t._cum_reserved_slots for t in prefill_tables)
    total_wasted = sum(t._cum_wasted_slots for t in prefill_tables)
    frag_waste_pct = (total_wasted / total_reserved * 100.0) if total_reserved > 0 else 0.0
    xfer_overhead_pct = (
        (allocated_bytes_total - active_bytes_total) / active_bytes_total * 100.0
        if active_bytes_total > 0
        else 0.0
    )

    total_output_tokens = sum(r.output_tokens for r in ordered)
    total_time_ms = max(0.0, makespan_ms - first_arrival)
    throughput = (total_output_tokens / (total_time_ms / 1000.0)) if total_time_ms > 0 else 0.0

    return PagedServingResult(
        layout_label=layout.label,
        mode=layout.mode,
        block_size=layout.block_size,
        pool_mb_per_worker=effective_pool_mb,
        capacity_blocks_per_worker=cap_blocks,
        high_watermark=high_watermark,
        low_watermark=low_watermark,
        eviction_policy=eviction_policy,
        hw_key=hw_key,
        interconnect_bw_gbs=bw_gbs,
        num_requests=len(ordered),
        num_prefill_workers=num_prefill_workers,
        num_decode_workers=num_decode_workers,
        prefix_hit_rate=hit_rate,
        peak_block_utilization=peak_util,
        mean_block_utilization=mean_util,
        frag_waste_pct=frag_waste_pct,
        kv_xfer_overhead_pct=xfer_overhead_pct,
        total_evictions=sum(s.total_evictions for s in table_stats),
        eviction_hook_calls=sum(s.eviction_hook_calls for s in table_stats),
        evicted_sink_blocks=sum(s.evicted_sink_blocks for s in table_stats),
        mean_kv_transfer_ms=float(np.mean(kv_xfers)),
        p99_kv_transfer_ms=_percentile(kv_xfers, 99),
        mean_allocated_kv_mb=(allocated_bytes_total / len(ordered)) / 1e6,
        ttft_p50_ms=_percentile(ttfts, 50),
        ttft_p99_ms=_percentile(ttfts, 99),
        tpot_p99_ms=_percentile(tpots, 99),
        throughput_tok_s=throughput,
    )


def _generate_mixed_skew_workload(seed: int = 0) -> tuple[list[Request], dict[int, float]]:
    """Build a multi-cycle workload with hot shared prompts interrupted by cold bursts."""
    hot_prompts = [
        tuple(_gen_tokens(_stable_seed("hot", sid, seed), 320, vocab_offset=2_000_000 + sid * 10_000))
        for sid in range(2)
    ]
    requests: list[Request] = []
    weights: dict[int, float] = {}
    t_ms = 0.0
    rid = 0
    for _cycle in range(8):
        # Hot shared-prefix turns (2 turns per hot session).
        for _turn in range(2):
            for sid in range(2):
                suf = tuple(_gen_tokens(_stable_seed("hot_suf", rid, seed), 32, vocab_offset=500))
                prompt = hot_prompts[sid] + suf
                requests.append(
                    Request(
                        req_id=rid,
                        arrival_ms=t_ms,
                        prompt_tokens=len(prompt),
                        output_tokens=32,
                        shared_prefix_id=sid,
                        token_ids=prompt,
                    )
                )
                weights[rid] = 40.0
                t_ms += 25.0
                rid += 1
        # Cold burst: 10 unique requests that push the pool past high watermark.
        for j in range(10):
            plen = 192 + (j % 3) * 32
            prompt = tuple(_gen_tokens(_stable_seed("cold", rid, seed), plen, vocab_offset=5_000_000))
            requests.append(
                Request(
                    req_id=rid,
                    arrival_ms=t_ms,
                    prompt_tokens=len(prompt),
                    output_tokens=32,
                    shared_prefix_id=None,
                    token_ids=prompt,
                )
            )
            weights[rid] = 1.0
            t_ms += 25.0
            rid += 1
    return requests, weights


def run_benchmark() -> str:
    """Run analytical paged KV benchmarks and return clean markdown tables."""
    torch.set_num_threads(1)

    # Non-block-aligned base/growth exposes both internal fragmentation and alignment loss.
    workload = generate_agent_workload(
        num_requests=64,
        num_sessions=8,
        arrival_rate_rps=16.0,
        base_prompt_tokens=1510,
        turn_growth_tokens=173,
        output_tokens=64,
        seed=0,
    )

    model_key = "deepseek_v4_1_flash_763b_a16b"
    hw_key = "gb200_nvl72_gpu"
    bw_gbs = HARDWARE_PRESETS[hw_key].interconnect_gbs

    configs: list[tuple[KVPageMode, int, float, float, float, EvictionHookPolicy]] = [
        ("gqa", 16, 2000.0, 0.85, 0.65, "lru"),
        ("gqa", 64, 2000.0, 0.85, 0.65, "lru"),
        ("mla", 16, 2000.0, 0.85, 0.65, "lru"),
        ("mla", 64, 2000.0, 0.85, 0.65, "lru"),
        # Tight high-watermark pressure where MLA also experiences page eviction.
        ("mla", 16, 250.0, 0.80, 0.55, "lru"),
        ("mla", 64, 250.0, 0.80, 0.55, "lru"),
    ]

    rows: list[PagedServingResult] = []
    for mode, block_size, pool_mb, hwm, lwm, policy in configs:
        layout = KVPageLayout.from_model_preset(
            model_key=model_key,
            block_size=block_size,
            precision="bf16",
            mode=mode,
        )
        res = simulate_paged_disagg_serving(
            requests=workload,
            layout=layout,
            pool_mb_per_worker=pool_mb,
            num_prefill_workers=2,
            num_decode_workers=2,
            high_watermark=hwm,
            low_watermark=lwm,
            eviction_policy=policy,
            hw_key=hw_key,
            base_xfer_latency_ms=0.15,
        )
        rows.append(res)

    skew_reqs, skew_weights = _generate_mixed_skew_workload(seed=0)
    policy_rows: list[PagedServingResult] = []
    for policy in ("lru", "sink_recent", "sink_h2o"):
        layout = KVPageLayout.from_model_preset(
            model_key=model_key,
            block_size=64,
            precision="bf16",
            mode="mla",
        )
        res = simulate_paged_disagg_serving(
            requests=skew_reqs,
            layout=layout,
            capacity_blocks=36,
            num_prefill_workers=1,
            num_decode_workers=2,
            high_watermark=0.80,
            low_watermark=0.55,
            eviction_policy=policy,
            num_sink_blocks=1,
            recent_window_blocks=2,
            hw_key=hw_key,
            base_xfer_latency_ms=0.15,
            request_attention_weights=skew_weights,
        )
        policy_rows.append(res)

    gqa16 = KVPageLayout.from_model_preset(model_key, block_size=16, precision="bf16", mode="gqa")
    mla16 = KVPageLayout.from_model_preset(model_key, block_size=16, precision="bf16", mode="mla")

    lines = [
        "### Paged Block-Table Disaggregated P/D Simulation (analytical simulation, not hardware measurement)",
        "",
        f"Model preset: `{model_key}` (`bf16`, GQA-8 `{gqa16.bytes_per_token:,} B/tok` vs. MLA-8.0x `{mla16.bytes_per_token:,} B/tok`). "
        f"Interconnect: `{hw_key}` (`{bw_gbs:.0f} GB/s` uni NVLink + `0.15 ms` base latency). "
        "Workload: 64 multi-turn agent requests, 8 sessions, 16 rps, `base=1510`, `turn_growth=173` (non-multiple of 16/64).",
        "",
        "| Layout | Block | Pool (MB/P) | Cap (blks) | HWM/LWM | Block Util (Peak/Mean) | Frag Waste % | Evictions | Prefix Hit % | Alloc KV (MB) | KV Xfer Mean (ms) | TTFT p50 (ms) |",
        "|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| `{r.mode.upper()}` | {r.block_size} | {r.pool_mb_per_worker:.0f} | {r.capacity_blocks_per_worker} | "
            f"{r.high_watermark:.2f}/{r.low_watermark:.2f} | "
            f"{r.peak_block_utilization * 100:.1f}% / {r.mean_block_utilization * 100:.1f}% | "
            f"{r.frag_waste_pct:.2f}% | {r.total_evictions} | {r.prefix_hit_rate * 100:.1f}% | "
            f"{r.mean_allocated_kv_mb:.1f} | {r.mean_kv_transfer_ms:.3f} | {r.ttft_p50_ms:.2f} |"
        )

    lines.extend(
        [
            "",
            "#### High-Watermark Eviction Policy Comparison (`MLA`, `block_size=64`, `cap=36 blks/worker`, `HWM/LWM=0.80/0.55`, hot prompts + 10-req cold bursts)",
            "",
            "| Eviction Policy | Block Util (Peak/Mean) | Frag Waste % | Evictions (Sink) | Hook Calls | Prefix Hit % | KV Xfer Mean (ms) | TTFT p50 (ms) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in policy_rows:
        lines.append(
            f"| `{r.eviction_policy}` | "
            f"{r.peak_block_utilization * 100:.1f}% / {r.mean_block_utilization * 100:.1f}% | "
            f"{r.frag_waste_pct:.2f}% | {r.total_evictions} ({r.evicted_sink_blocks}) | {r.eviction_hook_calls} | "
            f"{r.prefix_hit_rate * 100:.1f}% | {r.mean_kv_transfer_ms:.3f} | {r.ttft_p50_ms:.2f} |"
        )

    return "\n".join(lines)


if __name__ == "__main__":
    print(run_benchmark())
