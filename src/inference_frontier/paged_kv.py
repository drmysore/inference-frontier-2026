"""Paged KV block-table integrating RadixPrefixCache, MLA/FP8 KV sizing, and eviction.

Bridges ``pd_scheduler.py``, ``mla_kv.py``, and ``kv_eviction.py`` so physical page
allocation, internal fragmentation, high-watermark eviction pressure, and compressed
RDMA KV transfer latency interact in a single disaggregated serving simulation.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
import math
from typing import Literal

import numpy as np

from inference_frontier.pd_scheduler import RadixPrefixCache, Request, _build_request_tokens

KVFormatName = Literal["gqa_fp16", "gqa_fp8", "mla_fp16", "mla_fp8"]


@dataclass(frozen=True)
class PagedServingResult:
    """Metrics from paged block-table disaggregated serving simulation."""

    kv_format: KVFormatName
    page_size: int
    max_pages: int
    bytes_per_token: int
    num_requests: int
    prefix_hit_rate: float
    mean_block_utilization: float
    mean_internal_fragmentation: float
    total_evictions: int
    high_watermark_evictions: int
    mean_kv_transfer_ms: float
    p99_kv_transfer_ms: float
    ttft_p50_ms: float
    ttft_p99_ms: float


class PagedBlockTable:
    """Fixed-size physical KV page allocator with high-watermark eviction.

    Tracks physical pages allocated to prefix-keyed blocks, computes exact
    internal fragmentation on partial tail pages, and evicts cold pages
    (preserving pinned sink pages) when occupancy exceeds ``high_watermark``.
    """

    def __init__(
        self,
        *,
        max_pages: int = 256,
        page_size: int = 64,
        bytes_per_token: int = 8192,
        high_watermark: float = 0.85,
        sink_pages_per_seq: int = 1,
    ) -> None:
        if max_pages <= 0 or page_size <= 0 or bytes_per_token <= 0:
            raise ValueError("max_pages, page_size, and bytes_per_token must be positive")
        if not (0.0 < high_watermark <= 1.0):
            raise ValueError("high_watermark must be in (0, 1]")
        self.max_pages = max_pages
        self.page_size = page_size
        self.bytes_per_token = bytes_per_token
        self.high_watermark = high_watermark
        self.sink_pages_per_seq = sink_pages_per_seq

        # key -> (num_tokens_in_page, importance_score, is_sink)
        self._pages: OrderedDict[tuple[int, int], tuple[int, float, bool]] = OrderedDict()
        self.total_evictions = 0
        self.high_watermark_evictions = 0

    @property
    def used_pages(self) -> int:
        return len(self._pages)

    @property
    def utilization(self) -> float:
        return self.used_pages / float(self.max_pages)

    @property
    def internal_fragmentation(self) -> float:
        if not self._pages:
            return 0.0
        capacity = len(self._pages) * self.page_size
        filled = sum(entry[0] for entry in self._pages.values())
        return max(0.0, 1.0 - filled / float(capacity))

    @property
    def bytes_per_page(self) -> int:
        return self.page_size * self.bytes_per_token

    def _evict_one(self, *, watermark_triggered: bool) -> bool:
        if not self._pages:
            return False
        # Prefer evicting non-sink lowest-importance / LRU page (H2O-inspired).
        victim_key = None
        victim_score = float("inf")
        for key, (_toks, score, is_sink) in self._pages.items():
            eff = score + (1e6 if is_sink else 0.0)
            if eff < victim_score:
                victim_score = eff
                victim_key = key
        if victim_key is None:
            return False
        del self._pages[victim_key]
        self.total_evictions += 1
        if watermark_triggered:
            self.high_watermark_evictions += 1
        return True

    def allocate_sequence(self, seq_id: int, token_ids: Sequence[int]) -> int:
        """Allocate physical pages for ``token_ids`` and return allocated page count."""
        n_toks = len(token_ids)
        num_pages = max(1, math.ceil(n_toks / self.page_size))
        hwm_pages = max(1, int(math.floor(self.max_pages * self.high_watermark)))

        for p_idx in range(num_pages):
            start = p_idx * self.page_size
            end = min(n_toks, start + self.page_size)
            filled = end - start
            # Deduplicate identical prefix page content by hashing the token slice.
            page_key = (hash(tuple(token_ids[start:end])), p_idx)
            is_sink = p_idx < self.sink_pages_per_seq
            if page_key in self._pages:
                old_toks, old_score, old_sink = self._pages[page_key]
                self._pages.move_to_end(page_key)
                self._pages[page_key] = (max(old_toks, filled), old_score + 1.0, old_sink or is_sink)
                continue

            while len(self._pages) >= hwm_pages and len(self._pages) > 0:
                if not self._evict_one(watermark_triggered=True):
                    break
            while len(self._pages) >= self.max_pages:
                if not self._evict_one(watermark_triggered=False):
                    break
            self._pages[page_key] = (filled, 1.0 + (0.25 if p_idx == num_pages - 1 else 0.0), is_sink)

        return num_pages


def bytes_per_token_for_format(
    kv_format: KVFormatName,
    *,
    n_layers: int = 32,
    n_kv_heads_gqa: int = 2,
    kv_lora_rank: int = 32,
    qk_nope_head_dim: int = 16,
    qk_rope_head_dim: int = 8,
    v_head_dim: int = 16,
) -> int:
    """Total KV cache bytes per token across all layers for a given KV format."""
    qk_dim = qk_nope_head_dim + qk_rope_head_dim
    gqa_elems = n_kv_heads_gqa * (qk_dim + v_head_dim)
    mla_elems = kv_lora_rank + qk_rope_head_dim
    table = {
        "gqa_fp16": gqa_elems * 2 * n_layers,
        "gqa_fp8": gqa_elems * 1 * n_layers,
        "mla_fp16": mla_elems * 2 * n_layers,
        "mla_fp8": mla_elems * 1 * n_layers,
    }
    if kv_format not in table:
        raise ValueError(f"Unsupported kv_format {kv_format!r}")
    return table[kv_format]


def simulate_paged_disagg_serving(
    requests: Sequence[Request],
    *,
    kv_format: KVFormatName = "mla_fp16",
    page_size: int = 64,
    hbm_budget_mb: float = 256.0,
    num_prefill_workers: int = 2,
    prefill_tokens_per_ms: float = 32.0,
    rdma_bw_gbps: float = 50.0,
    rdma_base_latency_ms: float = 0.15,
    high_watermark: float = 0.85,
    shared_prefix_ratio: float = 0.75,
) -> PagedServingResult:
    """Simulate disaggregated P/D serving with physical paged KV tables and MLA/FP8 transfer sizing."""
    bpt = bytes_per_token_for_format(kv_format)
    bytes_per_page = page_size * bpt
    max_pages = max(8, int((hbm_budget_mb * 1_000_000.0) // bytes_per_page))
    max_cache_tokens = max_pages * page_size

    caches = [RadixPrefixCache(max_tokens=max_cache_tokens) for _ in range(num_prefill_workers)]
    tables = [
        PagedBlockTable(
            max_pages=max_pages,
            page_size=page_size,
            bytes_per_token=bpt,
            high_watermark=high_watermark,
        )
        for _ in range(num_prefill_workers)
    ]
    prefill_free_at = [0.0 for _ in range(num_prefill_workers)]

    ordered = sorted(requests, key=lambda r: (r.arrival_ms, r.req_id))
    if not ordered:
        return PagedServingResult(
            kv_format=kv_format,
            page_size=page_size,
            max_pages=max_pages,
            bytes_per_token=bpt,
            num_requests=0,
            prefix_hit_rate=0.0,
            mean_block_utilization=0.0,
            mean_internal_fragmentation=0.0,
            total_evictions=0,
            high_watermark_evictions=0,
            mean_kv_transfer_ms=0.0,
            p99_kv_transfer_ms=0.0,
            ttft_p50_ms=0.0,
            ttft_p99_ms=0.0,
        )

    ttfts: list[float] = []
    xfers: list[float] = []
    utils: list[float] = []
    frags: list[float] = []

    for req in ordered:
        toks = _build_request_tokens(req, shared_prefix_ratio=shared_prefix_ratio)
        # KV-aware routing across prefill workers
        best_p = 0
        best_key: tuple[float, int] | None = None
        for pid in range(num_prefill_workers):
            matched = caches[pid].match(toks, update_stats=False, touch=False)
            uncached = max(1, req.prompt_tokens - matched)
            est_done = max(req.arrival_ms, prefill_free_at[pid]) + uncached / prefill_tokens_per_ms
            if best_key is None or (est_done, pid) < best_key:
                best_key = (est_done, pid)
                best_p = pid

        matched = caches[best_p].match(toks, update_stats=True, touch=True)
        caches[best_p].insert(toks)
        alloc_pages = tables[best_p].allocate_sequence(req.req_id, toks)

        uncached = max(1, req.prompt_tokens - matched)
        p_done = max(req.arrival_ms, prefill_free_at[best_p]) + uncached / prefill_tokens_per_ms
        prefill_free_at[best_p] = p_done

        # Compute RDMA KV transfer directly from allocated compressed page bytes.
        xfer_mb = (alloc_pages * bytes_per_page) / 1_000_000.0
        xfer_ms = rdma_base_latency_ms + xfer_mb / rdma_bw_gbps
        xfers.append(xfer_ms)
        ttfts.append((p_done + xfer_ms) - req.arrival_ms)
        utils.append(tables[best_p].utilization)
        frags.append(tables[best_p].internal_fragmentation)

    total_q = sum(c.total_query_tokens for c in caches)
    total_m = sum(c.total_matched_tokens for c in caches)
    hit_rate = (total_m / total_q) if total_q > 0 else 0.0

    return PagedServingResult(
        kv_format=kv_format,
        page_size=page_size,
        max_pages=max_pages,
        bytes_per_token=bpt,
        num_requests=len(ordered),
        prefix_hit_rate=hit_rate,
        mean_block_utilization=float(np.mean(utils)),
        mean_internal_fragmentation=float(np.mean(frags)),
        total_evictions=sum(t.total_evictions for t in tables),
        high_watermark_evictions=sum(t.high_watermark_evictions for t in tables),
        mean_kv_transfer_ms=float(np.mean(xfers)),
        p99_kv_transfer_ms=float(np.percentile(xfers, 99)),
        ttft_p50_ms=float(np.percentile(ttfts, 50)),
        ttft_p99_ms=float(np.percentile(ttfts, 99)),
    )
