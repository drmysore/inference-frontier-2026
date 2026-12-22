"""Verification tests for hierarchical MoE tiering and disaggregated P/D serving."""

from __future__ import annotations

import pytest

from inference_frontier.moe_tiering import (
    TierConfig,
    generate_uniform_moe_trace,
    generate_zipf_moe_trace,
    simulate_moe_tiering,
)
from inference_frontier.pd_scheduler import (
    RadixPrefixCache,
    Request,
    generate_agent_workload,
    simulate_serving,
)


# ---------------------------------------------------------------------------
# MoE Tiering tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("policy", ["lru", "lfu", "frequency_prefetch"])
def test_moe_capacity_invariants_and_hit_rate_sum(policy: str) -> None:
    cfg = TierConfig(
        num_experts=128,
        active_k=6,
        expert_size_mb=48.0,
        gpu_slots=16,
        ram_slots=40,
    )
    trace = generate_zipf_moe_trace(num_tokens=200, num_experts=128, active_k=6, alpha=1.2, seed=42)
    res = simulate_moe_tiering(trace, cfg, policy=policy)

    assert res.policy == policy
    assert res.num_tokens == 200
    assert res.total_lookups == 200 * 6
    assert res.gpu_hits + res.ram_hits + res.nvme_misses == res.total_lookups
    assert res.gpu_hit_rate + res.ram_hit_rate + res.nvme_miss_rate == pytest.approx(1.0, abs=1e-12)
    assert res.fast_tier_hit_rate == pytest.approx(res.gpu_hit_rate + res.ram_hit_rate, abs=1e-12)
    assert res.max_gpu_occupancy <= cfg.gpu_slots
    assert res.max_ram_occupancy <= cfg.ram_slots
    assert res.pcie_bytes >= res.nvme_bytes
    assert res.mean_step_latency_ms > 0.0
    assert res.p95_step_latency_ms >= res.mean_step_latency_ms or res.num_tokens == 1
    assert res.tokens_per_sec > 0.0


def test_moe_edge_capacities_and_empty_trace() -> None:
    cfg = TierConfig(num_experts=16, active_k=2, gpu_slots=0, ram_slots=4)
    trace = generate_zipf_moe_trace(num_tokens=20, num_experts=16, active_k=2, alpha=1.0, seed=1)
    for policy in ("lru", "lfu", "frequency_prefetch"):
        res = simulate_moe_tiering(trace, cfg, policy=policy)
        assert res.gpu_hits == 0
        assert res.max_gpu_occupancy == 0
        assert res.max_ram_occupancy <= 4
        assert res.gpu_hit_rate + res.ram_hit_rate + res.nvme_miss_rate == pytest.approx(1.0, abs=1e-12)

    empty = simulate_moe_tiering([], cfg, policy="lru")
    assert empty.num_tokens == 0
    assert empty.total_lookups == 0
    assert empty.tokens_per_sec == 0.0


def test_moe_zipf_beats_uniform_significantly() -> None:
    cfg = TierConfig()
    zipf_trace = generate_zipf_moe_trace(num_tokens=400, num_experts=384, active_k=6, alpha=1.25, seed=0)
    unif_trace = generate_uniform_moe_trace(num_tokens=400, num_experts=384, active_k=6, seed=0)

    zipf_res = simulate_moe_tiering(zipf_trace, cfg, policy="lru")
    unif_res = simulate_moe_tiering(unif_trace, cfg, policy="lru")

    assert zipf_res.fast_tier_hit_rate > unif_res.fast_tier_hit_rate + 0.30
    assert zipf_res.gpu_hit_rate > unif_res.gpu_hit_rate + 0.35
    assert zipf_res.tokens_per_sec > unif_res.tokens_per_sec * 2.0
    assert zipf_res.nvme_bytes < unif_res.nvme_bytes * 0.4


def test_moe_lfu_and_prefetch_beat_lru_on_zipf() -> None:
    cfg = TierConfig()
    trace = generate_zipf_moe_trace(num_tokens=400, num_experts=384, active_k=6, alpha=1.25, seed=0)

    lru_res = simulate_moe_tiering(trace, cfg, policy="lru")
    lfu_res = simulate_moe_tiering(trace, cfg, policy="lfu")
    pf_res = simulate_moe_tiering(trace, cfg, policy="frequency_prefetch")

    # LFU eliminates cold-tail cache pollution on stationary skewed workloads.
    assert lfu_res.gpu_hit_rate > lru_res.gpu_hit_rate + 0.05
    assert lfu_res.fast_tier_hit_rate >= lru_res.fast_tier_hit_rate
    assert lfu_res.tokens_per_sec > lru_res.tokens_per_sec * 1.05
    assert lfu_res.pcie_bytes < lru_res.pcie_bytes
    assert lfu_res.nvme_bytes <= lru_res.nvme_bytes

    # Dual-horizon EWMA + rising-expert prefetcher improves GPU hit rate and throughput over LRU.
    assert pf_res.gpu_hit_rate > lru_res.gpu_hit_rate + 0.05
    assert pf_res.tokens_per_sec >= lru_res.tokens_per_sec
    assert pf_res.prefetch_issued > 0
    assert pf_res.prefetch_hits > 0
    assert pf_res.prefetch_hits <= pf_res.prefetch_issued
    assert pf_res.prefetch_wasted <= pf_res.prefetch_issued


def test_moe_prefetch_adapts_to_topic_shift() -> None:
    cfg = TierConfig()
    shifted_trace = generate_zipf_moe_trace(
        num_tokens=400,
        num_experts=384,
        active_k=6,
        alpha=1.25,
        seed=0,
        topic_shift_at=200,
    )

    lru_res = simulate_moe_tiering(shifted_trace, cfg, policy="lru")
    lfu_res = simulate_moe_tiering(shifted_trace, cfg, policy="lfu")
    pf_res = simulate_moe_tiering(shifted_trace, cfg, policy="frequency_prefetch")

    assert pf_res.gpu_hit_rate > lru_res.gpu_hit_rate + 0.03
    assert pf_res.gpu_hit_rate > lfu_res.gpu_hit_rate + 0.03
    assert pf_res.fast_tier_hit_rate >= lfu_res.fast_tier_hit_rate
    assert pf_res.prefetch_issued > 0


def test_moe_validation_and_determinism() -> None:
    t1 = generate_zipf_moe_trace(num_tokens=32, num_experts=64, active_k=4, seed=7)
    t2 = generate_zipf_moe_trace(num_tokens=32, num_experts=64, active_k=4, seed=7)
    assert t1 == t2

    with pytest.raises(ValueError, match="Unsupported policy"):
        simulate_moe_tiering(t1, TierConfig(num_experts=64, active_k=4), policy="fifo")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="out of range"):
        simulate_moe_tiering([[0, 999]], TierConfig(num_experts=16, active_k=2), policy="lru")

    with pytest.raises(ValueError, match="active_k"):
        TierConfig(num_experts=4, active_k=5)


# ---------------------------------------------------------------------------
# RadixPrefixCache tests
# ---------------------------------------------------------------------------


def test_radix_exact_match_and_edge_splitting() -> None:
    cache = RadixPrefixCache(max_tokens=100)
    assert cache.match([1, 2, 3]) == 0
    assert cache.match([]) == 0
    assert cache.cached_tokens == 0

    assert cache.insert([1, 2, 3, 4, 5, 6]) == 6
    assert cache.verify_invariants() == 6

    # Partial overlap triggers edge split at index 3: (1,2,3) -> {(4,5,6), (7,8)}.
    assert cache.insert([1, 2, 3, 7, 8]) == 2
    assert cache.verify_invariants() == 8

    # Prefix-of-existing-edge split: split (4,5,6) or (1,2,3).
    assert cache.insert([1, 2]) == 0
    assert cache.verify_invariants() == 8

    assert cache.match([1, 2, 3, 4, 5, 6]) == 6
    assert cache.match([1, 2, 3, 7, 8]) == 5
    assert cache.match([1, 2, 3, 9, 9]) == 3
    assert cache.match([1, 2, 3, 4, 9]) == 4
    assert cache.match([99, 100]) == 0

    # Hit rate checks (1 + 2 queries earlier of len 3 and 0, plus 5 queries above).
    expected_query_toks = 3 + 0 + 6 + 5 + 5 + 5 + 2
    expected_matched_toks = 0 + 0 + 6 + 5 + 3 + 4 + 0
    assert cache.total_query_tokens == expected_query_toks
    assert cache.total_matched_tokens == expected_matched_toks
    assert cache.prefix_hit_rate == pytest.approx(expected_matched_toks / expected_query_toks)


def test_radix_peek_is_side_effect_free() -> None:
    cache = RadixPrefixCache(max_tokens=10)
    cache.insert([1, 2, 3, 4, 5])  # oldest
    cache.insert([10, 11, 12, 13, 14])  # newest

    # Peeking oldest branch must NOT update stats or refresh its LRU timestamp.
    assert cache.match([1, 2, 3, 4, 5], update_stats=False, touch=False) == 5
    assert cache.total_queries == 0
    assert cache.prefix_hit_rate == 0.0

    # Inserting a new 5-token branch must evict [1..5], keeping [10..14].
    cache.insert([20, 21, 22, 23, 24])
    assert cache.verify_invariants() <= 10
    assert cache.match([1, 2, 3, 4, 5], update_stats=False, touch=False) == 0
    assert cache.match([10, 11, 12, 13, 14], update_stats=False, touch=False) == 5
    assert cache.match([20, 21, 22, 23, 24], update_stats=False, touch=False) == 5


def test_radix_lru_eviction_and_oversized_insert() -> None:
    cache = RadixPrefixCache(max_tokens=10)
    cache.insert([1, 2, 3, 4, 5, 6])
    cache.insert([1, 2, 3, 7, 8, 9])  # 3 + 3 + 3 = 9 tokens
    assert cache.verify_invariants() == 9

    # Touch [1,2,3,4,5,6] so leaf (7,8,9) becomes the LRU victim.
    assert cache.match([1, 2, 3, 4, 5, 6]) == 6

    # Adding 4 tokens pushes total to 13 > 10; evicting (7,8,9) drops it to 10.
    cache.insert([50, 51, 52, 53])
    assert cache.verify_invariants() == 10
    assert cache.evictions >= 1
    assert cache.match([1, 2, 3, 4, 5, 6], update_stats=False, touch=False) == 6
    assert cache.match([1, 2, 3, 7, 8, 9], update_stats=False, touch=False) == 3
    assert cache.match([50, 51, 52, 53], update_stats=False, touch=False) == 4

    # Oversized single insert never violates max_tokens.
    cache.insert(list(range(1000, 1050)))
    assert cache.verify_invariants() <= 10

    # Zero-capacity cache stores nothing.
    zero_cache = RadixPrefixCache(max_tokens=0)
    assert zero_cache.insert([1, 2, 3]) == 0
    assert zero_cache.cached_tokens == 0
    assert zero_cache.match([1, 2, 3]) == 0


# ---------------------------------------------------------------------------
# Disaggregated P/D serving tests
# ---------------------------------------------------------------------------


def test_disagg_kv_aware_beats_colocated_rr_on_agent_traffic() -> None:
    requests = generate_agent_workload(
        num_requests=64,
        num_sessions=8,
        arrival_rate_rps=16.0,
        base_prompt_tokens=1536,
        turn_growth_tokens=192,
        output_tokens=64,
        seed=0,
    )

    coloc = simulate_serving(requests, mode="colocated_rr", num_prefill_workers=2, num_decode_workers=2)
    disagg = simulate_serving(requests, mode="disagg_kv_aware", num_prefill_workers=2, num_decode_workers=2)

    assert disagg.prefix_hit_rate > coloc.prefix_hit_rate + 0.25
    assert disagg.ttft_p50_ms < coloc.ttft_p50_ms * 0.5
    assert disagg.ttft_p99_ms < coloc.ttft_p99_ms * 0.5
    assert disagg.tpot_p99_ms < coloc.tpot_p99_ms * 0.85
    assert disagg.mean_kv_transfer_ms > 0.0
    assert coloc.mean_kv_transfer_ms == 0.0
    assert disagg.total_output_tokens == coloc.total_output_tokens
    assert disagg.throughput_tok_s > 0.0
    assert coloc.throughput_tok_s > 0.0


def test_simulate_serving_synthetic_shared_prefix_id() -> None:
    # 5 sessions across 4 workers (coprime so round-robin scatters prefixes).
    requests = [
        Request(
            req_id=i,
            arrival_ms=i * 25.0,
            prompt_tokens=1024,
            output_tokens=32,
            shared_prefix_id=i % 5,
        )
        for i in range(40)
    ]

    coloc = simulate_serving(
        requests, mode="colocated_rr", num_prefill_workers=2, num_decode_workers=2, max_cache_tokens=4096
    )
    disagg = simulate_serving(
        requests, mode="disagg_kv_aware", num_prefill_workers=2, num_decode_workers=2, max_cache_tokens=4096
    )

    assert disagg.prefix_hit_rate > coloc.prefix_hit_rate + 0.20
    assert disagg.ttft_p50_ms < coloc.ttft_p50_ms
    assert disagg.total_time_ms > 0.0


def test_simulate_serving_empty_and_validation() -> None:
    empty = simulate_serving([], mode="disagg_kv_aware")
    assert empty.num_requests == 0
    assert empty.throughput_tok_s == 0.0

    req = Request(req_id=0, arrival_ms=0.0, prompt_tokens=16, output_tokens=8, shared_prefix_id=0)
    with pytest.raises(ValueError, match="Unsupported mode"):
        simulate_serving([req], mode="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="worker counts"):
        simulate_serving([req], num_prefill_workers=0, num_decode_workers=2)
    with pytest.raises(ValueError, match="len\\(token_ids\\)"):
        Request(req_id=1, arrival_ms=0.0, prompt_tokens=10, output_tokens=4, token_ids=(1, 2, 3))
