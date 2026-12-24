"""Tests for PagedBlockTable, Radix+MLA page sharing, CoW, eviction hooks, and P/D sim."""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pytest
import torch

from inference_frontier.hw_sim import HARDWARE_PRESETS, KV_BYTES_PER_ELEM, MODEL_PRESETS
from inference_frontier.mla_kv import MLAAttention
from inference_frontier.paged_kv import (
    KVPageLayout,
    PagedBlockTable,
    _generate_mixed_skew_workload,
    run_benchmark,
    simulate_paged_disagg_serving,
)
from inference_frontier.pd_scheduler import Request, generate_agent_workload


@pytest.fixture(autouse=True)
def _single_thread_torch() -> None:
    torch.set_num_threads(1)


def test_kv_page_layout_matches_mla_and_hw_sim_sizing() -> None:
    mla = MLAAttention()
    stats = mla.kv_cache_bytes(seq_len=1, n_layers=32, dtype_bytes=2)

    mla_layout = KVPageLayout.from_mla_attention(mla, block_size=16, n_layers=32, dtype_bytes=2, mode="mla")
    mha_layout = KVPageLayout.from_mla_attention(mla, block_size=16, n_layers=32, dtype_bytes=2, mode="gqa")
    gqa_layout = KVPageLayout.from_mla_attention(
        mla, block_size=16, n_layers=32, dtype_bytes=2, mode="gqa", n_kv_heads=2
    )

    assert mla_layout.bytes_per_token == stats["mla_bytes"]
    assert mla_layout.bytes_per_block == 16 * stats["mla_bytes"]
    assert mha_layout.bytes_per_token == stats["mha_bytes"]
    assert mha_layout.bytes_per_token / mla_layout.bytes_per_token == pytest.approx(8.0)
    assert gqa_layout.bytes_per_token == stats["mha_bytes"] // 4

    preset = MODEL_PRESETS["deepseek_v4_1_flash_763b_a16b"]
    expected_gqa_bpt = int(2.0 * preset.n_layers * preset.n_kv_heads * preset.head_dim * KV_BYTES_PER_ELEM["bf16"])
    preset_gqa = KVPageLayout.from_model_preset("deepseek_v4_1_flash_763b_a16b", block_size=64, precision="bf16", mode="gqa")
    preset_mla = KVPageLayout.from_model_preset("deepseek_v4_1_flash_763b_a16b", block_size=64, precision="bf16", mode="mla")

    assert preset_gqa.bytes_per_token == expected_gqa_bpt
    assert preset_gqa.bytes_per_block == 64 * expected_gqa_bpt
    assert preset_mla.bytes_per_token == int(round(expected_gqa_bpt / preset.default_mla_ratio))
    assert preset_gqa.bytes_per_block / preset_mla.bytes_per_block == pytest.approx(preset.default_mla_ratio)


def test_radix_sharing_refcounting_and_side_effect_free_peek() -> None:
    layout = KVPageLayout.from_model_preset("deepseek_v4_1_flash_763b_a16b", block_size=4, precision="bf16", mode="mla")
    table = PagedBlockTable(layout, capacity_blocks=16, high_watermark=0.9, low_watermark=0.6)

    seq0 = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]  # 2 full + 1 partial (2 wasted slots)
    a0 = table.allocate_sequence(0, seq0)
    assert a0.matched_tokens == 0
    assert a0.allocated_new_blocks == 3
    assert a0.wasted_slots == 2
    assert a0.allocated_bytes == 3 * layout.bytes_per_block
    assert a0.active_bytes == 10 * layout.bytes_per_token
    assert table.verify_invariants() == 3

    # Side-effect-free peek must not mutate stats or LRU tick.
    before_tick = table._tick
    pm = table.match_prefix([1, 2, 3, 4, 5, 6, 7, 8, 99], update_stats=False, touch=False)
    assert pm.matched_tokens == 8
    assert table.total_queries == 1
    assert table._tick == before_tick

    # Sharing full blocks increments ref_count without copying.
    seq1 = [1, 2, 3, 4, 5, 6, 7, 8, 20, 21, 22]  # hits first 2 full blocks (8 tokens)
    a1 = table.allocate_sequence(1, seq1)
    assert a1.matched_tokens == 8
    assert a1.allocated_new_blocks == 1
    assert a1.block_ids[:2] == a0.block_ids[:2]
    assert table.get_page(a0.block_ids[0]).ref_count == 2
    assert table.get_page(a0.block_ids[1]).ref_count == 2
    assert table.get_page(a0.block_ids[2]).ref_count == 1
    assert table.verify_invariants() == 4

    # Releasing seq0 frees its private partial tail, keeps shared blocks pinned by seq1.
    table.release_sequence(0)
    assert table.get_page(a0.block_ids[0]).ref_count == 1
    assert table.get_page(a0.block_ids[2]).num_tokens == 0
    assert table.verify_invariants() == 3

    # Releasing seq1 drops refs to 0 while keeping full cached blocks resident until eviction.
    table.release_sequence(1)
    assert table.pinned_blocks == 0
    assert table.cached_idle_blocks == 2
    assert table.verify_invariants() == 2


def test_fork_copy_on_write_and_prefix_dedup() -> None:
    layout = KVPageLayout.from_model_preset("deepseek_v4_1_flash_763b_a16b", block_size=4, precision="bf16", mode="mla")
    table = PagedBlockTable(layout, capacity_blocks=16, high_watermark=0.95, low_watermark=0.7)

    a0 = table.allocate_sequence(0, [10, 11, 12, 13, 14, 15])  # 1 full + 1 partial (2 tok)
    forked_blocks = table.fork_sequence(0, 1)
    assert forked_blocks == a0.block_ids
    assert table.get_page(a0.block_ids[1]).ref_count == 2
    assert table.verify_invariants() == 2

    # Appending to forked seq1 triggers CoW on the shared partial tail block.
    app1 = table.append_tokens(1, [16, 17])
    assert app1.cow_copies == 1
    assert app1.dedup_hits == 0
    assert app1.block_ids[0] == a0.block_ids[0]
    assert app1.block_ids[1] != a0.block_ids[1]
    assert table.get_page(a0.block_ids[1]).ref_count == 1
    assert table.get_page(a0.block_ids[1]).token_ids == (14, 15)
    assert table.get_page(app1.block_ids[1]).token_ids == (14, 15, 16, 17)
    assert table.verify_invariants() == 3

    # Appending the exact same tokens to seq0 completes its tail and deduplicates against seq1's cached block.
    app0 = table.append_tokens(0, [16, 17])
    assert app0.cow_copies == 0
    assert app0.dedup_hits == 1
    assert app0.block_ids[1] == app1.block_ids[1]
    assert table.get_page(app1.block_ids[1]).ref_count == 2
    assert table.verify_invariants() == 2

    table.release_sequence(0)
    table.release_sequence(1)
    assert table.verify_invariants() == 2


def test_high_watermark_invokes_evict_kv_cache_and_protects_pins() -> None:
    layout = KVPageLayout.from_model_preset("deepseek_v4_1_flash_763b_a16b", block_size=4, precision="bf16", mode="mla")
    table = PagedBlockTable(
        layout,
        capacity_blocks=10,
        high_watermark=0.80,  # 8 blocks
        low_watermark=0.50,  # 5 blocks
        eviction_policy="lru",
    )

    with patch("inference_frontier.paged_kv.evict_kv_cache", wraps=__import__("inference_frontier.kv_eviction", fromlist=["evict_kv_cache"]).evict_kv_cache) as spy:
        # Pin seq 0 (2 blocks) so it must never be evicted.
        table.allocate_sequence(0, [1, 2, 3, 4, 5, 6, 7, 8])
        for sid in range(1, 7):
            base = sid * 100
            table.allocate_sequence(sid, [base, base + 1, base + 2, base + 3])
            table.release_sequence(sid)
        # Adding one more triggers HWM hook (8 >= 8 -> evicts down to 5).
        table.allocate_sequence(99, [900, 901, 902, 903])
        assert spy.call_count >= 1
        assert table.eviction_hook_calls >= 1
        assert table.total_evictions >= 3
        assert table.get_page(table.get_sequence_blocks(0)[0]).ref_count == 1
        assert table.get_page(table.get_sequence_blocks(0)[1]).ref_count == 1
        assert table.verify_invariants() <= 10


def test_sink_and_h2o_policies_differ_from_lru() -> None:
    layout = KVPageLayout.from_model_preset("deepseek_v4_1_flash_763b_a16b", block_size=4, precision="bf16", mode="mla")

    # 1) Single-table test: sink_recent protects sink leaf (seq_position == 0) that LRU evicts.
    lru_tbl = PagedBlockTable(
        layout, capacity_blocks=6, high_watermark=0.83, low_watermark=0.50, eviction_policy="lru", num_sink_blocks=1
    )
    sr_tbl = PagedBlockTable(
        layout, capacity_blocks=6, high_watermark=0.83, low_watermark=0.50, eviction_policy="sink_recent", num_sink_blocks=1
    )
    for tbl in (lru_tbl, sr_tbl):
        # Seq 0 is the oldest root sink leaf; seq 1..5 extend a pinned shared root (non-sink leaves).
        tbl.allocate_sequence(0, [1, 2, 3, 4], attention_scores=[5.0] * 4)
        tbl.release_sequence(0)
        for sid in range(1, 6):
            b = sid * 100
            tbl.allocate_sequence(sid, [50, 51, 52, 53, b, b + 1, b + 2, b + 3], attention_scores=[1.0] * 8)
            tbl.release_sequence(sid)
    assert lru_tbl.match_prefix([1, 2, 3, 4], update_stats=False, touch=False).matched_tokens == 0
    assert sr_tbl.match_prefix([1, 2, 3, 4], update_stats=False, touch=False).matched_tokens == 4

    # 2) Direct heavy-hitter test: mid-age high-attention leaf survives under sink_h2o but not sink_recent.
    sr_h2o = PagedBlockTable(
        layout,
        capacity_blocks=8,
        high_watermark=0.80,  # 7 blocks
        low_watermark=0.50,   # 4 blocks
        eviction_policy="sink_recent",
        num_sink_blocks=1,
        recent_window_blocks=1,
    )
    h2o_tbl = PagedBlockTable(
        layout,
        capacity_blocks=8,
        high_watermark=0.80,  # 7 blocks
        low_watermark=0.50,   # 4 blocks
        eviction_policy="sink_h2o",
        num_sink_blocks=1,
        recent_window_blocks=1,
    )
    for tbl in (sr_h2o, h2o_tbl):
        # Root sink page (shared prefix so all candidate leaves are non-sink depth-2 pages).
        tbl.allocate_sequence(0, [10, 11, 12, 13, 20, 21, 22, 23], attention_scores=[1.0] * 4 + [100.0] * 4)
        tbl.release_sequence(0)
        for sid in range(1, 6):
            b = sid * 100
            tbl.allocate_sequence(sid, [10, 11, 12, 13, b, b + 1, b + 2, b + 3], attention_scores=[1.0] * 8)
            tbl.release_sequence(sid)
        # Touch seq 1 so heavy leaf (20..23) is neither sink nor newest, then trigger eviction with seq 6.
        tbl.allocate_sequence(10, [10, 11, 12, 13, 100, 101, 102, 103], attention_scores=[1.0] * 8)
        tbl.release_sequence(10)
        tbl.allocate_sequence(6, [10, 11, 12, 13, 600, 601, 602, 603], attention_scores=[1.0] * 8)
        tbl.release_sequence(6)

    assert sr_h2o.match_prefix([10, 11, 12, 13, 20, 21, 22, 23], update_stats=False, touch=False).matched_tokens == 4
    assert h2o_tbl.match_prefix([10, 11, 12, 13, 20, 21, 22, 23], update_stats=False, touch=False).matched_tokens == 8

    # 3) Burst P/D simulation check: sink_h2o retains hot shared prefixes better than LRU.
    reqs, weights = _generate_mixed_skew_workload(seed=0)
    mla64 = KVPageLayout.from_model_preset("deepseek_v4_1_flash_763b_a16b", block_size=64, precision="bf16", mode="mla")
    res_lru = simulate_paged_disagg_serving(
        reqs, mla64, capacity_blocks=36, num_prefill_workers=1, num_decode_workers=2,
        high_watermark=0.80, low_watermark=0.55, eviction_policy="lru",
        num_sink_blocks=1, recent_window_blocks=2, request_attention_weights=weights,
    )
    res_h2o = simulate_paged_disagg_serving(
        reqs, mla64, capacity_blocks=36, num_prefill_workers=1, num_decode_workers=2,
        high_watermark=0.80, low_watermark=0.55, eviction_policy="sink_h2o",
        num_sink_blocks=1, recent_window_blocks=2, request_attention_weights=weights,
    )
    assert res_h2o.prefix_hit_rate > res_lru.prefix_hit_rate + 0.05
    assert res_h2o.total_evictions < res_lru.total_evictions


def test_exhaustion_raises_memory_error_when_all_pinned() -> None:
    layout = KVPageLayout.from_model_preset("deepseek_v4_1_flash_763b_a16b", block_size=4, precision="bf16", mode="mla")
    table = PagedBlockTable(layout, capacity_blocks=2, high_watermark=1.0, low_watermark=0.5)
    table.allocate_sequence(0, [1, 2, 3, 4, 5, 6, 7, 8])
    with pytest.raises(MemoryError, match="exhausted"):
        table.allocate_sequence(1, [9, 10, 11, 12])


def test_disagg_sim_gqa_vs_mla_and_exact_transfer_math() -> None:
    hw_key = "gb200_nvl72_gpu"
    bw_gbs = HARDWARE_PRESETS[hw_key].interconnect_gbs
    base_ms = 0.15

    # Single-request exact transfer latency derived from allocated physical blocks.
    one_req = [Request(req_id=0, arrival_ms=0.0, prompt_tokens=100, output_tokens=8)]
    mla16 = KVPageLayout.from_model_preset("deepseek_v4_1_flash_763b_a16b", block_size=16, precision="bf16", mode="mla")
    mla64 = KVPageLayout.from_model_preset("deepseek_v4_1_flash_763b_a16b", block_size=64, precision="bf16", mode="mla")
    r16 = simulate_paged_disagg_serving(one_req, mla16, pool_mb_per_worker=100.0, hw_key=hw_key, base_xfer_latency_ms=base_ms)
    r64 = simulate_paged_disagg_serving(one_req, mla64, pool_mb_per_worker=100.0, hw_key=hw_key, base_xfer_latency_ms=base_ms)

    expected_bytes_16 = 7 * mla16.bytes_per_block  # ceil(100 / 16) = 7
    expected_bytes_64 = 2 * mla64.bytes_per_block  # ceil(100 / 64) = 2
    assert r16.mean_allocated_kv_mb == pytest.approx(expected_bytes_16 / 1e6)
    assert r64.mean_allocated_kv_mb == pytest.approx(expected_bytes_64 / 1e6)
    assert r16.mean_kv_transfer_ms == pytest.approx(base_ms + (expected_bytes_16 / 1e9) / bw_gbs * 1000.0)
    assert r64.mean_kv_transfer_ms == pytest.approx(base_ms + (expected_bytes_64 / 1e9) / bw_gbs * 1000.0)
    assert r16.frag_waste_pct == pytest.approx((112 - 100) / 112 * 100.0)
    assert r64.frag_waste_pct == pytest.approx((128 - 100) / 128 * 100.0)

    # Full agent workload comparing GQA vs MLA under identical HBM budget.
    workload = generate_agent_workload(
        num_requests=64,
        num_sessions=8,
        arrival_rate_rps=16.0,
        base_prompt_tokens=1510,
        turn_growth_tokens=173,
        output_tokens=64,
        seed=0,
    )
    gqa16 = KVPageLayout.from_model_preset("deepseek_v4_1_flash_763b_a16b", block_size=16, precision="bf16", mode="gqa")
    res_gqa = simulate_paged_disagg_serving(workload, gqa16, pool_mb_per_worker=2000.0, hw_key=hw_key)
    res_mla = simulate_paged_disagg_serving(workload, mla16, pool_mb_per_worker=2000.0, hw_key=hw_key)

    assert res_mla.capacity_blocks_per_worker == pytest.approx(res_gqa.capacity_blocks_per_worker * 8, rel=0.01)
    assert res_gqa.mean_allocated_kv_mb / res_mla.mean_allocated_kv_mb == pytest.approx(8.0, rel=0.01)
    assert res_mla.mean_kv_transfer_ms < res_gqa.mean_kv_transfer_ms
    assert res_mla.prefix_hit_rate > res_gqa.prefix_hit_rate + 0.15
    assert res_gqa.total_evictions > 0
    assert res_mla.total_evictions == 0


def test_randomized_invariant_stress() -> None:
    rng = np.random.default_rng(123)
    layout = KVPageLayout.from_model_preset("deepseek_v4_1_flash_763b_a16b", block_size=4, precision="bf16", mode="mla")
    table = PagedBlockTable(
        layout,
        capacity_blocks=24,
        high_watermark=0.80,
        low_watermark=0.50,
        eviction_policy="sink_h2o",
        num_sink_blocks=2,
        recent_window_blocks=3,
    )
    shared_prefix = [10, 20, 30, 40, 50, 60]
    active: list[int] = []
    next_id = 0

    for _step in range(80):
        op = int(rng.integers(0, 4))
        if op == 0 and len(active) < 3:
            plen = int(rng.integers(2, 12))
            if rng.random() < 0.6:
                toks = shared_prefix[: min(plen, len(shared_prefix))] + rng.integers(100, 120, size=max(0, plen - len(shared_prefix))).tolist()
            else:
                toks = rng.integers(200, 240, size=plen).tolist()
            table.allocate_sequence(next_id, toks)
            active.append(next_id)
            next_id += 1
        elif op == 1 and active and len(active) < 4:
            src = active[int(rng.integers(0, len(active)))]
            table.fork_sequence(src, next_id)
            active.append(next_id)
            next_id += 1
        elif op == 2 and active:
            sid = active[int(rng.integers(0, len(active)))]
            if table.pinned_blocks < 16:
                add_len = int(rng.integers(1, 5))
                table.append_tokens(sid, rng.integers(100, 115, size=add_len).tolist())
        elif active:
            idx = int(rng.integers(0, len(active)))
            table.release_sequence(active.pop(idx))
        table.verify_invariants()

    for sid in active:
        table.release_sequence(sid)
    table.verify_invariants()
    assert table.pinned_blocks == 0


def test_validation_empty_and_run_benchmark() -> None:
    mla16 = KVPageLayout.from_model_preset("deepseek_v4_1_flash_763b_a16b", block_size=16, precision="bf16", mode="mla")
    empty = simulate_paged_disagg_serving([], mla16)
    assert empty.num_requests == 0
    assert empty.throughput_tok_s == 0.0

    with pytest.raises(ValueError, match="watermarks"):
        PagedBlockTable(mla16, capacity_blocks=8, high_watermark=0.5, low_watermark=0.8)
    with pytest.raises(ValueError, match="Unsupported eviction_policy"):
        PagedBlockTable(mla16, capacity_blocks=8, eviction_policy="invalid")  # type: ignore[arg-type]
    with pytest.raises(KeyError, match="Unknown hardware preset"):
        simulate_paged_disagg_serving([], mla16, hw_key="nonexistent")

    md = run_benchmark()
    assert "analytical simulation, not hardware measurement" in md
    assert "| `GQA` | 16 |" in md
    assert "| `GQA` | 64 |" in md
    assert "| `MLA` | 16 |" in md
    assert "| `MLA` | 64 |" in md
    assert "| `sink_h2o` |" in md
