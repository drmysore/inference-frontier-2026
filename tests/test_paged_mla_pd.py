"""Tests for Wave-2 stacked MLA + FP8 + paged radix P/D optimizer."""

from __future__ import annotations

import math
import re

import pytest
import torch

from inference_frontier.hw_sim import MODEL_PRESETS
from inference_frontier.kv_transfer import KV_FORMAT_PRESETS, simulate_kv_transfer
from inference_frontier.paged_mla_pd import (
    DEFAULT_PAGE_SIZES,
    ObjectiveWeights,
    STACKED_KV_FORMATS,
    StackedServingConfig,
    build_long_doorbell_workload,
    build_mixed_workload,
    build_short_hbm_tight_workload,
    build_stacked_page_layout,
    evaluate_mla_fp8_fidelity,
    optimize_paged_mla_pd,
    run_benchmark,
    simulate_stacked_paged_pd,
    simulate_unpaged_baseline,
)
from inference_frontier.pd_scheduler import Request, _gen_tokens


@pytest.fixture(autouse=True)
def _single_thread_torch() -> None:
    torch.set_num_threads(1)


def test_stacked_layout_exact_byte_accounting_and_reduction() -> None:
    model_key = "deepseek_v4_1_flash_763b_a16b"
    scale_frac = KV_FORMAT_PRESETS["mla_fp8"].scale_overhead_frac
    assert scale_frac == pytest.approx(2.0 / 128.0)

    gqa16, gqa16_info = build_stacked_page_layout(model_key, 64, "gqa_fp16")
    gqa8, gqa8_info = build_stacked_page_layout(model_key, 64, "gqa_fp8")
    mla16, mla16_info = build_stacked_page_layout(model_key, 64, "mla_fp16")
    mla8, mla8_info = build_stacked_page_layout(model_key, 64, "mla_fp8")
    mla8_kr16, mla8_kr16_info = build_stacked_page_layout(model_key, 64, "mla_fp8_kr16")

    assert gqa16.bytes_per_token == 249_856
    assert gqa16_info["reduction_vs_gqa_fp16"] == pytest.approx(1.0)
    assert gqa8.bytes_per_token == int(round(124_928 * (1.0 + scale_frac)))
    assert gqa8_info["scale_bpt"] == pytest.approx(1952.0)
    assert mla16.bytes_per_token == 31_232
    assert mla16_info["reduction_vs_gqa_fp16"] == pytest.approx(8.0)

    # Exact block-128 scale accounting: 15,616 + 244 = 15,860 B/tok -> 15.7538x.
    assert mla8.bytes_per_token == 15_860
    assert mla8_info["scale_bpt"] == pytest.approx(244.0)
    assert mla8_info["reduction_vs_gqa_fp16"] == pytest.approx(249_856 / 15_860)
    assert 15.0 < mla8_info["reduction_vs_gqa_fp16"] < 16.0

    # DeepSeek-V3 rope fraction 64/576 = 1/9 -> exact integer 17,568 B/tok -> 14.2222x.
    assert mla8_kr16.bytes_per_token == 17_568
    assert mla8_kr16_info["kr_fp16_bpt"] == pytest.approx(31_232 / 9.0)
    assert mla8_kr16_info["reduction_vs_gqa_fp16"] == pytest.approx(249_856 / 17_568)
    assert mla8_kr16.bytes_per_block == 64 * mla8_kr16.bytes_per_token
    assert gqa8.bytes_per_block == 64 * gqa8.bytes_per_token

    # Non-MLA model preset must reject implicit MLA formats without override.
    assert MODEL_PRESETS["llama3_70b"].default_mla_ratio == 1.0
    with pytest.raises(ValueError, match="mla_ratio_override"):
        build_stacked_page_layout("llama3_70b", 64, "mla_fp8")


def test_exact_parity_with_kv_transfer_when_unpaged_coalesced() -> None:
    seq_len = 32768
    req = Request(
        req_id=0,
        arrival_ms=0.0,
        prompt_tokens=seq_len,
        output_tokens=1,
        shared_prefix_id=None,
        token_ids=tuple(_gen_tokens(123, seq_len)),
    )
    for fmt, kv_fmt_key, mla_ov in (
        ("gqa_fp16", "fp16", 1.0),
        ("gqa_fp8", "fp8", 1.0),
        ("mla_fp16", "fp16", 8.0),
        ("mla_fp8", "mla_fp8", 8.0),
    ):
        for mode in ("blocking", "pipelined"):
            ref = simulate_kv_transfer(
                model="deepseek_v4_1_flash_763b_a16b",
                hw="gb200_nvl72_gpu",
                transport="ib_400g",
                kv_format=kv_fmt_key,
                seq_len=seq_len,
                mode=mode,
                prefill_gpus=8,
                mla_ratio_override=mla_ov,
            )
            got = simulate_stacked_paged_pd(
                [req],
                StackedServingConfig(
                    model_key="deepseek_v4_1_flash_763b_a16b",
                    hw_key="gb200_nvl72_gpu",
                    prefill_gpus=8,
                    transport_key="ib_400g",
                    kv_format=fmt,
                    block_size=128,
                    pipeline_mode=mode,
                    pool_mb_per_worker=10_000.0,
                    num_prefill_workers=1,
                    num_decode_workers=1,
                    transfer_scope="full_sequence",
                    coalesce_pages_per_doorbell=10_000,
                    layer_coalesce_factor=1,
                    compute_precision="match_kv",
                ),
            )
            assert got.mean_prefill_compute_ms == pytest.approx(ref.prefill_compute_ms, rel=1e-9)
            assert got.mean_raw_transfer_ms == pytest.approx(ref.transfer_ms, rel=1e-9)
            assert got.mean_exposed_transfer_ms == pytest.approx(ref.exposed_transfer_ms, rel=1e-9)
            assert got.mean_doorbells_per_req == pytest.approx(ref.total_chunks)
            assert got.invariants_verified is True
            assert got.leaked_blocks_post_drain == 0


def test_page_invariants_fragmentation_and_prefix_alignment_loss() -> None:
    reqs = build_short_hbm_tight_workload(num_requests=64, num_sessions=8, seed=3)
    res16 = simulate_stacked_paged_pd(
        reqs,
        StackedServingConfig(
            kv_format="mla_fp8_kr16",
            block_size=16,
            pool_mb_per_worker=12.0,
            pipeline_mode="pipelined",
        ),
    )
    res128 = simulate_stacked_paged_pd(
        reqs,
        StackedServingConfig(
            kv_format="mla_fp8_kr16",
            block_size=128,
            pool_mb_per_worker=12.0,
            pipeline_mode="pipelined",
        ),
    )

    for res in (res16, res128):
        assert res.invariants_verified is True
        assert res.leaked_blocks_post_drain == 0

    assert res128.frag_waste_pct > res16.frag_waste_pct
    assert res16.page_table_bytes_per_req_mean > res128.page_table_bytes_per_req_mean
    assert res16.mean_doorbells_per_req > res128.mean_doorbells_per_req

    # Without eviction divergence, page rounding strictly cannot beat token-exact prefix matching.
    res_no_evict = simulate_stacked_paged_pd(
        reqs,
        StackedServingConfig(
            kv_format="mla_fp8_kr16",
            block_size=128,
            pool_mb_per_worker=500.0,
            pipeline_mode="pipelined",
        ),
    )
    assert res_no_evict.total_evictions == 0
    assert res_no_evict.token_exact_prefix_hit_rate > res_no_evict.page_aligned_prefix_hit_rate
    assert res_no_evict.prefix_alignment_loss_pct_pts > 0.0
    assert res_no_evict.invariants_verified is True
    assert res_no_evict.leaked_blocks_post_drain == 0


def test_pipelining_wire_compression_coalescing_and_wire_cast() -> None:
    reqs = build_long_doorbell_workload(num_requests=8, num_sessions=2, seed=5)
    blk = simulate_stacked_paged_pd(
        reqs,
        StackedServingConfig(
            kv_format="mla_fp8_kr16",
            block_size=64,
            pipeline_mode="blocking",
            transport_key="rocev2_100g",
            coalesce_pages_per_doorbell=1,
        ),
    )
    pip = simulate_stacked_paged_pd(
        reqs,
        StackedServingConfig(
            kv_format="mla_fp8_kr16",
            block_size=64,
            pipeline_mode="pipelined",
            transport_key="rocev2_100g",
            coalesce_pages_per_doorbell=1,
        ),
    )
    assert pip.mean_exposed_transfer_ms <= blk.mean_exposed_transfer_ms
    assert pip.overlap_efficiency_pct > 0.0

    comp = simulate_stacked_paged_pd(
        reqs,
        StackedServingConfig(
            kv_format="mla_fp8_kr16",
            block_size=64,
            pipeline_mode="blocking",
            transport_key="rocev2_100g",
            wire_compression_ratio=2.0,
        ),
    )
    assert comp.mean_allocated_kv_mb == pytest.approx(blk.mean_allocated_kv_mb)
    assert comp.mean_wire_kv_mb == pytest.approx(blk.mean_wire_kv_mb / 2.0)
    assert comp.mean_raw_transfer_ms < blk.mean_raw_transfer_ms

    coal = simulate_stacked_paged_pd(
        reqs,
        StackedServingConfig(
            kv_format="mla_fp8_kr16",
            block_size=64,
            pipeline_mode="blocking",
            transport_key="rocev2_100g",
            coalesce_pages_per_doorbell=8,
            layer_coalesce_factor=4,
        ),
    )
    assert coal.mean_doorbells_per_req < blk.mean_doorbells_per_req
    assert coal.mean_raw_transfer_ms < blk.mean_raw_transfer_ms

    cast_all = simulate_stacked_paged_pd(
        reqs,
        StackedServingConfig(
            kv_format="mla_fp8",
            block_size=64,
            pipeline_mode="blocking",
            quantize_on_wire=True,
        ),
    )
    cast_kr16 = simulate_stacked_paged_pd(
        reqs,
        StackedServingConfig(
            kv_format="mla_fp8_kr16",
            block_size=64,
            pipeline_mode="blocking",
            quantize_on_wire=True,
        ),
    )
    assert cast_all.mean_serialize_dequant_ms > 0.0
    assert 0.0 < cast_kr16.mean_serialize_dequant_ms < cast_all.mean_serialize_dequant_ms


def test_mla_fp8_fidelity_and_kr_fp16_protection() -> None:
    rows = evaluate_mla_fp8_fidelity(seq_lengths=(128, 512, 1024), per_token=True, seed=42)
    by_key = {(r.seq_len, r.fp8_impl, r.kv_format): r for r in rows}

    for seq_len in (128, 512, 1024):
        for impl in ("kv_lowbit", "fp8_kv"):
            r_fp8 = by_key[(seq_len, impl, "mla_fp8")]
            r_kr16 = by_key[(seq_len, impl, "mla_fp8_kr16")]
            assert r_kr16.output_cosine_sim >= 0.995
            assert r_fp8.output_cosine_sim >= 0.995
            assert r_kr16.max_logit_err < r_fp8.max_logit_err
            assert r_kr16.bytes_per_tok_layer > r_fp8.bytes_per_tok_layer
        kv_fp8 = by_key[(seq_len, "kv_lowbit", "mla_fp8")]
        kv_kr16 = by_key[(seq_len, "kv_lowbit", "mla_fp8_kr16")]
        assert kv_kr16.rope_max_logit_err == 0.0
        assert kv_fp8.rope_max_logit_err > 0.0


def test_oom_guard_and_optimizer_regime_shift() -> None:
    short_reqs = build_short_hbm_tight_workload(num_requests=64, num_sessions=8, seed=7)
    with pytest.raises(MemoryError, match="exceeding worker capacity"):
        simulate_stacked_paged_pd(
            short_reqs,
            StackedServingConfig(kv_format="gqa_fp16", block_size=64, pool_mb_per_worker=20.0),
        )

    short_opt = optimize_paged_mla_pd(
        short_reqs,
        page_sizes=DEFAULT_PAGE_SIZES,
        formats=("gqa_fp16", "mla_fp16", "mla_fp8", "mla_fp8_kr16"),
        pipeline_modes=("blocking", "pipelined"),
        transport_key="ib_400g",
        pool_mb_per_worker=20.0,
        coalesce_pages_per_doorbell=16,
        weights=ObjectiveWeights(w_ttft_p99=1.0, w_hbm_cost=1000.0),
        include_baselines=True,
    )
    assert len(short_opt.skipped_oom) == 8  # 4 page sizes x 2 modes for gqa_fp16.
    assert short_opt.best.feasible is True
    assert short_opt.best.quality_cos_sim >= short_opt.quality_threshold
    assert short_opt.baseline_gqa_fp16_unpaged_serial is not None
    assert short_opt.baseline_gqa_fp16_unpaged_serial.invariants_verified is True

    long_reqs = build_long_doorbell_workload(num_requests=16, num_sessions=4, seed=11)
    long_opt = optimize_paged_mla_pd(
        long_reqs,
        page_sizes=DEFAULT_PAGE_SIZES,
        formats=("mla_fp16", "mla_fp8", "mla_fp8_kr16"),
        pipeline_modes=("blocking", "pipelined"),
        transport_key="ib_400g",
        pool_mb_per_worker=2000.0,
        coalesce_pages_per_doorbell=1,
        weights=ObjectiveWeights(w_ttft_p99=1.0, w_hbm_cost=1000.0),
        include_baselines=False,
    )
    assert short_opt.best.config.block_size < long_opt.best.config.block_size
    assert long_opt.best.result.invariants_verified is True


def test_empty_requests_and_unpaged_baseline() -> None:
    empty = simulate_stacked_paged_pd([], StackedServingConfig(kv_format="mla_fp8"))
    assert empty.num_requests == 0
    assert empty.invariants_verified is True
    assert empty.leaked_blocks_post_drain == 0

    mixed = build_mixed_workload(num_requests=16, num_sessions=4, seed=0)
    base = simulate_unpaged_baseline(mixed, pool_mb_per_worker=1000.0)
    assert base.invariants_verified is True
    assert base.kv_format == "gqa_fp16"
    assert base.frag_waste_pct == 0.0
    assert base.kv_reduction_vs_gqa_fp16 == pytest.approx(1.0)
    assert math.isfinite(base.est_blended_usd_per_1m)
    assert all(k in STACKED_KV_FORMATS for k in ("gqa_fp16", "gqa_fp8", "mla_fp16", "mla_fp8", "mla_fp8_kr16"))


def test_run_benchmark_markdown_contract() -> None:
    # Verify headings and analytical disclaimer on the actual run_benchmark output.
    md = run_benchmark()
    assert "### " in md
    assert re.search(r"^#{1,2} ", md, re.M) is None
    assert "analytical simulation, not hardware measurement" in md.lower()
    assert "15.75x" in md
    assert "14.22x" in md
