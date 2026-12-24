"""Tests for Wave-2 cacheblend_slo (CacheBlend HKVD + FP8/MLA-FP8 + SLO admission)."""

from __future__ import annotations

import pytest
import torch

from inference_frontier.cacheblend_slo import (
    DEFAULT_DRAM_BW_GBS,
    DEFAULT_NVME_BW_GBS,
    SIMULATION_TAG,
    SPEARMAN_FALLBACK_THRESHOLD,
    analyze_io_compute_crossover,
    compute_hkvd_scores_at_layer,
    generate_rag_burst_workload,
    quantize_chunk_caches_fp8,
    run_benchmark,
    run_hkvd_fp8_experiment,
    run_hkvd_gradual_filtering,
    select_adaptive_recompute_ratio,
    simulate_cacheblend_slo,
    spearman_rank_correlation,
    topk_recall,
)
from inference_frontier.kv_blend import (
    create_toy_rag_model,
    make_synthetic_rag_inputs,
)


@pytest.fixture(autouse=True)
def _single_thread() -> None:
    torch.set_num_threads(1)


def test_spearman_and_topk_recall_edge_cases() -> None:
    assert spearman_rank_correlation([1.0, 2.0, 3.0, 4.0], [10.0, 20.0, 30.0, 40.0]) == pytest.approx(1.0)
    assert spearman_rank_correlation([1.0, 2.0, 3.0, 4.0], [4.0, 3.0, 2.0, 1.0]) == pytest.approx(-1.0)
    # Tied values keep exact average ranks.
    assert spearman_rank_correlation([1.0, 1.0, 3.0, 4.0], [2.0, 2.0, 5.0, 6.0]) == pytest.approx(1.0)
    # Constant vector returns 0.0 instead of NaN.
    assert spearman_rank_correlation([1.0, 1.0, 1.0], [1.0, 2.0, 3.0]) == 0.0
    with pytest.raises(ValueError, match="Shapes must match"):
        spearman_rank_correlation([1.0, 2.0], [1.0, 2.0, 3.0])

    ref = torch.tensor([0.1, 0.9, 0.5, 0.8])
    cand = torch.tensor([0.2, 0.7, 0.1, 0.9])
    assert topk_recall(ref, cand, k=2) == pytest.approx(1.0)
    assert topk_recall(ref, cand, k=0) == pytest.approx(1.0)
    assert topk_recall(ref, cand, k=4) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="Score lengths must match"):
        topk_recall(ref, cand[:3], k=1)


def test_io_compute_crossover_reproduces_line541_regime_flip() -> None:
    rows = analyze_io_compute_crossover(
        num_ctx_tokens=16384,
        recompute_ratio=0.15,
        prefill_tok_per_ms=32.0,
        include_scale_overhead=False,
    )
    by_key = {(r.storage_tier, r.kv_format): r for r in rows}

    # GQA-FP16 over 7 GB/s NVMe is slower than full 512 ms prefill at any r.
    gqa16_nvme = by_key[("nvme", "gqa_fp16")]
    assert gqa16_nvme.kv_bytes_gb == pytest.approx(4.093640704, rel=1e-4)
    assert gqa16_nvme.fetch_ms == pytest.approx(584.8, abs=0.2)
    assert gqa16_nvme.speedup_vs_full == pytest.approx(0.88, abs=0.01)
    assert gqa16_nvme.bottleneck == "io_bound"
    assert gqa16_nvme.slower_than_full is True
    assert gqa16_nvme.crossover_ratio_r_star > 1.0
    assert gqa16_nvme.simulation_tag == SIMULATION_TAG

    gqa8_nvme = by_key[("nvme", "gqa_fp8")]
    assert gqa8_nvme.fetch_ms == pytest.approx(292.4, abs=0.2)
    assert gqa8_nvme.speedup_vs_full == pytest.approx(1.75, abs=0.01)
    assert gqa8_nvme.bottleneck == "io_bound"

    # MLA-FP8 (8x latent) flips NVMe from I/O-bound to recompute-bound.
    mla8_nvme = by_key[("nvme", "mla_fp8_ideal8x")]
    assert mla8_nvme.kv_bytes_gb == pytest.approx(0.255852544, rel=1e-4)
    assert mla8_nvme.fetch_ms == pytest.approx(36.6, abs=0.2)
    assert mla8_nvme.ttft_max_ms == pytest.approx(76.8, abs=0.1)
    assert mla8_nvme.speedup_vs_full == pytest.approx(6.67, abs=0.01)
    assert mla8_nvme.bottleneck == "recompute_bound"
    assert mla8_nvme.slower_than_full is False
    assert mla8_nvme.crossover_ratio_r_star < 0.10

    # Real DeepSeek-V3 d_c+d_r=576 sits right near r=15% on 7 GB/s NVMe.
    mla576_nvme = by_key[("nvme", "mla_fp8_ds_v3_576")]
    assert 0.15 < mla576_nvme.crossover_ratio_r_star < 0.18
    assert mla576_nvme.speedup_vs_full > 6.0

    # DRAM (200 GB/s) is recompute-bound for every format at r=15%.
    for fmt in ("gqa_fp16", "gqa_fp8", "mla_fp8_ds_v3_576", "mla_fp8_ideal8x"):
        assert by_key[("dram", fmt)].bottleneck == "recompute_bound"

    # Scale metadata strictly increases FP8 fetch bytes/time.
    scaled = analyze_io_compute_crossover(
        num_ctx_tokens=16384,
        formats=("mla_fp8_ideal8x",),
        tiers=(("nvme", DEFAULT_NVME_BW_GBS),),
        include_scale_overhead=True,
    )[0]
    assert scaled.fetch_ms > mla8_nvme.fetch_ms


def test_real_cpu_hkvd_l2_drop_and_fp8_spearman_fallback() -> None:
    rows, summary = run_hkvd_fp8_experiment(
        chunk_lens=(128, 128, 128, 128),
        query_len=32,
        seeds=(0, 1),
        ratios=(0.15, 0.25, 0.30),
    )

    def _find(strategy: str, quant_label: str, req_r: float, upd_l1: bool) -> object:
        return next(
            r
            for r in rows
            if r.strategy == strategy
            and r.quant_label == quant_label
            and abs(r.recompute_ratio_requested - req_r) < 1e-9
            and r.update_check_layer_all == upd_l1
        )

    naive = _find("naive", "fp16", 0.0, False)
    hkvd_l0 = _find("hkvd_layer0", "fp16", 0.15, False)
    hkvd15 = _find("hkvd", "fp16", 0.15, True)
    hkvd25 = _find("hkvd", "fp16", 0.25, True)
    hkvd30 = _find("hkvd", "fp16", 0.30, True)
    grad15 = _find("hkvd_gradual", "fp16", 0.15, False)

    # Check L2 error drops strictly vs r=0% (re-RoPE) and heavily vs no re-RoPE.
    assert hkvd15.query_rel_l2_err < naive.query_rel_l2_err  # type: ignore[attr-defined]
    assert hkvd15.l2_drop_vs_naive_pct > 25.0  # type: ignore[attr-defined]
    assert hkvd25.l2_drop_vs_naive_pct > 40.0  # type: ignore[attr-defined]
    assert hkvd30.l2_drop_vs_naive_pct >= 50.0  # type: ignore[attr-defined]
    assert (1.0 - hkvd25.query_rel_l2_err / summary["naive_no_rerope_q_rel_l2"]) > 0.80  # type: ignore[attr-defined]
    # Layer 1 HKVD strictly beats degenerate Layer 0 selection and gradual shrinking.
    assert hkvd15.query_rel_l2_err < hkvd_l0.query_rel_l2_err  # type: ignore[attr-defined]
    assert hkvd15.query_rel_l2_err < grad15.query_rel_l2_err  # type: ignore[attr-defined]
    # Exact prefix chunk 0 needs 0 recomputed tokens at check_layer=1.
    assert hkvd15.doc_split[0] == pytest.approx(0.0)  # type: ignore[attr-defined]

    # Dynamic FP8 quantization preserves HKVD ranking (Spearman >= 0.90, no fallback).
    for q_label in (
        "kv_lowbit_e4m3_pt",
        "kv_lowbit_e4m3_pth",
        "fp8_kv_e4m3_pth",
        "fp8_kv_e4m3_pre_rope",
        "fp8_kv_e5m2_pt",
        "fp8_kv_e5m2_pth",
    ):
        qrow = next(r for r in rows if r.quant_label == q_label)
        assert qrow.spearman_vs_fp16 >= 0.90
        assert qrow.topk_recall_vs_fp16 >= 0.85
        assert qrow.needs_fp16_score_metadata is False

    # Uncalibrated static overflow drops Spearman below 0.85 and triggers FP16 fallback.
    bad = next(r for r in rows if r.quant_label == "fp8_kv_e4m3_bad_scale")
    assert bad.spearman_vs_fp16 < SPEARMAN_FALLBACK_THRESHOLD
    assert bad.needs_fp16_score_metadata is True


def test_gradual_filtering_and_quantization_validation() -> None:
    model = create_toy_rag_model(n_layers=4, d_model=64, n_heads=4, seed=3)
    chunks, query = make_synthetic_rag_inputs(chunk_lens=(32, 32, 32, 32), query_len=16, seed=13)
    caches = model.precompute_chunk_caches(chunks)
    with torch.no_grad():
        ref = model.forward_full(torch.cat([*chunks, query], dim=1))

    # Matching full ratios recovers exact reference output.
    res_full = run_hkvd_gradual_filtering(
        model, chunks, query, (1.0, 1.0, 1.0), chunk_caches=caches, ref_full=ref
    )
    assert res_full.metrics.query_rel_l2_err < 1e-4

    # Pre-RoPE FP8 path runs cleanly and preserves score length.
    q_pre = quantize_chunk_caches_fp8(
        caches, backend="fp8_kv", fmt="e4m3", scale_mode="per_token_head", pre_rope=True
    )
    scores = compute_hkvd_scores_at_layer(model, chunks, query, q_pre, check_layer=1)
    assert scores.shape == (128,)

    with pytest.raises(ValueError, match="layer_ratios"):
        run_hkvd_gradual_filtering(model, chunks, query, (0.2, 0.1), chunk_caches=caches, ref_full=ref)
    with pytest.raises(ValueError, match="E4M3fn only"):
        quantize_chunk_caches_fp8(caches, backend="kv_lowbit", fmt="e5m2")
    with pytest.raises(ValueError, match="fixed_scale requires"):
        quantize_chunk_caches_fp8(caches, backend="kv_lowbit", fixed_scale=1.0)


def test_select_adaptive_recompute_ratio_monotonicity_and_degrade_flag() -> None:
    r_loose, deg_l, shed_l = select_adaptive_recompute_ratio(
        slo_slack_ms=400.0, t_fetch_ms=30.0, t_blend_full_ms=500.0, t_query_ms=32.0
    )
    assert r_loose == pytest.approx(0.25)
    assert (deg_l, shed_l) == (False, False)

    r_tight, deg_t, shed_t = select_adaptive_recompute_ratio(
        slo_slack_ms=110.0, t_fetch_ms=30.0, t_blend_full_ms=500.0, t_query_ms=32.0
    )
    assert r_tight < r_loose
    assert (deg_t, shed_t) == (False, False)

    r_min_flag, deg_f, shed_f = select_adaptive_recompute_ratio(
        slo_slack_ms=40.0, t_fetch_ms=30.0, t_blend_full_ms=500.0, t_query_ms=32.0, degrade_action="flag"
    )
    assert r_min_flag == pytest.approx(0.05)
    assert (deg_f, shed_f) == (True, False)

    r_min_shed, deg_s, shed_s = select_adaptive_recompute_ratio(
        slo_slack_ms=40.0, t_fetch_ms=30.0, t_blend_full_ms=500.0, t_query_ms=32.0, degrade_action="shed"
    )
    assert r_min_shed == pytest.approx(0.05)
    assert (deg_s, shed_s) == (True, True)


def test_bursty_rag_slo_simulation_nvme_vs_dram_and_radix_hits() -> None:
    reqs = generate_rag_burst_workload(num_requests=128, seed=2026)
    assert len(reqs) == 128

    gqa16_nvme = simulate_cacheblend_slo(
        reqs, kv_format="gqa_fp16", storage_tier="nvme", tier_bw_gbs=DEFAULT_NVME_BW_GBS, policy="static_r15"
    )
    mla8_nvme_r25 = simulate_cacheblend_slo(
        reqs, kv_format="mla_fp8_ideal8x", storage_tier="nvme", tier_bw_gbs=DEFAULT_NVME_BW_GBS, policy="static_r25"
    )
    mla8_nvme_ad = simulate_cacheblend_slo(
        reqs, kv_format="mla_fp8_ideal8x", storage_tier="nvme", tier_bw_gbs=DEFAULT_NVME_BW_GBS, policy="adaptive_rq"
    )
    mla8_nvme_shed = simulate_cacheblend_slo(
        reqs, kv_format="mla_fp8_ideal8x", storage_tier="nvme", tier_bw_gbs=DEFAULT_NVME_BW_GBS, policy="adaptive_rq_shed"
    )
    gqa16_dram_ad = simulate_cacheblend_slo(
        reqs, kv_format="gqa_fp16", storage_tier="dram", tier_bw_gbs=DEFAULT_DRAM_BW_GBS, policy="adaptive_rq"
    )

    assert gqa16_nvme.simulation_tag == SIMULATION_TAG
    assert mla8_nvme_ad.exact_prefix_hit_rate > 0.0
    assert mla8_nvme_ad.blend_chunk_hit_rate > 0.50
    assert gqa16_nvme.io_bound_req_frac == pytest.approx(1.0)
    assert gqa16_dram_ad.io_bound_req_frac == pytest.approx(0.0)
    # Idea 5 Gate 2: MLA-FP8 + r(q) beats GQA-FP16 CacheBlend by >= 2x TTFT p99 and beats static r=25% goodput.
    assert (gqa16_nvme.ttft_p99_ms / mla8_nvme_ad.ttft_p99_ms) >= 2.0
    assert mla8_nvme_ad.goodput_pct > mla8_nvme_r25.goodput_pct
    assert mla8_nvme_ad.adapted_count > 0
    assert mla8_nvme_shed.shed_requests > 0
    assert mla8_nvme_shed.degraded_count >= mla8_nvme_shed.shed_requests

    empty = simulate_cacheblend_slo([], kv_format="mla_fp8_ideal8x", policy="adaptive_rq")
    assert empty.total_requests == 0
    assert empty.goodput_pct == 0.0


def test_run_benchmark_markdown_contract() -> None:
    report = run_benchmark()
    headings = [line for line in report.splitlines() if line.startswith("#")]
    assert headings
    assert all(line.startswith("### ") for line in headings)
    assert not any(line.startswith("## ") for line in headings)
    assert "analytical simulation, not hardware measurement" in report.lower()
    assert "Spearman" in report
    assert "TRIGGER" in report
    assert "0.88x" in report
    assert "6.67x" in report
