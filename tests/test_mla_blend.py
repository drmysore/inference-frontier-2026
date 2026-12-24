"""Tests for CacheBlend HKVD selective recompute on compressed MLA latent caches."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from inference_frontier.fp8_kv import DEFAULT_KV_GEOMETRY, compute_kv_storage_stats
from inference_frontier.hw_sim import HARDWARE_PRESETS
from inference_frontier.kv_blend import compute_kv_deviation, make_synthetic_rag_inputs
from inference_frontier.mla_blend import (
    MLALayerCache,
    _compute_decompressed_kv_deviation,
    analyze_io_compute_crossover,
    average_ranks,
    compute_latent_deviation,
    create_toy_mla_rag_model,
    estimate_mla_blend_ttft,
    realign_mla_cache,
    run_benchmark,
    run_mla_blend_strategy,
    spearman_rho,
)
from inference_frontier.mla_kv import apply_rope


@pytest.fixture(autouse=True)
def _single_thread() -> None:
    torch.set_num_threads(1)


def test_mla_rag_block_matches_decompressed_and_full_partial() -> None:
    model = create_toy_mla_rag_model(n_layers=2, d_model=64, n_heads=4, seed=0)
    blk = model.layers[0]
    torch.manual_seed(7)
    x = torch.randn(1, 20, 64)
    pos = torch.arange(20)

    with torch.no_grad():
        normed = blk.attn_norm(x)
        ref_attn = blk.attn.forward_decompressed(normed, positions=pos)
        out_full, cache, attn_proj = blk.forward_full(x, positions=pos)

        all_idx = torch.arange(20)
        zeros_c = torch.zeros_like(cache.c_kv)
        zeros_r = torch.zeros_like(cache.k_r)
        out_part, c_upd, r_upd, attn_part = blk.forward_partial(
            x, all_idx, zeros_c, zeros_r, pos, update_kv=True
        )

    assert torch.allclose(attn_proj, ref_attn, atol=1e-5)
    assert torch.allclose(out_part, out_full, atol=1e-5)
    assert torch.allclose(attn_part, attn_proj, atol=1e-5)
    assert torch.allclose(c_upd, cache.c_kv, atol=1e-5)
    assert torch.allclose(r_upd, cache.k_r, atol=1e-5)


def test_realign_mla_cache_kr_only_vs_none_and_corrupt() -> None:
    torch.manual_seed(0)
    c_kv = torch.randn(1, 16, 16)
    k_raw = torch.randn(1, 16, 8)
    src = torch.arange(16)
    dst = torch.arange(48, 64)
    k_src = apply_rope(k_raw, positions=src)
    k_dst = apply_rope(k_raw, positions=dst)
    cache = MLALayerCache(c_kv=c_kv, k_r=k_src, positions=src)

    aligned_kr = realign_mla_cache(cache, dst, realign_mode="kr_only")
    assert torch.equal(aligned_kr.c_kv, c_kv)
    assert torch.allclose(aligned_kr.k_r, k_dst, atol=1e-5)
    assert torch.allclose(aligned_kr.k_r.norm(dim=-1), k_raw.norm(dim=-1), atol=1e-5)

    aligned_none = realign_mla_cache(cache, dst, realign_mode="none")
    assert torch.equal(aligned_none.c_kv, c_kv)
    assert torch.equal(aligned_none.k_r, k_src)

    aligned_corrupt = realign_mla_cache(cache, dst, realign_mode="both_corrupt")
    assert not torch.allclose(aligned_corrupt.c_kv, c_kv, atol=1e-3)
    assert torch.allclose(aligned_corrupt.k_r, k_dst, atol=1e-5)

    with pytest.raises(ValueError, match="Unsupported realign_mode"):
        realign_mla_cache(cache, dst, realign_mode="invalid")  # type: ignore[arg-type]


def test_average_ranks_and_spearman_rho() -> None:
    vals = torch.tensor([10.0, 20.0, 20.0, 30.0])
    assert torch.allclose(
        average_ranks(vals), torch.tensor([1.0, 2.5, 2.5, 4.0], dtype=torch.float64)
    )
    a = torch.tensor([0.1, 0.5, 0.5, 2.0, 10.0])
    b = a.pow(3) + 1.0
    assert spearman_rho(a, b) == pytest.approx(1.0, abs=1e-12)
    assert spearman_rho(a, -b) == pytest.approx(-1.0, abs=1e-12)
    assert spearman_rho(torch.ones(4), torch.ones(4)) == pytest.approx(1.0)
    assert spearman_rho(torch.ones(4), torch.arange(4.0)) == pytest.approx(0.0)

    with pytest.raises(ValueError, match="Expected 1D tensor"):
        average_ranks(torch.zeros(2, 2))
    with pytest.raises(ValueError, match="matching 1D tensors"):
        spearman_rho(torch.zeros(3), torch.zeros(4))


def test_deviation_helpers_modes_and_unequal_dims() -> None:
    torch.manual_seed(1)
    c1, c2 = torch.randn(1, 8, 16), torch.randn(1, 8, 16)
    r1, r2 = torch.randn(1, 8, 8), torch.randn(1, 8, 8)
    for mode in ("latent_sum", "latent_concat", "c_kv_only"):
        for metric in ("l1", "l2"):
            s = compute_latent_deviation(c1, r1, c2, r2, metric=metric, score_mode=mode)  # type: ignore[arg-type]
            assert s.shape == (8,)
            assert torch.all(s > 0)

    # Equal-dim K and V must match kv_blend.compute_kv_deviation identically.
    k1, k2 = torch.randn(1, 4, 8, 16), torch.randn(1, 4, 8, 16)
    v1, v2 = torch.randn(1, 4, 8, 16), torch.randn(1, 4, 8, 16)
    for metric in ("l1", "l2"):
        assert torch.allclose(
            _compute_decompressed_kv_deviation(k1, v1, k2, v2, metric=metric),  # type: ignore[arg-type]
            compute_kv_deviation(k1, v1, k2, v2, metric=metric),  # type: ignore[arg-type]
        )

    # Unequal-dim K (24) vs V (16) works cleanly for both L1 and L2.
    k1_u, k2_u = torch.randn(1, 4, 8, 24), torch.randn(1, 4, 8, 24)
    assert _compute_decompressed_kv_deviation(k1_u, v1, k2_u, v2, metric="l1").shape == (8,)
    assert _compute_decompressed_kv_deviation(k1_u, v1, k2_u, v2, metric="l2").shape == (8,)

    with pytest.raises(ValueError, match="shapes must match"):
        compute_latent_deviation(c1, r1, c2[:, :4, :], r2)
    with pytest.raises(ValueError, match="Unsupported score_mode"):
        compute_latent_deviation(c1, r1, c2, r2, score_mode="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Unsupported deviation metric"):
        compute_latent_deviation(c1, r1, c2, r2, metric="linf")  # type: ignore[arg-type]


def test_layer0_exact_after_kr_only_rerope_and_prefix_doca_exact() -> None:
    model = create_toy_mla_rag_model(n_layers=4, d_model=64, n_heads=4, seed=0)
    chunks, query = make_synthetic_rag_inputs(chunk_lens=(32, 32, 32), query_len=8, seed=10)
    x_all = torch.cat([*chunks, query], dim=1)

    with torch.no_grad():
        _, ref_caches, _ = model.forward_full(x_all)
    chunk_caches = model.precompute_chunk_caches(chunks)
    merged = model.concatenate_chunk_caches(chunk_caches, realign_mode="kr_only")

    l0_dev = compute_latent_deviation(
        ref_caches[0].c_kv[:, :96, :],
        ref_caches[0].k_r[:, :96, :],
        merged[0].c_kv,
        merged[0].k_r,
        metric="l1",
    )
    assert float(l0_dev.max().item()) < 1e-5

    l1_dev = compute_latent_deviation(
        ref_caches[1].c_kv[:, :96, :],
        ref_caches[1].k_r[:, :96, :],
        merged[1].c_kv,
        merged[1].k_r,
        metric="l1",
    )
    assert float(l1_dev[:32].max().item()) < 1e-5
    assert float(l1_dev[32:].mean().item()) > 0.01


def test_rope_modes_kr_only_beats_none_and_both_corrupt() -> None:
    model = create_toy_mla_rag_model(n_layers=4, d_model=64, n_heads=4, seed=0)
    chunks, query = make_synthetic_rag_inputs(chunk_lens=(64, 64, 64), query_len=16, seed=100)
    caches = model.precompute_chunk_caches(chunks)

    none_res = run_mla_blend_strategy(
        model, chunks, query, "naive", realign_mode="none", chunk_caches=caches
    )
    kr_res = run_mla_blend_strategy(
        model, chunks, query, "naive", realign_mode="kr_only", chunk_caches=caches
    )
    bad_res = run_mla_blend_strategy(
        model, chunks, query, "naive", realign_mode="both_corrupt", chunk_caches=caches
    )

    assert kr_res.metrics.query_rel_l2_err < none_res.metrics.query_rel_l2_err * 0.5
    assert kr_res.metrics.final_kv_ctx_rel_l2_err < none_res.metrics.final_kv_ctx_rel_l2_err * 0.3
    assert bad_res.final_c_kv_rel_l2_err > 0.5
    assert bad_res.metrics.query_rel_l2_err > none_res.metrics.query_rel_l2_err


@pytest.mark.parametrize(
    "strategy", ["full", "random", "boundary", "hkvd_latent", "hkvd_decompressed"]
)
def test_full_recompute_ratio_matches_reference(strategy: str) -> None:
    model = create_toy_mla_rag_model(n_layers=4, d_model=64, n_heads=4, seed=1)
    chunks, query = make_synthetic_rag_inputs(chunk_lens=(24, 24, 24), query_len=8, seed=11)
    caches = model.precompute_chunk_caches(chunks)
    x_all = torch.cat([*chunks, query], dim=1)
    with torch.no_grad():
        ref = model.forward_full(x_all)

    res = run_mla_blend_strategy(
        model,
        chunks,
        query,
        strategy=strategy,  # type: ignore[arg-type]
        recompute_ratio=1.0,
        chunk_caches=caches,
        ref_full=ref,
    )
    assert res.recompute_ratio_actual == pytest.approx(1.0)
    assert res.metrics.query_cos_sim == pytest.approx(1.0, abs=1e-5)
    assert res.metrics.query_rel_l2_err < 1e-5
    assert res.metrics.final_kv_ctx_rel_l2_err < 1e-5
    assert res.final_c_kv_rel_l2_err < 1e-5


@pytest.mark.parametrize("strategy", ["random", "boundary", "hkvd_latent", "hkvd_decompressed"])
def test_zero_recompute_ratio_matches_naive(strategy: str) -> None:
    model = create_toy_mla_rag_model(n_layers=4, d_model=64, n_heads=4, seed=2)
    chunks, query = make_synthetic_rag_inputs(chunk_lens=(24, 24, 24), query_len=8, seed=12)
    caches = model.precompute_chunk_caches(chunks)
    x_all = torch.cat([*chunks, query], dim=1)
    with torch.no_grad():
        ref = model.forward_full(x_all)

    naive = run_mla_blend_strategy(model, chunks, query, "naive", chunk_caches=caches, ref_full=ref)
    res = run_mla_blend_strategy(
        model,
        chunks,
        query,
        strategy=strategy,  # type: ignore[arg-type]
        recompute_ratio=0.0,
        chunk_caches=caches,
        ref_full=ref,
        update_check_layer_all=False,
    )
    assert res.recompute_ratio_actual == 0.0
    assert res.metrics.query_rel_l2_err == pytest.approx(naive.metrics.query_rel_l2_err, abs=1e-5)
    assert res.metrics.final_kv_ctx_rel_l2_err == pytest.approx(
        naive.metrics.final_kv_ctx_rel_l2_err, abs=1e-5
    )


def test_hkvd_latent_spearman_beats_random_and_free_l1_helps() -> None:
    lat_q_rel, rand_q_rel, free_q_rel = [], [], []
    lat_attn_cos, rand_attn_cos = [], []
    lat_kv_rel, rand_kv_rel = [], []
    lat_c_rel, rand_c_rel = [], []
    rhos_np, overlaps = [], []

    for seed in (0, 1, 2):
        model = create_toy_mla_rag_model(n_layers=4, d_model=64, n_heads=4, seed=seed)
        chunks, query = make_synthetic_rag_inputs(
            chunk_lens=(64, 64, 64), query_len=16, seed=seed + 100, structured=True
        )
        caches = model.precompute_chunk_caches(chunks)
        x_all = torch.cat([*chunks, query], dim=1)
        with torch.no_grad():
            ref = model.forward_full(x_all)

        r_rand = run_mla_blend_strategy(
            model, chunks, query, "random", recompute_ratio=0.15, seed=seed, chunk_caches=caches, ref_full=ref
        )
        r_lat = run_mla_blend_strategy(
            model,
            chunks,
            query,
            "hkvd_latent",
            recompute_ratio=0.15,
            check_layer=1,
            chunk_caches=caches,
            ref_full=ref,
            update_check_layer_all=False,
        )
        r_free = run_mla_blend_strategy(
            model,
            chunks,
            query,
            "hkvd_latent",
            recompute_ratio=0.15,
            check_layer=1,
            chunk_caches=caches,
            ref_full=ref,
            update_check_layer_all=True,
        )

        assert len(r_lat.selected_ctx_indices) == 29
        assert all(idx >= 64 for idx in r_lat.selected_ctx_indices)
        assert r_lat.latent_vs_decomp_spearman_non_prefix is not None
        assert r_lat.latent_vs_decomp_topk_overlap is not None
        rhos_np.append(r_lat.latent_vs_decomp_spearman_non_prefix)
        overlaps.append(r_lat.latent_vs_decomp_topk_overlap)

        lat_q_rel.append(r_lat.metrics.query_rel_l2_err)
        rand_q_rel.append(r_rand.metrics.query_rel_l2_err)
        free_q_rel.append(r_free.metrics.query_rel_l2_err)
        lat_attn_cos.append(r_lat.metrics.final_attn_query_cos_sim)
        rand_attn_cos.append(r_rand.metrics.final_attn_query_cos_sim)
        lat_kv_rel.append(r_lat.metrics.final_kv_ctx_rel_l2_err)
        rand_kv_rel.append(r_rand.metrics.final_kv_ctx_rel_l2_err)
        lat_c_rel.append(r_lat.final_c_kv_rel_l2_err)
        rand_c_rel.append(r_rand.final_c_kv_rel_l2_err)

    assert sum(rhos_np) / len(rhos_np) > 0.90
    assert sum(overlaps) / len(overlaps) >= 0.80
    assert sum(lat_q_rel) < sum(rand_q_rel)
    assert sum(free_q_rel) < sum(lat_q_rel)
    assert sum(lat_attn_cos) > sum(rand_attn_cos)
    assert sum(lat_kv_rel) < sum(rand_kv_rel)
    assert sum(lat_c_rel) < sum(rand_c_rel)


def test_fp8_latent_cache_blending_ablation() -> None:
    model = create_toy_mla_rag_model(n_layers=4, d_model=64, n_heads=4, seed=0)
    chunks, query = make_synthetic_rag_inputs(chunk_lens=(64, 64, 64), query_len=16, seed=100)
    caches = model.precompute_chunk_caches(chunks)
    x_all = torch.cat([*chunks, query], dim=1)
    with torch.no_grad():
        ref = model.forward_full(x_all)

    e4 = run_mla_blend_strategy(
        model, chunks, query, "hkvd_latent", recompute_ratio=0.15,
        chunk_caches=caches, ref_full=ref, cache_fp8_fmt="e4m3",
    )
    e4_kr16 = run_mla_blend_strategy(
        model, chunks, query, "hkvd_latent", recompute_ratio=0.15,
        chunk_caches=caches, ref_full=ref, cache_fp8_fmt="e4m3", cache_kr_fp16=True,
    )
    e5 = run_mla_blend_strategy(
        model, chunks, query, "hkvd_latent", recompute_ratio=0.15,
        chunk_caches=caches, ref_full=ref, cache_fp8_fmt="e5m2",
    )
    e4_free = run_mla_blend_strategy(
        model, chunks, query, "hkvd_latent", recompute_ratio=0.15,
        chunk_caches=caches, ref_full=ref, cache_fp8_fmt="e4m3", update_check_layer_all=True,
    )

    assert e4.metrics.final_kv_ctx_rel_l2_err < e5.metrics.final_kv_ctx_rel_l2_err
    assert e4_kr16.metrics.final_kv_ctx_rel_l2_err < e4.metrics.final_kv_ctx_rel_l2_err
    assert e4_free.metrics.query_rel_l2_err < e4.metrics.query_rel_l2_err


def test_estimate_mla_blend_ttft_alignment_and_validation() -> None:
    for scheme in ("gqa_fp16", "mla_fp16", "mla_fp8_e4m3"):
        st = compute_kv_storage_stats(24576, scheme, scale_mode="per_token_head", geom=DEFAULT_KV_GEOMETRY)
        res = estimate_mla_blend_ttft(0.15, scheme=scheme, storage_tier="nvme", num_ctx_tokens=24576)
        assert res.cached_kv_gb == pytest.approx(st["total_bytes"] / 1e9, rel=1e-9)
        assert res.simulation_tag == "analytical_simulation_not_hardware_measurement"

    gqa = estimate_mla_blend_ttft(0.15, scheme="gqa_fp16", storage_tier="nvme", num_ctx_tokens=24576)
    mla16 = estimate_mla_blend_ttft(0.15, scheme="mla_fp16", storage_tier="nvme", num_ctx_tokens=24576)
    mla8 = estimate_mla_blend_ttft(0.15, scheme="mla_fp8_e4m3", storage_tier="nvme", num_ctx_tokens=24576)
    mla8_dec = estimate_mla_blend_ttft(
        0.15, scheme="mla_fp8_e4m3", storage_tier="nvme", num_ctx_tokens=24576, check_score_mode="decompressed"
    )
    hbm = estimate_mla_blend_ttft(0.15, scheme="mla_fp8_e4m3", storage_tier="hbm", num_ctx_tokens=24576)
    ram = estimate_mla_blend_ttft(0.15, scheme="mla_fp8_e4m3", storage_tier="ram", num_ctx_tokens=24576)
    full = estimate_mla_blend_ttft(
        1.0, scheme="mla_fp8_e4m3", storage_tier="hbm", num_ctx_tokens=24576, include_check_overhead=False
    )

    assert gqa.kv_fetch_ms > mla16.kv_fetch_ms > mla8.kv_fetch_ms
    assert hbm.kv_fetch_ms == 0.0
    assert hbm.bound_regime == "compute_only"
    assert ram.kv_fetch_ms < mla8.kv_fetch_ms
    assert mla8_dec.check_kv_proj_ms > mla8.check_kv_proj_ms
    assert gqa.check_kv_proj_ms > mla8.check_kv_proj_ms
    assert full.speedup_pipelined == pytest.approx(1.0, rel=1e-9)

    with pytest.raises(ValueError, match="must match geom.n_layers"):
        estimate_mla_blend_ttft(0.15, model="llama3_70b")
    with pytest.raises(ValueError, match="Unsupported scheme"):
        estimate_mla_blend_ttft(0.15, scheme="gqa_fp4")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="recompute_ratio"):
        estimate_mla_blend_ttft(1.2)
    with pytest.raises(ValueError, match="storage_tier"):
        estimate_mla_blend_ttft(0.15, storage_tier="s3")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="check_score_mode"):
        estimate_mla_blend_ttft(0.15, check_score_mode="hybrid")  # type: ignore[arg-type]


def test_crossover_analysis_exactness_and_nvme_flip() -> None:
    cx_gqa = analyze_io_compute_crossover("gqa_fp16", "nvme", num_ctx_tokens=24576, reference_ratio=0.15)
    cx_mla16 = analyze_io_compute_crossover("mla_fp16", "nvme", num_ctx_tokens=24576, reference_ratio=0.15)
    cx_mla8 = analyze_io_compute_crossover("mla_fp8_e4m3", "nvme", num_ctx_tokens=24576, reference_ratio=0.15)

    assert cx_gqa.bound_at_ref == "io_bound"
    assert cx_mla16.bound_at_ref == "recompute_bound"
    assert cx_mla8.bound_at_ref == "recompute_bound"
    assert cx_gqa.crossover_recompute_ratio is not None
    assert cx_mla16.crossover_recompute_ratio is not None
    assert cx_mla8.crossover_recompute_ratio is not None
    assert cx_gqa.crossover_recompute_ratio > cx_mla16.crossover_recompute_ratio > cx_mla8.crossover_recompute_ratio

    # Verify solved crossover ratio r* and raw bandwidth BW* are exact roots.
    for cx in (cx_gqa, cx_mla16, cx_mla8):
        assert cx.crossover_recompute_ratio is not None
        at_r = estimate_mla_blend_ttft(
            cx.crossover_recompute_ratio, scheme=cx.scheme, storage_tier="nvme", num_ctx_tokens=24576
        )
        assert at_r.compute_ms == pytest.approx(at_r.kv_fetch_ms, rel=1e-5)

        h_custom = replace(HARDWARE_PRESETS["h200"], nvme_bw_gbs=cx.crossover_raw_bw_gbs)
        at_bw = estimate_mla_blend_ttft(
            cx.reference_ratio, scheme=cx.scheme, storage_tier="nvme", num_ctx_tokens=24576, hw=h_custom
        )
        assert at_bw.kv_fetch_ms == pytest.approx(at_bw.compute_ms, rel=1e-5)


def test_run_benchmark_markdown_contract() -> None:
    out = run_benchmark(ratios=(0.05, 0.15), seeds=(0,), contexts=(16384, 24576, 65536))
    for line in out.splitlines():
        assert not line.startswith("# "), f"Unexpected H1 heading: {line}"
        assert not line.startswith("## "), f"Unexpected H2 heading: {line}"
    assert "### MLA CacheBlend:" in out
    assert "analytical simulation, not hardware measurement" in out
    assert "Spearman rho" in out
    assert "HKVD-Latent + free L1 update" in out
    assert "MLA-FP8-E4M3" in out
    assert "Crossover r*" in out
    for ctx in ("16K", "24K", "64K"):
        assert f"| {ctx} |" in out
