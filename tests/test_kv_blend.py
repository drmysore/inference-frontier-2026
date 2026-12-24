"""Tests for CacheBlend / LMCache-style non-prefix KV reuse and analytical TTFT."""

from __future__ import annotations

import pytest
import torch

from inference_frontier.hw_sim import estimate_roofline
from inference_frontier.kv_blend import (
    compute_kv_deviation,
    create_toy_rag_model,
    estimate_blend_ttft,
    make_synthetic_rag_inputs,
    realign_rope,
    run_benchmark,
    run_blend_strategy,
)
from inference_frontier.mla_kv import apply_rope


@pytest.fixture(autouse=True)
def _single_thread() -> None:
    torch.set_num_threads(1)


def test_realign_rope_group_homomorphism_and_validation() -> None:
    torch.manual_seed(0)
    x = torch.randn(2, 4, 16, 16)
    src = torch.arange(16)
    dst_pos = torch.arange(64, 80)
    dst_neg = torch.arange(-10, 6)

    k_src = apply_rope(x, positions=src)
    k_dst_pos = apply_rope(x, positions=dst_pos)
    k_dst_neg = apply_rope(x, positions=dst_neg)

    assert torch.allclose(realign_rope(k_src, src, dst_pos), k_dst_pos, atol=1e-5)
    assert torch.allclose(realign_rope(k_src, src, dst_neg), k_dst_neg, atol=1e-5)
    assert torch.allclose(realign_rope(k_src, src, dst_pos).norm(dim=-1), x.norm(dim=-1), atol=1e-5)

    with pytest.raises(ValueError, match="must match"):
        realign_rope(k_src, src, torch.arange(8))
    with pytest.raises(ValueError, match="seq_len=16"):
        realign_rope(k_src, torch.arange(12), torch.arange(12))


def test_layer0_kv_exact_after_rope_realignment_and_prefix_doca_exact() -> None:
    model = create_toy_rag_model(n_layers=4, d_model=64, n_heads=4, seed=0)
    chunks, query = make_synthetic_rag_inputs(chunk_lens=(32, 32, 32), query_len=8, seed=10)
    n_ctx = 96
    x_all = torch.cat([*chunks, query], dim=1)

    with torch.no_grad():
        _, ref_caches, _ = model.forward_full(x_all)
    chunk_caches = model.precompute_chunk_caches(chunks)
    merged = model.concatenate_chunk_caches(chunk_caches, realign=True)

    # Layer 0 projections are token-wise, so RoPE re-alignment makes L0 KV exact.
    l0_dev = compute_kv_deviation(
        ref_caches[0].k[:, :, :n_ctx, :],
        ref_caches[0].v[:, :, :n_ctx, :],
        merged[0].k,
        merged[0].v,
        metric="l1",
    )
    assert float(l0_dev.max().item()) < 1e-5

    # Deeper layers: docA (exact prefix [0:32]) stays exact; docB/docC deviate.
    l1_dev = compute_kv_deviation(
        ref_caches[1].k[:, :, :n_ctx, :],
        ref_caches[1].v[:, :, :n_ctx, :],
        merged[1].k,
        merged[1].v,
        metric="l1",
    )
    assert float(l1_dev[:32].max().item()) < 1e-5
    assert float(l1_dev[32:].mean().item()) > 0.01


@pytest.mark.parametrize("strategy", ["full", "random", "boundary", "hkvd"])
def test_full_recompute_ratio_matches_reference(strategy: str) -> None:
    model = create_toy_rag_model(n_layers=4, d_model=64, n_heads=4, seed=1)
    chunks, query = make_synthetic_rag_inputs(chunk_lens=(24, 24, 24), query_len=8, seed=11)
    caches = model.precompute_chunk_caches(chunks)
    x_all = torch.cat([*chunks, query], dim=1)
    with torch.no_grad():
        ref = model.forward_full(x_all)

    res = run_blend_strategy(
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
    assert res.metrics.query_max_abs_err < 1e-4
    assert res.metrics.query_rel_l2_err < 1e-5
    assert res.metrics.final_kv_ctx_rel_l2_err < 1e-5


@pytest.mark.parametrize("strategy", ["random", "boundary", "hkvd"])
def test_zero_recompute_ratio_matches_naive(strategy: str) -> None:
    model = create_toy_rag_model(n_layers=4, d_model=64, n_heads=4, seed=2)
    chunks, query = make_synthetic_rag_inputs(chunk_lens=(24, 24, 24), query_len=8, seed=12)
    caches = model.precompute_chunk_caches(chunks)
    x_all = torch.cat([*chunks, query], dim=1)
    with torch.no_grad():
        ref = model.forward_full(x_all)

    naive = run_blend_strategy(model, chunks, query, "naive", chunk_caches=caches, ref_full=ref)
    res = run_blend_strategy(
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


def test_rope_realignment_reduces_naive_error() -> None:
    model = create_toy_rag_model(n_layers=4, d_model=64, n_heads=4, seed=0)
    chunks, query = make_synthetic_rag_inputs(chunk_lens=(64, 64, 64), query_len=16, seed=100)
    caches = model.precompute_chunk_caches(chunks)

    no_rerope = run_blend_strategy(model, chunks, query, "naive", realign=False, chunk_caches=caches)
    with_rerope = run_blend_strategy(model, chunks, query, "naive", realign=True, chunk_caches=caches)

    assert with_rerope.metrics.query_rel_l2_err < no_rerope.metrics.query_rel_l2_err * 0.6
    assert (
        with_rerope.metrics.final_attn_query_cos_sim
        > no_rerope.metrics.final_attn_query_cos_sim + 0.05
    )


def test_hkvd_skips_prefix_beats_random_and_free_l1_update_helps() -> None:
    hkvd_rels, rand_rels, hkvd_free_rels = [], [], []
    hkvd_attn_cos, rand_attn_cos = [], []
    hkvd_kv_rels, rand_kv_rels = [], []

    for seed in (0, 1, 2):
        model = create_toy_rag_model(n_layers=4, d_model=64, n_heads=4, seed=seed)
        chunks, query = make_synthetic_rag_inputs(
            chunk_lens=(64, 64, 64), query_len=16, seed=seed + 100, structured=True
        )
        caches = model.precompute_chunk_caches(chunks)
        x_all = torch.cat([*chunks, query], dim=1)
        with torch.no_grad():
            ref = model.forward_full(x_all)

        r_rand = run_blend_strategy(
            model, chunks, query, "random", recompute_ratio=0.15, seed=seed, chunk_caches=caches, ref_full=ref
        )
        r_hkvd = run_blend_strategy(
            model,
            chunks,
            query,
            "hkvd",
            recompute_ratio=0.15,
            check_layer=1,
            chunk_caches=caches,
            ref_full=ref,
            update_check_layer_all=False,
        )
        r_free = run_blend_strategy(
            model,
            chunks,
            query,
            "hkvd",
            recompute_ratio=0.15,
            check_layer=1,
            chunk_caches=caches,
            ref_full=ref,
            update_check_layer_all=True,
        )
        assert len(r_hkvd.selected_ctx_indices) == 29
        assert len(r_rand.selected_ctx_indices) == 29
        assert all(idx >= 64 for idx in r_hkvd.selected_ctx_indices)

        hkvd_rels.append(r_hkvd.metrics.query_rel_l2_err)
        rand_rels.append(r_rand.metrics.query_rel_l2_err)
        hkvd_free_rels.append(r_free.metrics.query_rel_l2_err)
        hkvd_attn_cos.append(r_hkvd.metrics.final_attn_query_cos_sim)
        rand_attn_cos.append(r_rand.metrics.final_attn_query_cos_sim)
        hkvd_kv_rels.append(r_hkvd.metrics.final_kv_ctx_rel_l2_err)
        rand_kv_rels.append(r_rand.metrics.final_kv_ctx_rel_l2_err)

    assert sum(hkvd_rels) < sum(rand_rels)
    assert sum(hkvd_free_rels) < sum(hkvd_rels)
    assert sum(hkvd_attn_cos) > sum(rand_attn_cos)
    assert sum(hkvd_kv_rels) < sum(rand_kv_rels)


def test_estimate_blend_ttft_invariants_and_hw_sim_alignment() -> None:
    roof = estimate_roofline("llama3_70b", "h200", precision="fp8", batch_size=1, seq_len=25088)
    full = estimate_blend_ttft(
        1.0,
        model="llama3_70b",
        hw="h200",
        precision="fp8",
        storage_tier="hbm",
        num_ctx_tokens=24576,
        num_query_tokens=512,
        include_check_overhead=False,
    )
    assert full.full_ttft_ms == pytest.approx(roof.ttft_ms, rel=1e-6)
    assert full.speedup_pipelined == pytest.approx(1.0, rel=1e-6)
    assert full.simulation_tag == "analytical_simulation_not_hardware_measurement"

    hbm = estimate_blend_ttft(0.05, "llama3_70b", "h200", "fp8", "hbm", 24576, 512)
    ram = estimate_blend_ttft(0.05, "llama3_70b", "h200", "fp8", "ram", 24576, 512)
    nvme = estimate_blend_ttft(0.05, "llama3_70b", "h200", "fp8", "nvme", 24576, 512)
    nvme_25 = estimate_blend_ttft(0.25, "llama3_70b", "h200", "fp8", "nvme", 24576, 512)

    assert hbm.kv_fetch_ms == 0.0
    assert hbm.kv_fetch_ms < ram.kv_fetch_ms < nvme.kv_fetch_ms
    assert ram.pipeline_hides_fetch
    assert nvme.pipeline_hides_compute
    assert nvme.ttft_pipelined_ms < nvme.ttft_serialized_ms
    assert nvme_25.compute_ms > nvme.compute_ms

    with pytest.raises(ValueError, match="recompute_ratio"):
        estimate_blend_ttft(1.5)
    with pytest.raises(ValueError, match="storage_tier"):
        estimate_blend_ttft(0.1, storage_tier="s3")  # type: ignore[arg-type]


def test_run_benchmark_markdown_output() -> None:
    out = run_benchmark(ratios=(0.05, 0.15), seeds=(0,))
    assert "analytical simulation, not hardware measurement" in out
    assert "Full recompute (exact)" in out
    assert "Naive concat (no re-RoPE)" in out
    assert "Random (15%)" in out
    assert "Boundary/EPIC (15%)" in out
    assert "CacheBlend HKVD (15%)" in out
    assert "Final-KV Rel L2" in out
    assert "NVME" in out
