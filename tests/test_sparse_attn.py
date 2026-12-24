"""Tests for NSA/DSA sparse attention implementations and analytical decode cost model."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from inference_frontier.sparse_attn import (
    DECODE_COST_SPECS,
    LightningIndexer,
    dense_causal_attention,
    dsa_lightning_indexer_attention,
    estimate_decode_kv_costs,
    evaluate_sparse_methods,
    make_synthetic_needle_task,
    nsa_sparse_attention,
    run_benchmark,
    sliding_window_sink_attention,
)

torch.set_num_threads(1)


def test_dense_causal_matches_pytorch_sdpa_and_gqa() -> None:
    torch.manual_seed(0)
    q = torch.randn(2, 4, 24, 32)
    k = torch.randn(2, 2, 24, 32)
    v = torch.randn(2, 2, 24, 32)

    out = dense_causal_attention(q, k, v)
    k_rep = k.repeat_interleave(2, dim=1)
    v_rep = v.repeat_interleave(2, dim=1)
    ref = F.scaled_dot_product_attention(q, k_rep, v_rep, is_causal=True)

    assert out.shape == ref.shape
    assert torch.allclose(out, ref, atol=1e-5)


def test_all_methods_are_strictly_causal() -> None:
    torch.manual_seed(7)
    q1 = torch.randn(1, 4, 48, 32)
    k1 = torch.randn(1, 1, 48, 32)
    v1 = torch.randn(1, 1, 48, 32)

    q2, k2, v2 = q1.clone(), k1.clone(), v1.clone()
    q2[:, :, 20:, :] = torch.randn_like(q2[:, :, 20:, :])
    k2[:, :, 20:, :] = torch.randn_like(k2[:, :, 20:, :])
    v2[:, :, 20:, :] = torch.randn_like(v2[:, :, 20:, :])

    assert torch.allclose(
        dense_causal_attention(q1, k1, v1)[:, :, :20, :],
        dense_causal_attention(q2, k2, v2)[:, :, :20, :],
        atol=1e-6,
    )
    assert torch.allclose(
        sliding_window_sink_attention(q1, k1, v1, num_sinks=2, window_size=8)[:, :, :20, :],
        sliding_window_sink_attention(q2, k2, v2, num_sinks=2, window_size=8)[:, :, :20, :],
        atol=1e-6,
    )
    assert torch.allclose(
        nsa_sparse_attention(
            q1, k1, v1, block_size=8, compress_stride=4, select_block_size=8,
            num_select_blocks=1, window_size=8,
        )[:, :, :20, :],
        nsa_sparse_attention(
            q2, k2, v2, block_size=8, compress_stride=4, select_block_size=8,
            num_select_blocks=1, window_size=8,
        )[:, :, :20, :],
        atol=1e-5,
    )
    assert torch.allclose(
        dsa_lightning_indexer_attention(q1, k1, v1, top_k=12, index_dim=16, seed=3)[:, :, :20, :],
        dsa_lightning_indexer_attention(q2, k2, v2, top_k=12, index_dim=16, seed=3)[:, :, :20, :],
        atol=1e-6,
    )


def test_full_budget_reduces_to_dense() -> None:
    torch.manual_seed(11)
    q = torch.randn(1, 4, 1, 32)
    k = torch.randn(1, 1, 40, 32)
    v = torch.randn(1, 1, 40, 32)
    ref = dense_causal_attention(q, k, v)

    sw = sliding_window_sink_attention(q, k, v, num_sinks=4, window_size=40)
    nsa = nsa_sparse_attention(q, k, v, block_size=8, compress_stride=8, window_size=40)
    dsa = dsa_lightning_indexer_attention(q, k, v, top_k=40, index_dim=16)

    assert torch.allclose(sw, ref, atol=1e-6)
    assert torch.allclose(nsa, ref, atol=1e-6)
    assert torch.allclose(dsa, ref, atol=1e-6)


def test_budget_and_indexer_invariants() -> None:
    q, k, v, _ = make_synthetic_needle_task(seq_len=128, task="single_needle", seed=4)

    _, sw_mask = sliding_window_sink_attention(q, k, v, num_sinks=4, window_size=28, return_mask=True)
    assert sw_mask.sum(dim=-1).eq(32).all()
    assert sw_mask[:, :, :, :4].all()

    _, nsa_meta = nsa_sparse_attention(
        q, k, v, block_size=16, compress_stride=16, select_block_size=16,
        num_select_blocks=2, window_size=16, return_metadata=True,
    )
    assert nsa_meta["raw_kv_tokens_read"] == 48
    assert nsa_meta["compressed_tokens_read"] == 7  # (128 - 16) // 16 = 7
    fine_mask = nsa_meta["fine_mask"]
    assert isinstance(fine_mask, torch.Tensor)
    assert fine_mask.sum(dim=-1).eq(48).all()

    _, dsa_meta = dsa_lightning_indexer_attention(
        q, k, v, top_k=32, index_dim=16, seed=9, return_metadata=True
    )
    sel_mask = dsa_meta["selected_mask"]
    assert isinstance(sel_mask, torch.Tensor)
    assert dsa_meta["raw_kv_tokens_read"] == 32
    assert dsa_meta["indexer_tokens_scanned"] == 128
    assert sel_mask.sum(dim=-1).eq(32).all()

    idx_mod = LightningIndexer(d_model=32, n_index_heads=4, index_dim=16)
    qh = torch.randn(1, 3, 32)
    kh = torch.randn(1, 20, 32)
    q_pos = torch.tensor([5, 10, 19])
    scores = idx_mod(qh, kh, q_positions=q_pos)
    assert torch.isneginf(scores[0, 0, 6:]).all()
    top = idx_mod.select_topk(scores, top_k=4)
    assert top.shape == (1, 3, 4)
    assert torch.equal(top, top.sort(dim=-1).values)
    assert (top[0, 0] <= 5).all()


def test_needle_recall_and_determinism() -> None:
    r1 = evaluate_sparse_methods(
        seq_lens=(512,), budgets=(64, 256), tasks=("single_needle",), num_trials=3
    )
    r2 = evaluate_sparse_methods(
        seq_lens=(512,), budgets=(64, 256), tasks=("single_needle",), num_trials=3
    )
    assert r1 == r2

    by_key = {(r.budget, r.method): r for r in r1}
    assert by_key[(64, "sliding_sink")].needle_hit_rate == 0.0
    assert by_key[(64, "dsa_indexer")].needle_hit_rate == 1.0
    assert by_key[(64, "dsa_indexer")].cosine_similarity > 0.99
    assert (
        by_key[(64, "dsa_indexer")].mass_recall
        > by_key[(64, "sliding_sink")].mass_recall + 0.5
    )
    assert by_key[(256, "nsa")].needle_hit_rate > by_key[(256, "sliding_sink")].needle_hit_rate
    assert by_key[(256, "nsa")].mass_recall >= by_key[(64, "nsa")].mass_recall


def test_analytical_decode_cost_model_invariants() -> None:
    mla_rows = estimate_decode_kv_costs(
        seq_lens=(8192, 32768, 131072, 1048576),
        hw_keys=("gb200_nvl72_gpu", "h200"),
        model_key="deepseek_v3_2_mla_fp8",
    )
    by_mla = {(r.hardware_key, r.seq_len, r.method): r for r in mla_rows}
    assert all(r.simulation_tag == "analytical_simulation" for r in mla_rows)

    d_8k = by_mla[("gb200_nvl72_gpu", 8192, "dense")]
    d_1m = by_mla[("gb200_nvl72_gpu", 1048576, "dense")]
    assert d_1m.bytes_read_per_step_gb / d_8k.bytes_read_per_step_gb == pytest.approx(128.0)

    sw_8k = by_mla[("gb200_nvl72_gpu", 8192, "sliding_sink")]
    sw_1m = by_mla[("gb200_nvl72_gpu", 1048576, "sliding_sink")]
    assert sw_8k.bytes_read_per_step_gb == pytest.approx(sw_1m.bytes_read_per_step_gb)

    nsa_1m = by_mla[("gb200_nvl72_gpu", 1048576, "nsa")]
    dsa_1m = by_mla[("gb200_nvl72_gpu", 1048576, "dsa_indexer")]
    assert nsa_1m.bytes_read_per_step_gb < dsa_1m.bytes_read_per_step_gb < d_1m.bytes_read_per_step_gb
    mla_spec = DECODE_COST_SPECS["deepseek_v3_2_mla_fp8"]
    assert dsa_1m.reduction_vs_dense < (
        mla_spec.main_kv_bytes_per_tok_layer / mla_spec.indexer_bytes_per_tok_layer
    )

    h200_1m = by_mla[("h200", 1048576, "dense")]
    assert h200_1m.hbm_time_ms / d_1m.hbm_time_ms == pytest.approx(8000.0 / 4800.0)

    gqa_rows = estimate_decode_kv_costs(
        seq_lens=(1048576,),
        hw_keys=("gb200_nvl72_gpu", "h200"),
        model_key="llama3_70b_gqa8_fp8",
    )
    by_gqa = {(r.hardware_key, r.method): r for r in gqa_rows}
    assert by_gqa[("gb200_nvl72_gpu", "dense")].fits_kv_in_hbm is True
    assert by_gqa[("h200", "dense")].fits_kv_in_hbm is False


def test_validation_errors() -> None:
    q = torch.randn(1, 4, 8, 16)
    k = torch.randn(1, 3, 8, 16)
    v = torch.randn(1, 3, 8, 16)
    with pytest.raises(ValueError, match="divisible"):
        dense_causal_attention(q, k, v)

    k_ok = torch.randn(1, 1, 8, 16)
    v_ok = torch.randn(1, 1, 8, 16)
    with pytest.raises(ValueError, match="cannot exceed"):
        dense_causal_attention(torch.randn(1, 4, 10, 16), k_ok, v_ok)
    with pytest.raises(ValueError, match="combine_mode"):
        nsa_sparse_attention(q, k_ok, v_ok, combine_mode="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=">= 1"):
        dsa_lightning_indexer_attention(q, k_ok, v_ok, top_k=0)


def test_run_benchmark_markdown_output() -> None:
    out = run_benchmark()
    assert "Analytical simulation, not hardware measurement" in out
    assert "single_needle" in out and "multi_needle" in out
    for ctx in ("8K", "32K", "128K", "1M"):
        assert f"| {ctx} |" in out
