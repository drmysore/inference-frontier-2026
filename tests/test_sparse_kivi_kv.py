"""Tests for Wave-2 composite module sparse_kivi_kv (Idea 9)."""

from __future__ import annotations

import pytest
import torch

from inference_frontier.sparse_kivi_kv import (
    GuardrailConfig,
    estimate_joint_kv_costs,
    evaluate_indexer_precision_ablation,
    evaluate_joint_methods,
    evaluate_residual_ablation,
    evaluate_rope_and_mla_ablation,
    indexer_bytes_per_tok_layer,
    make_dense_32fact_task,
    quantize_dequantize_kivi_guarded,
    quantize_indexer_keys,
    run_benchmark,
    sparse_kivi_attention,
    spearman_rank_correlation,
)

torch.set_num_threads(1)


def test_spearman_rank_correlation_exact_and_ties() -> None:
    x = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])
    y = torch.tensor([10.0, 20.0, 30.0, 40.0, 50.0])
    assert spearman_rank_correlation(x, y) == pytest.approx(1.0)
    assert spearman_rank_correlation(x, -y) == pytest.approx(-1.0)

    # Tied values at the bottom (e.g., ReLU zeros / masked -inf) must remain exact.
    t1 = torch.tensor([0.0, 0.0, 1.0, 2.0])
    t2 = torch.tensor([0.0, 0.0, 2.0, 1.0])
    # Ranks t1: [1.5, 1.5, 3, 4], mean=2.5, d=[-1,-1,0.5,1.5], norm^2=4.5
    # Ranks t2: [1.5, 1.5, 4, 3], d=[-1,-1,1.5,0.5], dot=3.5 -> 3.5 / 4.5
    assert spearman_rank_correlation(t1, t2) == pytest.approx(3.5 / 4.5)

    # Constant input returns 0.0 without NaN; -inf sentinels tie at bottom.
    assert spearman_rank_correlation(torch.ones(4), x[:4]) == 0.0
    m1 = torch.tensor([float("-inf"), float("-inf"), 1.0, 3.0])
    m2 = torch.tensor([float("-inf"), float("-inf"), 2.0, 4.0])
    assert spearman_rank_correlation(m1, m2) == pytest.approx(1.0)


def test_guarded_kivi_preserves_sinks_and_residual_fp16() -> None:
    torch.manual_seed(0)
    k = torch.randn(1, 1, 200, 64)
    v = torch.randn(1, 1, 200, 64)
    k_hat, v_hat = quantize_dequantize_kivi_guarded(
        k, v, bits=2, group_size=64, num_sinks=4, residual_window=32
    )
    assert torch.allclose(k_hat[:, :, :4, :], k[:, :, :4, :].half().float(), atol=1e-6)
    assert torch.allclose(v_hat[:, :, :4, :], v[:, :, :4, :].half().float(), atol=1e-6)
    assert torch.allclose(k_hat[:, :, -32:, :], k[:, :, -32:, :].half().float(), atol=1e-6)
    assert torch.allclose(v_hat[:, :, -32:, :], v[:, :, -32:, :].half().float(), atol=1e-6)
    # Quantized middle tokens must differ from FP16 reference under 2-bit quantization.
    assert not torch.allclose(k_hat[:, :, 4:68, :], k[:, :, 4:68, :], atol=1e-2)


def test_sparse_kivi_protects_sinks_and_window_without_starving_middle() -> None:
    q, k, v, targets = make_dense_32fact_task(seq_len=512, n_facts=32, n_q_heads=8, head_dim=64, seed=3)
    cfg = GuardrailConfig(num_sinks=4, residual_window=64)
    out, meta = sparse_kivi_attention(
        q, k, v, top_k=64, kv_bits=2, group_size=64, idx_precision="int4",
        index_dim=64, guardrails=cfg, protect_sinks_and_window=True, seed=9,
    )
    assert out.shape == (1, 8, 1, 64)
    mask = meta["selected_mask"]
    assert isinstance(mask, torch.Tensor)
    # top_k=64 is middle-pool budget on top of 4 sinks + 64 residual = 132 total tokens.
    assert meta["k_mid_used"] == 64
    assert meta["k_used"] == 132
    assert int(mask.sum().item()) == 132
    assert mask[:4].all()
    assert mask[-64:].all()
    assert len(targets) == 32


def test_capacity_vs_read_bw_strict_separation() -> None:
    """Criterion (1): capacity_saving == quant_saving (never sparsity * quant)."""
    for arch_key in ("llama3_70b_gqa8", "deepseek_v3_2_mla"):
        rows = estimate_joint_kv_costs(
            seq_lens=(65536, 131072, 1048576),
            hw_keys=("gb200_nvl72_gpu", "h200"),
            arch_key=arch_key,  # type: ignore[arg-type]
        )
        assert all(r.simulation_tag == "analytical_simulation" for r in rows)
        by_key = {(r.hardware_key, r.seq_len, r.method): r for r in rows}

        for ctx in (65536, 131072, 1048576):
            dense_k2_g = by_key[("gb200_nvl72_gpu", ctx, "dense_kivi2_g64_R64_s4")]
            dsa_k2_i4 = by_key[("gb200_nvl72_gpu", ctx, "dsa_kivi2_k2048_R64_s4_int4idx")]
            nsa_k2 = by_key[("gb200_nvl72_gpu", ctx, "nsa_kivi2_b64_R64_s4")]
            dsa_fp16 = by_key[("gb200_nvl72_gpu", ctx, "dsa_fp16_k2048_fp8idx")]
            dense_fp16 = by_key[("gb200_nvl72_gpu", ctx, "dense_fp16")]

            # Sparse selection must NOT shrink resident main KV capacity.
            assert dsa_k2_i4.main_kv_cache_gb == pytest.approx(dense_k2_g.main_kv_cache_gb)
            assert nsa_k2.main_kv_cache_gb == pytest.approx(dense_k2_g.main_kv_cache_gb)
            assert dsa_fp16.main_kv_cache_gb == pytest.approx(dense_fp16.main_kv_cache_gb)
            assert dsa_k2_i4.capacity_saving_main_vs_fp16 == pytest.approx(
                dsa_k2_i4.quant_only_saving_vs_fp16
            )
            # Auxiliary indexer/compressed blocks make total cache slightly larger than dense_kivi2.
            assert dsa_k2_i4.total_cache_gb > dense_k2_g.total_cache_gb
            assert dsa_k2_i4.capacity_saving_total_vs_fp16 < dsa_k2_i4.capacity_saving_main_vs_fp16
            assert dsa_fp16.total_cache_gb > dense_fp16.total_cache_gb

            # Read BW must strictly include linear-L indexer scan, never matching naive Q * (L/k).
            assert dsa_k2_i4.read_indexer_gb > 0.0
            assert dsa_k2_i4.read_bw_saving_vs_fp16 < dsa_k2_i4.naive_compound_factor

        # Criterion (2) + Idea 9 exact 64K Llama-3 70B anchors.
        if arch_key == "llama3_70b_gqa8":
            fp16_64k = by_key[("gb200_nvl72_gpu", 65536, "dense_fp16")]
            k2_64k = by_key[("gb200_nvl72_gpu", 65536, "dense_kivi2_g64_R0")]
            no_idx_64k = by_key[("gb200_nvl72_gpu", 65536, "dsa_kivi2_k2048_R0_no_idx")]
            joint_64k = by_key[("gb200_nvl72_gpu", 65536, "dsa_kivi2_k2048_R64_s4_int4idx")]
            assert fp16_64k.main_kv_cache_gb == pytest.approx(21.47483648, rel=1e-6)
            assert k2_64k.main_kv_cache_gb == pytest.approx(3.3554432, rel=1e-6)
            assert k2_64k.capacity_saving_main_vs_fp16 == pytest.approx(6.40, rel=1e-4)
            assert no_idx_64k.read_bw_saving_vs_fp16 == pytest.approx(204.80, rel=1e-4)
            assert joint_64k.read_bw_saving_vs_fp16 >= 15.0
            assert joint_64k.capacity_saving_total_vs_fp16 >= 5.0

            # H200 / GB200 peak BW ratio (8000 / 4800) matches analytical HBM time ratio.
            h200_64k = by_key[("h200", 65536, "dense_fp16")]
            assert h200_64k.hbm_time_ms / fp16_64k.hbm_time_ms == pytest.approx(8000.0 / 4800.0)


def test_idea9_pass_fail_recall_and_adaptive_guardrail() -> None:
    """Criteria (2) & (3): sparse needle recall >= 0.90 and adaptive lift >= +0.15 on 32-fact."""
    rows = evaluate_joint_methods(
        tasks=("single_needle", "dense_32fact"),
        seq_len=2048,
        head_dim=64,
        n_q_heads=8,
        index_dim=64,
        k_tight=64,
        k_wide=256,
        num_trials=5,
    )
    by_key = {(r.task, r.method): r for r in rows}

    # Sparse single needle: joint DSA+KIVI-2+INT4-idx hits >= 0.90 (actually 1.00).
    sn_no_guard = by_key[("single_needle", "dsa_kivi2_int4idx_no_guard")]
    sn_adaptive = by_key[("single_needle", "dsa_kivi2_int4idx_adaptive")]
    assert sn_no_guard.needle_or_fact_recall >= 0.90
    assert sn_adaptive.needle_or_fact_recall >= 0.90
    assert sn_adaptive.adaptive_trigger_rate < by_key[("dense_32fact", "dsa_kivi2_int4idx_adaptive")].adaptive_trigger_rate

    # Dense 32-fact extraction: adaptive guardrail lifts recall by >= +0.15 over fixed tight k=64.
    d_tight = by_key[("dense_32fact", "dsa_kivi2_int4idx_no_guard")]
    d_adapt = by_key[("dense_32fact", "dsa_kivi2_int4idx_adaptive")]
    assert d_adapt.needle_or_fact_recall - d_tight.needle_or_fact_recall >= 0.15
    assert d_adapt.adaptive_trigger_rate >= 0.80


def test_indexer_precision_and_residual_ablations() -> None:
    idx_rows = evaluate_indexer_precision_ablation(
        tasks=("multi_needle",), seq_len=1024, head_dim=64, index_dim=64, top_k=64, num_trials=2
    )
    by_p = {r.idx_precision: r for r in idx_rows}
    assert by_p["fp16"].spearman_vs_fp16_idx == pytest.approx(1.0)
    assert by_p["fp8"].spearman_vs_fp16_idx >= by_p["int4"].spearman_vs_fp16_idx
    assert by_p["int4"].spearman_vs_fp16_idx > by_p["int2"].spearman_vs_fp16_idx
    assert indexer_bytes_per_tok_layer("fp8", 128) == 132.0
    assert indexer_bytes_per_tok_layer("int4", 128, group_size=64) == 72.0
    assert indexer_bytes_per_tok_layer("int2", 128, group_size=64) == 40.0

    # Roundtrip check for indexer quantizer.
    k_idx = torch.randn(1, 32, 64)
    assert quantize_indexer_keys(k_idx, "int4", group_size=32).shape == k_idx.shape
    assert quantize_indexer_keys(k_idx, "fp8").shape == k_idx.shape

    res_rows = evaluate_residual_ablation(
        tasks=("multi_needle",), residual_windows=(0, 32, 64), seq_len=1024, top_k=64, num_trials=2
    )
    assert [r.residual_window for r in res_rows] == [0, 32, 64]
    assert res_rows[2].effective_bpe > res_rows[0].effective_bpe


def test_rope_smearing_and_mla_kr_protection() -> None:
    rows = evaluate_rope_and_mla_ablation(seq_len=512, seed=7)
    by_key = {(r.arch, r.mode): r for r in rows}

    post_rope = by_key[("gqa_rope_d64", "post_rope_kivi2_R0")]
    pre_rope = by_key[("gqa_rope_d64", "pre_rope_kivi2_R0")]
    assert pre_rope.spearman_rank > post_rope.spearman_rank
    assert pre_rope.max_logit_error < post_rope.max_logit_error

    mla_q = by_key[("mla_r128_kr16", "mla_kivi2_quant_kr")]
    mla_prot = by_key[("mla_r128_kr16", "mla_kivi2_protect_kr_fp16")]
    assert mla_prot.spearman_rank > mla_q.spearman_rank
    assert mla_prot.max_logit_error < mla_q.max_logit_error
    assert mla_prot.bytes_per_tok_layer > mla_q.bytes_per_tok_layer


def test_validation_errors() -> None:
    with pytest.raises(ValueError, match="Input lengths"):
        spearman_rank_correlation(torch.zeros(3), torch.zeros(4))
    with pytest.raises(ValueError, match="q_len=1"):
        sparse_kivi_attention(torch.randn(1, 4, 2, 16), torch.randn(1, 1, 8, 16), torch.randn(1, 1, 8, 16))
    with pytest.raises(ValueError, match="top_k"):
        sparse_kivi_attention(torch.randn(1, 4, 1, 16), torch.randn(1, 1, 8, 16), torch.randn(1, 1, 8, 16), top_k=0)
    with pytest.raises(ValueError, match="idx_precision"):
        quantize_indexer_keys(torch.randn(1, 8, 16), precision="int3")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="divisible"):
        make_dense_32fact_task(seq_len=256, n_facts=32, n_q_heads=3, head_dim=64)


def test_run_benchmark_markdown_contract() -> None:
    out = run_benchmark()
    assert "analytical simulation, not hardware measurement" in out.lower()
    assert "### " in out
    assert not any(line.startswith("## ") for line in out.splitlines())
    for token in ("single_needle", "multi_needle", "dense_32fact", "64K", "128K", "1M", "GB200", "H200"):
        assert token in out
