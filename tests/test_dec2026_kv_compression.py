"""Comprehensive unit & benchmark tests for December 2026 KV-Cache Compression systems.

Covers:
  1. SealKV (arXiv:2612.02036): 4-state Viterbi TCQ, per-channel block offset
     subtraction gain, streaming block sealing with BF16 unsealed tail, needle
     retrieval, and ~6.0–6.6x compression vs BF16 at 2-bit.
  2. DEFECT (arXiv:2612.22714): pre-RoPE 2D pair polar-grid + k-means codebooks,
     global mixed-precision bit-budget constraint, query-energy allocation
     correlation, and superiority over uniform/matched-BPE baselines at 2.13 BPE.
  3. KV-Cheese (arXiv:2612.22802): O(1)-state Dual-Delta learned controller,
     logical/physical decoupling with async slot reclamation & zero re-prefill,
     and multi-turn coding-agent needle recall & throughput gain vs sliding window.
  4. Full ``run_dec2026_kv_benchmarks(seed=42)`` execution under 15s on CPU.
"""

from __future__ import annotations

import time

import torch

from inference_frontier.dec2026_kv_compression import (
    DEFECTAllocator,
    DEFECTKVCache,
    DualDeltaEvictionController,
    KVCheeseSparseRuntime,
    SealKVQuantizer,
    TrellisCodedQuantizer,
    benchmark_defect,
    benchmark_kv_cheese,
    benchmark_sealkv,
    build_polar_grid_2d_codebook,
    compute_sqnr_db,
    generate_coding_agent_episode,
    naive_per_token_uniform_quantize,
    quantize_2d_pairs,
    refine_2d_codebook_kmeans,
    rotated_per_token_uniform_quantize,
    run_dec2026_kv_benchmarks,
    train_dual_delta_controller,
)


# ---------------------------------------------------------------------------
# 1. SealKV Tests
# ---------------------------------------------------------------------------


def test_sealkv_trellis_roundtrip_and_beats_uniform_2bit_sqnr() -> None:
    gen = torch.Generator().manual_seed(7)
    x = torch.randn((8, 64, 64), generator=gen)

    tcq2 = TrellisCodedQuantizer(bits=2, window_size=16)
    code2 = tcq2.encode(x)
    x_tcq2 = tcq2.decode(code2)
    assert x_tcq2.shape == x.shape
    assert code2.payload_bits() == x.numel() * 2

    tcq3 = TrellisCodedQuantizer(bits=3, window_size=16)
    code3 = tcq3.encode(x)
    x_tcq3 = tcq3.decode(code3)
    assert x_tcq3.shape == x.shape
    assert code3.payload_bits() == x.numel() * 3

    x_unif2 = naive_per_token_uniform_quantize(x, bits=2)

    sqnr_unif2 = compute_sqnr_db(x, x_unif2)
    sqnr_tcq2 = compute_sqnr_db(x, x_tcq2)
    sqnr_tcq3 = compute_sqnr_db(x, x_tcq3)

    assert sqnr_tcq2 > sqnr_unif2 + 2.0
    assert sqnr_tcq2 > 9.5
    assert sqnr_tcq3 > sqnr_tcq2 + 4.5


def test_sealkv_offset_subtraction_gain_over_rotation_and_no_offset() -> None:
    gen = torch.Generator().manual_seed(11)
    n_heads, seq_len, head_dim = 4, 256, 64
    # Persistent per-channel offset shared across tokens within each 32-token block
    channel_bias = torch.randn((n_heads, 1, head_dim), generator=gen) * 2.2
    residual = torch.randn((n_heads, seq_len, head_dim), generator=gen) * 0.4
    k = channel_bias + residual

    k_rot = rotated_per_token_uniform_quantize(k, bits=2)
    q_no_off = SealKVQuantizer(block_size=32, bits=2, use_offset=False, use_rotation=True)
    k_no_off = q_no_off.quantize_dequantize_tensor(k)

    q_full = SealKVQuantizer(block_size=32, bits=2, use_offset=True, use_rotation=True)
    k_full = q_full.quantize_dequantize_tensor(k)

    sqnr_rot = compute_sqnr_db(k, k_rot)
    sqnr_no_off = compute_sqnr_db(k, k_no_off)
    sqnr_full = compute_sqnr_db(k, k_full)

    assert sqnr_no_off > sqnr_rot + 1.5
    assert sqnr_full > sqnr_no_off + 8.0
    assert sqnr_full > sqnr_rot + 10.0


def test_sealkv_streaming_block_sealing_and_unsealed_tail_precision() -> None:
    gen = torch.Generator().manual_seed(19)
    n_heads, head_dim = 4, 64
    k_all = torch.randn((n_heads, 70, head_dim), generator=gen)
    v_all = torch.randn((n_heads, 70, head_dim), generator=gen)

    quant = SealKVQuantizer(block_size=32, bits=2, window_size=16, use_offset=True)

    # Chunk 1: 10 tokens -> 0 sealed blocks, 10 unsealed tail tokens
    sealed_1 = quant.append(k_all[:, :10, :], v_all[:, :10, :])
    assert sealed_1 == 0
    assert quant.stats()["num_sealed_blocks"] == 0
    assert quant.stats()["unsealed_tail_tokens"] == 10

    # Chunk 2: +25 tokens (35 total) -> 1 sealed block (32), 3 unsealed tail tokens
    sealed_2 = quant.append(k_all[:, 10:35, :], v_all[:, 10:35, :])
    assert sealed_2 == 1
    assert quant.stats()["num_sealed_blocks"] == 1
    assert quant.stats()["unsealed_tail_tokens"] == 3

    # Chunk 3: +35 tokens (70 total) -> 1 more sealed block (64 sealed), 6 unsealed tail tokens
    sealed_3 = quant.append(k_all[:, 35:70, :], v_all[:, 35:70, :])
    assert sealed_3 == 1
    st = quant.stats()
    assert st["num_sealed_blocks"] == 2
    assert st["sealed_tokens"] == 64
    assert st["unsealed_tail_tokens"] == 6
    assert st["total_tokens"] == 70
    assert 6.0 <= float(st["sealed_only_compression_ratio"]) <= 6.6

    # Unsealed tail tokens [64:70] must match exact BF16 cast with zero TCQ error
    k_hat, v_hat = quant.dequantize()
    assert k_hat.shape == k_all.shape
    assert torch.equal(k_hat[:, 64:, :], k_all[:, 64:, :].to(torch.bfloat16).float())
    assert torch.equal(v_hat[:, 64:, :], v_all[:, 64:, :].to(torch.bfloat16).float())


def test_sealkv_benchmark_retrieval_and_compression_targets() -> None:
    res = benchmark_sealkv(seed=42)
    naive = res["naive_2bit"]
    rot = res["rotated_2bit"]
    no_off = res["sealkv_2bit_no_offset"]
    s2 = res["sealkv_2bit"]
    s3 = res["sealkv_3bit"]

    assert s2["k_sqnr_db"] > no_off["k_sqnr_db"] + 8.0
    assert s2["k_sqnr_db"] > rot["k_sqnr_db"] + 10.0
    assert s2["k_sqnr_db"] > naive["k_sqnr_db"] + 10.0
    assert s2["attn_cosine_sim"] > rot["attn_cosine_sim"]
    assert s2["needle_top1_match_rate"] >= 0.95
    assert s2["needle_top1_match_rate"] > naive["needle_top1_match_rate"]
    assert 6.0 <= s2["compression_ratio_vs_bf16"] <= 6.6
    assert 6.0 <= s2["sealed_only_compression_ratio"] <= 6.6
    assert s3["k_sqnr_db"] > s2["k_sqnr_db"] + 4.0


# ---------------------------------------------------------------------------
# 2. DEFECT Tests
# ---------------------------------------------------------------------------


def test_defect_polar_grid_codebooks_and_kmeans_distortion_monotonicity() -> None:
    gen = torch.Generator().manual_seed(23)
    samples = torch.randn((4096, 2), generator=gen)

    prev_mse = float("inf")
    for b in (1, 2, 3, 4):
        init_cb = build_polar_grid_2d_codebook(b)
        assert init_cb.shape == (1 << (2 * b), 2)

        _, q_init = quantize_2d_pairs(samples, init_cb)
        mse_init = float((samples - q_init).pow(2).mean().item())

        refined_cb = refine_2d_codebook_kmeans(samples, init_cb, iters=8)
        _, q_ref = quantize_2d_pairs(samples, refined_cb)
        mse_ref = float((samples - q_ref).pow(2).mean().item())

        assert mse_ref <= mse_init + 1e-5
        assert mse_ref < prev_mse
        prev_mse = mse_ref


def test_defect_allocator_global_bit_budget_and_energy_correlation() -> None:
    gen = torch.Generator().manual_seed(31)
    n_heads, seq_len, head_dim = 8, 256, 64
    n_pairs = head_dim // 2

    # Strongly contrasting query energy across pairs
    q_std = torch.exp(torch.linspace(-1.5, 1.5, n_pairs)).repeat_interleave(2)
    q_calib = torch.randn((n_heads, seq_len, head_dim), generator=gen) * q_std.view(1, 1, -1)
    k_calib = torch.randn((n_heads, seq_len, head_dim), generator=gen)

    allocator = DEFECTAllocator(bit_candidates=(1, 2, 3, 4), kmeans_iters=6)
    for target in (1.75, 2.13, 2.75):
        alloc = allocator.calibrate(q_calib, k_calib, target_bpe=target, seed=31)
        assert alloc.bit_map.shape == (n_heads, n_pairs)
        assert alloc.actual_bpe <= target + 1e-6
        assert alloc.actual_bpe >= target - (1.0 / (n_heads * n_pairs)) - 1e-6
        assert int(alloc.bit_map.min().item()) >= 1
        assert int(alloc.bit_map.max().item()) <= 4

        # High-query-energy half of pairs must receive strictly higher avg bits than low-energy half
        e_flat = alloc.query_energy.reshape(-1)
        b_flat = alloc.bit_map.reshape(-1).float()
        median_e = e_flat.median()
        avg_high = float(b_flat[e_flat >= median_e].mean().item())
        avg_low = float(b_flat[e_flat < median_e].mean().item())
        assert avg_high > avg_low + 0.5


def test_defect_mixed_precision_beats_uniform_at_identical_bpe() -> None:
    res = benchmark_defect(seed=42, target_bpe=2.13)
    u2 = res["uniform_2bit"]
    matched = res["uncalibrated_matched_bpe"]
    defect = res["defect_mixed_precision"]

    # Exact identical payload BPE vs rate-matched uncalibrated baseline
    assert defect["actual_bpe"] == matched["actual_bpe"]
    assert defect["actual_bpe"] <= 2.13 + 1e-6
    assert defect["compression_ratio_vs_bf16"] >= 7.0

    # DEFECT dramatically outperforms both uniform 2-bit and identical-BPE uncalibrated baseline
    assert defect["logit_mse"] < matched["logit_mse"] / 3.0
    assert defect["logit_mse"] < u2["logit_mse"] / 3.0
    assert defect["attn_cosine_sim"] > matched["attn_cosine_sim"] + 0.05
    assert defect["attn_cosine_sim"] > u2["attn_cosine_sim"] + 0.05
    # Verify genuine mixed precision (uses both 1-bit and 4-bit pairs)
    hist = defect["bit_histogram"]
    assert hist[1] > 0 and hist[4] > 0


def test_defect_incremental_append_matches_oneshot() -> None:
    gen = torch.Generator().manual_seed(53)
    q_c = torch.randn((4, 128, 32), generator=gen)
    k_c = torch.randn((4, 128, 32), generator=gen)
    k_eval = torch.randn((4, 96, 32), generator=gen)
    v_eval = torch.randn((4, 96, 32), generator=gen)

    alloc = DEFECTAllocator(kmeans_iters=5).calibrate(q_c, k_c, target_bpe=2.13, seed=53)

    oneshot = DEFECTKVCache(alloc)
    oneshot.append_pre_rope(k_eval, v_eval)

    streamed = DEFECTKVCache(alloc)
    streamed.append_pre_rope(k_eval[:, :32, :], v_eval[:, :32, :])
    streamed.append_pre_rope(k_eval[:, 32:64, :], v_eval[:, 32:64, :])
    streamed.append_pre_rope(k_eval[:, 64:, :], v_eval[:, 64:, :])

    assert torch.equal(oneshot.dequantize_pre_rope_keys(), streamed.dequantize_pre_rope_keys())
    assert torch.equal(oneshot.dequantize_keys_with_rope(), streamed.dequantize_keys_with_rope())


# ---------------------------------------------------------------------------
# 3. KV-Cheese Tests
# ---------------------------------------------------------------------------


def test_kv_cheese_dual_delta_controller_constant_state_and_training() -> None:
    torch.manual_seed(42)
    ctrl = DualDeltaEvictionController(feature_dim=6, state_dim=16)
    loss = train_dual_delta_controller(ctrl, seed=42, steps=35)
    assert loss < 0.1

    h_imp, h_evict = ctrl.init_state()
    assert h_imp.shape == (1, 16)
    assert h_evict.shape == (1, 16)

    # Recurrent Dual-Delta state shape stays O(1) across 20 sequential turns
    for turn in range(20):
        turn_feats = torch.rand((64, 6))
        h_imp, h_evict = ctrl.step_dual_delta(turn_feats, h_imp, h_evict, 0.55, 0.60, 0.60)
        assert h_imp.shape == (1, 16)
        assert h_evict.shape == (1, 16)

    # Salient tool-state token scores strictly higher than low-utility filler token
    salient = torch.tensor([[0.90, 0.92, 0.91, 0.88, 0.30, 0.0]])
    filler = torch.tensor([[0.15, 0.12, 0.10, 0.18, 0.30, 0.0]])
    with torch.no_grad():
        s_sal = float(ctrl.score_tokens(salient, h_imp, h_evict).item())
        s_fil = float(ctrl.score_tokens(filler, h_imp, h_evict).item())
    assert s_sal > 0.0
    assert s_fil < 0.0
    assert s_sal > s_fil + 3.0


def test_kv_cheese_zero_reprefill_and_async_physical_slot_reclamation() -> None:
    torch.manual_seed(42)
    ctrl = DualDeltaEvictionController(feature_dim=6, state_dim=16)
    train_dual_delta_controller(ctrl, seed=42, steps=35)
    ep = generate_coding_agent_episode(n_turns=10, tokens_per_turn=80, seed=99)

    rt = KVCheeseSparseRuntime(
        controller=ctrl,
        n_heads=4,
        head_dim=32,
        max_physical_slots=450,
        target_evict_ratio=0.60,
        num_sinks=4,
        recent_protected_window=40,
    )

    # Track surviving logical ID -> physical slot immutability across turns
    for k_t, v_t, f_t in zip(ep.turns_k, ep.turns_v, ep.turns_features):
        prev_map = dict(rt.logical_to_physical)
        rt.append_turn(k_t, v_t, f_t)
        # Every surviving token keeps its exact logical ID AND physical slot (zero prefix shift!)
        for lid, phys in prev_map.items():
            if lid in rt.logical_to_physical:
                assert rt.logical_to_physical[lid] == phys
                assert lid not in rt.evicted_logical_ids

    rt.flush_async_reclamation()
    st = rt.stats()

    assert st["reprefill_tokens"] == 0
    assert st["prefix_invalidations"] == 0
    assert st["zero_reprefill_rate"] == 1.0
    assert st["reclaimed_physical_slots"] > 0
    assert st["reclaimed_physical_slots"] == st["evicted_tokens"]
    assert st["peak_physical_slots"] <= 450 < ep.total_tokens
    assert st["physical_kv_reduction_pct"] >= 55.0
    # Sinks [0..3] must always remain intact
    for sink_lid in range(4):
        assert sink_lid in rt.logical_to_physical


def test_kv_cheese_recall_and_throughput_beat_sliding_window() -> None:
    res = benchmark_kv_cheese(seed=42, target_evict_ratio=0.60)
    full = res["full_kv"]
    sw = res["naive_sliding_window"]
    ch = res["kv_cheese"]

    assert full["needle_recall_accuracy"] == 1.0
    assert ch["needle_recall_accuracy"] >= 0.95
    assert ch["needle_recall_accuracy"] > sw["needle_recall_accuracy"] + 0.50
    assert ch["zero_reprefill_rate"] == 1.0
    assert ch["reprefill_tokens"] == 0
    assert sw["reprefill_tokens"] > 0
    assert sw["zero_reprefill_rate"] < 1.0
    assert 55.0 <= ch["physical_kv_reduction_pct"] <= 65.0
    assert ch["effective_batch_concurrency_gain"] >= 2.0
    assert 2.0 <= ch["effective_throughput_gain"] <= 2.8
    assert ch["effective_throughput_gain"] > sw["effective_throughput_gain"]


# ---------------------------------------------------------------------------
# 4. Full Benchmark Suite End-to-End Test
# ---------------------------------------------------------------------------


def test_full_dec2026_kv_benchmarks_end_to_end_under_15s() -> None:
    t0 = time.perf_counter()
    results = run_dec2026_kv_benchmarks(seed=42)
    wall = time.perf_counter() - t0

    assert wall < 15.0
    assert results["runtime_seconds"] < 15.0
    assert set(results.keys()) >= {"seed", "sealkv", "defect", "kv_cheese", "runtime_seconds"}

    # Cross-check headline numbers across all three breakthroughs
    assert results["sealkv"]["offset_subtraction_k_sqnr_gain_db"] > 8.0
    assert results["sealkv"]["sealkv_2bit"]["compression_ratio_vs_bf16"] >= 6.0
    assert results["defect"]["logit_mse_reduction_vs_matched_bpe"] > 3.0
    assert results["defect"]["defect_mixed_precision"]["compression_ratio_vs_bf16"] >= 7.0
    assert results["kv_cheese"]["kv_cheese"]["zero_reprefill_rate"] == 1.0
    assert results["kv_cheese"]["kv_cheese"]["effective_throughput_gain"] >= 2.0
