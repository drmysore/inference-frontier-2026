"""Tests for hybrid_cache_budget: allocation, recall, FP8 drift, and analytical scaling."""

from __future__ import annotations

import math

import pytest
import torch

from inference_frontier.hybrid_attn import (
    DEFAULT_MLA_LORA_RANK,
    DEFAULT_MLA_ROPE_DIM,
    SIMULATION_LABEL,
    build_default_architectures,
    bytes_per_sequence,
)
from inference_frontier.hybrid_cache_budget import (
    SCALING_CONTEXT_LENGTHS,
    SCALING_N_LAYERS,
    _mla_absorbed_with_eviction,
    allocate_hybrid_cache_budget,
    allocate_mla_token_budgets,
    as_edge_hybrid_kv_spec,
    build_analytical_scaling_table,
    build_hybrid_mla_architectures,
    compute_recurrent_cache_bytes,
    estimate_max_batch_with_snapshots,
    gdn_state_bytes_per_layer,
    historical_snapshot_count,
    profile_mla_layer_sensitivity,
    run_benchmark,
    run_multi_key_recall_experiment,
    run_state_precision_drift_experiment,
)
from inference_frontier.mla_kv import MLAAttention


@pytest.fixture(autouse=True)
def _single_thread() -> None:
    torch.set_num_threads(1)


def test_build_hybrid_mla_architectures_and_edge_spec() -> None:
    base = build_default_architectures(n_layers=SCALING_N_LAYERS, state_dtype_bytes=4)
    archs = build_hybrid_mla_architectures(n_layers=SCALING_N_LAYERS, state_precision="fp32")
    assert set(archs) == {
        "mla_full",
        "hybrid_3_1_gdn_mla",
        "hybrid_5_1_gdn_mla",
        "hybrid_7_1_gdn_mla",
        "gdn_pure",
    }
    assert archs["hybrid_5_1_gdn_mla"].n_linear_layers == 40
    assert archs["hybrid_5_1_gdn_mla"].n_attn_layers == 8
    assert archs["hybrid_3_1_gdn_mla"].fixed_bytes_per_seq == base["hybrid_3_1_gdn_mla"].fixed_bytes_per_seq
    assert archs["hybrid_7_1_gdn_mla"].slope_bytes_per_tok == base["hybrid_7_1_gdn_mla"].slope_bytes_per_tok
    assert archs["mla_full"].slope_bytes_per_tok == base["mla_full"].slope_bytes_per_tok

    # FP8 state adds explicit FP32 scale overhead per head or per row.
    s_head = gdn_state_bytes_per_layer("fp8", gdn_n_heads=32, gdn_head_dim=128, fp8_per_row_scales=False)
    s_row = gdn_state_bytes_per_layer("fp8", gdn_n_heads=32, gdn_head_dim=128, fp8_per_row_scales=True)
    assert s_row - s_head == 32 * (128 - 1) * 4

    # Edge HybridKVSpec projection matches exact MLA per-token byte slope.
    spec5 = as_edge_hybrid_kv_spec(archs["hybrid_5_1_gdn_mla"])
    assert spec5.n_sliding_layers == 0
    assert spec5.global_k_eq_v is True
    assert spec5.n_global_layers * spec5.global_kv_heads * spec5.global_head_dim * 2 == (
        archs["hybrid_5_1_gdn_mla"].slope_bytes_per_tok
    )
    assert spec5.global_head_dim == DEFAULT_MLA_LORA_RANK + DEFAULT_MLA_ROPE_DIM

    # FP8 c_kv-only keeps decoupled k_r in 2-byte FP16/BF16.
    archs_fp8_kv = build_hybrid_mla_architectures(
        n_layers=48, state_precision="fp16", mla_fp8_c_kv_only=True
    )
    expected_b_tok = DEFAULT_MLA_LORA_RANK * 1 + 4 + DEFAULT_MLA_ROPE_DIM * 2
    assert archs_fp8_kv["mla_full"].attn_kv_bytes_per_tok_per_layer == expected_b_tok

    with pytest.raises(ValueError, match="multiple of 24"):
        build_hybrid_mla_architectures(n_layers=64)


def test_snapshot_count_and_recurrent_bytes() -> None:
    assert historical_snapshot_count(0, 64) == 0
    assert historical_snapshot_count(64, 64) == 0
    assert historical_snapshot_count(65, 64) == 1
    assert historical_snapshot_count(128, 64) == 1
    assert historical_snapshot_count(4096, 256) == 15
    assert historical_snapshot_count(4096, None) == 0

    with pytest.raises(ValueError):
        historical_snapshot_count(128, 0)
    with pytest.raises(ValueError):
        historical_snapshot_count(-1, 64)

    archs = build_hybrid_mla_architectures(n_layers=48, state_precision="fp16")
    h5 = archs["hybrid_5_1_gdn_mla"]
    live, n_snaps, snap_b, total_b = compute_recurrent_cache_bytes(h5, 256, snapshot_stride=64)
    assert live == h5.fixed_bytes_per_seq
    assert n_snaps == 3
    assert snap_b == 3 * live
    assert total_b == 4 * live

    # Pure MLA has zero snapshot overhead regardless of stride.
    _, m_snaps, m_snap_b, m_total_b = compute_recurrent_cache_bytes(
        archs["mla_full"], 4096, snapshot_stride=64
    )
    assert (m_snaps, m_snap_b, m_total_b) == (0, 0, 0)


def test_mla_absorbed_helper_matches_forward_absorbed() -> None:
    torch.manual_seed(3)
    mla = MLAAttention(
        d_model=48,
        n_heads=4,
        kv_lora_rank=24,
        qk_nope_head_dim=12,
        qk_rope_head_dim=8,
        v_head_dim=12,
    )
    x = torch.randn(2, 32, 48)
    pos = torch.arange(32, dtype=torch.long)
    ref = mla.forward_absorbed(x, positions=pos)
    out, probs, kept_idx, full_out = _mla_absorbed_with_eviction(
        mla,
        x,
        pos,
        budget=None,
        num_sinks=4,
        recent_window=8,
        policy="sink_h2o",
    )
    assert torch.allclose(out, ref, atol=1e-5)
    assert torch.allclose(full_out, ref, atol=1e-5)
    assert probs.shape == (2, 4, 32, 32)
    assert int(kept_idx.numel()) == 32


def test_water_filling_optimality_and_byte_budget_accounting() -> None:
    # Build 4 synthetic causal attention distributions: L0 local, L1 diffuse, L2 sharp mid, L3 local.
    seq_len = 64
    num_sinks, recent = 4, 8
    pos = torch.arange(seq_len)
    dist = pos.unsqueeze(1) - pos.unsqueeze(0)
    causal = dist >= 0

    local_p = torch.where((dist >= 0) & (dist <= 2), 1.0, 0.0)
    local_p = local_p / local_p.sum(dim=-1, keepdim=True)

    diffuse_p = causal.float()
    diffuse_p = diffuse_p / diffuse_p.sum(dim=-1, keepdim=True)

    # Sharp retrieval on 6 distant positions [8, 12, 16, 20, 24, 28].
    sharp_p = torch.zeros(seq_len, seq_len)
    needles = [8, 12, 16, 20, 24, 28]
    for q_t in range(seq_len):
        if q_t < needles[0]:
            sharp_p[q_t, : q_t + 1] = 1.0 / (q_t + 1)
        else:
            avail = [n for n in needles if n <= q_t]
            target = avail[q_t % len(avail)]
            sharp_p[q_t, target] = 1.0

    profiles = [
        profile_mla_layer_sensitivity(local_p, layer_idx=0, num_sinks=num_sinks, recent_window=recent, role="local"),
        profile_mla_layer_sensitivity(diffuse_p, layer_idx=1, num_sinks=num_sinks, recent_window=recent, role="diffuse"),
        profile_mla_layer_sensitivity(sharp_p, layer_idx=2, num_sinks=num_sinks, recent_window=recent, role="retrieval"),
        profile_mla_layer_sensitivity(local_p, layer_idx=3, num_sinks=num_sinks, recent_window=recent, role="local"),
    ]

    # Exact token conservation and strict loss dominance over uniform/pyramid.
    total_tok = 4 * (num_sinks + recent) + 12
    b_wf, rem_wf = allocate_mla_token_budgets(profiles, total_tok, method="water_filling")
    b_uni, rem_uni = allocate_mla_token_budgets(profiles, total_tok, method="uniform")
    b_pyr, rem_pyr = allocate_mla_token_budgets(profiles, total_tok, method="pyramid")
    assert sum(b_wf) == sum(b_uni) == sum(b_pyr) == total_tok
    assert rem_wf == rem_uni == rem_pyr == 0
    # Local layers stay at min budget (12); retrieval layer grabs extra heavy-hitter slots.
    assert b_wf[0] == 12 and b_wf[3] == 12
    assert b_wf[2] > b_uni[2] and b_wf[2] > b_pyr[2]

    # Byte-budget plan with page_size=16 and fragmentation accounting.
    archs = build_hybrid_mla_architectures(n_layers=48, state_precision="fp16")
    h5 = archs["hybrid_5_1_gdn_mla"]
    profiles8 = [
        profile_mla_layer_sensitivity(
            sharp_p if i == 2 else local_p,
            layer_idx=i,
            num_sinks=num_sinks,
            recent_window=recent,
        )
        for i in range(h5.n_attn_layers)
    ]
    kv_b = h5.attn_kv_bytes_per_tok_per_layer
    # Deliberately add 7 non-page-aligned extra tokens worth of bytes.
    budget_bytes = h5.fixed_bytes_per_seq + (8 * 16 + 7) * kv_b + 123
    plan_wf = allocate_hybrid_cache_budget(
        budget_bytes, h5, seq_len, profiles8, state_precision="fp16", method="water_filling", page_size=16
    )
    plan_uni = allocate_hybrid_cache_budget(
        budget_bytes, h5, seq_len, profiles8, state_precision="fp16", method="uniform", page_size=16
    )
    assert plan_wf.feasible is True
    assert all(a.allocated_tokens % 16 == 0 for a in plan_wf.per_layer)
    assert plan_wf.mla_allocated_bytes + plan_wf.fragmentation_bytes == plan_wf.mla_budget_bytes
    assert plan_wf.fragmentation_bytes == 7 * kv_b + 123
    assert plan_wf.weighted_unretained_loss <= plan_uni.weighted_unretained_loss

    # Budget smaller than recurrent state + snapshots reports infeasible cleanly.
    plan_oof = allocate_hybrid_cache_budget(
        h5.fixed_bytes_per_seq - 1024,
        h5,
        seq_len,
        profiles8,
        state_precision="fp16",
        method="water_filling",
    )
    assert plan_oof.feasible is False
    assert plan_oof.deficit_bytes == 1024
    assert plan_oof.total_mla_tokens == 0

    # Pure GDN plan allocates zero MLA tokens.
    gdn_plan = allocate_hybrid_cache_budget(
        archs["gdn_pure"].fixed_bytes_per_seq + 1000,
        archs["gdn_pure"],
        seq_len,
        (),
        state_precision="fp16",
    )
    assert gdn_plan.feasible is True
    assert gdn_plan.total_mla_tokens == 0
    assert gdn_plan.fragmentation_bytes == 1000


@pytest.mark.parametrize(
    ("seq_len", "k_needles", "extra_mid"),
    [
        (128, 8, 14),
        (256, 16, 24),
    ],
)
def test_multi_key_recall_water_filling_beats_uniform_and_pyramid(
    seq_len: int, k_needles: int, extra_mid: int
) -> None:
    rows = run_multi_key_recall_experiment(
        seq_len=seq_len,
        k_needles=k_needles,
        extra_mid_slots=extra_mid,
        retrieval_layer_idx=2,
        seed=42,
    )
    by_strat = {r.strategy: r for r in rows}
    gdn = by_strat["pure_gdn"]
    uni = by_strat["hybrid_uniform"]
    pyr = by_strat["hybrid_pyramid"]
    wf = by_strat["hybrid_water_filling"]

    # Equal total MLA token budget across hybrid strategies.
    assert sum(wf.per_layer_budgets) == sum(uni.per_layer_budgets) == sum(pyr.per_layer_budgets)

    # Criterion 1: water-filling beats uniform by >= +0.10 cosine sim and >= +15 pp retention.
    assert wf.mean_needle_cosine - uni.mean_needle_cosine >= 0.10
    assert wf.needle_retention_rate - uni.needle_retention_rate >= 0.15
    assert wf.mean_needle_cosine > pyr.mean_needle_cosine
    assert wf.recall_at_09_rate == pytest.approx(1.0)

    # Criterion 2: pure linear baseline collapses on distant multi-key recall under decay.
    assert gdn.recall_at_09_rate == 0.0
    assert gdn.mean_needle_cosine < 0.25


def test_state_precision_drift_reports_fp8_failure_honestly() -> None:
    rows = run_state_precision_drift_experiment(seq_len=512, checkpoints=(64, 256, 512))
    idx = {(r.regime, r.precision, r.seq_len): r for r in rows}

    # Exact packed byte accounting matches kv_lowbit.FP8KVTensor.packed_bytes().
    assert idx[("contractive [0.85, 0.995]", "fp8_recurrent_per_tensor", 512)].state_bytes_per_batch == 4100
    assert idx[("contractive [0.85, 0.995]", "fp8_recurrent_per_row", 512)].state_bytes_per_batch == 4608
    assert idx[("contractive [0.85, 0.995]", "fp16_recurrent", 512)].state_bytes_per_batch == 8192

    for regime in ("contractive [0.85, 0.995]", "long_mem [0.99, 0.999]"):
        fp16 = idx[(regime, "fp16_recurrent", 512)]
        fp8_t = idx[(regime, "fp8_recurrent_per_tensor", 512)]
        fp8_r = idx[(regime, "fp8_recurrent_per_row", 512)]
        fp8_snap = idx[(regime, "fp8_snapshot_only", 512)]
        assert fp16.within_tolerance is True
        assert fp8_t.within_tolerance is False
        assert fp8_r.within_tolerance is False
        assert fp8_snap.within_tolerance is True
        # Snapshot-only FP8 avoids compounding error across steps.
        assert fp8_snap.state_rel_l2 < fp8_r.state_rel_l2 < fp8_t.state_rel_l2

    # Long-memory regime exhibits strictly larger compounding FP8 drift than contractive.
    assert (
        idx[("long_mem [0.99, 0.999]", "fp8_recurrent_per_tensor", 512)].state_rel_l2
        > idx[("contractive [0.85, 0.995]", "fp8_recurrent_per_tensor", 512)].state_rel_l2
    )


def test_analytical_scaling_and_batch_concurrency() -> None:
    rows = build_analytical_scaling_table(
        n_layers=48,
        context_lengths=SCALING_CONTEXT_LENGTHS,
        state_precisions=("fp16",),
        snapshot_strides=(None, 64),
    )
    by_key = {(r.arch_key, r.snapshot_stride, r.seq_len): r for r in rows}
    mla_128 = by_key[("mla_full", None, 131072)].total_bytes
    h3_128 = by_key[("hybrid_3_1_gdn_mla", None, 131072)].total_bytes
    h5_128 = by_key[("hybrid_5_1_gdn_mla", None, 131072)].total_bytes
    h7_128 = by_key[("hybrid_7_1_gdn_mla", None, 131072)].total_bytes
    gdn_128 = by_key[("gdn_pure", None, 131072)].total_bytes
    assert mla_128 > h3_128 > h5_128 > h7_128 > gdn_128
    assert by_key[("hybrid_5_1_gdn_mla", None, 131072)].reduction_vs_all_mla > 5.0
    assert by_key[("hybrid_7_1_gdn_mla", None, 131072)].reduction_vs_all_mla > 7.0
    assert by_key[("hybrid_5_1_gdn_mla", None, 131072)].simulation_tag == SIMULATION_LABEL

    # Pitfall 6: aggressive C=64 snapshots invert 5:1 savings vs all-MLA.
    assert by_key[("hybrid_5_1_gdn_mla", 64, 131072)].reduction_vs_all_mla < 1.0

    # Consistency with hybrid_attn.bytes_per_sequence.
    archs_fp16 = build_hybrid_mla_architectures(n_layers=48, state_precision="fp16")
    assert by_key[("hybrid_5_1_gdn_mla", None, 32768)].total_bytes == bytes_per_sequence(
        archs_fp16["hybrid_5_1_gdn_mla"], 32768
    )

    h5 = archs_fp16["hybrid_5_1_gdn_mla"]
    b_no_snap = estimate_max_batch_with_snapshots(h5, 32768, device_key="h200")
    b_snap_256 = estimate_max_batch_with_snapshots(h5, 32768, device_key="h200", snapshot_stride=256)
    b_h2o = estimate_max_batch_with_snapshots(h5, 32768, device_key="h200", mla_retention_frac=0.5)
    assert b_h2o > b_no_snap > b_snap_256 > 0

    with pytest.raises(ValueError):
        estimate_max_batch_with_snapshots(h5, 32768, device_key="h200", mla_retention_frac=0.0)
    with pytest.raises(KeyError):
        estimate_max_batch_with_snapshots(h5, 32768, device_key="unknown_gpu")


def test_run_benchmark_markdown_contract() -> None:
    md = run_benchmark()
    lines = md.splitlines()
    headings = [ln for ln in lines if ln.startswith("#")]
    assert len(headings) == 6
    assert all(h.startswith("### ") for h in headings)
    assert not any(ln.startswith("## ") or ln.startswith("# ") for ln in lines)
    assert SIMULATION_LABEL in md
    assert "PASS" in md and "FAIL" in md
    assert "| 128 | 8 |" in md
    assert "hybrid_water_filling" in md
