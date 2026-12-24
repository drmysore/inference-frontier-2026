"""CPU unit tests for entropy_kv_quant dynamic KV bitwidth allocator."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from inference_frontier.entropy_kv_quant import (
    allocate_head_bitwidths,
    check_mla_kr_safety,
    compute_head_packed_bytes,
    estimate_kv_memory_scaling,
    evaluate_mixed_kv_policy,
    evaluate_uniform_fp8_ieee,
    generate_multirole_kv_workload,
    nvfp4_packed_bytes,
    quantize_mixed_kv,
    run_benchmark,
    score_kv_heads,
)
from inference_frontier.kv_lowbit import _attention_ref
from inference_frontier.nvfp4 import NVFP4Tensor, quantize_nvfp4

torch.set_num_threads(1)


@pytest.mark.parametrize(
    "seq_len,num_sinks,batch_size",
    [
        (516, 4, 1),   # Exact 8 x g=64 groups after 4 FP16 sinks
        (512, 4, 1),   # Unaligned body (508 % 64 = 60 FP16 tail tokens)
        (132, 4, 2),   # Batch > 1
        (4, 4, 1),     # All sinks, zero body tokens
    ],
)
@pytest.mark.parametrize("tier", ["fp16", "fp8", "nvfp4", "kivi4", "kivi2"])
def test_compute_head_packed_bytes_matches_quantized_cache(
    seq_len: int, num_sinks: int, batch_size: int, tier: str
) -> None:
    torch.set_num_threads(1)
    torch.manual_seed(0)
    k = torch.randn(batch_size, 2, seq_len, 64, dtype=torch.float16)
    v = torch.randn(batch_size, 2, seq_len, 64, dtype=torch.float16)
    dummy_probs = F.softmax(torch.zeros(batch_size, 2, 4, seq_len), dim=-1)
    scores = score_kv_heads(dummy_probs, n_kv_heads=2, num_sinks=num_sinks)
    plan = allocate_head_bitwidths(
        scores,
        target_bpe=16.0,
        seq_len=seq_len,
        head_dim=64,
        batch_size=batch_size,
        num_sinks=num_sinks,
        group_size=64,
        residual_window=0,
        nvfp4_block_size=16,
        policy=f"uniform_{tier}",  # type: ignore[arg-type]
    )
    cache = quantize_mixed_kv(k, v, plan)
    sb, bb = compute_head_packed_bytes(
        tier=tier,  # type: ignore[arg-type]
        seq_len=seq_len,
        head_dim=64,
        batch_size=batch_size,
        num_sinks=num_sinks,
        group_size=64,
        residual_window=0,
        nvfp4_block_size=16,
    )
    assert cache.sink_bytes() == 2 * sb
    assert cache.total_bytes() == 2 * (sb + bb)
    assert cache.total_bytes() == plan.total_bytes
    assert abs(cache.effective_bpe - plan.effective_bpe) < 1e-12
    k_hat, v_hat = cache.dequantize()
    assert k_hat.shape == k.shape and v_hat.shape == v.shape
    assert k_hat.dtype == k.dtype and v_hat.dtype == v.dtype


def test_nvfp4_packed_bytes_includes_scales_and_global_scale() -> None:
    torch.set_num_threads(1)
    x = torch.randn(1, 1, 512, 64, dtype=torch.float16)
    q = quantize_nvfp4(x, block_size=16)
    # 32768 elems -> 16384 B codes + 2048 B FP8 block scales + 4 B FP32 global scale.
    assert nvfp4_packed_bytes(q) == 16384 + 2048 + 4
    empty = NVFP4Tensor(
        indices=torch.empty((0, 16), dtype=torch.uint8),
        block_scales=torch.empty(0, dtype=torch.float32),
        global_scale=torch.tensor(0.0, dtype=torch.float32),
        block_size=16,
        orig_shape=(1, 1, 0, 64),
        orig_numel=0,
        orig_dtype=torch.float16,
    )
    assert nvfp4_packed_bytes(empty) == 0


def test_score_kv_heads_separates_roles_and_gqa_max_protection() -> None:
    torch.set_num_threads(1)
    w = generate_multirole_kv_workload(seq_len=516, head_dim=64, num_sinks=4, seed=7)
    logits, _ = _attention_ref(w.q_rope, w.k_rope, w.v)
    probs = F.softmax(logits, dim=-1)
    scores = score_kv_heads(probs, n_kv_heads=8, num_sinks=4, residual_window=0, top_k_heavy=4, v=w.v)

    ret_scores = [scores[i].sensitivity for i, r in enumerate(w.roles) if r == "retrieval"]
    ent_scores = [scores[i].sensitivity for i, r in enumerate(w.roles) if r == "entity"]
    str_scores = [scores[i].sensitivity for i, r in enumerate(w.roles) if r.startswith("streaming")]
    assert min(ret_scores) > max(ent_scores)
    assert min(ent_scores) > max(str_scores)

    # GQA group (4 q-heads -> 1 kv-head): a single sharp query head must raise group sensitivity.
    seq_len = 64
    p_gqa = torch.full((1, 8, 4, seq_len), 1.0 / seq_len)
    # Group 1 (q-heads 4..7): put 100% mass on a single distant needle token for q-head 6 only.
    p_gqa[0, 6, :, :] = 0.0
    p_gqa[0, 6, :, 20] = 1.0
    gqa_scores = score_kv_heads(p_gqa, n_kv_heads=2, num_sinks=4, residual_window=0)
    assert gqa_scores[1].sensitivity > 0.8
    assert gqa_scores[0].sensitivity < 0.1

    # Purely local head inside residual_window must have zero distant_frac and sensitivity.
    p_local = torch.zeros(1, 1, 4, seq_len)
    p_local[:, :, :, -8:] = 1.0 / 8.0
    local_scores = score_kv_heads(p_local, n_kv_heads=1, num_sinks=4, residual_window=16)
    assert local_scores[0].distant_frac == 0.0
    assert local_scores[0].sensitivity == 0.0


def test_allocate_head_bitwidths_budget_and_infeasibility() -> None:
    torch.set_num_threads(1)
    w = generate_multirole_kv_workload(seq_len=516, head_dim=64, num_sinks=4, seed=7)
    logits, _ = _attention_ref(w.q_rope, w.k_rope, w.v)
    scores = score_kv_heads(F.softmax(logits, dim=-1), n_kv_heads=8, num_sinks=4, v=w.v)
    common = dict(seq_len=516, head_dim=64, batch_size=1, num_sinks=4, group_size=64, residual_window=0)

    p45 = allocate_head_bitwidths(scores, target_bpe=4.50, tiers=("kivi2", "nvfp4", "fp8"), **common)
    assert p45.effective_bpe <= 4.50
    assert p45.tier_counts == {"fp8": 2, "nvfp4": 2, "kivi2": 4}
    assert p45.tiers[0] == "fp8" and p45.tiers[4] == "fp8"

    p40 = allocate_head_bitwidths(scores, target_bpe=4.00, tiers=("kivi2", "nvfp4", "fp8"), **common)
    assert p40.effective_bpe <= 4.00
    assert p40.tier_counts == {"fp8": 2, "kivi2": 6}

    p_eo = allocate_head_bitwidths(
        scores, target_bpe=4.50, tiers=("kivi2", "nvfp4", "fp8"), policy="entropy_only", **common
    )
    assert p_eo.effective_bpe <= 4.50

    p_rand = allocate_head_bitwidths(
        scores, target_bpe=4.50, policy="random", seed=123, reference_plan=p45, **common
    )
    assert p_rand.total_bytes == p45.total_bytes
    assert p_rand.effective_bpe == pytest.approx(p45.effective_bpe)
    assert p_rand.tier_counts == p45.tier_counts

    with pytest.raises(ValueError, match="below minimum achievable"):
        allocate_head_bitwidths(scores, target_bpe=2.00, tiers=("kivi2", "nvfp4", "fp8"), **common)


def test_entropy_guided_beats_nvfp4_and_random_on_needle() -> None:
    torch.set_num_threads(1)
    w = generate_multirole_kv_workload(seq_len=516, head_dim=64, num_sinks=4, seed=7)
    logits, _ = _attention_ref(w.q_rope, w.k_rope, w.v)
    scores = score_kv_heads(F.softmax(logits, dim=-1), n_kv_heads=8, num_sinks=4, v=w.v)
    common = dict(seq_len=516, head_dim=64, batch_size=1, num_sinks=4, group_size=64, residual_window=0)

    p_ei = allocate_head_bitwidths(scores, target_bpe=4.50, tiers=("kivi2", "nvfp4", "fp8"), **common)
    p_nv = allocate_head_bitwidths(scores, target_bpe=5.00, policy="uniform_nvfp4", **common)
    p_fp8 = allocate_head_bitwidths(scores, target_bpe=9.00, policy="uniform_fp8", **common)
    p_rand = allocate_head_bitwidths(
        scores, target_bpe=4.50, policy="random", seed=123, reference_plan=p_ei, **common
    )

    m_ei = evaluate_mixed_kv_policy(w, p_ei, "ei")
    m_nv = evaluate_mixed_kv_policy(w, p_nv, "nvfp4")
    m_fp8 = evaluate_mixed_kv_policy(w, p_fp8, "fp8")
    m_rand = evaluate_mixed_kv_policy(w, p_rand, "rand")

    assert m_ei.effective_bpe <= 4.50
    assert m_ei.needle_cosine_sim >= 0.995
    assert m_ei.needle_cosine_sim > m_nv.needle_cosine_sim
    assert m_ei.needle_cosine_sim > m_rand.needle_cosine_sim
    assert m_ei.needle_rel_l2 < m_nv.needle_rel_l2
    assert m_ei.needle_rel_l2 < m_rand.needle_rel_l2
    assert abs(m_ei.needle_cosine_sim - m_fp8.needle_cosine_sim) < 1e-6


def test_pre_rope_k_and_axis_granularity_and_rademacher() -> None:
    torch.set_num_threads(1)
    w = generate_multirole_kv_workload(seq_len=516, head_dim=64, num_sinks=4, seed=7)
    logits, _ = _attention_ref(w.q_rope, w.k_rope, w.v)
    scores = score_kv_heads(F.softmax(logits, dim=-1), n_kv_heads=8, num_sinks=4, v=w.v)
    common = dict(seq_len=516, head_dim=64, batch_size=1, num_sinks=4, group_size=64, residual_window=0)

    p_ei = allocate_head_bitwidths(scores, target_bpe=4.50, tiers=("kivi2", "nvfp4", "fp8"), **common)
    m_pre = evaluate_mixed_kv_policy(w, p_ei, "pre", quantize_pre_rope=True)
    m_post = evaluate_mixed_kv_policy(w, p_ei, "post", quantize_pre_rope=False)
    assert m_pre.k_sqnr_db > m_post.k_sqnr_db + 2.0

    p_k2_std = allocate_head_bitwidths(
        scores, target_bpe=3.00, policy="uniform_kivi2", k_granularity="per_channel", v_granularity="per_token", **common
    )
    p_k2_swap = allocate_head_bitwidths(
        scores, target_bpe=3.00, policy="uniform_kivi2", k_granularity="per_token", v_granularity="per_channel", **common
    )
    m_std = evaluate_mixed_kv_policy(w, p_k2_std, "std", k_granularity="per_channel", v_granularity="per_token")
    m_swap = evaluate_mixed_kv_policy(w, p_k2_swap, "swap", k_granularity="per_token", v_granularity="per_channel")
    assert m_std.k_sqnr_db > m_swap.k_sqnr_db + 5.0
    assert m_std.v_sqnr_db > m_swap.v_sqnr_db + 2.0
    assert m_std.output_cosine_sim > m_swap.output_cosine_sim
    assert m_std.max_needle_logit_error < m_swap.max_needle_logit_error

    m_rht = evaluate_mixed_kv_policy(w, p_k2_std, "rht", use_rademacher=True)
    assert m_rht.total_bytes == m_std.total_bytes
    assert m_rht.output_cosine_sim > 0.85


def test_mla_kr_safety_and_fp8_ieee_crosscheck() -> None:
    torch.set_num_threads(1)
    r_fp8 = check_mla_kr_safety(seq_len=260, kr_tier="fp8", c_kv_tier="kivi2")
    r_k2 = check_mla_kr_safety(seq_len=260, kr_tier="kivi2", c_kv_tier="kivi2")
    assert r_fp8["kr_sqnr_db"] > r_k2["kr_sqnr_db"] + 15.0
    assert r_fp8["max_logit_error"] < r_k2["max_logit_error"]

    w = generate_multirole_kv_workload(seq_len=516, head_dim=64, num_sinks=4, seed=7)
    ieee = evaluate_uniform_fp8_ieee(w)
    assert 8.0 <= ieee["effective_bpe"] < 8.01
    assert ieee["needle_cosine_sim"] >= 0.995


def test_memory_scaling_and_run_benchmark_format() -> None:
    torch.set_num_threads(1)
    rows = estimate_kv_memory_scaling(model_key="llama3_70b", context_lengths=(32768, 131072))
    assert all(r["simulation_tag"] == "analytical_simulation_not_hardware_measurement" for r in rows)
    mixed_128k = next(
        r for r in rows if r["ctx_len"] == 131072 and r["label"] == "Mixed: 2 FP8 + 2 NVFP4 + 4 KIVI-2"
    )
    assert mixed_128k["effective_bpe"] < 4.50
    assert mixed_128k["ratio_vs_fp8"] > 1.75
    assert mixed_128k["gib_saved_vs_fp8"] > 8.0

    md = run_benchmark()
    assert "### " in md
    assert not any(line.startswith("## ") for line in md.splitlines())
    assert "analytical simulation, not hardware measurement" in md
