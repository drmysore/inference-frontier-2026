"""Unit and numerical benchmark tests for late-December 2026 Spec-MK & Adaptive MoE."""

from __future__ import annotations

import json

import pytest
import torch

from inference_frontier.dec2026_spec_moe import (
    AdaptiveBitBudgetMoELayer,
    ExactSpeculativeVerifier,
    HardwareProfile,
    ProgressiveBitPlaneQuantizer,
    ProgressivePlaneCache,
    SpecMKConfig,
    SpecMKPersistentScheduler,
    allocate_expert_bits_dp,
    run_dec2026_spec_moe_benchmarks,
)


# ---------------------------------------------------------------------------
# Part 1: Spec-MK (arXiv:2612.30452) Tests
# ---------------------------------------------------------------------------


def test_spec_mk_exact_equivalence_100_steps() -> None:
    """Spec-MK fused fallback execution must match serial speculative decoding with 0.0 divergence."""
    verifier = ExactSpeculativeVerifier(
        vocab_size=64,
        d_model=32,
        n_heads=2,
        target_layers=2,
        draft_layers=1,
        draft_noise_std=0.08,
        seed=42,
    )
    for early_draft in (True, False):
        report = verifier.verify_equivalence(
            num_steps=100,
            gamma=4,
            prompt_tokens=(1, 5, 9, 13),
            seed=42,
            speculative_early_draft=early_draft,
        )
        assert report["num_steps"] == 100
        assert report["token_mismatches"] == 0
        assert report["next_draft_mismatches"] == 0
        assert report["max_logit_diff"] == 0.0
        assert report["max_draft_prob_diff"] == 0.0
        assert report["max_kv_diff"] == 0.0
        assert report["fallback_skip_rate"] == pytest.approx(4.0 / 5.0)
        assert report["total_emitted_tokens"] > 150
        # All stopping positions k in {0, 1, 2, 3, 4} should be exercised over 100 steps
        assert all(count > 0 for count in report["stop_position_histogram"])


def test_spec_mk_fallback_skip_logic_and_kv_rollback() -> None:
    """Verify exact fallback skip counts and KV rollback lengths for k=0, mid-k, and k=gamma."""
    verifier = ExactSpeculativeVerifier(vocab_size=48, d_model=24, n_heads=2, seed=7)
    gamma = 4
    prompt = (2, 4, 6, 8)
    anchor, draft_tokens, draft_probs, target_kv, draft_kv = verifier.init_state(
        prompt, gamma=gamma, seed=7
    )
    base_len = len(prompt) - 1  # 3

    # Force full acceptance (u_accept all 0.0) -> stop_k == gamma, rollback == 0
    s_acc, s_tkv_acc, s_dkv_acc = verifier.serial_step(
        anchor, draft_tokens, draft_probs, target_kv, draft_kv,
        u_accept=[0.0] * gamma, u_resample=0.37, next_draft_u=[0.2, 0.4, 0.6, 0.8],
    )
    f_acc, f_tkv_acc, f_dkv_acc = verifier.fused_spec_mk_step(
        anchor, draft_tokens, draft_probs, target_kv, draft_kv,
        u_accept=[0.0] * gamma, u_resample=0.37, next_draft_u=[0.2, 0.4, 0.6, 0.8],
        enable_fallback_skip=True, speculative_early_draft=True,
    )
    assert f_acc.stopping_position == gamma
    assert f_acc.rollback_tokens == 0
    assert f_acc.target_kv_len == base_len + gamma + 1
    assert f_acc.draft_kv_len == base_len + gamma + 1 + gamma
    assert f_acc.executed_fallback_branches == 1
    assert f_acc.skipped_fallback_branches == gamma
    assert f_acc.total_fallback_slots == gamma + 1
    assert f_acc.speculative_early_hit is True
    assert f_acc.emitted_tokens == s_acc.emitted_tokens
    assert f_acc.next_draft_tokens == s_acc.next_draft_tokens
    assert torch.equal(f_tkv_acc[0][0], s_tkv_acc[0][0])
    assert torch.equal(f_dkv_acc[0][0], s_dkv_acc[0][0])

    # Force immediate rejection at k=0 by making q_draft place mass 1.0 on draft_tokens[0]
    # while target assigns much lower probability, and u_accept[0] = 0.999999.
    skewed_q = torch.full_like(draft_probs, 1e-6)
    skewed_q[:, 0] = 1.0 - 1e-6 * (verifier.vocab_size - 1)
    forced_draft = [0] * gamma
    s_rej, s_tkv_rej, s_dkv_rej = verifier.serial_step(
        anchor, forced_draft, skewed_q, target_kv, draft_kv,
        u_accept=[0.999999] * gamma, u_resample=0.5, next_draft_u=[0.1, 0.3, 0.5, 0.7],
    )
    f_rej_skip, f_tkv_rej, f_dkv_rej = verifier.fused_spec_mk_step(
        anchor, forced_draft, skewed_q, target_kv, draft_kv,
        u_accept=[0.999999] * gamma, u_resample=0.5, next_draft_u=[0.1, 0.3, 0.5, 0.7],
        enable_fallback_skip=True, speculative_early_draft=True,
    )
    f_rej_noskip, _, _ = verifier.fused_spec_mk_step(
        anchor, forced_draft, skewed_q, target_kv, draft_kv,
        u_accept=[0.999999] * gamma, u_resample=0.5, next_draft_u=[0.1, 0.3, 0.5, 0.7],
        enable_fallback_skip=False, speculative_early_draft=False,
    )
    assert f_rej_skip.stopping_position == 0
    assert f_rej_skip.rollback_tokens == gamma
    assert f_rej_skip.target_kv_len == base_len + 1
    assert f_rej_skip.skipped_fallback_branches == gamma
    assert f_rej_skip.executed_fallback_branches == 1
    assert f_rej_skip.speculative_early_hit is False
    assert f_rej_skip.emitted_tokens == s_rej.emitted_tokens == f_rej_noskip.emitted_tokens
    assert torch.equal(f_tkv_rej[0][0], s_tkv_rej[0][0])
    assert torch.equal(f_dkv_rej[0][0], s_dkv_rej[0][0])

    # Without fallback skip, all gamma+1 branches execute and 0 are skipped
    assert f_rej_noskip.executed_fallback_branches == gamma + 1
    assert f_rej_noskip.skipped_fallback_branches == 0
    assert f_rej_noskip.fallback_skip_rate == 0.0


def test_spec_mk_scheduler_b200_and_mi350x_speedup_and_utilization() -> None:
    """Spec-MK must achieve >1.25x speedup over serial vLLM and SGLang on B200 & MI350X."""
    for hw_name in ("nvidia_b200", "amd_mi350x"):
        scheduler = SpecMKPersistentScheduler(hw_name)
        results = scheduler.sweep(batch_sizes=(1, 2, 3, 4), gammas=(3, 4, 6), acceptance_rate=0.78)
        assert len(results) == 12
        for r in results:
            assert r.speedup_vs_vllm > 1.25
            assert r.speedup_vs_sglang > 1.25
            assert r.speedup_vs_serial_mk > 1.05
            assert r.spec_mk.step_latency_ms < r.serial_megakernel.step_latency_ms
            assert r.serial_megakernel.step_latency_ms < r.sglang.step_latency_ms
            assert r.sglang.step_latency_ms < r.vllm.step_latency_ms
            assert r.launch_overhead_saved_ms_vs_vllm > 1.0
            assert r.launch_overhead_saved_ms_vs_sglang > 0.2
            assert r.spec_mk.sm_utilization > r.vllm.sm_utilization
            assert r.spec_mk.sm_utilization > r.sglang.sm_utilization
            assert r.spec_mk.overlapped_draft_ms > 0.0
            assert r.fallback_skip_rate == pytest.approx(r.gamma / float(r.gamma + 1))


def test_spec_mk_scheduler_disabling_fallback_skip_degrades_latency() -> None:
    """Disabling skippable fallback branches must increase Spec-MK step latency."""
    sched = SpecMKPersistentScheduler(HardwareProfile.nvidia_b200())
    with_skip = sched.compare(SpecMKConfig(gamma=4, batch_size=1, enable_fallback_skip=True))
    without_skip = sched.compare(SpecMKConfig(gamma=4, batch_size=1, enable_fallback_skip=False))
    assert with_skip.spec_mk.step_latency_ms < without_skip.spec_mk.step_latency_ms
    assert with_skip.fallback_skip_rate == pytest.approx(0.8)
    assert without_skip.fallback_skip_rate == 0.0


def test_spec_mk_config_and_hardware_validation_edge_cases() -> None:
    """Test HardwareProfile and SpecMKConfig validation and boundary formulas."""
    assert HardwareProfile.from_name("B200").name == "nvidia_b200"
    assert HardwareProfile.from_name("mi350x").name == "amd_mi350x"

    with pytest.raises(ValueError):
        HardwareProfile.from_name("unknown_gpu")
    with pytest.raises(ValueError):
        SpecMKConfig(gamma=0)
    with pytest.raises(ValueError):
        SpecMKConfig(batch_size=0)
    with pytest.raises(ValueError):
        SpecMKConfig(acceptance_rate=0.0)
    with pytest.raises(ValueError):
        SpecMKConfig(acceptance_rate=1.2)

    cfg_perfect = SpecMKConfig(gamma=5, acceptance_rate=1.0)
    assert cfg_perfect.expected_tokens_per_step == pytest.approx(6.0)
    cfg_half = SpecMKConfig(gamma=3, acceptance_rate=0.5)
    assert cfg_half.expected_tokens_per_step == pytest.approx((1.0 - 0.5**4) / 0.5)


# ---------------------------------------------------------------------------
# Part 2: Adaptive Progressive 2/3/4-Bit On-Device MoE (arXiv:2612.31103) Tests
# ---------------------------------------------------------------------------


def test_progressive_bitplane_quantizer_sqnr_monotonicity_and_packing() -> None:
    """Verify real bit-packed sizes, exact delta bytes, and strict SQNR monotonicity (2b < 3b < 4b)."""
    gen = torch.Generator().manual_seed(123)
    weight = torch.randn((128, 128), generator=gen) * 0.1
    quant = ProgressiveBitPlaneQuantizer(group_size=64)
    planes = quant.pack(weight)

    numel = weight.numel()
    assert planes.base_2bit_packed.dtype == torch.uint8
    assert planes.refine_3bit_packed.dtype == torch.uint8
    assert planes.refine_4bit_packed.dtype == torch.uint8
    assert planes.base_2bit_packed.numel() == numel // 4
    assert planes.refine_3bit_packed.numel() == numel // 8
    assert planes.refine_4bit_packed.numel() == numel // 8

    # Progressive delta byte checks
    assert planes.delta_bytes(0, 2) == planes.plane_bytes(2)
    assert planes.delta_bytes(2, 3) == planes.plane_bytes(3)
    assert planes.delta_bytes(3, 4) == planes.plane_bytes(4)
    assert planes.delta_bytes(2, 4) == planes.plane_bytes(3) + planes.plane_bytes(4)
    assert planes.delta_bytes(4, 2) == 0
    assert planes.delta_bytes(3, 3) == 0

    # Strict SQNR monotonicity (~6 dB per additional bit-plane)
    sqnrs = quant.evaluate_tiers(weight)
    assert sqnrs[2] < sqnrs[3] < sqnrs[4]
    assert (sqnrs[3] - sqnrs[2]) > 5.0
    assert (sqnrs[4] - sqnrs[3]) > 5.0

    # Non-multiple-of-group-size shape must round-trip cleanly
    odd_weight = torch.randn((17, 19), generator=gen)
    odd_planes = quant.pack(odd_weight)
    for b in (2, 3, 4):
        rec = quant.reconstruct(odd_planes, b)
        assert rec.shape == odd_weight.shape
        assert torch.isfinite(rec).all()


def test_progressive_bitplane_quantizer_edge_cases() -> None:
    """Constant, all-zero, and invalid inputs should be handled cleanly."""
    quant = ProgressiveBitPlaneQuantizer(group_size=32)

    zeros = torch.zeros((16, 16))
    p_zero = quant.pack(zeros)
    for b in (2, 3, 4):
        rec = quant.reconstruct(p_zero, b)
        assert torch.equal(rec, zeros)

    const = torch.full((16, 16), -3.25)
    p_const = quant.pack(const)
    for b in (2, 3, 4):
        rec = quant.reconstruct(p_const, b)
        assert torch.allclose(rec, const, atol=1e-2)

    with pytest.raises(ValueError):
        ProgressiveBitPlaneQuantizer(group_size=10)
    with pytest.raises(ValueError):
        quant.pack(torch.empty((0, 8)))
    with pytest.raises(ValueError):
        quant.reconstruct(p_zero, 5)  # type: ignore[arg-type]


def test_progressive_plane_cache_delta_reads_and_tier_shedding() -> None:
    """Cache must fetch only missing bit-planes and shed upper refinement planes before 2-bit base."""
    sizes = {2: 200, 3: 100, 4: 100}
    cache = ProgressivePlaneCache(capacity_bytes=500)

    # 1. Cold read of expert 0 at 2-bit -> reads 200 bytes
    assert cache.access_expert(0, 2, sizes) == 200
    assert cache.cached_precision(0) == 2
    assert cache.delta_upgrade_reads == 0

    # 2. Upgrade expert 0 from 2-bit -> 3-bit -> reads ONLY 100 bytes (delta!)
    assert cache.access_expert(0, 3, sizes) == 100
    assert cache.cached_precision(0) == 3
    assert cache.delta_upgrade_reads == 1

    # 3. Upgrade expert 0 from 3-bit -> 4-bit -> reads ONLY 100 bytes (delta!)
    assert cache.access_expert(0, 4, sizes) == 100
    assert cache.cached_precision(0) == 4
    assert cache.delta_upgrade_reads == 2

    # 4. Reuse expert 0 at 2-bit or 4-bit -> 0 bytes read (cache hit!)
    assert cache.access_expert(0, 2, sizes) == 0
    assert cache.access_expert(0, 4, sizes) == 0

    # 5. Skip (0-bit) reads 0 bytes
    assert cache.access_expert(1, 0, sizes) == 0

    # 6. Memory pressure: bringing in expert 1 at 2-bit (200 bytes) when used=400/500
    #    must shed expert 0's 4-bit plane (100 bytes) first, keeping expert 0's base 2-bit!
    assert cache.access_expert(1, 2, sizes) == 200
    assert cache.used_bytes <= 500
    assert cache.cached_precision(1) == 2
    assert cache.cached_precision(0) == 3  # 4-bit shed, 2-bit & 3-bit preserved!

    # 7. Atomic monolithic cache never performs delta upgrade reads
    mono = ProgressivePlaneCache(capacity_bytes=500, atomic_monolithic=True)
    assert mono.access_expert(0, 4, sizes) == 400
    assert mono.access_expert(0, 4, sizes) == 0
    assert mono.delta_upgrade_reads == 0


def test_allocate_expert_bits_dp_prioritizes_heavy_experts_and_respects_budget() -> None:
    """Rate-distortion DP should assign 4-bit to top experts, skip/2-bit tail, and stay <= budget."""
    skewed_weights = [0.42, 0.24, 0.14, 0.08, 0.05, 0.03, 0.02, 0.02]

    for budget in (16, 20, 24):
        bits = allocate_expert_bits_dp(skewed_weights, bit_budget=budget)
        assert len(bits) == len(skewed_weights)
        assert sum(bits) <= budget
        assert all(b in (0, 2, 3, 4) for b in bits)
        # Monotonic precision ordering for sorted descending router weights
        assert bits == sorted(bits, reverse=True)
        # Top expert must get full 4-bit precision
        assert bits[0] == 4

    # Budget=16 should skip at least one low-weight tail expert so top experts stay 4-bit
    bits_16 = allocate_expert_bits_dp(skewed_weights, bit_budget=16)
    assert 0 in bits_16
    assert bits_16[0] == 4 and bits_16[1] == 4

    # Edge cases
    assert allocate_expert_bits_dp(skewed_weights, bit_budget=0) == [0] * 8
    assert allocate_expert_bits_dp(skewed_weights, bit_budget=1) == [0] * 8
    assert allocate_expert_bits_dp(skewed_weights, bit_budget=40) == [4] * 8
    assert allocate_expert_bits_dp([], bit_budget=16) == []


def test_adaptive_moe_beats_uniform_low_bit_at_matched_budget() -> None:
    """At identical total bit budgets (16b & 24b), Adaptive Progressive MoE beats Uniform low-bit."""
    moe = AdaptiveBitBudgetMoELayer(
        d_model=64, d_ff=128, num_experts=24, top_k=8, group_size=32, router_temperature=0.35, seed=11
    )
    gen = torch.Generator().manual_seed(11)
    x = torch.randn((48, 64), generator=gen)
    ref = moe.forward_fp32(x)

    u2 = moe.evaluate_mode(x, mode="uniform_2bit", bit_budget=16, fp32_reference=ref)
    a16 = moe.evaluate_mode(x, mode="adaptive", bit_budget=16, fp32_reference=ref)
    assert a16.mean_bits_per_token <= u2.mean_bits_per_token + 1e-9
    assert a16.cosine_similarity > u2.cosine_similarity
    assert a16.mse < u2.mse

    u3 = moe.evaluate_mode(x, mode="uniform_3bit", bit_budget=24, fp32_reference=ref)
    a24 = moe.evaluate_mode(x, mode="adaptive", bit_budget=24, fp32_reference=ref)
    assert a24.mean_bits_per_token <= u3.mean_bits_per_token + 1e-9
    assert a24.cosine_similarity > u3.cosine_similarity
    assert a24.mse < u3.mse


def test_adaptive_moe_cuts_storage_traffic_and_amplifies_cache_hits() -> None:
    """Adaptive Progressive MoE must cut storage traffic >1.5x vs Uniform 4-Bit while preserving accuracy."""
    moe = AdaptiveBitBudgetMoELayer(
        d_model=96, d_ff=192, num_experts=32, top_k=8, group_size=32, router_temperature=0.35, seed=42
    )
    gen = torch.Generator().manual_seed(42)
    # Topical bursts for realistic sequence locality
    centers = torch.randn((6, 96), generator=gen) * 1.4
    x = torch.stack([centers[(t // 8) % 6] + 0.55 * torch.randn(96, generator=gen) for t in range(80)])

    bench = moe.benchmark_budgets(x, budgets=(16, 20, 24), cache_fraction=0.30)
    modes = bench["modes"]
    assert modes["uniform_4bit"]["delta_upgrade_reads"] == 0

    for label in ("adaptive_16", "adaptive_20", "adaptive_24"):
        m = modes[label]
        assert m["storage_traffic_reduction_vs_uniform4"] > 1.5
        assert m["cache_hit_amplification_vs_uniform4"] > 1.0
        assert m["delta_upgrade_reads"] > 0
        assert m["cosine_similarity"] > 0.98

    # Higher bit budget yields monotonically better cosine similarity and lower MSE
    assert (
        modes["adaptive_16"]["cosine_similarity"]
        < modes["adaptive_20"]["cosine_similarity"]
        < modes["adaptive_24"]["cosine_similarity"]
    )
    assert modes["adaptive_16"]["mse"] > modes["adaptive_20"]["mse"] > modes["adaptive_24"]["mse"]


def test_adaptive_moe_edge_cases_and_forward_api() -> None:
    """Verify nn.Module forward, single-token batch, zero-capacity cache, and input validation."""
    moe = AdaptiveBitBudgetMoELayer(d_model=32, d_ff=64, num_experts=8, top_k=4, group_size=16, seed=3)
    x_one = torch.randn((1, 32))
    out = moe(x_one)
    assert out.shape == (1, 32)
    assert torch.isfinite(out).all()

    res_nocache = moe.evaluate_mode(x_one, mode="adaptive", bit_budget=10, cache_budget_bytes=0)
    assert res_nocache.byte_cache_hit_rate == 0.0
    assert res_nocache.storage_bytes_read == res_nocache.total_requested_bytes
    assert res_nocache.mean_bits_per_token <= 10.0

    with pytest.raises(ValueError):
        moe.forward_fp32(torch.randn((2, 16)))  # wrong d_model
    with pytest.raises(ValueError):
        AdaptiveBitBudgetMoELayer(num_experts=4, top_k=8)
    with pytest.raises(ValueError):
        moe.evaluate_mode(x_one, mode="invalid_mode")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Part 3: End-to-End Benchmark Runner Test
# ---------------------------------------------------------------------------


def test_run_dec2026_spec_moe_benchmarks_end_to_end() -> None:
    """Unified benchmark runner returns clean JSON-serializable numbers passing all targets."""
    res = run_dec2026_spec_moe_benchmarks(seed=42)
    # Must be cleanly JSON-serializable
    encoded = json.dumps(res)
    assert len(encoded) > 500

    eq = res["spec_mk_equivalence"]
    assert eq["token_mismatches"] == 0
    assert eq["max_logit_diff"] == 0.0
    assert eq["max_kv_diff"] == 0.0
    assert eq["fallback_skip_rate"] == pytest.approx(0.8)

    for hw in ("nvidia_b200", "amd_mi350x"):
        s = res["spec_mk_scheduler"][hw]
        assert s["min_speedup_vs_vllm"] > 1.25
        assert s["min_speedup_vs_sglang"] > 1.25
        assert s["min_speedup_vs_serial_mk"] > 1.05
        assert len(s["rows"]) == 12

    q = res["progressive_quantizer"]
    assert q["monotonic_sqnr"] is True
    assert q["sqnr_2bit_db"] < q["sqnr_3bit_db"] < q["sqnr_4bit_db"]

    moe_modes = res["adaptive_moe"]["modes"]
    assert moe_modes["adaptive_16"]["cosine_similarity"] > moe_modes["uniform_2bit"]["cosine_similarity"]
    assert moe_modes["adaptive_24"]["cosine_similarity"] > moe_modes["uniform_3bit"]["cosine_similarity"]
    assert moe_modes["adaptive_24"]["storage_traffic_reduction_vs_uniform4"] > 1.5
    assert moe_modes["adaptive_20"]["storage_traffic_reduction_vs_uniform4"] > 1.5
    assert moe_modes["adaptive_16"]["storage_traffic_reduction_vs_uniform4"] > 1.5
