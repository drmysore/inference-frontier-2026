"""Tests for the Wave-2 cost-aware adaptive speculative decoding switcher."""

from __future__ import annotations

import pytest
import torch

from inference_frontier.adaptive_spec_router import (
    ALL_METHODS,
    DEFAULT_SLO_MS_DENSE,
    DEFAULT_SLO_MS_MOE_OFFLOAD,
    STATIC_POLICIES,
    AdaptiveSpecRouter,
    MoEUnionConfig,
    RouterConfig,
    SpecArm,
    WorkloadSegment,
    build_default_arms,
    build_diurnal_batch_schedule,
    build_diurnal_only_stream,
    build_mixed_drift_stream,
    derive_family_acceptance,
    evaluate_arm,
    moe_expert_union_multiplier,
    resolve_arm_config,
    run_benchmark,
    simulate_router_stream,
    verify_multiswitch_lossless,
)
from inference_frontier.cost_model import estimate_token_cost
from inference_frontier.dflash_online import (
    CostModel as OnlineCycleCostModel,
    make_default_regimes,
    optimal_block_size,
    regime_acceptance_vector,
)
from inference_frontier.hw_sim import MODEL_PRESETS, estimate_roofline
from inference_frontier.spec_compare import simulate_spec_method


@pytest.fixture(autouse=True)
def _single_thread_torch() -> None:
    torch.set_num_threads(1)


def test_baseline_ar_and_cost_model_exact_parity() -> None:
    ar_arm = SpecArm("none", 0, 0, 0, 0, "Baseline AR")
    for hw in ("h200", "gb200_nvl72_gpu"):
        for b in (1, 16, 64, 128):
            ev = evaluate_arm(ar_arm, "llama3_70b", hw, "fp8", batch_size=b, seq_len=2048)
            rf = estimate_roofline("llama3_70b", hw, "fp8", batch_size=b, seq_len=2048, disagg_pd=True)
            sp = simulate_spec_method("none", "llama3_70b", hw, "fp8", batch_size=b, seq_len=2048, disagg_pd=True)
            cm = estimate_token_cost(hw, "llama3_70b", "fp8", batch_size=b, seq_len=2048, spec_speedup=1.0, utilization=1.0, disagg_pd=True)

            assert ev.speedup_vs_ar == pytest.approx(1.0, abs=1e-12)
            assert ev.ar_baseline_ms == pytest.approx(rf.tpot_ms, rel=1e-12)
            assert ev.tpot_ms == pytest.approx(sp.ar_baseline_ms, rel=1e-12)
            assert ev.output_usd_per_1m == pytest.approx(cm.output_usd_per_1m, rel=1e-12)
            assert ev.effective_tok_s == pytest.approx(cm.decode_tok_s, rel=1e-12)

    # Stream accounting must match cost_model.estimate_token_cost exactly on a stationary batch.
    code = make_default_regimes(max_block_size=16)[0]
    seg = [WorkloadSegment(regime=code, batch_size=16, num_cycles=50, ngram_match_prob=0.12)]
    res = simulate_router_stream(seg, "static_none", "llama3_70b", "h200", "fp8", seq_len=2048)
    cm16 = estimate_token_cost("h200", "llama3_70b", "fp8", batch_size=16, seq_len=2048, utilization=1.0, disagg_pd=True)
    assert res.usd_per_1m_tokens == pytest.approx(cm16.output_usd_per_1m, rel=1e-12)
    assert res.effective_tok_s == pytest.approx(cm16.decode_tok_s, rel=1e-12)


def test_medusa_rs_and_wave1_acceptance_reuse() -> None:
    med_arm = SpecArm("medusa", 4, 24, 1, 1, "Medusa-RS (4H tree)")
    med_cfg = resolve_arm_config(med_arm)
    assert "Medusa-RS" in med_cfg.label
    assert med_cfg.draft_head_count == 4

    med_compact = resolve_arm_config(SpecArm("medusa", 2, 6, 1, 1, "Medusa-RS (2H compact)"))
    assert med_compact.draft_head_count == 2

    reg = make_default_regimes(max_block_size=16)[0]
    fams = derive_family_acceptance(reg, aligned_to=reg.name, max_depth=16)
    expected_df = regime_acceptance_vector(reg, aligned_to=reg.name, gamma=4.0, ref_gamma=4.0)
    assert fams["dflash"] == pytest.approx(expected_df, abs=1e-12)
    assert all(fams["eagle3"][k] >= fams["dflash"][k] >= fams["medusa"][k] for k in range(16))

    arms = build_default_arms()
    router = AdaptiveSpecRouter(arms, RouterConfig(), prior_alpha_vec=expected_df)
    cm = OnlineCycleCostModel()
    assert router.select_block_for_dflash(cm) == optimal_block_size(
        expected_df, cost_model=cm, min_block_size=1, max_block_size=16
    )


def test_moe_active_expert_union_penalty() -> None:
    dense = MODEL_PRESETS["llama3_70b"]
    moe = MODEL_PRESETS["deepseek_v4_1_flash_763b_a16b"]
    union_on = MoEUnionConfig(enabled=True, n_experts=256, top_k=6, shared_frac=0.20, rho_batch=0.30, rho_seq=0.30)
    union_off = MoEUnionConfig(enabled=False)

    assert moe_expert_union_multiplier(dense, 1, 17.0, union_on) == 1.0
    assert moe_expert_union_multiplier(moe, 1, 1.0, union_on) == 1.0
    assert moe_expert_union_multiplier(moe, 1, 17.0, union_off) == 1.0

    m_small = moe_expert_union_multiplier(moe, 1, 3.0, union_on)
    m_mid = moe_expert_union_multiplier(moe, 1, 9.0, union_on)
    m_large = moe_expert_union_multiplier(moe, 1, 17.0, union_on)
    cap = moe.total_params_b / moe.active_params_b
    assert 1.0 < m_small < m_mid < m_large <= cap

    df16 = SpecArm("dflash", 16, 16, 1, 16, "DFlash (blk-16)")
    reg = make_default_regimes(max_block_size=16)[0]
    ev_off = evaluate_arm(df16, moe, "h200", "fp8", 1, 4096, reg.aligned_alpha, router_cfg=RouterConfig(moe_union=union_off))
    ev_on = evaluate_arm(df16, moe, "h200", "fp8", 1, 4096, reg.aligned_alpha, router_cfg=RouterConfig(moe_union=union_on))
    assert ev_on.moe_union_mult > 1.0
    assert ev_on.verify_ms > ev_off.verify_ms
    assert ev_on.output_usd_per_1m > ev_off.output_usd_per_1m

    # Router under MoE union beats every static baseline and stays <= 1.05x oracle.
    segs = build_mixed_drift_stream(num_cycles=4000)
    cfg = RouterConfig(tpot_slo_ms=DEFAULT_SLO_MS_MOE_OFFLOAD, moe_union=union_on)
    oracle = simulate_router_stream(segs, "oracle", moe, "h200", "fp8", 4096, router_cfg=cfg)
    adap = simulate_router_stream(segs, "adaptive", moe, "h200", "fp8", 4096, router_cfg=cfg, oracle_usd_per_1m=oracle.usd_per_1m_tokens)
    best_static = min(
        simulate_router_stream(segs, p, moe, "h200", "fp8", 4096, router_cfg=cfg).usd_per_1m_tokens
        for p in ("static_none", "static_ngram", "static_eagle3", "static_dflash")
    )
    assert adap.oracle_cost_ratio <= 1.05
    assert adap.usd_per_1m_tokens < best_static
    assert adap.high_batch_slowdown_cycles == 0


def test_dense_mixed_drift_and_gb200_criteria() -> None:
    segs = build_mixed_drift_stream(num_cycles=10_000)
    diurnal = build_diurnal_only_stream(num_cycles=10_000, regime_name="code")
    sched = build_diurnal_batch_schedule(10_000)
    assert sched[0] == 1 and max(sched) == 128 and sched[-1] == 1

    cfg = RouterConfig(tpot_slo_ms=DEFAULT_SLO_MS_DENSE)
    oracle_m = simulate_router_stream(segs, "oracle", "llama3_70b", "h200", "fp8", 2048, router_cfg=cfg)
    adap_m = simulate_router_stream(
        segs, "adaptive", "llama3_70b", "h200", "fp8", 2048, router_cfg=cfg,
        oracle_usd_per_1m=oracle_m.usd_per_1m_tokens,
    )
    best_static = min(
        simulate_router_stream(segs, p, "llama3_70b", "h200", "fp8", 2048, router_cfg=cfg).usd_per_1m_tokens
        for p in STATIC_POLICIES
    )
    assert adap_m.oracle_cost_ratio <= 1.05
    assert adap_m.usd_per_1m_tokens < best_static
    assert adap_m.high_batch_slowdown_cycles == 0
    assert (adap_m.high_batch_min_speedup or 0.0) >= 1.0
    assert adap_m.slo_compliance_pct >= 99.0

    # Pure diurnal code stream also has zero high-B regression and <= 1.05x oracle.
    oracle_d = simulate_router_stream(diurnal, "oracle", "llama3_70b", "h200", "fp8", 2048, router_cfg=cfg)
    adap_d = simulate_router_stream(
        diurnal, "adaptive", "llama3_70b", "h200", "fp8", 2048, router_cfg=cfg,
        oracle_usd_per_1m=oracle_d.usd_per_1m_tokens,
    )
    assert adap_d.oracle_cost_ratio <= 1.05
    assert adap_d.high_batch_slowdown_cycles == 0

    # GB200 anti-starvation check: stays <= 1.05x oracle with 0 slow cycles.
    oracle_g = simulate_router_stream(segs, "oracle", "llama3_70b", "gb200_nvl72_gpu", "fp8", 2048, router_cfg=cfg)
    adap_g = simulate_router_stream(
        segs, "adaptive", "llama3_70b", "gb200_nvl72_gpu", "fp8", 2048, router_cfg=cfg,
        oracle_usd_per_1m=oracle_g.usd_per_1m_tokens,
    )
    assert adap_g.oracle_cost_ratio <= 1.05
    assert adap_g.high_batch_slowdown_cycles == 0

    # Without ngram, adaptive falls back cleanly to AR ("none") at dense B >= 64
    # (on fixed-depth dflash-16 diurnal code and on mixed noisy_chat segments).
    cfg_no_ng = RouterConfig(tpot_slo_ms=DEFAULT_SLO_MS_DENSE, allow_ngram=False)
    adap_no_ng_mixed = simulate_router_stream(segs, "adaptive", "llama3_70b", "h200", "fp8", 2048, router_cfg=cfg_no_ng)
    assert adap_no_ng_mixed.method_share["none"] > 0.05
    assert adap_no_ng_mixed.high_batch_slowdown_cycles == 0

    cfg_fixed_no_ng = RouterConfig(tpot_slo_ms=DEFAULT_SLO_MS_DENSE, allow_ngram=False, allow_depth_trim=False)
    adap_fixed_no_ng = simulate_router_stream(diurnal, "adaptive", "llama3_70b", "h200", "fp8", 2048, router_cfg=cfg_fixed_no_ng)
    assert adap_fixed_no_ng.method_share["none"] > 0.20
    assert adap_fixed_no_ng.high_batch_slowdown_cycles == 0


def test_ablations_crossover_hysteresis_and_depth_trim() -> None:
    segs = build_mixed_drift_stream(num_cycles=10_000)
    cfg = RouterConfig(tpot_slo_ms=DEFAULT_SLO_MS_DENSE)
    oracle = simulate_router_stream(segs, "oracle", "llama3_70b", "h200", "fp8", 2048, router_cfg=cfg)
    adap = simulate_router_stream(segs, "adaptive", "llama3_70b", "h200", "fp8", 2048, router_cfg=cfg, oracle_usd_per_1m=oracle.usd_per_1m_tokens)
    acc_only = simulate_router_stream(segs, "ablation_acceptance_only", "llama3_70b", "h200", "fp8", 2048, router_cfg=cfg, oracle_usd_per_1m=oracle.usd_per_1m_tokens)
    zero_hyst = simulate_router_stream(segs, "ablation_zero_hysteresis", "llama3_70b", "h200", "fp8", 2048, router_cfg=cfg, oracle_usd_per_1m=oracle.usd_per_1m_tokens)
    fixed_d = simulate_router_stream(segs, "ablation_fixed_depth", "llama3_70b", "h200", "fp8", 2048, router_cfg=cfg, oracle_usd_per_1m=oracle.usd_per_1m_tokens)

    assert acc_only.high_batch_slowdown_cycles > 0
    assert acc_only.usd_per_1m_tokens > adap.usd_per_1m_tokens * 2.0

    switch_cut = 1.0 - adap.switches / zero_hyst.switches
    cost_penalty = adap.usd_per_1m_tokens / zero_hyst.usd_per_1m_tokens - 1.0
    assert switch_cut >= 0.50
    assert cost_penalty <= 0.02

    assert adap.usd_per_1m_tokens < fixed_d.usd_per_1m_tokens


def test_anti_starvation_probe_recovers_after_noisy_chat() -> None:
    regs = {r.name: r for r in make_default_regimes(max_block_size=16)}
    segs = [
        WorkloadSegment(regime=regs["noisy_chat"], batch_size=24, num_cycles=200, ngram_match_prob=0.0),
        WorkloadSegment(regime=regs["code"], batch_size=4, num_cycles=400, ngram_match_prob=0.0),
    ]
    cfg = RouterConfig(tpot_slo_ms=DEFAULT_SLO_MS_DENSE, allow_ngram=False, probe_interval=32)
    adap = simulate_router_stream(segs, "adaptive", "llama3_70b", "h200", "fp8", 2048, router_cfg=cfg)
    assert adap.method_share["dflash"] > 0.50
    assert adap.high_batch_slowdown_cycles == 0


def test_verify_multiswitch_lossless_tv_bound() -> None:
    res = verify_multiswitch_lossless(n_trials=20_000, vocab_size=16, switch_interval=500, seed=2026)
    assert res.total_variation <= 0.01
    assert res.num_switches > 0
    assert set(res.method_counts.keys()) == set(ALL_METHODS)
    assert all(res.method_counts[m] == 4000 for m in ALL_METHODS)


def test_validation_errors() -> None:
    with pytest.raises(ValueError):
        MoEUnionConfig(n_experts=0)
    with pytest.raises(ValueError):
        MoEUnionConfig(n_experts=16, top_k=32)
    with pytest.raises(ValueError):
        RouterConfig(hysteresis_delta=1.0)
    with pytest.raises(ValueError):
        RouterConfig(tpot_slo_ms=-1.0)
    with pytest.raises(ValueError):
        build_diurnal_batch_schedule(num_cycles=2)
    reg = make_default_regimes(max_block_size=16)[0]
    with pytest.raises(ValueError):
        WorkloadSegment(regime=reg, batch_size=0, num_cycles=10, ngram_match_prob=0.1)
    with pytest.raises(ValueError):
        simulate_router_stream([], "adaptive")
    with pytest.raises(ValueError):
        simulate_router_stream(
            [WorkloadSegment(regime=reg, batch_size=1, num_cycles=5, ngram_match_prob=0.1)],
            "unknown_policy",
        )
    with pytest.raises(KeyError):
        evaluate_arm(SpecArm("none", 0, 0, 0, 0, "AR"), model="nonexistent")
    with pytest.raises(KeyError):
        evaluate_arm(SpecArm("none", 0, 0, 0, 0, "AR"), hw="nonexistent")


def test_run_benchmark_markdown_and_headings() -> None:
    md = run_benchmark(num_cycles=1000, tv_trials=2000)
    assert "analytical simulation, not hardware measurement" in md
    assert any(line.startswith("### ") for line in md.splitlines())
    assert not any(line.startswith("## ") for line in md.splitlines())
    for method in ALL_METHODS:
        assert method in md
    assert "MoE Active-Expert Union Penalty" in md
    assert "Lossless Multi-Switch Rejection Sampling Check" in md
    assert "Pass/Fail Summary" in md
