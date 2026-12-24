"""Tests for Wave-2 composite module edge_cloud_cascade (Mode A & Mode B)."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from inference_frontier.cost_model import estimate_token_cost
from inference_frontier.dflash_spec import expected_accepted_length
from inference_frontier.edge_cloud_cascade import (
    DEFAULT_COST_RATIOS,
    DEFAULT_RTT_GRID_MS,
    CascadeTurn,
    EdgeCloudConfig,
    build_pareto_curve,
    calibrate_confidence_threshold,
    compute_roc_auc,
    derive_rtt_crossover,
    evaluate_hardware_rtt_crossover,
    extract_pareto_frontier,
    generate_cascade_workload,
    is_pareto_dominated,
    resolve_tier_unit_costs,
    route_turn,
    run_benchmark,
    simulate_cascade,
    simulate_split_sd_verify,
    sweep_multi_tenant_capacity,
)
from inference_frontier.edge_planner import plan_edge_deployment
from inference_frontier.pd_scheduler import Request
from inference_frontier.spec_compare import compute_expected_tau, get_method_config, simulate_spec_method


@pytest.fixture(autouse=True)
def _single_thread_torch() -> None:
    torch.set_num_threads(1)


def test_reuses_wave1_dataclasses_and_models() -> None:
    turns = generate_cascade_workload(num_requests=40, seed=7)
    assert all(isinstance(t.request, Request) for t in turns)

    cfg = EdgeCloudConfig(
        edge_device="m4_max_128gb",
        edge_model="qwen2_5_1_5b",
        edge_quant="q4_nvfp4",
        cloud_hw="h200",
        cloud_model="llama3_70b",
        cloud_precision="fp8",
        cloud_batch_size=16,
        cloud_disagg_pd=True,
    )
    costs, edge_plan, cloud_cost = resolve_tier_unit_costs(cfg, mean_seq_len=2048)

    ref_edge = plan_edge_deployment("m4_max_128gb", "qwen2_5_1_5b", "q4_nvfp4", context_len=2048, batch_size=1)
    ref_cloud = estimate_token_cost("h200", "llama3_70b", "fp8", batch_size=16, seq_len=2048, disagg_pd=True)
    assert edge_plan == ref_edge
    assert cloud_cost == ref_cloud
    assert costs["cloud_out_usd_per_tok"] == pytest.approx(ref_cloud.output_usd_per_1m / 1e6, rel=1e-12)

    rtt_res = evaluate_hardware_rtt_crossover(cfg, seq_len=2048, batch_size=16)
    spec_cfg = replace(
        get_method_config("dflash", "general"),
        draft_depth=cfg.dsd_k,
        draft_tokens_verified=cfg.dsd_k,
        draft_beam_tokens=cfg.dsd_k,
        alpha_base=cfg.dsd_alpha,
        alpha_decay=1.0,
        match_prob=1.0,
        tree_mask_attn_factor=1.0,
    )
    ref_spec = simulate_spec_method(
        "dflash", "llama3_70b", "h200", "fp8", batch_size=16, seq_len=2048, disagg_pd=True, config_override=spec_cfg
    )
    assert rtt_res.t_d_ms == pytest.approx(ref_edge.tpot_ms, rel=1e-12)
    assert rtt_res.t_ar_ms == pytest.approx(ref_spec.ar_baseline_ms, rel=1e-12)
    assert rtt_res.t_ar_ms == pytest.approx(ref_cloud.tpot_ms, rel=1e-12)
    assert rtt_res.t_v_ms == pytest.approx(ref_spec.verify_ms, rel=1e-12)


def test_privacy_hard_local_routing_zero_leakage() -> None:
    turns = generate_cascade_workload(num_requests=200, privacy_frac=0.15, seed=11)
    # Force edge_confidence=0.0 on all private turns to prove hard privacy override beats the gate.
    adversarial_turns = [
        replace(t, edge_confidence=0.0) if t.privacy_local_only else t
        for t in turns
    ]
    cfg = EdgeCloudConfig(conf_threshold=1.01, wan_rtt_ms=5.0, enable_dsd=True)

    for pol in (
        "always_local",
        "always_cloud_compliant",
        "naive_static_cascade",
        "cascade_only",
        "always_dsd",
        "unified",
    ):
        res, decisions = simulate_cascade(adversarial_turns, cfg, policy=pol, return_decisions=True)
        assert res.privacy_leakage_rate == 0.0
        assert res.privacy_compliant is True
        for d in decisions:
            if d.privacy_local_only:
                assert d.path == "path0_edge"
                assert d.egress_cost_usd == 0.0
                assert d.cloud_prefill_cost_usd == 0.0
                assert d.cloud_decode_cost_usd == 0.0
                assert not d.privacy_violated

    # Miscalibrated workload and high RTT / cost ratio sweeps must still keep 0% leakage.
    miscal = generate_cascade_workload(num_requests=200, calibration="miscalibrated", seed=13)
    for rtt in DEFAULT_RTT_GRID_MS:
        r = simulate_cascade(miscal, replace(cfg, wan_rtt_ms=rtt), policy="unified")
        assert r.privacy_leakage_rate == 0.0
    for ratio in DEFAULT_COST_RATIOS:
        r = simulate_cascade(miscal, replace(cfg, cloud_edge_cost_ratio=ratio), policy="cascade_only")
        assert r.privacy_leakage_rate == 0.0

    # Non-compliant always_cloud baseline exposes leakage explicitly.
    raw_cloud = simulate_cascade(adversarial_turns, cfg, policy="always_cloud")
    assert raw_cloud.privacy_leakage_rate == pytest.approx(1.0)
    assert raw_cloud.privacy_compliant is False


def test_duplicate_prefill_accounting_and_cost_identity() -> None:
    turns = generate_cascade_workload(num_requests=200, seed=19)
    cfg_with = EdgeCloudConfig(conf_threshold=0.60, include_duplicate_prefill=True)
    cfg_without = EdgeCloudConfig(conf_threshold=0.60, include_duplicate_prefill=False)

    res_with, decs_with = simulate_cascade(turns, cfg_with, policy="cascade_only", return_decisions=True)
    res_without, decs_without = simulate_cascade(turns, cfg_without, policy="cascade_only", return_decisions=True)

    assert res_with.duplicate_prefill_usd_per_1m > 0.0
    assert res_without.duplicate_prefill_usd_per_1m == 0.0
    assert res_with.total_usd_per_1m > res_without.total_usd_per_1m
    assert res_with.ttft_p99_ms > res_without.ttft_p99_ms

    # Exact Idea 10 expectation identity: E[$/req] = E[C_edge] + p_esc * E[C_cloud+egress | esc].
    mean_edge = sum(d.edge_cost_usd for d in decs_with) / len(decs_with)
    esc = [d for d in decs_with if d.escalated]
    p_esc = len(esc) / len(decs_with)
    mean_esc_cloud = sum(
        d.cloud_prefill_cost_usd + d.cloud_decode_cost_usd + d.egress_cost_usd for d in esc
    ) / len(esc)
    assert res_with.expected_cost_per_req_usd == pytest.approx(
        mean_edge + p_esc * mean_esc_cloud, rel=1e-12
    )
    assert all(d.duplicate_prefill_cost_usd == 0.0 for d in decs_without)


def test_mode_a_pareto_curve_calibration_and_dominance() -> None:
    turns = generate_cascade_workload(num_requests=500, calibration="calibrated", seed=2026)
    turns_mis = generate_cascade_workload(num_requests=500, calibration="miscalibrated", seed=2026)

    base_cfg = EdgeCloudConfig(cloud_batch_size=16, cloud_disagg_pd=True, wan_rtt_ms=20.0)
    opt_th = calibrate_confidence_threshold(turns, base_cfg, max_quality_drop=0.02)
    cal_cfg = replace(base_cfg, conf_threshold=opt_th)

    all_pts, frontier = build_pareto_curve(
        turns,
        cal_cfg,
        thresholds=[0.0, 0.04, 0.08, 0.12, 0.20, 0.35, 0.50, 0.65, 0.75, 0.85, 0.92, 1.01],
    )
    assert len(frontier) >= 2
    # Frontier must be strictly increasing in cost and quality, and self-non-dominated.
    for a, b in zip(frontier, frontier[1:]):
        assert b.total_usd_per_1m >= a.total_usd_per_1m
        assert b.mean_quality > a.mean_quality
    for pt in frontier:
        assert not is_pareto_dominated(pt, frontier)

    local = simulate_cascade(turns, cal_cfg, policy="always_local")
    cloud_comp = simulate_cascade(turns, cal_cfg, policy="always_cloud_compliant")
    naive = simulate_cascade(turns, cal_cfg, policy="naive_static_cascade")
    casc = simulate_cascade(turns, cal_cfg, policy="cascade_only")
    mis_casc = simulate_cascade(turns_mis, replace(cal_cfg, conf_threshold=0.50), policy="cascade_only")

    # Calibrated cascade beats always_local on quality and saves substantial cloud spend vs always_cloud_compliant.
    assert casc.mean_quality > local.mean_quality + 0.10
    assert casc.cloud_plus_egress_usd_per_1m < cloud_comp.cloud_plus_egress_usd_per_1m
    assert casc.cloud_spend_savings_pct > 40.0
    assert casc.non_private_quality_drop <= 0.02

    # Miscalibrated gate has AUC < 0.70 and is strictly Pareto-dominated by the calibrated frontier.
    assert mis_casc.gate_auc < 0.70
    assert casc.gate_auc > 0.90
    assert is_pareto_dominated(mis_casc, frontier)

    # Naive fixed 0.50 cascade on miscalibrated scores is also strictly dominated.
    mis_naive = simulate_cascade(turns_mis, cal_cfg, policy="naive_static_cascade")
    assert is_pareto_dominated(mis_naive, frontier)

    # Verify operating-point difference against always_cloud_compliant / naive_static_cascade (lower cost on calibrated curve).
    assert casc.total_usd_per_1m < naive.total_usd_per_1m
    assert casc.total_usd_per_1m < cloud_comp.total_usd_per_1m

    # ROC-AUC sanity check on ties and perfect ordering.
    assert compute_roc_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == pytest.approx(1.0)
    assert compute_roc_auc([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]) == pytest.approx(0.5)


@pytest.mark.parametrize(
    ("t_d", "alpha", "k", "exp_tau", "exp_rtt_star", "exp_ceiling", "viable_at_10"),
    [
        (2.0, 0.70, 4, 2.7731, 25.462, 33.462, True),
        (2.0, 0.80, 4, 3.3616, 37.232, 45.232, True),
        (2.0, 0.85, 6, 4.529486, 56.58972, 68.58972, True),
        (12.0, 0.80, 4, 3.3616, -2.768, 45.232, False),
    ],
)
def test_exact_rtt_star_derivation_idea10_table(
    t_d: float,
    alpha: float,
    k: int,
    exp_tau: float,
    exp_rtt_star: float,
    exp_ceiling: float,
    viable_at_10: bool,
) -> None:
    res = derive_rtt_crossover(t_d_ms=t_d, t_ar_ms=20.0, t_v_ms=22.0, k=k, alpha=alpha, wan_rtt_ms=10.0)
    assert res.tau == pytest.approx(expected_accepted_length(k, alpha), rel=1e-12)
    assert res.tau == pytest.approx(exp_tau, abs=1e-4)
    assert res.rtt_star_ms == pytest.approx(exp_rtt_star, abs=1e-3)
    assert res.colocated_ceiling_ms == pytest.approx(exp_ceiling, abs=1e-3)
    assert res.dsd_viable is viable_at_10

    # Exact crossover boundary: RTT == RTT* yields speedup == 1.0 when RTT* > 0.
    if res.rtt_star_ms > 0.0:
        at_star = derive_rtt_crossover(
            t_d_ms=t_d, t_ar_ms=20.0, t_v_ms=22.0, k=k, alpha=alpha, wan_rtt_ms=res.rtt_star_ms
        )
        below = derive_rtt_crossover(
            t_d_ms=t_d, t_ar_ms=20.0, t_v_ms=22.0, k=k, alpha=alpha, wan_rtt_ms=res.rtt_star_ms - 0.5
        )
        above = derive_rtt_crossover(
            t_d_ms=t_d, t_ar_ms=20.0, t_v_ms=22.0, k=k, alpha=alpha, wan_rtt_ms=res.rtt_star_ms + 0.5
        )
        assert at_star.speedup_vs_ar == pytest.approx(1.0, rel=1e-12)
        assert not at_star.dsd_viable
        assert below.speedup_vs_ar > 1.0 and below.dsd_viable
        assert above.speedup_vs_ar < 1.0 and not above.dsd_viable
    else:
        at_zero = derive_rtt_crossover(t_d_ms=t_d, t_ar_ms=20.0, t_v_ms=22.0, k=k, alpha=alpha, wan_rtt_ms=0.0)
        assert not at_zero.dsd_viable
        assert at_zero.speedup_vs_ar < 1.0

    # Framing jitter reduces RTT* identically.
    jittered = derive_rtt_crossover(
        t_d_ms=t_d, t_ar_ms=20.0, t_v_ms=22.0, k=k, alpha=alpha, wan_rtt_ms=10.0, framing_jitter_ms=3.5
    )
    assert jittered.rtt_star_ms == pytest.approx(res.rtt_star_ms - 3.5, rel=1e-12)


def test_rtt_crossover_decay_and_path2_disable_and_dominance() -> None:
    decayed = derive_rtt_crossover(
        t_d_ms=2.0, t_ar_ms=20.0, t_v_ms=22.0, k=4, alpha=0.80, alpha_decay=0.92, wan_rtt_ms=10.0
    )
    ref_cfg = replace(
        get_method_config("dflash", "general"),
        draft_depth=4,
        draft_tokens_verified=4,
        draft_beam_tokens=4,
        alpha_base=0.80,
        alpha_decay=0.92,
        match_prob=1.0,
    )
    assert decayed.tau == pytest.approx(compute_expected_tau(ref_cfg), rel=1e-12)

    turns = generate_cascade_workload(num_requests=250, seed=2026)
    base_cfg = EdgeCloudConfig(
        edge_device="m4_max_128gb",
        edge_model="qwen2_5_1_5b",
        cloud_hw="h200",
        cloud_model="llama3_70b",
        cloud_batch_size=16,
        conf_threshold=0.50,
    )

    # Low RTT (< RTT*): Path 2 active; High RTT (> RTT*): Path 2 disabled and dominates always_dsd on cost & TPOT p99.
    u_low = simulate_cascade(turns, replace(base_cfg, wan_rtt_ms=5.0), policy="unified")
    u_high = simulate_cascade(turns, replace(base_cfg, wan_rtt_ms=80.0), policy="unified")
    d_high = simulate_cascade(turns, replace(base_cfg, wan_rtt_ms=80.0), policy="always_dsd")
    assert u_low.dsd_enabled_for_rtt and u_low.frac_path2_dsd > 0.0 and u_low.frac_path1_cascade == 0.0
    assert (not u_high.dsd_enabled_for_rtt) and u_high.frac_path2_dsd == 0.0 and u_high.frac_path1_cascade > 0.0
    assert u_high.total_usd_per_1m < d_high.total_usd_per_1m
    assert u_high.tpot_p99_ms < d_high.tpot_p99_ms

    # Slow 32B local drafter (RTT* <= 0): Path 2 disabled even at RTT=0 ms.
    slow_cfg = replace(base_cfg, edge_model="qwen3_32b", wan_rtt_ms=0.0)
    u_slow = simulate_cascade(turns, slow_cfg, policy="unified")
    assert u_slow.rtt_star_ms < 0.0
    assert not u_slow.dsd_enabled_for_rtt
    assert u_slow.frac_path2_dsd == 0.0


def test_multi_tenant_capacity_and_prop9() -> None:
    cfg = EdgeCloudConfig(
        edge_device="m4_max_128gb",
        edge_model="qwen2_5_1_5b",
        cloud_hw="h200",
        cloud_model="llama3_70b",
        cloud_disagg_pd=True,
        dsd_k=4,
        dsd_alpha=0.80,
    )
    rows = sweep_multi_tenant_capacity(cfg, batch_sizes=(1, 16, 64, 128), seq_len=2048)
    assert rows[0].verify_regime == "memory_bound"
    assert rows[-1].verify_regime == "compute_bound"
    for r in rows:
        assert r.prop9_capacity_factor == pytest.approx(1.0 + (r.k * r.t_d_ms) / r.t_v_ms, rel=1e-12)
        assert r.prop9_capacity_factor > 1.0


def test_lossless_split_sd_rejection_sampling() -> None:
    hi = simulate_split_sd_verify(n_trials=5000, block_size=4, vocab_size=8, drafter_quality="high", seed=101)
    lo = simulate_split_sd_verify(n_trials=5000, block_size=4, vocab_size=8, drafter_quality="low", seed=102)
    assert hi.slot0_tv_distance < 0.035
    assert lo.slot0_tv_distance < 0.035
    assert hi.tau_abs_err < 0.08
    assert lo.tau_abs_err < 0.08
    assert hi.tau_formula > lo.tau_formula + 1.0
    assert hi.bonus_rate_empirical > lo.bonus_rate_empirical


def test_run_benchmark_formatting_and_disclaimers() -> None:
    report = run_benchmark(verify_trials=1000)
    assert "### " in report
    assert "\n## " not in report
    assert not report.startswith("## ")
    assert "analytical simulation, not hardware measurement" in report.lower()
    assert "exact_speculative_verify" in report
    assert "0.0%" in report
