"""Tests for Wave-2 composite module pd_precision_asymmetry (Idea 7)."""

from __future__ import annotations

import math

import pytest
import torch

from inference_frontier.cost_model import HARDWARE_COST_META, estimate_token_cost
from inference_frontier.dflash_spec import expected_accepted_length
from inference_frontier.hw_sim import estimate_roofline
from inference_frontier.pd_precision_asymmetry import (
    DEFAULT_H200_USD_HR,
    HeteroPDConfig,
    build_default_pd_candidates,
    compute_pareto_frontier,
    draft_breakeven_cost_ratio,
    evaluate_hetero_pd,
    evaluate_pd_kv_drift,
    evaluate_quantized_draft_cost,
    evaluate_quantized_drafter_verify,
    run_benchmark,
    sweep_cost_ratio,
)


@pytest.fixture(autouse=True)
def _single_thread_torch() -> None:
    torch.set_num_threads(1)


@pytest.mark.parametrize(
    ("hw_key", "prec", "hw_sim_prec"),
    [
        ("gb200_nvl72_gpu", "bf16", "bf16"),
        ("gb200_nvl72_gpu", "fp8", "fp8"),
        ("gb200_nvl72_gpu", "nvfp4", "fp4"),
        ("mi355x", "fp8", "fp8"),
        ("h200", "fp8", "fp8"),
        ("h200", "nvfp4", "fp4"),
    ],
)
def test_hw_sim_and_cost_model_exact_parity(
    hw_key: str, prec: str, hw_sim_prec: str
) -> None:
    cfg = HeteroPDConfig(
        model="llama3_70b",
        prefill_hw=hw_key,
        prefill_prec=prec,
        kv_wire_prec=prec,
        decode_hw=hw_key,
        decode_prec=prec,
        decode_kv_prec=prec,
        batch_size=16,
        seq_len=8192,
        requant_mode="fused",
        scale_inclusive_kv=False,
    )
    res = evaluate_hetero_pd(cfg)
    rf = estimate_roofline(
        "llama3_70b", hw_key, precision=hw_sim_prec, batch_size=16, seq_len=8192, disagg_pd=True
    )
    cm = estimate_token_cost(
        hw_key, "llama3_70b", precision=hw_sim_prec, batch_size=16, seq_len=8192, disagg_pd=True
    )

    assert res.prefill_fits_hbm == rf.fits_in_hbm
    assert res.decode_fits_hbm == rf.fits_in_hbm
    assert res.ttft_ms == pytest.approx(rf.ttft_ms, rel=1e-12)
    assert res.kv_wire_ms == pytest.approx(rf.kv_transfer_ms, rel=1e-12)
    assert res.tpot_ms == pytest.approx(rf.tpot_ms, rel=1e-12)
    assert res.output_usd_per_1m == pytest.approx(cm.output_usd_per_1m, rel=1e-12)
    assert res.prefill_usd_per_hr_total == pytest.approx(
        HARDWARE_COST_META[hw_key].cloud_usd_per_hr, rel=1e-12
    )


def test_scale_inclusive_kv_and_dsv41_tp4_and_offload_boundary() -> None:
    # Bare 4-bit KV vs scale-inclusive NVFP4 (4.50b), MXFP4 (4.25b), MixFP4 (4.5625b).
    for prec, expected_ratio in (
        ("nvfp4", 4.50 / 4.0),
        ("mxfp4", 4.25 / 4.0),
        ("mixfp4", 4.5625 / 4.0),
    ):
        bare = evaluate_hetero_pd(
            HeteroPDConfig(
                model="llama3_70b",
                prefill_hw="gb200_nvl72_gpu",
                prefill_prec=prec,
                kv_wire_prec=prec,
                decode_hw="gb200_nvl72_gpu",
                decode_prec=prec,
                scale_inclusive_kv=False,
            )
        )
        incl = evaluate_hetero_pd(
            HeteroPDConfig(
                model="llama3_70b",
                prefill_hw="gb200_nvl72_gpu",
                prefill_prec=prec,
                kv_wire_prec=prec,
                decode_hw="gb200_nvl72_gpu",
                decode_prec=prec,
                scale_inclusive_kv=True,
            )
        )
        assert incl.kv_wire_gb / bare.kv_wire_gb == pytest.approx(expected_ratio, rel=1e-12)

    # Single-GPU H200 BF16 L3-70B overflows HBM.
    h200_bf16 = evaluate_hetero_pd(
        HeteroPDConfig(
            model="llama3_70b",
            prefill_hw="h200",
            prefill_prec="bf16",
            kv_wire_prec="bf16",
            decode_hw="h200",
            decode_prec="bf16",
        )
    )
    assert not h200_bf16.fits_both_hbm

    # DSv4.1-763B with TP=4 and MLA=8x fits in HBM on all three accelerators in FP4/W3.
    ds = evaluate_hetero_pd(
        HeteroPDConfig(
            model="deepseek_v4_1_flash_763b_a16b",
            prefill_hw="gb200_nvl72_gpu",
            prefill_prec="nvfp4",
            kv_wire_prec="fp8",
            decode_hw="h200",
            decode_prec="w3_g128",
            decode_kv_prec="fp8",
            prefill_tp=4,
            decode_tp=4,
            batch_size=16,
            seq_len=8192,
            input_output_ratio=32.0,
        )
    )
    assert ds.fits_both_hbm
    assert not ds.decode_native_fp
    assert ds.decode_compute_prec == "fp8"
    assert ds.prefill_native_fp
    assert ds.prefill_compute_prec == "fp4"


def test_cost_ratio_sweep_hetero_crossover() -> None:
    for io_ratio in (3.0, 32.0):
        rows = sweep_cost_ratio(
            ratios=(1.0, 1.25, 1.5, 1.75, 2.0, 2.5),
            h200_usd_per_hr=DEFAULT_H200_USD_HR,
            input_output_ratio=io_ratio,
        )
        by_ratio = {r["ratio"]: r for r in rows}

        # Below BW ratio 8000/4800 = 1.667, homogeneous GB200 FP4 beats het FP4/FP4.
        assert by_ratio[1.0]["het_fp4_savings_vs_best_fp4_sym_pct"] < 0.0
        assert by_ratio[1.5]["het_fp4_savings_vs_best_fp4_sym_pct"] < 0.0

        # Above BW ratio 1.667, het (GB200 FP4 P, H200 FP4 D) beats ALL symmetric baselines.
        for r_val in (1.75, 2.0, 2.5):
            row = by_ratio[r_val]
            assert row["het_fp4_savings_vs_best_fp4_sym_pct"] > 0.0
            assert row["het_fp4_savings_vs_gb200_fp8_pct"] > 20.0
            assert row["het_fp4_savings_vs_h200_fp8_pct"] > 20.0


def test_kv_requant_and_wire_bw_overhead() -> None:
    base_kwargs = dict(
        model="llama3_70b",
        prefill_hw="gb200_nvl72_gpu",
        prefill_prec="nvfp4",
        kv_wire_prec="fp8",
        decode_hw="h200",
        decode_prec="nvfp4",
        decode_kv_prec="nvfp4",
        batch_size=16,
        seq_len=8192,
        input_output_ratio=32.0,
    )
    fused = evaluate_hetero_pd(HeteroPDConfig(**base_kwargs, requant_mode="fused", requant_extra_passes=0))
    u1 = evaluate_hetero_pd(HeteroPDConfig(**base_kwargs, requant_mode="unfused", requant_extra_passes=1))
    u2 = evaluate_hetero_pd(HeteroPDConfig(**base_kwargs, requant_mode="unfused", requant_extra_passes=2))
    slow_wire = evaluate_hetero_pd(
        HeteroPDConfig(**base_kwargs, requant_mode="unfused", requant_extra_passes=1, wire_bw_gbs=50.0)
    )
    billed_wire = evaluate_hetero_pd(
        HeteroPDConfig(**base_kwargs, requant_mode="fused", wire_usd_per_gb=0.02)
    )

    assert fused.requant_p_ms == 0.0 and fused.requant_d_ms == 0.0
    assert u1.requant_p_ms > 0.0 and u1.requant_d_ms > 0.0
    assert u2.requant_p_ms == pytest.approx(2.0 * u1.requant_p_ms, rel=1e-12)
    assert u2.requant_d_ms == pytest.approx(2.0 * u1.requant_d_ms, rel=1e-12)
    assert fused.ttft_ms < u1.ttft_ms < u2.ttft_ms < slow_wire.ttft_ms
    assert fused.blended_usd_per_1m < u1.blended_usd_per_1m < u2.blended_usd_per_1m
    assert billed_wire.wire_usd_per_1m_in > 0.0
    assert billed_wire.input_usd_per_1m > fused.input_usd_per_1m

    # Matched precisions incur zero requant overhead even when unfused.
    matched = evaluate_hetero_pd(
        HeteroPDConfig(
            model="llama3_70b",
            prefill_hw="gb200_nvl72_gpu",
            prefill_prec="nvfp4",
            kv_wire_prec="nvfp4",
            decode_hw="h200",
            decode_prec="nvfp4",
            decode_kv_prec="nvfp4",
            requant_mode="unfused",
            requant_extra_passes=2,
        )
    )
    assert matched.requant_p_ms == 0.0 and matched.requant_d_ms == 0.0


def test_pareto_frontier_non_dominated_and_multipoint() -> None:
    gb200_2x = DEFAULT_H200_USD_HR * 2.0
    rates = {"gb200_nvl72_gpu": gb200_2x, "h200": DEFAULT_H200_USD_HR}
    cfgs = [
        HeteroPDConfig(
            model=c.model,
            prefill_hw=c.prefill_hw,
            prefill_prec=c.prefill_prec,
            kv_wire_prec=c.kv_wire_prec,
            decode_hw=c.decode_hw,
            decode_prec=c.decode_prec,
            decode_kv_prec=c.decode_kv_prec,
            batch_size=c.batch_size,
            seq_len=c.seq_len,
            input_output_ratio=c.input_output_ratio,
            prefill_usd_per_hr=rates[c.prefill_hw],
            decode_usd_per_hr=rates[c.decode_hw],
        )
        for c in build_default_pd_candidates(model="llama3_70b", batch_size=16, seq_len=8192)
        if c.prefill_hw in rates and c.decode_hw in rates
    ]
    results = [evaluate_hetero_pd(c) for c in cfgs]
    frontier = compute_pareto_frontier(results, latency_metric="tpot_ms", require_fit=True)

    assert len(frontier) >= 2
    for i in range(len(frontier) - 1):
        assert frontier[i].tpot_ms <= frontier[i + 1].tpot_ms
        assert frontier[i].blended_usd_per_1m > frontier[i + 1].blended_usd_per_1m

    # No in-HBM candidate strictly dominates any frontier member.
    in_hbm = [r for r in results if r.fits_both_hbm]
    for f in frontier:
        assert f.fits_both_hbm
        for cand in in_hbm:
            strictly_better = (
                cand.tpot_ms <= f.tpot_ms
                and cand.blended_usd_per_1m <= f.blended_usd_per_1m
                and (cand.tpot_ms < f.tpot_ms - 1e-12 or cand.blended_usd_per_1m < f.blended_usd_per_1m - 1e-12)
            )
            assert not strictly_better


def test_pd_kv_drift_exposes_nvfp4_static_clipping() -> None:
    ref = evaluate_pd_kv_drift("fp32", "fp32", "fp32", outlier_scale=12.0)
    fp8 = evaluate_pd_kv_drift("fp8_e4m3", "fp8_e4m3", "fp8_e4m3", outlier_scale=12.0)
    nv_stat = evaluate_pd_kv_drift("nvfp4", "nvfp4_static", "fp32", outlier_scale=12.0)
    nv_dyn = evaluate_pd_kv_drift("nvfp4", "nvfp4_dynamic", "fp32", outlier_scale=12.0)
    mx = evaluate_pd_kv_drift("mxfp4", "mxfp4", "fp32", outlier_scale=12.0)
    mix = evaluate_pd_kv_drift("mixfp4", "mixfp4", "fp32", outlier_scale=12.0)

    assert ref.scale_drift_ratio > 5.0
    assert ref.kv_rel_l2_decode == 0.0
    assert ref.logit_cos_sim_min == pytest.approx(1.0, abs=1e-6)
    assert not ref.flagged

    assert fp8.kv_clip_fraction == 0.0
    assert fp8.logit_cos_sim_mean > 0.99
    assert fp8.flagged == (fp8.logit_cos_sim_min < 0.99)
    assert fp8.logit_cos_sim_min > nv_stat.logit_cos_sim_min

    # Frozen prefill s_32 clips decode outliers whereas dynamic s_32 and MXFP4/MixFP4 do not.
    assert nv_stat.kv_clip_fraction > 0.0
    assert nv_dyn.kv_clip_fraction == 0.0
    assert mx.kv_clip_fraction == 0.0
    assert mix.kv_clip_fraction == 0.0
    assert nv_stat.kv_rel_l2_decode > nv_dyn.kv_rel_l2_decode
    assert nv_stat.logit_cos_sim_min < nv_dyn.logit_cos_sim_min
    assert nv_stat.flagged


def test_quantized_draft_breakeven_algebra_and_consistency() -> None:
    # Closed-form uniform-alpha break-even helper.
    be = draft_breakeven_cost_ratio(block_size=8, alpha=0.80, delta_alpha=0.02, c_d=0.08)
    assert be["feasible"]
    tau_fp = expected_accepted_length(8, 0.80)
    tau_q = expected_accepted_length(8, 0.78)
    c_max = float(be["c_d_prime_max"])
    assert tau_q / (1.0 + c_max * 0.99) > tau_fp / (1.0 + 0.08)
    assert tau_q / (1.0 + c_max * 1.01) < tau_fp / (1.0 + 0.08)

    infeasible = draft_breakeven_cost_ratio(block_size=16, alpha=0.80, delta_alpha=0.10, c_d=0.05)
    assert not infeasible["feasible"]
    assert float(infeasible["breakeven_c_d_prime_over_c_d"]) < 0.0

    # Consistency invariant on evaluate_quantized_draft_cost (decayed tau).
    for method, da in (("dflash", 0.005), ("dflash", 0.03), ("eagle3", 0.01)):
        qd = evaluate_quantized_draft_cost(
            method=method,
            target_hw="gb200_nvl72_gpu",
            target_prec="fp8",
            draft_prec="nvfp4",
            batch_size=1,
            seq_len=2048,
            delta_alpha=da,
        )
        assert qd.breaks_even == (qd.draft_cost_ratio_q_over_fp < qd.breakeven_c_d_prime_over_c_d)
        assert qd.breaks_even == (da < qd.max_delta_alpha_for_speedup)


def test_quantized_dflash_drafter_lossless_tv_le_001() -> None:
    formats = ("fp32", "fp8_e4m3", "nvfp4", "mxfp4", "mixfp4", "w4_rtn", "w4_hqq")
    rows = evaluate_quantized_drafter_verify(formats=formats, n_trials=16000, seed=2026)
    assert len(rows) == len(formats)

    by_fmt = {r.draft_fmt: r for r in rows}
    assert by_fmt["fp32"].weight_rel_l2 == 0.0
    assert by_fmt["fp32"].delta_alpha == 0.0
    assert by_fmt["fp32"].breakeven_c_d_prime_over_c_d == pytest.approx(1.0, abs=1e-12)

    for r in rows:
        assert r.slot0_tv_distance <= 0.01, f"{r.draft_fmt} TV={r.slot0_tv_distance:.4f}"
        assert r.lossless_pass
        assert abs(r.tau_empirical - r.tau_theoretical) < 0.08

    # Determinism check (subset so test stays fast).
    rows_a = evaluate_quantized_drafter_verify(formats=("nvfp4",), n_trials=500, seed=77)
    rows_b = evaluate_quantized_drafter_verify(formats=("nvfp4",), n_trials=500, seed=77)
    assert rows_a[0].slot0_tv_distance == rows_b[0].slot0_tv_distance
    assert rows_a[0].tau_empirical == rows_b[0].tau_empirical


def test_run_benchmark_headings_and_disclaimer() -> None:
    md = run_benchmark(mc_trials=2000)
    assert "analytical simulation, not hardware measurement" in md.lower()
    headings = [line for line in md.splitlines() if line.startswith("#")]
    assert len(headings) >= 7
    assert all(h.startswith("### ") for h in headings)
    assert not any(h.startswith("## ") for h in headings)
    assert "Pareto" in md
    assert "DFlashBlockDrafter" in md


def test_validation_errors() -> None:
    with pytest.raises(KeyError):
        evaluate_hetero_pd(
            HeteroPDConfig("llama3_70b", "gb200_nvl72_gpu", "int2_bogus", "fp8", "h200", "fp8")
        )
    with pytest.raises(ValueError):
        evaluate_hetero_pd(
            HeteroPDConfig("llama3_70b", "gb200_nvl72_gpu", "fp8", "fp8", "h200", "fp8", prefill_tp=0)
        )
    with pytest.raises(ValueError):
        evaluate_hetero_pd(
            HeteroPDConfig("llama3_70b", "gb200_nvl72_gpu", "fp8", "fp8", "h200", "fp8", requant_mode="magic")  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError):
        evaluate_hetero_pd(
            HeteroPDConfig("llama3_70b", "gb200_nvl72_gpu", "fp8", "fp8", "h200", "fp8", wire_usd_per_gb=-1.0)
        )
    with pytest.raises(ValueError):
        compute_pareto_frontier([], latency_metric="bogus")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        draft_breakeven_cost_ratio(block_size=4, alpha=0.5, delta_alpha=0.8, c_d=0.1)
    assert math.isfinite(draft_breakeven_cost_ratio(4, 0.8, 0.0, 0.1)["breakeven_c_d_prime_over_c_d"])
