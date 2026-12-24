"""Tests for speculative decoding family roofline comparison and toy verify checks."""

from __future__ import annotations

import math

import pytest
import torch

from inference_frontier.dflash_spec import expected_accepted_length
from inference_frontier.hw_sim import estimate_roofline
from inference_frontier.spec_compare import (
    DEFAULT_BATCH_SIZES,
    compare_spec_methods,
    compute_expected_tau,
    exact_tree_node_accept_prob,
    exact_tree_verify_step,
    find_crossover_batch_size,
    get_method_config,
    optimal_spec_method,
    run_benchmark,
    run_toy_verification_check,
    simulate_spec_method,
)


@pytest.fixture(autouse=True)
def _single_thread_torch() -> None:
    torch.set_num_threads(1)


def test_expected_tau_matches_dflash_formula_and_decay() -> None:
    from dataclasses import replace

    base_cfg = get_method_config("dflash", "general")
    uniform_cfg = replace(base_cfg, draft_depth=8, alpha_base=0.78, alpha_decay=1.0, match_prob=1.0)
    assert compute_expected_tau(uniform_cfg) == pytest.approx(
        expected_accepted_length(8, 0.78), rel=1e-12
    )

    decayed_cfg = replace(uniform_cfg, alpha_decay=0.92)
    assert 1.0 < compute_expected_tau(decayed_cfg) < compute_expected_tau(uniform_cfg)

    miss_cfg = replace(uniform_cfg, match_prob=0.0)
    assert compute_expected_tau(miss_cfg) == pytest.approx(1.0, abs=1e-12)

    half_cfg = replace(uniform_cfg, match_prob=0.5)
    expected_half = 0.5 * 1.0 + 0.5 * expected_accepted_length(8, 0.78)
    assert compute_expected_tau(half_cfg) == pytest.approx(expected_half, rel=1e-12)


def test_baseline_ar_aligns_with_hw_sim() -> None:
    for hw_key in ("h200", "gb200_nvl72_gpu"):
        for b in (1, 16, 64):
            hw_res = estimate_roofline(
                "llama3_70b", hw_key, precision="fp8", batch_size=b, seq_len=2048, disagg_pd=True
            )
            sp_res = simulate_spec_method(
                "none", "llama3_70b", hw_key, precision="fp8", batch_size=b, seq_len=2048, disagg_pd=True
            )
            assert sp_res.speedup_vs_ar == pytest.approx(1.0, abs=1e-12)
            assert sp_res.cost_multiplier_vs_ar == pytest.approx(1.0, abs=1e-12)
            assert sp_res.flops_per_token_ratio == pytest.approx(1.0, abs=1e-12)
            assert sp_res.ar_baseline_ms == pytest.approx(hw_res.tpot_ms, rel=1e-12)
            assert sp_res.effective_tok_s == pytest.approx(hw_res.decode_tok_s, rel=1e-12)
            assert sp_res.ridge_point == pytest.approx(hw_res.ridge_point, rel=1e-12)
            assert sp_res.verify_regime == hw_res.decode_regime


@pytest.mark.parametrize("hw_key", ["h200", "gb200_nvl72_gpu"])
def test_batch_scaling_compute_bound_crossover(hw_key: str) -> None:
    for method in ("medusa", "eagle3", "dflash"):
        r1 = simulate_spec_method(
            method, "llama3_70b", hw_key, precision="fp8", batch_size=1, seq_len=2048, workload="general"
        )
        r128 = simulate_spec_method(
            method, "llama3_70b", hw_key, precision="fp8", batch_size=128, seq_len=2048, workload="general"
        )
        assert r1.verify_regime == "memory_bound"
        assert r1.speedup_vs_ar > 1.0
        assert r1.cost_multiplier_vs_ar < 1.0
        assert r1.flops_per_token_ratio > 1.0

        assert r128.verify_regime == "compute_bound"
        assert r128.speedup_vs_ar < 1.0
        assert r128.cost_multiplier_vs_ar > 1.0

        cross = find_crossover_batch_size(
            method, "llama3_70b", hw_key, precision="fp8", seq_len=2048, workload="general", max_batch=256
        )
        assert cross is not None and 1 < cross <= 128
        before = simulate_spec_method(
            method, "llama3_70b", hw_key, precision="fp8", batch_size=cross - 1, seq_len=2048, workload="general"
        )
        at = simulate_spec_method(
            method, "llama3_70b", hw_key, precision="fp8", batch_size=cross, seq_len=2048, workload="general"
        )
        assert before.speedup_vs_ar >= 1.0
        assert at.speedup_vs_ar < 1.0

    # At B=1, DFlash executes 1 parallel draft pass vs 6 serial passes for EAGLE-3.
    df1 = simulate_spec_method("dflash", "llama3_70b", hw_key, precision="fp8", batch_size=1, seq_len=2048)
    eg1 = simulate_spec_method("eagle3", "llama3_70b", hw_key, precision="fp8", batch_size=1, seq_len=2048)
    assert df1.draft_ms < eg1.draft_ms


def test_optimal_spec_method_and_workload_behavior() -> None:
    opt_b1 = optimal_spec_method(1, "llama3_70b", "h200", "fp8", seq_len=2048, workload="general")
    assert opt_b1 == "dflash"

    # Learned speculative methods all lose at B=128 on H200 FP8 -> "none".
    opt_b128_learned = optimal_spec_method(
        128, "llama3_70b", "h200", "fp8", seq_len=2048, workload="general", allow_ngram=False
    )
    assert opt_b128_learned == "none"

    # Grounded workload strictly boosts Prompt Lookup relative to general.
    ng_gen = simulate_spec_method("ngram", "llama3_70b", "h200", "fp8", batch_size=1, workload="general")
    ng_grd = simulate_spec_method("ngram", "llama3_70b", "h200", "fp8", batch_size=1, workload="grounded")
    assert ng_grd.expected_tau > ng_gen.expected_tau
    assert ng_grd.speedup_vs_ar > ng_gen.speedup_vs_ar

    # Threshold forces fallback to "none" when best speedup falls below bar.
    assert (
        optimal_spec_method(
            1, "llama3_70b", "h200", "fp8", seq_len=2048, workload="general", min_speedup_threshold=10.0
        )
        == "none"
    )


def test_compare_sweep_and_cost_identities() -> None:
    rows = compare_spec_methods(
        model="llama3_70b", hw="gb200_nvl72_gpu", precision="fp4",
        batch_sizes=DEFAULT_BATCH_SIZES, seq_len=2048, workload="general",
    )
    assert len(rows) == len(DEFAULT_BATCH_SIZES) * 5
    for r in rows:
        assert math.isfinite(r.speedup_vs_ar) and r.speedup_vs_ar > 0.0
        assert r.cost_multiplier_vs_ar == pytest.approx(1.0 / r.speedup_vs_ar, rel=1e-12)
        assert r.requires_offload is False


def test_validation_errors() -> None:
    with pytest.raises(ValueError):
        simulate_spec_method("dflash", batch_size=0)
    with pytest.raises(ValueError):
        simulate_spec_method("dflash", seq_len=0)
    with pytest.raises(ValueError):
        simulate_spec_method("dflash", workload="unknown")  # type: ignore[arg-type]
    with pytest.raises(KeyError):
        simulate_spec_method("nonexistent_method")
    with pytest.raises(ValueError):
        exact_tree_verify_step(torch.ones(4) / 4, torch.ones(2, 3) / 3)


def test_toy_chain_and_tree_lossless_verification() -> None:
    toy = run_toy_verification_check(n_trials=3000, seed=42)
    assert toy["chain_tv_slot0"] < 0.03
    assert toy["chain_tau_abs_err"] < 0.08
    assert toy["uniform_tau_err"] < 1e-12
    assert toy["tree_tv"] < 0.03
    assert toy["tree_accept_formula"] > toy["tree_single_branch_accept"]
    assert toy["tree_accept_abs_err"] < 0.03

    # Exact closed-form single-branch acceptance = sum_x min(p(x), q(x)).
    p = torch.tensor([0.5, 0.3, 0.2], dtype=torch.float64)
    q = torch.tensor([[0.2, 0.5, 0.3]], dtype=torch.float64)
    assert exact_tree_node_accept_prob(p, q) == pytest.approx(0.7, abs=1e-12)


def test_run_benchmark_markdown_output() -> None:
    md = run_benchmark(toy_trials=500)
    assert "analytical simulation, not hardware measurement" in md
    for token in ("`ngram`", "`medusa`", "`eagle3`", "`dflash`", "`none`", "CPU Toy Verification Check"):
        assert token in md
    assert "H200 SXM" in md
    assert "GB200/B200" in md
