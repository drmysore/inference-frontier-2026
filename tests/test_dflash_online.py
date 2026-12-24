"""Tests for DFlash2 online drafter alignment simulator."""

from __future__ import annotations

import math

import pytest
import torch

from inference_frontier.dflash_online import (
    POLICY_ADAPTIVE_B,
    POLICY_ADAPTIVE_REFRESH,
    POLICY_STATIC,
    CostModel,
    ControllerConfig,
    DomainRegime,
    OnlineDrafterController,
    apply_gamma_reweighting,
    expected_accepted_length_vec,
    exponential_position_profile,
    make_default_regimes,
    make_stationary_regime,
    optimal_block_and_gamma,
    optimal_block_size,
    prefix_survival_probs,
    regime_acceptance_vector,
    run_benchmark,
    sample_verify_result,
    simulate_stream,
)
from inference_frontier.dflash_spec import (
    SpecVerifyResult,
    early_position_weights,
    expected_accepted_length,
)


@pytest.fixture(autouse=True)
def _single_thread() -> None:
    torch.set_num_threads(1)


class TestPerPositionMath:
    def test_reduces_to_dflash_spec_constant_alpha(self) -> None:
        for block_size in (1, 4, 8, 12):
            for alpha in (0.0, 0.5, 0.78, 1.0):
                vec = [alpha] * block_size
                got = expected_accepted_length_vec(vec)
                expected = expected_accepted_length(block_size, alpha)
                assert got == pytest.approx(expected, rel=1e-12, abs=1e-12)

        # Verify survival probabilities for heterogeneous vector
        surv = prefix_survival_probs([0.8, 0.5, 0.25])
        assert surv == pytest.approx((1.0, 0.8, 0.4, 0.1), rel=1e-12)
        assert expected_accepted_length_vec([0.8, 0.5, 0.25]) == pytest.approx(2.3, rel=1e-12)

    def test_cost_model_matches_dflash_spec_at_block_8(self) -> None:
        cm = CostModel()
        assert cm.step_cost(0) == pytest.approx(1.0, abs=1e-12)
        assert cm.step_cost(8) == pytest.approx(1.04, abs=1e-12)

    def test_gamma_reweighting_conserves_tradeoff_and_matches_early_weights(self) -> None:
        base = exponential_position_profile(12, alpha_0=0.80, pos_decay=14.0)
        # Identity at ref_gamma
        same = apply_gamma_reweighting(base, gamma=4.0, ref_gamma=4.0)
        assert same == pytest.approx(base, rel=1e-12)

        # Lower gamma lifts early slot 0 and lowers tail slot 11 (no free lunch)
        low_g = apply_gamma_reweighting(base, gamma=1.5, ref_gamma=4.0)
        high_g = apply_gamma_reweighting(base, gamma=8.0, ref_gamma=4.0)
        assert low_g[0] > base[0] > high_g[0]
        assert low_g[-1] < base[-1] < high_g[-1]

        # Confirm exact round-trip invertibility up to clamping bounds
        inv = apply_gamma_reweighting(low_g, gamma=4.0, ref_gamma=1.5)
        assert inv == pytest.approx(base, rel=1e-6)

        # Check alignment with dflash_spec.early_position_weights monotonicity
        w = early_position_weights(12, gamma=1.5)
        assert torch.all(w[:-1] > w[1:])

    def test_optimal_block_size_shrinks_under_steep_decay(self) -> None:
        cm = CostModel()
        high_profile = exponential_position_profile(12, alpha_0=0.92, pos_decay=28.0)
        low_profile = exponential_position_profile(12, alpha_0=0.46, pos_decay=5.5)
        b_high = optimal_block_size(high_profile, cm)
        b_low = optimal_block_size(low_profile, cm)
        assert b_high > b_low
        assert b_low < 8

        # Joint (B, gamma) chooses smaller gamma for noisy regime than for code regime
        _, g_high, sp_high = optimal_block_and_gamma(
            high_profile, current_gamma=4.0, cost_model=cm, gamma_grid=(1.5, 2.5, 4.0, 6.0, 8.0)
        )
        _, g_low, sp_low = optimal_block_and_gamma(
            low_profile, current_gamma=4.0, cost_model=cm, gamma_grid=(1.5, 2.5, 4.0, 6.0, 8.0)
        )
        assert g_high > g_low
        assert sp_high > sp_low


class TestVerificationAndController:
    def test_sample_verify_result_empirical_tau_matches_exact(self) -> None:
        alpha_vec = (0.85, 0.70, 0.55, 0.40, 0.25)
        gen = torch.Generator().manual_seed(123)
        n_trials = 6000
        total_emitted = 0
        for _ in range(n_trials):
            res = sample_verify_result(alpha_vec, generator=gen)
            assert isinstance(res, SpecVerifyResult)
            assert int(res.tokens.numel()) == res.num_accepted + 1
            if res.accepted_all:
                assert res.reject_index is None
                assert res.bonus_token is not None
                assert res.num_accepted == len(alpha_vec)
            else:
                assert res.reject_index == res.num_accepted
                assert res.bonus_token is None
            total_emitted += int(res.tokens.numel())

        empirical_tau = total_emitted / n_trials
        exact_tau = expected_accepted_length_vec(alpha_vec)
        assert abs(empirical_tau - exact_tau) < 0.08

    def test_ewma_handles_right_censoring(self) -> None:
        cm = CostModel()
        cfg = ControllerConfig(warmup_steps=0, ewma_alpha=0.5, probe_interval=0)
        ctrl = OnlineDrafterController(POLICY_ADAPTIVE_B, cost_model=cm, config=cfg)
        initial_tail = ctrl.ewma_alpha_vec[3]

        # Reject immediately at slot 1 -> slots 0 and 1 observed, slots >=2 censored
        res = SpecVerifyResult(
            tokens=torch.tensor([1, 0], dtype=torch.long),
            num_accepted=1,
            accepted_all=False,
            reject_index=1,
            bonus_token=None,
            accept_probs=torch.tensor([0.8, 0.8, 0.8, 0.8], dtype=torch.float64),
        )
        ctrl.observe(res, executed_block_size=4)
        assert ctrl.obs_counts[:2] == [1, 1]
        assert ctrl.obs_counts[2:] == [0] * (cfg.max_block_size - 2)
        assert ctrl.ewma_alpha_vec[0] > 0.75
        assert ctrl.ewma_alpha_vec[1] < 0.75
        assert ctrl.ewma_alpha_vec[3] == initial_tail

    def test_refresh_cost_accounting_and_cusum_drift_trigger(self) -> None:
        # Sharp regime drop must trigger refresh and charge explicit refresh cost
        regimes = (
            DomainRegime(
                name="easy",
                aligned_alpha=tuple([0.92] * 12),
                unaligned_scale=0.60,
                unaligned_extra_decay=0.05,
                token_budget=1000,
            ),
            DomainRegime(
                name="hard",
                aligned_alpha=tuple([0.88] * 12),
                unaligned_scale=0.45,
                unaligned_extra_decay=0.10,
                token_budget=1200,
            ),
        )
        cm = CostModel(refresh_cost_cycles=25.0)
        res = simulate_stream(
            regimes,
            policy=POLICY_ADAPTIVE_REFRESH,
            cost_model=cm,
            initial_aligned_regime="easy",
            seed=0,
        )
        assert res.refresh_count >= 1
        assert res.refresh_cycles == pytest.approx(res.refresh_count * 25.0, abs=1e-9)
        assert res.total_cycles == pytest.approx(res.compute_cycles + res.refresh_cycles, abs=1e-9)
        assert res.refresh_overhead_pct == pytest.approx(
            100.0 * res.refresh_cycles / res.total_cycles, abs=1e-9
        )
        assert res.speedup_vs_ar == pytest.approx(res.total_tokens / res.total_cycles, abs=1e-9)


class TestStreamsAndBenchmark:
    def test_stationary_indomain_triggers_minimal_refreshes(self) -> None:
        regimes = make_stationary_regime("code", total_tokens=4000)
        cm = CostModel(refresh_cost_cycles=20.0)
        res_static = simulate_stream(regimes, POLICY_STATIC, cost_model=cm, initial_aligned_regime="code", seed=0)
        res_refresh = simulate_stream(
            regimes, POLICY_ADAPTIVE_REFRESH, cost_model=cm, initial_aligned_regime="code", seed=0
        )
        assert res_refresh.refresh_count == 0
        assert res_refresh.refresh_overhead_pct == 0.0
        assert res_refresh.speedup_vs_ar >= res_static.speedup_vs_ar * 0.97

    def test_drifting_stream_policy_ordering(self) -> None:
        regimes = make_default_regimes(tokens_per_regime=1600)
        cm = CostModel(refresh_cost_cycles=20.0)
        r_static = simulate_stream(regimes, POLICY_STATIC, cost_model=cm, initial_aligned_regime="code", seed=0)
        r_adapt_b = simulate_stream(
            regimes, POLICY_ADAPTIVE_B, cost_model=cm, initial_aligned_regime="code", seed=0
        )
        r_refresh = simulate_stream(
            regimes, POLICY_ADAPTIVE_REFRESH, cost_model=cm, initial_aligned_regime="code", seed=0
        )

        # Adaptive B beats or matches static; online refresh recovers acceptance and beats both
        assert r_adapt_b.speedup_vs_ar >= r_static.speedup_vs_ar
        assert r_refresh.effective_tau > r_adapt_b.effective_tau
        assert r_refresh.speedup_vs_ar > r_adapt_b.speedup_vs_ar
        assert r_refresh.refresh_count >= 3
        assert 0.0 < r_refresh.refresh_overhead_pct < 20.0
        assert set(r_refresh.per_regime) == {"code", "prose", "json", "math", "noisy_chat"}

    def test_regime_acceptance_vector_alignment_effect(self) -> None:
        reg = make_default_regimes()[2]  # json
        aligned = regime_acceptance_vector(reg, aligned_to="json", gamma=4.0)
        unaligned = regime_acceptance_vector(reg, aligned_to="code", gamma=4.0)
        assert all(a > u for a, u in zip(aligned, unaligned))

    def test_run_benchmark_markdown_output(self) -> None:
        md = run_benchmark(num_seeds=2)
        assert "analytical simulation, not hardware measurement" in md
        assert "Effective `τ`" in md
        assert "Amortized Cost/Step" in md
        assert "Refresh Overhead" in md
        assert "3.90×" in md
