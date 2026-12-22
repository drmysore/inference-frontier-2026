"""Unit & benchmark tests for December 2026 Reasoning Control & TrieDecision breakthroughs.

Covers:
  1. Sequential Stopping Rules via Test Supermartingales (arXiv:2612.04034)
     - Ville's inequality Type-I error bound on binary & continuous null streams
     - BetaMixtureEProcess O(sqrt(n log n)) & RobbinsBettingEProcess O(sqrt(n log log n))
     - Self-consistency token/sample burn reduction vs fixed N=64 voting
  2. ARCA — Adaptive Reasoning via Cognitive Allocation (arXiv:2612.31065)
     - BordaRankAggregator mathematical invariants (monotonicity, Pareto dominance, ties)
     - Dynamic phase budget allocation, drift suppression, redundancy pruning
     - 60-task benchmark proving 2.0-3.5x token reduction with >= accuracy vs Max-Effort CoT
  3. TrieDecision (arXiv:2612.30851)
     - Exact 3-level Trie mask topology & hierarchical RoPE positions
     - Exact zero upward leakage & zero lateral leakage via PyTorch autograd + perturbation
     - Exact candidate permutation equivariance across variable open-set candidate counts
     - 2.5-4.0x shared-context prefill FLOP speedup & higher open-set accuracy
"""

from __future__ import annotations

import math

import numpy as np
import torch

from inference_frontier.dec2026_reasoning_control import (
    ARCAConfig,
    ARCAController,
    BetaMixtureEProcess,
    BordaRankAggregator,
    ReasoningCandidate,
    ReasoningPhase,
    RobbinsBettingEProcess,
    SequentialSelfConsistencyVoter,
    TrieDecisionLayer,
    TrieDecisionModel,
    TrieLayout,
    benchmark_arca,
    benchmark_sequential_stopping,
    benchmark_triedecision,
    run_dec2026_reasoning_benchmarks,
)


# ---------------------------------------------------------------------------
# 1. Sequential Stopping Rules via Test Supermartingales (arXiv:2612.04034)
# ---------------------------------------------------------------------------


def test_ville_inequality_type1_error_control_on_null_streams():
    rng = np.random.default_rng(123)
    alpha = 0.05
    num_trials = 300
    horizon = 150

    beta_false_pos = 0
    robbins_false_pos = 0

    for trial in range(num_trials):
        if trial % 3 == 0:
            # Binary Bernoulli(0.5)
            stream = rng.binomial(1, 0.5, size=horizon).astype(np.float64)
            mode = "unit"
        elif trial % 3 == 1:
            # Continuous bounded [0, 1] with mean 0.5
            stream = rng.uniform(0.0, 1.0, size=horizon)
            mode = "unit"
        else:
            # Signed continuous margin [-1, 1] with mean 0.0
            stream = rng.uniform(-1.0, 1.0, size=horizon)
            mode = "signed"

        bp = BetaMixtureEProcess(alpha=alpha, p0=0.5, sided="two_sided", input_mode=mode)
        rp = RobbinsBettingEProcess(alpha=alpha, p0=0.5, sided="two_sided", input_mode=mode)
        assert bp.e_value == 1.0 and rp.e_value == 1.0

        b_snap = bp.update_many(stream)
        r_snap = rp.update_many(stream)
        assert b_snap.e_value >= 0.0 and r_snap.e_value >= 0.0
        if b_snap.stopped:
            beta_false_pos += 1
        if r_snap.stopped:
            robbins_false_pos += 1

    assert beta_false_pos / num_trials <= alpha
    assert robbins_false_pos / num_trials <= alpha


def test_beta_mixture_closed_form_matches_quadrature_and_signed_margins():
    # Binary stream: verify closed-form Beta-Binomial matches quadrature mixture closely
    bp = BetaMixtureEProcess(alpha=0.05, p0=0.5, a=1.0, b=1.0, sided="two_sided", n_grid=64)
    votes = [1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1]
    for v in votes:
        bp.update(v)
    quad_log_e = float(np.logaddexp.reduce(bp._log_weights + bp._log_wealth))
    closed_log_e = bp.closed_form_binary_log_e(sum(votes), len(votes))
    assert math.isclose(quad_log_e, closed_log_e, rel_tol=1e-5, abs_tol=1e-5)
    assert bp.stopped
    assert bp.decision == "reject_upper"

    # Signed continuous margin stream in [-1, 1] with strong positive drift
    rng = np.random.default_rng(7)
    margins = np.clip(rng.normal(0.55, 0.20, size=64), -1.0, 1.0)
    bp_signed = BetaMixtureEProcess(alpha=0.05, p0=0.5, sided="upper", input_mode="signed")
    snap = bp_signed.update_many(margins)
    assert snap.stopped
    assert snap.stopping_time is not None and snap.stopping_time < 30
    assert snap.decision == "reject_upper"


def test_robbins_betting_lil_boundary_tighter_than_beta_mixture_at_large_horizon():
    bp = BetaMixtureEProcess(alpha=0.05, p0=0.5, sided="two_sided")
    rp = RobbinsBettingEProcess(alpha=0.05, p0=0.5, sided="two_sided")

    beta_excess = bp.required_excess_at_n(50_000)
    robbins_excess = rp.required_excess_at_n(50_000)

    # Robbins-stitched O(sqrt(n log log n)) must beat Beta-mixture O(sqrt(n log n)) at large n
    assert robbins_excess < beta_excess
    assert robbins_excess / beta_excess < 0.99


def test_vectorized_update_many_matches_step_by_step_update():
    rng = np.random.default_rng(99)
    binary_stream = rng.binomial(1, 0.72, size=80).astype(np.float64)
    cont_stream = rng.beta(3.0, 1.5, size=80)

    for cls, stream in [
        (BetaMixtureEProcess, binary_stream),
        (BetaMixtureEProcess, cont_stream),
        (RobbinsBettingEProcess, binary_stream),
        (RobbinsBettingEProcess, cont_stream),
    ]:
        p_step = cls(alpha=0.05, p0=0.5, sided="two_sided")
        p_vec = cls(alpha=0.05, p0=0.5, sided="two_sided")

        snap_step = None
        for x in stream:
            snap_step = p_step.update(float(x))
            if snap_step.stopped:
                break
        snap_vec = p_vec.update_many(stream)

        assert snap_step is not None
        assert snap_vec.step == snap_step.step
        assert snap_vec.stopped == snap_step.stopped
        assert snap_vec.stopping_time == snap_step.stopping_time
        assert snap_vec.decision == snap_step.decision
        assert math.isclose(snap_vec.log_e_value, snap_step.log_e_value, rel_tol=1e-10, abs_tol=1e-10)


def test_sequential_self_consistency_stopping_cuts_burn_and_matches_accuracy():
    res = benchmark_sequential_stopping(seed=42, alpha=0.05, fixed_n=64)

    # Exact Ville finite-sample Type-I error bound verified under null
    assert res.beta_null_type1_error <= res.alpha
    assert res.robbins_null_type1_error <= res.alpha

    # Cuts sample/token burn by 55-75% vs fixed N=64 majority voting
    assert 55.0 <= res.beta_token_savings_pct <= 75.0
    assert 55.0 <= res.robbins_token_savings_pct <= 75.0
    assert res.beta_speedup > 2.2
    assert res.robbins_speedup > 2.2

    # Matches fixed N=64 accuracy
    assert abs(res.beta_accuracy - res.fixed_accuracy) <= 0.02
    assert abs(res.robbins_accuracy - res.fixed_accuracy) <= 0.02


def test_sequential_self_consistency_voter_early_certifies_easy_stream():
    voter = SequentialSelfConsistencyVoter(method="robbins_betting", alpha=0.05, max_samples=64)
    # 95% consensus on answer 2
    stream = [2] * 18 + [1] + [2] * 45
    ans, used, certified = voter.run_stream(stream)
    assert ans == 2
    assert certified is True
    assert used < 18


# ---------------------------------------------------------------------------
# 2. ARCA — Adaptive Reasoning via Cognitive Allocation (arXiv:2612.31065)
# ---------------------------------------------------------------------------


def test_borda_rank_aggregator_monotonic_invariance_dominance_and_ties():
    agg = BordaRankAggregator(weights=(0.30, 0.30, 0.25, 0.15))

    # Candidate 0: balanced consensus winner
    # Candidate 1: single-axis extreme outlier (verbose drift trap)
    # Candidate 2 & 3: exact tie, strictly dominated by Candidate 0
    base = np.array(
        [
            [0.85, 0.80, 0.85, 0.80],
            [0.35, 0.99, 0.25, 0.20],
            [0.60, 0.60, 0.60, 0.60],
            [0.60, 0.60, 0.60, 0.60],
        ],
        dtype=np.float64,
    )
    scores_base = agg.score_matrix(base)

    # Consensus winner beats single-axis outlier
    assert int(np.argmax(scores_base)) == 0
    assert scores_base[0] > scores_base[1]
    # Strict Pareto dominance: Candidate 0 strictly beats Candidate 2
    assert scores_base[0] > scores_base[2]
    # Tie fairness: Candidates 2 & 3 have identical Borda scores
    assert math.isclose(scores_base[2], scores_base[3], abs_tol=1e-12)

    # Monotonic transformation invariance across every criterion
    transformed = np.column_stack(
        [
            np.exp(4.0 * base[:, 0]),
            100.0 * (base[:, 1] ** 3) + 7.0,
            np.log1p(10.0 * base[:, 2]),
            np.sqrt(base[:, 3]),
        ]
    )
    scores_trans = agg.score_matrix(transformed)
    assert np.allclose(scores_base, scores_trans, atol=1e-12)


def test_arca_dynamic_budget_allocation_and_drift_pruning():
    ctrl = ARCAController(ARCAConfig())

    # Budget scales dynamically with uncertainty/drift, and CONCLUDE is always 1
    easy_explore = ctrl.allocate_budget(ReasoningPhase.EXPLORE, uncertainty=0.15, drift=0.10)
    hard_explore = ctrl.allocate_budget(ReasoningPhase.EXPLORE, uncertainty=0.82, drift=0.55)
    conclude_budget = ctrl.allocate_budget(ReasoningPhase.CONCLUDE, uncertainty=0.90, drift=0.80)
    assert easy_explore < hard_explore
    assert conclude_budget == 1

    # Drift suppression + semantic deduplication + Borda selection
    cands = [
        ReasoningCandidate("drift_trap", ReasoningPhase.EXPLORE, 0.40, 0.98, 0.25, 0.20, 0.72, 310, 10, False),
        ReasoningCandidate("dup_weak", ReasoningPhase.EXPLORE, 0.70, 0.72, 0.68, 0.70, 0.18, 210, 42, True),
        ReasoningCandidate("dup_strong", ReasoningPhase.EXPLORE, 0.88, 0.82, 0.86, 0.80, 0.12, 200, 42, True),
        ReasoningCandidate("mediocre", ReasoningPhase.EXPLORE, 0.62, 0.60, 0.58, 0.65, 0.25, 220, 99, False),
    ]
    selected, pruned, suppressed = ctrl.select_and_prune(cands)
    assert selected.candidate_id == "dup_strong"
    assert suppressed == 1
    assert pruned == 1


def test_arca_benchmark_outperforms_fixed_max_effort_with_token_reduction():
    res = benchmark_arca(num_tasks=60, seed=42)

    assert res.num_tasks == 60
    assert res.arca_accuracy >= res.fixed_max_effort_accuracy
    assert 2.0 <= res.token_reduction_factor <= 3.5
    assert res.arca_total_drift_suppressed > 0
    assert res.arca_total_branches_pruned > 0
    # Adaptive allocation proof: ARCA spends far fewer tokens on easy tasks than on hard tasks
    assert res.tokens_by_difficulty["easy"]["arca"] < res.tokens_by_difficulty["hard"]["arca"]


# ---------------------------------------------------------------------------
# 3. TrieDecision (arXiv:2612.30851)
# ---------------------------------------------------------------------------


def test_triedecision_mask_topology_and_hierarchical_positions():
    layout = TrieLayout(
        context_len=5,
        question_lens=(2, 3),
        candidate_lens=((2, 2, 2), (1, 1)),
        context_causal=False,
    )
    allow, pos_ids, level_ids = layout.build_masks_and_positions()
    ctx_sl, q_slices, c_slices, total_len = layout.spans

    assert allow.shape == (total_len, total_len)
    # Level 0 context attends ONLY within context (zero upward edges)
    assert allow[ctx_sl, ctx_sl].all()
    assert not allow[ctx_sl, layout.context_len :].any()

    # Level 1 questions attend ONLY to context + self (zero lateral & zero upward edges)
    assert allow[q_slices[0], ctx_sl].all()
    assert allow[q_slices[0], q_slices[0]].all()
    assert not allow[q_slices[0], q_slices[1]].any()
    assert not allow[q_slices[1], q_slices[0]].any()
    for c_sl in c_slices[0]:
        assert not allow[q_slices[0], c_sl].any()

    # Level 2 candidates attend to context + parent question + intra-question siblings ONLY
    c0_all = slice(c_slices[0][0].start, c_slices[0][-1].stop)
    c1_all = slice(c_slices[1][0].start, c_slices[1][-1].stop)
    assert allow[c0_all, ctx_sl].all()
    assert allow[c0_all, q_slices[0]].all()
    assert allow[c0_all, c0_all].all()
    assert not allow[c0_all, q_slices[1]].any()
    assert not allow[c0_all, c1_all].any()

    # Sibling candidates within question 0 share identical hierarchical RoPE positions
    assert torch.equal(pos_ids[c_slices[0][0]], pos_ids[c_slices[0][1]])
    assert torch.equal(pos_ids[c_slices[0][0]], pos_ids[c_slices[0][2]])
    assert int(level_ids[ctx_sl].max()) == 0
    assert int(level_ids[q_slices[0]].min()) == 1 and int(level_ids[q_slices[0]].max()) == 1
    assert int(level_ids[c0_all].min()) == 2 and int(level_ids[c0_all].max()) == 2


def test_triedecision_exact_zero_upward_leakage_autograd_and_perturbation():
    torch.manual_seed(0)
    model = TrieDecisionModel(input_dim=16, d_model=32, n_heads=4, num_layers=2)
    model.eval()

    ctx = torch.randn((2, 6, 16), requires_grad=True)
    qs = [torch.randn((2, 2, 16), requires_grad=True) for _ in range(3)]
    cands = [
        [torch.randn((2, 2, 16), requires_grad=True) for _ in range(3)],
        [torch.randn((2, 2, 16), requires_grad=True) for _ in range(4)],
        [torch.randn((2, 2, 16), requires_grad=True) for _ in range(2)],
    ]

    out = model(ctx, qs, cands)
    # 1. Exact zero upward gradient: context_hidden -> questions & candidates
    loss_ctx = (out.context_hidden * torch.randn_like(out.context_hidden)).sum()
    flat_cands = [c for grp in cands for c in grp]
    grads_ctx_wrt_q = torch.autograd.grad(loss_ctx, qs, retain_graph=True, allow_unused=True)
    grads_ctx_wrt_c = torch.autograd.grad(loss_ctx, flat_cands, retain_graph=True, allow_unused=True)
    for g in (*grads_ctx_wrt_q, *grads_ctx_wrt_c):
        assert g is None or (not torch.isnan(g).any() and float(g.abs().max().item()) == 0.0)

    # 2. Exact zero upward gradient: question_hiddens -> candidates
    loss_q = sum(qh.pow(2).sum() for qh in out.question_hiddens)
    grads_q_wrt_c = torch.autograd.grad(loss_q, flat_cands, retain_graph=False, allow_unused=True)
    for g in grads_q_wrt_c:
        assert g is None or (not torch.isnan(g).any() and float(g.abs().max().item()) == 0.0)

    # 3. Finite perturbation test: huge +100.0 perturbation on questions/candidates -> 0.0 change in context
    with torch.no_grad():
        qs_big = [q + 100.0 for q in qs]
        cands_big = [[c - 100.0 for c in grp] for grp in cands]
        out_big = model(ctx, qs_big, cands_big)
        assert float((out.context_hidden - out_big.context_hidden).abs().max().item()) == 0.0


def test_triedecision_exact_zero_lateral_leakage_autograd_and_perturbation():
    torch.manual_seed(1)
    model = TrieDecisionModel(input_dim=16, d_model=32, n_heads=4, num_layers=2)
    model.eval()

    ctx = torch.randn((2, 5, 16), requires_grad=True)
    qs = [torch.randn((2, 3, 16), requires_grad=True) for _ in range(3)]
    cands = [
        [torch.randn((2, 2, 16), requires_grad=True) for _ in range(3)],
        [torch.randn((2, 2, 16), requires_grad=True) for _ in range(4)],
        [torch.randn((2, 2, 16), requires_grad=True) for _ in range(2)],
    ]

    out = model(ctx, qs, cands)
    # Check for each question i that neither q_i_out nor cand_scores[i] leaks from any q_j or cand_j (j != i)
    for i in range(3):
        loss_i = out.question_hiddens[i].pow(2).sum() + out.candidate_scores[i].pow(2).sum()
        others = [qs[j] for j in range(3) if j != i] + [c for j in range(3) if j != i for c in cands[j]]
        grads = torch.autograd.grad(loss_i, others, retain_graph=(i < 2), allow_unused=True)
        for g in grads:
            assert g is None or (not torch.isnan(g).any() and float(g.abs().max().item()) == 0.0)

    # Finite perturbation on question 1 & its candidates causes exact 0.0 delta on question 0 & 2
    with torch.no_grad():
        qs_mod = [qs[0], qs[1] + 250.0, qs[2]]
        cands_mod = [cands[0], [c + 250.0 for c in cands[1]], cands[2]]
        out_mod = model(ctx, qs_mod, cands_mod)
        assert float((out.question_hiddens[0] - out_mod.question_hiddens[0]).abs().max().item()) == 0.0
        assert float((out.candidate_scores[0] - out_mod.candidate_scores[0]).abs().max().item()) == 0.0
        assert float((out.question_hiddens[2] - out_mod.question_hiddens[2]).abs().max().item()) == 0.0
        assert float((out.candidate_scores[2] - out_mod.candidate_scores[2]).abs().max().item()) == 0.0


def test_triedecision_exact_candidate_permutation_equivariance_open_set():
    torch.manual_seed(2)
    model = TrieDecisionModel(input_dim=16, d_model=32, n_heads=4, num_layers=2)
    model.eval()

    ctx = torch.randn((2, 6, 16))
    qs = [torch.randn((2, 2, 16)) for _ in range(3)]
    cands = [
        [torch.randn((2, 2, 16)) for _ in range(3)],
        [torch.randn((2, 2, 16)) for _ in range(5)],
        [torch.randn((2, 2, 16)) for _ in range(7)],
    ]

    perm0 = [2, 0, 1]
    perm1 = [4, 1, 3, 0, 2]
    perm2 = [6, 5, 4, 3, 2, 1, 0]
    cands_perm = [
        [cands[0][i] for i in perm0],
        [cands[1][i] for i in perm1],
        [cands[2][i] for i in perm2],
    ]

    with torch.no_grad():
        orig = model(ctx, qs, cands)
        permed = model(ctx, qs, cands_perm)

    for q_idx, perm in enumerate((perm0, perm1, perm2)):
        err = float((permed.candidate_scores[q_idx] - orig.candidate_scores[q_idx][:, perm]).abs().max().item())
        assert err < 1e-5


def test_triedecision_prefill_flop_and_kv_savings():
    layout = TrieLayout(
        context_len=512,
        question_lens=(16, 16, 16, 16),
        candidate_lens=((8, 8, 8, 8), (8, 8, 8, 8), (8, 8, 8, 8), (8, 8, 8, 8)),
    )
    info = TrieDecisionModel.compute_prefill_flops_comparison(layout, d_model=512, num_layers=12, ffn_mult=4)
    assert 2.5 <= info["prefill_flop_speedup"] <= 4.0
    assert info["per_candidate_flop_speedup"] > info["prefill_flop_speedup"]
    assert info["kv_cache_savings_ratio"] > 2.5


def test_triedecision_benchmark_open_set_accuracy_and_speedup():
    res = benchmark_triedecision(seed=42)

    assert res.upward_grad_norm_context_wrt_questions == 0.0
    assert res.upward_grad_norm_context_wrt_candidates == 0.0
    assert res.lateral_grad_norm_qi_wrt_qj == 0.0
    assert res.permutation_equivariance_max_err < 1e-5
    assert 2.5 <= res.prefill_flop_speedup <= 4.0
    assert res.kv_cache_savings_ratio > 2.5
    assert res.trie_open_set_accuracy > res.flat_baseline_accuracy
    assert res.trie_open_set_accuracy > 0.80


def test_run_dec2026_reasoning_benchmarks_end_to_end():
    out = run_dec2026_reasoning_benchmarks(seed=42)

    assert set(out.keys()) == {
        "sequential_stopping_2612_04034",
        "arca_2612_31065",
        "triedecision_2612_30851",
    }
    seq = out["sequential_stopping_2612_04034"]
    arca = out["arca_2612_31065"]
    trie = out["triedecision_2612_30851"]

    assert seq["beta_null_type1_error"] <= seq["alpha"]
    assert seq["robbins_null_type1_error"] <= seq["alpha"]
    assert 55.0 <= seq["robbins_token_savings_pct"] <= 75.0

    assert arca["arca_accuracy"] >= arca["fixed_max_effort_accuracy"]
    assert 2.0 <= arca["token_reduction_factor"] <= 3.5

    assert trie["upward_grad_norm_context_wrt_questions"] == 0.0
    assert trie["lateral_grad_norm_qi_wrt_qj"] == 0.0
    assert trie["permutation_equivariance_max_err"] < 1e-5
    assert 2.5 <= trie["prefill_flop_speedup"] <= 4.0
    assert trie["trie_open_set_accuracy"] > trie["flat_baseline_accuracy"]
