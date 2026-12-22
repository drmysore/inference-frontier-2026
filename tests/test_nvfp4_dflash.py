"""Tests for Blackwell microscaling FP4 quantization and DFlash speculative decoding."""

from __future__ import annotations

import math

import pytest
import torch

from inference_frontier.dflash_spec import (
    DFlashBlockDrafter,
    dflash_early_position_loss,
    early_position_weights,
    exact_speculative_verify,
    expected_accepted_length,
    simulate_dflash_vs_eagle,
)
from inference_frontier.nvfp4 import (
    FP4_E2M1_CODEBOOK,
    FP8_E4M3_POS_TABLE,
    INT4_SYM_CODEBOOK,
    compare_fp4_formats,
    dequantize_mixfp4,
    dequantize_mxfp4,
    dequantize_nvfp4,
    quantize_e8m0,
    quantize_fp8_e4m3,
    quantize_mixfp4,
    quantize_mxfp4,
    quantize_nvfp4,
)


class TestNVFP4Quantization:
    def test_exact_codebook_membership_and_scales(self) -> None:
        torch.manual_seed(0)
        x = torch.randn(128, 64) * 3.0

        # MXFP4: normalized values strictly in FP4 E2M1 codebook; scales are powers of 2
        q_mx = quantize_mxfp4(x, block_size=32)
        vals_mx = FP4_E2M1_CODEBOOK[q_mx.indices.long()]
        assert torch.isin(vals_mx, FP4_E2M1_CODEBOOK).all()
        nonzero_s = q_mx.scales[q_mx.scales > 0]
        log2_s = torch.log2(nonzero_s)
        assert torch.allclose(log2_s, torch.round(log2_s), atol=1e-6)

        # NVFP4: codes strictly in E2M1; block scales strictly in FP8 E4M3fn table
        q_nv = quantize_nvfp4(x, block_size=16)
        vals_nv = FP4_E2M1_CODEBOOK[q_nv.indices.long()]
        assert torch.isin(vals_nv, FP4_E2M1_CODEBOOK).all()
        assert torch.isin(q_nv.block_scales.abs(), FP8_E4M3_POS_TABLE).all()

        # MixFP4: tag=0 uses E2M1 codebook, tag=1 uses INT4/E1M2 codebook
        q_mix = quantize_mixfp4(x, block_size=16)
        e2m1_blocks = q_mix.format_tag == 0
        int4_blocks = q_mix.format_tag == 1
        if e2m1_blocks.any():
            assert torch.isin(
                FP4_E2M1_CODEBOOK[q_mix.indices[e2m1_blocks].long()], FP4_E2M1_CODEBOOK
            ).all()
        if int4_blocks.any():
            assert torch.isin(
                INT4_SYM_CODEBOOK[q_mix.indices[int4_blocks].long()], INT4_SYM_CODEBOOK
            ).all()

        # Helper checks for exact E4M3 and E8M0
        raw = torch.tensor([-500.0, -3.3, 0.0, 0.001, 1.37, 448.0, 1000.0])
        q_e4 = quantize_fp8_e4m3(raw)
        assert torch.isin(q_e4.abs(), FP8_E4M3_POS_TABLE).all()
        assert q_e4.abs().max().item() == 448.0

        s_raw = torch.tensor([0.0, 0.3, 1.0, 1.1, 3.5, 6.0, 6.1])
        s_e8 = quantize_e8m0(s_raw, mode="ceil")
        assert s_e8[0].item() == 0.0
        assert torch.allclose(
            s_e8[1:], torch.tensor([0.5, 1.0, 2.0, 4.0, 8.0, 8.0])
        )

    def test_roundtrip_error_bounds_and_non_divisible_shape(self) -> None:
        torch.manual_seed(42)
        x = torch.randn(37, 19) * 2.0  # intentionally not divisible by 16 or 32
        x_zero = torch.zeros(5, 7)

        for q_fn, dq_fn, max_rel_err in [
            (quantize_mxfp4, dequantize_mxfp4, 0.30),
            (quantize_nvfp4, dequantize_nvfp4, 0.22),
            (quantize_mixfp4, dequantize_mixfp4, 0.22),
        ]:
            q = q_fn(x)
            x_hat = dq_fn(q)
            assert x_hat.shape == x.shape
            assert x_hat.dtype == x.dtype
            rel_err = (x - x_hat).norm() / x.norm()
            assert rel_err.item() < max_rel_err

            # Zero tensor roundtrips cleanly without NaNs
            qz = q_fn(x_zero)
            hz = dq_fn(qz)
            assert torch.equal(hz, x_zero)

    def test_nvfp4_beats_mxfp4_on_heavy_tailed_outliers_and_mixfp4_adaptive(self) -> None:
        torch.manual_seed(123)
        # Heavy-tailed Student-t-like mixture: dense Gaussian core + sharp channel outliers
        base = torch.randn(256, 128)
        outlier_mask = torch.rand_like(base) < 0.02
        outliers = torch.randn_like(base) * 25.0
        x_heavy = torch.where(outlier_mask, outliers, base)

        metrics = compare_fp4_formats(x_heavy)
        print("\n[Heavy-tailed FP4 comparison]", metrics)

        # NVFP4 strictly beats MXFP4 on heavy-tailed outlier tensors
        assert metrics["nvfp4"]["sqnr_db"] > metrics["mxfp4"]["sqnr_db"]
        assert metrics["nvfp4"]["rel_l2_error"] < metrics["mxfp4"]["rel_l2_error"]
        assert metrics["nvfp4"]["cosine_similarity"] > metrics["mxfp4"]["cosine_similarity"]

        # MixFP4 is guaranteed >= NVFP4 SQNR by per-block MSE selection
        assert metrics["mixfp4"]["sqnr_db"] >= metrics["nvfp4"]["sqnr_db"] - 1e-12
        assert metrics["mixfp4"]["mse"] <= metrics["nvfp4"]["mse"] + 1e-12

        # On uniform data, symmetric INT4/E1M2 beats E2M1 on many blocks -> strict win
        x_uniform = (torch.rand(256, 128) * 2.0 - 1.0) * 7.0
        u_metrics = compare_fp4_formats(x_uniform)
        print("[Uniform FP4 comparison]", u_metrics)
        assert u_metrics["mixfp4"]["sqnr_db"] > u_metrics["nvfp4"]["sqnr_db"]
        assert u_metrics["mixfp4"]["int4_fraction"] > 0.2

    def test_exact_bits_per_element_accounting(self) -> None:
        x = torch.randn(64, 64)
        metrics = compare_fp4_formats(x)
        assert metrics["mxfp4"]["bits_per_element"] == pytest.approx(4.25, abs=1e-12)
        assert metrics["nvfp4"]["bits_per_element"] == pytest.approx(4.50, abs=1e-12)
        assert metrics["mixfp4"]["bits_per_element"] == pytest.approx(4.5625, abs=1e-12)


class TestDFlashSpeculativeDecoding:
    @pytest.mark.parametrize(
        "p_probs,q_probs",
        [
            # Strongly peaked target vs flatter draft
            ([0.65, 0.20, 0.10, 0.05], [0.25, 0.25, 0.25, 0.25]),
            # Skewed mismatch in opposite direction (draft overweights rare target tokens)
            ([0.05, 0.10, 0.25, 0.60], [0.50, 0.30, 0.15, 0.05]),
            # Sparse support mismatch including zero in draft where target > 0
            ([0.40, 0.35, 0.15, 0.10], [0.00, 0.50, 0.40, 0.10]),
        ],
    )
    def test_exact_speculative_verify_monte_carlo_tv_distance(
        self, p_probs: list[float], q_probs: list[float]
    ) -> None:
        p = torch.tensor([p_probs, p_probs], dtype=torch.float64)  # (B+1=2, V=4)
        q = torch.tensor([q_probs], dtype=torch.float64)  # (B=1, V=4)
        vocab = len(p_probs)
        counts = torch.zeros(vocab, dtype=torch.float64)
        n_trials = 25000
        gen = torch.Generator().manual_seed(2026)

        for _ in range(n_trials):
            d_tok = torch.multinomial(q[0], num_samples=1, generator=gen)
            res = exact_speculative_verify(p, q, d_tok, generator=gen)
            counts[res.tokens[0]] += 1.0

        empirical = counts / n_trials
        tv_distance = 0.5 * (empirical - p[0]).abs().sum().item()
        print(f"\n[SpecVerify MC TV] p={p_probs} q={q_probs} -> TV={tv_distance:.5f}")
        assert tv_distance < 0.02

    def test_exact_speculative_verify_multitoken_conditional_marginal(self) -> None:
        # Verify slot k=1 marginal conditioned on slot 0 acceptance also matches p_1.
        p = torch.tensor(
            [
                [0.50, 0.30, 0.20],
                [0.10, 0.70, 0.20],
                [0.60, 0.10, 0.30],  # bonus slot
            ],
            dtype=torch.float64,
        )
        q = torch.tensor(
            [
                [0.20, 0.50, 0.30],
                [0.40, 0.20, 0.40],
            ],
            dtype=torch.float64,
        )
        gen = torch.Generator().manual_seed(7)
        slot1_counts = torch.zeros(3, dtype=torch.float64)
        bonus_counts = torch.zeros(3, dtype=torch.float64)

        for _ in range(25000):
            d0 = torch.multinomial(q[0], 1, generator=gen)
            d1 = torch.multinomial(q[1], 1, generator=gen)
            res = exact_speculative_verify(p, q, torch.cat([d0, d1]), generator=gen)
            if res.num_accepted >= 1:
                slot1_counts[res.tokens[1]] += 1.0
            if res.accepted_all:
                assert res.bonus_token is not None
                bonus_counts[res.bonus_token] += 1.0

        tv_slot1 = 0.5 * (slot1_counts / slot1_counts.sum() - p[1]).abs().sum().item()
        tv_bonus = 0.5 * (bonus_counts / bonus_counts.sum() - p[2]).abs().sum().item()
        print(f"\n[Multi-token TV] slot1={tv_slot1:.5f}, bonus={tv_bonus:.5f}")
        assert tv_slot1 < 0.02
        assert tv_bonus < 0.02

    def test_early_position_loss_weighting_monotonicity(self) -> None:
        weights = early_position_weights(block_size=8, gamma=4.0)
        assert weights.shape == (8,)
        assert torch.all(weights[:-1] > weights[1:])
        assert math.isclose(weights[0].item(), 1.0, rel_tol=1e-6)
        assert math.isclose(weights[4].item(), math.exp(-1.0), rel_tol=1e-6)

        # Equal error at slot 0 must produce strictly higher loss than equal error at slot 7
        batch, block_size, vocab = 4, 8, 16
        targets = torch.zeros(batch, block_size, dtype=torch.long)
        perfect_logits = torch.full((batch, block_size, vocab), -20.0)
        perfect_logits[:, :, 0] = 20.0

        logits_early_err = perfect_logits.clone()
        logits_early_err[:, 0, 0] = -20.0
        logits_early_err[:, 0, 1] = 20.0

        logits_late_err = perfect_logits.clone()
        logits_late_err[:, -1, 0] = -20.0
        logits_late_err[:, -1, 1] = 20.0

        loss_early = dflash_early_position_loss(logits_early_err, targets, gamma=4.0)
        loss_late = dflash_early_position_loss(logits_late_err, targets, gamma=4.0)
        assert loss_early.item() > loss_late.item()
        expected_ratio = math.exp(7.0 / 4.0)
        assert (loss_early / loss_late).item() == pytest.approx(expected_ratio, rel=1e-4)

    def test_dflash_block_drafter_parallel_pass_and_kv_injection_gradients(self) -> None:
        torch.manual_seed(99)
        batch, ctx_len, block_size, vocab = 2, 12, 8, 128
        drafter = DFlashBlockDrafter(
            vocab_size=vocab, d_model=64, block_size=block_size, num_layers=2, num_heads=4
        )
        draft_tokens = torch.randint(0, vocab, (batch, block_size))
        target_hidden = torch.randn(batch, ctx_len, 64, requires_grad=True)

        # Single parallel forward pass outputs all `block_size` draft token distributions
        logits = drafter(draft_tokens, target_hidden)
        assert logits.shape == (batch, block_size, vocab)

        targets = torch.randint(0, vocab, (batch, block_size))
        loss = dflash_early_position_loss(logits, targets, gamma=4.0)
        loss.backward()

        # Verify target hidden-state KV injection gradient flow to target_hidden AND every layer's K/V!
        assert target_hidden.grad is not None and target_hidden.grad.norm().item() > 0.0
        assert drafter.ctx_proj.weight.grad is not None and drafter.ctx_proj.weight.grad.norm().item() > 0.0
        for idx, layer in enumerate(drafter.layers):
            assert layer.k_proj.weight.grad is not None and layer.k_proj.weight.grad.norm().item() > 0.0, (
                f"Layer {idx} k_proj missing gradient"
            )
            assert layer.v_proj.weight.grad is not None and layer.v_proj.weight.grad.norm().item() > 0.0, (
                f"Layer {idx} v_proj missing gradient"
            )

        # Changing target hidden states must change predicted draft logits (actual conditioning)
        with torch.no_grad():
            alt_hidden = target_hidden.detach() + 5.0
            alt_logits = drafter(draft_tokens, alt_hidden)
            assert (alt_logits - logits.detach()).abs().max().item() > 1e-2

    def test_simulate_dflash_vs_eagle_exact_math(self) -> None:
        res = simulate_dflash_vs_eagle(
            block_size=8,
            accept_rate_dflash=0.78,
            accept_rate_eagle=0.80,
            draft_cost_ratio=0.04,
            serial_steps_eagle=4,
        )
        print("\n[DFlash vs EAGLE]", res)

        expected_tau_df = (1.0 - 0.78**9) / (1.0 - 0.78)
        expected_tau_eg = (1.0 - 0.80**5) / (1.0 - 0.80)
        assert res["tau_dflash"] == pytest.approx(expected_tau_df, rel=1e-12)
        assert res["tau_eagle"] == pytest.approx(expected_tau_eg, rel=1e-12)
        assert res["speedup_dflash"] == pytest.approx(expected_tau_df / 1.04, rel=1e-12)
        assert res["speedup_eagle"] == pytest.approx(expected_tau_eg / 1.16, rel=1e-12)
        assert res["speedup_dflash"] > res["speedup_eagle"]
        assert res["draft_passes_dflash"] == 1.0
        assert res["draft_passes_eagle"] == 4.0

        # Boundary case alpha = 1.0
        assert expected_accepted_length(8, 1.0) == 9.0
        assert expected_accepted_length(0, 0.5) == 1.0
