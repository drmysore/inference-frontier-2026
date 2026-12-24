"""Tests for 4/3/2-bit weight-only quantization: RTN, AWQ, GPTQ, and HQQ."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from inference_frontier.weight_quant import (
    compute_error_metrics,
    dequantize_weight,
    estimate_weight_memory_gb,
    evaluate_method,
    generate_synthetic_layer,
    quantize_awq,
    quantize_gptq,
    quantize_hqq,
    quantize_rtn,
    quantized_linear,
    run_benchmark,
)

torch.set_num_threads(1)


class TestWeightQuantizationBasics:
    @pytest.mark.parametrize("bits", [4, 3, 2])
    @pytest.mark.parametrize("group_size", [128, 64])
    def test_code_range_metadata_and_effective_bpw(
        self, bits: int, group_size: int
    ) -> None:
        layer = generate_synthetic_layer(
            out_features=64, in_features=128, n_cal=256, n_eval=128, seed=1
        )
        w, x_cal = layer["w"], layer["x_cal"]
        q_max = (1 << bits) - 1
        expected_bpw = float(bits) + 32.0 / float(group_size)

        for qw in (
            quantize_rtn(w, bits=bits, group_size=group_size),
            quantize_awq(w, x_cal, bits=bits, group_size=group_size, n_grid=10),
            quantize_gptq(w, x_cal, bits=bits, group_size=group_size),
            quantize_hqq(w, bits=bits, group_size=group_size, iters=10),
        ):
            assert qw.q_int.dtype == torch.uint8
            assert qw.scales.dtype == torch.float16
            assert qw.zeros.dtype == torch.float16
            assert int(qw.q_int.min().item()) >= 0
            assert int(qw.q_int.max().item()) <= q_max
            assert math.isclose(qw.effective_bits_per_weight, expected_bpw, abs_tol=1e-9)
            assert math.isclose(
                qw.compression_vs_fp16, 16.0 / expected_bpw, abs_tol=1e-9
            )

            w_hat = dequantize_weight(qw)
            assert w_hat.shape == w.shape
            assert w_hat.dtype == w.dtype
            assert torch.isfinite(w_hat).all()

    def test_awq_unfused_scale_overhead(self) -> None:
        layer = generate_synthetic_layer(
            out_features=64, in_features=128, n_cal=128, n_eval=64, seed=2
        )
        qw_fused = quantize_awq(
            layer["w"], layer["x_cal"], bits=4, group_size=128, unfused_scale_overhead=False
        )
        qw_unfused = quantize_awq(
            layer["w"], layer["x_cal"], bits=4, group_size=128, unfused_scale_overhead=True
        )
        expected_extra = 16.0 / 64.0  # 16 bits per input channel amortized over out_features
        assert math.isclose(
            qw_unfused.effective_bits_per_weight - qw_fused.effective_bits_per_weight,
            expected_extra,
            abs_tol=1e-9,
        )

    def test_edge_cases_non_divisible_zero_constant_and_dead_channels(self) -> None:
        torch.manual_seed(9)
        w_odd = torch.randn(17, 75) * 0.05
        x_odd = torch.randn(160, 75)
        x_odd[:, 5] = 0.0  # dead channel
        x_odd[:, 40] = 0.0  # second dead channel

        w_zero = torch.zeros(16, 64)
        w_const = torch.full((16, 64), 0.25)
        x_std = torch.randn(128, 64)

        for qw in (
            quantize_rtn(w_odd, bits=4, group_size=32),
            quantize_awq(w_odd, x_odd, bits=4, group_size=32, n_grid=8),
            quantize_gptq(w_odd, x_odd, bits=4, group_size=32, block_size=16),
            quantize_gptq(
                w_odd, x_odd, bits=4, group_size=32, block_size=16, act_order=False
            ),
            quantize_hqq(w_odd, bits=4, group_size=32, iters=10),
        ):
            w_hat = dequantize_weight(qw)
            assert w_hat.shape == w_odd.shape
            assert torch.isfinite(w_hat).all()

        for qw_z in (
            quantize_rtn(w_zero, bits=4, group_size=32),
            quantize_awq(w_zero, x_std, bits=4, group_size=32, n_grid=5),
            quantize_gptq(w_zero, x_std, bits=4, group_size=32, block_size=16),
            quantize_hqq(w_zero, bits=4, group_size=32, iters=10),
        ):
            assert torch.equal(dequantize_weight(qw_z), w_zero)

        for qw_c in (
            quantize_rtn(w_const, bits=4, group_size=32),
            quantize_hqq(w_const, bits=4, group_size=32, iters=10),
        ):
            assert torch.allclose(dequantize_weight(qw_c), w_const, atol=1e-3)

    def test_quantized_linear_matches_dequantized_matmul(self) -> None:
        layer = generate_synthetic_layer(
            out_features=32, in_features=128, n_cal=256, n_eval=64, seed=3
        )
        qw = quantize_awq(layer["w"], layer["x_cal"], bits=4, group_size=64, n_grid=10)
        y1 = quantized_linear(layer["x_eval"], qw)
        y2 = F.linear(layer["x_eval"], dequantize_weight(qw))
        assert torch.allclose(y1, y2, atol=1e-6)

    def test_generator_deterministic_and_rng_isolated(self) -> None:
        torch.manual_seed(12345)
        expected_next = torch.randn(4)

        torch.manual_seed(12345)
        layer_a = generate_synthetic_layer(
            out_features=32, in_features=64, n_cal=64, n_eval=32, seed=42
        )
        actual_next = torch.randn(4)
        layer_b = generate_synthetic_layer(
            out_features=32, in_features=64, n_cal=64, n_eval=32, seed=42
        )

        assert torch.equal(expected_next, actual_next)
        for key in layer_a:
            assert torch.equal(layer_a[key], layer_b[key])

    def test_invalid_inputs_raise_value_error(self) -> None:
        w = torch.randn(16, 64)
        x = torch.randn(32, 64)
        with pytest.raises(ValueError):
            quantize_rtn(torch.randn(4, 4, 4), bits=4, group_size=64)
        with pytest.raises(ValueError):
            quantize_rtn(w, bits=5, group_size=64)
        with pytest.raises(ValueError):
            quantize_rtn(w, bits=4, group_size=0)
        with pytest.raises(ValueError):
            quantize_awq(w, torch.randn(32, 32), bits=4, group_size=64)
        with pytest.raises(ValueError):
            quantize_gptq(w, torch.randn(32, 32), bits=4, group_size=64)
        with pytest.raises(ValueError):
            quantize_hqq(w, bits=4, group_size=64, lp_norm=1.5)
        with pytest.raises(ValueError):
            evaluate_method("unknown", w, x, x, bits=4, group_size=64)  # type: ignore[arg-type]


class TestAlgorithmicProperties:
    def test_gptq_matches_exact_unblocked_obs(self) -> None:
        torch.manual_seed(7)
        basis = torch.randn(8, 32, dtype=torch.float64) / math.sqrt(8.0)
        z = torch.randn(512, 8, dtype=torch.float64)
        eps = torch.randn(512, 32, dtype=torch.float64) * 0.3
        x_f32 = (z @ basis + eps).to(dtype=torch.float32)
        w_f32 = torch.randn(16, 32, dtype=torch.float32) * 0.1

        qw = quantize_gptq(
            w_f32, x_f32, bits=4, group_size=32, block_size=8, percdamp=0.01, act_order=False
        )
        q_blocked = dequantize_weight(qw).to(dtype=torch.float64)

        # Reference unblocked OBS using explicit Schur-complement updates of H^-1.
        xf = x_f32.to(dtype=torch.float64)
        h = (2.0 / 512.0) * (xf.T @ xf)
        h += 0.01 * torch.mean(torch.diag(h)) * torch.eye(32, dtype=torch.float64)
        h_inv = torch.linalg.inv(h)

        wf = w_f32.to(dtype=torch.float64).clone()
        s = qw.scales[:, 0].to(dtype=torch.float64)
        z0 = qw.zeros[:, 0].to(dtype=torch.float64)
        q_ref = torch.zeros_like(wf)
        for j in range(32):
            wc = wf[:, j]
            q_col = torch.round(wc / s + z0).clamp(0.0, 15.0)
            q_hat = s * (q_col - z0)
            q_ref[:, j] = q_hat
            err = (wc - q_hat) / h_inv[j, j]
            if j + 1 < 32:
                wf[:, j + 1 :] -= err.unsqueeze(1) * h_inv[j, j + 1 :].unsqueeze(0)
                col_h = h_inv[j + 1 :, j : j + 1]
                row_h = h_inv[j : j + 1, j + 1 :]
                h_inv[j + 1 :, j + 1 :] -= (col_h @ row_h) / h_inv[j, j]

        assert torch.allclose(q_blocked, q_ref, atol=1e-6, rtol=1e-6)

    def test_awq_gptq_hqq_beat_rtn_on_realistic_layer(self) -> None:
        layer = generate_synthetic_layer(
            out_features=256,
            in_features=256,
            n_cal=512,
            n_eval=256,
            act_rank_frac=0.25,
            act_noise_std=0.25,
            seed=0,
        )
        w, x_cal, x_eval = layer["w"], layer["x_cal"], layer["x_eval"]

        for bits in (4, 3, 2):
            r_rtn = evaluate_method("rtn", w, x_cal, x_eval, bits=bits, group_size=128)
            r_awq = evaluate_method("awq", w, x_cal, x_eval, bits=bits, group_size=128)
            r_gptq = evaluate_method("gptq", w, x_cal, x_eval, bits=bits, group_size=128)
            r_hqq = evaluate_method("hqq", w, x_cal, x_eval, bits=bits, group_size=128)

            # AWQ and GPTQ improve held-out activation output SQNR under outlier channels.
            assert r_awq["output_sqnr_db"] > r_rtn["output_sqnr_db"]
            assert r_gptq["output_sqnr_db"] > r_rtn["output_sqnr_db"]
            assert r_gptq["output_rel_l2"] < r_rtn["output_rel_l2"]

            # Calibration-free HQQ improves both weight and output SQNR on heavy-tailed W.
            assert r_hqq["weight_sqnr_db"] > r_rtn["weight_sqnr_db"]
            assert r_hqq["output_sqnr_db"] > r_rtn["output_sqnr_db"]

    def test_hqq_never_worsens_lp_objective_vs_rtn(self) -> None:
        layer = generate_synthetic_layer(
            out_features=128, in_features=128, n_cal=64, n_eval=64, seed=5
        )
        w = layer["w"]
        p = 0.7
        for bits in (4, 3, 2):
            w_rtn = dequantize_weight(quantize_rtn(w, bits=bits, group_size=64))
            w_hqq = dequantize_weight(
                quantize_hqq(w, bits=bits, group_size=64, lp_norm=p, iters=20)
            )
            lp_rtn = float((w - w_rtn).abs().pow(p).sum().item())
            lp_hqq = float((w - w_hqq).abs().pow(p).sum().item())
            assert lp_hqq <= lp_rtn + 1e-6

    def test_bitwidth_and_group_size_monotonicity(self) -> None:
        layer = generate_synthetic_layer(
            out_features=128, in_features=256, n_cal=512, n_eval=256, seed=11
        )
        w, x_cal, x_eval = layer["w"], layer["x_cal"], layer["x_eval"]

        for method in ("rtn", "awq", "gptq", "hqq"):
            s4 = evaluate_method(method, w, x_cal, x_eval, bits=4, group_size=128)[
                "output_sqnr_db"
            ]
            s3 = evaluate_method(method, w, x_cal, x_eval, bits=3, group_size=128)[
                "output_sqnr_db"
            ]
            s2 = evaluate_method(method, w, x_cal, x_eval, bits=2, group_size=128)[
                "output_sqnr_db"
            ]
            assert s4 > s3 > s2

        for method in ("rtn", "awq", "hqq"):
            g64 = evaluate_method(method, w, x_cal, x_eval, bits=4, group_size=64)[
                "output_sqnr_db"
            ]
            g128 = evaluate_method(method, w, x_cal, x_eval, bits=4, group_size=128)[
                "output_sqnr_db"
            ]
            assert g64 > g128

    def test_gptq_overfits_underdetermined_isotropic_calibration(self) -> None:
        layer = generate_synthetic_layer(
            out_features=128,
            in_features=256,
            n_cal=64,
            n_eval=256,
            act_rank_frac=None,
            seed=0,
        )
        w, xc, xe = layer["w"], layer["x_cal"], layer["x_eval"]
        wh = dequantize_weight(quantize_gptq(w, xc, bits=4, group_size=128))
        cal_sqnr = compute_error_metrics(F.linear(xc, w), F.linear(xc, wh))["sqnr_db"]
        eval_sqnr = compute_error_metrics(F.linear(xe, w), F.linear(xe, wh))["sqnr_db"]
        assert cal_sqnr > eval_sqnr + 3.0


class TestBenchmarkAndAnalytical:
    def test_estimate_weight_memory_gb(self) -> None:
        assert math.isclose(estimate_weight_memory_gb(70.0, 4, 128), 37.1875, abs_tol=1e-6)
        assert math.isclose(estimate_weight_memory_gb(70.0, 2, 128), 19.6875, abs_tol=1e-6)

    def test_run_benchmark_markdown_output(self) -> None:
        md = run_benchmark(
            out_features=64,
            in_features=128,
            n_cal=256,
            n_eval=64,
            bit_widths=(4, 2),
            group_sizes=(128,),
            seed=0,
        )
        assert "`RTN`" in md
        assert "`AWQ`" in md
        assert "`GPTQ`" in md
        assert "`HQQ`" in md
        assert "not** full-LLM perplexity" in md
        assert "Analytical simulation, not hardware measurement." in md
        assert "Calibration Regime Diagnostic" in md
