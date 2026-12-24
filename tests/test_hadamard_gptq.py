"""Tests for randomized Hadamard rotation preprocessing (hadamard_gptq)."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from inference_frontier.hadamard_gptq import (
    apply_hadamard_q_right,
    apply_hadamard_rotation,
    build_hadamard_rotation,
    compute_distribution_stats,
    evaluate_rotation_comparison,
    fwht,
    hadamard_matrix,
    is_power_of_two,
    make_rademacher_signs,
    measure_fwht_overhead,
    run_benchmark,
    unrotate_hadamard,
    verify_orthogonality_invariance,
)
from inference_frontier.nvfp4 import dequantize_mxfp4, quantize_mxfp4
from inference_frontier.weight_quant import compute_error_metrics, generate_synthetic_layer

torch.set_num_threads(1)


def _kronecker_hadamard(dim: int) -> torch.Tensor:
    h = torch.tensor([[1.0]], dtype=torch.float64)
    h2 = torch.tensor([[1.0, 1.0], [1.0, -1.0]], dtype=torch.float64)
    while h.shape[0] < dim:
        h = torch.kron(h, h2)
    return h / math.sqrt(float(dim))


class TestFWHTAndOrthogonality:
    def test_is_power_of_two(self) -> None:
        assert is_power_of_two(1)
        assert is_power_of_two(64)
        assert is_power_of_two(512)
        assert not is_power_of_two(0)
        assert not is_power_of_two(-8)
        assert not is_power_of_two(12)

    @pytest.mark.parametrize("dim", [1, 2, 8, 32])
    def test_fwht_matches_kronecker_sylvester_hadamard(self, dim: int) -> None:
        h_ref = _kronecker_hadamard(dim)
        h_fwht = hadamard_matrix(dim, dtype=torch.float64)
        assert torch.allclose(h_fwht, h_ref, atol=1e-14, rtol=1e-14)

        gen = torch.Generator(device="cpu").manual_seed(7 + dim)
        x = torch.randn((5, dim), generator=gen, dtype=torch.float64)
        y_fwht = fwht(x)
        y_ref = x @ h_ref
        assert torch.allclose(y_fwht, y_ref, atol=1e-13, rtol=1e-13)
        # Involution: H^2 = I.
        assert torch.allclose(fwht(y_fwht), x, atol=1e-13, rtol=1e-13)

    def test_fwht_preserves_shape_dtype_and_norm(self) -> None:
        torch.manual_seed(3)
        for dtype, tol in (
            (torch.float64, 1e-13),
            (torch.float32, 1e-5),
            (torch.float16, 1e-2),
        ):
            x = torch.randn((2, 3, 64), dtype=dtype)
            y = fwht(x)
            assert y.shape == x.shape
            assert y.dtype == dtype
            norm_x = torch.linalg.norm(x.to(torch.float64), dim=-1)
            norm_y = torch.linalg.norm(y.to(torch.float64), dim=-1)
            assert torch.allclose(norm_x, norm_y, atol=tol, rtol=tol)

    def test_rademacher_signs_deterministic_and_rng_isolated(self) -> None:
        torch.manual_seed(999)
        expected_next = torch.randn(4)

        torch.manual_seed(999)
        s1 = make_rademacher_signs(64, seed=42, dtype=torch.float64)
        actual_next = torch.randn(4)
        s2 = make_rademacher_signs(64, seed=42, dtype=torch.float64)

        assert torch.equal(expected_next, actual_next)
        assert torch.equal(s1, s2)
        assert set(s1.unique().tolist()) == {-1.0, 1.0}

    def test_orthogonality_and_linear_invariance_machine_epsilon(self) -> None:
        stats = verify_orthogonality_invariance(
            dim=256, n_tokens=32, out_features=64, seed=42
        )
        assert stats["qt_q_max_err_f64"] < 1e-14
        assert stats["q_qt_max_err_f64"] < 1e-14
        assert stats["invariance_rel_l2_right_f64"] < 1e-14
        assert stats["invariance_rel_l2_right_explicit_f64"] < 1e-14
        assert stats["invariance_rel_l2_row_f64"] < 1e-14
        assert stats["fwht_vs_explicit_rel_l2_f64"] < 1e-14
        assert stats["roundtrip_rel_l2_f64"] < 1e-14
        assert stats["invariance_rel_l2_row_f32"] < 1e-5

    def test_explicit_q_matches_fast_operators(self) -> None:
        dim = 64
        gen = torch.Generator(device="cpu").manual_seed(11)
        x = torch.randn((8, dim), generator=gen, dtype=torch.float64)
        s = make_rademacher_signs(dim, seed=13, dtype=torch.float64)
        q = build_hadamard_rotation(dim, signs=s, dtype=torch.float64)

        assert torch.allclose(apply_hadamard_q_right(x, s), x @ q, atol=1e-13)
        assert torch.allclose(apply_hadamard_rotation(x, s), x @ q.T, atol=1e-13)
        assert torch.allclose(
            unrotate_hadamard(apply_hadamard_rotation(x, s), s), x, atol=1e-13
        )

    def test_input_side_signing_breaks_walsh_aligned_constant_vector(self) -> None:
        dim = 256
        ones = torch.ones((1, dim), dtype=torch.float32)
        s = make_rademacher_signs(dim, seed=42, dtype=torch.float32)

        raw_stats = compute_distribution_stats(ones)
        assert math.isnan(raw_stats["kurtosis"])
        assert math.isnan(raw_stats["excess_kurtosis"])
        assert math.isnan(raw_stats["mean_row_kurtosis"])
        assert math.isclose(raw_stats["crest_factor"], 1.0, abs_tol=1e-6)

        right_stats = compute_distribution_stats(apply_hadamard_q_right(ones, s))
        row_stats = compute_distribution_stats(apply_hadamard_rotation(ones, s))
        assert math.isclose(right_stats["crest_factor"], math.sqrt(float(dim)), abs_tol=1e-4)
        assert row_stats["crest_factor"] < 5.0
        assert row_stats["kurtosis"] < 4.5

    def test_invalid_inputs_raise_value_error(self) -> None:
        with pytest.raises(ValueError):
            make_rademacher_signs(12)
        with pytest.raises(ValueError):
            fwht(torch.tensor(1.0))
        with pytest.raises(ValueError):
            fwht(torch.randn(4, 12))
        with pytest.raises(ValueError):
            hadamard_matrix(10)
        with pytest.raises(ValueError):
            build_hadamard_rotation(16, signs=torch.ones(8))
        with pytest.raises(ValueError):
            apply_hadamard_rotation(torch.randn(4, 16), torch.ones(8))
        with pytest.raises(ValueError):
            unrotate_hadamard(torch.randn(4, 16), torch.ones(8))


class TestRotationQuantizationComparisons:
    def test_kurtosis_reduction_and_weight_sqnr_norm_invariance(self) -> None:
        layer = generate_synthetic_layer(
            out_features=256, in_features=256, n_cal=512, n_eval=256, seed=0
        )
        w, x_eval = layer["w"], layer["x_eval"]
        s = make_rademacher_signs(256, seed=42, dtype=torch.float32)

        w_rot = apply_hadamard_rotation(w, s)
        x_rot = apply_hadamard_rotation(x_eval, s)

        ws0 = compute_distribution_stats(w)
        ws1 = compute_distribution_stats(w_rot)
        xs0 = compute_distribution_stats(x_eval)
        xs1 = compute_distribution_stats(x_rot)

        assert ws1["kurtosis"] < ws0["kurtosis"] / 3.0
        assert 2.5 < ws1["kurtosis"] < 3.5
        assert xs1["kurtosis"] < xs0["kurtosis"] / 2.0
        assert 2.5 < xs1["kurtosis"] < 3.5

        # Orthogonal rotation preserves Frobenius error: ||W - unrot(W_r_hat)|| == ||W_r - W_r_hat||.
        w_r_hat = dequantize_mxfp4(quantize_mxfp4(w_rot, block_size=32))
        sqnr_rot_space = compute_error_metrics(w_rot, w_r_hat)["sqnr_db"]
        sqnr_orig_space = compute_error_metrics(w, unrotate_hadamard(w_r_hat, s))["sqnr_db"]
        assert math.isclose(sqnr_rot_space, sqnr_orig_space, abs_tol=1e-4)

    @pytest.mark.parametrize("bits", [4, 3, 2])
    @pytest.mark.parametrize("method", ["rtn", "gptq"])
    def test_rotation_improves_rtn_and_gptq_across_bitwidths(
        self, method: str, bits: int
    ) -> None:
        layer = generate_synthetic_layer(
            out_features=256, in_features=256, n_cal=512, n_eval=256, seed=0
        )
        s = make_rademacher_signs(256, seed=42, dtype=torch.float32)
        r0 = evaluate_rotation_comparison(
            method,  # type: ignore[arg-type]
            layer["w"],
            layer["x_cal"],
            layer["x_eval"],
            bits=bits,
            group_size=128,
            signs=s,
            rotate=False,
        )
        r1 = evaluate_rotation_comparison(
            method,  # type: ignore[arg-type]
            layer["w"],
            layer["x_cal"],
            layer["x_eval"],
            bits=bits,
            group_size=128,
            signs=s,
            rotate=True,
        )
        assert r1["weight_sqnr_db"] > r0["weight_sqnr_db"] + 2.0
        assert r1["output_sqnr_db"] > r0["output_sqnr_db"] + 2.0
        assert r1["output_rel_l2"] < r0["output_rel_l2"]

    def test_rotation_microscaling_and_joint_wa_behavior(self) -> None:
        layer = generate_synthetic_layer(
            out_features=256, in_features=256, n_cal=512, n_eval=256, seed=0
        )
        w, xc, xe = layer["w"], layer["x_cal"], layer["x_eval"]
        s = make_rademacher_signs(256, seed=42, dtype=torch.float32)

        # MXFP4 (bs=32) gains strongly in both weight-only and W4A4 modes.
        mx_wo_0 = evaluate_rotation_comparison("mxfp4", w, xc, xe, 4, 32, s, rotate=False)
        mx_wo_1 = evaluate_rotation_comparison("mxfp4", w, xc, xe, 4, 32, s, rotate=True)
        assert mx_wo_1["output_sqnr_db"] > mx_wo_0["output_sqnr_db"] + 1.0
        assert math.isclose(mx_wo_0["effective_bpw"], 4.25, abs_tol=1e-9)

        mx_wa_0 = evaluate_rotation_comparison(
            "mxfp4", w, xc, xe, 4, 32, s, rotate=False, quantize_activations=True
        )
        mx_wa_1 = evaluate_rotation_comparison(
            "mxfp4", w, xc, xe, 4, 32, s, rotate=True, quantize_activations=True
        )
        assert mx_wa_0["act_sqnr_db"] is not None
        assert mx_wa_1["output_sqnr_db"] > mx_wa_0["output_sqnr_db"] + 0.5

        # MixFP4 shifts toward INT4 blocks after Gaussianization via rotation.
        mix_0 = evaluate_rotation_comparison("mixfp4", w, xc, xe, 4, 16, s, rotate=False)
        mix_1 = evaluate_rotation_comparison("mixfp4", w, xc, xe, 4, 16, s, rotate=True)
        assert mix_1["output_sqnr_db"] > mix_0["output_sqnr_db"]
        assert mix_1["int4_fraction"] > mix_0["int4_fraction"]

        # NVFP4 gains with larger block size (bs=128) where outliers inflate scales.
        nv128_0 = evaluate_rotation_comparison("nvfp4", w, xc, xe, 4, 128, s, rotate=False)
        nv128_1 = evaluate_rotation_comparison("nvfp4", w, xc, xe, 4, 128, s, rotate=True)
        assert nv128_1["output_sqnr_db"] > nv128_0["output_sqnr_db"] + 1.0

        # Joint W4A4 for RTN and GPTQ (with RTN activations).
        for method in ("rtn", "gptq"):
            wa_0 = evaluate_rotation_comparison(
                method, w, xc, xe, 4, 128, s, rotate=False, quantize_activations=True
            )
            wa_1 = evaluate_rotation_comparison(
                method, w, xc, xe, 4, 128, s, rotate=True, quantize_activations=True
            )
            assert wa_1["output_sqnr_db"] > wa_0["output_sqnr_db"] + 2.0

    def test_evaluate_rotation_comparison_validation(self) -> None:
        w = torch.randn(32, 64)
        x = torch.randn(64, 64)
        s = make_rademacher_signs(64)
        for fmt in ("nvfp4", "mxfp4", "mixfp4"):
            with pytest.raises(ValueError):
                evaluate_rotation_comparison(fmt, w, x, x, 3, 16, s, rotate=False)
        with pytest.raises(ValueError):
            evaluate_rotation_comparison("unknown", w, x, x, 4, 16, s, rotate=False)  # type: ignore[arg-type]


class TestOverheadAndBenchmark:
    def test_measure_fwht_overhead_fields_and_analytical_flops(self) -> None:
        rows = measure_fwht_overhead(
            batch_sizes=(1, 16), in_features=128, out_features=256, warmup=1, repeats=3
        )
        assert len(rows) == 2
        expected_flop_pct = 100.0 * math.log2(128.0) / (2.0 * 256.0)
        for row in rows:
            assert row["fwht_ms"] > 0.0
            assert row["linear_ms"] > 0.0
            assert math.isclose(row["analytical_flop_pct"], expected_flop_pct, abs_tol=1e-9)

    def test_run_benchmark_markdown_and_headings(self) -> None:
        md = run_benchmark(out_features=64, in_features=128, n_cal=256, n_eval=64, seed=0)
        assert not md.startswith("## ")
        assert "\n## " not in md
        assert "### " in md
        assert "not** full-LLM" in md
        assert "GPU kernel latency" in md
        for token in ("`RTN`", "`GPTQ`", "`NVFP4`", "`MXFP4`", "`MIXFP4`"):
            assert token in md
        assert "N/A (const)" in md

        with pytest.raises(ValueError):
            run_benchmark(out_features=64, in_features=96, n_cal=128, n_eval=64)
