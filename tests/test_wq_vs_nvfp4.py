"""Tests for head-to-head weight-only INT4 vs. microscaling FP4 comparison."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from inference_frontier.nvfp4 import (
    dequantize_mixfp4,
    dequantize_mxfp4,
    dequantize_nvfp4,
    quantize_mixfp4,
    quantize_mxfp4,
    quantize_nvfp4,
)
from inference_frontier.weight_quant import (
    compute_error_metrics,
    dequantize_weight,
    generate_synthetic_layer,
    quantize_gptq,
    quantize_hqq,
    quantize_rtn,
)
from inference_frontier.wq_vs_nvfp4 import (
    REGIME_ORDER,
    compare_all_regimes,
    describe_metadata_accounting,
    evaluate_regime,
    fp4_effective_bpw,
    generate_regime_layer,
    run_benchmark,
    weight_quant_effective_bpw,
)

torch.set_num_threads(1)


class TestMetadataAccounting:
    def test_exact_bpw_on_512x512(self) -> None:
        rows = {r.label: r for r in describe_metadata_accounting(512, 512, (128, 64))}
        n = 512 * 512

        assert math.isclose(rows["INT4 asym (g=128)"].total_bpw, 4.25, abs_tol=1e-12)
        assert math.isclose(rows["INT4 asym (g=64)"].total_bpw, 4.50, abs_tol=1e-12)
        assert math.isclose(rows["MXFP4 (b=32)"].total_bpw, 4.25, abs_tol=1e-12)
        assert math.isclose(
            rows["NVFP4 (b=16)"].total_bpw, 4.50 + 32.0 / n, abs_tol=1e-12
        )
        assert math.isclose(
            rows["MixFP4 (b=16)"].total_bpw, 4.5625 + 32.0 / n, abs_tol=1e-12
        )

        # Verify actual quantized tensor helpers agree with analytical breakdown.
        w = torch.randn(512, 512) * 0.04
        assert math.isclose(
            weight_quant_effective_bpw(quantize_rtn(w, bits=4, group_size=128)),
            rows["INT4 asym (g=128)"].total_bpw,
            abs_tol=1e-12,
        )
        assert math.isclose(
            weight_quant_effective_bpw(quantize_hqq(w, bits=4, group_size=64, iters=1)),
            rows["INT4 asym (g=64)"].total_bpw,
            abs_tol=1e-12,
        )
        q_mx = quantize_mxfp4(w, block_size=32)
        q_nv = quantize_nvfp4(w, block_size=16)
        q_mix = quantize_mixfp4(w, block_size=16)
        assert math.isclose(fp4_effective_bpw(q_mx), q_mx.bits_per_element, abs_tol=1e-12)
        assert math.isclose(
            fp4_effective_bpw(q_nv), q_nv.bits_per_element + 32.0 / n, abs_tol=1e-12
        )
        assert math.isclose(
            fp4_effective_bpw(q_mix), q_mix.bits_per_element + 32.0 / n, abs_tol=1e-12
        )

    def test_padding_accounted_on_non_divisible_shape(self) -> None:
        w = torch.randn(17, 75) * 0.05
        n = 17 * 75
        rows = {r.label: r for r in describe_metadata_accounting(17, 75, (64,))}

        qw = quantize_rtn(w, bits=4, group_size=64)
        assert math.isclose(
            weight_quant_effective_bpw(qw), rows["INT4 asym (g=64)"].total_bpw, abs_tol=1e-12
        )
        assert rows["INT4 asym (g=64)"].padding_bpw > 0.0

        q_mx = quantize_mxfp4(w, block_size=32)
        q_nv = quantize_nvfp4(w, block_size=16)
        q_mix = quantize_mixfp4(w, block_size=16)
        assert math.isclose(
            fp4_effective_bpw(q_mx), rows["MXFP4 (b=32)"].total_bpw, abs_tol=1e-12
        )
        assert math.isclose(
            fp4_effective_bpw(q_nv), rows["NVFP4 (b=16)"].total_bpw, abs_tol=1e-12
        )
        assert math.isclose(
            fp4_effective_bpw(q_mix), rows["MixFP4 (b=16)"].total_bpw, abs_tol=1e-12
        )
        assert rows["MXFP4 (b=32)"].padding_bpw > 0.0
        assert math.isclose(
            rows["NVFP4 (b=16)"].tensor_scale_bpw, 32.0 / n, abs_tol=1e-12
        )

    def test_invalid_inputs_raise(self) -> None:
        with pytest.raises(ValueError):
            describe_metadata_accounting(0, 64)
        with pytest.raises(ValueError):
            describe_metadata_accounting(64, 64, (0,))
        with pytest.raises(ValueError):
            generate_regime_layer("bogus")  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            evaluate_regime("gaussian_isotropic", group_sizes=())
        with pytest.raises(TypeError):
            fp4_effective_bpw(torch.zeros(4))  # type: ignore[arg-type]


class TestRegimeGenerators:
    def test_determinism_rng_isolation_and_variance_matching(self) -> None:
        target_std = 1.0 / math.sqrt(128.0)
        for regime in REGIME_ORDER:
            torch.manual_seed(777)
            expected_next = torch.randn(3)

            torch.manual_seed(777)
            a = generate_regime_layer(regime, 64, 128, n_cal=128, n_eval=64, seed=5)
            actual_next = torch.randn(3)
            b = generate_regime_layer(regime, 64, 128, n_cal=128, n_eval=64, seed=5)

            assert torch.equal(expected_next, actual_next)
            for k in ("w", "x_cal", "x_eval", "outlier_idx", "channel_std"):
                assert torch.equal(a[k], b[k])
            assert math.isclose(float(a["w"].std().item()), target_std, rel_tol=0.10)

        # Regime (b) must match weight_quant.generate_synthetic_layer identically.
        ref_b = generate_synthetic_layer(64, 128, n_cal=128, n_eval=64, seed=5)
        got_b = generate_regime_layer(
            "heavy_tail_correlated", 64, 128, n_cal=128, n_eval=64, seed=5
        )
        for k in ("w", "x_cal", "x_eval", "outlier_idx", "channel_std"):
            assert torch.equal(ref_b[k], got_b[k])


class TestQuantizerReuseAndProperties:
    def test_matches_underlying_quantizers_exactly(self) -> None:
        res = evaluate_regime(
            "heavy_tail_correlated",
            out_features=64,
            in_features=128,
            n_cal=256,
            n_eval=64,
            group_sizes=(128, 64),
            seed=3,
        )
        layer = generate_synthetic_layer(64, 128, n_cal=256, n_eval=64, seed=3)
        w, xc, xe = layer["w"], layer["x_cal"], layer["x_eval"]
        y_ref = F.linear(xe, w)

        wo_by_fmt = {r["format"]: r for r in res["weight_only"]}
        a4_by_fmt = {r["format"]: r for r in res["w4a4"]}

        # Check GPTQ (g=128) weight-only reuse.
        w_gptq = dequantize_weight(quantize_gptq(w, xc, bits=4, group_size=128))
        exp_gptq = compute_error_metrics(y_ref, F.linear(xe, w_gptq))
        assert math.isclose(
            wo_by_fmt["GPTQ (g=128)"]["output_sqnr_db"], exp_gptq["sqnr_db"], abs_tol=1e-9
        )
        assert math.isclose(
            wo_by_fmt["GPTQ (g=128)"]["output_rel_l2"],
            exp_gptq["rel_l2_error"],
            abs_tol=1e-9,
        )

        # Check NVFP4 weight-only and W4A4 reuse.
        w_nv = dequantize_nvfp4(quantize_nvfp4(w, block_size=16))
        x_nv = dequantize_nvfp4(quantize_nvfp4(xe, block_size=16))
        exp_nv_wo = compute_error_metrics(y_ref, F.linear(xe, w_nv))
        exp_nv_a4 = compute_error_metrics(y_ref, F.linear(x_nv, w_nv))
        assert math.isclose(
            wo_by_fmt["NVFP4 (b=16)"]["output_sqnr_db"], exp_nv_wo["sqnr_db"], abs_tol=1e-9
        )
        assert math.isclose(
            a4_by_fmt["NVFP4 (W+A, b=16)"]["output_sqnr_db"],
            exp_nv_a4["sqnr_db"],
            abs_tol=1e-9,
        )

        # Check MXFP4 and MixFP4 W4A4 reuse.
        w_mx = dequantize_mxfp4(quantize_mxfp4(w, block_size=32))
        x_mx = dequantize_mxfp4(quantize_mxfp4(xe, block_size=32))
        assert math.isclose(
            a4_by_fmt["MXFP4 (W+A, b=32)"]["output_sqnr_db"],
            compute_error_metrics(y_ref, F.linear(x_mx, w_mx))["sqnr_db"],
            abs_tol=1e-9,
        )
        w_mix = dequantize_mixfp4(quantize_mixfp4(w, block_size=16))
        x_mix = dequantize_mixfp4(quantize_mixfp4(xe, block_size=16))
        assert math.isclose(
            a4_by_fmt["MixFP4 (W+A, b=16)"]["output_sqnr_db"],
            compute_error_metrics(y_ref, F.linear(x_mix, w_mix))["sqnr_db"],
            abs_tol=1e-9,
        )

        # Check hybrid GPTQ (g=64) + NVFP4 A reuse and W32A4-ref metadata.
        w_gptq64 = dequantize_weight(quantize_gptq(w, xc, bits=4, group_size=64))
        assert math.isclose(
            a4_by_fmt["GPTQ (g=64) + NVFP4 A"]["output_sqnr_db"],
            compute_error_metrics(y_ref, F.linear(x_nv, w_gptq64))["sqnr_db"],
            abs_tol=1e-9,
        )
        assert a4_by_fmt["FP32 W + NVFP4 A"]["effective_bpw_w"] == 32.0
        assert a4_by_fmt["FP32 W + NVFP4 A"]["w_quant_ms"] == 0.0

    def test_cross_regime_ranking_and_mixfp4_invariants(self) -> None:
        all_res = compare_all_regimes(
            out_features=256,
            in_features=256,
            n_cal=512,
            n_eval=256,
            group_sizes=(128, 64),
            seed=0,
        )

        # MixFP4 >= NVFP4 weight SQNR on every regime by per-block MSE selection.
        for regime in REGIME_ORDER:
            wo = {r["format"]: r for r in all_res[regime]["weight_only"]}
            a4 = {r["format"]: r for r in all_res[regime]["w4a4"]}
            assert wo["MixFP4 (b=16)"]["weight_sqnr_db"] >= (
                wo["NVFP4 (b=16)"]["weight_sqnr_db"] - 1e-12
            )
            # Quantizing activations strictly degrades output SQNR vs. weight-only.
            assert a4["MXFP4 (W+A, b=32)"]["output_sqnr_db"] < wo["MXFP4 (b=32)"]["output_sqnr_db"]
            assert a4["NVFP4 (W+A, b=16)"]["output_sqnr_db"] < wo["NVFP4 (b=16)"]["output_sqnr_db"]
            assert a4["MixFP4 (W+A, b=16)"]["output_sqnr_db"] < wo["MixFP4 (b=16)"]["output_sqnr_db"]

        # Regime (b) heavy-tail + correlated: GPTQ leads at 4.25 bpw; NVFP4 beats HQQ/RTN at 4.50.
        wo_b = {r["format"]: r for r in all_res["heavy_tail_correlated"]["weight_only"]}
        assert wo_b["GPTQ (g=128)"]["output_sqnr_db"] > wo_b["MXFP4 (b=32)"]["output_sqnr_db"]
        assert wo_b["GPTQ (g=128)"]["output_sqnr_db"] > wo_b["HQQ (g=128)"]["output_sqnr_db"]
        assert wo_b["NVFP4 (b=16)"]["output_sqnr_db"] > wo_b["HQQ (g=64)"]["output_sqnr_db"]

        # Regime (c) uniform + outliers: HQQ and MixFP4 beat NVFP4; MixFP4 uses more INT4 blocks.
        wo_c = {r["format"]: r for r in all_res["uniform_outliers"]["weight_only"]}
        assert wo_c["HQQ (g=64)"]["output_sqnr_db"] > wo_c["NVFP4 (b=16)"]["output_sqnr_db"]
        assert wo_c["MixFP4 (b=16)"]["output_sqnr_db"] > wo_c["NVFP4 (b=16)"]["output_sqnr_db"]
        assert wo_c["MixFP4 (b=16)"]["int4_fraction"] > wo_b["MixFP4 (b=16)"]["int4_fraction"]


class TestBenchmarkMarkdown:
    def test_run_benchmark_structure_and_headings(self) -> None:
        md = run_benchmark(
            out_features=64,
            in_features=128,
            n_cal=256,
            n_eval=64,
            group_sizes=(128, 64),
            seed=0,
        )
        lines = md.splitlines()
        headings = [line for line in lines if line.startswith("#")]
        assert headings
        assert all(h.startswith("### ") for h in headings)
        assert not any(line.startswith("## ") for line in lines)

        for token in (
            "RTN (g=128)",
            "AWQ (g=128)",
            "GPTQ (g=128)",
            "HQQ (g=128)",
            "RTN (g=64)",
            "AWQ (g=64)",
            "GPTQ (g=64)",
            "HQQ (g=64)",
            "MXFP4 (b=32)",
            "NVFP4 (b=16)",
            "MixFP4 (b=16)",
            "W4A4-FP4",
            "W4A4-hybrid",
            "W32A4-ref",
            "Regime (a):",
            "Regime (b):",
            "Regime (c):",
            "not** full-LLM perplexity",
        ):
            assert token in md
