"""Tests for FP8 (E4M3fn/E5M2) KV-cache quantization vs. MLA compression."""

from __future__ import annotations

import pytest
import torch

from inference_frontier.fp8_kv import (
    ALL_SCHEMES,
    DEFAULT_KV_GEOMETRY,
    FP8_E4M3_MAX,
    FP8_E4M3_MIN_NORMAL,
    FP8_E4M3_MIN_SUBNORMAL,
    FP8_E5M2_MAX,
    FP8_E5M2_MIN_NORMAL,
    FP8_E5M2_MIN_SUBNORMAL,
    FP8_E5M2_POS_TABLE,
    compute_kv_storage_stats,
    dequantize_fp8,
    evaluate_attention_quant_error,
    fake_quantize_fp8,
    quantize_fp8,
    quantize_fp8_values,
    run_benchmark,
)
from inference_frontier.hw_sim import HARDWARE_PRESETS
from inference_frontier.nvfp4 import FP8_E4M3_POS_TABLE

torch.set_num_threads(1)


def test_fp8_codebook_tables_and_rne_ties() -> None:
    assert FP8_E4M3_POS_TABLE.numel() == 127
    assert FP8_E4M3_POS_TABLE[-1].item() == FP8_E4M3_MAX
    assert FP8_E4M3_POS_TABLE[1].item() == FP8_E4M3_MIN_SUBNORMAL
    assert FP8_E4M3_POS_TABLE[8].item() == FP8_E4M3_MIN_NORMAL

    assert FP8_E5M2_POS_TABLE.numel() == 124
    assert FP8_E5M2_POS_TABLE[-1].item() == FP8_E5M2_MAX
    assert FP8_E5M2_POS_TABLE[1].item() == FP8_E5M2_MIN_SUBNORMAL
    assert FP8_E5M2_POS_TABLE[4].item() == FP8_E5M2_MIN_NORMAL

    # Exact roundtrip for all positive and negative finite table values.
    for fmt, table in (("e4m3", FP8_E4M3_POS_TABLE), ("e5m2", FP8_E5M2_POS_TABLE)):
        signed = torch.cat((-table[1:].flip(0), table))
        rt = quantize_fp8_values(signed, fmt=fmt).to(torch.float32)
        assert torch.equal(rt, signed)

    # IEEE round-to-nearest-even at midpoints (0.5 * min_subnormal -> 0, 1.5 * min_subnormal -> 2 * min_subnormal).
    e4_ties = torch.tensor(
        [0.5 * FP8_E4M3_MIN_SUBNORMAL, 1.5 * FP8_E4M3_MIN_SUBNORMAL], dtype=torch.float32
    )
    assert torch.equal(
        quantize_fp8_values(e4_ties, fmt="e4m3").to(torch.float32),
        torch.tensor([0.0, 2.0 * FP8_E4M3_MIN_SUBNORMAL]),
    )
    e5_ties = torch.tensor(
        [0.5 * FP8_E5M2_MIN_SUBNORMAL, 1.5 * FP8_E5M2_MIN_SUBNORMAL], dtype=torch.float32
    )
    assert torch.equal(
        quantize_fp8_values(e5_ties, fmt="e5m2").to(torch.float32),
        torch.tensor([0.0, 2.0 * FP8_E5M2_MIN_SUBNORMAL]),
    )


@pytest.mark.parametrize(
    ("fmt", "max_val", "min_sub", "min_norm", "overflow"),
    [
        ("e4m3", FP8_E4M3_MAX, FP8_E4M3_MIN_SUBNORMAL, FP8_E4M3_MIN_NORMAL, 500.0),
        ("e5m2", FP8_E5M2_MAX, FP8_E5M2_MIN_SUBNORMAL, FP8_E5M2_MIN_NORMAL, 61440.0),
    ],
)
def test_quantize_fp8_special_values_and_subnormals(
    fmt: str,
    max_val: float,
    min_sub: float,
    min_norm: float,
    overflow: float,
) -> None:
    x = torch.tensor(
        [0.0, min_sub, -min_sub, min_norm, overflow, -overflow, float("inf"), float("-inf"), float("nan")],
        dtype=torch.float32,
    )
    q_keep = quantize_fp8_values(x, fmt=fmt, flush_subnormals=False).to(torch.float32)  # type: ignore[arg-type]
    assert q_keep[0].item() == 0.0
    assert q_keep[1].item() == min_sub
    assert q_keep[2].item() == -min_sub
    assert q_keep[3].item() == min_norm
    assert q_keep[4].item() == max_val
    assert q_keep[5].item() == -max_val
    assert q_keep[6].item() == max_val
    assert q_keep[7].item() == -max_val
    assert torch.isnan(q_keep[8])

    q_ftz = quantize_fp8_values(x, fmt=fmt, flush_subnormals=True).to(torch.float32)  # type: ignore[arg-type]
    assert q_ftz[1].item() == 0.0
    assert q_ftz[2].item() == 0.0
    assert q_ftz[3].item() == min_norm
    assert torch.isnan(q_ftz[8])


def test_quantize_fp8_nonfinite_and_zero_slices() -> None:
    x = torch.tensor(
        [
            [[[1.0, -2.0, float("nan"), 3.0], [0.5, float("inf"), -0.5, float("-inf")]]],
            [[[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]],
            [[[float("nan"), float("inf"), float("-inf"), 0.0], [0.0, 0.0, 0.0, 0.0]]],
        ],
        dtype=torch.float32,
    )  # shape (3, 1, 2, 4)
    for fmt, rtol in (("e4m3", 0.065), ("e5m2", 0.13)):
        q = quantize_fp8(x, fmt=fmt, scale_mode="per_head", head_dim=1, token_dim=2)
        dq = dequantize_fp8(q)
        # Sibling finite values in batch 0 remain finite within half-ULP FP8 tolerance.
        assert torch.allclose(dq[0, 0, 0, [0, 1, 3]], x[0, 0, 0, [0, 1, 3]], rtol=rtol, atol=1e-4)
        assert torch.isnan(dq[0, 0, 0, 2])
        assert torch.isfinite(dq[0, 0, 1, 1]) and dq[0, 0, 1, 1] > 0.0
        assert torch.isfinite(dq[0, 0, 1, 3]) and dq[0, 0, 1, 3] < 0.0
        # All-zero batch reconstructs exactly to zero.
        assert torch.equal(dq[1], torch.zeros_like(dq[1]))
        assert q.scales[1].item() == 1.0
        # All-non-finite / zero batch stays clean (no NaN leak to 0.0 element).
        assert torch.isnan(dq[2, 0, 0, 0])
        assert dq[2, 0, 0, 3].item() == 0.0
        assert q.scales[2].item() == 1.0


@pytest.mark.parametrize("fmt", ["e4m3", "e5m2"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_quantize_fp8_storage_and_scale_shapes(fmt: str, dtype: torch.dtype) -> None:
    torch.manual_seed(0)
    gqa = torch.randn(2, 4, 16, 32, dtype=dtype)
    expected_gqa_scales = {
        "per_tensor": (1, 1, 1, 1),
        "per_head": (2, 4, 1, 1),
        "per_token": (2, 1, 16, 1),
        "per_token_head": (2, 4, 16, 1),
    }
    for mode, shape in expected_gqa_scales.items():
        q = quantize_fp8(gqa, fmt=fmt, scale_mode=mode, head_dim=1, token_dim=2)  # type: ignore[arg-type]
        assert q.data.element_size() == 1
        assert q.payload_bytes == gqa.numel()
        assert q.scales.dtype == torch.float32
        assert tuple(q.scales.shape) == shape
        assert q.scale_bytes == q.scales.numel() * 4
        assert q.total_bytes == q.payload_bytes + q.scale_bytes
        dq = dequantize_fp8(q)
        assert dq.shape == gqa.shape
        assert dq.dtype == dtype

    mla = torch.randn(2, 16, 40, dtype=dtype)
    expected_mla_scales = {
        "per_tensor": (1, 1, 1),
        "per_head": (2, 1, 1),
        "per_token": (2, 16, 1),
        "per_token_head": (2, 16, 1),
    }
    for mode, shape in expected_mla_scales.items():
        q = quantize_fp8(mla, fmt=fmt, scale_mode=mode, head_dim=None, token_dim=1)  # type: ignore[arg-type]
        assert q.data.element_size() == 1
        assert tuple(q.scales.shape) == shape
        assert dequantize_fp8(q).dtype == dtype


def test_e4m3_vs_e5m2_precision_and_dynamic_range_tradeoff() -> None:
    gen = torch.Generator().manual_seed(7)
    x_norm = torch.randn(64, 128, generator=gen)
    e4 = fake_quantize_fp8(x_norm, fmt="e4m3", scale_mode="per_tensor")
    e5 = fake_quantize_fp8(x_norm, fmt="e5m2", scale_mode="per_tensor")
    err4 = (e4 - x_norm).norm() / x_norm.norm()
    err5 = (e5 - x_norm).norm() / x_norm.norm()
    # 3 mantissa bits (E4M3) gives roughly 2x lower relative error than 2 mantissa bits (E5M2).
    assert err4 < err5 * 0.7

    # Extreme 1e6x dynamic range inside one slice pushes small entries into E4M3 subnormals/underflow.
    x_ext = torch.tensor([1e4, 0.1, -0.1, 0.05, 0.01], dtype=torch.float32)
    e4_ext = fake_quantize_fp8(x_ext, fmt="e4m3", scale_mode="per_tensor")
    e5_ext = fake_quantize_fp8(x_ext, fmt="e5m2", scale_mode="per_tensor")
    rel4 = ((e4_ext[1:] - x_ext[1:]).abs() / x_ext[1:].abs()).max().item()
    rel5 = ((e5_ext[1:] - x_ext[1:]).abs() / x_ext[1:].abs()).max().item()
    assert rel5 < rel4


def test_validation_errors() -> None:
    x = torch.randn(1, 2, 4, 8)
    with pytest.raises(ValueError, match="Unsupported FP8 format"):
        quantize_fp8(x, fmt="fp9")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Unsupported scale_mode"):
        quantize_fp8(x, scale_mode="per_channel")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="positive and finite"):
        quantize_fp8(x, fixed_scale=0.0)
    with pytest.raises(ValueError, match="positive and finite"):
        quantize_fp8(x, fixed_scale=float("inf"))
    with pytest.raises(ValueError, match="collides"):
        quantize_fp8(x, scale_mode="per_head", head_dim=-1)
    with pytest.raises(ValueError, match="seq_len"):
        compute_kv_storage_stats(0, "gqa_fp16")
    with pytest.raises(ValueError, match="Unsupported scheme"):
        compute_kv_storage_stats(1024, "mha_int4")  # type: ignore[arg-type]


def test_compute_kv_storage_stats_exact_math() -> None:
    g = DEFAULT_KV_GEOMETRY
    seq_len = 8192

    g16 = compute_kv_storage_stats(seq_len, "gqa_fp16", scale_mode="per_token_head")
    g8_th = compute_kv_storage_stats(seq_len, "gqa_fp8_e4m3", scale_mode="per_token_head")
    g8_h = compute_kv_storage_stats(seq_len, "gqa_fp8_e4m3", scale_mode="per_head")
    m16 = compute_kv_storage_stats(seq_len, "mla_fp16", scale_mode="per_token_head")
    m8_th = compute_kv_storage_stats(seq_len, "mla_fp8_e4m3", scale_mode="per_token_head")
    m8_h = compute_kv_storage_stats(seq_len, "mla_fp8_e5m2", scale_mode="per_head")

    assert g16["payload_bytes"] == seq_len * g.n_layers * (2 * 8 * 128) * 2
    assert g16["scale_bytes"] == 0
    assert g16["ratio_vs_gqa_fp16"] == pytest.approx(1.0)

    assert g8_th["payload_bytes"] == g16["payload_bytes"] // 2
    assert g8_th["scale_bytes"] == seq_len * g.n_layers * (2 * 8) * 4
    assert g8_h["scale_bytes"] == g.n_layers * (2 * 8) * 4
    assert g8_h["total_bytes"] < g8_th["total_bytes"]

    assert m16["payload_bytes"] == seq_len * g.n_layers * (512 + 64) * 2
    assert m16["ratio_vs_gqa_fp16"] == pytest.approx(2048 / 576)

    assert m8_th["payload_bytes"] == m16["payload_bytes"] // 2
    assert m8_th["scale_bytes"] == seq_len * g.n_layers * 2 * 4
    assert m8_h["scale_bytes"] == g.n_layers * 2 * 4
    assert m8_th["ratio_vs_gqa_fp16"] == pytest.approx(4096 / (576 + 8))

    assert m8_th["total_bytes"] < m16["total_bytes"] < g8_th["total_bytes"] < g16["total_bytes"]

    # Transfer latency matches hw_sim decimal GB / interconnect_gbs * 1000.
    for hw_key in ("h200", "gb200_nvl72_gpu"):
        expected_ms = (m8_th["total_gb"] / HARDWARE_PRESETS[hw_key].interconnect_gbs) * 1000.0
        assert m8_th["transfer_ms"][hw_key] == pytest.approx(expected_ms)
        assert m8_th["transfer_ms"][hw_key] < g16["transfer_ms"][hw_key]

    # per_head scale metadata stays constant across sequence lengths.
    assert compute_kv_storage_stats(65536, "mla_fp8_e4m3", scale_mode="per_head")["scale_bytes"] == m8_h["scale_bytes"]


def test_evaluate_attention_quant_error_and_ablation_paths() -> None:
    res1 = evaluate_attention_quant_error(seq_len=1024, scale_mode="per_token_head", seed=42)
    res2 = evaluate_attention_quant_error(seq_len=1024, scale_mode="per_token_head", seed=42)
    assert res1 == res2
    assert set(res1.keys()) == set(ALL_SCHEMES)

    for ref_key in ("gqa_fp16", "mla_fp16"):
        assert res1[ref_key]["output_cosine_sim"] == pytest.approx(1.0)
        assert res1[ref_key]["max_logit_err"] == 0.0
        assert res1[ref_key]["rel_l2_err"] == 0.0

    for key in ("gqa_fp8_e4m3", "mla_fp8_e4m3"):
        assert res1[key]["output_cosine_sim"] > 0.99
    assert res1["gqa_fp8_e4m3"]["logit_rmse"] < res1["gqa_fp8_e5m2"]["logit_rmse"]
    assert res1["mla_fp8_e4m3"]["logit_rmse"] < res1["mla_fp8_e5m2"]["logit_rmse"]

    # kr_fp16 keeps RoPE keys unquantized so error is strictly no worse than full FP8.
    res_kr = evaluate_attention_quant_error(
        seq_len=1024, scale_mode="per_token_head", seed=42, kr_fp16=True
    )
    assert res_kr["mla_fp8_e4m3"]["logit_rmse"] < res1["mla_fp8_e4m3"]["logit_rmse"]

    # Static scale=1.0 path executes cleanly.
    res_static = evaluate_attention_quant_error(
        seq_len=1024, scale_mode="per_tensor", seed=42, fixed_scale=1.0
    )
    assert 0.0 <= abs(res_static["gqa_fp8_e4m3"]["output_cosine_sim"]) <= 1.0001


def test_run_benchmark_markdown_contract() -> None:
    md = run_benchmark(context_lengths=(1024, 2048), ablation_seq_len=1024)
    assert "analytical simulation, not hardware measurement" in md
    assert "CPU-measured tensor metrics" in md
    assert "H200 NVLink (450 GB/s)" in md
    assert "GB200 NVLink (900 GB/s)" in md
    for label in (
        "GQA-FP16",
        "GQA-FP8-E4M3",
        "GQA-FP8-E5M2",
        "MLA-FP16",
        "MLA-FP8-E4M3",
        "MLA-FP8-E5M2",
    ):
        assert label in md
    assert "static scale=1.0" in md
    assert "`k_r` FP16" in md
