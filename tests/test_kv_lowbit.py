"""CPU unit tests for KIVI low-bit KV-cache quantization, FP8, and TurboQuant-MSE."""

from __future__ import annotations

import math

import pytest
import torch

from inference_frontier.kv_lowbit import (
    beta_lloyd_max_codebook,
    dequantize_fp8_kv,
    dequantize_groupwise_asymmetric,
    dequantize_turboquant_mse,
    estimate_serving_economics,
    evaluate_kv_scheme,
    fwht,
    generate_synthetic_kv_workload,
    kv_memory_breakdown,
    make_rademacher_signs,
    quantize_fp8_kv,
    quantize_groupwise_asymmetric,
    quantize_turboquant_mse,
    randomized_hadamard_rotate,
    randomized_hadamard_unrotate,
)

torch.set_num_threads(1)


@pytest.mark.parametrize("bits", [2, 4])
@pytest.mark.parametrize("granularity", ["per_channel", "per_token"])
def test_kivi_constant_and_zero_tensors(bits: int, granularity: str) -> None:
    torch.set_num_threads(1)
    zeros = torch.zeros(1, 2, 64, 32, dtype=torch.float16)
    qz = quantize_groupwise_asymmetric(zeros, bits=bits, group_size=32, granularity=granularity, residual_window=0)  # type: ignore[arg-type]
    assert torch.equal(dequantize_groupwise_asymmetric(qz), zeros)

    const = torch.full((1, 2, 64, 32), 3.25, dtype=torch.float16)
    qc = quantize_groupwise_asymmetric(const, bits=bits, group_size=32, granularity=granularity, residual_window=0)  # type: ignore[arg-type]
    assert torch.allclose(dequantize_groupwise_asymmetric(qc), const, atol=1e-3)


def test_kivi_streaming_residual_alignment() -> None:
    torch.set_num_threads(1)
    torch.manual_seed(0)
    x = torch.randn(1, 4, 200, 64, dtype=torch.float16)
    # prefix = 200 - 30 = 170; full groups of 64 -> 128 quant tokens, 42 + 30 = 72 residual tokens.
    q = quantize_groupwise_asymmetric(x, bits=2, group_size=64, granularity="per_channel", residual_window=30)
    assert q.quant_tokens == 128
    assert q.residual_tokens == 72
    assert q.quant_tokens + q.residual_tokens == 200
    assert q.quant_tokens % 64 == 0
    rec = dequantize_groupwise_asymmetric(q)
    assert torch.equal(rec[:, :, 128:, :], x[:, :, 128:, :])

    # Residual window >= seq_len keeps entire tensor in FP16 with zero quantized groups.
    q_all_res = quantize_groupwise_asymmetric(x, bits=4, group_size=64, granularity="per_channel", residual_window=256)
    assert q_all_res.quant_tokens == 0
    assert q_all_res.residual_tokens == 200
    assert q_all_res.num_groups == 0
    assert torch.equal(dequantize_groupwise_asymmetric(q_all_res), x)


@pytest.mark.parametrize("granularity", ["per_channel", "per_token"])
def test_kivi_batch_size_and_non_divisible_head_dim(granularity: str) -> None:
    torch.set_num_threads(1)
    torch.manual_seed(3)
    bsz, n_heads, seq_len, head_dim = 3, 4, 96, 96
    x = torch.randn(bsz, n_heads, seq_len, head_dim, dtype=torch.float16)
    q = quantize_groupwise_asymmetric(x, bits=2, group_size=64, granularity=granularity, residual_window=16)  # type: ignore[arg-type]
    rec = dequantize_groupwise_asymmetric(q)
    assert rec.shape == x.shape
    assert rec.dtype == x.dtype

    # Single-tensor byte count must scale strictly linearly with batch_size.
    q1 = quantize_groupwise_asymmetric(x[:1], bits=2, group_size=64, granularity=granularity, residual_window=16)  # type: ignore[arg-type]
    assert q.packed_bytes() == bsz * q1.packed_bytes()
    mb = kv_memory_breakdown(
        scheme="kivi",
        seq_len=seq_len,
        n_kv_heads=n_heads,
        head_dim=head_dim,
        bits=2,
        group_size=64,
        residual_window=16,
        k_granularity=granularity,  # type: ignore[arg-type]
        v_granularity=granularity,  # type: ignore[arg-type]
    )
    assert 2 * q.packed_bytes() == bsz * mb.total_bytes_per_layer


@pytest.mark.parametrize("bits", [2, 4])
def test_kivi_per_channel_beats_per_token_on_k_outliers(bits: int) -> None:
    torch.set_num_threads(1)
    q, k, v = generate_synthetic_kv_workload(
        batch_size=1, n_kv_heads=4, seq_len=512, n_queries=16, head_dim=128, seed=7
    )
    m_ch = evaluate_kv_scheme(
        q, k, v, label="k_ch", scheme="kivi", bits=bits, group_size=64,
        residual_window=0, k_granularity="per_channel", v_granularity="per_token",
    )
    m_tok = evaluate_kv_scheme(
        q, k, v, label="k_tok", scheme="kivi", bits=bits, group_size=64,
        residual_window=0, k_granularity="per_token", v_granularity="per_token",
    )
    assert m_ch.k_sqnr_db > m_tok.k_sqnr_db + 5.0
    assert m_ch.max_logit_error < m_tok.max_logit_error


@pytest.mark.parametrize("bits", [2, 4])
def test_kivi_per_token_beats_per_channel_on_v_spikes(bits: int) -> None:
    torch.set_num_threads(1)
    q, k, v = generate_synthetic_kv_workload(
        batch_size=1, n_kv_heads=4, seq_len=512, n_queries=16, head_dim=128, seed=11
    )
    m_tok = evaluate_kv_scheme(
        q, k, v, label="v_tok", scheme="kivi", bits=bits, group_size=64,
        residual_window=0, k_granularity="per_channel", v_granularity="per_token",
    )
    m_ch = evaluate_kv_scheme(
        q, k, v, label="v_ch", scheme="kivi", bits=bits, group_size=64,
        residual_window=0, k_granularity="per_channel", v_granularity="per_channel",
    )
    assert m_tok.v_sqnr_db > m_ch.v_sqnr_db + 2.0


def test_fp8_e4m3_kv_baseline_fidelity_and_memory() -> None:
    torch.set_num_threads(1)
    q, k, v = generate_synthetic_kv_workload(
        batch_size=1, n_kv_heads=4, seq_len=256, n_queries=16, head_dim=64, seed=5
    )
    qk = quantize_fp8_kv(k, per_token=False)
    assert qk.packed_bytes() == k.numel() + 4
    assert torch.isfinite(dequantize_fp8_kv(qk)).all()

    zeros = torch.zeros(1, 2, 16, 32, dtype=torch.float16)
    qz = quantize_fp8_kv(zeros, per_token=True)
    assert torch.equal(dequantize_fp8_kv(qz), zeros)

    m_fp8 = evaluate_kv_scheme(q, k, v, label="fp8", scheme="fp8")
    assert m_fp8.attn_cosine_sim > 0.985
    assert m_fp8.k_sqnr_db > 28.0
    assert m_fp8.v_sqnr_db > 28.0
    assert m_fp8.compression_vs_fp16 == pytest.approx(2.0, rel=1e-3)


def test_fwht_and_rht_orthogonality() -> None:
    torch.set_num_threads(1)
    torch.manual_seed(17)
    x = torch.randn(2, 3, 16, 64)
    y = torch.randn(2, 3, 16, 64)
    hx = fwht(x)
    assert torch.allclose(fwht(hx), x, atol=1e-5)
    assert torch.allclose(hx.norm(dim=-1), x.norm(dim=-1), atol=1e-5)

    signs = make_rademacher_signs(64, seed=99)
    rx = randomized_hadamard_rotate(x, signs)
    ry = randomized_hadamard_rotate(y, signs)
    assert torch.allclose(randomized_hadamard_unrotate(rx, signs), x, atol=1e-5)
    dots_orig = (x * y).sum(dim=-1)
    dots_rot = (rx * ry).sum(dim=-1)
    assert torch.allclose(dots_rot, dots_orig, atol=1e-4)


def test_beta_lloyd_max_and_turboquant_mse() -> None:
    torch.set_num_threads(1)
    cb2 = beta_lloyd_max_codebook(128, bits=2)
    cb4 = beta_lloyd_max_codebook(128, bits=4)
    assert cb2.numel() == 4
    assert cb4.numel() == 16
    assert torch.all(cb2[1:] > cb2[:-1])
    assert torch.allclose(cb2, -torch.flip(cb2, dims=(0,)), atol=1e-6)
    # Unit-sphere coordinates have variance 1/d; std-normal 2-bit centroids are +/-0.4528, +/-1.5104.
    scaled = cb2 * math.sqrt(128.0)
    assert torch.allclose(scaled, torch.tensor([-1.5104, -0.4528, 0.4528, 1.5104]), atol=0.03)

    zeros = torch.zeros(1, 2, 16, 128, dtype=torch.float16)
    qz = quantize_turboquant_mse(zeros, bits=2, residual_window=0)
    assert torch.equal(dequantize_turboquant_mse(qz), zeros)

    q, k, v = generate_synthetic_kv_workload(
        batch_size=1, n_kv_heads=4, seq_len=256, n_queries=16, head_dim=128, seed=21
    )
    qt = quantize_turboquant_mse(k, bits=2, residual_window=0)
    mb = kv_memory_breakdown("turboquant_mse", seq_len=256, n_kv_heads=4, head_dim=128, bits=2, residual_window=0)
    assert 2 * qt.packed_bytes() == mb.total_bytes_per_layer
    assert mb.effective_bpe == pytest.approx(2.125)

    # RHT smears persistent K channel outliers, strongly beating unrotated per-token KIVI-2.
    m_tq = evaluate_kv_scheme(q, k, v, label="tq2", scheme="turboquant_mse", bits=2, residual_window=0)
    m_ktok = evaluate_kv_scheme(
        q, k, v, label="k_tok", scheme="kivi", bits=2, group_size=64,
        residual_window=0, k_granularity="per_token", v_granularity="per_token",
    )
    assert m_tq.k_sqnr_db > m_ktok.k_sqnr_db + 3.0


def test_memory_amortization_4k_32k_128k() -> None:
    torch.set_num_threads(1)
    fp16 = kv_memory_breakdown("fp16", seq_len=4096, n_kv_heads=8, head_dim=128, n_layers=80)
    assert fp16.bytes_per_token_layer == pytest.approx(4096.0)
    assert fp16.effective_bpe == pytest.approx(16.0)

    bpes = []
    for ctx in (4096, 32768, 131072):
        mb = kv_memory_breakdown(
            "kivi", seq_len=ctx, n_kv_heads=8, head_dim=128, n_layers=80,
            bits=2, group_size=64, residual_window=128,
        )
        bpes.append(mb.effective_bpe)
    # Amortized FP16 residual window overhead shrinks as context grows.
    assert bpes[0] > bpes[1] > bpes[2] > 2.5
    assert bpes[2] < 2.52


def test_serving_economics_and_reproducibility() -> None:
    torch.set_num_threads(1)
    econ_32k = {r["label"]: r for r in estimate_serving_economics(ctx_len=32768)}
    assert econ_32k["FP16"]["max_batch"] < econ_32k["FP8 E4M3"]["max_batch"]
    assert econ_32k["FP8 E4M3"]["max_batch"] < econ_32k["KIVI-4 (g=64, R=128)"]["max_batch"]
    assert econ_32k["KIVI-4 (g=64, R=128)"]["max_batch"] < econ_32k["KIVI-2 (g=64, R=128)"]["max_batch"]
    assert econ_32k["KIVI-2 (g=64, R=128)"]["usd_per_1m_tok"] < econ_32k["FP16"]["usd_per_1m_tok"]

    q, k, v = generate_synthetic_kv_workload(seq_len=256, n_kv_heads=4, n_queries=8, head_dim=64, seed=42)
    m1 = evaluate_kv_scheme(q, k, v, label="r", scheme="kivi", bits=2, group_size=64, residual_window=32)
    m2 = evaluate_kv_scheme(q, k, v, label="r", scheme="kivi", bits=2, group_size=64, residual_window=32)
    assert m1 == m2


def test_input_validation() -> None:
    torch.set_num_threads(1)
    x = torch.randn(1, 2, 16, 32)
    with pytest.raises(ValueError, match="4D"):
        quantize_groupwise_asymmetric(torch.randn(16, 32))
    with pytest.raises(ValueError, match="bits"):
        quantize_groupwise_asymmetric(x, bits=3)
    with pytest.raises(ValueError, match="group_size"):
        quantize_groupwise_asymmetric(x, group_size=0)
    with pytest.raises(ValueError, match="residual_window"):
        quantize_groupwise_asymmetric(x, residual_window=-1)
    with pytest.raises(ValueError, match="granularity"):
        quantize_groupwise_asymmetric(x, granularity="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="power of 2"):
        fwht(torch.randn(4, 12))
    with pytest.raises(ValueError, match="power of 2"):
        quantize_turboquant_mse(torch.randn(1, 2, 16, 12))
