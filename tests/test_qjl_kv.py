"""CPU unit tests for QJL 1-bit sign-sketch residual correction (qjl_kv)."""

from __future__ import annotations

import math

import pytest
import torch

from inference_frontier.kv_lowbit import (
    dequantize_turboquant_mse,
    generate_synthetic_kv_workload,
    kv_memory_breakdown,
    quantize_turboquant_mse,
)
from inference_frontier.qjl_kv import (
    SQRT_PI_OVER_2,
    estimate_qjl_serving_economics,
    estimate_turboquant_prod_inner_products,
    evaluate_attention_scheme,
    make_gaussian_projection,
    measure_unbiasedness_experiment,
    qjl_encode,
    qjl_estimate_inner_products,
    qjl_kv_memory_breakdown,
    qjl_theoretical_variance,
    quantize_turboquant_prod_keys,
)

torch.set_num_threads(1)


def test_qjl_zero_vectors_and_all_residual() -> None:
    torch.set_num_threads(1)
    q = torch.randn(1, 2, 4, 64, dtype=torch.float32)
    zeros = torch.zeros(1, 2, 16, 64, dtype=torch.float32)
    sk_z = qjl_encode(zeros, sketch_dim=64, residual_window=0, proj_seed=11)
    dots_z = qjl_estimate_inner_products(q, sk_z)
    assert dots_z.shape == (1, 2, 4, 16)
    assert torch.equal(dots_z, torch.zeros_like(dots_z))

    k = torch.randn(1, 2, 16, 64, dtype=torch.float16)
    sk_all_res = qjl_encode(k, sketch_dim=64, residual_window=32, proj_seed=11)
    assert sk_all_res.quant_tokens == 0
    assert sk_all_res.residual_tokens == 16
    assert sk_all_res.packed_bytes() == k.numel() * 2
    dots_res = qjl_estimate_inner_products(q, sk_all_res)
    exact = torch.matmul(q, k.float().transpose(-2, -1))
    assert torch.allclose(dots_res, exact, atol=1e-4)

    prod_all_res = quantize_turboquant_prod_keys(k, mse_bits=2, sketch_dim=64, residual_window=32)
    assert prod_all_res.qjl.quant_tokens == 0
    assert prod_all_res.packed_bytes() == k.numel() * 2
    dots_prod = estimate_turboquant_prod_inner_products(q, prod_all_res)
    assert torch.allclose(dots_prod, exact, atol=1e-4)


def test_qjl_manual_formula_and_residual_tail_exactness() -> None:
    torch.set_num_threads(1)
    torch.manual_seed(5)
    q = torch.randn(1, 2, 6, 64, dtype=torch.float32)
    k = torch.randn(1, 2, 40, 64, dtype=torch.float16)
    m = 96
    res_w = 8
    proj = make_gaussian_projection(m, 64, seed=123)
    qk = quantize_turboquant_prod_keys(
        k, mse_bits=3, sketch_dim=m, residual_window=res_w, sign_seed=7, proj_seed=123, proj=proj
    )
    assert qk.mse.quant_tokens == 32
    assert qk.qjl.quant_tokens == 32
    assert qk.qjl.residual_tokens == 0
    assert qk.mse.residual_tokens == res_w

    est = estimate_turboquant_prod_inner_products(q, qk, proj=proj)

    # Independent reference evaluation of Stage 1 + Stage 2 on prefix and FP16 exact tail.
    k_mse_hat = dequantize_turboquant_mse(qk.mse).float()
    r = k[:, :, :32, :].float() - k_mse_hat[:, :, :32, :]
    r_norm_fp16 = torch.linalg.vector_norm(r, dim=-1).to(torch.float16).float().unsqueeze(-2)
    sr_sign = torch.where(r @ proj.T >= 0.0, 1.0, -1.0)
    sq = q @ proj.T
    expected_prefix = (q @ k_mse_hat[:, :, :32, :].transpose(-2, -1)) + (
        (SQRT_PI_OVER_2 / float(m)) * r_norm_fp16 * (sq @ sr_sign.transpose(-2, -1))
    )
    expected_tail = q @ k[:, :, 32:, :].float().transpose(-2, -1)
    expected = torch.cat((expected_prefix, expected_tail), dim=-1)
    assert torch.allclose(est, expected, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("sketch_dim", [64, 128, 256])
@pytest.mark.parametrize("residual_window", [0, 16])
def test_exact_packed_bytes_and_memory_breakdown_consistency(
    sketch_dim: int, residual_window: int
) -> None:
    torch.set_num_threads(1)
    bsz, n_heads, seq_len, head_dim = 2, 4, 64, 128
    k = torch.randn(bsz, n_heads, seq_len, head_dim, dtype=torch.float16)
    v = torch.randn(bsz, n_heads, seq_len, head_dim, dtype=torch.float16)

    # Standalone QJL-1b K + TQ-MSE 2b V.
    sk_k = qjl_encode(k, sketch_dim=sketch_dim, residual_window=residual_window)
    tq_v = quantize_turboquant_mse(v, bits=2, residual_window=residual_window)
    mb_qjl = qjl_kv_memory_breakdown(
        scheme="qjl_standalone",
        seq_len=seq_len,
        n_kv_heads=n_heads,
        head_dim=head_dim,
        v_bits=2,
        sketch_dim=sketch_dim,
        residual_window=residual_window,
    )
    assert sk_k.packed_bytes() + tq_v.packed_bytes() == bsz * mb_qjl.total_bytes_per_layer
    assert mb_qjl.static_proj_bytes_per_layer == sketch_dim * head_dim * 2

    # Two-stage TurboQuant-prod: TQ-MSE 2b + QJL-1b K (no double-counted tail) + TQ-MSE 3b V.
    prod_k = quantize_turboquant_prod_keys(
        k, mse_bits=2, sketch_dim=sketch_dim, residual_window=residual_window
    )
    tq_v3 = quantize_turboquant_mse(v, bits=3, residual_window=residual_window)
    mb_prod = qjl_kv_memory_breakdown(
        scheme="turboquant_prod",
        seq_len=seq_len,
        n_kv_heads=n_heads,
        head_dim=head_dim,
        k_bits=2,
        v_bits=3,
        sketch_dim=sketch_dim,
        residual_window=residual_window,
    )
    assert prod_k.packed_bytes() + tq_v3.packed_bytes() == bsz * mb_prod.total_bytes_per_layer
    assert mb_prod.static_proj_bytes_per_layer == sketch_dim * head_dim * 2

    # Exact parity with kv_lowbit.kv_memory_breakdown for shared baseline schemes.
    for base_scheme, bits, g in (("fp16", 16, 64), ("kivi", 2, 64), ("kivi", 4, 32), ("turboquant_mse", 3, 128)):
        mb_new = qjl_kv_memory_breakdown(
            scheme=base_scheme,  # type: ignore[arg-type]
            seq_len=seq_len,
            n_kv_heads=n_heads,
            head_dim=head_dim,
            k_bits=bits,
            v_bits=bits,
            group_size=g,
            residual_window=residual_window,
        )
        mb_ref = kv_memory_breakdown(
            scheme=base_scheme,  # type: ignore[arg-type]
            seq_len=seq_len,
            n_kv_heads=n_heads,
            head_dim=head_dim,
            bits=bits,
            group_size=g,
            residual_window=residual_window,
        )
        assert mb_new.total_bytes_per_layer == mb_ref.total_bytes_per_layer
        assert mb_new.static_proj_bytes_per_layer == 0


def test_qjl_standalone_unbiasedness_and_inverse_m_variance() -> None:
    torch.set_num_threads(1)
    torch.manual_seed(19)
    q = torch.randn(1, 1, 8, 64)
    k = torch.randn(1, 1, 8, 64)
    # Force positive inner-product alignment to avoid +/- cancellation.
    q = q + 2.0 * k
    exact = torch.matmul(q, k.transpose(-2, -1))

    variances = []
    for m in (64, 128, 256):
        trials = []
        for t in range(192):
            proj = make_gaussian_projection(m, 64, seed=500 + t)
            sk = qjl_encode(k, sketch_dim=m, residual_window=0, proj_seed=500 + t, proj=proj)
            trials.append(qjl_estimate_inner_products(q, sk, proj=proj))
        errs = torch.stack(trials, dim=0) - exact
        mean_bias = float(errs.mean().item())
        emp_var = float(errs.var(dim=0, unbiased=False).mean().item())
        theo_var = float(qjl_theoretical_variance(q, k, sketch_dim=m).mean().item())
        se = math.sqrt(emp_var / 192.0)
        assert abs(mean_bias) < 3.0 * se
        assert 0.80 < (emp_var / theo_var) < 1.20
        variances.append(emp_var)

    # Doubling m halves estimator variance.
    assert 1.6 < (variances[0] / variances[1]) < 2.5
    assert 1.6 < (variances[1] / variances[2]) < 2.5


def test_turboquant_prod_eliminates_mse_shrinkage_bias() -> None:
    torch.set_num_threads(1)
    stats = {
        s.label: s
        for s in measure_unbiasedness_experiment(
            num_trials=128, head_dim=128, sketch_dim=128, n_pairs=96, seed=77, mode="aligned"
        )
    }
    standalone = stats["QJL-1b standalone (m=128)"]
    assert abs(standalone.mean_bias) < 3.0 * standalone.mean_pair_se
    assert standalone.var_ratio is not None and 0.80 < standalone.var_ratio < 1.20

    for bits in (2, 3, 4):
        mse_st = stats[f"TQ-MSE {bits}b"]
        prod_st = stats[f"TQ-MSE {bits}b + QJL-1b (m=128)"]
        # Lloyd-Max MSE shrinks inner products strictly negative on positively aligned pairs.
        assert mse_st.mean_bias < -0.5
        # Adding QJL-1b residual eliminates the shrinkage bias and reduces RMSE on aligned pairs.
        assert abs(prod_st.mean_bias) < 3.0 * prod_st.mean_pair_se
        assert abs(prod_st.mean_bias) < abs(mse_st.mean_bias) * 0.10
        assert prod_st.rmse < mse_st.rmse
        assert prod_st.var_ratio is not None and 0.80 < prod_st.var_ratio < 1.20


def test_attention_eval_and_reproducibility() -> None:
    torch.set_num_threads(1)
    q, k, v = generate_synthetic_kv_workload(
        batch_size=1, n_kv_heads=4, seq_len=512, n_queries=16, head_dim=128, seed=42
    )
    m_fp16 = evaluate_attention_scheme(q, k, v, label="fp16", scheme="fp16")
    assert m_fp16.attn_cosine_sim == pytest.approx(1.0, abs=1e-5)
    assert m_fp16.max_logit_error == pytest.approx(0.0, abs=1e-5)
    assert m_fp16.bytes_per_token_layer == pytest.approx(2048.0)

    m_mse2 = evaluate_attention_scheme(q, k, v, label="mse2", scheme="turboquant_mse", k_bits=2, v_bits=2)
    m_prod2 = evaluate_attention_scheme(
        q, k, v, label="prod2", scheme="turboquant_prod", k_bits=2, v_bits=2, sketch_dim=128
    )
    m_prod2_repeat = evaluate_attention_scheme(
        q, k, v, label="prod2", scheme="turboquant_prod", k_bits=2, v_bits=2, sketch_dim=128
    )
    assert m_prod2 == m_prod2_repeat
    # QJL-1b residual slashes systematic shrinkage bias on top-1% largest attention logits.
    assert m_mse2.top_logit_bias < -0.5
    assert abs(m_prod2.top_logit_bias) < abs(m_mse2.top_logit_bias) * 0.25

    m_kivi4 = evaluate_attention_scheme(q, k, v, label="kivi4", scheme="kivi", k_bits=4, v_bits=4, group_size=64)
    m_kivi2 = evaluate_attention_scheme(q, k, v, label="kivi2", scheme="kivi", k_bits=2, v_bits=2, group_size=64)
    assert m_kivi4.logit_rmse < m_kivi2.logit_rmse
    assert m_kivi4.attn_cosine_sim > m_kivi2.attn_cosine_sim


def test_memory_amortization_and_serving_economics() -> None:
    torch.set_num_threads(1)
    # TQ-MSE 2b + QJL-1b K (3.250 bpe) + TQ-MSE 3b V (3.125 bpe) -> 3.1875 bpe (816 B/tok/L) at R=0.
    mb_r0 = qjl_kv_memory_breakdown(
        scheme="turboquant_prod", seq_len=4096, n_kv_heads=8, head_dim=128, n_layers=80,
        k_bits=2, v_bits=3, sketch_dim=128, residual_window=0,
    )
    assert mb_r0.bytes_per_token_layer == pytest.approx(816.0)
    assert mb_r0.effective_bpe == pytest.approx(3.1875)

    bpes = []
    for ctx in (4096, 32768, 131072):
        mb = qjl_kv_memory_breakdown(
            scheme="turboquant_prod", seq_len=ctx, n_kv_heads=8, head_dim=128, n_layers=80,
            k_bits=2, v_bits=3, sketch_dim=128, residual_window=128,
        )
        bpes.append(mb.effective_bpe)
    assert bpes[0] > bpes[1] > bpes[2] > 3.1875

    econ = {r["label"]: r for r in estimate_qjl_serving_economics(ctx_len=32768)}
    assert econ["FP16"]["max_batch"] < econ["KIVI-4 (g=64, R=128)"]["max_batch"]
    assert econ["KIVI-4 (g=64, R=128)"]["max_batch"] < econ["TQ-MSE 2b + QJL-1b / V=3b (R=0)"]["max_batch"]
    assert econ["TQ-MSE 2b + QJL-1b / V=3b (R=0)"]["max_batch"] < econ["KIVI-2 (g=64, R=128)"]["max_batch"]
    assert econ["TQ-MSE 2b + QJL-1b / V=3b (R=0)"]["usd_per_1m_tok"] < econ["FP16"]["usd_per_1m_tok"]


def test_input_validation() -> None:
    torch.set_num_threads(1)
    x = torch.randn(1, 2, 16, 64)
    with pytest.raises(ValueError, match="4D"):
        qjl_encode(torch.randn(16, 64))
    with pytest.raises(ValueError, match="sketch_dim"):
        qjl_encode(x, sketch_dim=0)
    with pytest.raises(ValueError, match="residual_window"):
        qjl_encode(x, residual_window=-1)
    with pytest.raises(ValueError, match="proj must have shape"):
        qjl_encode(x, proj=torch.randn(32, 32))
    with pytest.raises(ValueError, match="does not match"):
        qjl_encode(x, sketch_dim=16, proj=torch.randn(32, 64))
    with pytest.raises(ValueError, match="incompatible"):
        sk = qjl_encode(x, sketch_dim=32)
        qjl_estimate_inner_products(torch.randn(1, 3, 4, 64), sk)
    with pytest.raises(ValueError, match="bits"):
        quantize_turboquant_prod_keys(x, mse_bits=1)
    with pytest.raises(ValueError, match="num_trials"):
        measure_unbiasedness_experiment(num_trials=1)
    with pytest.raises(ValueError, match="Unsupported scheme"):
        qjl_kv_memory_breakdown("invalid", seq_len=64)  # type: ignore[arg-type]
