"""Unit tests for fused_ops (Residual+RMSNorm+Quant, SwiGLU, Online Softmax, MoE Dispatch)."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from inference_frontier import (
    FusedSwiGLUMLP,
    benchmark_fusion_suite,
    fused_moe_dispatch_combine,
    fused_online_softmax_attention,
    fused_rmsnorm_residual_quant,
    unfused_rmsnorm_residual_quant,
)


@pytest.mark.parametrize("quant", ["none", "fp8", "nvfp4"])
def test_fused_rmsnorm_residual_quant_matches_unfused(quant: str):
    gen = torch.Generator().manual_seed(17)
    x = torch.randn((4, 16, 64), generator=gen)
    res = torch.randn((4, 16, 64), generator=gen)
    w = torch.randn((64,), generator=gen)

    u_out, u_res = unfused_rmsnorm_residual_quant(x, res, w, quant=quant)
    f_out, f_res = fused_rmsnorm_residual_quant(x, res, w, quant=quant)

    assert torch.allclose(f_res, u_res, atol=1e-6)
    assert torch.allclose(f_out, u_out, atol=1e-6)


def test_fused_swiglu_matches_unfused_and_backprops():
    torch.manual_seed(5)
    mlp = FusedSwiGLUMLP(d_model=48, hidden_dim=96)
    x = torch.randn((3, 12, 48), requires_grad=True)

    y_unfused = mlp.forward_unfused(x)
    y_fused = mlp.forward_fused(x)
    assert torch.allclose(y_fused, y_unfused, atol=1e-5)

    y_fused.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


@pytest.mark.parametrize("causal", [True, False])
def test_fused_online_softmax_attention_matches_eager(causal: bool):
    gen = torch.Generator().manual_seed(23)
    q = torch.randn((2, 3, 53, 16), generator=gen)
    k = torch.randn((2, 3, 53, 16), generator=gen)
    v = torch.randn((2, 3, 53, 24), generator=gen)

    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(16)
    if causal:
        mask = torch.triu(torch.ones(53, 53, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask, float("-inf"))
    ref = torch.matmul(F.softmax(scores, dim=-1), v)

    tiled = fused_online_softmax_attention(q, k, v, block_q=16, block_kv=12, causal=causal)
    assert torch.allclose(tiled, ref, atol=1e-5)


def test_fused_moe_dispatch_combine_matches_naive_and_aux_loss():
    gen = torch.Generator().manual_seed(31)
    n_tok, d_in, d_out, n_exp, top_k = 32, 32, 40, 8, 2
    x = torch.randn((n_tok, d_in), generator=gen)
    logits = torch.randn((n_tok, n_exp), generator=gen)
    weights = torch.randn((n_exp, d_out, d_in), generator=gen) * 0.1

    y_fused, aux_loss = fused_moe_dispatch_combine(x, logits, weights, top_k=top_k)
    assert float(aux_loss.item()) > 0.0

    probs = F.softmax(logits.float(), dim=-1)
    tv, ti = torch.topk(probs, k=top_k, dim=-1)
    tw = tv / tv.sum(dim=-1, keepdim=True)
    y_ref = torch.zeros((n_tok, d_out))
    for t in range(n_tok):
        for s in range(top_k):
            e = int(ti[t, s].item())
            y_ref[t] += tw[t, s] * F.linear(x[t], weights[e])

    assert torch.allclose(y_fused, y_ref, atol=1e-5)


def test_benchmark_fusion_suite_reports_parity_and_hbm_savings():
    rows = benchmark_fusion_suite(seed=0)
    assert len(rows) == 4
    for r in rows:
        assert r.max_abs_diff < 1e-5
        assert r.hbm_traffic_reduction > 1.5
