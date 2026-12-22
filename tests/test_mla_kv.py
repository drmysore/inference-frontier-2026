"""Tests for MLA matrix absorption and attention-sink + H2O KV cache eviction."""

import pytest
import torch

from inference_frontier.kv_eviction import eval_eviction_recall, evict_kv_cache
from inference_frontier.mla_kv import MLAAttention, apply_rope


@pytest.mark.parametrize("seed", [0, 7, 42])
def test_mla_decompressed_vs_absorbed_equivalence(seed: int) -> None:
    torch.manual_seed(seed)
    mla = MLAAttention(
        d_model=128,
        n_heads=8,
        kv_lora_rank=32,
        qk_nope_head_dim=16,
        qk_rope_head_dim=8,
        v_head_dim=16,
    )
    x = torch.randn(2, 19, 128)

    out_decomp = mla.forward_decompressed(x)
    out_absorb, (c_kv, k_r) = mla.forward_absorbed(x, return_cache=True)

    assert out_decomp.shape == x.shape
    assert out_absorb.shape == x.shape
    assert c_kv.shape == (2, 19, 32)
    assert k_r.shape == (2, 19, 8)
    assert torch.allclose(out_decomp, out_absorb, atol=1e-5)


def test_mla_causal_masking() -> None:
    torch.manual_seed(123)
    mla = MLAAttention()
    x1 = torch.randn(2, 16, 128)
    x2 = x1.clone()
    x2[:, 10:, :] = torch.randn_like(x2[:, 10:, :])

    out1_d = mla.forward_decompressed(x1)
    out2_d = mla.forward_decompressed(x2)
    assert torch.allclose(out1_d[:, :10, :], out2_d[:, :10, :], atol=1e-6)

    out1_a = mla.forward_absorbed(x1)
    out2_a = mla.forward_absorbed(x2)
    assert torch.allclose(out1_a[:, :10, :], out2_a[:, :10, :], atol=1e-6)
    assert torch.allclose(out1_d, out1_a, atol=1e-5)


def test_mla_kv_cache_compression_ratio() -> None:
    mla = MLAAttention()
    stats = mla.kv_cache_bytes(seq_len=4096, n_layers=32, dtype_bytes=2)

    assert stats["mha_elems_per_token"] == 8 * ((16 + 8) + 16)
    assert stats["mla_elems_per_token"] == 32 + 8
    assert stats["mha_bytes"] == 4096 * 32 * 320 * 2
    assert stats["mla_bytes"] == 4096 * 32 * 40 * 2
    assert stats["compression_ratio"] == pytest.approx(8.0)
    assert stats["compression_ratio"] >= 5.0


def test_apply_rope_preserves_norm_and_validates_even_dim() -> None:
    x = torch.randn(2, 8, 12, 8)
    rx = apply_rope(x)
    assert torch.allclose(rx.norm(dim=-1), x.norm(dim=-1), atol=1e-5)

    with pytest.raises(ValueError, match="even"):
        apply_rope(torch.randn(2, 4, 7))


@pytest.mark.parametrize("policy", ["fifo", "sink_recent", "sink_h2o"])
@pytest.mark.parametrize("budget", [0, 4, 16, 32, 64, 100])
def test_evict_kv_cache_budget_and_invariants(policy: str, budget: int) -> None:
    seq_len = 64
    k = torch.randn(seq_len, 16)
    v = torch.randn(seq_len, 16)
    scores = torch.linspace(0.1, 6.4, seq_len)

    k_kept, v_kept, idx = evict_kv_cache(
        k, v, scores, budget=budget, num_sinks=4, recent_window=16, policy=policy
    )

    assert idx.numel() <= budget
    assert idx.numel() == min(seq_len, budget)
    assert k_kept.shape == (idx.numel(), 16)
    assert v_kept.shape == (idx.numel(), 16)
    assert torch.equal(idx, idx.sort().values)
    assert idx.unique().numel() == idx.numel()
    assert torch.equal(k_kept, k[idx])
    assert torch.equal(v_kept, v[idx])

    if policy == "fifo" and 0 < budget <= seq_len:
        assert torch.equal(idx, torch.arange(seq_len - budget, seq_len))
    if policy in ("sink_recent", "sink_h2o") and budget >= 4:
        assert torch.equal(idx[:4], torch.arange(4))


def test_evict_kv_cache_multidim_and_score_shapes() -> None:
    k = torch.randn(2, 4, 32, 8)
    v = torch.randn(2, 4, 32, 8)
    attn_probs = torch.rand(2, 4, 32, 32)
    # Give token 10 dominant cumulative attention mass.
    attn_probs[:, :, :, 10] += 10.0

    k_kept, v_kept, idx = evict_kv_cache(
        k, v, attn_probs, budget=16, num_sinks=2, recent_window=8, policy="sink_h2o"
    )
    assert k_kept.shape == (2, 4, 16, 8)
    assert v_kept.shape == (2, 4, 16, 8)
    assert idx.numel() == 16
    assert 0 in idx.tolist() and 1 in idx.tolist()
    assert 10 in idx.tolist()


def test_evict_kv_cache_validation() -> None:
    k = torch.randn(16, 8)
    v = torch.randn(16, 8)
    s = torch.ones(16)
    with pytest.raises(ValueError, match="Unsupported"):
        evict_kv_cache(k, v, s, budget=8, policy="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=">= 0"):
        evict_kv_cache(k, v, s, budget=-1)
    with pytest.raises(ValueError, match="seq_len"):
        evict_kv_cache(k, v, torch.ones(12), budget=8)


def test_eval_eviction_recall_sink_h2o_preserves_needle() -> None:
    res = eval_eviction_recall(seq_len=128, budget=32, needle_pos=24, seed=0)
    res_repeat = eval_eviction_recall(seq_len=128, budget=32, needle_pos=24, seed=0)
    assert res == res_repeat

    assert res["fifo"]["kept_len"] == 32
    assert res["sink_recent"]["kept_len"] == 32
    assert res["sink_h2o"]["kept_len"] == 32
    assert res["sink_recent"]["sinks_retained"] == 4
    assert res["sink_h2o"]["sinks_retained"] == 4

    assert not res["fifo"]["needle_retained"]
    assert not res["sink_recent"]["needle_retained"]
    assert res["sink_h2o"]["needle_retained"]

    assert res["sink_h2o"]["cosine_similarity"] > 0.99
    assert res["sink_h2o"]["cosine_similarity"] > res["fifo"]["cosine_similarity"] + 0.5
    assert res["sink_h2o"]["cosine_similarity"] > res["sink_recent"]["cosine_similarity"] + 0.5
    assert res["sink_h2o"]["l2_error"] < res["fifo"]["l2_error"]
    assert res["sink_h2o"]["l2_error"] < res["sink_recent"]["l2_error"]
