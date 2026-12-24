"""Tests for Gated DeltaNet parity and analytical hybrid-attention scaling."""

from __future__ import annotations

import math

import pytest
import torch

from inference_frontier.hybrid_attn import (
    CONTEXT_LENGTHS,
    SIMULATION_LABEL,
    build_default_architectures,
    bytes_per_sequence,
    chunk_gated_delta_rule,
    crossover_context_len,
    decode_mixer_flops_per_token,
    decode_mixer_hbm_bytes_per_token,
    max_concurrent_batch_size,
    recurrent_gated_delta_rule,
    run_benchmark,
    verify_gated_delta_parity,
    verify_prefill_then_decode_parity,
)


@pytest.fixture(autouse=True)
def _single_thread() -> None:
    torch.set_num_threads(1)


@pytest.mark.parametrize("seed", [0, 7, 42])
@pytest.mark.parametrize(
    ("seq_len", "chunk_size"),
    [
        (64, 64),   # single-chunk pure parallel WY form
        (128, 32),  # multi-chunk aligned
        (113, 32),  # unaligned tail requiring zero padding
        (37, 16),   # short multi-chunk unaligned
        (19, 1),    # degenerate chunk_size=1
    ],
)
def test_gdn_chunk_vs_recurrent_parity_fp32(
    seed: int, seq_len: int, chunk_size: int
) -> None:
    res = verify_gated_delta_parity(
        batch_size=2,
        seq_len=seq_len,
        n_heads=4,
        head_dim=32,
        chunk_size=chunk_size,
        dtype=torch.float32,
        seed=seed,
        with_initial_state=True,
    )
    assert res.max_abs_diff_out < 1e-5, f"out diff {res.max_abs_diff_out}"
    assert res.max_abs_diff_state < 1e-5, f"state diff {res.max_abs_diff_state}"
    assert res.cosine_sim_out > 0.999999


def test_gdn_chunk_vs_recurrent_parity_fp64() -> None:
    res = verify_gated_delta_parity(
        batch_size=2,
        seq_len=97,
        n_heads=4,
        head_dim=32,
        chunk_size=24,
        dtype=torch.float64,
        seed=123,
        with_initial_state=True,
    )
    assert res.max_abs_diff_out < 1e-12
    assert res.max_abs_diff_state < 1e-12


def test_gdn_zero_initial_state_and_empty_seq() -> None:
    res = verify_gated_delta_parity(
        batch_size=1,
        seq_len=80,
        n_heads=3,
        head_dim=24,
        chunk_size=32,
        dtype=torch.float32,
        seed=5,
        with_initial_state=False,
    )
    assert res.max_abs_diff_out < 1e-5
    assert res.max_abs_diff_state < 1e-5

    q = torch.randn(2, 0, 3, 16)
    k = torch.randn(2, 0, 3, 16)
    v = torch.randn(2, 0, 3, 12)
    g = torch.zeros(2, 0, 3)
    beta = torch.zeros(2, 0, 3)
    s0 = torch.randn(2, 3, 16, 12)
    o_rec, s_rec = recurrent_gated_delta_rule(
        q, k, v, g, beta, initial_state=s0, output_final_state=True
    )
    o_chk, s_chk = chunk_gated_delta_rule(
        q, k, v, g, beta, chunk_size=16, initial_state=s0, output_final_state=True
    )
    assert o_rec.shape == (2, 0, 3, 12)
    assert o_chk.shape == (2, 0, 3, 12)
    assert s_rec is not None and s_chk is not None
    assert torch.equal(s_rec, s0)
    assert torch.equal(s_chk, s0)


def test_gdn_causal_invariance() -> None:
    torch.manual_seed(21)
    bsz, seq_len, n_heads, d_k, d_v = 2, 70, 3, 16, 20
    q = torch.nn.functional.normalize(torch.randn(bsz, seq_len, n_heads, d_k), dim=-1)
    k = torch.nn.functional.normalize(torch.randn(bsz, seq_len, n_heads, d_k), dim=-1)
    v1 = torch.randn(bsz, seq_len, n_heads, d_v)
    g1 = torch.full((bsz, seq_len, n_heads), -0.05)
    beta1 = torch.full((bsz, seq_len, n_heads), 0.4)

    cutoff = 37
    v2 = v1.clone()
    g2 = g1.clone()
    beta2 = beta1.clone()
    v2[:, cutoff:] = torch.randn_like(v2[:, cutoff:])
    g2[:, cutoff:] = -0.3
    beta2[:, cutoff:] = 0.9

    o1, _ = chunk_gated_delta_rule(q, k, v1, g1, beta1, chunk_size=16)
    o2, _ = chunk_gated_delta_rule(q, k, v2, g2, beta2, chunk_size=16)
    assert torch.allclose(o1[:, :cutoff], o2[:, :cutoff], atol=1e-6)


def test_gdn_prefill_then_decode_handoff() -> None:
    res = verify_prefill_then_decode_parity(
        batch_size=2,
        seq_len=128,
        prefill_len=99,
        n_heads=4,
        head_dim=32,
        chunk_size=32,
        dtype=torch.float32,
        seed=7,
    )
    assert res.max_abs_diff_out < 1e-5
    assert res.max_abs_diff_state < 1e-5


def test_gdn_input_validation() -> None:
    q = torch.randn(2, 8, 3, 16)
    k = torch.randn(2, 8, 3, 16)
    v = torch.randn(2, 8, 3, 16)
    g = torch.zeros(2, 8, 3)
    beta = torch.zeros(2, 8, 3)

    with pytest.raises(ValueError, match="chunk_size"):
        chunk_gated_delta_rule(q, k, v, g, beta, chunk_size=0)
    with pytest.raises(ValueError, match="k shape"):
        recurrent_gated_delta_rule(q, torch.randn(2, 8, 3, 8), v, g, beta)
    with pytest.raises(ValueError, match="initial_state"):
        chunk_gated_delta_rule(
            q, k, v, g, beta, initial_state=torch.zeros(2, 3, 8, 16)
        )


def test_analytical_memory_slopes_and_caps() -> None:
    archs = build_default_architectures()

    gqa = archs["gqa8_full"]
    mla = archs["mla_full"]
    gdn = archs["gdn_pure"]
    mamba2 = archs["mamba2_pure"]
    titans = archs["titans_mac_swa4k"]
    h31_gqa = archs["hybrid_3_1_gdn_gqa"]
    h71_gqa = archs["hybrid_7_1_gdn_gqa"]
    h31_mla = archs["hybrid_3_1_gdn_mla"]
    h71_mla = archs["hybrid_7_1_gdn_mla"]

    # Pure recurrent architectures have constant memory from 4K to 1M.
    assert bytes_per_sequence(gdn, 4096) == bytes_per_sequence(gdn, 1048576)
    assert bytes_per_sequence(mamba2, 4096) == bytes_per_sequence(mamba2, 1048576)

    # Titans-style SWA-4K caps KV cache growth at the sliding window size.
    assert bytes_per_sequence(titans, 4096) == bytes_per_sequence(titans, 1048576)
    assert bytes_per_sequence(titans, 2048) < bytes_per_sequence(titans, 4096)

    # Hybrid slopes match exact 1/4 and 1/8 fractions of full attention.
    assert h31_gqa.slope_bytes_per_tok * 4 == gqa.slope_bytes_per_tok
    assert h71_gqa.slope_bytes_per_tok * 8 == gqa.slope_bytes_per_tok
    assert h31_mla.slope_bytes_per_tok * 4 == mla.slope_bytes_per_tok
    assert h71_mla.slope_bytes_per_tok * 8 == mla.slope_bytes_per_tok

    # Verify exact crossover equality for memory, decode HBM traffic, and FLOPs.
    for low_k, high_k in [
        ("gdn_pure", "gqa8_full"),
        ("hybrid_3_1_gdn_gqa", "mla_full"),
        ("hybrid_7_1_gdn_mla", "mla_full"),
    ]:
        low_a, high_a = archs[low_k], archs[high_k]
        l_mem = crossover_context_len(low_a, high_a, metric="memory")
        assert l_mem is not None and l_mem > 0
        # Check integer bracket around L*.
        lo, hi = math.floor(l_mem), math.ceil(l_mem)
        assert bytes_per_sequence(low_a, lo) >= bytes_per_sequence(high_a, lo)
        assert bytes_per_sequence(low_a, hi) <= bytes_per_sequence(high_a, hi)

        l_bw = crossover_context_len(low_a, high_a, metric="decode_bw")
        if l_bw is not None:
            hi_bw = math.ceil(l_bw)
            assert decode_mixer_hbm_bytes_per_token(low_a, hi_bw) <= decode_mixer_hbm_bytes_per_token(high_a, hi_bw)

        l_fl = crossover_context_len(low_a, high_a, metric="flops")
        if l_fl is not None:
            hi_fl = math.ceil(l_fl)
            assert decode_mixer_flops_per_token(low_a, hi_fl) <= decode_mixer_flops_per_token(high_a, hi_fl)

    # SWA-capped architecture returns None for unbounded crossover.
    assert crossover_context_len(titans, gqa, metric="memory") is None


def test_max_concurrent_batch_monotonicity() -> None:
    archs = build_default_architectures()
    for arch in archs.values():
        b80_prev = None
        for ctx in CONTEXT_LENGTHS:
            b80 = max_concurrent_batch_size(arch, ctx, 80.0)
            b141 = max_concurrent_batch_size(arch, ctx, 141.0)
            assert b141 >= b80 >= 0
            if b80_prev is not None:
                assert b80 <= b80_prev
            b80_prev = b80

    # At 1M context on 141 GB, pure GQA-8 fits 0 sequences while 7:1 GDN:MLA fits > 0.
    assert max_concurrent_batch_size(archs["gqa8_full"], 1048576, 141.0) == 0
    assert max_concurrent_batch_size(archs["hybrid_7_1_gdn_mla"], 1048576, 141.0) >= 10


def test_run_benchmark_output_contract() -> None:
    out = run_benchmark()
    assert SIMULATION_LABEL in out
    assert "Gated DeltaNet" in out
    assert "80 GB" in out and "141 GB" in out
    assert "1M" in out
    assert "|" in out
