"""Unit tests covering Engineering Proposals 1-5."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from inference_frontier import (
    PagedBlockTable,
    TierConfig,
    benchmark_kv_compression,
    dequantize_kv_fp8,
    dequantize_nvfp4,
    dequantize_packed_nvfp4_weight,
    expected_accepted_length_vector,
    generate_agent_workload,
    load_moe_trace,
    load_serving_trace,
    nvfp4_gemv,
    nvfp4_gemv_cpu,
    pack_e2m1_nibbles,
    pack_nvfp4_linear_weight,
    quantize_kv_fp8,
    quantize_nvfp4,
    simulate_dflash2_online_alignment,
    simulate_moe_tiering,
    simulate_paged_disagg_serving,
    simulate_serving,
    unpack_e2m1_nibbles,
)


def test_nibble_pack_unpack_roundtrip_even_and_odd():
    gen = torch.Generator().manual_seed(42)
    idx_even = torch.randint(0, 15, (8, 32), generator=gen, dtype=torch.uint8)
    packed = pack_e2m1_nibbles(idx_even)
    assert packed.shape == (8, 16)
    assert packed.dtype == torch.uint8
    assert torch.equal(unpack_e2m1_nibbles(packed), idx_even)

    idx_odd = torch.randint(0, 15, (5, 19), generator=gen, dtype=torch.uint8)
    packed_odd = pack_e2m1_nibbles(idx_odd)
    assert packed_odd.shape == (5, 10)
    assert torch.equal(unpack_e2m1_nibbles(packed_odd, orig_last_dim=19), idx_odd)


def test_packed_nvfp4_gemv_matches_eager_and_footprint():
    gen = torch.Generator().manual_seed(7)
    w = torch.randn((128, 256), generator=gen)
    x = torch.randn((256,), generator=gen)
    packed = pack_nvfp4_linear_weight(w, block_size=16)

    # ~4.5 bits/element (4.0 codes + 0.5 FP8 scale + negligible FP32 global)
    assert 4.49 <= packed.actual_bits_per_element <= 4.55

    w_eager = dequantize_nvfp4(quantize_nvfp4(w, block_size=16))
    w_unpacked = dequantize_packed_nvfp4_weight(packed)
    assert torch.allclose(w_unpacked, w_eager, atol=1e-6)

    y_packed = nvfp4_gemv(x, packed)
    y_cpu = nvfp4_gemv_cpu(x, packed)
    y_eager = F.linear(x, w_eager)
    rel_l2 = torch.linalg.vector_norm(y_packed - y_eager) / torch.linalg.vector_norm(y_eager)
    assert float(rel_l2.item()) < 1e-5
    assert torch.allclose(y_packed, y_cpu, atol=1e-6)


def test_paged_block_table_and_disagg_serving_gqa_vs_mla():
    tbl = PagedBlockTable(max_pages=16, page_size=16, bytes_per_token=256, high_watermark=0.75)
    for sid in range(10):
        tbl.allocate_sequence(sid, list(range(sid * 100, sid * 100 + 40)))
    assert tbl.used_pages <= tbl.max_pages
    assert tbl.total_evictions > 0
    assert tbl.high_watermark_evictions > 0
    assert 0.0 <= tbl.internal_fragmentation < 1.0

    reqs = generate_agent_workload(num_requests=24, num_sessions=4, seed=1)
    res_gqa = simulate_paged_disagg_serving(reqs, kv_format="gqa_fp16", page_size=64, hbm_budget_mb=64.0)
    res_mla8 = simulate_paged_disagg_serving(reqs, kv_format="mla_fp8", page_size=64, hbm_budget_mb=64.0)
    assert res_mla8.bytes_per_token < res_gqa.bytes_per_token
    assert res_mla8.mean_kv_transfer_ms < res_gqa.mean_kv_transfer_ms
    assert res_mla8.prefix_hit_rate > 0.0


def test_trace_replay_loaders_jsonl_and_csv(tmp_path: Path):
    serving_jsonl = tmp_path / "serving.jsonl"
    rows = [
        {"timestamp_ms": 1000.0, "session_id": "s1", "prefix_hash": "pA", "prompt_tokens": 512, "output_tokens": 32},
        {"timestamp_ms": 1020.0, "session_id": "s1", "prefix_hash": "pA", "prompt_tokens": 640, "output_tokens": 32},
        {"timestamp_ms": 1045.0, "session_id": "s2", "prefix_hash": "pB", "prompt_tokens": 512, "output_tokens": 48},
    ]
    serving_jsonl.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    reqs = load_serving_trace(serving_jsonl)
    assert len(reqs) == 3
    assert reqs[0].arrival_ms == pytest.approx(0.0)
    sim_res = simulate_serving(reqs, mode="disagg_kv_aware", num_prefill_workers=2, num_decode_workers=2)
    assert sim_res.num_requests == 3
    assert sim_res.prefix_hit_rate > 0.0

    moe_csv = tmp_path / "moe.csv"
    moe_csv.write_text(
        "token_idx,expert_ids\n0,0;1;2;3\n1,0;1;4;5\n2,0;2;3;6\n",
        encoding="utf-8",
    )
    moe_trace = load_moe_trace(moe_csv)
    assert moe_trace == [[0, 1, 2, 3], [0, 1, 4, 5], [0, 2, 3, 6]]
    tier_res = simulate_moe_tiering(moe_trace, TierConfig(num_experts=16, active_k=4, gpu_slots=4, ram_slots=8), policy="lfu")
    assert tier_res.num_tokens == 3
    assert tier_res.total_lookups == 12


def test_dflash2_online_alignment_outperforms_static_under_drift():
    tau_vec = expected_accepted_length_vector([0.8, 0.8, 0.8, 0.8])
    assert tau_vec == pytest.approx((1.0 - 0.8**5) / (1.0 - 0.8))

    profiles = [
        [0.82, 0.78, 0.74, 0.70, 0.66, 0.62, 0.58, 0.54],
        [0.45, 0.40, 0.35, 0.30, 0.25, 0.22, 0.18, 0.15],
        [0.42, 0.38, 0.34, 0.30, 0.26, 0.22, 0.18, 0.15],
    ]
    res = simulate_dflash2_online_alignment(profiles, steps_per_domain=100, seed=3)
    assert res.num_online_refreshes >= 1
    assert res.aligned_speedup > res.static_speedup
    assert res.alignment_gain_ratio > 1.0


def test_fp8_kv_quantization_and_compression_benchmark():
    gen = torch.Generator().manual_seed(11)
    x = torch.randn((2, 32, 64), generator=gen)
    for fmt in ("e4m3", "e5m2"):
        q, s = quantize_kv_fp8(x, fmt=fmt)
        rec = dequantize_kv_fp8(q, s)
        cos = float(F.cosine_similarity(rec.reshape(1, -1), x.reshape(1, -1)).item())
        assert cos > 0.99

    rows = benchmark_kv_compression(context_lengths=(8192, 32768, 131072), seed=0)
    by_name = {str(r["scheme"]): r for r in rows}
    assert set(by_name) == {"GQA-FP16", "GQA-FP8", "MLA-FP16", "MLA-FP8"}
    assert by_name["MLA-FP8"]["kv_mb_131072"] < by_name["MLA-FP16"]["kv_mb_131072"] < by_name["GQA-FP16"]["kv_mb_131072"]
    assert by_name["MLA-FP8"]["cosine_similarity"] > 0.995
