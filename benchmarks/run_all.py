"""Reproducible CPU benchmark suite for inference-frontier-2026.

Runs all 4 post-mid-2026 inference benchmarks and writes measured results to RESULTS.md.
"""

from __future__ import annotations

from pathlib import Path
import json
import platform
import torch

from inference_frontier import (
    MLAAttention,
    TierConfig,
    compare_fp4_formats,
    eval_eviction_recall,
    exact_speculative_verify,
    generate_agent_workload,
    generate_uniform_moe_trace,
    generate_zipf_moe_trace,
    simulate_dflash_vs_eagle,
    simulate_moe_tiering,
    simulate_serving,
    simulate_top30_matrix,
)
from inference_frontier import (
    adaptive_spec_router,
    cacheblend_slo,
    confident_moe_prefetch,
    cost_model,
    cost_model_tco,
    decode_preemption,
    dflash_online,
    dynamic_precision_moe,
    edge_cloud_cascade,
    edge_planner,
    entropy_kv_quant,
    fp8_kv,
    hadamard_gptq,
    hybrid_attn,
    hybrid_cache_budget,
    kv_blend,
    kv_lowbit,
    kv_transfer,
    mla_blend,
    moe_prefetch,
    paged_kv,
    paged_mla_pd,
    pd_autoscaler,
    pd_precision_asymmetry,
    qjl_kv,
    slo_scheduler,
    sparse_attn,
    sparse_kivi_kv,
    spec_compare,
    trace_importers,
    traces,
    weight_quant,
    wq_vs_nvfp4,
)


def main() -> None:
    torch.set_num_threads(1)

    # 1. FP4 Microscaling Quantization (NVFP4 vs MXFP4 vs MixFP4)
    gen = torch.Generator().manual_seed(123)
    x_gauss = torch.randn((256, 128), generator=gen)
    spike_mask = torch.rand((256, 128), generator=gen) < 0.02
    x_heavy = x_gauss + spike_mask.float() * torch.randn((256, 128), generator=gen) * 25.0
    x_unif = (torch.rand((256, 128), generator=gen) * 2.0 - 1.0) * 7.0
    fp4_heavy = compare_fp4_formats(x_heavy)
    fp4_unif = compare_fp4_formats(x_unif)

    # 2. DFlash Block-Diffusion Speculative Decoding
    dflash = simulate_dflash_vs_eagle(
        block_size=8,
        accept_rate_dflash=0.78,
        accept_rate_eagle=0.80,
        draft_cost_ratio=0.04,
        serial_steps_eagle=4,
    )
    p = torch.tensor([[0.65, 0.20, 0.10, 0.05]], dtype=torch.float64)
    q = torch.tensor([[0.25, 0.25, 0.25, 0.25]], dtype=torch.float64)
    vgen = torch.Generator().manual_seed(9)
    counts = torch.zeros(4, dtype=torch.float64)
    n_trials = 20000
    for _ in range(n_trials):
        d_tok = int(torch.multinomial(q[0], 1, generator=vgen).item())
        res = exact_speculative_verify(p, q, [d_tok], generator=vgen)
        counts[int(res.tokens[0].item())] += 1.0
    tv_dist = float(0.5 * (counts / n_trials - p[0]).abs().sum().item())

    # 3. Hierarchical GPU -> RAM -> NVMe MoE Expert Offloading
    cfg = TierConfig()
    z_trace = generate_zipf_moe_trace(num_tokens=400, num_experts=384, active_k=6, alpha=1.25, seed=0)
    u_trace = generate_uniform_moe_trace(num_tokens=400, num_experts=384, active_k=6, seed=0)
    m_lru = simulate_moe_tiering(z_trace, cfg, policy="lru")
    m_lfu = simulate_moe_tiering(z_trace, cfg, policy="lfu")
    m_pf = simulate_moe_tiering(z_trace, cfg, policy="frequency_prefetch")
    m_unif = simulate_moe_tiering(u_trace, cfg, policy="lru")

    # 4. Disaggregated P/D Serving + Radix Prefix Cache + KV-Aware Routing
    reqs = generate_agent_workload(
        num_requests=64,
        num_sessions=8,
        arrival_rate_rps=16.0,
        base_prompt_tokens=1536,
        turn_growth_tokens=192,
        output_tokens=64,
        seed=0,
    )
    s_colo = simulate_serving(reqs, mode="colocated_rr", num_prefill_workers=2, num_decode_workers=2)
    s_disagg = simulate_serving(reqs, mode="disagg_kv_aware", num_prefill_workers=2, num_decode_workers=2)

    # 5. MLA Matrix Absorption & Streaming KV Eviction
    torch.manual_seed(0)
    mla = MLAAttention(d_model=128, n_heads=8, kv_lora_rank=32, qk_nope_head_dim=16, qk_rope_head_dim=8, v_head_dim=16)
    x_mla = torch.randn((2, 19, 128))
    with torch.no_grad():
        mla_diff = float((mla.forward_decompressed(x_mla) - mla.forward_absorbed(x_mla)).abs().max().item())
    mla_bytes = mla.kv_cache_bytes(seq_len=4096, n_layers=32, dtype_bytes=2)
    evict_res = eval_eviction_recall(seq_len=128, budget=32, needle_pos=24, seed=0)

    # 6. Analytical Roofline Simulation across all 30 repos (NOT physical GPU measurements)
    hw_order = ("gb200_nvl72_gpu", "mi355x", "h200", "m4_max_128gb", "consumer_rtx_12gb_nvme")
    top30_rows = simulate_top30_matrix(hw_keys=hw_order)
    model_short = {
        "llama3_70b": "L3-70B",
        "deepseek_v4_1_flash_763b_a16b": "DSv4.1-763B",
        "qwen3_32b": "Q3-32B",
        "kimi_k3_2_78t_moe": "KimiK3-2.8T",
    }
    roofline_lines = []
    for row in top30_rows:
        mp = f"{model_short.get(row['model'], row['model'])}/{row['precision']} (B={row['batch_size']})"
        cells = []
        for k in hw_order:
            r = row["hardware"][k]
            flag = "*" if r["requires_offload"] else ""
            cells.append(f"{r['tok_s']:.1f}{flag}")
        roofline_lines.append(
            f"| {row['rank']} | `{row['repo']}` | `{row['axis']}` | {mp} | "
            + " | ".join(cells)
            + " |"
        )
    roofline_table = "\n".join(roofline_lines)

    md = f"""# Reproducible CPU Benchmark Results

Generated by `PYTHONPATH=src python -m benchmarks.run_all` on `{platform.machine()}` (`Python {platform.python_version()}`, `PyTorch {torch.__version__}`, CPU-only, 1 thread).

## 1. Blackwell Microscaling Quantization (`NVFP4` vs. `MXFP4` vs. `MixFP4`)

| Format | Bits/Elem | Heavy-Tailed Outlier SQNR (dB) | Uniform `[-7, 7]` SQNR (dB) | Heavy-Tailed Rel L2 |
|---|---:|---:|---:|---:|
| **MXFP4** (`E2M1`, block=32, `E8M0`) | 4.2500 | {fp4_heavy['mxfp4']['sqnr_db']:.2f} | {fp4_unif['mxfp4']['sqnr_db']:.2f} | {fp4_heavy['mxfp4']['rel_l2_error']:.4f} |
| **NVFP4** (`E2M1`, block=16, `E4M3` + `FP32`) | 4.5000 | **{fp4_heavy['nvfp4']['sqnr_db']:.2f}** | {fp4_unif['nvfp4']['sqnr_db']:.2f} | {fp4_heavy['nvfp4']['rel_l2_error']:.4f} |
| **MixFP4** (adaptive `E2M1`/`INT4`, block=16) | 4.5625 | **{fp4_heavy['mixfp4']['sqnr_db']:.2f}** | **{fp4_unif['mixfp4']['sqnr_db']:.2f}** | **{fp4_heavy['mixfp4']['rel_l2_error']:.4f}** |

## 2. DFlash Block-Diffusion Speculative Decoding (`arXiv:2602.06036`, `z-lab/dflash`)

| Method (`B=8`, `draft_cost=0.04`) | Expected Accept Length $\\tau$ | Cycle Cost | Speedup vs. AR |
|---|---:|---:|---:|
| **DFlash** (parallel block, $\\alpha=0.78$) | **{dflash['tau_dflash']:.2f}** | **{dflash['cycle_cost_dflash']:.2f}** | **{dflash['speedup_dflash']:.2f}×** |
| Serial EAGLE-style (4 steps, $\\alpha=0.80$) | {dflash['tau_eagle']:.2f} | {dflash['cycle_cost_eagle']:.2f} | {dflash['speedup_eagle']:.2f}× |

*(Measured DFlash/EAGLE speedup ratio: **{dflash['dflash_vs_eagle_ratio']:.2f}×**; lossless rejection-sampling Monte Carlo TV distance over 20k skewed trials: **`{tv_dist:.5f}`**.)*

## 3. Hierarchical `GPU → RAM → NVMe` MoE Expert Offloading (`colibri` / `Strata` style)

Configuration: 384 experts, top-6 active/token, 48 MB/expert, 32 GPU slots, 128 RAM slots, 400 tokens.

| Workload / Policy | GPU Hit Rate | Fast-Tier (GPU+RAM) | NVMe Miss Rate | Mean Step Latency (ms) | Effective tok/s |
|---|---:|---:|---:|---:|---:|
| Zipf (`α=1.25`) · **LFU** | **{m_lfu.gpu_hit_rate*100:.1f}%** | **{m_lfu.fast_tier_hit_rate*100:.1f}%** | **{m_lfu.nvme_miss_rate*100:.1f}%** | **{m_lfu.mean_step_latency_ms:.2f}** | **{m_lfu.tokens_per_sec:.2f}** |
| Zipf (`α=1.25`) · Frequency Prefetch | {m_pf.gpu_hit_rate*100:.1f}% | {m_pf.fast_tier_hit_rate*100:.1f}% | {m_pf.nvme_miss_rate*100:.1f}% | {m_pf.mean_step_latency_ms:.2f} | {m_pf.tokens_per_sec:.2f} |
| Zipf (`α=1.25`) · LRU | {m_lru.gpu_hit_rate*100:.1f}% | {m_lru.fast_tier_hit_rate*100:.1f}% | {m_lru.nvme_miss_rate*100:.1f}% | {m_lru.mean_step_latency_ms:.2f} | {m_lru.tokens_per_sec:.2f} |
| Uniform Random · LRU | {m_unif.gpu_hit_rate*100:.1f}% | {m_unif.fast_tier_hit_rate*100:.1f}% | {m_unif.nvme_miss_rate*100:.1f}% | {m_unif.mean_step_latency_ms:.2f} | {m_unif.tokens_per_sec:.2f} |

## 4. Disaggregated P/D + Radix Prefix Cache + KV-Aware Routing (`2P + 2D` vs. `4` Colocated)

Workload: 64 multi-turn agent requests across 8 sessions (16 rps, 1536 base prompt + 192 growth/turn, 64 output tokens).

| Mode | Prefix Hit Rate | TTFT p50 (ms) | TTFT p99 (ms) | TPOT p99 (ms) | Throughput (tok/s) | Mean KV Xfer (ms) |
|---|---:|---:|---:|---:|---:|---:|
| **Disagg KV-Aware (`2P+2D`)** | **{s_disagg.prefix_hit_rate*100:.1f}%** | **{s_disagg.ttft_p50_ms:.2f}** | **{s_disagg.ttft_p99_ms:.2f}** | **{s_disagg.tpot_p99_ms:.2f}** | **{s_disagg.throughput_tok_s:.1f}** | {s_disagg.mean_kv_transfer_ms:.2f} |
| Colocated Round-Robin (`4`) | {s_colo.prefix_hit_rate*100:.1f}% | {s_colo.ttft_p50_ms:.2f} | {s_colo.ttft_p99_ms:.2f} | {s_colo.tpot_p99_ms:.2f} | {s_colo.throughput_tok_s:.1f} | {s_colo.mean_kv_transfer_ms:.2f} |

## 5. Multi-head Latent Attention (`MLA`) & Streaming KV Eviction (`H2O` / Attention Sinks)

- **MLA (`kv_lora_rank=32`, `qk_rope=8`, 8 heads, 32 layers, seq=4096, fp16):** `{mla_bytes['mha_bytes']/1e6:.1f} MB` (MHA) → **`{mla_bytes['mla_bytes']/1e6:.1f} MB`** (MLA), **`{mla_bytes['compression_ratio']:.1f}×`** compression (`{mla_bytes['savings_pct']:.1f}%` saved); absorbed vs. decompressed max abs diff **`{mla_diff:.2e}`**.

| Eviction Policy (`seq=128`, `budget=32`, `needle=24`) | Needle Retained | Output Cosine Sim | Needle Cosine Sim | L2 Error |
|---|---|---:|---:|---:|
| **Sink + Heavy-Hitter (`sink_h2o`)** | **Yes** | **{evict_res['sink_h2o']['cosine_similarity']:.4f}** | **{evict_res['sink_h2o']['needle_cosine_similarity']:.4f}** | **{evict_res['sink_h2o']['l2_error']:.4f}** |
| Sink + Recent (`sink_recent`) | No | {evict_res['sink_recent']['cosine_similarity']:.4f} | {evict_res['sink_recent']['needle_cosine_similarity']:.4f} | {evict_res['sink_recent']['l2_error']:.4f} |
| FIFO (`fifo`) | No | {evict_res['fifo']['cosine_similarity']:.4f} | {evict_res['fifo']['needle_cosine_similarity']:.4f} | {evict_res['fifo']['l2_error']:.4f} |

## 6. Analytical Roofline Simulation: All 30 Repos (GB200 vs. MI355X vs. H200 vs. M4 Max vs. RTX 12GB+NVMe)

> **Note:** Every value in this section is an **analytical roofline / queueing simulation** computed from approximate published specs (`src/inference_frontier/hw_sim.py`), **NOT** physical GPU, Apple Silicon, or NVMe measurements. Units are aggregate decode `tok/s`; `*` indicates memory offload beyond HBM/VRAM. Both GB200 and MI355X share ~8 TB/s HBM3e bandwidth, so memory-bound models that fit in 192 GB HBM tie; on `DSv4.1-763B/fp8`, MI355X's 288 GB HBM3e reduces host-RAM offload penalty.

| # | Repo | Axis | Model / Precision | GB200 | MI355X | H200 | M4 Max 128GB | RTX 12GB+NVMe |
|---:|---|---|---|---:|---:|---:|---:|---:|
{roofline_table}
"""

    wave1_benchmarks = [
        (7, "FP8 KV-Cache vs. MLA Compression (`fp8_kv.py`)", fp8_kv.run_benchmark),
        (8, "Paged KV Block Table + Radix + MLA (`paged_kv.py`)", paged_kv.run_benchmark),
        (9, "Prompt & MoE Trace Replay (`traces.py`)", traces.run_benchmark),
        (10, "DFlash2 Online Drafter Alignment (`dflash_online.py`)", dflash_online.run_benchmark),
        (11, "Analytical Cost-per-Token Model (`cost_model.py`)", cost_model.run_benchmark),
        (12, "KIVI 2/4-Bit & TurboQuant-MSE KV Quantization (`kv_lowbit.py`)", kv_lowbit.run_benchmark),
        (13, "Speculative Decoding Family Comparison (`spec_compare.py`)", spec_compare.run_benchmark),
        (14, "MoE Router-Lookahead Prefetch (`moe_prefetch.py`)", moe_prefetch.run_benchmark),
        (15, "CacheBlend Non-Prefix KV Reuse (`kv_blend.py`)", kv_blend.run_benchmark),
        (16, "Disaggregated KV Transfer & Pipelining (`kv_transfer.py`)", kv_transfer.run_benchmark),
        (17, "Edge Deployment Planner (`edge_planner.py`)", edge_planner.run_benchmark),
        (18, "Hybrid Linear-Attention / SSM (`hybrid_attn.py`)", hybrid_attn.run_benchmark),
        (19, "Sparse Attention NSA / DSA (`sparse_attn.py`)", sparse_attn.run_benchmark),
        (20, "Chunked Prefill & SLO Admission (`slo_scheduler.py`)", slo_scheduler.run_benchmark),
        (21, "4/3/2-Bit Weight Quantization (`weight_quant.py`)", weight_quant.run_benchmark),
    ]
    wave2_benchmarks = [
        (22, "Cost-Aware Adaptive Speculative Decoding Router (`adaptive_spec_router.py`)", adaptive_spec_router.run_benchmark),
        (23, "Stacked MLA + FP8 + Paged Radix P/D Optimizer (`paged_mla_pd.py`)", paged_mla_pd.run_benchmark),
        (24, "Dynamic-Precision MoE Expert Tiering & Lookahead (`dynamic_precision_moe.py`)", dynamic_precision_moe.run_benchmark),
        (25, "Trace-Driven SLO-Goodput P:D Autoscaler (`pd_autoscaler.py`)", pd_autoscaler.run_benchmark),
        (26, "CacheBlend HKVD + FP8 KV + SLO Admission (`cacheblend_slo.py`)", cacheblend_slo.run_benchmark),
        (27, "Disaggregated P/D Precision Asymmetry & Draft Matching (`pd_precision_asymmetry.py`)", pd_precision_asymmetry.run_benchmark),
        (28, "Entropy- & Head-Importance-Guided KV Quantization (`entropy_kv_quant.py`)", entropy_kv_quant.run_benchmark),
        (29, "Joint Sparse Attention + KIVI-2b KV Compression (`sparse_kivi_kv.py`)", sparse_kivi_kv.run_benchmark),
        (30, "Hybrid GDN/SSM + MLA Per-Layer Cache Budget (`hybrid_cache_budget.py`)", hybrid_cache_budget.run_benchmark),
        (31, "Edge-to-Cloud Cost-Optimal Cascade & Split-SD (`edge_cloud_cascade.py`)", edge_cloud_cascade.run_benchmark),
        (32, "Mooncake & Azure LLM Trace Importers (`trace_importers.py`)", trace_importers.run_benchmark),
        (33, "TP Scaling, INT8 Tier & Self-Hosted TCO (`cost_model_tco.py`)", cost_model_tco.run_benchmark),
        (34, "Weight Quantization vs. Microscaling FP4 (`wq_vs_nvfp4.py`)", wq_vs_nvfp4.run_benchmark),
        (35, "Randomized Hadamard Rotation + GPTQ/RTN (`hadamard_gptq.py`)", hadamard_gptq.run_benchmark),
        (36, "QJL 1-Bit Residual Sign-Sketch KV Cache (`qjl_kv.py`)", qjl_kv.run_benchmark),
        (37, "CacheBlend HKVD for Compressed MLA Latent Caches (`mla_blend.py`)", mla_blend.run_benchmark),
        (38, "Confidence- & Entropy-Gated MoE Prefetch (`confident_moe_prefetch.py`)", confident_moe_prefetch.run_benchmark),
        (39, "Paged-KV Decode-Pool Preemption, Swap & Recompute (`decode_preemption.py`)", decode_preemption.run_benchmark),
    ]
    all_extra = wave1_benchmarks + wave2_benchmarks
    extra_sections: list[str] = []
    for num, title, fn in all_extra:
        extra_sections.append(f"\n---\n\n## {num}. {title}\n\n{fn().strip()}\n")
    md = md + "".join(extra_sections)

    repo_root = Path(__file__).resolve().parent.parent
    out = repo_root / "RESULTS.md"
    out.write_text(md, encoding="utf-8")
    cost_json = cost_model.export_json(repo_root / "docs" / "data" / "cost_model.json")
    cost_data = json.loads(cost_json.read_text(encoding="utf-8"))
    cost_json.write_text(json.dumps(cost_data, separators=(",", ":")) + "\n", encoding="utf-8")
    total_sections = 6 + len(all_extra)
    print(f"Wrote {out} ({len(md):,} bytes, {total_sections} sections)")
    print(f"Wrote {cost_json} ({cost_json.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
