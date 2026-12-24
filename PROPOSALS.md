# Engineering Proposals

Five concrete next steps for this repo. Each keeps the CPU-verifiable eager path as the numerical reference.

## 1. Triton Kernel for Packed 4-bit E2M1 Dequant + GEMV *(pending GPU)*

- **Where:** [`src/inference_frontier/nvfp4.py`](src/inference_frontier/nvfp4.py) (`NVFP4Tensor`, `dequantize_nvfp4`, `quantize_nvfp4`)
- **Status:** Still requires NVIDIA GPU hardware to compile and benchmark the Triton kernel (current CI/devbox environment is CPU-only).
- **Problem:** Current implementations validate codebook and scale math (`21.09 dB` NVFP4 vs. `15.70 dB` MXFP4 SQNR on heavy-tailed outliers), but store unpacked tensors and dequantize to FP32 before matmul. That does not test 2-element/byte nibble packing or memory-bandwidth behavior during decode.
- **Change:** Add `uint8` nibble pack/unpack helpers for `E2M1` codes, plus a fused Triton dequant+GEMV kernel handling `block_size=16`, per-block `E4M3` scales, and the per-tensor FP32 scale. Keep the PyTorch path for CPU tests and parity checks.
- **Done when:** Packed decode matches eager `dequantize_nvfp4` GEMV within `1e-2` relative L2, uses ~4.5 bits/element in device memory, and logs effective GB/s vs. FP16 on GPU.

## 2. Paged Block-Table Integration (`pd_scheduler` ↔ `mla_kv` ↔ `kv_eviction`) *(implemented)*

- **Where:** [`src/inference_frontier/paged_kv.py`](src/inference_frontier/paged_kv.py), [`tests/test_paged_kv.py`](tests/test_paged_kv.py), [`docs/research/paged_kv.md`](docs/research/paged_kv.md) (`RESULTS.md` §8)
- **Status:** Implemented. Integrates fixed-size paged block tables (16/64 tokens/page) with radix prefix sharing, high/low-watermark eviction (`lru`, `sink_recent`, `sink_h2o`), and MLA vs. GQA byte-accurate P/D transfer latency.
- **Headline (`RESULTS.md` §8, analytical simulation):** At ~2 GB pool/prefill worker (`block=16`), GQA hits 3,439 evictions (`55.1%` hit, `40.42 ms` TTFT p50) vs. MLA with 0 evictions (`84.4%` hit, `5.89 ms` TTFT p50). Under high-watermark pressure, `sink_h2o` cuts evictions (`250` vs. `320` LRU) and lifts prefix hit rate (`32.5%` vs. `17.7%`).

## 3. Real Prompt-Trace Replay Loader *(implemented)*

- **Where:** [`src/inference_frontier/traces.py`](src/inference_frontier/traces.py), [`tests/test_traces.py`](tests/test_traces.py), [`docs/research/traces.md`](docs/research/traces.md) (`RESULTS.md` §9)
- **Status:** Implemented. Provides JSONL/CSV trace loaders, bursty MMBP/Markov generators, and direct replay adapters (`replay_pd_serving`, `replay_moe_tiering`). Mooncake/Azure format importers are queued for Wave 2 (`trace_importers.py`).
- **Headline (`RESULTS.md` §9, analytical simulation):** On 16-tenant bursty MMBP arrivals (`IAT CV=1.49`), `disagg_kv_aware` cuts TTFT p50 `96.70 → 56.99 ms` and p99 `441.77 → 224.62 ms`; on bursty Markov MoE traces, `lfu` leads at `112.05 tok/s` vs. `103.26 tok/s` `lru`.

## 4. DFlash2 Online Drafter Alignment Simulator *(implemented)*

- **Where:** [`src/inference_frontier/dflash_online.py`](src/inference_frontier/dflash_online.py), [`tests/test_dflash_online.py`](tests/test_dflash_online.py), [`docs/research/dflash_online.md`](docs/research/dflash_online.md) (`RESULTS.md` §10)
- **Status:** Implemented. Models per-position decaying acceptance vectors `α[0..B-1]`, domain drift across 5 regimes (`code → prose → json → math → noisy_chat`), adaptive block sizing `B`, and refresh-triggered online alignment.
- **Headline (`RESULTS.md` §10, analytical simulation):** On the drifting stream (`B=1`, `refresh_cost=20` cycles), static `B=8` drops to `1.99×` vs. AR; adaptive `B` + refresh recovers **`2.94×`** (`τ=3.18`, `4.10%` refresh overhead).

## 5. FP8 KV-Cache vs. MLA Compression Benchmark *(implemented)*

- **Where:** [`src/inference_frontier/fp8_kv.py`](src/inference_frontier/fp8_kv.py), [`tests/test_fp8_kv.py`](tests/test_fp8_kv.py), [`docs/research/fp8_kv.md`](docs/research/fp8_kv.md) (`RESULTS.md` §7)
- **Status:** Implemented. Benchmarks `GQA-FP16`, `GQA-FP8` (`E4M3`/`E5M2`), `MLA-FP16`, and `MLA-FP8` across 8K–128K context with RNE casts, scaling-mode ablations, and `k_r` FP16 protection.
- **Headline (`RESULTS.md` §7, CPU tensor metrics + analytical bytes/transfer):** `MLA-FP8-E4M3` (`per_token_head`) achieves **`7.01×`** compression (`584.0` vs. `4096.0 B/tok/L`) with cosine sim `0.998305` at 128K (`0.999354` and `max |dLogit| 0.221` at 32K when keeping `k_r` in FP16).

---

## Wave 2 Queue (Composite Modules & Follow-Ups)

Detailed specifications live in [`docs/research/inference_innovations.md`](docs/research/inference_innovations.md).

### Composite Systems Modules (10)
1. `adaptive_spec_router.py` — Cost-aware adaptive speculative decoding switcher (`spec_compare`, `dflash_online`, `cost_model`, `dflash_spec`, `hw_sim`)
2. `paged_mla_pd.py` — Stacked MLA + FP8 + paged radix P/D transfer optimizer (`paged_kv`, `kv_transfer`, `kv_lowbit`, `mla_kv`, `cost_model`)
3. `dynamic_precision_moe.py` — Router-lookahead prefetch + Zipf-LFU + dynamic-precision MoE tiering (`moe_prefetch`, `moe_tiering`, `weight_quant`, `nvfp4`, `traces`)
4. `pd_autoscaler.py` — Trace-driven SLO-goodput autoscaler & dynamic P:D rebalancer (`slo_scheduler`, `pd_scheduler`, `traces`, `cost_model`, `kv_transfer`)
5. `cacheblend_slo.py` — CacheBlend HKVD + FP8 KV + queue-aware SLO admission (`kv_blend`, `slo_scheduler`, `kv_transfer`, `kv_lowbit`, `pd_scheduler`)
6. `pd_precision_asymmetry.py` — Disaggregated prefill/decode precision asymmetry & draft matching (`cost_model`, `hw_sim`, `nvfp4`, `weight_quant`, `dflash_spec`, `spec_compare`)
7. `entropy_kv_quant.py` — Entropy- & head-importance-guided dynamic KV bitwidth allocator (`kv_lowbit`, `kv_eviction`, `mla_kv`, `nvfp4`)
8. `sparse_kivi_kv.py` — Joint DSA/NSA sparse token budget + KIVI-2b compression with recall guardrails (`sparse_attn`, `kv_lowbit`, `kv_eviction`, `mla_kv`, `hw_sim`)
9. `hybrid_cache_budget.py` — Hybrid Gated DeltaNet/SSM + MLA + H2O per-layer cache budget allocator (`hybrid_attn`, `mla_kv`, `kv_eviction`, `kv_lowbit`, `edge_planner`)
10. `edge_cloud_cascade.py` — Edge-to-cloud cost-optimal cascade & split-SD router (`edge_planner`, `cost_model`, `spec_compare`, `dflash_spec`, `pd_scheduler`)

### Wave-1 Follow-Ups (8)
11. `trace_importers.py` — Mooncake & Azure LLM public trace format importers with schema normalization
12. `cost_model_tco.py` — Tensor-parallelism scaling, INT8 compute tier, and amortized self-hosted TCO extension
13. `wq_vs_nvfp4.py` — Head-to-head synthetic layer comparison of RTN/AWQ/GPTQ/HQQ vs. NVFP4/MXFP4/MixFP4
14. `hadamard_gptq.py` — Randomized Hadamard rotation preprocessing paired with GPTQ/RTN quantization
15. `qjl_kv.py` — QJL (Quantized Johnson-Lindenstrauss) 1-bit residual sign-sketch correction for low-bit KV
16. `mla_blend.py` — CacheBlend HKVD recompute geometry adapted for compressed MLA latent caches
17. `confident_moe_prefetch.py` — Entropy/confidence-gated MoE router-lookahead prefetch to curb wasted PCIe/NVMe BW
18. `decode_preemption.py` — Paged-KV decode-pool preemption, swap-out, and recompute policies under memory pressure

