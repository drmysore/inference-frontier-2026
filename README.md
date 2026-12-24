# Inference Frontier 2026

[![CI](https://github.com/drmysore/inference-frontier-2026/actions/workflows/ci.yml/badge.svg)](https://github.com/drmysore/inference-frontier-2026/actions/workflows/ci.yml)

CPU-verifiable PyTorch reference implementations, **536 passing CPU unit tests**, reproducible benchmark output (`39` sections in `RESULTS.md`), and a live-verified **Top 30 repository dossier** covering late-2026 LLM inference techniques.

Dependencies: `torch>=2.2`, `numpy>=1.26`.

> **Scope note:** All runs in this repo are CPU-only (`PyTorch 2.16.0+cpu`, 1 thread). Roofline, queueing, cost, and hardware-transfer tables are **analytical simulations, not hardware measurements**.

## Implemented Modules

| Module | Technique & References | Measured / Analytical Result (`RESULTS.md`) |
|---|---|---|
| [`nvfp4.py`](src/inference_frontier/nvfp4.py) | **NVFP4** vs. **MXFP4** vs. **MixFP4** (`arXiv:2509.25149`, `2605.31035`) | Exact `E2M1`/`E4M3`/`E8M0` block-16/32 quantization; NVFP4 beats MXFP4 by `+5.39 dB` SQNR on heavy-tailed outliers (`21.09` vs. `15.70 dB`); `MixFP4` adds `+3.72 dB` on uniform (`23.62` vs. `19.90 dB`) |
| [`dflash_spec.py`](src/inference_frontier/dflash_spec.py) | **DFlash** block-diffusion speculative decoding (`arXiv:2602.06036`, `z-lab/dflash`) | Single-pass parallel drafter with target KV injection, early-position loss weighting, lossless rejection sampling (`TV = 0.00525`), `1.35×` faster than serial EAGLE (`3.90×` vs. `2.90×` over AR) |
| [`moe_tiering.py`](src/inference_frontier/moe_tiering.py) | **3-tier `GPU → RAM → NVMe` MoE offloading** (`colibri`, `Strata`, `kimi-k3-in-c`) | Disjoint 3-tier cache + EWMA prefetch simulator (`384` experts, top-6, 48 MB/expert); Zipf (`α=1.25`) LFU hits `139.72 tok/s` vs. `38.13 tok/s` uniform LRU (`3.66×`) |
| [`pd_scheduler.py`](src/inference_frontier/pd_scheduler.py) | **Disaggregated P/D + Radix prefix cache + KV-aware routing** (`Dynamo`, `llm-d`, `Infire`, `Mooncake`) | Prefix hit rate `47.6% → 84.4%`, TTFT p50 `5.4×` faster (`57.03 → 10.45 ms`), TTFT p99 `3.6×` faster (`212.67 → 59.06 ms`), TPOT p99 `-33%` (`31.60 → 21.19 ms`) |
| [`mla_kv.py`](src/inference_frontier/mla_kv.py) | **Multi-head Latent Attention (MLA)** compressed KV cache (`FlashMLA` style) | `8.0×` KV compression (`87.5%` saved); absorbed vs. decompressed max diff `1.64e-07` |
| [`kv_eviction.py`](src/inference_frontier/kv_eviction.py) | **KV-cache eviction** (`fifo`, `sink_recent`, `sink_h2o`) | `sink_h2o` retains distant needle (`0.9996` output cosine sim) vs. `0.1759` (`fifo`) and `0.0746` (`sink_recent`) |
| [`hw_sim.py`](src/inference_frontier/hw_sim.py) | **Analytical roofline simulator** (GB200, MI355X, H200, M4 Max, RTX 12GB+NVMe) | All 30 repos simulated with explicit HBM-offload & fallback modeling *(analytical simulation, not hardware measurement)* |
| [`fp8_kv.py`](src/inference_frontier/fp8_kv.py) | **FP8 KV-cache vs. MLA** (8K–128K, RNE `E4M3`/`E5M2`, `k_r` FP16) | `MLA-FP8-E4M3` hits `7.01×` compression (`584.0` vs `4096.0 B/tok/L`, cos sim `0.998305` at 128K); FP16 `k_r` trims 32K max \|dLogit\| `0.310 → 0.221` *(bytes/transfer analytical)* |
| [`paged_kv.py`](src/inference_frontier/paged_kv.py) | **Paged KV block table + Radix + MLA + eviction** (16/64 tok/page) | 2 GB/P pool (`block=16`): MLA has `0` evictions (`84.4%` hit, `5.89 ms` TTFT p50) vs GQA `3439` evictions (`55.1%`, `40.42 ms`); HWM `sink_h2o`: `32.5%` hit vs `17.7%` LRU *(analytical)* |
| [`traces.py`](src/inference_frontier/traces.py) | **JSONL/CSV trace loader & bursty MMBP/Markov replay** | 16-tenant MMBP (`IAT CV=1.49`): `disagg_kv_aware` cuts TTFT p50 `96.70 → 56.99 ms`, p99 `441.77 → 224.62 ms`; bursty Markov MoE: `lfu` `112.05` vs `lru` `103.26 tok/s` *(analytical)* |
| [`dflash_online.py`](src/inference_frontier/dflash_online.py) | **DFlash2 online drafter alignment** (5-regime drifting stream) | Drifting stream (`B=1`, `refresh_cost=20`): adaptive `B` + refresh recovers `2.94×` vs static `1.99×` (`τ=3.18`, `4.10%` refresh overhead) *(analytical)* |
| [`cost_model.py`](src/inference_frontier/cost_model.py) | **Cost-per-token & J/tok model** (10 accelerators, cited $/hr & TDP) | Qwen3-32B FP4 `B=32`: MI355X `$0.2536/1M`, GB200 `$0.2884/1M`, H200 `$0.4131/1M` blend 3:1; exports `docs/data/cost_model.json` *(analytical)* |
| [`kv_lowbit.py`](src/inference_frontier/kv_lowbit.py) | **KIVI 2/4-bit & TurboQuant-MSE KV quantization** (`seq=2048`) | KIVI-4 (`g=64, R=0`): `3.56×` vs FP16 (`0.99295` cos sim, `18.31 dB` attn SQNR); TurboQuant-MSE 2-bit: `7.53×` (`$1.15/1M` out on H200 32K, *analytical*) |
| [`spec_compare.py`](src/inference_frontier/spec_compare.py) | **Speculative decoding families** (`ngram`, `medusa`, `eagle3`, `dflash`) | H200 FP8 L3-70B `general`: `dflash` `3.47×` at `B=1` (`B*=37`), `eagle3` `3.36×` (`B*=13`), `medusa` `2.19×` (`B*=15`), `ngram` `1.13×` (`B*=204`) *(analytical)* |
| [`moe_prefetch.py`](src/inference_frontier/moe_prefetch.py) | **MoE router-lookahead prefetch** (`d=1..2`, `p_hit=0.50..1.00`) | Eager `p_hit=0.50` stalls to `3.93 tok/s` (`554.40 GB` wasted BW); `bus_idle_only` recovers `8.77 tok/s` (`58.99 GB` wasted); oracle `d=2` hits `11.23 tok/s` (`1.24×` vs LRU) *(analytical)* |
| [`kv_blend.py`](src/inference_frontier/kv_blend.py) | **CacheBlend HKVD non-prefix KV reuse** (CPU attn + TTFT model) | 4-layer CPU RAG (`recomp=15%`): HKVD `0.99988` query cos sim (`0.01462` rel L2) vs naive re-RoPE `0.99972`; H200 24K `NVMe` piped TTFT `5.48×` faster *(TTFT analytical)* |
| [`kv_transfer.py`](src/inference_frontier/kv_transfer.py) | **Disaggregated KV transfer & layer pipelining** (6 fabrics) | L3-70B FP16 128K `rocev2_100g`: blocking `4,271.76 ms` (`12.32%` TTFT) vs pipelined `53.40 ms` (`0.18%`, `98.8%` hidden); MLA-FP8 16K cuts `ib_400g` `48.37 → 6.74 ms` *(analytical)* |
| [`edge_planner.py`](src/inference_frontier/edge_planner.py) | **Edge deployment planner** (M4 Max, RTX 12GB/A6000, Phone NPU) | `Q4/NVFP4` 32K: M4 Max runs L3-70B at `10.3 tok/s` (FIT), Gemma-4 26B-A4B at `192 tok/s` (FIT); Phone NPU runs L3.1-8B at `9.62 tok/s` (FIT) *(analytical)* |
| [`hybrid_attn.py`](src/inference_frontier/hybrid_attn.py) | **Hybrid linear-attention / SSM** (Gated DeltaNet parity + scaling) | CPU chunked GDN parity: `5.96e-08` max \|Δout\| (`fp32`), `8.33e-17` (`fp64`); 7:1 GDN:MLA cuts 128K cache `34.36 → 1.33 GB` (`78` vs `3` batch on 141 GB) *(scaling analytical)* |
| [`sparse_attn.py`](src/inference_frontier/sparse_attn.py) | **Sparse attention NSA / DSA** (CPU recall + HBM BW bound) | Single-needle 2K (`B=32`): DSA-indexer `0.9990` cos sim (`1.00` hit) vs Sliding+Sink `0.1314` (`0.00`); DSv3.2 128K NSA cuts KV read `13.47×` *(BW analytical)* |
| [`slo_scheduler.py`](src/inference_frontier/slo_scheduler.py) | **Chunked prefill & SLO admission control** (Sarathi + shedding) | Overload (`15.93 req/s`, Q3-32B H200): SLO Admit + Chunked `B=512` delivers `13.69` goodput req/s (`93.3%`, `0.203 GPU-hr/10k`) vs FCFS `0.11` (`0.8%`, `26.221 GPU-hr/10k`) *(analytical)* |
| [`weight_quant.py`](src/inference_frontier/weight_quant.py) | **4/3/2-bit weight quantization** (`RTN`, `AWQ`, `GPTQ`, `HQQ`) | Synthetic `(512,512)` W4 `g=64`: `GPTQ` `24.61 dB` output SQNR vs `HQQ` `18.77 dB`, `AWQ` `18.67 dB`, `RTN` `18.19 dB`; isotropic underdetermined: `GPTQ` drops to `13.25 dB` *(CPU synthetic)* |
| [`adaptive_spec_router.py`](src/inference_frontier/adaptive_spec_router.py) | **Cost-aware adaptive specdec router** (Wave 2, §22) | Mixed diurnal+drift: `$0.2505` vs best static `$0.3491` (`1.030x` oracle) *(analytical)* |
| [`paged_mla_pd.py`](src/inference_frontier/paged_mla_pd.py) | **Stacked MLA + FP8 + paged radix P/D** (Wave 2, §23) | `MLA-FP8`: `15.75x` compression; TTFT p99 `32.09` vs `40.98 ms` (`GQA-FP16`) *(analytical)* |
| [`dynamic_precision_moe.py`](src/inference_frontier/dynamic_precision_moe.py) | **Dynamic-precision MoE tiering + lookahead** (Wave 2, §24) | `wide_la_gated` `2.58x` tok/s, SQNR FAIL (`11.75 dB`, `hqq_w2_g64` `7.46 dB`); `uniform_nvfp4_lfu` hits `2.09x` & `20.74 dB` *(analytical + CPU synthetic)* |
| [`pd_autoscaler.py`](src/inference_frontier/pd_autoscaler.py) | **Trace-driven SLO-goodput P:D autoscaler** (Wave 2, §25) | Elastic MPC `[2,8]`: `+86.3%` (`516.6` vs `277.2` good req/$ best static); MPC `5s` cold vs naive `FAIL` *(analytical)* |
| [`cacheblend_slo.py`](src/inference_frontier/cacheblend_slo.py) | **CacheBlend HKVD + FP8 KV + SLO admission** (Wave 2, §26) | `MLA-FP8 (8x)` `adaptive_rq_shed`: goodput `82.0%`, TTFT p99 `542.5 ms` *(analytical)* |
| [`pd_precision_asymmetry.py`](src/inference_frontier/pd_precision_asymmetry.py) | **P/D precision asymmetry & draft matching** (Wave 2, §27) | Pareto (`tpot_ms`): `mi355x:mxfp4-P` `7.64 ms`, `$0.4606` *(analytical)* |
| [`entropy_kv_quant.py`](src/inference_frontier/entropy_kv_quant.py) | **Entropy-guided dynamic KV bitwidth** (Wave 2, §28) | `4.03x` at `3.969` bpe, needle cos `0.99944` (`2 fp8, 6 kivi2`) *(CPU synthetic)* |
| [`sparse_kivi_kv.py`](src/inference_frontier/sparse_kivi_kv.py) | **Joint DSA/NSA sparse + KIVI-2b KV** (Wave 2, §29) | Adaptive guardrail lifts `dense_32fact` recall `0.04 → 0.41` *(CPU synthetic + BW analytical)* |
| [`hybrid_cache_budget.py`](src/inference_frontier/hybrid_cache_budget.py) | **Hybrid GDN/SSM + MLA cache budget** (Wave 2, §30) | `water_filling`: `100.0%` recall vs `37.5%` `hybrid_uniform` *(CPU synthetic + scaling analytical)* |
| [`edge_cloud_cascade.py`](src/inference_frontier/edge_cloud_cascade.py) | **Edge-to-cloud cascade & split-SD router** (Wave 2, §31) | `unified`: `$0.1644/1M`, `73.0%` cloud save, `0.0%` leak *(analytical)* |
| [`trace_importers.py`](src/inference_frontier/trace_importers.py) | **Mooncake & Azure LLM trace importers** (Wave 2, §32) | Mooncake-schema `toolagent` block-prefix hit `39.7%` *(synthetic schema-faithful, analytical)* |
| [`cost_model_tco.py`](src/inference_frontier/cost_model_tco.py) | **TP scaling, INT8 tier & self-hosted TCO** (Wave 2, §33) | GB200 `TP=8` `nvlink5` `5.34x`; self-hosted break-even util `37.9%` *(analytical)* |
| [`wq_vs_nvfp4.py`](src/inference_frontier/wq_vs_nvfp4.py) | **Weight quant vs. microscaling FP4** (Wave 2, §34) | Student-t: `GPTQ (g=64)` `24.61 dB` vs `NVFP4 (b=16)` `20.76 dB` *(CPU synthetic)* |
| [`hadamard_gptq.py`](src/inference_frontier/hadamard_gptq.py) | **Randomized Hadamard + GPTQ/RTN** (Wave 2, §35) | `GPTQ` W4 `g=128`: `22.66 → 26.62 dB` (`+3.96` dB) after rotation *(CPU synthetic)* |
| [`qjl_kv.py`](src/inference_frontier/qjl_kv.py) | **QJL 1-bit residual sign-sketch KV** (Wave 2, §36) | `TQ-MSE 2b` Top-1% bias `-0.9259 → +0.0515` w/ `QJL-1b` *(CPU synthetic)* |
| [`mla_blend.py`](src/inference_frontier/mla_blend.py) | **CacheBlend HKVD for MLA latents** (Wave 2, §37) | `HKVD-Latent (15%)` rel L2 `0.01022` vs naive `0.06925` *(CPU synthetic + TTFT analytical)* |
| [`confident_moe_prefetch.py`](src/inference_frontier/confident_moe_prefetch.py) | **Confidence/entropy-gated MoE prefetch** (Wave 2, §38) | `conf_gate` (`p_hit=0.95`): `10.60 tok/s`, `1.17x` vs LRU *(analytical)* |
| [`decode_preemption.py`](src/inference_frontier/decode_preemption.py) | **Paged-KV preemption, swap & recompute** (Wave 2, §39) | Equal-cap swap OH: `MLA-b16` `29.3` vs `208.4 ms` `GQA-b16` *(analytical)* |

## Docs & Dossier

- [`RESULTS.md`](RESULTS.md) — Measured CPU & analytical benchmark tables (`Python 3.12.16`, `PyTorch 2.16.0+cpu`, 1 thread, 39 sections).
- [`PROPOSALS.md`](PROPOSALS.md) — Engineering proposals (#2–#5 and all 18 Wave-2 modules implemented, #1 pending GPU).
- [`docs/TOP_30_INFERENCE_REPOS_2026.md`](docs/TOP_30_INFERENCE_REPOS_2026.md) — **Top 30 post-mid-2026 AI inference GitHub repositories** with live GitHub API star counts and summaries.
- [`docs/COST_EFFECTIVE_INFERENCE_2026.md`](docs/COST_EFFECTIVE_INFERENCE_2026.md) — Comprehensive survey of cost-effective inference techniques in late 2026.
- [`docs/LOCAL_FORKS_TECHNIQUES.md`](docs/LOCAL_FORKS_TECHNIQUES.md) — Technique inventory across 48 local inference/systems repositories.
- [`docs/FREE_COMPUTE_PLAYBOOK.md`](docs/FREE_COMPUTE_PLAYBOOK.md) — Guide to free/low-cost GPU & TPU validation tiers.
- [`docs/research/inference_innovations.md`](docs/research/inference_innovations.md) — 10 Wave-2 composite innovation designs and prioritized execution matrix.
- Per-module research notes (Wave 1): [`fp8_kv`](docs/research/fp8_kv.md) · [`paged_kv`](docs/research/paged_kv.md) · [`traces`](docs/research/traces.md) · [`dflash_online`](docs/research/dflash_online.md) · [`cost_model`](docs/research/cost_model.md) · [`kv_lowbit`](docs/research/kv_lowbit.md) · [`spec_compare`](docs/research/spec_compare.md) · [`moe_prefetch`](docs/research/moe_prefetch.md) · [`kv_blend`](docs/research/kv_blend.md) · [`kv_transfer`](docs/research/kv_transfer.md) · [`edge_planner`](docs/research/edge_planner.md) · [`hybrid_attn`](docs/research/hybrid_attn.md) · [`sparse_attn`](docs/research/sparse_attn.md) · [`slo_scheduler`](docs/research/slo_scheduler.md) · [`weight_quant`](docs/research/weight_quant.md).
- Per-module research notes (Wave 2): [`adaptive_spec_router`](docs/research/adaptive_spec_router.md) · [`paged_mla_pd`](docs/research/paged_mla_pd.md) · [`dynamic_precision_moe`](docs/research/dynamic_precision_moe.md) · [`pd_autoscaler`](docs/research/pd_autoscaler.md) · [`cacheblend_slo`](docs/research/cacheblend_slo.md) · [`pd_precision_asymmetry`](docs/research/pd_precision_asymmetry.md) · [`entropy_kv_quant`](docs/research/entropy_kv_quant.md) · [`sparse_kivi_kv`](docs/research/sparse_kivi_kv.md) · [`hybrid_cache_budget`](docs/research/hybrid_cache_budget.md) · [`edge_cloud_cascade`](docs/research/edge_cloud_cascade.md) · [`trace_importers`](docs/research/trace_importers.md) · [`cost_model_tco`](docs/research/cost_model_tco.md) · [`wq_vs_nvfp4`](docs/research/wq_vs_nvfp4.md) · [`hadamard_gptq`](docs/research/hadamard_gptq.md) · [`qjl_kv`](docs/research/qjl_kv.md) · [`mla_blend`](docs/research/mla_blend.md) · [`confident_moe_prefetch`](docs/research/confident_moe_prefetch.md) · [`decode_preemption`](docs/research/decode_preemption.md).
- Exported data: [`docs/data/cost_model.json`](docs/data/cost_model.json) (4,320-row minified grid).

## Quickstart

```bash
pip install -e ".[dev]"
OMP_NUM_THREADS=1 pytest -q
PYTHONPATH=src OMP_NUM_THREADS=1 python -m benchmarks.run_all
```
