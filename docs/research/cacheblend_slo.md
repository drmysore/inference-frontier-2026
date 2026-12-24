# CacheBlend HKVD + FP8/MLA-FP8 KV + Queue-Aware SLO Admission Control

> **Evidence boundary:** Sections 3.1 and 3.2 report **actual CPU PyTorch measurements** (`torch.set_num_threads(1)`, 4-layer `TinyRAGTransformer`, `src/inference_frontier/cacheblend_slo.py`). Sections 3.3, 3.4, and 3.5 report **analytical simulation, not hardware measurement**, reusing Wave-1 presets and roofline/queue models from `fp8_kv.py`, `kv_transfer.py`, `kv_blend.py`, `kv_lowbit.py`, `slo_scheduler.py`, and `pd_scheduler.py`.

## 1. Hypothesis & Compositional Architecture

Exact prefix caching misses reordered RAG chunks. Coupling CacheBlend's selective HKVD recomputation with tiered KV fetch formats and queue-aware SLO admission exposes a sharp I/O-vs-compute crossover:

$$\text{TTFT}_{\text{CB}}(r, q) \approx t_{\text{queue}}(q) + \max\!\left(\frac{\text{KV}_{\text{bytes}}(\text{fmt})}{\text{BW}_{\text{tier}}},\; r \cdot t_{\text{prefill}}(L)\right)$$

Define the critical crossover ratio $r^* = t_{\text{fetch}}(\text{fmt}, \text{tier}) / t_{\text{prefill}}(L)$:
- For $r \le r^*$, the request is **I/O-bound**: dialing $r(q)$ down burns less compute without reducing TTFT.
- For $r > r^*$, the request is **recompute-bound**: queue-aware SLO admission can dial $r(q) \in \{25\%, 15\%, 10\%, 5\%\}$ to drain bursts, emitting an explicit `slo_degraded` flag (or shedding early) when $r_{\min} = 5\%$ still breaches `TTFT_SLO`.

**Module reuse (zero duplicated primitives):**
- [`kv_blend.py`](../../src/inference_frontier/kv_blend.py): `TinyRAGTransformer`, `KVLayerCache`, `create_toy_rag_model`, `make_synthetic_rag_inputs`, `realign_rope`, `compute_kv_deviation`, `run_blend_strategy`, `estimate_blend_ttft`.
- [`kv_lowbit.py`](../../src/inference_frontier/kv_lowbit.py): `quantize_fp8_kv`, `dequantize_fp8_kv`, `DEFAULT_H200_USD_PER_HR`.
- [`fp8_kv.py`](../../src/inference_frontier/fp8_kv.py): `DEFAULT_KV_GEOMETRY`, `fake_quantize_fp8`, `FP8Format`, `ScaleMode`.
- [`kv_transfer.py`](../../src/inference_frontier/kv_transfer.py): `KV_FORMAT_PRESETS`, `simulate_kv_transfer`.
- [`slo_scheduler.py`](../../src/inference_frontier/slo_scheduler.py): `SLORequest`, `SchedulerConfig`, `generate_bursty_workload`, `simulate_slo_scheduling`.
- [`pd_scheduler.py`](../../src/inference_frontier/pd_scheduler.py): `RadixPrefixCache` (checked for exact leading prefix hits before invoking non-prefix chunk blending).

## 2. Cited Prior Work

Only works already cited in `docs/research/inference_innovations.md` and `docs/research/kv_blend.md`:
- **CacheBlend** (`arXiv:2405.16444`, EuroSys 2025): HKVD selective recomputation and layer-wise fetch/compute pipelining.
- **EPIC** (`arXiv:2410.15332`): Position-independent caching with leading boundary token recomputation.
- **LMCache** (`arXiv:2510.09665`, `LMCache/LMCache`): Tiered non-prefix KV cache layer and blend orchestration.
- **Mooncake** (`kvcache-ai/Mooncake`): Disaggregated KV pool and transfer architecture.

## 3. Reproducible Benchmark Results

Reproduce with:
```bash
OMP_NUM_THREADS=1 PYTHONPATH=src .venv/bin/python -c "from inference_frontier.cacheblend_slo import run_benchmark; print(run_benchmark())"
```

### 3.1 Real CPU PyTorch HKVD Accuracy & Gradual Filtering (4 Reordered 128-Tok Chunks, seq=512)

Measured on CPU (`torch.set_num_threads(1)`, 4-layer `TinyRAGTransformer`, `d=64`, `H=4`, chunk order `[2, 0, 3, 1]`, `query=32`, mean over seeds `[0, 1, 2]`). `L2 Drop vs r=0%` compares Query Rel L2 against `naive` WITH exact `realign_rope` (`0.01469`; without re-RoPE = `0.05857`).

| Strategy | KV Format | Req % | Act % | Free L1 KV | Query Cos | Query Rel L2 | L2 Drop vs r=0% | Final-KV Rel L2 | doc0/1/2/3 Split |
|---|---|---:|---:|---|---:|---:|---:|---:|---|
| `full` | `fp16` | 100% | 100.0% | no | 1.00000 | 0.00000 | +100.0% | 0.00000 | `128.0/128.0/128.0/128.0` |
| `naive_no_rerope` | `fp16` | 0% | 0.0% | no | 0.99818 | 0.05857 | -298.6% | 0.86794 | `0.0/0.0/0.0/0.0` |
| `naive` | `fp16` | 0% | 0.0% | no | 0.99989 | 0.01469 | +0.0% | 0.13571 | `0.0/0.0/0.0/0.0` |
| `hkvd_layer0` | `fp16` | 15% | 15.0% | no | 0.99992 | 0.01250 | +14.9% | 0.12349 | `0.0/3.7/11.7/61.7` |
| `hkvd` | `fp16` | 5% | 5.1% | no | 0.99991 | 0.01283 | +12.7% | 0.10922 | `0.0/9.0/7.3/9.7` |
| `hkvd` | `fp16` | 10% | 10.0% | no | 0.99993 | 0.01155 | +21.4% | 0.09692 | `0.0/15.7/18.0/17.3` |
| `hkvd` | `fp16` | 15% | 15.0% | no | 0.99994 | 0.01025 | +30.3% | 0.08724 | `0.0/23.7/27.3/26.0` |
| `hkvd` | `fp16` | 25% | 25.0% | no | 0.99996 | 0.00814 | +44.6% | 0.07272 | `0.0/36.0/45.3/46.7` |
| `hkvd` | `fp16` | 30% | 30.1% | no | 0.99997 | 0.00727 | +50.5% | 0.06666 | `0.0/42.3/54.0/57.7` |
| `hkvd` | `fp16` | 15% | 15.0% | yes | 0.99995 | 0.00967 | +34.2% | 0.08723 | `0.0/23.7/27.3/26.0` |
| `hkvd` | `fp16` | 25% | 25.0% | yes | 0.99997 | 0.00773 | +47.4% | 0.07271 | `0.0/36.0/45.3/46.7` |
| `hkvd` | `fp16` | 30% | 30.1% | yes | 0.99997 | 0.00690 | +53.0% | 0.06665 | `0.0/42.3/54.0/57.7` |
| `hkvd_gradual` | `fp16` | 15% | 15.0% | no | 0.99993 | 0.01163 | +20.9% | 0.10788 | `0.0/7.3/9.3/9.3` |
| `hkvd_gradual` | `fp16` | 25% | 25.0% | no | 0.99995 | 0.00990 | +32.6% | 0.09518 | `0.0/16.7/15.3/19.0` |

**Key empirical observations:**
- Exact `realign_rope` eliminates layer-0 KV deviation, so `hkvd_layer0` degenerates into arbitrary tie-breaking (`61.7` of `77` tokens placed in chunk 3) and yields only `+14.9%` L2 reduction vs. `+30.3%` (`+34.2%` with free L1 KV update) for `check_layer=1`.
- Monotone gradual shrinking (`25%/15%/5%`, mean `15%`) underperforms uniform `check_layer=1` (`+20.9%` vs. `+30.3%`) on the 4-layer toy model because pruning down to `5%` at the final layer loses cross-chunk attention updates right before output readout.
- On the untrained 4-layer toy model, `r=25%` (with free L1 KV update) reaches `+47.4%` Query Rel L2 drop vs. re-RoPE `r=0%` (just shy of the 50% hypothesis target; `r=30%` reaches `+53.0%`). Relative to non-re-RoPE `r=0%` (`0.05857`), `r=25%` drops Query Rel L2 by `86.8%`.

### 3.2 Real CPU PyTorch HKVD Ranking Fidelity Under FP8 Quantization (r=15%, L1 Free KV)

Spearman rank correlation and Top-15% recall of `check_layer=1` HKVD scores computed from FP8-dequantized cached chunk KVs vs. FP16 reference. Fallback threshold = `0.85`. Note: `non-prefix rho` excludes exact-prefix chunk 0 (whose true FP16 deviation is `0.0000`).

| Quantization Variant | Query Rel L2 | L2 Drop vs r=0% | Spearman (all) | Spearman (non-prefix) | Recall@15% | FP16 Meta Fallback |
|---|---:|---:|---:|---:|---:|---|
| `kv_lowbit_e4m3_pt` | 0.00976 | +33.6% | 0.98703 | 0.99138 | 0.9567 | ok |
| `kv_lowbit_e4m3_pth` | 0.00991 | +32.6% | 0.98826 | 0.99440 | 0.9524 | ok |
| `fp8_kv_e4m3_pth` | 0.00991 | +32.6% | 0.98826 | 0.99440 | 0.9524 | ok |
| `fp8_kv_e4m3_pre_rope` | 0.00994 | +32.4% | 0.98833 | 0.99374 | 0.9524 | ok |
| `fp8_kv_e5m2_pt` | 0.01042 | +29.1% | 0.97462 | 0.96512 | 0.9351 | ok |
| `fp8_kv_e5m2_pth` | 0.01020 | +30.6% | 0.97985 | 0.97520 | 0.9481 | ok |
| `fp8_kv_e4m3_bad_scale` | 0.04637 | -215.5% | 0.29764 | 0.18104 | 0.2857 | TRIGGER |

Dynamic-scaled FP8 (`E4M3` and `E5M2`) preserves HKVD ranking fidelity (`Spearman >= 0.975`, `Recall@15% >= 0.935`). Uncalibrated static scale overflow (`fixed_scale=0.001`) saturates cached KVs, collapsing Spearman to `0.29764` and tripping the `FP16 Meta Fallback` gate (`TRIGGER`), while also degrading Query Rel L2 to `0.04637` (`-215.5%` worse than `r=0%`).

### 3.3 I/O-vs-Compute Crossover at 16K Context (analytical simulation, not hardware measurement)

Analytical simulation, not hardware measurement. Geometry: `fp8_kv.DEFAULT_KV_GEOMETRY` (61L, GQA-8 `d=128`, MLA `d_c=512 + d_r=64 = 576`), `full_prefill = 512.0 ms` at `32 tok/ms` (`pd_scheduler.py` default), `r = 15%` (`76.8 ms` recompute). `r* = fetch_ms / full_prefill_ms`: below `r*`, dialing `r(q)` down does not reduce TTFT.

| Tier (BW) | Format | B/tok/L | 16K KV (GB) | Fetch (ms) | r=15% Comp (ms) | max TTFT (ms) | Spd vs 512 ms | Pipe w/ Check (ms) | r* | Regime |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| DRAM (200 GB/s) | `GQA-FP16` | 4096 | 4.09 | 20.5 | 76.8 | 76.8 | 6.67x | 84.3 | 4.0% | `recompute_bound` |
| DRAM (200 GB/s) | `GQA-FP8` | 2048 | 2.05 | 10.2 | 76.8 | 76.8 | 6.67x | 84.1 | 2.0% | `recompute_bound` |
| DRAM (200 GB/s) | `MLA-FP8 (d=576)` | 576 | 0.58 | 2.9 | 76.8 | 76.8 | 6.67x | 84.0 | 0.6% | `recompute_bound` |
| DRAM (200 GB/s) | `MLA-FP8 (8x latent)` | 256 | 0.26 | 1.3 | 76.8 | 76.8 | 6.67x | 84.0 | 0.2% | `recompute_bound` |
| NVME (7 GB/s) | `GQA-FP16` | 4096 | 4.09 | 584.8 | 76.8 | 584.8 | 0.88x | 586.2 | 114.2% | `io_bound (SLOWER!)` |
| NVME (7 GB/s) | `GQA-FP8` | 2048 | 2.05 | 292.4 | 76.8 | 292.4 | 1.75x | 293.8 | 57.1% | `io_bound` |
| NVME (7 GB/s) | `MLA-FP8 (d=576)` | 576 | 0.58 | 82.2 | 76.8 | 82.2 | 6.23x | 85.3 | 16.1% | `io_bound` |
| NVME (7 GB/s) | `MLA-FP8 (8x latent)` | 256 | 0.26 | 36.6 | 76.8 | 76.8 | 6.67x | 84.5 | 7.1% | `recompute_bound` |

- **Block-128 FP8 scale metadata check (NVMe 7 GB/s, +1.56% from `kv_transfer.KV_FORMAT_PRESETS`):** `GQA-FP8`: 2.079 GB / 297.0 ms (`r*=58.0%`), `MLA-FP8 (d=576)`: 0.585 GB / 83.5 ms (`r*=16.3%`), `MLA-FP8 (8x latent)`: 0.260 GB / 37.1 ms (`r*=7.3%`).
- **Format nuance:** `kv_transfer.KV_FORMAT_PRESETS["mla_fp8"]` uses `mla_ratio=8.0` (`256 B/tok/L`), reproducing the `0.26 GB / 36.6 ms / 6.67x` crossover in `inference_innovations.md` line 541. Using DeepSeek-V3's published `d_c + d_r = 576` latent size (`576 B/tok/L`, `7.11x` vs. `GQA-FP16` and `3.56x` vs. `GQA-FP8`) places `r* = 16.1%` right on the `r=15%` boundary on 7 GB/s NVMe (`82.2 ms` fetch, `6.23x` vs. full prefill).
- **Wave-1 cross-check (analytical simulation, not hardware measurement):** `kv_blend.estimate_blend_ttft(llama3_70b, h200, fp8, nvme, 16K, r=15%)` -> full `2324.3 ms`, fetch `279.6 ms`, compute `440.7 ms`, pipelined `444.2 ms` (`5.23x`). `kv_transfer.simulate_kv_transfer(dsv4.1, 8x h200, tcp_25g, 16K, pipelined)` -> GQA-FP16 exposed `1573.8 ms` vs MLA-FP8 exposed `23.5 ms`.

### 3.4 Bursty 16K RAG Queue + SLO Admission Control (analytical simulation, not hardware measurement)

Analytical simulation, not hardware measurement. Trace: `128` requests (`4 x 3840` cached/cold chunks + `1024` query = `16,384` tokens), `80%` hot chunk reuse, 1x-4x Poisson bursts, `TTFT_SLO = 550 ms`, pricing anchor `$5.29/GPU-hr` (`kv_lowbit.DEFAULT_H200_USD_PER_HR`, illustrative only). Reuses `pd_scheduler.RadixPrefixCache` for exact prefix hits (`24.7%` prefix hit rate; `71.1%` non-prefix chunk hit rate on CacheBlend runs) before invoking chunk blending. `Skip FLOP %` is relative to uncached full prefill (so `full_recompute` reflects exact prefix savings and `adaptive_rq_shed` includes `0` executed FLOPs for shed requests). `Degraded` flags requests that exceed `TTFT_SLO` or trigger `slo_degraded` at `r_min` under `safety_factor=0.95`.

| Tier | Format | Policy | Goodput % | TTFT p50 | TTFT p99 | Mean r | Skip FLOP % | Degraded | Shed | Adapted | I/O-bnd % | $/1M tok* |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DRAM | `GQA-FP16` | `full_recompute` | 3.1% | 10156.6 | 19244.0 | 0.0% | 24.7% | 124 | 0 | 0 | 0% | $0.035 |
| DRAM | `GQA-FP16` | `naive_r0` | 70.3% | 273.1 | 2338.4 | 0.0% | 73.8% | 38 | 0 | 0 | 100% | $0.013 |
| DRAM | `GQA-FP16` | `static_r25` | 39.8% | 929.0 | 3704.3 | 25.0% | 60.9% | 77 | 0 | 0 | 0% | $0.018 |
| DRAM | `GQA-FP16` | `static_r15` | 57.0% | 429.6 | 3096.9 | 15.0% | 65.7% | 55 | 0 | 0 | 0% | $0.016 |
| DRAM | `GQA-FP16` | `adaptive_rq` | 57.0% | 458.8 | 2753.8 | 16.9% | 64.8% | 55 | 0 | 55 | 0% | $0.016 |
| DRAM | `GQA-FP16` | `adaptive_rq_shed` | 82.0% | 305.6 | 540.8 | 20.3% | 70.5% | 23 | 22 | 8 | 0% | $0.014 |
| DRAM | `GQA-FP8` | `naive_r0` | 72.7% | 229.9 | 2217.2 | 0.0% | 73.8% | 35 | 0 | 0 | 100% | $0.012 |
| DRAM | `GQA-FP8` | `static_r25` | 39.8% | 928.1 | 3702.3 | 25.0% | 60.9% | 77 | 0 | 0 | 0% | $0.018 |
| DRAM | `GQA-FP8` | `static_r15` | 57.0% | 429.1 | 3094.9 | 15.0% | 65.7% | 55 | 0 | 0 | 0% | $0.016 |
| DRAM | `GQA-FP8` | `adaptive_rq` | 57.0% | 461.9 | 2751.9 | 16.9% | 64.8% | 55 | 0 | 54 | 0% | $0.016 |
| DRAM | `GQA-FP8` | `adaptive_rq_shed` | 82.0% | 305.3 | 545.5 | 20.3% | 70.4% | 23 | 22 | 8 | 0% | $0.014 |
| DRAM | `MLA-FP8 (d=576)` | `naive_r0` | 72.7% | 213.1 | 2141.1 | 0.0% | 73.8% | 35 | 0 | 0 | 100% | $0.012 |
| DRAM | `MLA-FP8 (d=576)` | `static_r25` | 39.8% | 927.4 | 3700.9 | 25.0% | 60.9% | 77 | 0 | 0 | 0% | $0.018 |
| DRAM | `MLA-FP8 (d=576)` | `static_r15` | 57.0% | 428.7 | 3093.5 | 15.0% | 65.7% | 55 | 0 | 0 | 0% | $0.016 |
| DRAM | `MLA-FP8 (d=576)` | `adaptive_rq` | 57.0% | 460.8 | 2750.5 | 16.9% | 64.8% | 55 | 0 | 54 | 0% | $0.016 |
| DRAM | `MLA-FP8 (d=576)` | `adaptive_rq_shed` | 82.0% | 305.2 | 544.6 | 20.3% | 70.4% | 23 | 22 | 8 | 0% | $0.014 |
| DRAM | `MLA-FP8 (8x latent)` | `naive_r0` | 72.7% | 209.9 | 2124.8 | 0.0% | 73.8% | 35 | 0 | 0 | 100% | $0.012 |
| DRAM | `MLA-FP8 (8x latent)` | `static_r25` | 39.8% | 927.3 | 3700.5 | 25.0% | 60.9% | 77 | 0 | 0 | 0% | $0.018 |
| DRAM | `MLA-FP8 (8x latent)` | `static_r15` | 57.0% | 428.6 | 3093.1 | 15.0% | 65.7% | 55 | 0 | 0 | 0% | $0.016 |
| DRAM | `MLA-FP8 (8x latent)` | `adaptive_rq` | 57.0% | 460.6 | 2750.2 | 16.9% | 64.8% | 55 | 0 | 54 | 0% | $0.016 |
| DRAM | `MLA-FP8 (8x latent)` | `adaptive_rq_shed` | 82.0% | 305.1 | 544.4 | 20.3% | 70.4% | 23 | 22 | 8 | 0% | $0.014 |
| NVME | `GQA-FP16` | `full_recompute` | 3.1% | 10156.6 | 19244.0 | 0.0% | 24.7% | 124 | 0 | 0 | 0% | $0.035 |
| NVME | `GQA-FP16` | `naive_r0` | 1.6% | 12536.2 | 23588.7 | 0.0% | 73.8% | 126 | 0 | 0 | 100% | $0.038 |
| NVME | `GQA-FP16` | `static_r25` | 1.6% | 12605.4 | 23720.9 | 25.0% | 60.9% | 126 | 0 | 0 | 100% | $0.038 |
| NVME | `GQA-FP16` | `static_r15` | 1.6% | 12579.4 | 23671.3 | 15.0% | 65.7% | 126 | 0 | 0 | 100% | $0.038 |
| NVME | `GQA-FP16` | `adaptive_rq` | 0.8% | 12553.5 | 23621.8 | 5.0% | 70.6% | 127 | 0 | 121 | 100% | $0.038 |
| NVME | `GQA-FP16` | `adaptive_rq_shed` | 41.4% | 427.2 | 524.5 | 8.3% | 86.9% | 75 | 75 | 0 | 38% | $0.013 |
| NVME | `GQA-FP8` | `naive_r0` | 8.6% | 3820.9 | 8209.6 | 0.0% | 73.8% | 117 | 0 | 0 | 100% | $0.025 |
| NVME | `GQA-FP8` | `static_r25` | 8.6% | 3886.2 | 8311.1 | 25.0% | 60.9% | 117 | 0 | 0 | 100% | $0.025 |
| NVME | `GQA-FP8` | `static_r15` | 8.6% | 3861.7 | 8273.0 | 15.0% | 65.7% | 117 | 0 | 0 | 100% | $0.025 |
| NVME | `GQA-FP8` | `adaptive_rq` | 6.2% | 3838.8 | 8236.5 | 6.2% | 70.0% | 120 | 0 | 114 | 100% | $0.025 |
| NVME | `GQA-FP8` | `adaptive_rq_shed` | 64.1% | 359.1 | 515.7 | 15.5% | 78.0% | 46 | 46 | 0 | 62% | $0.014 |
| NVME | `MLA-FP8 (d=576)` | `naive_r0` | 57.8% | 417.4 | 3072.4 | 0.0% | 73.8% | 54 | 0 | 0 | 100% | $0.016 |
| NVME | `MLA-FP8 (d=576)` | `static_r25` | 39.8% | 934.4 | 3716.5 | 25.0% | 60.9% | 77 | 0 | 0 | 0% | $0.018 |
| NVME | `MLA-FP8 (d=576)` | `static_r15` | 57.0% | 432.8 | 3109.1 | 15.0% | 65.7% | 55 | 0 | 0 | 0% | $0.016 |
| NVME | `MLA-FP8 (d=576)` | `adaptive_rq` | 49.2% | 553.1 | 3215.3 | 15.7% | 65.4% | 65 | 0 | 61 | 50% | $0.017 |
| NVME | `MLA-FP8 (d=576)` | `adaptive_rq_shed` | 78.9% | 303.1 | 541.3 | 19.9% | 71.4% | 27 | 26 | 5 | 0% | $0.013 |
| NVME | `MLA-FP8 (8x latent)` | `naive_r0` | 68.8% | 313.9 | 2524.0 | 0.0% | 73.8% | 40 | 0 | 0 | 100% | $0.014 |
| NVME | `MLA-FP8 (8x latent)` | `static_r25` | 39.8% | 930.4 | 3707.5 | 25.0% | 60.9% | 77 | 0 | 0 | 0% | $0.018 |
| NVME | `MLA-FP8 (8x latent)` | `static_r15` | 57.0% | 430.5 | 3100.1 | 15.0% | 65.7% | 55 | 0 | 0 | 0% | $0.016 |
| NVME | `MLA-FP8 (8x latent)` | `adaptive_rq` | 57.0% | 473.7 | 2782.4 | 16.8% | 64.9% | 55 | 0 | 56 | 44% | $0.016 |
| NVME | `MLA-FP8 (8x latent)` | `adaptive_rq_shed` | 82.0% | 305.9 | 542.5 | 20.3% | 70.5% | 23 | 22 | 8 | 1% | $0.014 |

**Notable queueing insight:** On `NVME | MLA-FP8 (d=576)`, `adaptive_rq` scores slightly worse goodput than `static_r15` (`49.2%` vs. `57.0%`) because serving quiet-period requests at `r=25%` leaves residual queue backlog entering the burst, and dialing `r(q)` below `r*=16.1%` during the burst hits the NVMe I/O floor (`I/O-bnd = 50%`). Once `r*` drops to `7.1%` (`MLA-FP8 (8x latent)`), `adaptive_rq` beats `static_r25` by `+17.2 pp` goodput (`57.0%` vs. `39.8%`), cuts `TTFT p99` from `3707.5 ms` (`static_r25`) and `3100.1 ms` (`static_r15`) to `2782.4 ms`, and beats `GQA-FP16 static_r15` (`23671.3 ms`) by **`8.51x`**. Adding admission shedding (`adaptive_rq_shed`) lifts goodput to `82.0%` with `TTFT p99 = 542.5 ms` (`22` shed, `23` degraded).

### 3.5 Idea 5 Gate Evaluation Summary

- **Gate 1 (HKVD L2 drop >= 50% vs. `r=0%` re-RoPE):** On the untrained 4-layer toy model (`4 x 128` reordered chunks, free L1 KV update), `r=15%` drops Query Rel L2 by **34.2%**, `r=25%` by **47.4%**, and `r=30%` by **53.0%** (only `r=30%` crosses 50% vs. re-RoPE `r=0%`; vs. non-re-RoPE `r=0%`, `r=25%` drops **86.8%**).
- **Gate 2 (NVMe burst: `MLA-FP8 + r(q)` >= 2x `TTFT p99` vs. `GQA-FP16 CacheBlend` & beats static `r=25%` goodput):** PASS (analytical simulation, not hardware measurement) — `MLA-FP8 (8x) adaptive_rq` p99 = `2782.4 ms` vs. `GQA-FP16 static_r15` p99 = `23671.3 ms` (**8.51x**); goodput = `57.0%` vs. `static_r25` `39.8%`.
- **Gate 3 (Spearman < 0.85 fallback trigger):** PASS — dynamic `kv_lowbit_e4m3_pt` holds Spearman `0.98703` (`ok`), while uncalibrated overflow `fp8_kv_e4m3_bad_scale` drops to `0.29764` (`TRIGGER`).

## 4. Failure Modes & GPU Validation Plan

- **Failure modes:** (1) Scattered partial recompute loses dense FlashAttention efficiency; (2) uncalibrated FP8 scale overflow destroys HKVD ranking (`Spearman = 0.298`) unless FP16 score/norm metadata fallback is enabled; (3) adapting `r(q)` below `r*` on NVMe I/O-bound configs (`GQA-FP16`, `GQA-FP8`, and borderline `MLA-FP8 d=576`) gives up quality without reducing TTFT; (4) leaving `r(q)` pinned at `r_min` without `slo_degraded` alerting causes silent quality regression.
- **GPU validation step:** Pair `LMCache` + `vLLM` on RTX A6000 / H200 with multi-doc HotpotQA workloads to measure real gather/scatter recompute overhead, GPUDirect Storage / NVMe latency under concurrency, and QA F1 across $r(q) \in [5\%, 25\%]$.
