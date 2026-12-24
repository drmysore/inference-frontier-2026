# MLA CacheBlend: HKVD Selective Recompute on Compressed Latent Caches

Reference implementation: [`src/inference_frontier/mla_blend.py`](../../src/inference_frontier/mla_blend.py) · Tests: [`tests/test_mla_blend.py`](../../tests/test_mla_blend.py) · Builds on: [`kv_blend.py`](../../src/inference_frontier/kv_blend.py), [`mla_kv.py`](../../src/inference_frontier/mla_kv.py), [`fp8_kv.py`](../../src/inference_frontier/fp8_kv.py), [`hw_sim.py`](../../src/inference_frontier/hw_sim.py).

> **Note on evidence:** Benchmark Sections 1–3 report **real CPU PyTorch tensor metrics** (1 thread) on a deterministic 4-layer causal MLA Transformer (`d_model=64, H=4, d_c=16, d_nope=16, d_rope=8, d_v=16`). Sections 4–5 report **analytical simulation, not hardware measurement**, derived from `hw_sim.HARDWARE_PRESETS`, `hw_sim.MODEL_PRESETS`, and `fp8_kv.compute_kv_storage_stats`. Prior-work references in Section 2 are restricted to papers already cited in [`kv_blend.md`](kv_blend.md) and [`fp8_kv.md`](fp8_kv.md).

## 1. Problem & Adaptation to Compressed MLA Caches

Standard CacheBlend ([`kv_blend.py`](../../src/inference_frontier/kv_blend.py)) blends non-prefix document KV caches `[docA, docB, docC, query]` by rotating cached keys to their global positions, scoring High-KV-Deviation (HKVD) against fresh per-head `(K, V)` projections at `check_layer=1`, and selectively recomputing the top-`r%` context tokens.

Multi-head Latent Attention (MLA) caches only `(c_kv, k_r)` per token per layer instead of per-head `(K, V)`, introducing four concrete differences handled by `mla_blend.py`:

1. **Decoupled RoPE re-alignment (`k_r` only, never `c_kv`):** Because `c_kv` encodes both non-RoPE `K_nope` and `V` via `W_UK` and `W_UV`, applying rotary shifts to `c_kv` corrupts both keys and values simultaneously. `realign_mla_cache()` rotates only the decoupled RoPE key `k_r` via `kv_blend.realign_rope()` (reusing `mla_kv.apply_rope()`), leaving `c_kv` bit-identical (`torch.equal`). A negative ablation (`realign_mode="both_corrupt"`) intentionally rotates `c_kv` to quantify the failure mode.
2. **Latent-space HKVD scoring vs. decompressed-KV scoring:** At `check_layer`, fresh `(c_kv, k_r)` is computed via `MLAAttention.compress_kv()`. Scoring deviation directly in latent space avoids decompressing `c_kv` through `W_UK` and `W_UV` for every cached token:
   - On the `61L` DeepSeek-V3-class geometry (`d_model=7168, H=128, d_c=512, d_nope=128, d_rope=64, d_v=128`), latent check-layer projection costs **`8.26M` FLOPs/tok**, compared to **`29.36M` FLOPs/tok** (`3.56x` higher) for `GQA-8` `(K, V)` projection and **`41.81M` FLOPs/tok** (`5.06x` higher) for decompressing MLA `(c_kv, k_r)` into full per-head `(K, V)`.
   - `compute_latent_deviation()` supports `latent_sum` (`mean(|dc|) + mean(|dr|)`), `latent_concat` (`mean(|cat(dc, dr)|)`), and `c_kv_only`, and compares their token ranking against decompressed-KV HKVD via exact average-tie **Spearman rho** and top-`k` overlap.
   - Because `MLAAttention` has unequal `K` (`d_nope + d_rope = 24`) and `V` (`d_v = 16`) head dims, `_compute_decompressed_kv_deviation()` generalizes L1 to `mean(|dk|) + mean(|dv|)` (matching `kv_blend.compute_kv_deviation()` identically when `d_k == d_v` or `metric == "l2"`).
3. **Free check-layer latent update:** Scoring HKVD at `check_layer=1` already computes fresh `(c_kv, k_r)` for all `N_ctx` cached context tokens. Setting `update_check_layer_all=True` reuses those latent tensors at layer 1 for zero additional FLOPs while keeping the cache strictly compressed.
4. **FP8 latent-cache interaction:** When `cache_fp8_fmt` is enabled (`"e4m3"` or `"e5m2"`), `TinyMLARAGTransformer.concatenate_chunk_caches()` quantizes each standalone chunk via `fp8_kv.fake_quantize_fp8(..., head_dim=None, token_dim=1)`, dequantizes prior to `k_r`-only re-RoPE, and re-quantizes rotated `k_r` unless `cache_kr_fp16=True`.

## 2. Cited Prior Work

- **CacheBlend** — Yao et al., EuroSys 2025, pp. 94–109, [arXiv:2405.16444](https://arxiv.org/abs/2405.16444) (cited in [`kv_blend.md`](kv_blend.md)).
- **EPIC** — Hu et al., [arXiv:2410.15332](https://arxiv.org/abs/2410.15332) (cited in [`kv_blend.md`](kv_blend.md)).
- **LMCache** — Liu et al., [arXiv:2510.09665](https://arxiv.org/abs/2510.09665) (cited in [`kv_blend.md`](kv_blend.md)).
- **Prompt Cache** — Gim et al., MLSys 2024, [arXiv:2311.04934](https://arxiv.org/abs/2311.04934) (cited in [`kv_blend.md`](kv_blend.md)).
- **DeepSeek-V2** — DeepSeek-AI, [arXiv:2405.04434](https://arxiv.org/abs/2405.04434), and **DeepSeek-V3** — DeepSeek-AI, [arXiv:2412.19437](https://arxiv.org/abs/2412.19437) (cited in [`fp8_kv.md`](fp8_kv.md)).
- **FP8 Formats for Deep Learning** — Micikevicius et al. (2022), [arXiv:2209.05433](https://arxiv.org/abs/2209.05433), and **OCP OFP8 Specification Rev 1.0 / 1.1** (cited in [`fp8_kv.md`](fp8_kv.md)).

## 3. Reproducible Benchmark Output

Command:
```bash
OMP_NUM_THREADS=1 PYTHONPATH=src .venv/bin/python -c "from inference_frontier.mla_blend import run_benchmark; print(run_benchmark())"
```

Exact output:

### MLA CacheBlend: HKVD Selective Recompute on Compressed Latent Caches

> Environment: `x86_64`, `Python 3.12.16`, `PyTorch 2.16.0+cpu`, CPU-only (1 thread), runtime `6.32s`.
>
> **Methodology note:** Sections 1-3 report **real CPU PyTorch tensor metrics** on a 4-layer MLA model (`d_model=64, H=4, d_c=16, d_nope=16, d_rope=8, d_v=16`, `6.67x` KV compression vs. MHA). Sections 4-5 are **analytical simulation, not hardware measurement**, built on `hw_sim.py` and `fp8_kv.compute_kv_storage_stats`.

#### 1. Real CPU PyTorch Accuracy: RoPE Alignment & HKVD Scoring (strict budget parity)

Workload: `[docA(64), docB(64), docC(64), query(16)]` (`N_ctx=192`, `N_q=16`), averaged over 3 seeds (`[0, 1, 2]`), `check_layer=1`, `deviation_metric='l1'`, `latent_score_mode='latent_sum'`, `update_check_layer_all=False`.

| Strategy | Recomp % | Query Cos Sim | Query Max Abs Err | Query Rel L2 Err | Final-Attn Q Cos | Final-KV Rel L2 | Final-c_kv Rel L2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full recompute (exact) | 100% | 1.00000 | 0.00000 | 0.00000 | 1.00000 | 0.00000 | 0.00000 |
| Naive (no re-RoPE) | 0% | 0.99983 | 0.06925 | 0.01770 | 0.96503 | 0.52882 | 0.08591 |
| Naive (both rotated, corrupt) | 0% | 0.99912 | 0.15013 | 0.03989 | 0.82074 | 0.61749 | 0.88196 |
| Naive (k_r-only re-RoPE) | 0% | 0.99999 | 0.01885 | 0.00504 | 0.99458 | 0.08465 | 0.08591 |
| Random (5%) | 5% | 0.99999 | 0.01825 | 0.00486 | 0.99510 | 0.08330 | 0.08451 |
| Random (10%) | 10% | 0.99999 | 0.01709 | 0.00468 | 0.99537 | 0.08086 | 0.08183 |
| Random (15%) | 15% | 0.99999 | 0.01694 | 0.00456 | 0.99566 | 0.07998 | 0.08088 |
| Random (25%) | 25% | 0.99999 | 0.01535 | 0.00408 | 0.99649 | 0.07628 | 0.07735 |
| Boundary/EPIC (5%) | 5% | 0.99999 | 0.01387 | 0.00403 | 0.99613 | 0.05936 | 0.06135 |
| Boundary/EPIC (10%) | 10% | 0.99999 | 0.01262 | 0.00369 | 0.99671 | 0.05133 | 0.05240 |
| Boundary/EPIC (15%) | 15% | 0.99999 | 0.01121 | 0.00324 | 0.99753 | 0.04488 | 0.04571 |
| Boundary/EPIC (25%) | 25% | 1.00000 | 0.00914 | 0.00247 | 0.99876 | 0.03650 | 0.03713 |
| HKVD-Latent (5%) | 5% | 0.99999 | 0.01343 | 0.00409 | 0.99604 | 0.05934 | 0.06142 |
| HKVD-Latent (10%) | 10% | 0.99999 | 0.01248 | 0.00366 | 0.99674 | 0.05142 | 0.05293 |
| HKVD-Latent (15%) | 15% | 0.99999 | 0.01022 | 0.00317 | 0.99769 | 0.04567 | 0.04656 |
| HKVD-Latent (25%) | 25% | 1.00000 | 0.00849 | 0.00240 | 0.99872 | 0.03646 | 0.03686 |
| HKVD-Decomp KV (5%) | 5% | 0.99999 | 0.01357 | 0.00410 | 0.99598 | 0.05915 | 0.06135 |
| HKVD-Decomp KV (10%) | 10% | 0.99999 | 0.01211 | 0.00356 | 0.99691 | 0.05099 | 0.05243 |
| HKVD-Decomp KV (15%) | 15% | 0.99999 | 0.01034 | 0.00317 | 0.99767 | 0.04511 | 0.04596 |
| HKVD-Decomp KV (25%) | 25% | 1.00000 | 0.00826 | 0.00236 | 0.99873 | 0.03628 | 0.03645 |

Mean standalone-vs-full L1 deviation per layer (`k_r`-only re-RoPE): latent L0=0.000000, L1=0.039748, L2=0.055965, L3=0.074104; decompressed KV L0=0.000000, L1=0.027104, L2=0.038340, L3=0.049389.
At 15% budget, HKVD-Latent selects mean docA/docB/docC split = 0.0/12.0/17.0 tokens (0 from exact-prefix `docA`), with 80.5% overlap with EPIC/Boundary leading tokens.

#### 2. Latent-Space vs. Decompressed-KV HKVD Rank Correlation (real CPU PyTorch, r=15%)

Spearman rho uses exact average-tie ranking. `docB+docC` excludes exact-prefix `docA` where deviations are `~0` (floating-point rounding noise).

| Metric | Latent Score Mode | Spearman rho (all) | Spearman rho (docB+docC) | Top-15% Overlap | Query Rel L2 |
|---|---|---:|---:|---:|---:|
| `l1` | `latent_sum` | 0.9922 | 0.9747 | 93.1% | 0.00317 |
| `l1` | `latent_concat` | 0.9966 | 0.9889 | 94.3% | 0.00318 |
| `l1` | `c_kv_only` | 0.9892 | 0.9648 | 93.1% | 0.00303 |
| `l2` | `latent_sum` | 0.9976 | 0.9923 | 94.3% | 0.00316 |
| `l2` | `latent_concat` | 0.9973 | 0.9911 | 93.1% | 0.00318 |
| `l2` | `c_kv_only` | 0.9887 | 0.9631 | 90.8% | 0.00307 |

#### 3. Free Check-Layer Latent Update & FP8 Latent-Cache Ablation (real CPU PyTorch)

Reusing L1 `(c_kv, k_r)` already projected for HKVD scoring adds zero FLOPs.

| Strategy | Recomp % | Query Cos Sim | Query Max Abs Err | Query Rel L2 Err | Final-Attn Q Cos | Final-KV Rel L2 | Final-c_kv Rel L2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| HKVD-Latent + free L1 update | 5% | 0.99999 | 0.01284 | 0.00373 | 0.99605 | 0.05934 | 0.06142 |
| HKVD-Latent + free L1 update | 10% | 0.99999 | 0.01189 | 0.00336 | 0.99676 | 0.05142 | 0.05292 |
| HKVD-Latent + free L1 update | 15% | 1.00000 | 0.01032 | 0.00285 | 0.99771 | 0.04567 | 0.04656 |
| HKVD-Latent + free L1 update | 25% | 1.00000 | 0.00858 | 0.00216 | 0.99874 | 0.03646 | 0.03686 |

FP8 latent-cache quantization uses `fp8_kv.fake_quantize_fp8` (`scale_mode='per_token_head'`, `head_dim=None, token_dim=1`), dequantizing before `k_r`-only re-RoPE and re-quantizing rotated `k_r` unless `k_r` is kept in FP16:

| FP8 Cache Variant (r=15%) | Query Cos Sim | Query Rel L2 | Final-KV Rel L2 | Final-c_kv Rel L2 | Spearman rho (docB+docC) |
|---|---:|---:|---:|---:|---:|
| MLA-FP32 ref (HKVD-Latent, 15%) | 0.99999 | 0.00317 | 0.04567 | 0.04656 | 0.9747 |
| MLA-FP8-E4M3 (HKVD-Latent, 15%) | 0.99999 | 0.00335 | 0.05054 | 0.05066 | 0.9328 |
| MLA-FP8-E4M3 + k_r FP16 (15%) | 0.99999 | 0.00331 | 0.04766 | 0.05052 | 0.9542 |
| MLA-FP8-E5M2 (HKVD-Latent, 15%) | 0.99999 | 0.00406 | 0.06602 | 0.06435 | 0.8929 |
| MLA-FP8-E4M3 + free L1 (15%) | 0.99999 | 0.00305 | 0.05053 | 0.05065 | 0.9328 |

#### 4. Analytical TTFT & Tier Comparison at r=15% (analytical simulation, not hardware measurement)

Active-compute roofline: `deepseek_v4_1_flash_763b_a16b` (`16B` active, `61L`, `d_model=7168`) paired with `DeepSeek-V3-class 61L (GQA-8 d=128 vs. MLA d_c=512 + d_R=64)` on `h200` (FP8 `1979 TFLOPS`, HBM `4800 GB/s`, RAM `380 GB/s`, NVMe `12 GB/s`; `COMPUTE_EFFICIENCY=0.6`, `MEMORY_EFFICIENCY=0.8`), `N_q=512`, `B=1`, `check_score_mode='latent'`. Note: total MoE weights exceed one H200; this models the per-GPU active-parameter prefill roofline.

| Ctx | Scheme | Tier | KV GB* | Full TTFT ms* | Compute ms* | Fetch ms* | Pipe TTFT ms* | Pipe Spd* | Bound* |
|---:|---|---|---:|---:|---:|---:|---:|---:|---|
| 16K | `GQA-FP16` | HBM | 4.09 | 665.6 | 131.5 | 0.0 | 131.5 | 5.06x | `compute_only` |
| 16K | `MLA-FP16` | HBM | 1.15 | 665.6 | 131.3 | 0.0 | 131.3 | 5.07x | `compute_only` |
| 16K | `MLA-FP8-E4M3` | HBM | 0.58 | 665.6 | 131.3 | 0.0 | 131.3 | 5.07x | `compute_only` |
| 16K | `GQA-FP16` | RAM | 4.09 | 665.6 | 131.5 | 13.5 | 131.8 | 5.05x | `recompute_bound` |
| 16K | `MLA-FP16` | RAM | 1.15 | 665.6 | 131.3 | 3.8 | 131.3 | 5.07x | `recompute_bound` |
| 16K | `MLA-FP8-E4M3` | RAM | 0.58 | 665.6 | 131.3 | 1.9 | 131.3 | 5.07x | `recompute_bound` |
| 16K | `GQA-FP16` | NVME | 4.09 | 665.6 | 131.5 | 426.4 | 428.6 | 1.55x | `io_bound` |
| 16K | `MLA-FP16` | NVME | 1.15 | 665.6 | 131.3 | 119.9 | 133.2 | 5.00x | `recompute_bound` |
| 16K | `MLA-FP8-E4M3` | NVME | 0.58 | 665.6 | 131.3 | 60.8 | 132.3 | 5.03x | `recompute_bound` |
| 24K | `GQA-FP16` | HBM | 6.14 | 1139.7 | 214.6 | 0.0 | 214.6 | 5.31x | `compute_only` |
| 24K | `MLA-FP16` | HBM | 1.73 | 1139.7 | 214.2 | 0.0 | 214.2 | 5.32x | `compute_only` |
| 24K | `MLA-FP8-E4M3` | HBM | 0.88 | 1139.7 | 214.2 | 0.0 | 214.2 | 5.32x | `compute_only` |
| 24K | `GQA-FP16` | RAM | 6.14 | 1139.7 | 214.6 | 20.2 | 215.0 | 5.30x | `recompute_bound` |
| 24K | `MLA-FP16` | RAM | 1.73 | 1139.7 | 214.2 | 5.7 | 214.3 | 5.32x | `recompute_bound` |
| 24K | `MLA-FP8-E4M3` | RAM | 0.88 | 1139.7 | 214.2 | 2.9 | 214.2 | 5.32x | `recompute_bound` |
| 24K | `GQA-FP16` | NVME | 6.14 | 1139.7 | 214.6 | 639.6 | 643.1 | 1.77x | `io_bound` |
| 24K | `MLA-FP16` | NVME | 1.73 | 1139.7 | 214.2 | 179.9 | 217.1 | 5.25x | `recompute_bound` |
| 24K | `MLA-FP8-E4M3` | NVME | 0.88 | 1139.7 | 214.2 | 91.2 | 215.7 | 5.28x | `recompute_bound` |
| 64K | `GQA-FP16` | HBM | 16.37 | 4992.7 | 873.1 | 0.0 | 873.1 | 5.72x | `compute_only` |
| 64K | `MLA-FP16` | HBM | 4.61 | 4992.7 | 872.0 | 0.0 | 872.0 | 5.73x | `compute_only` |
| 64K | `MLA-FP8-E4M3` | HBM | 2.33 | 4992.7 | 872.0 | 0.0 | 872.0 | 5.73x | `compute_only` |
| 64K | `GQA-FP16` | RAM | 16.37 | 4992.7 | 873.1 | 53.9 | 874.0 | 5.71x | `recompute_bound` |
| 64K | `MLA-FP16` | RAM | 4.61 | 4992.7 | 872.0 | 15.1 | 872.2 | 5.72x | `recompute_bound` |
| 64K | `MLA-FP8-E4M3` | RAM | 2.33 | 4992.7 | 872.0 | 7.7 | 872.1 | 5.73x | `recompute_bound` |
| 64K | `GQA-FP16` | NVME | 16.37 | 4992.7 | 873.1 | 1705.7 | 1720.0 | 2.90x | `io_bound` |
| 64K | `MLA-FP16` | NVME | 4.61 | 4992.7 | 872.0 | 479.7 | 879.8 | 5.67x | `recompute_bound` |
| 64K | `MLA-FP8-E4M3` | NVME | 2.33 | 4992.7 | 872.0 | 243.2 | 875.9 | 5.70x | `recompute_bound` |

#### 5. NVMe I/O-Bound -> Recompute-Bound Crossover (analytical simulation, not hardware measurement)

`NVMe = 12 GB/s` raw (`9.6 GB/s` effective). `Check KV-Proj ms*` reports `latent (decompressed)` check-layer projection time. `Crossover r*` is the recompute ratio where compute equals NVMe fetch (above `r*`, pipelining hides NVMe I/O); `BW*` is the raw storage bandwidth required to hide fetch behind `r=15%` recompute.

| Ctx | Scheme | KV GB* | NVMe Fetch ms* | Check KV-Proj ms* | r=5% ms (bound)* | r=10% ms (bound)* | r=15% ms (bound)* | r=25% ms (bound)* | Crossover r* | BW* @15% (GB/s)* |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16K | `GQA-FP16` | 4.09 | 426.4 | 0.4 (0.4) | 427.5 (IO) | 428.1 (IO) | 428.6 (IO) | 429.6 (IO) | 61.9% | 38.9 |
| 16K | `MLA-FP16` | 1.15 | 119.9 | 0.1 (0.6) | 121.1 (IO) | 121.6 (IO) | 133.2 (COMP) | 196.1 (COMP) | 13.2% | 11.0 |
| 16K | `MLA-FP8-E4M3` | 0.58 | 60.8 | 0.1 (0.6) | 69.4 (COMP) | 100.8 (COMP) | 132.3 (COMP) | 195.1 (COMP) | 3.8% | 5.6 |
| 24K | `GQA-FP16` | 6.14 | 639.6 | 0.6 (0.6) | 641.4 (IO) | 642.3 (IO) | 643.1 (IO) | 644.9 (IO) | 54.0% | 35.8 |
| 24K | `MLA-FP16` | 1.73 | 179.9 | 0.2 (0.9) | 181.6 (IO) | 182.5 (IO) | 217.1 (COMP) | 326.0 (COMP) | 11.9% | 10.1 |
| 24K | `MLA-FP8-E4M3` | 0.88 | 91.2 | 0.2 (0.9) | 106.8 (COMP) | 161.2 (COMP) | 215.7 (COMP) | 324.6 (COMP) | 3.7% | 5.1 |
| 64K | `GQA-FP16` | 16.37 | 1705.7 | 1.6 (1.6) | 1712.0 (IO) | 1716.0 (IO) | 1720.0 (IO) | 1727.9 (IO) | 32.2% | 23.4 |
| 64K | `MLA-FP16` | 4.61 | 479.7 | 0.5 (2.3) | 486.1 (IO) | 637.4 (COMP) | 879.8 (COMP) | 1364.7 (COMP) | 6.9% | 6.6 |
| 64K | `MLA-FP8-E4M3` | 2.33 | 243.2 | 0.5 (2.3) | 391.1 (COMP) | 633.5 (COMP) | 875.9 (COMP) | 1360.8 (COMP) | 2.0% | 3.3 |

> **Note**: Columns marked `*` are **analytical simulation, not hardware measurement**. Assumes 100% cache hit, ignores gather/scatter/kernel-launch overhead, and omits absorption FLOP differences during partial prefill.

## 4. Key Takeaways

1. **Rotating `c_kv` is catastrophic; `k_r`-only re-RoPE is exact at L0:** Re-aligning only `k_r` drops `naive` Query Rel L2 by `71.5%` (`0.01770 -> 0.00504`) and Final-KV Rel L2 by `84.0%` (`0.52882 -> 0.08465`), restoring exact `L0=0.000000` deviation in both latent and decompressed spaces. Rotating `c_kv` alongside `k_r` (`both_corrupt`) inflates Query Rel L2 `7.91x` vs. `k_r`-only (`2.25x` worse than skipping re-RoPE altogether) and drives `Final-c_kv Rel L2` to `0.88196`.
2. **Latent-space HKVD tracks decompressed-KV HKVD almost identically at `5.06x` lower check-layer FLOPs:** At `r=15%` (`docB+docC` only, excluding exact-prefix `docA`), Spearman rank correlation is `0.9747` (`l1`/`latent_sum`), `0.9889` (`l1`/`latent_concat`), and `0.9923` (`l2`/`latent_sum`), with `93.1%–94.3%` top-15% token overlap. Against Random (`15%`), HKVD-Latent cuts Query Rel L2 by `30.5%` (`0.00456 -> 0.00317`), Final-KV Rel L2 by `42.9%` (`0.07998 -> 0.04567`), and Final-`c_kv` Rel L2 by `42.4%` (`0.08088 -> 0.04656`).
3. **Free L1 latent reuse pays for FP8 quantization noise:** Reusing already-projected L1 `(c_kv, k_r)` cuts Query Rel L2 by `10.1%` at `r=15%` (`0.00317 -> 0.00285`) with zero extra FLOPs. On FP8-quantized latent caches (`r=15%`), `E4M3` outperforms `E5M2` (`0.00335` vs. `0.00406` Query Rel L2; `0.9328` vs. `0.8929` Spearman rho), keeping `k_r` in FP16 cuts `E4M3` Final-KV Rel L2 from `0.05054 -> 0.04766` and lifts rho to `0.9542`, and `E4M3 + free L1` reaches `0.00305` Query Rel L2.
4. **MLA + FP8 flips sparse-MoE NVMe CacheBlend from I/O-bound to recompute-bound (analytical simulation):** For a `16B`-active FP8 MoE prefill roofline on H200 (`NVMe = 12 GB/s` raw, `9.6 GB/s` effective), `GQA-FP16` at `r=15%` stays severely **NVMe I/O-bound** at every context (`643.1 ms` vs. `214.6 ms` HBM at `24K`, `3.00x` slower; crossover `r* = 32.2%–61.9%`, requiring `23.4–38.9 GB/s` raw storage BW). Compressing to `MLA-FP16` (`3.56x` smaller fetch) flips `16K/24K/64K` to **recompute-bound** at `r=15%` (`r* = 6.9%–13.2%`). Stacking `MLA-FP8-E4M3` (`7.01x` smaller fetch) drops crossover `r*` to **`2.0%–3.8%`** (`BW* = 3.3–5.6 GB/s`), making cold NVMe pipelined TTFT within **`0.4%–0.7%`** of HBM-resident KV at `24K–64K` (`215.7 ms` vs. `214.2 ms`, `875.9 ms` vs. `872.0 ms`).
