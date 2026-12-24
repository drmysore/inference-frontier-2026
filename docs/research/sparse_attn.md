# Sparse Attention for Long-Context Decode: NSA, DSA Lightning Indexer, and Cost Model

Reference implementation: [`src/inference_frontier/sparse_attn.py`](../../src/inference_frontier/sparse_attn.py)  
Tests: [`tests/test_sparse_attn.py`](../../tests/test_sparse_attn.py)

## 1. Techniques & Primary Sources

Dense causal attention reads every cached KV token at every decode step (`O(L)` HBM traffic per token, `O(L^2)` prefill FLOPs). Four paradigms address this bottleneck along different axes:

| Approach | Citation | Stage / Training | Selection Granularity | Core Mechanism |
|---|---|---|---|---|
| **MInference 1.0** | Jiang et al., [arXiv:2407.02490v2](https://arxiv.org/abs/2407.02490) (NeurIPS 2024 Spotlight) | Prefill, training-free | Head-specific patterns (`A-shape`, `Vertical-Slash`, `Block-Sparse`) | Offline per-head pattern search + dynamic sparse index construction; reports up to 10× prefill speedup on A100 at 1M-token prompts. |
| **Quest** | Tang et al., [arXiv:2406.10774v2](https://arxiv.org/abs/2406.10774) (ICML 2024) | Decode, training-free | KV cache pages | Stores per-page min/max key bounds; scores pages against the current query and loads only top-K critical pages. Conclusion reports up to 7.03× self-attention speedup / 2.23× end-to-end decode latency reduction (note: the arXiv abstract swaps those two figures). |
| **NSA (Native Sparse Attention)** | Yuan et al., [arXiv:2502.11089v2](https://arxiv.org/abs/2502.11089) (Feb 2025) | Prefill + decode, end-to-end trained | Block-level (`l=32`, stride `d=16`, select block `l'=64`, `n=16`, window `w=512`) | Three parallel branches combined via learned per-head sigmoid gates: (1) block compression, (2) fine-grained block selection driven by GQA-aggregated compression scores, and (3) local sliding window. |
| **DSA (DeepSeek Sparse Attention)** | DeepSeek-AI, [arXiv:2512.02556v1](https://arxiv.org/abs/2512.02556) (Dec 2025) | Prefill + decode, two-stage continued training | Token-level (`k=2048`) | Dedicated MQA **lightning indexer** scores all causal keys cheaply (`I_{t,s} = sum_{j=1}^{H_I} w_{t,j} ReLU(q^I_{t,j} · k^I_s)`), typically in FP8; main MLA attention reads only the top-`k` raw KV entries. Two-stage training: dense warm-up (KL alignment to head-summed attention) followed by sparse training with top-`k`. |

**Why block-level NSA and token-level DSA behave differently:**
- **NSA** guarantees contiguous block loads aligned with GPU tensor-core tiling and achieves `O(L / d + n·l' + w)` decode KV reads, bounded asymptotically by compression stride `1/d` (`1/16 = 6.25%` of dense at `d=16`). However, repurposing block-compressed attention scores blurs isolated single-token needles inside a block.
- **DSA** preserves token-level selectivity with a separate low-precision MQA indexer (`k_s^I` shared across `H_I` indexer heads; production DeepSeek-V3.2 671B / SGLang allocation uses `H_I=64, d_I=128, k=2048`, storing 656 B/tok/layer for FP8 MLA latent + BF16 RoPE + block scales and 132 B/tok/layer for the FP8 MQA indexer key + scale). Its indexer still scans all `L` prefix keys linearly during decode, capping KV-read reduction asymptotically at `b_main / b_idx` (`656 / 132 ≈ 4.97×` on MLA FP8, versus `2048 / 132 ≈ 15.52×` on Llama-3 70B GQA-8 FP8).

### Toy CPU Proxy Caveats

`src/inference_frontier/sparse_attn.py` runs without trained checkpoints on CPU PyTorch (`1` thread):
- **NSA proxy** uses mean-pooled block compression (`block_size=16, compress_stride=16, select_block_size=16, window=16`, excluding the window from selection so raw KV budget is `window + n_sel*16`) and normalized log-sum-exp (`lse_gated`) branch weighting instead of learned MLPs and sigmoid gates.
- **DSA proxy** uses a deterministic Johnson-Lindenstrauss projection (`d_head=64 -> d_index=32`, uniform `w_{t,j}=1/H_I`, ReLU head-sum, shared MQA key) as an untrained proxy for a KL-warmed-up lightning indexer.

## 2. Actual CPU Benchmark Output

Command:
```bash
OMP_NUM_THREADS=1 PYTHONPATH=src .venv/bin/python -c "from inference_frontier.sparse_attn import run_benchmark; print(run_benchmark())"
```
Environment: `Python 3.12.16`, `PyTorch 2.16.0+cpu`, CPU-only, 1 thread.

### 2.1 Real CPU PyTorch Sparse Attention Recall vs. Dense Causal Softmax

Config: `H_q=4`, `H_kv=1` (MQA), `d_head=64`, `d_index=32` (JL proxy), `nsa_block=16`, `num_sinks=4`, 5 seeds/cell (same seeds across budgets per `(L, trial)`).

| Task | L | Budget | Method | Raw KV | Cmp | Idx | Cos Sim | Mass Recall | Max Abs Err | Needle Hit |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| single_needle | 512 | 32 | Sliding+Sink | 32 | 0 | 0 | 0.1424 | 0.1612 | 0.3114 | 0.00 |
| single_needle | 512 | 32 | NSA-style | 32 | 31 | 0 | 0.1431 | 0.1613 | 0.3108 | 0.00 |
| single_needle | 512 | 32 | DSA-indexer | 32 | 0 | 512 | 0.9988 | 0.9316 | 0.0242 | 1.00 |
| single_needle | 512 | 64 | Sliding+Sink | 64 | 0 | 0 | 0.1425 | 0.1642 | 0.3094 | 0.00 |
| single_needle | 512 | 64 | NSA-style | 64 | 31 | 0 | 0.6418 | 0.6465 | 0.1239 | 0.60 |
| single_needle | 512 | 64 | DSA-indexer | 64 | 0 | 512 | 0.9995 | 0.9548 | 0.0140 | 1.00 |
| single_needle | 512 | 128 | Sliding+Sink | 128 | 0 | 0 | 0.1425 | 0.1691 | 0.3065 | 0.00 |
| single_needle | 512 | 128 | NSA-style | 128 | 31 | 0 | 1.0000 | 0.9713 | 0.0073 | 1.00 |
| single_needle | 512 | 128 | DSA-indexer | 128 | 0 | 512 | 1.0000 | 0.9773 | 0.0061 | 1.00 |
| single_needle | 512 | 256 | Sliding+Sink | 256 | 0 | 0 | 0.1429 | 0.1799 | 0.3013 | 0.00 |
| single_needle | 512 | 256 | NSA-style | 256 | 31 | 0 | 1.0000 | 0.9841 | 0.0042 | 1.00 |
| single_needle | 512 | 256 | DSA-indexer | 256 | 0 | 512 | 1.0000 | 0.9884 | 0.0029 | 1.00 |
| single_needle | 1024 | 32 | Sliding+Sink | 32 | 0 | 0 | 0.1594 | 0.1567 | 0.2816 | 0.00 |
| single_needle | 1024 | 32 | NSA-style | 32 | 63 | 0 | 0.1588 | 0.1564 | 0.2810 | 0.00 |
| single_needle | 1024 | 32 | DSA-indexer | 32 | 0 | 1024 | 0.9999 | 0.9228 | 0.0207 | 1.00 |
| single_needle | 1024 | 64 | Sliding+Sink | 64 | 0 | 0 | 0.1585 | 0.1591 | 0.2809 | 0.00 |
| single_needle | 1024 | 64 | NSA-style | 64 | 63 | 0 | 0.5082 | 0.4659 | 0.1781 | 0.40 |
| single_needle | 1024 | 64 | DSA-indexer | 64 | 0 | 1024 | 1.0000 | 0.9347 | 0.0174 | 1.00 |
| single_needle | 1024 | 128 | Sliding+Sink | 128 | 0 | 0 | 0.1608 | 0.1641 | 0.2782 | 0.00 |
| single_needle | 1024 | 128 | NSA-style | 128 | 63 | 0 | 0.5084 | 0.4767 | 0.1726 | 0.40 |
| single_needle | 1024 | 128 | DSA-indexer | 128 | 0 | 1024 | 1.0000 | 0.9494 | 0.0135 | 1.00 |
| single_needle | 1024 | 256 | Sliding+Sink | 256 | 0 | 0 | 0.1585 | 0.1770 | 0.2756 | 0.00 |
| single_needle | 1024 | 256 | NSA-style | 256 | 63 | 0 | 0.6737 | 0.6427 | 0.1128 | 0.60 |
| single_needle | 1024 | 256 | DSA-indexer | 256 | 0 | 1024 | 1.0000 | 0.9671 | 0.0084 | 1.00 |
| single_needle | 2048 | 32 | Sliding+Sink | 32 | 0 | 0 | 0.1314 | 0.1421 | 0.3008 | 0.00 |
| single_needle | 2048 | 32 | NSA-style | 32 | 127 | 0 | 0.1309 | 0.1423 | 0.2994 | 0.00 |
| single_needle | 2048 | 32 | DSA-indexer | 32 | 0 | 2048 | 0.9990 | 0.8342 | 0.0494 | 1.00 |
| single_needle | 2048 | 64 | Sliding+Sink | 64 | 0 | 0 | 0.1318 | 0.1443 | 0.3002 | 0.00 |
| single_needle | 2048 | 64 | NSA-style | 64 | 127 | 0 | 0.3085 | 0.2878 | 0.2581 | 0.20 |
| single_needle | 2048 | 64 | DSA-indexer | 64 | 0 | 2048 | 0.9999 | 0.8663 | 0.0361 | 1.00 |
| single_needle | 2048 | 128 | Sliding+Sink | 128 | 0 | 0 | 0.1294 | 0.1494 | 0.2976 | 0.00 |
| single_needle | 2048 | 128 | NSA-style | 128 | 127 | 0 | 0.4900 | 0.4413 | 0.1920 | 0.40 |
| single_needle | 2048 | 128 | DSA-indexer | 128 | 0 | 2048 | 0.9999 | 0.8806 | 0.0315 | 1.00 |
| single_needle | 2048 | 256 | Sliding+Sink | 256 | 0 | 0 | 0.1297 | 0.1590 | 0.2940 | 0.00 |
| single_needle | 2048 | 256 | NSA-style | 256 | 127 | 0 | 0.6508 | 0.5965 | 0.1432 | 0.60 |
| single_needle | 2048 | 256 | DSA-indexer | 256 | 0 | 2048 | 1.0000 | 0.9026 | 0.0254 | 1.00 |
| multi_needle | 512 | 32 | Sliding+Sink | 32 | 0 | 0 | 0.1057 | 0.1596 | 0.3503 | 0.00 |
| multi_needle | 512 | 32 | NSA-style | 32 | 31 | 0 | 0.1058 | 0.1596 | 0.3496 | 0.00 |
| multi_needle | 512 | 32 | DSA-indexer | 32 | 0 | 512 | 0.3851 | 0.4034 | 0.3457 | 0.30 |
| multi_needle | 512 | 64 | Sliding+Sink | 64 | 0 | 0 | 0.1061 | 0.1620 | 0.3479 | 0.00 |
| multi_needle | 512 | 64 | NSA-style | 64 | 31 | 0 | 0.2846 | 0.3235 | 0.3398 | 0.20 |
| multi_needle | 512 | 64 | DSA-indexer | 64 | 0 | 512 | 0.7047 | 0.6878 | 0.3077 | 0.65 |
| multi_needle | 512 | 128 | Sliding+Sink | 128 | 0 | 0 | 0.1059 | 0.1681 | 0.3441 | 0.00 |
| multi_needle | 512 | 128 | NSA-style | 128 | 31 | 0 | 0.4512 | 0.4909 | 0.3308 | 0.40 |
| multi_needle | 512 | 128 | DSA-indexer | 128 | 0 | 512 | 0.9284 | 0.8948 | 0.1298 | 0.90 |
| multi_needle | 512 | 256 | Sliding+Sink | 256 | 0 | 0 | 0.5846 | 0.5776 | 0.3085 | 0.50 |
| multi_needle | 512 | 256 | NSA-style | 256 | 31 | 0 | 0.6240 | 0.6628 | 0.3125 | 0.60 |
| multi_needle | 512 | 256 | DSA-indexer | 256 | 0 | 512 | 1.0000 | 0.9872 | 0.0046 | 1.00 |
| multi_needle | 1024 | 32 | Sliding+Sink | 32 | 0 | 0 | 0.1190 | 0.1556 | 0.3261 | 0.00 |
| multi_needle | 1024 | 32 | NSA-style | 32 | 63 | 0 | 0.1190 | 0.1552 | 0.3247 | 0.00 |
| multi_needle | 1024 | 32 | DSA-indexer | 32 | 0 | 1024 | 0.3695 | 0.3879 | 0.3125 | 0.30 |
| multi_needle | 1024 | 64 | Sliding+Sink | 64 | 0 | 0 | 0.1188 | 0.1580 | 0.3255 | 0.00 |
| multi_needle | 1024 | 64 | NSA-style | 64 | 63 | 0 | 0.1648 | 0.1982 | 0.3212 | 0.05 |
| multi_needle | 1024 | 64 | DSA-indexer | 64 | 0 | 1024 | 0.5492 | 0.5467 | 0.3015 | 0.50 |
| multi_needle | 1024 | 128 | Sliding+Sink | 128 | 0 | 0 | 0.1187 | 0.1628 | 0.3236 | 0.00 |
| multi_needle | 1024 | 128 | NSA-style | 128 | 63 | 0 | 0.3298 | 0.3589 | 0.3158 | 0.25 |
| multi_needle | 1024 | 128 | DSA-indexer | 128 | 0 | 1024 | 0.7373 | 0.7120 | 0.2383 | 0.70 |
| multi_needle | 1024 | 256 | Sliding+Sink | 256 | 0 | 0 | 0.1184 | 0.1753 | 0.3160 | 0.00 |
| multi_needle | 1024 | 256 | NSA-style | 256 | 63 | 0 | 0.3849 | 0.4111 | 0.3092 | 0.30 |
| multi_needle | 1024 | 256 | DSA-indexer | 256 | 0 | 1024 | 1.0000 | 0.9578 | 0.0141 | 1.00 |
| multi_needle | 2048 | 32 | Sliding+Sink | 32 | 0 | 0 | 0.0967 | 0.1419 | 0.3324 | 0.00 |
| multi_needle | 2048 | 32 | NSA-style | 32 | 127 | 0 | 0.0958 | 0.1419 | 0.3317 | 0.00 |
| multi_needle | 2048 | 32 | DSA-indexer | 32 | 0 | 2048 | 0.1513 | 0.1833 | 0.3290 | 0.05 |
| multi_needle | 2048 | 64 | Sliding+Sink | 64 | 0 | 0 | 0.0966 | 0.1441 | 0.3304 | 0.00 |
| multi_needle | 2048 | 64 | NSA-style | 64 | 127 | 0 | 0.1491 | 0.1830 | 0.3275 | 0.05 |
| multi_needle | 2048 | 64 | DSA-indexer | 64 | 0 | 2048 | 0.1516 | 0.1915 | 0.3225 | 0.05 |
| multi_needle | 2048 | 128 | Sliding+Sink | 128 | 0 | 0 | 0.0968 | 0.1493 | 0.3264 | 0.00 |
| multi_needle | 2048 | 128 | NSA-style | 128 | 127 | 0 | 0.2959 | 0.2956 | 0.2971 | 0.20 |
| multi_needle | 2048 | 128 | DSA-indexer | 128 | 0 | 2048 | 0.3759 | 0.3802 | 0.2957 | 0.30 |
| multi_needle | 2048 | 256 | Sliding+Sink | 256 | 0 | 0 | 0.0973 | 0.1595 | 0.3196 | 0.00 |
| multi_needle | 2048 | 256 | NSA-style | 256 | 127 | 0 | 0.4241 | 0.4134 | 0.2848 | 0.35 |
| multi_needle | 2048 | 256 | DSA-indexer | 256 | 0 | 2048 | 0.6086 | 0.5728 | 0.2703 | 0.55 |

Key observations from the CPU runs:
- **Sliding+Sink** misses every distant needle outside its local window (`0.00` hit everywhere except `multi_needle, L=512, budget=256`, where 2 of 4 needles happen to lie within the 252-token window).
- **NSA mean-pool dilution**: At `budget=32` (`n_sel=1`), the 4 aligned sink tokens in block 0 dominate mean-pooled block scores over an isolated single-token needle (`1/16` dilution), yielding `0.00` needle hit. Increasing budget recovers needles monotonically (`0.60` at `L=2048, budget=256` on `single_needle`; `0.35` on `multi_needle`). Trained compression MLPs mitigate this dilution by preserving sharp token features.
- **DSA token-level selection**: At `single_needle, L=2048, budget=32` (`1.56%` of context), even the untrained JL proxy recovers `1.00` needle hit (`0.9990` cosine similarity, `0.8342` mass recall). On `multi_needle` with 4 orthogonal needles across 4 heads sharing one MQA key, JL variance at `d_index=32` degrades tight-budget recall (`0.05` hit at `L=2048, budget=32`; `0.55` at `budget=256`), illustrating why production DSA uses larger `d_I=128`, `H_I=64`, `k=2048`, and KL-warm-up training.

### 2.2 Analytical Decode KV-Bytes-Read & HBM-Bandwidth Time (GB200 vs. H200)

> **Disclaimer:** Analytical simulation, not hardware measurement. Derived from approximate published specs in `hw_sim.HARDWARE_PRESETS` (`GB200`: 8000 GB/s peak, 6400 GB/s effective; `H200`: 4800 GB/s peak, 3840 GB/s effective at `MEMORY_EFFICIENCY=0.80`). Represents a `B=1` KV-read-only lower bound (excludes weights, compute, kernel launch overhead, and random-gather coalescing penalties). `*` = resident KV cache alone exceeds single-GPU HBM capacity.

#### DeepSeek-V3.2-class MLA FP8 (61L, 656B KV + 132B idx)

| Context | Method | Cache (GB) | Read/Step (GB) | % of Dense | Reduction | GB200 HBM (ms) | H200 HBM (ms) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 8K | Dense (full) | 0.328 | 0.328 | 100.00% | 1.00x | 0.051 | 0.085 |
| 8K | Sliding+Sink (512+4) | 0.021 | 0.021 | 6.30% | 15.88x | 0.003 | 0.005 |
| 8K | NSA (d=16, l'=64, n=16, w=512) | 0.348 | 0.082 | 25.00% | 4.00x | 0.013 | 0.021 |
| 8K | DSA (top-2048 + 132B idx) | 0.394 | 0.148 | 45.12% | 2.22x | 0.023 | 0.039 |
| 32K | Dense (full) | 1.311 | 1.311 | 100.00% | 1.00x | 0.205 | 0.341 |
| 32K | Sliding+Sink (512+4) | 0.021 | 0.021 | 1.57% | 63.50x | 0.003 | 0.005 |
| 32K | NSA (d=16, l'=64, n=16, w=512) | 1.393 | 0.143 | 10.94% | 9.14x | 0.022 | 0.037 |
| 32K | DSA (top-2048 + 132B idx) | 1.575 | 0.346 | 26.37% | 3.79x | 0.054 | 0.090 |
| 128K | Dense (full) | 5.245 | 5.245 | 100.00% | 1.00x | 0.820 | 1.366 |
| 128K | Sliding+Sink (512+4) | 0.021 | 0.021 | 0.39% | 254.02x | 0.003 | 0.005 |
| 128K | NSA (d=16, l'=64, n=16, w=512) | 5.573 | 0.389 | 7.42% | 13.47x | 0.061 | 0.101 |
| 128K | DSA (top-2048 + 132B idx) | 6.300 | 1.137 | 21.68% | 4.61x | 0.178 | 0.296 |
| 1M | Dense (full) | 41.960 | 41.960 | 100.00% | 1.00x | 6.556 | 10.927 |
| 1M | Sliding+Sink (512+4) | 0.021 | 0.021 | 0.05% | 2032.12x | 0.003 | 0.005 |
| 1M | NSA (d=16, l'=64, n=16, w=512) | 44.582 | 2.684 | 6.40% | 15.63x | 0.419 | 0.699 |
| 1M | DSA (top-2048 + 132B idx) | 50.403 | 8.525 | 20.32% | 4.92x | 1.332 | 2.220 |

#### Llama-3 70B GQA-8 FP8 (80L, 2048B KV + 132B idx proxy)

| Context | Method | Cache (GB) | Read/Step (GB) | % of Dense | Reduction | GB200 HBM (ms) | H200 HBM (ms) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 8K | Dense (full) | 1.342 | 1.342 | 100.00% | 1.00x | 0.210 | 0.350 |
| 8K | Sliding+Sink (512+4) | 0.085 | 0.085 | 6.30% | 15.88x | 0.013 | 0.022 |
| 8K | NSA (d=16, l'=64, n=16, w=512) | 1.426 | 0.336 | 25.00% | 4.00x | 0.052 | 0.087 |
| 8K | DSA (top-2048 + 132B idx) | 1.429 | 0.422 | 31.45% | 3.18x | 0.066 | 0.110 |
| 32K | Dense (full) | 5.369 | 5.369 | 100.00% | 1.00x | 0.839 | 1.398 |
| 32K | Sliding+Sink (512+4) | 0.085 | 0.085 | 1.57% | 63.50x | 0.013 | 0.022 |
| 32K | NSA (d=16, l'=64, n=16, w=512) | 5.704 | 0.587 | 10.94% | 9.14x | 0.092 | 0.153 |
| 32K | DSA (top-2048 + 132B idx) | 5.715 | 0.682 | 12.70% | 7.88x | 0.106 | 0.177 |
| 128K | Dense (full) | 21.475 | 21.475 | 100.00% | 1.00x | 3.355 | 5.592 |
| 128K | Sliding+Sink (512+4) | 0.085 | 0.085 | 0.39% | 254.02x | 0.013 | 0.022 |
| 128K | NSA (d=16, l'=64, n=16, w=512) | 22.817 | 1.594 | 7.42% | 13.47x | 0.249 | 0.415 |
| 128K | DSA (top-2048 + 132B idx) | 22.859 | 1.720 | 8.01% | 12.49x | 0.269 | 0.448 |
| 1M | Dense (full) | 171.799* (OOM H200) | 171.799 | 100.00% | 1.00x | 26.844 | 44.739 |
| 1M | Sliding+Sink (512+4) | 0.085 | 0.085 | 0.05% | 2032.12x | 0.013 | 0.022 |
| 1M | NSA (d=16, l'=64, n=16, w=512) | 182.536* (OOM H200) | 10.989 | 6.40% | 15.63x | 1.717 | 2.862 |
| 1M | DSA (top-2048 + 132B idx) | 182.872* (OOM H200) | 11.409 | 6.64% | 15.06x | 1.783 | 2.971 |

## 3. Cost Implications & Follow-Up Proposals

1. **The indexer scan becomes the 1M-context floor on MLA models:** On tightly compressed MLA (`656 B/tok/layer`), DSA cuts 128K decode traffic `4.61×` (`5.245 → 1.137 GB`), saving `~1.07 ms/tok` on H200 (`~0.64 ms/tok` on GB200) even at `B=1` — and linearly more at high batch sizes. At `1M`, however, the `132 B/tok/layer` indexer scan caps DSA at `4.92×` (`8.525 GB`), vs. NSA's `15.63×` (`2.684 GB`). On wide GQA-8 (`2048 B/tok/layer`), the same indexer is only `6.4%` of dense KV, so DSA nearly matches NSA (`15.06×` vs `15.63×`).
2. **Capacity vs. bandwidth:** Neither NSA nor DSA shrinks the *resident* HBM KV cache (both keep full main KV plus `+6.25%` compressed blocks or `+6.4–20.1%` indexer keys). A `1M` Llama-3 70B GQA-8 FP8 KV cache (`171.8–182.9 GB`) still exceeds H200's 141 GB HBM even at `B=1` and before weights; sparse attention must be paired with MLA/latent compression, lower KV precision, or host-RAM/SSD KV offloading.
3. **Why random-gather latency matters:** Our lower-bound model excludes warp/cache-line coalescing penalties. Token-level DSA scatters reads across arbitrary 656 B positions, whereas block-level NSA reads contiguous `l'=64` token pages (`42 KB` on MLA FP8, `131 KB` on GQA-8 FP8).

### Follow-Up Proposals

- **Proposal 1 — Compressed + streaming top-`k` indexer cost model:** Extend `sparse_attn.py` to model key-compressed indexers (`m=4`, `CSA`-style as analyzed in [arXiv:2605.02568v1](https://arxiv.org/abs/2605.02568)) and cross-layer index reuse (`1/r` full-indexer layers) to quantify closing the `3.2×` 1M-context MLA gap between DSA and NSA.
- **Proposal 2 — Small-scale KL warm-up trainer & FP8 indexer quantization sweep:** Train a toy CPU `LightningIndexer` with DeepSeek-V3.2's two-stage KL loss (`D_KL(p || softmax(I))`) on a tiny multi-layer attention block and measure recall degradation under E4M3/INT8 indexer key quantization vs. BF16.
- **Proposal 3 — Contiguous page-aligned DSA vs. token-level DSA coalescing penalty:** Add a cache-line/DRAM-burst transaction efficiency term to `estimate_decode_kv_costs` comparing token-level gathers (656 B/token MLA) against Quest/NSA block gathers (64-token pages) across batch sizes `B ∈ {1, 8, 32, 64}`.
