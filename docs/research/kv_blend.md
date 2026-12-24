# Non-Prefix KV Cache Reuse: CacheBlend, LMCache, EPIC, and Prompt Cache

> **Note on evidence**: Section 3a reports **actual CPU PyTorch measurements** on a 4-layer causal Transformer (`d_model=64`, `n_heads=4`, `src/inference_frontier/kv_blend.py`). Section 3b reports **analytical simulation, not hardware measurement**, using hardware and model presets from `src/inference_frontier/hw_sim.py`. Paper numbers in Section 2 are quoted strictly from the cited arXiv abstracts.

## 1. Problem & Technique

Standard prefix caching (e.g., vLLM PagedAttention prefix sharing, SGLang RadixAttention) only reuses KV tensors when two requests share an exact leading token sequence `[docA, ...]`. Multi-document RAG, multi-hop QA, and agentic tool prompts routinely recombine the same documents in different orders (`[docA, docB, docC, query]` vs. `[docC, docA, docD, query]`). Without cross-chunk recomputation, independently precomputed KV caches fail for two distinct reasons:

1. **Positional misalignment**: a document encoded standalone at local positions `[0, ..., L-1]` carries the wrong RoPE phase when placed at global offset `offset`. Because RoPE is a 2D rotation group homomorphism, $R(\text{dst})x = R(\text{dst} - \text{src})\bigl(R(\text{src})x\bigr)$, re-aligning cached keys to their new positions is exact up to floating-point rounding (`realign_rope()` reusing `apply_rope()` from `src/inference_frontier/mla_kv.py`). Note that production systems such as LMCache (`lmcache/v1/multiprocess/modules/blend/rope.py`) must additionally track per-group rotation windows so MLA latent content dimensions and non-packed quantized rows are never rotated.
2. **Missing cross-chunk attention**: even after exact RoPE re-alignment, token-wise projections at layer 0 are exact (`L0` KV deviation is `0.000000`), but layer-0 attention allows `docB`, `docC`, and `query` to attend to preceding chunks. Their hidden states change, so their K/V tensors diverge starting at **layer 1**.

**CacheBlend-style selective recomputation** resolves cross-attention drift without paying full $O(N^2)$ prefill:
- Run layer 0 using exact re-RoPE'd cached `K_0, V_0` (recomputing only `Q`, attention, `O`, and MLP, plus `query` KV).
- At `check_layer=1`, project fresh `K_1, V_1` for cached context tokens and score each token's **High-KV-Deviation (HKVD)**: $\Delta_{\text{kv}}(j) = \text{mean}\bigl(|K_1^{\text{new}}[j] - K_1^{\text{cached}}[j]| + |V_1^{\text{new}}[j] - V_1^{\text{cached}}[j]|\bigr)$.
- Select the top-$r\%$ context tokens (`S`) plus all uncached `query` tokens; for remaining layers, recompute `Q, K, V`, causal attention against the blended KV cache, and MLP only for `S ∪ query`.
- Pipeline layer $i+1$'s KV fetch from slower storage (RAM/NVMe) with layer $i$'s partial prefill compute:
  $$\mathrm{TTFT}_{\text{pipe}} = t_{\text{fetch}}^{(1)} + t_{\text{comp}}^{(1)} + (L-1)\max\!\left(t_{\text{fetch}}^{(1)},\, t_{\text{comp}}^{(1)}\right).$$

**Production context (LMCache)**: LMCache (`lmcache/v1/multiprocess/modules/blend/`) implements cross-request blend indexing, token-range matching, re-RoPE state management, and tiered GPU/CPU/SSD/remote retrieval outside the inference engine process so non-prefix KV survives engine restarts and scales beyond HBM capacity.

## 2. Cited Prior Work

| Work | Venue / ID | Core Mechanism | Reported Results (from arXiv abstract) |
|---|---|---|---|
| **Prompt Cache** — Gim et al. | MLSys 2024, [arXiv:2311.04934](https://arxiv.org/abs/2311.04934) | Schema-defined reusable *prompt modules* ensuring positional accuracy across overlapping text segments | 8x (GPU) to 60x (CPU) TTFT reduction with maintained output accuracy |
| **CacheBlend** — Yao et al. | EuroSys 2025, pp. 94-109, [arXiv:2405.16444](https://arxiv.org/abs/2405.16444) | Position-independent chunk fusion via HKVD selective recompute + layer-wise KV-fetch/compute pipelining | 2.2-3.3x TTFT reduction and 2.8-5x throughput increase vs. full recompute (3 LLMs, 4 datasets) |
| **EPIC** — Hu et al. | [arXiv:2410.15332](https://arxiv.org/abs/2410.15332) | Formalizes Position-Independent Caching (PIC); *LegoLink* recomputes only $k \le 32$ leading tokens of each non-first chunk to fix spurious attention sinks | Up to 8x TTFT and 7x throughput improvements over existing systems with negligible/no accuracy loss |
| **LMCache** — Liu et al. | [arXiv:2510.09665](https://arxiv.org/abs/2510.09665) | Standalone tiered KV cache layer (GPU/CPU/storage/network) with batched movement, compute/I/O pipelining, engine connectors, and P/D transfer | Up to 15x throughput improvement combining LMCache with vLLM (multi-round QA and doc analysis) |

## 3. Benchmark Results

Reproduce with:
```bash
OMP_NUM_THREADS=1 PYTHONPATH=src .venv/bin/python -c "from inference_frontier.kv_blend import run_benchmark; print(run_benchmark())"
```

### 3a. Real CPU PyTorch Attention Accuracy (4 layers, d=64, 4 heads)

Workload: `[docA(64), docB(64), docC(64), query(16)]` (`N_ctx=192`, `N_q=16`), averaged over 3 seeds (`[0, 1, 2]`), `deviation_metric='l1'`, `check_layer=1`, `update_check_layer_all=False` (strict KV-update budget parity with `random` and `boundary`). Structured RAG inputs inject 3 shared entity vectors across chunks. Final-KV metrics compare the full `(K, V)` cache at the last layer apples-to-apples across every strategy.

| Strategy | Recomp % | Query Cos Sim | Query Max Abs Err | Query Rel L2 Err | Final-Attn Q Cos | Final-Attn Q Rel L2 | Final-KV Cos Sim | Final-KV Rel L2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Full recompute (exact) | 100% | 1.00000 | 0.00000 | 0.00000 | 1.00000 | 0.00000 | 1.00000 | 0.00000 |
| Naive concat (no re-RoPE) | 0% | 0.99741 | 0.29649 | 0.06822 | 0.79618 | 0.62647 | 0.70892 | 0.76495 |
| Naive concat (re-RoPE, 0%) | 0% | 0.99972 | 0.08991 | 0.02256 | 0.95192 | 0.30135 | 0.98725 | 0.15598 |
| Random (5%) | 5% | 0.99974 | 0.08814 | 0.02178 | 0.95552 | 0.29036 | 0.98766 | 0.15325 |
| Random (10%) | 10% | 0.99976 | 0.08461 | 0.02078 | 0.95927 | 0.27902 | 0.98833 | 0.14900 |
| Random (15%) | 15% | 0.99978 | 0.08317 | 0.01998 | 0.96177 | 0.27121 | 0.98874 | 0.14637 |
| Random (25%) | 25% | 0.99982 | 0.07708 | 0.01804 | 0.96864 | 0.24689 | 0.98995 | 0.13782 |
| Boundary/EPIC (5%) | 5% | 0.99980 | 0.07502 | 0.01897 | 0.96647 | 0.25025 | 0.99188 | 0.12484 |
| Boundary/EPIC (10%) | 10% | 0.99984 | 0.06760 | 0.01663 | 0.97348 | 0.21940 | 0.99357 | 0.11073 |
| Boundary/EPIC (15%) | 15% | 0.99988 | 0.05839 | 0.01450 | 0.98009 | 0.19151 | 0.99508 | 0.09743 |
| Boundary/EPIC (25%) | 25% | 0.99992 | 0.04600 | 0.01178 | 0.98708 | 0.15617 | 0.99666 | 0.08064 |
| CacheBlend HKVD (5%) | 5% | 0.99980 | 0.07342 | 0.01905 | 0.96632 | 0.25110 | 0.99194 | 0.12455 |
| CacheBlend HKVD (10%) | 10% | 0.99985 | 0.06449 | 0.01634 | 0.97428 | 0.21666 | 0.99375 | 0.10901 |
| CacheBlend HKVD (15%) | 15% | 0.99988 | 0.05631 | 0.01462 | 0.97930 | 0.19501 | 0.99497 | 0.09818 |
| CacheBlend HKVD (25%) | 25% | 0.99992 | 0.04801 | 0.01178 | 0.98694 | 0.15670 | 0.99650 | 0.08179 |

- Mean standalone-vs-full L1 KV deviation per layer (after RoPE re-alignment): `L0=0.000000, L1=0.081002, L2=0.116290, L3=0.146507`.
- At 15% budget, HKVD selects mean `docA/docB/docC` split = `0.0/13.7/15.3` tokens (0 from exact-prefix `docA`), with **85.1% overlap** with EPIC/Boundary leading tokens.

**Check-layer free-KV-update ablation** (real CPU PyTorch; reusing the L1 K/V already projected to score HKVD adds zero FLOPs):

| Strategy | Recomp % | Query Cos Sim | Query Max Abs Err | Query Rel L2 Err | Final-Attn Q Cos | Final-KV Rel L2 |
|---|---:|---:|---:|---:|---:|---:|
| HKVD + free L1 KV update | 5% | 0.99982 | 0.06746 | 0.01797 | 0.96655 | 0.12454 |
| HKVD + free L1 KV update | 10% | 0.99986 | 0.05714 | 0.01537 | 0.97448 | 0.10900 |
| HKVD + free L1 KV update | 15% | 0.99989 | 0.05082 | 0.01378 | 0.97947 | 0.09818 |
| HKVD + free L1 KV update | 25% | 0.99993 | 0.04336 | 0.01108 | 0.98704 | 0.08178 |

**Key empirical observations** (even on an untrained 4-layer model):
- RoPE re-alignment alone drops `naive` Query Rel L2 error from `0.06822` to `0.02256` (-67%) and Final-KV Rel L2 from `0.76495` to `0.15598` (-80%).
- At 15% recompute, CacheBlend HKVD lowers Query Rel L2 by 27% vs. Random (`0.01462` vs. `0.01998`), Final-KV Rel L2 by 33% (`0.09818` vs. `0.14637`), and lifts Final-Attn Q Cos from `0.96177` to `0.97930`. Free L1 KV reuse pushes 15% Query Rel L2 down further to `0.01378`.
- **HKVD spontaneously recovers EPIC/LegoLink**: 85.1% of HKVD's 15% budget lands on the initial tokens of `docB` and `docC` (which jump from attending to 1-few local tokens to attending to 64-128+ foreign tokens). Caveat: real pretrained LLMs also exhibit semantic cross-doc entity spikes that HKVD captures dynamically whereas static boundary selection may miss.

### 3b. Analytical TTFT Speedup (analytical simulation, not hardware measurement)

Model: `llama3_70b` (FP8, `80` layers, `70.6 GB` weights, `160 KiB/tok` KV) on `h200` (141 GB HBM @ `4800 GB/s`, RAM `380 GB/s`, NVMe `12 GB/s`, FP8 `1979 TFLOPS`; `COMPUTE_EFFICIENCY=0.6`, `MEMORY_EFFICIENCY=0.8`). Prompt: `N_ctx=24576` cached (3 x 8192-token docs, `4.03 GB` KV) + `N_q=512` query (`N=25088`, `74.7 GB` total — fits in H200 HBM), `B=1`.

| Tier | Recomp % | Check OH | Full TTFT (ms) | Compute (ms) | Fetch (ms) | Serial TTFT (ms) | Serial Spd | Pipe TTFT (ms) | Pipe Spd | Hidden |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| HBM | 0% | no | 3678.1 | 89.0 | 0.0 | 89.0 | 41.35x | 89.0 | 41.35x | n/a |
| HBM | 5% | yes | 3678.1 | 311.7 | 0.0 | 311.7 | 11.80x | 311.7 | 11.80x | n/a |
| HBM | 10% | yes | 3678.1 | 488.9 | 0.0 | 488.9 | 7.52x | 488.9 | 7.52x | n/a |
| HBM | 15% | yes | 3678.1 | 666.2 | 0.0 | 666.2 | 5.52x | 666.2 | 5.52x | n/a |
| HBM | 25% | yes | 3678.1 | 1020.6 | 0.0 | 1020.6 | 3.60x | 1020.6 | 3.60x | n/a |
| RAM | 0% | no | 3678.1 | 89.0 | 13.2 | 102.2 | 35.99x | 89.1 | 41.27x | fetch |
| RAM | 5% | yes | 3678.1 | 311.7 | 13.2 | 325.0 | 11.32x | 311.9 | 11.79x | fetch |
| RAM | 10% | yes | 3678.1 | 488.9 | 13.2 | 502.2 | 7.32x | 489.1 | 7.52x | fetch |
| RAM | 15% | yes | 3678.1 | 666.2 | 13.2 | 679.4 | 5.41x | 666.3 | 5.52x | fetch |
| RAM | 25% | yes | 3678.1 | 1020.6 | 13.2 | 1033.8 | 3.56x | 1020.8 | 3.60x | fetch |
| NVME | 0% | no | 3678.1 | 89.0 | 419.4 | 508.4 | 7.23x | 420.5 | 8.75x | compute |
| NVME | 5% | yes | 3678.1 | 311.7 | 419.4 | 731.2 | 5.03x | 423.3 | 8.69x | compute |
| NVME | 10% | yes | 3678.1 | 488.9 | 419.4 | 908.4 | 4.05x | 494.2 | 7.44x | fetch |
| NVME | 15% | yes | 3678.1 | 666.2 | 419.4 | 1085.6 | 3.39x | 671.4 | 5.48x | fetch |
| NVME | 25% | yes | 3678.1 | 1020.6 | 419.4 | 1440.0 | 2.55x | 1025.8 | 3.59x | fetch |

**Why analytical speedup at 15% (`5.48x`) exceeds CacheBlend's reported `2.2-3.3x`**: our roofline assumes 100% cache hit on `N_ctx=24576`, zero hash-lookup/gather/scatter kernel overhead, and `B=1` ideal efficiency. Note also that `ram_bw_gbs=380 GB/s` from `hw_sim.py` represents host DDR5 bandwidth; discrete PCIe Gen5 x16 hosts see lower ~50-64 GB/s CPU-to-GPU copy bandwidth (`62.9-80.5 ms` for `4.03 GB`, still completely hidden behind `r >= 5%` compute).

## 4. Cost & Deployment Implications

1. **Compute vs. storage crossover**: Storing `4.03 GB` of FP8 KV per 24.5K-token corpus in NVMe costs pennies compared to keeping it pinned in HBM (a 141 GB H200 holds only `~17` such corpora after 70.6 GB weights). Because pipelined NVMe fetch (`419.4 ms`) is completely hidden behind `r >= 10%` selective recompute (`488.9-1020.6 ms`), cold SSD tiers deliver virtually the same TTFT as HBM-resident KV (`671.4 ms` vs. `666.2 ms` at `r=15%`).
2. **Prefill GPU fleet sizing**: Cutting per-request prefill FLOPs by ~5.5x (analytical) or 2.8-5x throughput (CacheBlend paper) shrinks the prefill-worker share in disaggregated P/D deployments (e.g., LMCache + vLLM/Mooncake/Dynamo) whenever retrieved chunks recur across queries.
3. **Amortization break-even**: Each chunk still pays a 1x isolated prefill to populate the cache (plus storage write/eviction cost). Workloads with low document reuse (< 2-3 reads per write) or rapidly mutated documents should bypass blending and fall back to standard prefix caching.
4. **Static vs. dynamic selector trade-off**: EPIC/LegoLink avoids the layer-0 full-pass and layer-1 `K,V` check overhead (`38.8 ms` saved at `N=25088`, `r=15%` — `5.8%` of the `666.2 ms` compute time from `estimate_blend_ttft`), making it attractive for latency-sensitive templates, while HKVD provides content-adaptive protection on multi-hop or cross-checkpoint reuse where boundary tokens alone may miss salient entities.
