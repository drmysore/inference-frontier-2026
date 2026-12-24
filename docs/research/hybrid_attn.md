# Linear-Attention / SSM Hybrid Architectures vs. Full Softmax Attention

> **Verification scope:** Section 3.1 reports **actual CPU PyTorch executions** (`torch 2.16.0+cpu`, `OMP_NUM_THREADS=1`, `torch.set_num_threads(1)`) from [hybrid_attn.py](file:///home/antigravity/drmysore/inference-frontier-2026/src/inference_frontier/hybrid_attn.py). Sections 3.2--3.5 are **analytical simulation, not hardware measurement**—no physical GPU runs were executed on this CPU-only VM.

## 1. Technique Overview

Pure softmax Transformers pay $O(L^2)$ prefill FLOPs, $O(L)$ KV-cache bytes per sequence, and $O(L)$ decode memory reads per token. Modern subquadratic sequence mixers replace the growing KV cache with a **fixed-size recurrent state** ($O(1)$ memory and $O(1)$ decode work per token), while **hybrid architectures** interleave recurrent layers with periodic full softmax-attention layers (typically 3:1 or 7:1) to recover exact long-context associative recall and in-context copying.

### 1.1 Gated DeltaNet (`arXiv:2412.06464`)

Gated DeltaNet combines Mamba-2's uniform dynamic decay gate $\alpha_t = \exp(g_t) \in (0, 1]$ ($g_t \le 0$) with DeltaNet's Householder-like error-correcting delta rule using write/erase rate $\beta_t \in (0, 1]$ and L2-normalized keys $k_t \in \mathbb{R}^{K}$:

$$S_t = \alpha_t S_{t-1}\bigl(I - \beta_t k_t k_t^\top\bigr) + \beta_t k_t v_t^\top = \alpha_t S_{t-1} + k_t \bigl(\beta_t (v_t - (\alpha_t S_{t-1})^\top k_t)\bigr)^\top, \qquad o_t = S_t^\top (\text{scale} \cdot q_t)$$

During **decode**, each head maintains a fixed matrix state $S_t \in \mathbb{R}^{K \times V}$ (typically FP32 for stability). During **prefill/training**, sequences are partitioned into chunks of length $C$ and computed in parallel via the WY representation (`fla/ops/gated_delta_rule/naive.py`):

$$T_c = \bigl(I + \text{strict\_tril}(\operatorname{diag}(\beta) K K^\top \odot \Gamma)\bigr)^{-1}, \qquad U_c = T_c V_\beta, \qquad W_c = T_c (K_\beta \odot e^{\gamma})$$

where $\gamma_i = \sum_{j \le i} g_j$ and $\Gamma_{ij} = \exp(\gamma_i - \gamma_j)$ for $i \ge j$ ($0$ for $i < j$). In our implementation, we mask the strict upper triangle to $-\infty$ before `.exp()` to avoid $\infty \cdot 0 = \text{NaN}$, solve $T_c U_c$ and $T_c W_c$ jointly with `torch.linalg.solve_triangular(..., upper=False, unitriangular=True)`, and zero-pad unaligned tails so both output and `final_state` remain exact.

### 1.2 Mamba-2 SSD, Titans Neural Memory, and Hybrid Ratios

- **Mamba-2 (`arXiv:2405.21060`):** Structured State Space Duality (SSD) links selective diagonal-decay SSMs to semiseparable masked attention, enabling tensor-core chunkwise algorithms and expanding state dimension from 16 to 128 (`fla/models/mamba2/configuration_mamba2.py`: `expand=2`, `head_dim=64`, `state_size=128`, `conv_kernel=4`).
- **Titans (`arXiv:2501.00663`):** Extends linear matrix memory to a deep test-time neural memory module updated with gradient-based "surprise" and momentum, paired with local sliding-window attention in three variants: **MAC** (Memory as Context), **MAG** (Memory as Gate), and **MAL** (Memory as Layer). Our analytical table models an illustrative MAC layer (2-layer MLP `d_mem=64`, 32 heads, weight + momentum FP32 buffers + `W=4096` local SWA GQA-8).
- **Hybrid ratios & asymptotic honesty:** As emphasized in Kimi Linear (`arXiv:2510.26692`) and Torsten Hoefler's August 2026 note, a 3:1 or 7:1 hybrid is **not** asymptotically $O(1)$ cache or $O(1)$ decode: keeping $1/4$ or $1/8$ global softmax layers cuts the linear KV slope by $4\times$ or $8\times$, leaving the complete model $O(L)$ in cache/decode and $O(L^2)$ in prefill.

## 2. Cited Sources & Verified Production Hybrid Layouts

| System / Paper | Source | Verified Mixer Schedule / Key Fact |
|---|---|---|
| **Gated DeltaNet** | Yang, Kautz, Hatamizadeh, [arXiv:2412.06464](https://arxiv.org/abs/2412.06464) (ICLR 2025) | Dynamic scalar decay + delta rule; chunkwise WY transform |
| **Mamba-2 (SSD)** | Dao & Gu, [arXiv:2405.21060](https://arxiv.org/abs/2405.21060) | State space duality; `d_state=128`; reported 2–8× faster than Mamba-1 |
| **Flash Linear Attention** | `fla-org/flash-linear-attention` (read-only inspection) | Reference `naive.py`, `GatedDeltaNetConfig`, `Mamba2Config` |
| **Titans** | Behrouz, Zhong, Mirrokni, [arXiv:2501.00663](https://arxiv.org/abs/2501.00663); `titans-pytorch` | Neural long-term memory + attention (MAC/MAG/MAL) |
| **Jamba / Jamba-1.5** | [arXiv:2403.19887](https://arxiv.org/abs/2403.19887), [arXiv:2408.12570](https://arxiv.org/abs/2408.12570) | Repeating 8-layer blocks with **1:7** attention-to-Mamba ratio |
| **Nemotron-H** | [arXiv:2504.03624](https://arxiv.org/abs/2504.03624) | ~8% total layers attention: 8B has 4 attn / 24 Mamba-2 / 24 FFN (1:6 mixer ratio); 56B has 10 attn / 54 Mamba-2 / 54 FFN |
| **Qwen3-Next** | Qwen blog (Sep 2025); FLA README | **3:1** Gated DeltaNet : Gated Attention (`Qwen3-Next-80B-A3B`, 48 layers) |
| **Kimi Linear** | [arXiv:2510.26692](https://arxiv.org/abs/2510.26692) (Oct 2025) | Layerwise **3:1** KDA : Full MLA (~75% KV-cache reduction vs. all-MLA) |

## 3. Reproducible Benchmark & Analytical Simulation Output

Generated by:

```bash
OMP_NUM_THREADS=1 .venv/bin/pytest tests/test_hybrid_attn.py -v
# ============================== 23 passed in 3.59s ==============================

OMP_NUM_THREADS=1 PYTHONPATH=src .venv/bin/python -c \
  "from inference_frontier.hybrid_attn import run_benchmark; print(run_benchmark())"
```

### 3.1 Executable CPU PyTorch Parity Check: Gated DeltaNet (`arXiv:2412.06464`)

Measured on CPU (`torch.set_num_threads(1)`, `B=2`, `H=4`, `d_k=d_v=64`, L2-normalized `q`/`k`, negative log-decay `g` in `[log(0.85), log(0.995)]`, `beta` in `[0.05, 0.95]`, non-zero initial state):

| Case | Dtype | Max \|Δout\| | Max \|Δstate\| | Rel L2 | Cosine Sim | Ref (ms) | Chunk/Handoff (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| fp32 multi-chunk (T=128, C=32) | `float32` | `5.96e-08` | `3.28e-07` | `2.41e-07` | `1.00000012` | 55.39 | 7.37 |
| fp32 single-chunk parallel (T=64, C=64) | `float32` | `6.71e-08` | `4.77e-07` | `2.76e-07` | `0.99999994` | 17.09 | 10.94 |
| fp32 unaligned tail (T=113, C=32) | `float32` | `4.47e-08` | `2.38e-07` | `2.38e-07` | `1.00000000` | 26.26 | 6.95 |
| fp64 multi-chunk (T=128, C=32) | `float64` | `8.33e-17` | `6.66e-16` | `4.63e-16` | `1.00000000` | 36.09 | 11.21 |
| prefill(99)+decode(29) | `float32` | `4.47e-08` | `1.19e-07` | `2.23e-07` | `1.00000000` | 25.75 | 12.67 |

*(Cosine similarity `1.00000012` reflects standard IEEE-754 float32 rounding in `dot / (||a|| ||b||)`.)*

### 3.2 Per-Sequence State + KV Cache Memory (analytical simulation, not hardware measurement)

Iso-depth 64-layer model (`d_model=5120`, `n_q=40`, `n_kv=8`, `head_dim=128`, BF16 KV = 2 B/elem, FP32 recurrent state = 4 B/elem, MLA `r=512 + d_r=64`, GDN `32×128×128`, Mamba-2 `expand=2, hdim=64, d_state=128`, decimal units `1 MB = 1e6 B`, `1 GB = 1e9 B`):

| Architecture | Fixed State | KV Slope (B/tok) | 4K | 16K | 64K | 128K | 512K | 1M |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Full GQA-8 (baseline) | 0.0 KB | 262,144 | 1.07 GB | 4.29 GB | 17.18 GB | 34.36 GB | 137.44 GB | 274.88 GB |
| Full MLA (r=512, d_r=64) | 0.0 KB | 73,728 | 302.0 MB | 1.21 GB | 4.83 GB | 9.66 GB | 38.65 GB | 77.31 GB |
| Pure Gated DeltaNet | 138.9 MB | 0 | 138.9 MB | 138.9 MB | 138.9 MB | 138.9 MB | 138.9 MB | 138.9 MB |
| Pure Mamba-2 SSD | 339.6 MB | 0 | 339.6 MB | 339.6 MB | 339.6 MB | 339.6 MB | 339.6 MB | 339.6 MB |
| Titans-style Mem+SWA-4K | 134.2 MB | 262,144 (cap 4K) | 1.21 GB | 1.21 GB | 1.21 GB | 1.21 GB | 1.21 GB | 1.21 GB |
| Hybrid 3:1 GDN:GQA-8 | 104.2 MB | 65,536 | 372.6 MB | 1.18 GB | 4.40 GB | 8.69 GB | 34.46 GB | 68.82 GB |
| Hybrid 7:1 GDN:GQA-8 | 121.6 MB | 32,768 | 255.8 MB | 658.4 MB | 2.27 GB | 4.42 GB | 17.30 GB | 34.48 GB |
| Hybrid 7:1 Mamba2:GQA-8 | 297.1 MB | 32,768 | 431.3 MB | 834.0 MB | 2.44 GB | 4.59 GB | 17.48 GB | 34.66 GB |
| Hybrid 3:1 GDN:MLA | 104.2 MB | 18,432 | 179.7 MB | 406.2 MB | 1.31 GB | 2.52 GB | 9.77 GB | 19.43 GB |
| Hybrid 7:1 GDN:MLA | 121.6 MB | 9,216 | 159.3 MB | 272.6 MB | 725.5 MB | 1.33 GB | 4.95 GB | 9.79 GB |

### 3.3 Exact Crossover Context Lengths (analytical simulation, not hardware measurement)

| Comparison (lower-slope vs. baseline) | Memory Crossover (tok) | Decode HBM-Traffic Crossover (tok) | Mixer-FLOPs Crossover (tok) |
|---|---:|---:|---:|
| Pure Gated DeltaNet vs. Full GQA-8 (baseline) | 530 | 1,059 | 180 |
| Pure Gated DeltaNet vs. Full MLA (r=512, d_r=64) | 1,885 | 3,768 | 43 |
| Pure Mamba-2 SSD vs. Full GQA-8 (baseline) | 1,296 | 2,590 | 320 |
| Pure Mamba-2 SSD vs. Full MLA (r=512, d_r=64) | 4,606 | 9,211 | 76 |
| Hybrid 3:1 GDN:GQA-8 vs. Full GQA-8 (baseline) | 530 | 1,059 | 180 |
| Hybrid 7:1 GDN:GQA-8 vs. Full GQA-8 (baseline) | 530 | 1,059 | 180 |
| Hybrid 7:1 Mamba2:GQA-8 vs. Full GQA-8 (baseline) | 1,296 | 2,590 | 320 |
| Hybrid 3:1 GDN:GQA-8 vs. Full MLA (r=512, d_r=64) | 12,720 | 25,439 | 34 |
| Hybrid 7:1 GDN:GQA-8 vs. Full MLA (r=512, d_r=64) | 2,968 | 5,935 | 39 |
| Hybrid 3:1 GDN:MLA vs. Full MLA (r=512, d_r=64) | 1,885 | 3,768 | 43 |
| Hybrid 7:1 GDN:MLA vs. Full MLA (r=512, d_r=64) | 1,885 | 3,768 | 43 |

### 3.4 Decode Sequence-Mixer & Total FLOPs / Token (analytical simulation, not hardware measurement)

Adds dense projection + FFN baseline `2 * 32.8B = 65.6 GFLOPs/tok` (1 MAC = 2 FLOPs; excludes $O(1)$ MLA weight-absorption GEMMs):

| Architecture | 4K Mixer (GF) | 128K Mixer (GF) | 1M Mixer (GF) | 128K Total (GF) | 1M Total (GF) | 1M Mix/Total |
|---|---:|---:|---:|---:|---:|---:|
| Full GQA-8 (baseline) | 5.37 | 171.80 | 1374.39 | 237.40 | 1439.99 | 95.4% |
| Full MLA (r=512, d_r=64) | 22.82 | 730.14 | 5841.16 | 795.74 | 5906.76 | 98.9% |
| Pure Gated DeltaNet | 0.23 | 0.23 | 0.23 | 65.83 | 65.83 | 0.4% |
| Pure Mamba-2 SSD | 0.42 | 0.42 | 0.42 | 66.02 | 66.02 | 0.6% |
| Titans-style Mem+SWA-4K | 5.52 | 5.52 | 5.52 | 71.12 | 71.12 | 7.8% |
| Hybrid 3:1 GDN:GQA-8 | 1.52 | 43.13 | 343.77 | 108.73 | 409.37 | 84.0% |
| Hybrid 7:1 GDN:GQA-8 | 0.88 | 21.68 | 172.00 | 87.28 | 237.60 | 72.4% |
| Hybrid 7:1 Mamba2:GQA-8 | 1.04 | 21.84 | 172.17 | 87.44 | 237.77 | 72.4% |
| Hybrid 3:1 GDN:MLA | 5.88 | 182.71 | 1460.47 | 248.31 | 1526.07 | 95.7% |
| Hybrid 7:1 GDN:MLA | 3.06 | 91.47 | 730.35 | 157.07 | 795.95 | 91.8% |

### 3.5 Max Concurrent Batch Size on 80 GB & 141 GB GPUs (analytical simulation, not hardware measurement)

Budget: `32.8 GB` FP8 weights + `4.0 GB` activation/CUDA overhead → `43.2 GB` cache budget on 80 GB (H100-class) and `104.2 GB` on 141 GB (H200-class):

| Architecture | 80GB: 4K | 16K | 64K | 128K | 512K | 1M | 141GB: 4K | 16K | 64K | 128K | 512K | 1M |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Full GQA-8 (baseline) | 40 | 10 | 2 | 1 | 0 | 0 | 97 | 24 | 6 | 3 | 0 | 0 |
| Full MLA (r=512, d_r=64) | 143 | 35 | 8 | 4 | 1 | 0 | 345 | 86 | 21 | 10 | 2 | 1 |
| Pure Gated DeltaNet | 310 | 310 | 310 | 310 | 310 | 310 | 749 | 749 | 749 | 749 | 749 | 749 |
| Pure Mamba-2 SSD | 127 | 127 | 127 | 127 | 127 | 127 | 306 | 306 | 306 | 306 | 306 | 306 |
| Titans-style Mem+SWA-4K | 35 | 35 | 35 | 35 | 35 | 35 | 86 | 86 | 86 | 86 | 86 | 86 |
| Hybrid 3:1 GDN:GQA-8 | 115 | 36 | 9 | 4 | 1 | 0 | 279 | 88 | 23 | 11 | 3 | 1 |
| Hybrid 7:1 GDN:GQA-8 | 168 | 65 | 19 | 9 | 2 | 1 | 407 | 158 | 45 | 23 | 6 | 3 |
| Hybrid 7:1 Mamba2:GQA-8 | 100 | 51 | 17 | 9 | 2 | 1 | 241 | 124 | 42 | 22 | 5 | 3 |
| Hybrid 3:1 GDN:MLA | 240 | 106 | 32 | 17 | 4 | 2 | 579 | 256 | 79 | 41 | 10 | 5 |
| Hybrid 7:1 GDN:MLA | 271 | 158 | 59 | 32 | 8 | 4 | 654 | 382 | 143 | 78 | 21 | 10 |

## 4. Cost & Serving-Systems Implications

1. **Long-context concurrency dominates $/token:** Under this analytical 64-layer FP8 model, `Full GQA-8` cannot fit even a single 512K sequence on an 80 GB or 141 GB GPU (`274.88 GB` at 1M). Stacking **7:1 GDN + MLA** reduces 1M-context memory **28.1×** (`9.79 GB/seq`), enabling `4` concurrent 1M-context requests on 80 GB and `10` on 141 GB without tensor parallelism.
2. **MLA trades FLOPs for bytes—hybridization breaks the trade-off:** Matrix-absorbed MLA cuts KV bytes `3.56×` vs. GQA-8, but raises attention score/value FLOPs `4.25×` (`5,841 GF/tok` vs. `1,374 GF/tok` at 1M) because `d_lora=512 > head_dim=128`. Past **12,720 tokens** (capacity) / **25,439 tokens** (decode HBM R+W traffic), `Hybrid 3:1 GDN:GQA-8` beats **64-layer MLA** on memory, bandwidth, *and* mixer FLOPs (`343.8 GF` vs. `5,841.2 GF` at 1M).
3. **Read-write state doubles decode crossover:** Because recurrent states are rewritten in place every token, decode HBM traffic crosses over at $2\times$ the capacity crossover (e.g., `1,059` vs. `530` tokens for GDN vs. GQA-8). Storing GDN states in BF16 instead of FP32 would halve both fixed memory and crossover thresholds, subject to long-sequence drift validation.
4. **Why `Mamba-2` shows a 2.44× larger fixed state here:** `Mamba2Config` defaults (`expand=2`, `d_inner=10,240`, `d_state=128`) store `5.31 MB/layer` in FP32 vs. `2.17 MB/layer` for `GDN (32×128×128)`. Note this depends directly on head expansion ratio, not an intrinsic law of SSD vs. GDN.
5. **Prefix caching & speculative decoding friction:** Unlike paged KV caches, recurrent states are non-composable across arbitrary token boundaries—radix prefix caching in hybrid engines (e.g., vLLM/SGLang/LMCache) must snapshot recurrent states at chunk boundaries, adding memory overhead for multi-turn branching agents and complicating rollback during speculative decoding verification.

## 5. Follow-Up Proposals

1. **Chunk-boundary state-snapshot simulation for multi-turn agents:** Extend `pd_scheduler.py` (analytical) to quantify how periodic GDN state checkpoints affect radix prefix hit rate vs. memory footprint under shared-prefix agentic workloads.
2. **FP32 vs. BF16 / FP8 recurrent-state drift check (CPU):** Run long synthetic sequences ($T = 4096$) through `chunk_gated_delta_rule` and `recurrent_gated_delta_rule` with quantized recurrent states to measure associative-recall / norm drift before halving the analytical `state_dtype_bytes` assumption.
3. **Roofline integration with `hw_sim.py`:** Add an optional `linear_layer_frac` parameter (e.g. `0.75`, `0.875`) and MLA FLOPs term to `estimate_roofline` so all hardware presets (GB200, MI355X, H200, M4 Max, RTX 12 GB) model hybrid throughput, including compute-bound transitions at high batch × 1M context.
