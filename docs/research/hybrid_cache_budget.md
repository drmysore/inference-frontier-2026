# Hybrid Gated DeltaNet/SSM + MLA + H2O Per-Layer Cache Budget Allocator

> **Verification scope:** Sections 3.1--3.3 report **actual CPU PyTorch executions** (`torch 2.16.0+cpu`, `OMP_NUM_THREADS=1`, `torch.set_num_threads(1)`) from [hybrid_cache_budget.py](file:///home/antigravity/drmysore/inference-frontier-2026/src/inference_frontier/hybrid_cache_budget.py). Sections 3.4--3.6 are **analytical simulation, not hardware measurement**--no physical GPU runs were executed on this CPU-only VM.

## 1. Architecture & Module Composition

This Wave-2 composite module implements **Idea 3** (and **Pitfall 6**: recurrent state breaks naive radix prefix slicing) from [inference_innovations.md](file:///home/antigravity/drmysore/inference-frontier-2026/docs/research/inference_innovations.md) by composing five existing modules without duplicating core logic:

| Reused Module | Symbols Reused | Role in `hybrid_cache_budget.py` |
|---|---|---|
| [`hybrid_attn.py`](file:///home/antigravity/drmysore/inference-frontier-2026/src/inference_frontier/hybrid_attn.py) | `recurrent_gated_delta_rule`, `chunk_gated_delta_rule`, `HybridArchSpec`, `build_default_architectures`, `bytes_per_sequence`, `max_concurrent_batch_size`, `SIMULATION_LABEL` | Exact GDN recurrence/chunkwise execution, iso-depth architecture baselines, and HBM capacity calculations |
| [`mla_kv.py`](file:///home/antigravity/drmysore/inference-frontier-2026/src/inference_frontier/mla_kv.py) | `MLAAttention`, `apply_rope` | Matrix-absorbed latent attention caching `(c_kv, k_r)` across heterogeneous layers |
| [`kv_eviction.py`](file:///home/antigravity/drmysore/inference-frontier-2026/src/inference_frontier/kv_eviction.py) | `evict_kv_cache`, `EvictionPolicy` | Per-layer `sink_h2o` eviction over concatenated `(c_kv, k_r)` latent entries |
| [`kv_lowbit.py`](file:///home/antigravity/drmysore/inference-frontier-2026/src/inference_frontier/kv_lowbit.py) | `quantize_fp8_kv`, `dequantize_fp8_kv` | FP8 E4M3fn per-tensor and per-row recurrent-state quantization and exact `packed_bytes()` accounting |
| [`edge_planner.py`](file:///home/antigravity/drmysore/inference-frontier-2026/src/inference_frontier/edge_planner.py) | `HybridKVSpec`, `EDGE_HARDWARE_PRESETS`, `EDGE_RUNTIME_PROFILES` | Exact global-layer MLA projection (`global_k_eq_v=True`, `global_head_dim=d_c+d_r`) and RTX A6000 / M4 Max memory profiles (plus `hw_sim.HARDWARE_PRESETS["h200"]`) |

## 2. Formulation & Key Design Decisions

1. **Joint fixed-byte budget split:** Given total cache budget $B_{\text{tot}}$ bytes for a sequence of length $L$, Gated DeltaNet recurrent memory is reserved first:
   $$M_{\text{rec}}(L, C) = N_{\text{lin}} \cdot s_{\text{GDN}}(b_s) \cdot \left(1 + \left\lfloor \frac{L - 1}{C} \right\rfloor\right)$$
   for $L > 0$ and finite snapshot stride $C$ (since $S_t$ cannot be truncated backward mid-sequence, historical snapshots at $C, 2C, \dots < L$ are required alongside the live state). Setting $C = \infty$ (`snapshot_stride=None`) stores only the live state.
2. **Globally optimal greedy water-filling over MLA layers:** Remaining bytes $B_{\text{MLA}} = B_{\text{tot}} - M_{\text{rec}}$ convert to integer token slots (or whole pages when `page_size > 1`, tracking leftover `fragmentation_bytes`). For each MLA layer $\ell$, `profile_mla_layer_sensitivity` records the normalized cumulative attention mass captured by each evictable mid-range token `[num_sinks : L - recent_window]`, sorted descending. Because the sorted marginal gains are monotonically non-increasing, max-heap greedy water-filling minimizes the separable concave objective:
   $$\min_{\{k_\ell\}} \sum_{\ell \in \mathcal{A}} w_\ell \cdot \big(1 - \text{mass}_\ell(k_\ell)\big) \quad \text{s.t.} \quad \sum_{\ell \in \mathcal{A}} k_\ell \le B_{\text{tok}}, \;\; k_{\min,\ell} \le k_\ell \le L$$
   When `page_size > 1`, minimum per-layer budgets are page-aligned ($\lceil k_{\min,\ell} / P \rceil \cdot P$, capped at $L$), and feasibility requires every layer to meet its raw minimum $k_{\min,\ell}$.
3. **Disjoint K/V/Q subspaces in multi-key recall:** To avoid artificial key leakage (where re-read query tokens act as duplicate keys or overwrite needle values in GDN), the synthetic recall input uses disjoint width-`d_k` blocks: `[0:d]` = key-write, `[d:2d]` = value-write (needle pairs written only at `needle_positions`), `[2d:3d]` = query-read (periodic re-read queries in the second half).
4. **Iso-depth 48-layer scaling geometry:** Scaling tables use `n_layers=48` (same width as `hybrid_attn.py`: `d_model=5120`, `n_q=40`, `n_kv=8`, `head_dim=128`, `MLA r=512 + d_r=64` BF16 = `1,152 B/tok/L`, `GDN 32x128x128 + conv4 BF16`). Choosing `48` (divisible by `4`, `6`, and `8`) yields exact integer splits for `3:1` (`36:12`), `5:1` (`40:8`), and `7:1` (`42:6`) alongside `All-MLA (48)` and `Pure GDN (48)`. Note that `inference_innovations.md` Idea 3 showed an illustrative 61-layer `gdn_n_heads=16` FP16 example (`26.7 MB` fixed state); here `hybrid_attn.py`'s `gdn_n_heads=32` default gives `44.9 MB` FP16 (`86.8 MB` FP32, `23.9 MB` FP8 incl. per-head FP32 scales) for 40 GDN layers in `5:1`.

## 3. Reproducible Benchmark & Analytical Simulation Output

Generated by:

```bash
OMP_NUM_THREADS=1 .venv/bin/pytest tests/test_hybrid_cache_budget.py -q
# .........                                                                [100%]
# 9 passed in 9.30s

OMP_NUM_THREADS=1 PYTHONPATH=src .venv/bin/python -c \
  "from inference_frontier.hybrid_cache_budget import run_benchmark; print(run_benchmark())"
```

### 1. Executable CPU PyTorch Multi-Key Recall: Pure GDN vs. Hybrid MLA+H2O

Measured on CPU (`OMP_NUM_THREADS=1`, `torch.set_num_threads(1)`, `MLAAttention` + `evict_kv_cache` + `chunk_gated_delta_rule`). Heterogeneous 4-layer MLA stack: L0=local, L1=diffuse, L2=sharp retrieval (starves PyramidKV monotonic decay), L3=local; `num_sinks=4`, `recent_window=16`, equal total token budget `B_tot`:

| Seq | K Needles | B_tot (tok) | Strategy | Mean Needle Cos | Ref Cos | Needle Retention | Recall@0.9 | Out L2 | Per-Layer Budgets |
|---:|---:|---:|---|---:|---:|---:|---:|---:|---|
| 128 | 4 | 0 | `pure_gdn` | -0.0500 | -0.0500 | 0.0% | 0.0% | 1.0173 | `-` |
| 128 | 4 | 92 | `hybrid_uniform` | 0.7738 | 0.7743 | 75.0% | 75.0% | 0.3145 | `[23, 23, 23, 23]` |
| 128 | 4 | 92 | `hybrid_pyramid` | 0.5649 | 0.5662 | 50.0% | 50.0% | 0.4836 | `[25, 24, 22, 21]` |
| 128 | 4 | 92 | `hybrid_water_filling` | 1.0000 | 1.0000 | 100.0% | 100.0% | 0.1375 | `[20, 26, 26, 20]` |
| 128 | 8 | 0 | `pure_gdn` | -0.1335 | -0.1335 | 0.0% | 0.0% | 1.0262 | `-` |
| 128 | 8 | 94 | `hybrid_uniform` | 0.3401 | 0.3407 | 37.5% | 37.5% | 0.5745 | `[24, 24, 23, 23]` |
| 128 | 8 | 94 | `hybrid_pyramid` | 0.1878 | 0.1892 | 25.0% | 25.0% | 0.6657 | `[26, 25, 22, 21]` |
| 128 | 8 | 94 | `hybrid_water_filling` | 1.0000 | 1.0000 | 100.0% | 100.0% | 0.1304 | `[20, 24, 30, 20]` |
| 256 | 8 | 0 | `pure_gdn` | -0.0749 | -0.0749 | 0.0% | 0.0% | 1.0173 | `-` |
| 256 | 8 | 96 | `hybrid_uniform` | 0.5113 | 0.5151 | 50.0% | 50.0% | 0.4797 | `[24, 24, 24, 24]` |
| 256 | 8 | 96 | `hybrid_pyramid` | 0.3855 | 0.3897 | 37.5% | 37.5% | 0.5367 | `[27, 25, 23, 21]` |
| 256 | 8 | 96 | `hybrid_water_filling` | 1.0000 | 1.0000 | 100.0% | 100.0% | 0.2593 | `[20, 26, 30, 20]` |
| 256 | 16 | 0 | `pure_gdn` | -0.0968 | -0.0968 | 0.0% | 0.0% | 1.0257 | `-` |
| 256 | 16 | 104 | `hybrid_uniform` | 0.3476 | 0.3517 | 37.5% | 37.5% | 0.5466 | `[26, 26, 26, 26]` |
| 256 | 16 | 104 | `hybrid_pyramid` | 0.2112 | 0.2150 | 25.0% | 25.0% | 0.6025 | `[30, 28, 24, 22]` |
| 256 | 16 | 104 | `hybrid_water_filling` | 1.0000 | 1.0000 | 100.0% | 100.0% | 0.2408 | `[20, 26, 38, 20]` |
| 512 | 16 | 0 | `pure_gdn` | 0.0289 | 0.0289 | 0.0% | 0.0% | 1.0062 | `-` |
| 512 | 16 | 104 | `hybrid_uniform` | 0.3806 | 0.3833 | 37.5% | 37.5% | 0.4999 | `[26, 26, 26, 26]` |
| 512 | 16 | 104 | `hybrid_pyramid` | 0.2514 | 0.2538 | 25.0% | 25.0% | 0.5142 | `[30, 28, 24, 22]` |
| 512 | 16 | 104 | `hybrid_water_filling` | 1.0000 | 0.9999 | 100.0% | 100.0% | 0.4094 | `[20, 26, 38, 20]` |

### 2. Executable CPU PyTorch Recurrent-State Drift: FP32 vs. FP16 vs. FP8 E4M3fn

Measured on CPU (`B=1`, `H=4`, `d_k=d_v=32`, `T=512`, `recurrent_gated_delta_rule` vs. `quantize_fp8_kv`). Tolerance gate: `out_cos >= 0.995` and `state_rel_l2 <= 0.05` (explicitly reported; no silent pass):

| Decay Regime | Precision | Step T | State Bytes | State Rel L2 | State Cos | Max \|ΔS\| | Out Rel L2 | Out Cos | Status |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `contractive [0.85, 0.995]` | `fp16_recurrent` | 64 | 8,192 | 5.2244e-04 | 1.000000 | 1.0587e-03 | 4.6035e-04 | 1.000000 | **PASS** |
| `contractive [0.85, 0.995]` | `fp16_recurrent` | 128 | 8,192 | 5.2432e-04 | 1.000000 | 7.3814e-04 | 4.5958e-04 | 1.000000 | **PASS** |
| `contractive [0.85, 0.995]` | `fp16_recurrent` | 256 | 8,192 | 5.2998e-04 | 1.000000 | 9.8389e-04 | 4.7393e-04 | 1.000000 | **PASS** |
| `contractive [0.85, 0.995]` | `fp16_recurrent` | 512 | 8,192 | 5.0885e-04 | 1.000000 | 1.1617e-03 | 4.6982e-04 | 1.000000 | **PASS** |
| `contractive [0.85, 0.995]` | `fp8_recurrent_per_tensor` | 64 | 4,100 | 6.8092e-02 | 0.997689 | 1.3475e-01 | 5.7590e-02 | 0.998340 | **FAIL** |
| `contractive [0.85, 0.995]` | `fp8_recurrent_per_tensor` | 128 | 4,100 | 6.6155e-02 | 0.997810 | 9.8095e-02 | 5.8140e-02 | 0.998309 | **FAIL** |
| `contractive [0.85, 0.995]` | `fp8_recurrent_per_tensor` | 256 | 4,100 | 6.5262e-02 | 0.997868 | 1.1315e-01 | 5.9581e-02 | 0.998224 | **FAIL** |
| `contractive [0.85, 0.995]` | `fp8_recurrent_per_tensor` | 512 | 4,100 | 6.1708e-02 | 0.998097 | 1.2745e-01 | 5.8973e-02 | 0.998260 | **FAIL** |
| `contractive [0.85, 0.995]` | `fp8_recurrent_per_row` | 64 | 4,608 | 6.0711e-02 | 0.998160 | 1.1943e-01 | 5.2293e-02 | 0.998633 | **FAIL** |
| `contractive [0.85, 0.995]` | `fp8_recurrent_per_row` | 128 | 4,608 | 5.7669e-02 | 0.998341 | 6.7181e-02 | 5.1794e-02 | 0.998658 | **FAIL** |
| `contractive [0.85, 0.995]` | `fp8_recurrent_per_row` | 256 | 4,608 | 5.7210e-02 | 0.998363 | 8.1842e-02 | 5.3515e-02 | 0.998568 | **FAIL** |
| `contractive [0.85, 0.995]` | `fp8_recurrent_per_row` | 512 | 4,608 | 5.7442e-02 | 0.998351 | 1.3767e-01 | 5.2867e-02 | 0.998603 | **FAIL** |
| `contractive [0.85, 0.995]` | `fp8_snapshot_only` | 64 | 4,100 | 2.6983e-02 | 0.999636 | 3.9301e-02 | 3.3374e-02 | 0.999447 | **PASS** |
| `contractive [0.85, 0.995]` | `fp8_snapshot_only` | 128 | 4,100 | 2.6917e-02 | 0.999638 | 3.7427e-02 | 2.5805e-02 | 0.999668 | **PASS** |
| `contractive [0.85, 0.995]` | `fp8_snapshot_only` | 256 | 4,100 | 2.6682e-02 | 0.999647 | 4.1784e-02 | 2.8179e-02 | 0.999612 | **PASS** |
| `contractive [0.85, 0.995]` | `fp8_snapshot_only` | 512 | 4,100 | 2.6569e-02 | 0.999647 | 4.9581e-02 | 2.5039e-02 | 0.999687 | **PASS** |
| `long_mem [0.99, 0.999]` | `fp16_recurrent` | 64 | 8,192 | 9.7229e-04 | 0.999999 | 2.8391e-03 | 8.0176e-04 | 1.000000 | **PASS** |
| `long_mem [0.99, 0.999]` | `fp16_recurrent` | 128 | 8,192 | 1.1203e-03 | 0.999999 | 3.6539e-03 | 9.6451e-04 | 1.000000 | **PASS** |
| `long_mem [0.99, 0.999]` | `fp16_recurrent` | 256 | 8,192 | 1.1183e-03 | 0.999999 | 4.0382e-03 | 1.0815e-03 | 0.999999 | **PASS** |
| `long_mem [0.99, 0.999]` | `fp16_recurrent` | 512 | 8,192 | 1.1685e-03 | 0.999999 | 3.4759e-03 | 1.1062e-03 | 0.999999 | **PASS** |
| `long_mem [0.99, 0.999]` | `fp8_recurrent_per_tensor` | 64 | 4,100 | 1.2422e-01 | 0.992268 | 4.1289e-01 | 1.0100e-01 | 0.994917 | **FAIL** |
| `long_mem [0.99, 0.999]` | `fp8_recurrent_per_tensor` | 128 | 4,100 | 1.4568e-01 | 0.989603 | 6.5435e-01 | 1.2119e-01 | 0.992740 | **FAIL** |
| `long_mem [0.99, 0.999]` | `fp8_recurrent_per_tensor` | 256 | 4,100 | 1.4152e-01 | 0.989941 | 4.7817e-01 | 1.3694e-01 | 0.990644 | **FAIL** |
| `long_mem [0.99, 0.999]` | `fp8_recurrent_per_tensor` | 512 | 4,100 | 1.3986e-01 | 0.990174 | 4.3664e-01 | 1.3847e-01 | 0.990373 | **FAIL** |
| `long_mem [0.99, 0.999]` | `fp8_recurrent_per_row` | 64 | 4,608 | 1.0674e-01 | 0.994299 | 2.5543e-01 | 8.8746e-02 | 0.996059 | **FAIL** |
| `long_mem [0.99, 0.999]` | `fp8_recurrent_per_row` | 128 | 4,608 | 1.2218e-01 | 0.992516 | 3.2511e-01 | 1.0378e-01 | 0.994608 | **FAIL** |
| `long_mem [0.99, 0.999]` | `fp8_recurrent_per_row` | 256 | 4,608 | 1.2436e-01 | 0.992271 | 3.2863e-01 | 1.1719e-01 | 0.993124 | **FAIL** |
| `long_mem [0.99, 0.999]` | `fp8_recurrent_per_row` | 512 | 4,608 | 1.2796e-01 | 0.991800 | 3.7454e-01 | 1.1999e-01 | 0.992800 | **FAIL** |
| `long_mem [0.99, 0.999]` | `fp8_snapshot_only` | 64 | 4,100 | 2.6463e-02 | 0.999650 | 6.4526e-02 | 2.6966e-02 | 0.999637 | **PASS** |
| `long_mem [0.99, 0.999]` | `fp8_snapshot_only` | 128 | 4,100 | 2.6521e-02 | 0.999648 | 7.1283e-02 | 2.6188e-02 | 0.999657 | **PASS** |
| `long_mem [0.99, 0.999]` | `fp8_snapshot_only` | 256 | 4,100 | 2.6185e-02 | 0.999657 | 8.4980e-02 | 2.9234e-02 | 0.999573 | **PASS** |
| `long_mem [0.99, 0.999]` | `fp8_snapshot_only` | 512 | 4,100 | 2.5782e-02 | 0.999668 | 7.5601e-02 | 2.6536e-02 | 0.999658 | **PASS** |

### 3. Shared Byte-Budget Allocation Example (`page_size=16`, CPU Profiled MLA Stack)

Same 4-layer profiled MLA stack (`T=256`, `K_needles=16`, `num_sinks=4`, `recent=16`) paired with 12 GDN layers (`4` heads, `d=16` toy dimensions scaled to bytes, `attn_kv_bytes=1152 B/tok/L` from 48L spec) demonstrating `fragmentation_bytes` and prefix-snapshot budget pressure:

| Snapshot Stride | Method | Feasible | Recurrent Bytes | MLA Alloc Bytes | Frag Bytes | Weighted Loss | Budgets |
|---|---|---|---|---:|---:|---:|---|
| `inf` | `uniform` | `True` | 24,576 | 202,752 | 8,064 | 2.6905 | `[48, 48, 48, 32]` |
| `inf` | `pyramid` | `True` | 24,576 | 202,752 | 8,064 | 2.8464 | `[64, 48, 32, 32]` |
| `inf` | `water_filling` | `True` | 24,576 | 202,752 | 8,064 | 2.6365 | `[32, 64, 48, 32]` |
| `64` | `uniform` | `False` | 98,304 | 129,024 | 8,064 | 3.1675 | `[32, 32, 32, 16]` |
| `64` | `pyramid` | `False` | 98,304 | 129,024 | 8,064 | 3.1675 | `[32, 32, 32, 16]` |
| `64` | `water_filling` | `False` | 98,304 | 129,024 | 8,064 | 3.1675 | `[32, 32, 32, 16]` |

### 4. Per-Sequence Memory Scaling, 4K--128K (analytical simulation, not hardware measurement)

Iso-depth 48-layer model (`d_model=5120`, `n_q=40`, `n_kv=8`, `head_dim=128`, `MLA r=512+d_r=64` BF16 = `1,152 B/tok/L`, `GDN 32x128x128 + conv4 BF16`, decimal units `1 MB = 1e6 B`, `1 GB = 1e9 B`). Note: this is an **analytical simulation, not hardware measurement**:

| State Prec | Architecture | Fixed State | 4K | 16K | 32K | 64K | 128K | 128K vs All-MLA |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `fp32` | All-MLA (48L) | 0.0 KB | 226.5 MB | 906.0 MB | 1.81 GB | 3.62 GB | 7.25 GB | 1.00x |
| `fp32` | Hybrid 3:1 GDN:MLA (36:12) | 78.2 MB | 134.8 MB | 304.6 MB | 531.1 MB | 984.1 MB | 1.89 GB | 3.83x |
| `fp32` | Hybrid 5:1 GDN:MLA | 86.8 MB | 124.6 MB | 237.8 MB | 388.8 MB | 690.8 MB | 1.29 GB | 5.60x |
| `fp32` | Hybrid 7:1 GDN:MLA (42:6) | 91.2 MB | 119.5 MB | 204.4 MB | 317.7 MB | 544.2 MB | 997.1 MB | 7.27x |
| `fp32` | Pure GDN (48L) | 104.2 MB | 104.2 MB | 104.2 MB | 104.2 MB | 104.2 MB | 104.2 MB | 69.55x |
| `fp16` | All-MLA (48L) | 0.0 KB | 226.5 MB | 906.0 MB | 1.81 GB | 3.62 GB | 7.25 GB | 1.00x |
| `fp16` | Hybrid 3:1 GDN:MLA (36:12) | 40.4 MB | 97.0 MB | 266.9 MB | 493.4 MB | 946.4 MB | 1.85 GB | 3.91x |
| `fp16` | Hybrid 5:1 GDN:MLA | 44.9 MB | 82.6 MB | 195.9 MB | 346.9 MB | 648.9 MB | 1.25 GB | 5.79x |
| `fp16` | Hybrid 7:1 GDN:MLA (42:6) | 47.1 MB | 75.4 MB | 160.4 MB | 273.6 MB | 500.1 MB | 953.1 MB | 7.60x |
| `fp16` | Pure GDN (48L) | 53.9 MB | 53.9 MB | 53.9 MB | 53.9 MB | 53.9 MB | 53.9 MB | 134.54x |
| `fp8` | All-MLA (48L) | 0.0 KB | 226.5 MB | 906.0 MB | 1.81 GB | 3.62 GB | 7.25 GB | 1.00x |
| `fp8` | Hybrid 3:1 GDN:MLA (36:12) | 21.5 MB | 78.2 MB | 248.0 MB | 474.5 MB | 927.5 MB | 1.83 GB | 3.95x |
| `fp8` | Hybrid 5:1 GDN:MLA | 23.9 MB | 61.7 MB | 174.9 MB | 325.9 MB | 627.9 MB | 1.23 GB | 5.88x |
| `fp8` | Hybrid 7:1 GDN:MLA (42:6) | 25.1 MB | 53.4 MB | 138.4 MB | 251.6 MB | 478.1 MB | 931.1 MB | 7.78x |
| `fp8` | Pure GDN (48L) | 28.7 MB | 28.7 MB | 28.7 MB | 28.7 MB | 28.7 MB | 28.7 MB | 252.44x |

### 5. Prefix-Cache State Snapshot Overhead, FP16 State (analytical simulation, not hardware measurement)

Historical snapshots stored at multiples `C, 2C, ... < L` (`n_snaps = (L - 1) // C`) plus 1 live state; **analytical simulation, not hardware measurement**:

| Architecture | Stride C | 4K (snaps / total / vs MLA) | 32K (snaps / total / vs MLA) | 128K (snaps / total / vs MLA) |
|---|---:|---:|---:|---:|
| Hybrid 5:1 GDN:MLA | `64` | 63 / 2.91 GB / 0.08x | 511 / 23.29 GB / 0.08x | 2047 / 93.15 GB / 0.08x |
| Hybrid 5:1 GDN:MLA | `256` | 15 / 756.0 MB / 0.30x | 127 / 6.05 GB / 0.30x | 511 / 24.19 GB / 0.30x |
| Hybrid 5:1 GDN:MLA | `1024` | 3 / 217.3 MB / 1.04x | 31 / 1.74 GB / 1.04x | 127 / 6.95 GB / 1.04x |
| Hybrid 5:1 GDN:MLA | `inf` | 0 / 82.6 MB / 2.74x | 0 / 346.9 MB / 5.22x | 0 / 1.25 GB / 5.79x |
| Hybrid 7:1 GDN:MLA (42:6) | `64` | 63 / 3.05 GB / 0.07x | 511 / 24.36 GB / 0.07x | 2047 / 97.44 GB / 0.07x |
| Hybrid 7:1 GDN:MLA (42:6) | `256` | 15 / 782.5 MB / 0.29x | 127 / 6.26 GB / 0.29x | 511 / 25.04 GB / 0.29x |
| Hybrid 7:1 GDN:MLA (42:6) | `1024` | 3 / 216.9 MB / 1.04x | 31 / 1.73 GB / 1.04x | 127 / 6.94 GB / 1.04x |
| Hybrid 7:1 GDN:MLA (42:6) | `inf` | 0 / 75.4 MB / 3.00x | 0 / 273.6 MB / 6.62x | 0 / 953.1 MB / 7.60x |
| Pure GDN (48L) | `64` | 63 / 3.45 GB / 0.07x | 511 / 27.58 GB / 0.07x | 2047 / 110.33 GB / 0.07x |
| Pure GDN (48L) | `256` | 15 / 861.9 MB / 0.26x | 127 / 6.90 GB / 0.26x | 511 / 27.58 GB / 0.26x |
| Pure GDN (48L) | `1024` | 3 / 215.5 MB / 1.05x | 31 / 1.72 GB / 1.05x | 127 / 6.90 GB / 1.05x |
| Pure GDN (48L) | `inf` | 0 / 53.9 MB / 4.20x | 0 / 53.9 MB / 33.64x | 0 / 53.9 MB / 134.54x |

### 6. Simulated Max Concurrent Batch Size (analytical simulation, not hardware measurement)

Assumes 48L FP8 weights `24.6 GB` + device OS/runtime overhead (`H200`: `141 GB` total, `4.0 GB` overhead; `RTX A6000`: `48 GB`, `1.7 GB`; `M4 Max`: `128 GB`, `33.5 GB`). Note: **analytical simulation, not hardware measurement**:

| Device | Architecture (FP16 state) | Snapshot C | 4K | 32K | 128K | 128K (50% H2O) |
|---|---|---:|---:|---:|---:|---:|
| `h200` | All-MLA (48L) | `inf` | 496 | 62 | 15 | 31 |
| `h200` | Hybrid 5:1 GDN:MLA | `inf` | 1360 | 324 | 89 | 173 |
| `h200` | Hybrid 5:1 GDN:MLA | `256` | 148 | 18 | 4 | 4 |
| `h200` | Hybrid 7:1 GDN:MLA (42:6) | `inf` | 1489 | 410 | 117 | 224 |
| `h200` | Hybrid 7:1 GDN:MLA (42:6) | `256` | 143 | 17 | 4 | 4 |
| `rtx_a6000_48gb` | All-MLA (48L) | `inf` | 95 | 11 | 2 | 5 |
| `rtx_a6000_48gb` | Hybrid 5:1 GDN:MLA | `inf` | 262 | 62 | 17 | 33 |
| `rtx_a6000_48gb` | Hybrid 5:1 GDN:MLA | `256` | 28 | 3 | 0 | 0 |
| `rtx_a6000_48gb` | Hybrid 7:1 GDN:MLA (42:6) | `inf` | 287 | 79 | 22 | 43 |
| `rtx_a6000_48gb` | Hybrid 7:1 GDN:MLA (42:6) | `256` | 27 | 3 | 0 | 0 |
| `m4_max_128gb` | All-MLA (48L) | `inf` | 308 | 38 | 9 | 19 |
| `m4_max_128gb` | Hybrid 5:1 GDN:MLA | `inf` | 845 | 201 | 55 | 107 |
| `m4_max_128gb` | Hybrid 5:1 GDN:MLA | `256` | 92 | 11 | 2 | 2 |
| `m4_max_128gb` | Hybrid 7:1 GDN:MLA (42:6) | `inf` | 926 | 255 | 73 | 139 |
| `m4_max_128gb` | Hybrid 7:1 GDN:MLA (42:6) | `256` | 89 | 11 | 2 | 2 |

## 4. Key Takeaways & Honest Caveats

- **Non-uniform water-filling beats uniform and PyramidKV at iso-budget:** Across all five CPU multi-key recall settings (`T in {128, 256, 512}`, `K in {4, 8, 16}`), `hybrid_water_filling` keeps local layers L0/L3 at their `min_budget=20`, concentrates extra slots on sharp retrieval layer L2, and hits `1.0000` mean needle cosine / `100.0%` retention (`+0.2262` to `+0.6599` cosine and `+25.0 pp` to `+62.5 pp` retention over `hybrid_uniform`). Note that `Out L2` vs. the full cache stays non-zero (`0.1304--0.4094`) even at `1.0000` cosine because removing distractor tail tokens leaves the retained needle output vector slightly closer to unit norm than the full-cache softmax average.
- **Pure Gated DeltaNet collapses on distant multi-key recall under contractive decay:** With `alpha=0.97`, `beta=0.55`, and disjoint K/V/Q subspaces (no duplicate value writes during re-read queries), `pure_gdn` drops to `0.0%` recall@0.9 (`-0.1335` to `0.0289` cosine) across all tested settings.
- **Online FP8 recurrent state fails tolerance; FP8 snapshot-only passes:** Per-step FP8 E4M3fn recurrence (`quantize_fp8_kv`) fails the `state_rel_l2 <= 0.05` gate across every tested step and decay regime (`0.0617--0.0681` contractive, `0.1242--0.1457` long-memory per-tensor; `0.0572--0.0607` contractive, `0.1067--0.1280` long-memory per-row). Keeping the live recurrence in FP32/FP16 and quantizing only cold prefix-cache snapshots to FP8 avoids compounding error (`0.0258--0.0270` `state_rel_l2`, **PASS** at all steps).
- **Snapshot stride break-even dominates prefix-cached hybrid serving (Pitfall 6):** For the 48L `Hybrid 5:1 GDN:MLA` FP16 spec (`44.9 MB` live state across 40 GDN layers, `46.1 KB/tok` saved vs. All-MLA), storing one full snapshot per `C* = 44,892,160 / 46,080 ≈ 974` tokens erases all memory advantage vs. All-MLA. At `C=256`, `5:1` uses `3.3x` *more* memory than All-MLA (`0.30x` reduction); at `C=64`, `12.5x` *more* (`0.08x`). Production prefix caching therefore requires coarse checkpoints (`C >= 1024--4096`), host-DRAM/NVMe snapshot offloading, or FP8 snapshot compression.
- **Scope limitation:** All tests run on synthetic single-threaded CPU tensors. Hardware validation on real hybrid checkpoints (e.g., Gated DeltaNet + MLA stacks via `flash-linear-attention` + `FlashMLA`) measuring RULER/LongBench accuracy and actual snapshot transfer latency remains future GPU work.

## 5. Cited Sources (Verified in Repository Docs)

- Yang, S., Kautz, J., & Hatamizadeh, A. *Gated Delta Networks: Improving Mamba2 with Delta Rule* ([arXiv:2412.06464](https://arxiv.org/abs/2412.06464), ICLR 2025) — cited in [hybrid_attn.md](file:///home/antigravity/drmysore/inference-frontier-2026/docs/research/hybrid_attn.md).
- Zhang, Z., Sheng, Y., Zhou, T., et al. *H2O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models* ([arXiv:2306.14048](https://arxiv.org/abs/2306.14048), NeurIPS 2023) — cited in [paged_kv.md](file:///home/antigravity/drmysore/inference-frontier-2026/docs/research/paged_kv.md).
- Xiao, G., Tian, Y., Chen, B., Han, S., & Lewis, M. *Efficient Streaming Language Models with Attention Sinks* ([arXiv:2309.17453](https://arxiv.org/abs/2309.17453), ICLR 2024) — cited in [paged_kv.md](file:///home/antigravity/drmysore/inference-frontier-2026/docs/research/paged_kv.md).
- *Kimi Linear* ([arXiv:2510.26692](https://arxiv.org/abs/2510.26692)) and *Qwen3-Next* (`3:1` hybrid layout) — cited in [hybrid_attn.md](file:///home/antigravity/drmysore/inference-frontier-2026/docs/research/hybrid_attn.md).
- Additional background pointers listed in [inference_innovations.md](file:///home/antigravity/drmysore/inference-frontier-2026/docs/research/inference_innovations.md) Idea 3 (not independently re-verified here): `arXiv:2407.11550` (Ada-KV), `arXiv:2507.06457`, `arXiv:2605.22791`, `arXiv:2607.08032`.
