# Dynamic-Precision MoE Expert Tiering with Router-Lookahead Prefetch

> **Methodology note:** All throughput, latency, bandwidth, contention, slot-capacity, and SSD-footprint numbers in this document come from an **analytical simulation, not hardware measurement** in [dynamic_precision_moe.py](../../src/inference_frontier/dynamic_precision_moe.py). Weight and activation-output SQNR figures are measured directly on synthetic heavy-tailed `(64, 64)` PyTorch CPU matrices (single thread, not full-LLM perplexity or GPU kernel latency).

## 1. Design & Module Composition

Wave-2 module `src/inference_frontier/dynamic_precision_moe.py` implements Idea 4 from [inference_innovations.md](inference_innovations.md) by composing existing Wave-0/Wave-1 modules without duplicating their core logic:

- **[moe_tiering.py](../../src/inference_frontier/moe_tiering.py)**: Reuses `TierConfig` (`384` experts, top-6, `48 MB` FP8 base expert, `1.536 GB`/layer GPU, `6.144 GB`/layer RAM, `gpu_bw=1000 GB/s`, `pcie_bw=32 GB/s`, `nvme_bw=7 GB/s`).
- **[moe_prefetch.py](../../src/inference_frontier/moe_prefetch.py)**: Reuses `LookaheadConfig`, `_BusQueue`, `_min_key_victim`, `aggregate_baseline_tiering`, `generate_multilayer_moe_trace`, and `simulate_router_lookahead`.
- **[nvfp4.py](../../src/inference_frontier/nvfp4.py)**: Reuses `quantize_fp8_e4m3`, `FP8_E4M3_MAX`, `quantize_nvfp4`/`dequantize_nvfp4` (`4.50` bpw), `quantize_mxfp4`/`dequantize_mxfp4` (`4.25` bpw), and `quantize_mixfp4`/`dequantize_mixfp4` (`4.5625` bpw).
- **[weight_quant.py](../../src/inference_frontier/weight_quant.py)**: Reuses `generate_synthetic_layer`, `compute_error_metrics`, `dequantize_weight`, and `quantize_rtn` / `quantize_awq` / `quantize_gptq` / `quantize_hqq` (note `W2, g=64` yields `2.50` effective bpw and `W3, g=64` yields `3.50` effective bpw including FP16 scale and continuous zero-point metadata).
- **[traces.py](../../src/inference_frontier/traces.py)**: Reuses `TraceRecord` via `replay_dynamic_precision_trace` for external/bursty trace replay.

Key mechanisms added in this composite module:

1. **Byte-budgeted exclusive 3-tier cache (`GPU -> RAM -> NVMe`):** Enforces exact byte conservation (`sum(bytes) <= budget`) and strict GPU/RAM disjointness per layer on every step. Uniform `FP8` with `upgrade_mode="none"` and `confidence_threshold=0.0` matches `moe_prefetch.simulate_router_lookahead` and `moe_tiering` exactly (verified in `tests/test_dynamic_precision_moe.py`).
2. **Hot/warm/cold dynamic precision + upgrade modes:** Compares offline static partitioning (`upgrade_mode="none"`), serve-degraded-then-upgrade (`upgrade_mode="degraded_first"` with an idle-draining retry queue capped at 2 launches/step when `upgrade_idle_only=True`), and critical-path blocking upgrades (`upgrade_mode="block_for_upgrade"`).
3. **Prefetch gating:** Layers synthetic noisy router-confidence gating (`confidence_threshold`, drawn from overlapping Gaussians calibrated to `conf_true_mean=0.80`, `conf_false_mean=0.45`, `conf_std=0.18` -- not an oracle filter) and optional `prefetch_in_cold_format` on top of `LookaheadConfig.bus_idle_only`.
4. **Explicit NVMe SSD footprint accounting (`compute_ssd_footprint`):** Reports three storage layouts per layer: `Master+Cold` (dual-copy enabling online upgrade, e.g., `1.3125x` for `FP8 + 2.5 bpp`), `All Distinct` (materializing hot, warm, and cold replicas on SSD), and `Static Part.` (single offline-partitioned copy with no master fallback).

## 2. Cited Literature & Systems Context

Citations below are restricted to sources already documented in this repository (`inference_innovations.md`, `moe_prefetch.md`, `nvfp4.py`, `weight_quant.py`):

| Source | Relevance |
| --- | --- |
| `NVFP4` (`arXiv:2509.25149`) | Two-level FP4 E2M1 scaling (`g=16`, FP8 E4M3 block scale + FP32 tensor scale, `4.50` bpw). |
| `MixFP4` (`arXiv:2605.31035`) | Adaptive per-block E2M1 vs. symmetric INT4/E1M2 (`g=16`, 1-bit tag, `4.5625` bpw). |
| `AWQ` (`arXiv:2306.00978`) | Activation-aware per-channel scaling for weight-only quantization. |
| `GPTQ` (`arXiv:2210.17323`) | Blocked Cholesky inverse-Hessian error-compensated PTQ. |
| `HQQ` (Badri & Shaji, 2023) | Calibration-free half-quadratic splitting with L_p proximal shrinkage. |
| `Pre-gated MoE` (`arXiv:2308.12066`), `SiDA-MoE` (`arXiv:2310.18859`), `ProMoE` (`arXiv:2410.22134`) | Predictive / pre-gated expert prefetching across MoE layers. |
| `JustVugg/colibri`, `Niko1221/Strata`, `drumih/turbo-fieldfare`, `FareedKhan-dev/kimi-k3-in-c`, `FlashML-org/FreeToken` | 3-tier `GPU -> RAM -> NVMe` MoE offloading engines and staged lookahead designs. |

## 3. Verbatim Benchmark Output

Command executed (single-threaded CPU, `92.85s` wall time):

```bash
OMP_NUM_THREADS=1 PYTHONPATH=src .venv/bin/python -c "from inference_frontier.dynamic_precision_moe import run_benchmark; print(run_benchmark())"
```

### Table 1: Synthetic Expert-Bank Quantization (CPU 1-thread; Slot/Latency Columns Analytical)

> Measured on `384` heavy-tailed `(64, 64)` Student-t (`df=3.5`) matrices with correlated outlier activations (`n_cal=128`, `n_eval=64`, `seed=0`). Slot capacities and PCIe/NVMe transfer times are **analytical simulation, not hardware measurement** assuming `48 MB` FP8 base expert, `1.536 GB`/layer GPU, `6.144 GB`/layer RAM, `pcie_bw=32 GB/s`, `nvme_bw=7 GB/s`.

| Format | Eff. bpw | Exp. MB | Eq. GPU | Eq. RAM | PCIe (ms) | NVMe (ms) | Mean W SQNR (dB) | Mean Out SQNR (dB) | Quant (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fp8` | 8 | 48.00 | 32 | 128 | 1.500 | 6.857 | 31.78 | 31.84 | 460 |
| `mixfp4` | 4.562 | 27.38 | 56 | 224 | 0.855 | 3.911 | 21.50 | 21.54 | 1342 |
| `nvfp4` | 4.5 | 27.00 | 56 | 227 | 0.844 | 3.857 | 20.80 | 20.82 | 742 |
| `mxfp4` | 4.25 | 25.50 | 60 | 240 | 0.797 | 3.643 | 16.87 | 16.86 | 698 |
| `awq_w3_g64` | 3.5 | 21.00 | 73 | 292 | 0.656 | 3.000 | 11.29 | 12.31 | 3849 |
| `hqq_w3_g64` | 3.5 | 21.00 | 73 | 292 | 0.656 | 3.000 | 12.76 | 12.84 | 3368 |
| `awq_w2_g64` | 2.5 | 15.00 | 102 | 409 | 0.469 | 2.143 | 3.89 | 4.71 | 2482 |
| `hqq_w2_g64` | 2.5 | 15.00 | 102 | 409 | 0.469 | 2.143 | 7.37 | 7.46 | 3466 |
| `rtn_w2_g64` | 2.5 | 15.00 | 102 | 409 | 0.469 | 2.143 | 4.19 | 4.04 | 228 |

### Table 2: Stationary Zipf(alpha=1.25) 3-Tier Dynamic Precision (analytical simulation, not hardware measurement)

> `384` experts, top-6, `6` layers, `400` tokens, `1.536 GB`/layer GPU, `6.144 GB`/layer RAM, `nvme_bw=7 GB/s`, `pcie_bw=32 GB/s`. SQNR columns use Table 1's real CPU synthetic expert bank weighted by exact lookup counts.

| Policy | d | p_hit | tok/s | vs FP8 LFU | GPU Hit | RAM Hit | NVMe Miss | p95 (ms) | Out SQNR (dB) | p05 SQNR (dB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `uniform_fp8_lru` | - | - | 20.55 | 0.91x | 60.8% | 24.4% | 14.8% | 22.07 | 31.79 | 31.19 |
| `uniform_fp8_lfu` | - | - | 22.56 | 1.00x | 70.5% | 15.5% | 13.9% | 22.07 | 31.79 | 31.19 |
| `uniform_fp8_freq_prefetch` | - | - | 20.70 | 0.92x | 68.8% | 16.6% | 14.6% | 18.70 | - | - |
| `fp8_la_bus_idle (moe_prefetch)` | 1 | 0.85 | 22.02 | 0.98x | 75.6% | 12.3% | 12.1% | 21.73 | - | - |
| `uniform_nvfp4_lfu` | - | - | 47.23 | 2.09x | 77.1% | 11.4% | 11.5% | 8.56 | 20.74 | 20.15 |
| `fp8_nvfp4_hqq2_static` | - | - | 57.27 | 2.54x | 74.6% | 13.9% | 11.5% | 8.56 | 16.75 | 7.36 |
| `fp8_nvfp4_hqq2_deg` | - | - | 53.53 | 2.37x | 76.6% | 11.9% | 11.5% | 9.13 | 11.74 | 6.96 |
| `fp8_nvfp4_hqq2_block` | - | - | 22.70 | 1.01x | 74.7% | 13.8% | 11.5% | 18.04 | 16.29 | 7.36 |
| `fp8_nvfp4_hqq2_wide` | - | - | 58.06 | 2.57x | 76.5% | 11.9% | 11.5% | 9.13 | 11.75 | 6.96 |
| `fp8_nvfp4_hqq3_deg` | - | - | 46.19 | 2.05x | 75.6% | 12.9% | 11.5% | 10.18 | 16.95 | 12.19 |
| `nvfp4_mxfp4_awq3_deg` | - | - | 50.73 | 2.25x | 78.1% | 10.4% | 11.5% | 9.66 | 15.54 | 11.79 |
| `fp8_nvfp4_hqq2_la_eager` | 1 | 0.85 | 25.90 | 1.15x | 96.0% | 2.2% | 1.8% | 24.52 | 14.42 | 7.13 |
| `fp8_nvfp4_hqq2_la_gated` | 1 | 0.85 | 53.57 | 2.37x | 79.4% | 9.1% | 11.5% | 9.13 | 11.74 | 6.96 |
| `fp8_nvfp4_hqq2_wide_la_gated` | 1 | 0.85 | 58.13 | 2.58x | 79.3% | 9.2% | 11.5% | 9.13 | 11.75 | 6.96 |
| `fp8_nvfp4_hqq2_la_oracle` | 1 | 1.00 | 53.56 | 2.37x | 80.1% | 8.4% | 11.5% | 9.13 | 11.74 | 6.96 |

### Table 3: Topic-Shifting Zipf (topic_shift_at=200, alpha=1.25) Lookahead vs. Reactive (analytical simulation, not hardware measurement)

| Policy | d | p_hit | tok/s | vs FP8 LFU | GPU Hit | NVMe Miss | Prefetch Acc | Wasted BW (GB) | Out SQNR (dB) | p05 SQNR (dB) | Upgrades |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `uniform_fp8_lfu` | - | - | 19.23 | 1.00x | 62.0% | 16.6% | - | 0.00 | 31.77 | 31.14 | 0 |
| `uniform_fp8_lru` | - | - | 19.48 | 1.01x | 60.5% | 16.0% | - | 0.00 | 31.77 | 31.14 | 0 |
| `uniform_fp8_freq_prefetch` | - | - | 19.40 | 1.01x | 66.7% | 16.0% | 29.0% | 48.19* | - | - | 0 |
| `fp8_la_gated` | 1 | 0.75 | 19.57 | 1.02x | 66.2% | 14.4% | 79.8% | 12.62 | 31.77 | 31.14 | 0 |
| `fp8_la_gated` | 1 | 0.85 | 19.93 | 1.04x | 67.0% | 13.9% | 89.1% | 7.20 | 31.77 | 31.14 | 0 |
| `fp8_la_gated` | 1 | 0.95 | 20.15 | 1.05x | 67.8% | 13.5% | 96.0% | 2.83 | 31.77 | 31.14 | 0 |
| `fp8_nvfp4_hqq2_static` | - | - | 54.78 | 2.85x | 68.2% | 12.5% | - | 0.00 | 11.54 | 6.91 | 0 |
| `fp8_nvfp4_hqq2_deg` | - | - | 50.08 | 2.60x | 70.1% | 12.5% | - | 0.00 | 9.86 | 6.87 | 466 |
| `fp8_nvfp4_hqq2_la_eager` | 1 | 0.75 | 21.06 | 1.10x | 91.7% | 3.2% | 52.0% | 82.18 | 13.70 | 7.05 | 1640 |
| `fp8_nvfp4_hqq2_la_gated` | 1 | 0.75 | 50.12 | 2.61x | 71.9% | 12.5% | 84.3% | 0.77 | 9.88 | 6.87 | 470 |
| `fp8_nvfp4_hqq2_la_gated` | 1 | 0.85 | 50.17 | 2.61x | 72.2% | 12.5% | 88.8% | 0.60 | 9.88 | 6.87 | 469 |
| `fp8_nvfp4_hqq2_la_gated` | 1 | 0.95 | 50.20 | 2.61x | 72.5% | 12.5% | 97.2% | 0.16 | 9.88 | 6.87 | 469 |
| `fp8_nvfp4_hqq2_wide_la_gated` | 1 | 0.85 | 54.29 | 2.82x | 72.1% | 12.5% | 89.2% | 0.56 | 9.90 | 6.87 | 490 |
| `fp8_nvfp4_hqq2_la_oracle` | 1 | 1.00 | 50.20 | 2.61x | 72.6% | 12.5% | 100.0% | 0.00 | 9.88 | 6.87 | 469 |

### Table 4: Temporal-Bursty Trace (burst_len=24, hot_pool=20, burst_prob=0.85) (analytical simulation, not hardware measurement)

| Policy | Base | d | p_hit | tok/s | vs FP8 LFU | GPU Hit | NVMe Miss | p95 (ms) | Out SQNR (dB) | Degraded |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `uniform_fp8_lfu` | `lfu` | - | - | 13.14 | 1.00x | 30.7% | 24.6% | 28.93 | 31.90 | 0 |
| `uniform_fp8_lru` | `lru` | - | - | 17.83 | 1.36x | 70.8% | 19.6% | 28.93 | 31.90 | 0 |
| `uniform_fp8_freq_prefetch` | `ewma` | - | - | 16.58 | 1.26x | 54.5% | 19.5% | 28.93 | - | 0 |
| `fp8_nvfp4_hqq2_deg` | `lfu` | - | - | 43.74 | 3.33x | 48.7% | 13.8% | 11.14 | 8.02 | 11153 |
| `fp8_nvfp4_hqq2_deg` | `lru` | - | - | 46.97 | 3.57x | 74.8% | 13.8% | 11.27 | 8.20 | 11400 |
| `fp8_nvfp4_hqq2_block` | `lfu` | - | - | 8.35 | 0.64x | 39.4% | 13.8% | 35.79 | 15.22 | 0 |
| `fp8_nvfp4_hqq2_la_gated` | `lru` | 1 | 0.85 | 47.05 | 3.58x | 77.5% | 13.8% | 11.27 | 8.20 | 11404 |
| `nvfp4_mxfp4_awq3_la_gated` | `lru` | 1 | 0.85 | 44.32 | 3.37x | 77.3% | 13.8% | 12.66 | 12.97 | 11288 |

### Table 5: Lookahead Gating & Cold-Prefetch Ablation on Zipf (d=1, p_hit=0.75) (analytical simulation, not hardware measurement)

| Variant | tok/s | Prefetch Acc | Issued / Skipped | Wasted BW (GB) | Contention (ms) | Out SQNR (dB) | Degraded |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| eager (no gating) | 23.49 | 45.9% | 5960 / 0 | 82.89 | 5504.6 | 14.43 | 1371 |
| bus_idle_only | 53.54 | 50.3% | 565 / 0 | 4.30 | 2658.1 | 11.74 | 3912 |
| bus_idle + conf(0.60) | 53.56 | 84.3% | 426 / 4244 | 1.02 | 2673.3 | 11.74 | 3912 |
| bus_idle + conf(0.60) + cold_pf | 53.56 | 84.3% | 426 / 4244 | 1.02 | 2673.3 | 11.74 | 3912 |
| block_for_upgrade + gated | 25.40 | 79.3% | 1061 / 4244 | 4.67 | 279.6 | 15.30 | 508 |

### Table 6: Per-Layer Dual-Precision SSD Footprint Accounting (analytical simulation, not hardware measurement)

| Profile | Hot / Warm / Cold | Master+Cold (GB) | Mult | All Distinct (GB) | Mult | Static Part. (GB) | Mult | Eq. GPU Slots (H/W/C) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `uniform_fp8` | `fp8` / `fp8` / `fp8` | 18.432 | 1.0000x | 18.432 | 1.0000x | 18.432 | 1.0000x | 32 / 32 / 32 |
| `uniform_nvfp4` | `nvfp4` / `nvfp4` / `nvfp4` | 10.368 | 0.5625x | 10.368 | 0.5625x | 10.368 | 0.5625x | 56 / 56 / 56 |
| `fp8_nvfp4_hqq2_deg` | `fp8` / `nvfp4` / `hqq_w2_g64` | 24.192 | 1.3125x | 34.560 | 1.8750x | 7.632 | 0.4141x | 32 / 56 / 102 |
| `fp8_nvfp4_hqq2_wide` | `fp8` / `nvfp4` / `hqq_w2_g64` | 24.192 | 1.3125x | 34.560 | 1.8750x | 9.012 | 0.4889x | 32 / 56 / 102 |
| `fp8_nvfp4_hqq3_deg` | `fp8` / `nvfp4` / `hqq_w3_g64` | 26.496 | 1.4375x | 36.864 | 2.0000x | 9.168 | 0.4974x | 32 / 56 / 73 |
| `nvfp4_mxfp4_awq3_deg` | `nvfp4` / `mxfp4` / `awq_w3_g64` | 18.432 | 1.0000x | 28.224 | 1.5312x | 8.664 | 0.4701x | 56 / 60 / 73 |

## 4. Idea 4 Pass/Fail Verdict & Key Findings

| Idea 4 Criterion | Status | Observed Evidence |
| --- | --- | --- |
| (1) Byte-conservation & disjointness invariants on every step | **PASS** | Runtime `assert`s enforced per step; `34` passing tests in `tests/test_dynamic_precision_moe.py` including exact bit-for-bit match against `moe_prefetch` and `moe_tiering` on uniform `FP8`. |
| (2) Hybrid `FP8(top-16)/NVFP4/2.5b` achieves `>= 2.0x` tok/s vs. uniform `FP8` LFU on Zipf(`alpha=1.25`) with activation-weighted SQNR `>= 19 dB` | **SPEED PASS / SQNR FAIL for `2.5b`** | `fp8_nvfp4_hqq2_wide_la_gated` reaches **`58.13 tok/s` (`2.58x`)**, but Out SQNR is **`11.75 dB` (`p05=6.96 dB`)**; even offline-static `fp8_nvfp4_hqq2_static` scores **`16.75 dB`**. By contrast, **`uniform_nvfp4_lfu`** clears **both** targets simultaneously: **`47.23 tok/s` (`2.09x`)**, **`20.74 dB` Out SQNR (`p05=20.15 dB`)**, and **`0.5625x` SSD footprint**. |
| (3) Lookahead beats reactive prefetch on `topic_shift_at=200` for `rho >= 0.75` | **PASS** | Fixed-precision `fp8_la_gated` beats `uniform_fp8_freq_prefetch` (`19.40 tok/s`) at `p_hit=0.75` (`19.57`), `0.85` (`19.93`), and `0.95` (`20.15`). Dynamic `fp8_nvfp4_hqq2_la_gated` hits `50.12 tok/s` (`2.61x`) at `p_hit=0.75` and `fp8_nvfp4_hqq2_wide_la_gated` hits `54.29 tok/s` (`2.82x`) at `p_hit=0.85`. |

### Takeaways

1. **Why `2.5-bit` cold experts miss the `19 dB` SQNR target:** On heavy-tailed Student-t (`df=3.5`) `(64, 64)` matrices, `hqq_w2_g64` scores only **`7.46 dB`** (`~275x` higher error power than `fp8` at `31.84 dB`). Even in `fp8_nvfp4_hqq2_static`, ~`11.5%` cold-tail lookups drag pooled Out SQNR down to `16.75 dB` (`p05=7.36 dB`). Under online `degraded_first` with idle-only upgrades, the saturated `7 GB/s` NVMe bus only completes `466-490` background upgrades during the 400-token run, lowering SQNR further to `11.74-11.75 dB` (stationary) and `9.86-9.90 dB` (topic-shift).
2. **`uniform_nvfp4_lfu` dominates the Pareto knee on balanced quality+speed+SSD:** Without dual-copy SSD bloat (`0.5625x` vs. `1.3125x` `Master+Cold` or `1.8750x` `All Distinct`), without mixed-precision kernel switching, and without degraded cold-tail spikes, `uniform_nvfp4_lfu` achieves **`47.23 tok/s` (`2.09x`)**, **`20.74 dB` pooled SQNR**, and **`20.15 dB` p05 SQNR**.
3. **Eager master-copy upgrades erase dynamic-precision speedups:** `fp8_nvfp4_hqq2_block` collapses to `22.70 tok/s` (`1.01x`) on stationary Zipf and **`8.35 tok/s` (`0.64x`)** on the temporal-bursty trace. Similarly, `fp8_nvfp4_hqq2_la_eager` drops from `53.57` to `25.90 tok/s` on Zipf (`82.89 GB` wasted BW at `p_hit=0.75`).
4. **Bus-idle + confidence gating slashes wasted BW by `98.8%`:** On Zipf (`d=1, p_hit=0.75`), adding `bus_idle_only` + `confidence_threshold=0.60` raises prefetch accuracy from `45.9%` to **`84.3%`**, cuts wasted BW from `82.89 GB` to **`1.02 GB`**, and keeps throughput at `53.56 tok/s` (vs. `23.49 tok/s` eager). In Table 5, `bus_idle + conf(0.60)` and `+ cold_pf` produce identical numbers because idle-gated NVMe prefetches almost exclusively targeted first-seen cold experts whose `desired_fmt` was already `cold_fmt`; the independent cold-prefetch bandwidth reduction is verified directly in `tests/test_dynamic_precision_moe.py::test_confidence_gating_and_cold_prefetch_ablation` (`upgrade_freq_threshold=1`).
5. **Dual-precision SSD overhead is real:** Keeping a master copy + `2.5b` cold replica consumes **`1.3125x`** SSD (`24.192 GB/layer`); materializing all three distinct copies (`FP8 + NVFP4 + 2.5b`) consumes **`1.8750x`** (`34.560 GB/layer`). Using `NVFP4` as master (`nvfp4_mxfp4_awq3_deg`) brings `Master+Cold` back to **`1.0000x` (`18.432 GB/layer`)** while delivering `50.73 tok/s` (`2.25x`) on Zipf and `44.32 tok/s` (`3.37x`) on bursty traces at `12.97-15.54 dB`.

## 5. Verification & Hardware Next Steps

- Unit/invariant suite: `OMP_NUM_THREADS=1 .venv/bin/pytest tests/test_dynamic_precision_moe.py -q` (`34 passed in 6.75s`).
- Next real-hardware validation step (not run here): measure actual `DirectIO`/`mmap` NVMe tail latency, Triton mixed-precision grouped MoE GEMV kernel-switching overhead, and real LLM perplexity/MMLU impact of `NVFP4` vs. `W3`/`W2` cold experts on a single `12-48 GB` GPU + NVMe workstation.
