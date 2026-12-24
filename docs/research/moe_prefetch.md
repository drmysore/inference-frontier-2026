# Router-Lookahead Speculative Expert Prefetch in 3-Tier MoE Offloading

> **Methodology note:** All simulator numbers in this document are produced by an **analytical discrete-event 3-tier simulation (not hardware measurement)** in [moe_prefetch.py](../../src/inference_frontier/moe_prefetch.py), extending [moe_tiering.py](../../src/inference_frontier/moe_tiering.py). External hardware measurements are explicitly attributed to their primary repo docs or papers.

## 1. Technique & Systems Context

Hierarchical MoE offloading places hot experts in GPU HBM, warm experts in host DRAM, and cold experts on NVMe SSD (e.g., `JustVugg/colibri`, `Niko1221/Strata`, `drumih/turbo-fieldfare`). Reactive caches (`LRU`, `LFU`) stall on the critical path whenever the router activates an expert missing from GPU memory.

**Router-lookahead speculative prefetch** breaks the serial dependency between layer `L` execution and layer `L+d` expert loading by applying layer `L+d`'s router weights to layer `L`'s intermediate hidden state (or post-attention representation) **at the start of layer `L`**, launching non-resident expert transfers concurrently with layer `L`'s compute and idle bus windows.

### Critical Design Property: Cache-Residency Precision Dilution

Even when a lookahead router achieves per-expert recall `p_hit`, experts that are **already resident in GPU memory** generate no transfer. Prefetch only runs on predicted *misses*, so effective speculative transfer precision is diluted by the backing cache's GPU hit rate `h_gpu`:

$$\text{Prefetch Accuracy} \approx \frac{p_{\text{hit}}(1 - h_{\text{gpu}})}{p_{\text{hit}}(1 - h_{\text{gpu}}) + (1 - p_{\text{hit}})(1 - h_{\text{gpu}}^{\text{wrong}})}$$

With `h_gpu = 0.688` (Zipf `lfu`) and uniform mispredictions (`h_gpu^wrong = 32/378 = 0.085`), a router with `p_hit = 0.70` produces only `~0.22` true misses vs `~0.27` false misses per slot—yielding **44% transfer accuracy** despite 70% router recall. This explains why speculative prefetch **helps** low-residency hosts and **hurts** high-residency hosts unless gated.

## 2. Prior Work & Production Implementations

| System / Paper | Mechanism | Reported Observation (Cited Source) |
| --- | --- | --- |
| **Pre-gated MoE** (Hwang et al., ISCA 2024, [arXiv:2308.12066](https://arxiv.org/abs/2308.12066)) | Adds a pre-gating function predicting the next MoE block's experts to overlap CPU-to-GPU migration with computation. | Co-designed architecture preserving model quality while reducing GPU memory footprint via single-GPU offloading. |
| **SiDA-MoE** (Du et al., MLSys 2024, [arXiv:2310.18859](https://arxiv.org/abs/2310.18859)) | Offline-trained hash predictor forecasts active experts to keep them on GPU and offload dormant experts to host RAM. | Reports up to 99% activation prediction accuracy, up to 3.93x throughput, up to 72% latency reduction, and up to 80% GPU memory savings (down to 1% quality drop). |
| **ProMoE** (Song et al., 2024, [arXiv:2410.22134](https://arxiv.org/abs/2410.22134)) | Learned CPU predictor (~200 us) with **stride prefetching** (distance +1), chunked prefetching, early preemption, and reordered inference. | Reports avg 2.20x prefill (up to 3.21x) and 2.07x decode (up to 5.02x) speedups vs reactive offloading; notes stride +1 reduces predictor accuracy by ~5%. |
| **JustVugg/colibri** (`docs/tuning.md`, `README.md`) | `PILOT=1` applies layer `L+1`'s router to layer `L`'s post-attention state on a dedicated I/O thread; `PILOT_REAL=1` moves loads off the critical path; `PILOT_TWO=1` folds in the shared expert. | Reports GLM-5.2 routing recalls **71.6%** of true top-8 one layer ahead (vs 41.3% copying prior token), `+11pp` hit rate with `PILOT_REAL=1` on a big-cache host, `+3%` recall with `PILOT_TWO=1`, and warns hint-only `PILOT` can be net negative on disk-saturated hosts. Dual NVMe striping measured `+37.5%` decode. |
| **Niko1221/Strata** (`docs/UNSLOTH_Q4.md`) | `STRATA_LOOKAHEAD=1` applies next layer's router to current layer's input to issue OS page readahead (`STRATA_LOOKAHEAD_K=10`). | On a 40 GiB RAM-budgeted run, routing-aware prefetch added a mean of **+14%** (6.9 to 7.9 tok/s); roughly half of SSD reads were predicted. |
| **drumih/turbo-fieldfare** (`docs/BENCHMARKS.md`, `SYSTEM_DESIGN.md`, `03-expert-cache-prediction-and-layout.md`) | `--early-expert-read router` evaluates `L+1`'s router on `L`'s input into a **separate staging buffer**, adopting exact misses before Metal binding. Rejects cross-layer ID copying (Jaccard 0.039, 7% hit) and in-pool Markov prefetch (collapsed 5.413 to 2.256 tok/s). | Same-binary A/B (16 LFU slots): **+12.6% to +14.3%** (short), **+11.2% to +12.7%** (medium), **+12.3% to +13.1%** (long) on 8 GB M2 Air; **-4.1% to -3.4%** (short), **-5.1% to -4.4%** (medium), **-12.5% to -9.9%** (long) on 24 GB M5 Pro. |

## 3. Analytical 3-Tier Simulation Results

Command executed (single-threaded CPU):

```bash
OMP_NUM_THREADS=1 PYTHONPATH=src .venv/bin/python -c "from inference_frontier.moe_prefetch import run_benchmark; print(run_benchmark())"
```

Our simulator uses a dedicated per-layer staging buffer (no cache pollution from wrong guesses), gap-filling interval queues (`_BusQueue`) so NVMe reads do not falsely block PCIe during their storage phase, and concurrent prefetch launch at `step_start_ms` after foreground demand registration. When `lookahead_depth=0`, results match aggregated `moe_tiering.simulate_moe_tiering` exactly (verified in `tests/test_moe_prefetch.py`).

### Exact Benchmark Output (Analytical Simulation, Not Hardware Measurement)

## Analytical 3-Tier MoE Router-Lookahead Simulation (not hardware measurement)

Config: `num_experts=384`, `active_k=6`, `expert_size_mb=48.0`, `gpu_slots=32` (1.54 GB/layer), `ram_slots=128` (6.14 GB/layer), `gpu_bw=1000` GB/s, `pcie_bw=32` GB/s (1.50 ms/expert), `nvme_bw=7` GB/s (6.86 ms/expert), `num_layers=12`, `num_tokens=200`, `seed=0`. Backing cache for `router_lookahead`: `lfu`.

Baselines (`lru`, `lfu`, `frequency_prefetch`) aggregate `moe_tiering.simulate_moe_tiering` independently per layer. Asterisk (`*`) on `frequency_prefetch` wasted BW indicates exact combined `(issued - hits) * expert_size_bytes` (unsplit across PCIe/NVMe). `p_hit=1.00` rows show the oracle router ceiling.

### Table 1: Zipf trace, NVMe-constrained (alpha=1.25, ram_slots=128, nvme_bw=7 GB/s, compute_overhead_ms=0.05)

| Policy | d | p_hit | tok/s | vs LRU | GPU Hit | RAM Hit | NVMe Miss | Prefetch Acc | Wasted BW (GB) | Contention (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `lru` | - | - | 9.06 | 1.00x | 60.5% | 21.8% | 17.7% | - | 0.00 | - |
| `lfu` | - | - | 9.43 | 1.04x | 68.8% | 13.7% | 17.6% | - | 0.00 | - |
| `frequency_prefetch` | - | - | 9.10 | 1.00x | 67.7% | 14.7% | 17.6% | 19.2% | 40.90* | - |
| `router_lookahead` | 1 | 0.50 | 3.93 | 0.43x | 84.0% | 7.0% | 9.0% | 24.8% | 554.40 | 26066.2 |
| `router_lookahead` | 1 | 0.70 | 5.31 | 0.59x | 90.6% | 4.0% | 5.4% | 44.0% | 332.26 | 13946.2 |
| `router_lookahead` | 1 | 0.85 | 7.19 | 0.79x | 95.2% | 2.0% | 2.8% | 66.0% | 163.82 | 5962.6 |
| `router_lookahead` | 1 | 0.95 | 9.27 | 1.02x | 98.2% | 0.8% | 1.0% | 86.1% | 56.78 | 1805.9 |
| `router_lookahead` | 1 | 1.00 | 10.83 | 1.20x | 100.0% | 0.0% | 0.0% | 100.0% | 0.00 | 0.0 |
| `router_lookahead` | 2 | 0.50 | 3.91 | 0.43x | 83.9% | 7.0% | 9.1% | 24.6% | 556.90 | 31969.6 |
| `router_lookahead` | 2 | 0.70 | 5.30 | 0.59x | 90.4% | 4.1% | 5.5% | 43.9% | 333.17 | 19463.3 |
| `router_lookahead` | 2 | 0.85 | 7.29 | 0.80x | 95.4% | 1.9% | 2.7% | 66.0% | 164.35 | 8501.9 |
| `router_lookahead` | 2 | 0.95 | 9.42 | 1.04x | 98.3% | 0.7% | 0.9% | 86.2% | 57.50 | 2935.5 |
| `router_lookahead` | 2 | 1.00 | 11.23 | 1.24x | 99.9% | 0.0% | 0.1% | 100.0% | 0.00 | 39.6 |

### Table 2: Temporal-bursty trace, NVMe-constrained (burst_len=24, hot_pool=20, burst_prob=0.85, ram_slots=128, nvme_bw=7 GB/s, compute_overhead_ms=0.05)

| Policy | d | p_hit | tok/s | vs LRU | GPU Hit | RAM Hit | NVMe Miss | Prefetch Acc | Wasted BW (GB) | Contention (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `lru` | - | - | 8.09 | 1.00x | 70.1% | 8.0% | 21.9% | - | 0.00 | - |
| `lfu` | - | - | 7.18 | 0.89x | 38.5% | 39.3% | 22.2% | - | 0.00 | - |
| `frequency_prefetch` | - | - | 7.62 | 0.94x | 55.2% | 22.8% | 22.0% | 41.6% | 28.51* | - |
| `router_lookahead` | 1 | 0.50 | 3.60 | 0.45x | 69.1% | 19.6% | 11.3% | 39.6% | 556.75 | 30607.4 |
| `router_lookahead` | 1 | 0.70 | 4.72 | 0.58x | 81.3% | 12.1% | 6.6% | 60.6% | 333.46 | 18259.4 |
| `router_lookahead` | 1 | 0.85 | 6.12 | 0.76x | 91.0% | 5.7% | 3.3% | 79.2% | 164.98 | 9290.5 |
| `router_lookahead` | 1 | 0.95 | 7.46 | 0.92x | 96.7% | 2.2% | 1.1% | 92.4% | 57.74 | 3427.7 |
| `router_lookahead` | 1 | 1.00 | 8.38 | 1.04x | 100.0% | 0.0% | 0.0% | 100.0% | 0.00 | 0.0 |
| `router_lookahead` | 2 | 0.50 | 3.60 | 0.44x | 69.3% | 19.9% | 10.8% | 40.0% | 554.35 | 35990.0 |
| `router_lookahead` | 2 | 0.70 | 4.74 | 0.59x | 81.2% | 12.0% | 6.8% | 60.5% | 333.31 | 24189.0 |
| `router_lookahead` | 2 | 0.85 | 6.24 | 0.77x | 90.7% | 5.8% | 3.5% | 79.3% | 162.62 | 13572.5 |
| `router_lookahead` | 2 | 0.95 | 7.72 | 0.95x | 96.7% | 2.0% | 1.3% | 92.4% | 56.78 | 5910.8 |
| `router_lookahead` | 2 | 1.00 | 8.79 | 1.09x | 99.9% | 0.0% | 0.1% | 100.0% | 0.00 | 39.6 |

### Table 3: Zipf trace, dual-NVMe warm-RAM compute-overlapped (ram_slots=256, nvme_bw=14 GB/s, compute_overhead_ms=1.50)

| Policy | d | p_hit | tok/s | vs LRU | GPU Hit | RAM Hit | NVMe Miss | Prefetch Acc | Wasted BW (GB) | Contention (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `lru` | - | - | 14.85 | 1.00x | 60.5% | 22.5% | 17.0% | - | 0.00 | - |
| `lfu` | - | - | 15.65 | 1.05x | 68.8% | 14.2% | 17.0% | - | 0.00 | - |
| `frequency_prefetch` | - | - | 14.74 | 0.99x | 67.7% | 15.3% | 17.0% | 17.7% | 44.11* | - |
| `router_lookahead` | 1 | 0.50 | 7.99 | 0.54x | 84.0% | 7.3% | 8.7% | 24.8% | 546.96 | 12167.0 |
| `router_lookahead` | 1 | 0.70 | 10.62 | 0.72x | 90.6% | 4.2% | 5.2% | 44.0% | 327.98 | 6672.1 |
| `router_lookahead` | 1 | 0.85 | 13.94 | 0.94x | 95.2% | 2.0% | 2.8% | 66.0% | 161.47 | 2882.5 |
| `router_lookahead` | 1 | 0.95 | 17.37 | 1.17x | 98.2% | 0.8% | 1.0% | 86.1% | 55.82 | 919.7 |
| `router_lookahead` | 1 | 1.00 | 19.73 | 1.33x | 100.0% | 0.0% | 0.0% | 100.0% | 0.00 | 0.0 |
| `router_lookahead` | 2 | 0.50 | 7.95 | 0.54x | 83.9% | 7.3% | 8.8% | 24.6% | 549.46 | 15093.4 |
| `router_lookahead` | 2 | 0.70 | 10.64 | 0.72x | 90.4% | 4.3% | 5.3% | 43.9% | 328.90 | 9456.5 |
| `router_lookahead` | 2 | 0.85 | 14.36 | 0.97x | 95.4% | 2.0% | 2.6% | 66.0% | 161.57 | 4448.9 |
| `router_lookahead` | 2 | 0.95 | 18.13 | 1.22x | 98.3% | 0.8% | 0.9% | 86.2% | 56.21 | 1581.1 |
| `router_lookahead` | 2 | 1.00 | 21.10 | 1.42x | 99.9% | 0.0% | 0.1% | 100.0% | 0.00 | 19.1 |

### Table 4: Zipf ablation at d=1 (ram_slots=128, compute_overhead_ms=0.05, vs eager uniform-mispred)

| Variant | p_hit | tok/s | GPU Hit | RAM Hit | NVMe Miss | Prefetch Acc | Wasted BW (GB) | Contention (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| eager / uniform | 0.50 | 3.93 | 84.0% | 7.0% | 9.0% | 24.8% | 554.40 | 26066.2 |
| bus_idle_only / uniform | 0.50 | 8.77 | 70.7% | 12.2% | 17.1% | 26.2% | 58.99 | 1959.7 |
| eager / marginal | 0.50 | 5.95 | 84.3% | 6.8% | 8.9% | 35.0% | 308.59 | 14088.4 |
| nvme_to_ram only / uniform | 0.50 | 3.93 | 75.4% | 15.6% | 9.0% | 24.8% | 320.64 | 25937.4 |
| eager / uniform | 0.70 | 5.31 | 90.6% | 4.0% | 5.4% | 44.0% | 332.26 | 13946.2 |
| bus_idle_only / uniform | 0.70 | 9.03 | 72.6% | 11.0% | 16.4% | 48.1% | 43.87 | 1719.0 |
| eager / marginal | 0.70 | 7.17 | 90.7% | 3.9% | 5.4% | 56.4% | 185.52 | 8653.6 |
| nvme_to_ram only / uniform | 0.70 | 5.32 | 78.4% | 16.2% | 5.4% | 44.0% | 191.86 | 13855.1 |

## 4. Key Takeaways

1. **Hit rate alone is a misleading KPI for speculative prefetch.** At `p_hit=0.70, d=1` on Table 1, `router_lookahead` lifts GPU hit rate from `68.8%` (`lfu`) to `90.6%` and cuts demand NVMe misses from `17.6%` to `5.4%`, yet **reduces throughput by 44%** (`9.43 -> 5.31 tok/s`) because wasted speculative NVMe reads (`332.26 GB` combined wasted BW) saturate the 7 GB/s NVMe link and stall demand transfers (`13.95 s` contention).
2. **Bus-idle gating rescues eager lookahead.** Issuing only when the target link is idle (`bus_idle_only=True`, Table 4) cuts wasted BW by **89%** (`554.40 -> 58.99 GB`) and contention by **92%** (`26.07 -> 1.96 s`) at `p_hit=0.50`, lifting throughput from `3.93` to `8.77 tok/s`.
3. **Overlap headroom determines the accuracy breakeven.** In the NVMe-constrained 7 GB/s config (Table 1), `router_lookahead` needs `p_hit >= 0.95` at `d=2` (`9.42 tok/s`) just to match reactive `lfu` (`9.43 tok/s`), with an oracle ceiling of `11.23 tok/s` (`1.19x` over `lfu`). In the dual-NVMe + 1.50 ms compute-overlapped config (Table 3), `p_hit=0.95` beats `lfu` by **+11%** (`d=1`, `17.37` vs `15.65 tok/s`) and **+16%** (`d=2`, `18.13 tok/s`), with an oracle ceiling of `21.10 tok/s` (`1.35x` over `lfu`). Note that in real models, `d=2` also incurs accuracy decay relative to `d=1` (e.g., ~5% in ProMoE).
4. **Workload burstiness exposes `lfu` weakness and raises prefetch precision.** On Table 2, `lru` (`8.09 tok/s`, `70.1%` GPU hit) outperforms `lfu` (`7.18 tok/s`, `38.5%` GPU hit) and `frequency_prefetch` (`7.62 tok/s`), while `router_lookahead` achieves higher transfer precision (`60.6%` vs `44.0%` at `p_hit=0.70`) because fewer true predictions are already GPU-resident.
5. **NVMe bandwidth, not PCIe, dominates the cost of misprediction.** Dropping PCIe promotion for speculative NVMe reads (`nvme_to_ram only`) cuts wasted bytes by 42% (`554.40 -> 320.64 GB` at `p_hit=0.50`) but leaves throughput unchanged (`3.93 tok/s`).

## 5. Cost Implications

- **Hardware capex vs. software ROI:** In consumer/workstation 3-tier deployments (no multi-GPU HBM cluster), reactive `lfu` (`9.43 tok/s` Zipf) or `lru` (`8.09 tok/s` bursty) delivers better throughput-per-dollar than *ungated* low-accuracy lookahead. Speculative lookahead earns positive ROI primarily when paired with **dual-NVMe striping** or **larger RAM tiers** (matching `colibri` and `Strata` hardware guidelines) plus confidence/bus-idle gating.
- **Read-amplification (not TBW write wear):** Expert weights are read-only, so wasted prefetches do not consume SSD write endurance (TBW) directly—unless the OS page cache spills dirty anonymous memory under pressure. Instead, wasted NVMe reads burn **read IOPS, host energy, and tail latency**. At `p_hit=0.70` eager uniform misprediction in Table 1, `332.26 GB` wasted over `200` tokens equals `1.66 GB/token` of avoidable bus traffic (compared to `0.00 GB/token` wasted for `lru`/`lfu`).
- **Implication for model-system co-design:** Pushing effective `p_hit` from `0.70` to `0.95+` (via calibrated Pre-gated MoE / ProMoE / SiDA-style predictors, or gating only the top confident missed expert as in `turbo-fieldfare`) turns router lookahead from a `-44%` regression into a `+11%` to `+16%` throughput gain in balanced dual-NVMe hosts—without adding VRAM.
