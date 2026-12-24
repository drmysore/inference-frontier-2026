# Confidence- and Entropy-Gated MoE Router-Lookahead Prefetch (Wave 2)

> **Methodology note:** Every throughput, latency, hit-rate, bandwidth, and calibration number produced by this module comes from **analytical simulation, not hardware measurement** on CPU (`x86_64`, Python 3.12.16, PyTorch 2.16.0+cpu, NumPy 2.5.5, 1 thread) via [confident_moe_prefetch.py](../../src/inference_frontier/confident_moe_prefetch.py), extending Wave-1 [moe_prefetch.py](../../src/inference_frontier/moe_prefetch.py), [moe_tiering.py](../../src/inference_frontier/moe_tiering.py), and [traces.py](../../src/inference_frontier/traces.py). External system observations are cited only from sources already documented in [moe_prefetch.md](./moe_prefetch.md).

## 1. Motivation: Fixing Wave-1's Wasted-Bandwidth Stall

In Wave-1 [moe_prefetch.md](./moe_prefetch.md) (Table 1, Zipf `alpha=1.25`, `ram_slots=128`, `nvme_bw=7 GB/s`, `d=1`), ungated eager router-lookahead prefetch (`wave1_eager`) collapsed throughput at moderate router accuracy due to **cache-residency precision dilution** and head-of-line NVMe queue saturation:

- At `p_hit=0.50`: `wave1_eager` achieved `84.0%` GPU hit rate yet fell to **`3.93 tok/s`** (`0.43x` vs. `lru` `9.06 tok/s`, vs. `lfu` `9.43 tok/s`), wasting **`554.40 GB`** of speculative bandwidth and causing **`26,066.2 ms`** of bus contention stall.
- At `p_hit=0.70`: `5.31 tok/s`, `332.26 GB` wasted, `13,946.2 ms` contention.
- At `p_hit=0.85`: `7.19 tok/s`, `163.82 GB` wasted, `5,962.6 ms` contention.
- Wave-1's `bus_idle_only=True` mitigation rescued `p_hit=0.50` to `8.77 tok/s` (`58.99 GB` wasted) but still fell short of reactive `lfu` (`9.43 tok/s`) until `p_hit=0.95` (`9.60 tok/s`).

This Wave-2 module adds **confidence gating**, **normalized logit-entropy gating**, **top-`m` capping**, **bus-idle gating**, and **eviction pinning protection** (with priority for unconsumed speculative prefetches over resident-only predictions), evaluated against exact Wave-1 baselines.

## 2. Simulator & Calibrated Router Model Design

### 2.1 Non-Oracle Calibrated Lookahead Logit Model (`fit_router_calibrator`)

Rather than peeking at ground-truth active labels when deciding whether to prefetch, `confident_moe_prefetch.py` models a noisy layer `L + d` router producing logits $z \in \mathbb{R}^{E}$ (`E=384`, `k=6`):

- Active experts receive signal $\mu_s + \varepsilon_i$, inactive experts receive $\varepsilon_i$, with $\varepsilon_i \sim \mathcal{N}(0, 1)$.
- Step-level predictability follows a smooth log-normal SNR multiplier (default `snr_sigma=0.35`, mean 1):
  $$\mu_s = \mu_{\text{base}} \exp\!\left(\sigma g_s - \tfrac{1}{2}\sigma^2\right), \qquad g_s \sim \mathcal{N}(0, 1)$$
- $\mu_{\text{base}}$ is solved by bisection on a fixed common-random-draw batch so mean top-`k` recall matches the target `p_hit`.
- **Normalized Shannon entropy** is computed from the temperature-scaled softmax distribution over all $E$ experts:
  $$H_{\text{norm}}(z; T) = \frac{-\sum_{i=1}^{E} p_i^{\text{sm}} \log p_i^{\text{sm}}}{\log E} \in [0, 1], \qquad p^{\text{sm}} = \operatorname{softmax}(z / T)$$
  For uniform mass over `k=6` experts out of `E=384`, $\ln 6 / \ln 384 \approx 0.301$ (individual peaked draws can dip slightly lower when one logit dominates).
- Because softmax probabilities sum to 1 across all $E$ experts rather than representing per-expert marginal activation probabilities, a two-feature PyTorch logistic calibrator (L-BFGS minimizing BCE + mild L2 penalty) maps $(z_i, H_{\text{norm}})$ for the top-`k` candidates to calibrated marginal probabilities $\hat{p}_i \in (0, 1)$ on a held-out calibration seed (`cal_seed=42`). Out-of-sample Expected Calibration Error (ECE) and Brier score are measured on an independent validation seed (`cal_seed + 1`).
- At gate time, the policy inspects **only** $(\hat{p}_i, H_{\text{norm}})$ (zero oracle access):
  - `gate_mode="and"`: prefetch iff $\hat{p}_i \ge \tau_p$ AND $H_{\text{norm}} \le \tau_H$.
  - `gate_mode="or"`: prefetch iff $\hat{p}_i \ge \tau_p$ OR $H_{\text{norm}} \le \tau_H$.
- `miscalibration_scale` multiplies predicted log-odds before `sigmoid` to simulate overconfident uncalibrated routers (inflating `eval_ece` without changing candidate ranking).

### 2.2 Eviction Pinning Protection & Staging Isolation

Two staging modes are modeled for conservation-exact comparison (`prefetch_hits + prefetch_wasted == prefetch_issued` always holds):

- **`separate_stage=True` (default):** Mirrors Wave-1 `moe_prefetch.py` and `drumih/turbo-fieldfare`'s separate staging buffer, preventing wrong-guess cache pollution while still allowing lookahead pins for already-resident predicted experts.
- **`separate_stage=False` (shared pool):** Completed speculative prefetches enter the resident GPU/RAM cache before their target step, exposing both **cache pollution** (`pollution_evictions`) and **premature eviction before use** (`prefetched_evicted_before_use`).
- When `pin_prefetched=True` (bounded by `max_pin_fraction=0.5`), unconsumed speculative prefetches take **pinning priority** over resident-only predictions when the pin cap fills, preventing priority inversion in LRU pools.

### 2.3 Prior-Work Context (from [moe_prefetch.md](./moe_prefetch.md))

- **Pre-gated MoE** (Hwang et al., ISCA 2024, [arXiv:2308.12066](https://arxiv.org/abs/2308.12066)): co-designed pre-gating function overlapping CPU-to-GPU migration with computation.
- **SiDA-MoE** (Du et al., MLSys 2024, [arXiv:2310.18859](https://arxiv.org/abs/2310.18859)): offline-trained hash predictor for GPU/host-RAM placement.
- **ProMoE** (Song et al., 2024, [arXiv:2410.22134](https://arxiv.org/abs/2410.22134)): learned CPU predictor (~200 us) with stride prefetching and early preemption.
- **`JustVugg/colibri`**, **`Niko1221/Strata`**, **`drumih/turbo-fieldfare`**: production lookahead routers documented in [moe_prefetch.md](./moe_prefetch.md), where `turbo-fieldfare` reports gains on an 8 GB M2 Air (+11.2% to +14.3%) and regressions on a 24 GB M5 Pro (-3.4% to -12.5%) — motivating calibrated gating.

## 3. Verification & Benchmark Output

Commands executed:

```bash
OMP_NUM_THREADS=1 .venv/bin/pytest tests/test_confident_moe_prefetch.py -q
# 26 passed in 82.37s (0:01:22)

OMP_NUM_THREADS=1 PYTHONPATH=src .venv/bin/python -c "from inference_frontier.confident_moe_prefetch import run_benchmark; print(run_benchmark())"
```

Verbatim output of `run_benchmark()` (**analytical simulation, not hardware measurement**):

### Wave-2 Confidence- & Entropy-Gated MoE Router-Lookahead (analytical simulation, not hardware measurement)

Environment: `x86_64`, `Python 3.12.16`, `PyTorch 2.16.0+cpu`, `NumPy 2.5.5`, CPU-only, 1 thread. All throughput, latency, and bandwidth figures are analytical simulation, not hardware measurement.

Config: `num_experts=384`, `active_k=6`, `expert_size_mb=48.0`, `gpu_slots=32`, `ram_slots=128`, `pcie_bw=32` GB/s, `nvme_bw=7` GB/s, `num_layers=12`, `num_tokens=200`, `d=1`, `snr_sigma=0.35`, `base_policy=lfu`, `seed=0`.

Out-of-sample logistic calibrators (`(z_topk, H_norm) -> P(active)`): `p_hit=0.50` (val recall `0.509`, ECE `0.0124`, Brier `0.1670`); `p_hit=0.70` (val recall `0.704`, ECE `0.0131`, Brier `0.1249`); `p_hit=0.85` (val recall `0.846`, ECE `0.0138`, Brier `0.0759`); `p_hit=0.95` (val recall `0.943`, ECE `0.0076`, Brier `0.0299`).

Note: `wave1_eager` and `wave1_bus_idle` call `moe_prefetch.simulate_router_lookahead` directly (matching Wave-1 verbatim). Asterisk (`*`) on `frequency_prefetch` marks unsplit PCIe+NVMe wasted bytes.

### Table 1: Zipf trace — tau_p & gating sweep (alpha=1.25, ram_slots=128, nvme_bw=7 GB/s, d=1)

| Policy | p_hit | tau_p | tau_H | tok/s | vs LRU | GPU Hit | NVMe Miss | Gate Pass | Prefetch Acc | Wasted BW (GB) | Contention (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `lru` | - | - | - | 9.06 | 1.00x | 60.5% | 17.7% | - | - | 0.00 | - |
| `lfu` | - | - | - | 9.43 | 1.04x | 68.8% | 17.6% | - | - | 0.00 | - |
| `frequency_prefetch` | - | - | - | 9.10 | 1.00x | 67.7% | 17.6% | - | 19.2% | 40.90* | - |
| `wave1_eager` | 0.50 | - | - | 3.93 | 0.43x | 84.0% | 9.0% | 100.0% | 24.8% | 554.40 | 26066.2 |
| `wave1_bus_idle` | 0.50 | - | - | 8.77 | 0.97x | 70.7% | 17.1% | 100.0% | 26.2% | 58.99 | 1959.7 |
| `conf_gate` | 0.50 | 0.00 | 1.00 | 3.92 | 0.43x | 84.8% | 8.2% | 100.0% | 25.8% | 553.10 | 26720.2 |
| `conf_gate` | 0.50 | 0.50 | 1.00 | 8.13 | 0.90x | 79.4% | 11.4% | 42.6% | 58.0% | 93.17 | 5652.8 |
| `conf_gate` | 0.50 | 0.70 | 1.00 | 9.25 | 1.02x | 76.8% | 12.9% | 28.5% | 75.8% | 30.43 | 2531.1 |
| `conf_gate` | 0.50 | 0.85 | 1.00 | 9.59 | 1.06x | 74.3% | 14.3% | 18.8% | 89.3% | 7.54 | 1465.1 |
| `conf_gate` | 0.50 | 0.95 | 1.00 | 9.58 | 1.06x | 71.9% | 15.8% | 10.7% | 96.8% | 1.25 | 704.4 |
| `conf+ent+idle+pin` | 0.50 | 0.85 | 0.85 | 9.47 | 1.05x | 69.7% | 17.1% | 14.1% | 92.5% | 0.91 | 178.8 |
| `wave1_eager` | 0.70 | - | - | 5.31 | 0.59x | 90.6% | 5.4% | 100.0% | 44.0% | 332.26 | 13946.2 |
| `wave1_bus_idle` | 0.70 | - | - | 9.03 | 1.00x | 72.6% | 16.4% | 100.0% | 48.1% | 43.87 | 1719.0 |
| `conf_gate` | 0.70 | 0.00 | 1.00 | 5.33 | 0.59x | 91.0% | 4.7% | 100.0% | 44.8% | 328.61 | 13597.2 |
| `conf_gate` | 0.70 | 0.50 | 1.00 | 8.23 | 0.91x | 87.9% | 6.5% | 69.7% | 70.0% | 98.35 | 5609.5 |
| `conf_gate` | 0.70 | 0.70 | 1.00 | 9.38 | 1.04x | 85.3% | 8.0% | 56.5% | 83.6% | 39.17 | 3495.7 |
| `conf_gate` | 0.70 | 0.85 | 1.00 | 9.87 | 1.09x | 82.6% | 9.4% | 45.5% | 92.7% | 13.39 | 2498.6 |
| `conf_gate` | 0.70 | 0.95 | 1.00 | 9.95 | 1.10x | 79.2% | 11.5% | 33.8% | 98.4% | 1.97 | 1668.7 |
| `conf+ent+idle+pin` | 0.70 | 0.85 | 0.85 | 9.60 | 1.06x | 71.8% | 16.1% | 39.5% | 95.0% | 1.82 | 516.2 |
| `wave1_eager` | 0.85 | - | - | 7.19 | 0.79x | 95.2% | 2.8% | 100.0% | 66.0% | 163.82 | 5962.6 |
| `wave1_bus_idle` | 0.85 | - | - | 9.23 | 1.02x | 74.2% | 15.9% | 100.0% | 67.0% | 29.86 | 1573.0 |
| `conf_gate` | 0.85 | 0.00 | 1.00 | 7.15 | 0.79x | 95.2% | 2.6% | 100.0% | 65.4% | 167.47 | 6025.1 |
| `conf_gate` | 0.85 | 0.50 | 1.00 | 8.84 | 0.98x | 93.7% | 3.4% | 87.2% | 80.1% | 74.02 | 3400.9 |
| `conf_gate` | 0.85 | 0.70 | 1.00 | 9.75 | 1.08x | 92.0% | 4.3% | 78.1% | 89.6% | 32.02 | 2487.8 |
| `conf_gate` | 0.85 | 0.85 | 1.00 | 10.22 | 1.13x | 90.0% | 5.4% | 69.5% | 95.9% | 10.56 | 1999.8 |
| `conf_gate` | 0.85 | 0.95 | 1.00 | 10.29 | 1.14x | 86.7% | 7.3% | 58.6% | 99.2% | 1.68 | 1728.0 |
| `conf+ent+idle+pin` | 0.85 | 0.85 | 0.85 | 9.70 | 1.07x | 73.8% | 15.3% | 66.1% | 96.8% | 1.97 | 771.1 |
| `wave1_eager` | 0.95 | - | - | 9.27 | 1.02x | 98.2% | 1.0% | 100.0% | 86.1% | 56.78 | 1805.9 |
| `wave1_bus_idle` | 0.95 | - | - | 9.60 | 1.06x | 75.6% | 14.9% | 100.0% | 85.9% | 12.43 | 1196.4 |
| `conf_gate` | 0.95 | 0.00 | 1.00 | 9.17 | 1.01x | 98.3% | 1.0% | 100.0% | 85.8% | 59.28 | 1885.1 |
| `conf_gate` | 0.95 | 0.50 | 1.00 | 9.84 | 1.09x | 97.9% | 1.3% | 96.2% | 91.4% | 32.88 | 1365.0 |
| `conf_gate` | 0.95 | 0.70 | 1.00 | 10.27 | 1.13x | 97.2% | 1.6% | 92.8% | 95.4% | 16.56 | 1127.9 |
| `conf_gate` | 0.95 | 0.85 | 1.00 | 10.51 | 1.16x | 96.3% | 2.0% | 89.1% | 97.9% | 7.10 | 938.7 |
| `conf_gate` | 0.95 | 0.95 | 1.00 | 10.60 | 1.17x | 94.6% | 3.0% | 83.0% | 99.6% | 1.39 | 1161.1 |
| `conf+ent+idle+pin` | 0.95 | 0.85 | 0.85 | 9.79 | 1.08x | 75.6% | 14.7% | 87.6% | 98.9% | 1.01 | 883.8 |

### Table 2: Temporal-bursty trace — tau_p & gating sweep (burst_len=24, hot_pool=20, burst_prob=0.85, ram_slots=128, nvme_bw=7 GB/s, d=1)

| Policy | p_hit | tau_p | tau_H | tok/s | vs LRU | GPU Hit | NVMe Miss | Gate Pass | Prefetch Acc | Wasted BW (GB) | Contention (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `lru` | - | - | - | 8.09 | 1.00x | 70.1% | 21.9% | - | - | 0.00 | - |
| `lfu` | - | - | - | 7.18 | 0.89x | 38.5% | 22.2% | - | - | 0.00 | - |
| `frequency_prefetch` | - | - | - | 7.62 | 0.94x | 55.2% | 22.0% | - | 41.6% | 28.51* | - |
| `wave1_eager` | 0.50 | - | - | 3.60 | 0.45x | 69.1% | 11.3% | 100.0% | 39.6% | 556.75 | 30607.4 |
| `wave1_bus_idle` | 0.50 | - | - | 6.92 | 0.86x | 40.4% | 21.3% | 100.0% | 29.9% | 54.62 | 1761.3 |
| `conf_gate` | 0.50 | 0.00 | 1.00 | 3.61 | 0.45x | 69.2% | 10.9% | 100.0% | 40.1% | 549.22 | 31079.7 |
| `conf_gate` | 0.50 | 0.50 | 1.00 | 6.63 | 0.82x | 59.5% | 14.5% | 42.6% | 73.1% | 92.93 | 7364.7 |
| `conf_gate` | 0.50 | 0.70 | 1.00 | 7.24 | 0.90x | 54.2% | 16.3% | 28.5% | 86.4% | 29.38 | 4035.3 |
| `conf_gate` | 0.50 | 0.85 | 1.00 | 7.38 | 0.91x | 49.6% | 17.9% | 18.8% | 94.2% | 7.92 | 2441.6 |
| `conf_gate` | 0.50 | 0.95 | 1.00 | 7.34 | 0.91x | 44.8% | 19.7% | 10.7% | 98.4% | 1.15 | 1279.0 |
| `conf+ent+idle+pin` | 0.50 | 0.85 | 0.85 | 7.24 | 0.90x | 39.6% | 21.6% | 14.1% | 94.4% | 0.86 | 216.3 |
| `wave1_eager` | 0.70 | - | - | 4.72 | 0.58x | 81.3% | 6.6% | 100.0% | 60.6% | 333.46 | 18259.4 |
| `wave1_bus_idle` | 0.70 | - | - | 7.11 | 0.88x | 41.7% | 20.4% | 100.0% | 50.7% | 40.18 | 1657.7 |
| `conf_gate` | 0.70 | 0.00 | 1.00 | 4.76 | 0.59x | 81.6% | 6.5% | 100.0% | 61.4% | 325.58 | 18417.2 |
| `conf_gate` | 0.70 | 0.50 | 1.00 | 6.75 | 0.84x | 75.6% | 8.6% | 69.7% | 81.9% | 98.40 | 8368.5 |
| `conf_gate` | 0.70 | 0.70 | 1.00 | 7.42 | 0.92x | 70.7% | 10.2% | 56.5% | 90.8% | 39.07 | 5936.3 |
| `conf_gate` | 0.70 | 0.85 | 1.00 | 7.64 | 0.94x | 65.3% | 12.2% | 45.5% | 96.2% | 12.67 | 4463.2 |
| `conf_gate` | 0.70 | 0.95 | 1.00 | 7.63 | 0.94x | 58.9% | 14.6% | 33.8% | 99.1% | 2.16 | 3369.6 |
| `conf+ent+idle+pin` | 0.70 | 0.85 | 0.85 | 7.33 | 0.91x | 41.1% | 20.6% | 39.5% | 94.6% | 1.97 | 622.5 |
| `wave1_eager` | 0.85 | - | - | 6.12 | 0.76x | 91.0% | 3.3% | 100.0% | 79.2% | 164.98 | 9290.5 |
| `wave1_bus_idle` | 0.85 | - | - | 7.26 | 0.90x | 42.8% | 19.7% | 100.0% | 68.7% | 25.25 | 1583.1 |
| `conf_gate` | 0.85 | 0.00 | 1.00 | 6.09 | 0.75x | 90.4% | 3.2% | 100.0% | 78.7% | 167.42 | 8720.3 |
| `conf_gate` | 0.85 | 0.50 | 1.00 | 7.17 | 0.89x | 87.7% | 4.1% | 87.2% | 88.7% | 73.92 | 5723.8 |
| `conf_gate` | 0.85 | 0.70 | 1.00 | 7.69 | 0.95x | 84.3% | 5.3% | 78.1% | 94.5% | 31.34 | 4632.5 |
| `conf_gate` | 0.85 | 0.85 | 1.00 | 7.93 | 0.98x | 80.1% | 6.9% | 69.5% | 97.9% | 10.27 | 3854.5 |
| `conf_gate` | 0.85 | 0.95 | 1.00 | 7.92 | 0.98x | 73.9% | 9.1% | 58.6% | 99.6% | 1.58 | 3628.0 |
| `conf+ent+idle+pin` | 0.85 | 0.85 | 0.85 | 7.45 | 0.92x | 42.7% | 19.5% | 66.1% | 98.0% | 1.15 | 945.5 |
| `wave1_eager` | 0.95 | - | - | 7.46 | 0.92x | 96.7% | 1.1% | 100.0% | 92.4% | 57.74 | 3427.7 |
| `wave1_bus_idle` | 0.95 | - | - | 7.44 | 0.92x | 43.9% | 18.8% | 100.0% | 85.9% | 11.71 | 1410.9 |
| `conf_gate` | 0.95 | 0.00 | 1.00 | 7.43 | 0.92x | 96.5% | 1.1% | 100.0% | 92.3% | 58.13 | 3005.8 |
| `conf_gate` | 0.95 | 0.50 | 1.00 | 7.80 | 0.96x | 95.7% | 1.5% | 96.2% | 95.4% | 33.26 | 2572.2 |
| `conf_gate` | 0.95 | 0.70 | 1.00 | 8.06 | 1.00x | 94.5% | 1.9% | 92.8% | 97.6% | 16.32 | 2238.7 |
| `conf_gate` | 0.95 | 0.85 | 1.00 | 8.17 | 1.01x | 92.7% | 2.4% | 89.1% | 98.9% | 7.06 | 2334.8 |
| `conf_gate` | 0.95 | 0.95 | 1.00 | 8.20 | 1.01x | 89.2% | 3.5% | 83.0% | 99.8% | 1.06 | 2558.8 |
| `conf+ent+idle+pin` | 0.95 | 0.85 | 0.85 | 7.54 | 0.93x | 43.9% | 18.7% | 87.6% | 99.0% | 0.77 | 1186.7 |

### Table 3: Entropy gating, gate mode, top-m cap, and miscalibration ablation (Zipf, d=1, ram_slots=128, nvme_bw=7 GB/s)

| Variant | p_hit | tok/s | vs LRU | Gate Pass | Prefetch Acc | Wasted BW (GB) | Contention (ms) | Eval ECE | Mean H_norm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ungated (`tau_p=0.00, tau_H=1.00`) | 0.50 | 3.92 | 0.43x | 100.0% | 25.8% | 553.10 | 26720.2 | 0.0089 | 0.858 |
| prob only (`tau_p=0.85`) | 0.50 | 9.59 | 1.06x | 18.8% | 89.3% | 7.54 | 1465.1 | 0.0089 | 0.858 |
| entropy only (`tau_H=0.85`) | 0.50 | 8.57 | 0.95x | 25.8% | 57.1% | 56.69 | 2752.3 | 0.0089 | 0.858 |
| entropy only (`tau_H=0.75`) | 0.50 | 9.31 | 1.03x | 8.8% | 73.7% | 10.85 | 531.2 | 0.0089 | 0.858 |
| AND (`tau_p=0.80, tau_H=0.80`) | 0.50 | 9.51 | 1.05x | 10.4% | 91.9% | 3.31 | 512.6 | 0.0089 | 0.858 |
| OR (`tau_p=0.90, tau_H=0.60`) | 0.50 | 9.59 | 1.06x | 15.5% | 91.6% | 4.94 | 1148.8 | 0.0089 | 0.858 |
| top-m=2 (`tau_p=0.80, bus_idle`) | 0.50 | 9.47 | 1.05x | 22.1% | 83.8% | 3.46 | 349.0 | 0.0089 | 0.858 |
| full (`0.85/0.85, bus_idle, pin`) | 0.50 | 9.47 | 1.05x | 14.1% | 92.5% | 0.91 | 178.8 | 0.0089 | 0.858 |
| miscalib 2.5x (`tau_p=0.85`) | 0.50 | 9.12 | 1.01x | 30.7% | 72.7% | 38.02 | 2924.4 | 0.1268 | 0.858 |
| ungated (`tau_p=0.00, tau_H=1.00`) | 0.70 | 5.33 | 0.59x | 100.0% | 44.8% | 328.61 | 13597.2 | 0.0135 | 0.773 |
| prob only (`tau_p=0.85`) | 0.70 | 9.87 | 1.09x | 45.5% | 92.7% | 13.39 | 2498.6 | 0.0135 | 0.773 |
| entropy only (`tau_H=0.85`) | 0.70 | 8.38 | 0.93x | 55.8% | 69.2% | 80.59 | 3776.2 | 0.0135 | 0.773 |
| entropy only (`tau_H=0.75`) | 0.70 | 9.42 | 1.04x | 31.3% | 84.5% | 19.78 | 951.1 | 0.0135 | 0.773 |
| AND (`tau_p=0.80, tau_H=0.80`) | 0.70 | 9.80 | 1.08x | 34.4% | 94.6% | 6.82 | 993.4 | 0.0135 | 0.773 |
| OR (`tau_p=0.90, tau_H=0.60`) | 0.70 | 9.92 | 1.10x | 41.4% | 94.6% | 8.69 | 1962.5 | 0.0135 | 0.773 |
| top-m=2 (`tau_p=0.80, bus_idle`) | 0.70 | 9.61 | 1.06x | 49.6% | 90.7% | 4.61 | 757.3 | 0.0135 | 0.773 |
| full (`0.85/0.85, bus_idle, pin`) | 0.70 | 9.60 | 1.06x | 39.5% | 95.0% | 1.82 | 516.2 | 0.0135 | 0.773 |
| miscalib 2.5x (`tau_p=0.85`) | 0.70 | 9.23 | 1.02x | 58.5% | 81.8% | 45.84 | 3833.1 | 0.0947 | 0.773 |

### Table 4: Staging isolation & eviction pinning on `traces.py` Markov-bursty stream (1 layer, 400 tok, d=2, p_hit=0.70)

| Variant | tok/s | vs LRU | Prefetch Acc | Wasted BW (GB) | Contention (ms) | Pins | Evict Prev | Pollut Evict | Prefetch Evict |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| shared_pool, pin=False, eager | 59.19 | 0.67x | 18.4% | 81.74 | 3413.8 | 0 | 0 | 440 | 846 |
| shared_pool, pin=True, eager | 64.26 | 0.73x | 54.8% | 49.44 | 2969.2 | 1443 | 849 | 923 | 0 |
| shared_pool, pin=True, tau_p=0.85+idle | 95.79 | 1.09x | 92.6% | 0.48 | 155.6 | 760 | 83 | 90 | 0 |
| separate_stage, pin=False, eager | 63.16 | 0.72x | 56.1% | 48.91 | 3062.7 | 0 | 0 | 0 | 0 |
| separate_stage, pin=True, eager | 63.16 | 0.72x | 56.0% | 49.01 | 3062.7 | 648 | 32 | 0 | 0 |
| separate_stage, pin=True, tau_p=0.85+idle | 95.74 | 1.09x | 90.1% | 0.58 | 155.9 | 697 | 13 | 0 | 0 |

### Table 5: Dual-NVMe warm-RAM compute-overlapped regime (Zipf, ram_slots=256, nvme_bw=14 GB/s, compute_overhead_ms=1.50, d=1)

| Policy | p_hit | tau_p | tau_H | tok/s | vs LRU | GPU Hit | NVMe Miss | Gate Pass | Prefetch Acc | Wasted BW (GB) | Contention (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `lru` | - | - | - | 14.85 | 1.00x | 60.5% | 17.0% | - | - | 0.00 | - |
| `lfu` | - | - | - | 15.65 | 1.05x | 68.8% | 17.0% | - | - | 0.00 | - |
| `wave1_eager` | 0.50 | - | - | 7.99 | 0.54x | 84.0% | 8.7% | 100.0% | 24.8% | 546.96 | 12167.0 |
| `conf_gate` | 0.50 | 0.70 | 1.00 | 16.11 | 1.08x | 76.8% | 12.5% | 28.5% | 75.8% | 29.62 | 1049.5 |
| `conf_gate` | 0.50 | 0.85 | 1.00 | 16.30 | 1.10x | 74.3% | 13.9% | 18.8% | 89.3% | 7.30 | 615.8 |
| `conf+ent+idle+pin` | 0.50 | 0.70 | 0.85 | 15.82 | 1.07x | 69.8% | 16.5% | 17.6% | 83.6% | 2.40 | 81.4 |
| `wave1_eager` | 0.70 | - | - | 10.62 | 0.72x | 90.6% | 5.2% | 100.0% | 44.0% | 327.98 | 6672.1 |
| `conf_gate` | 0.70 | 0.70 | 1.00 | 16.88 | 1.14x | 85.3% | 7.8% | 56.5% | 83.6% | 38.35 | 1541.6 |
| `conf_gate` | 0.70 | 0.85 | 1.00 | 17.28 | 1.16x | 82.6% | 9.2% | 45.5% | 92.7% | 13.06 | 1081.5 |
| `conf+ent+idle+pin` | 0.70 | 0.70 | 0.85 | 16.23 | 1.09x | 72.1% | 15.4% | 45.3% | 90.8% | 3.79 | 214.1 |
| `wave1_eager` | 0.85 | - | - | 13.94 | 0.94x | 95.2% | 2.8% | 100.0% | 66.0% | 161.47 | 2882.5 |
| `conf_gate` | 0.85 | 0.70 | 1.00 | 17.73 | 1.19x | 92.0% | 4.2% | 78.1% | 89.6% | 31.34 | 1075.6 |
| `conf_gate` | 0.85 | 0.85 | 1.00 | 18.18 | 1.22x | 90.0% | 5.3% | 69.5% | 95.9% | 10.32 | 887.5 |
| `conf+ent+idle+pin` | 0.85 | 0.70 | 0.85 | 16.56 | 1.12x | 74.2% | 14.6% | 71.8% | 93.7% | 4.18 | 299.3 |
| `wave1_eager` | 0.95 | - | - | 17.37 | 1.17x | 98.2% | 1.0% | 100.0% | 86.1% | 55.82 | 919.7 |
| `conf_gate` | 0.95 | 0.70 | 1.00 | 18.77 | 1.26x | 97.2% | 1.5% | 92.8% | 95.4% | 16.27 | 519.0 |
| `conf_gate` | 0.95 | 0.85 | 1.00 | 19.02 | 1.28x | 96.3% | 2.0% | 89.1% | 97.9% | 6.96 | 425.8 |
| `conf+ent+idle+pin` | 0.95 | 0.70 | 0.85 | 16.85 | 1.13x | 76.2% | 14.1% | 90.3% | 97.7% | 2.11 | 315.4 |

## 4. Key Findings

1. **Calibrated confidence gating eliminates the Wave-1 wasted-BW stall at every `p_hit`.** On NVMe-constrained Zipf (`Table 1`, `p_hit=0.50`), `conf_gate` (`tau_p=0.85`) lifts throughput **2.44x** over `wave1_eager` (`3.93 -> 9.59 tok/s`, `+1.7%` above reactive `lfu` `9.43 tok/s`), slashes wasted bandwidth by **98.6%** (`554.40 -> 7.54 GB`), cuts bus contention by **94.4%** (`26,066.2 -> 1,465.1 ms`), and raises transfer accuracy from `24.8%` to `89.3%`. Pairing with `tau_H=0.85`, `bus_idle_only=True`, and pinning cuts wasted BW by **99.8%** (`0.91 GB`) and contention by **99.3%** (`178.8 ms`) while still beating `lfu` (`9.47 tok/s`).
2. **Confidence gating unlocks positive ROI even at `p_hit=0.50`–`0.85` on dual-NVMe warm-RAM hosts.** On `Table 5`, `wave1_eager` trailed `lfu` (`15.65 tok/s`) at `p_hit=0.50` (`7.99`), `0.70` (`10.62`), and `0.85` (`13.94`). `conf_gate` (`tau_p=0.85`) beats `lfu` at every accuracy: `+4.2%` (`16.30 tok/s`), `+10.4%` (`17.28`), `+16.2%` (`18.18`), and `+21.5%` (`19.02`).
3. **Per-expert probability gating dominates step-level entropy gating alone.** On `Table 3` (`p_hit=0.50`), `prob only (tau_p=0.85)` hits `9.59 tok/s` (`89.3%` acc, `7.54 GB` wasted), whereas `entropy only (tau_H=0.85)` achieves only `8.57 tok/s` (`57.1%` acc, `56.69 GB` wasted). Reason: even inside a moderately high-entropy step, the single strongest logit outlier can still be reliable, and `OR (0.90, 0.60)` matches/edges `prob only` at `p_hit=0.70` (`9.92` vs `9.87 tok/s`, cutting wasted BW from `13.39` to `8.69 GB`).
4. **Adding `bus_idle_only` on top of strict `tau_p` trades slight throughput for near-zero wasted traffic.** On `Table 1` (`p_hit=0.50`), `conf+ent+idle+pin` drops wasted BW from `7.54 -> 0.91 GB` and contention from `1,465.1 -> 178.8 ms`, but reduces throughput from `9.59 -> 9.47 tok/s` (and `17.28 -> 16.23 tok/s` on `Table 5`, `p_hit=0.70`) because skipping `>90%`-accurate misses during busy windows sacrifices useful lookahead overlap.
5. **Calibration is mandatory.** On `Table 3` (`p_hit=0.50`), an overconfident `2.5x` log-odds scale pushes `Eval ECE` from `0.0089` to `0.1268`, inflates `Gate Pass` (`18.8% -> 30.7%`), multiplies wasted BW **5.04x** (`7.54 -> 38.02 GB`), doubles contention (`1,465.1 -> 2,924.4 ms`), and drops throughput `-4.9%` (`9.59 -> 9.12 tok/s`).
6. **Eviction pinning neutralizes shared-pool premature eviction.** On `Table 4` (`traces.py` Markov-bursty, `d=2`, `p_hit=0.70`), `shared_pool, pin=False` suffered **`846`** premature prefetch evictions (`18.4%` acc, `81.74 GB` wasted, `59.19 tok/s`). Enabling `pin=True` dropped premature evictions to **`0`** (`849` evictions prevented), cut wasted BW by **39.5%** (`49.44 GB`), and lifted accuracy `+36.4 pp` (`54.8%`), slightly outperforming unpinned `separate_stage` (`63.16 tok/s`). Combining pinning with `tau_p=0.85 + bus_idle` reached **`95.79 tok/s`** (`1.09x` vs `lru`, `0.48 GB` wasted — **-99.4%** vs unpinned eager).
7. **Temporal-bursty workloads still expose `lfu` backing-cache weakness.** On `Table 2`, `conf_gate` (`tau_p=0.85`) beats reactive `lfu` (`7.18 tok/s`) even at `p_hit=0.50` (`7.38 tok/s`, `+2.8%`), and beats `lru` (`8.09 tok/s`) at `p_hit=0.95` (`8.20 tok/s`, `+1.4%` vs `lru`, `+14.2%` vs `lfu`). Pairing confidence gating with an `lru` or recency-weighted backing cache for bursty traffic is a natural follow-up.

## 5. Limitations & Caveats

- **Analytical simulation, not hardware measurement:** Models ideal fixed-rate PCIe/NVMe interval queues without OS page-cache jitter, PCIe switch contention, DMA descriptor overhead, or thermal throttling.
- **Synthetic logit model:** Real layer `L+1` routers exhibit correlated expert errors and domain-dependent miscalibration (e.g., distribution shift during long-context generation or phase transitions). The `miscalib 2.5x` row illustrates sensitivity, though real recalibration requires online ECE/Brier monitoring.
- **Zero-cost calibrator inference assumption:** Runtime cost of the 2-feature sigmoid check and entropy reduction is negligible relative to 48 MB expert transfers (`1.50 ms` PCIe / `6.86 ms` NVMe), so gate compute overhead is omitted.
