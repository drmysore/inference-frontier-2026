# DFlash2 Online Drafter Alignment Under Domain Drift

> **Disclaimer:** Every benchmark number in this report comes from **analytical / Monte Carlo simulation** on CPU (`x86_64`, Python 3.12.16, PyTorch 2.16.0+cpu, 1 thread), **not** physical GPU, Apple Silicon, or NVMe hardware measurement. Cycle costs are expressed in dimensionless units of one target decode forward pass.

## 1. Motivation & Problem Statement

In [`src/inference_frontier/dflash_spec.py`](../../src/inference_frontier/dflash_spec.py), `simulate_dflash_vs_eagle` models DFlash (`arXiv:2602.06036`, `z-lab/dflash`) with a fixed, position-invariant token acceptance rate (`α = 0.78`), fixed block size (`B = 8`), and constant parallel draft cost (`0.04`), yielding `τ = 4.06`, `cycle_cost = 1.04`, and `3.90×` speedup vs. autoregressive (AR) decoding.

Two production failure modes break those stationary assumptions:

1. **Per-position decay down the draft block.** Acceptance decays monotonically (or drops sharply after structural prefixes) with slot index `k ∈ [0, B-1]`. Because rejecting slot `k` invalidates slots `k+1 .. B-1`, late slots contribute less survival mass while still consuming draft and verification compute.
2. **Workload domain shift.** Serving traffic shifts across domains (e.g., `code → prose → json → math → noisy_chat`). A drafter calibrated on `code` suffers degraded early acceptance and steeper tail decay on out-of-distribution domains, making both the static block size `B` and the early-position loss decay `γ` suboptimal.

## 2. Technique & Simulator Design

[`src/inference_frontier/dflash_online.py`](../../src/inference_frontier/dflash_online.py) extends `dflash_spec.py` (importing `SpecVerifyResult`, `early_position_weights`, `expected_accepted_length`, and `simulate_dflash_vs_eagle`) with four components:

### 2.1 Per-Position Acceptance & Exact Survival Formula
Given a conditional acceptance vector `α = (α_0, ..., α_{B-1})`, prefix survival probabilities are `S_0 = 1` and `S_j = ∏_{i=0}^{j-1} α_i`, giving exact expected emitted tokens per verification step:

$$\tau(\boldsymbol{\alpha}) = 1 + \sum_{j=1}^{B} \prod_{i=0}^{j-1} \alpha_i = \sum_{j=0}^{B} S_j$$

When `α_k ≡ α`, this reduces identically to `dflash_spec.expected_accepted_length(B, α)`.

### 2.2 Capacity-Conserving Early-Position Weighting (`γ`)
Reusing `dflash_spec.early_position_weights(B, γ)` (`w_k(γ) = exp(-k / γ)`), normalized weights `w̃_k(γ) = w_k(γ) / Σ_j w_j(γ)` shift slot `k`'s log-odds relative to a reference schedule `γ_0 = 4.0`:

$$\Delta \ell_k(\gamma) = \eta_\gamma \ln\!\left(\frac{\tilde{w}_k(\gamma)}{\tilde{w}_k(\gamma_0)}\right), \qquad \eta_\gamma = 0.35$$

This enforces a zero-sum capacity trade-off: lowering `γ` (e.g., `4.0 → 1.5`) boosts early slots `0–2` at the expense of the tail (beneficial on high-entropy chat/math), while raising `γ` (`4.0 → 6.0`) shifts capacity toward late slots (beneficial on predictable code).

### 2.3 Block-Dependent Cycle Cost & Refresh Accounting
Step cost is modeled as:

$$c_{\text{step}}(B) = 1.0 + c_{\text{draft,base}} + (c_{\text{draft,tok}} + c_{\text{verify,tok}}) \cdot B$$

- **`B=1` memory-bound profile:** `(0.024, 0.002, 0.000)` so `c(8) = 1.04`, matching `dflash_spec.py` at `B = 8`.
- **Batched verify profile:** `(0.024, 0.004, 0.008)` so `c(8) = 1.12`, capturing higher marginal verification cost per speculated slot.
- **Explicit refresh charge:** Every triggered online drafter alignment adds `refresh_cost_cycles` (default `20` target forward-pass equivalents, swept from `5` to `600`) to total cycles, reported transparently as `Refresh Overhead %`.

### 2.4 Right-Censored EWMA + Wald-Standardized CUSUM Controller
Every verification step emits a `SpecVerifyResult`. Slots strictly beyond `reject_index` are **right-censored** and are not updated in the EWMA estimator. Periodic tail probing (`+2` slots every `24` steps when `B < B_max`) prevents the block size from locking permanently at a small `B`.

For drift detection (`adaptive_refresh`), the controller maintains the stopped martingale residual `R_t = Σ_{k=0}^{r_t} (p_ref[k] - y_k)`. Crucially, dividing `R_t` by the *realized* stopping-time variance introduces optional-stopping bias (early rejections divide by small variance and inflate positive z-scores). Instead, the controller normalizes by **Wald's predictable pre-step variance** computed before observing the step:

$$V_t^{\text{pre}} = \sum_{k=0}^{B_t - 1} S_k(\mathbf{p}_{\text{ref}})\, p_{\text{ref}}[k]\bigl(1 - p_{\text{ref}}[k]\bigr), \qquad z_t = \frac{R_t}{\sqrt{V_t^{\text{pre}}}}$$

A two-sided CUSUM (`slack = 0.60`, `threshold = 7.0`, `cooldown = 40` steps) triggers a drafter refresh when sustained drift occurs, resets `γ` to `4.0`, runs a `28`-step full-block calibration window (`min_ref_obs = 10` valid slots for reference locking), and jointly selects `(B*, γ*)` maximizing `τ(B, γ) / c_step(B)` without double-counting `γ`.

## 3. Simulation Results

Exact output of `OMP_NUM_THREADS=1 PYTHONPATH=src .venv/bin/python -c "from inference_frontier.dflash_online import run_benchmark; print(run_benchmark())"`:

> **analytical simulation, not hardware measurement.** Monte Carlo + closed-form simulation on `x86_64` (`Python 3.12.16`, `PyTorch 2.16.0+cpu`, CPU-only, 1 thread, `5` seeds, `8000` emitted tokens/stream). All cycle costs are in units of 1 target decode forward pass.

Reference baseline from `dflash_spec.simulate_dflash_vs_eagle(B=8, α=0.78, draft_cost=0.04)`: `τ = 4.06`, `cycle_cost = 1.04`, **`3.90×`** vs. AR.

### Stationary Streams (`B=1` Cost, `c(8)=1.04`, `refresh_cost=20` cycles)

| Workload | Policy | Effective `τ` | Mean `B` | Mean `γ` | Amortized Cost/Step | Speedup vs. AR | Refreshes | Refresh Overhead |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Stationary `code` (in-domain) | Static (`B=8, γ=4.0`) | 5.25 | 8.00 | 4.00 | 1.040 | **5.05×** ± 0.04 | 0.0 | 0.00% |
| Stationary `code` (in-domain) | Adaptive `B` only | 5.59 | 11.99 | 4.00 | 1.048 | **5.33×** ± 0.04 | 0.0 | 0.00% |
| Stationary `code` (in-domain) | Adaptive `B` + refresh (`γ`) | 5.58 | 11.98 | 4.13 | 1.054 | **5.29×** ± 0.07 | 0.4 | 0.52% |
| Stationary `math` (OOD from `code`) | Static (`B=8, γ=4.0`) | 1.77 | 8.00 | 4.00 | 1.040 | **1.70×** ± 0.02 | 0.0 | 0.00% |
| Stationary `math` (OOD from `code`) | Adaptive `B` only | 1.77 | 5.38 | 4.00 | 1.035 | **1.71×** ± 0.01 | 0.0 | 0.00% |
| Stationary `math` (OOD from `code`) | Adaptive `B` + refresh (`γ`) | 3.04 | 7.22 | 1.80 | 1.055 | **2.88×** ± 0.04 | 2.2 | 1.57% |

### Multi-Regime Drifting Stream (`code → prose → json → math → noisy_chat`, `1600` tok/regime)

| Cost Regime | Policy | Effective `τ` | Mean `B` | Mean `γ` | Amortized Cost/Step | Speedup vs. AR | Refreshes | Refresh Overhead |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| B=1 (`c(8)=1.04`) | Static (`B=8, γ=4.0`) | 2.07 | 8.00 | 4.00 | 1.040 | **1.99×** ± 0.02 | 0.0 | 0.00% |
| B=1 (`c(8)=1.04`) | Adaptive `B` only | 2.10 | 5.92 | 4.00 | 1.036 | **2.03×** ± 0.02 | 0.0 | 0.00% |
| B=1 (`c(8)=1.04`) | Adaptive `B` + refresh (`γ`) | 3.18 | 7.83 | 2.54 | 1.084 | **2.94×** ± 0.06 | 5.6 | 4.10% |
| Batched (`c(8)=1.12`) | Static (`B=8, γ=4.0`) | 2.07 | 8.00 | 4.00 | 1.120 | **1.85×** ± 0.02 | 0.0 | 0.00% |
| Batched (`c(8)=1.12`) | Adaptive `B` only | 2.07 | 4.08 | 4.00 | 1.073 | **1.93×** ± 0.01 | 0.0 | 0.00% |
| Batched (`c(8)=1.12`) | Adaptive `B` + refresh (`γ`) | 3.06 | 6.25 | 2.64 | 1.140 | **2.68×** ± 0.05 | 5.4 | 3.63% |

### Per-Regime Breakdown on Drifting Stream (`B=1` Cost, Mean of Seeds)

| Regime | Policy | Effective `τ` | Mean `B` | Mean `γ` | Amortized Cost/Step | Speedup vs. AR | Refreshes |
|---|---|---:|---:|---:|---:|---:|---:|
| `code` | Static (`B=8, γ=4.0`) | 5.28 | 8.00 | 4.00 | 1.040 | 5.07× | 0.0 |
| `code` | Adaptive `B` only | 5.68 | 11.99 | 4.00 | 1.048 | 5.42× | 0.0 |
| `code` | Adaptive `B` + refresh (`γ`) | 5.68 | 11.99 | 4.00 | 1.048 | 5.42× | 0.0 |
| `prose` | Static (`B=8, γ=4.0`) | 2.22 | 8.00 | 4.00 | 1.040 | 2.13× | 0.0 |
| `prose` | Adaptive `B` only | 2.22 | 8.67 | 4.00 | 1.041 | 2.13× | 0.0 |
| `prose` | Adaptive `B` + refresh (`γ`) | 3.40 | 9.42 | 2.90 | 1.102 | 3.09× | 1.4 |
| `json` | Static (`B=8, γ=4.0`) | 1.97 | 8.00 | 4.00 | 1.040 | 1.90× | 0.0 |
| `json` | Adaptive `B` only | 1.99 | 5.63 | 4.00 | 1.035 | 1.92× | 0.0 |
| `json` | Adaptive `B` + refresh (`γ`) | 4.62 | 10.85 | 3.78 | 1.125 | 4.11× | 1.4 |
| `math` | Static (`B=8, γ=4.0`) | 1.75 | 8.00 | 4.00 | 1.040 | 1.69× | 0.0 |
| `math` | Adaptive `B` only | 1.79 | 4.88 | 4.00 | 1.034 | 1.73× | 0.0 |
| `math` | Adaptive `B` + refresh (`γ`) | 3.00 | 7.57 | 2.21 | 1.099 | 2.74× | 1.6 |
| `noisy_chat` | Static (`B=8, γ=4.0`) | 1.44 | 8.00 | 4.00 | 1.040 | 1.38× | 0.0 |
| `noisy_chat` | Adaptive `B` only | 1.44 | 3.63 | 4.00 | 1.031 | 1.40× | 0.0 |
| `noisy_chat` | Adaptive `B` + refresh (`γ`) | 1.82 | 4.63 | 1.60 | 1.061 | 1.71× | 1.2 |

### Refresh-Cost Sensitivity Sweep (`B=1` Drifting Stream, vs. Adaptive `B` Only)

| Refresh Cost (cycles) | Effective `τ` | Amortized Cost/Step | Speedup vs. AR | Δ vs. Adaptive `B` | Refreshes | Refresh Overhead |
|---:|---:|---:|---:|---:|---:|---:|
| 5 | 3.18 | 1.051 | **3.03×** | +49.5% | 5.6 | 1.06% |
| 20 | 3.18 | 1.084 | **2.94×** | +44.9% | 5.6 | 4.10% |
| 60 | 3.18 | 1.173 | **2.71×** | +34.0% | 5.6 | 11.37% |
| 150 | 3.18 | 1.373 | **2.32×** | +14.5% | 5.6 | 24.27% |
| 300 | 3.18 | 1.707 | **1.87×** | -7.8% | 5.6 | 39.03% |
| 600 | 3.18 | 2.374 | **1.34×** | -33.7% | 5.6 | 56.12% |

### Exact Analytical Closed-Form Bounds per Regime (`B=1` Cost)

| Regime | Unaligned `α[0] / α[11]` | Static Unaligned `τ` (`B=8`) | Static Unaligned Speedup | Oracle `B*` | Oracle `γ*` | Oracle `τ` | Oracle Speedup |
|---|---|---:|---:|---:|---:|---:|---:|
| `code` | 0.92 / 0.62 | 5.28 | 5.08× | 12 | 6.0 | 5.59 | **5.34×** |
| `prose` | 0.61 / 0.18 | 2.21 | 2.12× | 9 | 2.5 | 3.54 | **3.39×** |
| `json` | 0.56 / 0.14 | 2.02 | 1.95× | 12 | 4.0 | 4.99 | **4.76×** |
| `math` | 0.49 / 0.07 | 1.78 | 1.71× | 7 | 1.5 | 3.06 | **2.95×** |
| `noisy_chat` | 0.34 / 0.02 | 1.44 | 1.39× | 4 | 1.5 | 1.82 | **1.77×** |

## 4. Key Cost Implications & Limitations

- **Block-size adaptation alone is low-risk but bounded.** Under `B=1` memory-bound verification (`c(8)=1.04`), adapting `B` shrinks mean block length to `3.63` on `noisy_chat` and expands it to `11.99` on `code`, gaining `+0.28×` on stationary `code` (`5.05× → 5.33×`) and `+0.04×` (`+2.0%`) on the drifting stream. Under batched verification (`c(8)=1.12`), shrinking wasted tail slots matters more (`1.85× → 1.93×`, `+4.3%`).
- **Online alignment dominates under domain drift when refresh is cheap.** At `refresh_cost = 20` cycles, online alignment recovers `τ` from `2.10 → 3.18` (`+44.9%` net speedup over adaptive `B` alone, `4.10%` overhead) and tracks the per-regime oracle bounds closely (`noisy_chat`: `1.71×` vs. `1.77×` oracle, mean `γ = 1.60` vs. `1.5`; `math`: `2.74×` vs. `2.95×`).
- **Refresh cost sets a hard break-even.** For this `1600`-token regime dwell (`5.6` refreshes across `4` domain boundaries), online refresh stays net-positive at `150` cycles (`+14.5%`) and turns negative between `150` and `300` cycles (`-7.8%` at `300`). In production, synchronous full-drafter updates on the decode GPU would exceed that budget, motivating asynchronous/shadow-replica updates (as in Online Speculative Decoding, `arXiv:2310.07177`) or lightweight LoRA/head refreshes.
- **False positives are non-zero but small.** Wald-standardized CUSUM limits stationary `code` overhead to `0.4` refreshes (`0.52%`) over `8000` tokens. Occasional second refreshes after a regime transition (`1.2–1.6` refreshes/regime instead of `1.0`) reflect finite-sample reference variance in the `28`-step calibration window.
- **Model limitations.** This simulator assumes independent conditional Bernoulli acceptances, instant swap after paying `refresh_cost_cycles`, and a single active drafter checkpoint (no adapter bank for revisiting prior domains). It omits KV-cache pressure, batch heterogeneity, and GPU kernel launch overheads.

## 5. References

1. **DFlash:** Chen, J., Liang, Y., & Liu, Z. (2026). *DFlash: Block Diffusion for Flash Speculative Decoding*. `arXiv:2602.06036` (ICML 2026). Code: [`z-lab/dflash`](https://github.com/z-lab/dflash). Reports over 6× lossless acceleration and up to 2.5× higher speedup than EAGLE-3 in its paper abstract.
2. **DFlash 2:** Inco AI (August 2026). *DFlash 2: Keep Drafting Parallel*. [`https://inco.ai/blog/dflash2/`](https://inco.ai/blog/dflash2/). Adds two-tap dynamic convolutions and top-candidate path selection to curb tail decay across parallel draft blocks.
3. **Online Speculative Decoding (OSD):** Liu, X., Hu, L., Bailis, P., Cheung, A., Deng, Z., Stoica, I., & Zhang, H. (2024). *Online Speculative Decoding*. `arXiv:2310.07177` (ICML 2024, PMLR v235). Continuous online distillation on live queries; reports +0.1 to +0.65 token acceptance rate and 1.42×–2.17× latency reduction in its abstract.
4. **PEARL:** Liu, T., Li, Y., Lv, Q., Liu, K., Zhu, J., & Hu, W. (2025). *PEARL: Parallel Speculative Decoding with Adaptive Draft Length*. `arXiv:2408.11850` (ICLR 2025).
5. **Nightjar:** Li, R., Zhang, Z., Zhang, L., et al. (2025). *Nightjar: Dynamic Adaptive Speculative Decoding for Large Language Models Serving*. `arXiv:2512.22420`. Contextual bandit speculative length control with switching costs; reports up to 14.76% higher throughput and 20.18% lower latency in its abstract.
6. **Draft-OPD:** Lei, H., Li, Y., Zhang, H., et al. (2026). *Draft-OPD: On-Policy Distillation for Speculative Draft Models*. `arXiv:2605.29343`.
