# Cost-Aware Adaptive Speculative Decoding Switcher (`adaptive_spec_router`)

> **Disclaimer:** Every latency, throughput, crossover, SLO, and `$/1M`-token figure in this document is an **analytical simulation, not hardware measurement**, executed on CPU (`x86_64`, `Python 3.12.16`, `PyTorch 2.16.0+cpu`, `OMP_NUM_THREADS=1`, single-threaded PyTorch). Per-position acceptance vectors, domain transitions, and MoE active-expert union routing parameters are illustrative modeling assumptions, not measured checkpoint telemetry. Only Section 5 (`verify_multiswitch_lossless`) executes live PyTorch rejection sampling on synthetic `V=16` distributions.

## 1. Purpose & Wave-1 Composition

Implements **Idea 1** from [`docs/research/inference_innovations.md`](inference_innovations.md) as [`src/inference_frontier/adaptive_spec_router.py`](../../src/inference_frontier/adaptive_spec_router.py), composing Wave-1 and core modules directly without duplicating their primitives:

- [`spec_compare.py`](../../src/inference_frontier/spec_compare.py): `SpecMethodConfig`, `SpecSimResult`, `simulate_spec_method`, `get_method_config`, `exact_tree_verify_step`, `optimal_spec_method`, `find_crossover_batch_size`
- [`dflash_online.py`](../../src/inference_frontier/dflash_online.py): `DomainRegime`, `CostModel`, `expected_accepted_length_vec`, `regime_acceptance_vector`, `optimal_block_size`, `make_default_regimes`, `exponential_position_profile`, `_build_verify_result`
- [`cost_model.py`](../../src/inference_frontier/cost_model.py): `COST_HARDWARE_PRESETS`, `HARDWARE_COST_META`, `TokenCostResult`, `estimate_token_cost`
- [`dflash_spec.py`](../../src/inference_frontier/dflash_spec.py): `SpecVerifyResult`, `exact_speculative_verify`, `expected_accepted_length`
- [`hw_sim.py`](../../src/inference_frontier/hw_sim.py): `MODEL_PRESETS`, `HardwareSpec`, `ModelSpec`, `Precision`, `estimate_roofline`

The router switches dynamically across all five speculative decoding families (`none`, `ngram`, `medusa`, `eagle3`, `dflash`) over discrete CUDA-graph-friendly `(method, draft_depth)` arms:

- `none` (baseline autoregressive decode)
- `ngram` (`K=5`, zero-param Prompt Lookup with ragged verification)
- `medusa` (**lossless rejection-sampled Medusa-RS**, `2H compact` / `4H tree`; models exact distribution preservation via `exact_tree_verify_step` rather than relaxed typical acceptance)
- `eagle3` (`compact-8` depth 4 / `tree-48` depth 6)
- `dflash` (discrete block buckets `{2, 4, 8, 16}`, single parallel block-diffusion pass)

## 2. Formulation & Causal Online Control

1. **Four-coordinate cost objective (`cost_model.estimate_token_cost`):**
   - **SLO:** `TPOT p99 <= 35 ms` for dense `llama3_70b` FP8 (`seq_len=2048`), `<= 500 ms` for single-GPU offloaded `deepseek_v4_1_flash_763b_a16b` FP8 (`seq_len=4096`, `mla_ratio=8.0`).
   - **Price basis:** `H200=$4.39/hr`, `GB200=$6.69/hr` (`HARDWARE_COST_META`), `utilization=1.0`, decode output `$/1M` tokens (`3:1` in:out noted in `cost_model.py`).
   - **Batch schedule:** deterministic 10,000-cycle diurnal ramp `B(t): 1 -> 128 -> 4 -> 64 -> 1`.
   - At each cycle, arm `(M, L_M)` yields `tau_M` via `dflash_online.expected_accepted_length_vec` (blended with `(1 - p_hit) * 1` for `ngram`), `tpot_ms = (draft_ms + verify_ms) / tau_M`, `speedup = ar_baseline_ms / tpot_ms`, and `$/1M_out = estimate_token_cost(..., spec_speedup=speedup).output_usd_per_1m`.
2. **Causal right-censored EWMA + anti-starvation probing (`AdaptiveSpecRouter`):**
   - Updates only observed (uncensored) prefix slots from stochastic Bernoulli verification draws (`_build_verify_result`), plus a zero-GPU prompt lookup `p_hit` EWMA for `ngram`.
   - Tracks a relative-to-reference scale factor `alpha_scale_hat` so trimming to `dflash_2` / `dflash_4` does not blind the router to recovery on tail slots.
   - Prevents stale-EWMA lock-in under `none`/`ngram`: after `probe_interval=32` cycles without a learned-drafter observation, probes the best learned arm whose `prior_ref` estimate passes SLO, beats `current_arm` after hysteresis, and stays **memory-bound** (`verify_regime != "compute_bound"`), using a staleness-boosted warmup update (`rate=0.50`, 4-step fast window). On `GB200` FP8 this cut oracle ratio from `1.364x` to `1.013x`, and on `MoE union` from `1.142x` to `1.021x`.
   - Applies hysteresis (`hysteresis_delta=0.03`, `min_dwell_cycles=12`) with immediate safety override when `current_arm` violates `tpot_slo_ms` or falls below the AR floor (`speedup < 1.0`).
3. **MoE active-expert union penalty (`MoEUnionConfig`, Pitfall #4):**
   - For sparse MoEs (`model.is_moe=True`) verifying `avg_v > 1` tokens per stream, scales `active_weights_gb` reads by `shared_frac + (1 - shared_frac) * occ(n_ver) / occ(n_ar)` where `occ(n) = 1 - (1 - k/E)^n`, `n_ar = 1 + (1 - rho_batch)*(B - 1)`, and `n_ver = n_ar + (1 - rho_seq)*n_ar*(avg_v - 1)`, clamped to `[1.0, total_params_b / active_params_b]`. Identically `1.0` for dense models and `avg_v == 1.0`.
   - Defaults for illustration: `E=256`, `k=6`, `shared_frac=0.20`, `rho_batch=0.30`, `rho_seq=0.30`. Mirrors `spec_compare.simulate_spec_method`'s verify roofline equations because `spec_compare` does not expose a weight-read multiplier parameter.

## 3. Executed Output (`run_benchmark()`)

Command executed on CPU-only VM:

```bash
PYTHONPATH=src OMP_NUM_THREADS=1 .venv/bin/python -c "from inference_frontier.adaptive_spec_router import run_benchmark; print(run_benchmark())"
```

### Cost-Aware Adaptive Speculative Decoding Router

> **Disclaimer:** Every throughput, latency, crossover, SLO, and `$/1M` token figure below is an **analytical simulation, not hardware measurement** (`x86_64`, `Python 3.12.16`, `PyTorch 2.16.0+cpu`, CPU-only, 1 thread). Only Section 5 executes live PyTorch rejection sampling. Four-coordinate cost basis: `TPOT p99 <= 35 ms` (dense `llama3_70b`) / `500 ms` (single-GPU offloaded `deepseek_v4_1_flash_763b_a16b`), `seq_len=2048` / `4096` decode output pricing (`utilization=1.0`, `3:1` in:out noted in `cost_model.py`), `H200=$4.39/hr`, `GB200=$6.69/hr`, `B(t): 1 -> 128 -> 4 -> 64 -> 1` across `10,000` cycles. Wave-1 anchors: `opt(B=1)=dflash`, `dflash B*=37`, `tau(8,0.78)=4.06`.

### 1. Adaptive Router vs Static Baselines & Oracle — Dense `llama3_70b` FP8 (H200, `seq=2048`; analytical simulation)

#### Diurnal Batch Ramp Only (`code` regime, `1 -> 128 -> 4 -> 64 -> 1`)

| Policy | `$/1M` Out | vs Oracle | Eff tok/s | TPOT p99 (ms) | SLO % | Min `B>=64` Spd (slow cycles) | Switches / 1k |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `static_none` | $0.5618 | 2.679x | 2,170 | 29.31 | 100.0% | 1.00x (0) | 0.00 |
| `static_ngram` | $0.4290 | 2.045x | 2,843 | 22.74 | 100.0% | 1.29x (0) | 0.00 |
| `static_medusa` | $1.2436 | 5.929x | 981 | 126.62 | 38.8% | 0.23x (2611) | 0.00 |
| `static_eagle3` | $1.4673 | 6.995x | 831 | 150.16 | 32.7% | 0.19x (2611) | 0.00 |
| `static_dflash` | $0.4824 | 2.300x | 2,528 | 49.15 | 84.7% | 0.59x (2611) | 0.00 |
| `adaptive` | $0.2118 | 1.010x | 5,757 | 21.60 | 100.0% | 1.29x (0) | 7.00 |
| `oracle` | $0.2097 | 1.000x | 5,814 | 17.50 | 100.0% | 1.65x (0) | 1.20 |

#### Mixed Diurnal + Domain-Drift Stream (`code / grounded_rag / math / noisy_chat / prose / json`)

| Policy | `$/1M` Out | vs Oracle | Eff tok/s | TPOT p99 (ms) | SLO % | Min `B>=64` Spd (slow cycles) | Switches / 1k |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `static_none` | $0.5618 | 2.309x | 2,170 | 29.31 | 100.0% | 1.00x (0) | 0.00 |
| `static_ngram` | $0.3491 | 1.435x | 3,493 | 24.82 | 100.0% | 1.10x (0) | 0.00 |
| `static_medusa` | $1.5831 | 6.507x | 770 | 207.09 | 32.8% | 0.13x (2611) | 0.00 |
| `static_eagle3` | $2.0761 | 8.533x | 587 | 340.44 | 30.5% | 0.08x (2611) | 0.00 |
| `static_dflash` | $0.7284 | 2.994x | 1,674 | 126.83 | 66.4% | 0.21x (2611) | 0.00 |
| `adaptive` | $0.2505 | 1.030x | 4,868 | 26.25 | 100.0% | 1.00x (0) | 18.10 |
| `oracle` | $0.2433 | 1.000x | 5,012 | 23.02 | 100.0% | 1.13x (0) | 1.70 |

#### GB200/B200 FP8 Cross-Check (Mixed Diurnal + Drift, `seq=2048`; analytical simulation)

| Policy | `$/1M` Out | vs Oracle | Eff tok/s | TPOT p99 (ms) | SLO % | Min `B>=64` Spd (slow cycles) | Switches / 1k |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `static_none` | $0.5137 | 2.666x | 3,617 | 17.58 | 100.0% | 1.00x (0) | 0.00 |
| `static_dflash` | $0.4918 | 2.552x | 3,779 | 55.79 | 83.4% | 0.28x (2236) | 0.00 |
| `adaptive` | $0.1951 | 1.013x | 9,523 | 12.85 | 100.0% | 1.09x (0) | 10.20 |
| `oracle` | $0.1927 | 1.000x | 9,644 | 10.64 | 100.0% | 1.52x (0) | 1.10 |

### 2. Ablation Study — `llama3_70b` FP8 (H200, Mixed 10,000-Cycle Stream; analytical simulation)

| Policy | `$/1M` Out | vs Oracle | Eff tok/s | TPOT p99 (ms) | SLO % | Min `B>=64` Spd (slow cycles) | Switches / 1k |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `adaptive` | $0.2505 | 1.030x | 4,868 | 26.25 | 100.0% | 1.00x (0) | 18.10 |
| `ablation_acceptance_only` | $0.7030 | 2.889x | 1,735 | 125.54 | 68.5% | 0.21x (2474) | 5.30 |
| `ablation_zero_hysteresis` | $0.2492 | 1.024x | 4,894 | 25.90 | 100.0% | 1.00x (0) | 46.50 |
| `ablation_fixed_depth` | $0.3516 | 1.445x | 3,468 | 28.61 | 100.0% | 1.00x (0) | 16.10 |
| `oracle` | $0.2433 | 1.000x | 5,012 | 23.02 | 100.0% | 1.13x (0) | 1.70 |

### 3. MoE Active-Expert Union Penalty — `deepseek_v4_1_flash_763b_a16b` FP8 (H200, `seq=4096`, `mla=8.0`; analytical simulation)

*Note: Single-GPU H200 (`141 GB`) offloads `763B` FP8 via `hw_sim` harmonic RAM/NVMe tiering (`requires_offload=True`).*

| Mode | Policy | `$/1M` Out | vs Oracle | Eff tok/s | TPOT p99 (ms) | SLO % | Min `B>=64` Spd (slow cycles) | Switches / 1k |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No union penalty | `static_none` | $8.3722 | 3.284x | 146 | 436.1 | 100.0% | 1.00x (0) | 0.00 |
| No union penalty | `static_ngram` | $5.1107 | 2.005x | 239 | 357.9 | 100.0% | 1.14x (0) | 0.00 |
| No union penalty | `static_dflash` | $2.5494 | 1.000x | 478 | 264.1 | 100.0% | 1.51x (0) | 0.00 |
| No union penalty | `adaptive` | $2.5713 | 1.009x | 474 | 306.5 | 100.0% | 1.14x (0) | 8.70 |
| No union penalty | `oracle` | $2.5492 | 1.000x | 478 | 264.0 | 100.0% | 1.51x (0) | 0.40 |
| MoE union (`E=256,k=6`) | `static_none` | $8.3722 | 2.265x | 146 | 436.1 | 100.0% | 1.00x (0) | 0.00 |
| MoE union (`E=256,k=6`) | `static_ngram` | $5.9416 | 1.607x | 205 | 376.5 | 100.0% | 1.02x (0) | 0.00 |
| MoE union (`E=256,k=6`) | `static_eagle3` | $6.3447 | 1.716x | 192 | 757.7 | 96.4% | 1.01x (0) | 0.00 |
| MoE union (`E=256,k=6`) | `static_dflash` | $4.9853 | 1.348x | 245 | 431.4 | 100.0% | 1.17x (0) | 0.00 |
| MoE union (`E=256,k=6`) | `adaptive` | $3.7759 | 1.021x | 323 | 383.5 | 100.0% | 1.00x (0) | 31.30 |
| MoE union (`E=256,k=6`) | `oracle` | $3.6971 | 1.000x | 330 | 317.5 | 100.0% | 1.18x (0) | 1.50 |

### 4. Routing Method & Bucket Share (Mixed Diurnal + Drift; analytical simulation)

| Workload | Policy | Method Share | Top Discrete Arms |
| --- | --- | --- | --- |
| `llama3_70b` H200 | `adaptive` | none:2.6%, ngram:20.4%, dflash:77.0% | dflash_16:7.6%, dflash_2:27.4%, dflash_4:27.2%, dflash_8:14.8%, ngram_5:20.4%, none:2.6% |
| `llama3_70b` H200 | `oracle` | ngram:10.0%, dflash:90.0% | dflash_16:8.8%, dflash_2:33.5%, dflash_4:29.5%, dflash_8:18.2%, ngram_5:10.0% |
| `deepseek_v4.1` H200 (union) | `adaptive` | none:10.2%, ngram:30.0%, dflash:59.8% | dflash_16:39.6%, dflash_2:2.2%, dflash_4:4.7%, dflash_8:13.3%, ngram_5:30.0%, none:10.2% |
| `deepseek_v4.1` H200 (union) | `oracle` | none:3.3%, ngram:20.0%, dflash:76.7% | dflash_16:46.0%, dflash_2:8.6%, dflash_4:8.7%, dflash_8:13.4%, ngram_5:20.0%, none:3.3% |

### 5. Lossless Multi-Switch Rejection Sampling Check (executed locally on CPU, `V=16`, `n_trials=20,000`, `39` switches, `6.09s`)

| Scope | Trials | Empirical TV | Expected Sampling Noise `E[TV]` | Status (`<= 0.01` pooled) |
| --- | ---: | ---: | ---: | --- |
| Pooled (5 methods, mid-stream switches) | 20,000 | 0.0074 | 0.0070 | PASS |
| `none` (subset) | 4,000 | 0.0154 | - | subset check |
| `ngram` (subset) | 4,000 | 0.0118 | - | subset check |
| `medusa` (subset) | 4,000 | 0.0222 | - | subset check |
| `eagle3` (subset) | 4,000 | 0.0144 | - | subset check |
| `dflash` (subset) | 4,000 | 0.0187 | - | subset check |

### 6. Pass/Fail Summary (Idea 1 Criteria — Mixed `llama3_70b` H200 FP8)

| Criterion | Target | Observed | Status |
| --- | --- | --- | --- |
| Oracle cost ratio & beats all statics | `<= 1.050x` & `< $0.3491` | `1.030x` (`$0.2505`) | PASS |
| Dense high-`B` (`B >= 64`) regression vs AR | `0` slow cycles (`>= 1.00x`) | `0` mixed / `0` diurnal (`min=1.00x`) | PASS |
| `TPOT p99` SLO compliance (`<= 35 ms`) | `>= 99.0%` | `100.00%` | PASS |
| Lossless multi-switch TV (`V=16`, `20k`) | `<= 0.0100` | `0.0074` | PASS |
| Hysteresis switch reduction vs `delta=0` | `>= 50%` cut & `<= 2%` cost penalty | `61.1%` cut (`465 -> 181`), `+0.52%` cost | PASS |

## 4. Key Analytical Findings & Caveats

1. **Roofline crossover + depth trimming drive cost savings:** On mixed diurnal + drift `llama3_70b` FP8 (H200), `adaptive` reaches `$0.2505/1M` (`1.030x` oracle) — `28.2%` below the best static baseline (`static_ngram`, `$0.3491`), `55.4%` below AR (`$0.5618`), and `65.6%` below `static_dflash` (`$0.7284`). Dropping batch-size crossover (`ablation_acceptance_only`) explodes cost to `$0.7030` (`2.889x` oracle) with `2,474` slow cycles at `B >= 64`. Dropping discrete block trimming (`ablation_fixed_depth`) raises cost to `$0.3516` (`1.445x` oracle).
2. **Hysteresis removes churn cheaply:** `hysteresis_delta=0.03` + `min_dwell_cycles=12` cuts switches from `465` (`46.50/1k`) to `181` (`18.10/1k`, **`61.1%` reduction**) at `+0.52%` cost penalty (`$0.2492 -> $0.2505`).
3. **MoE active-expert union flips static `dflash-16` from `1.000x` to `1.348x` oracle:** Without the union penalty, `static_dflash` looks nearly optimal (`$2.5494`, `1.000x` oracle) on single-GPU offloaded `763B` MoE. Adding the active-expert union penalty pushes `static_dflash` up to `$4.9853` (`1.348x` oracle) and elevates `adaptive` (`$3.7759`, `1.021x` oracle) to a `24.3%`–`54.9%` advantage over every static arm.
4. **Why `none` has `0%` oracle share on mixed H200 with `ngram` enabled:** Because `ngram_5` assumes `ragged_verify=True` with `p_hit=0.05..0.18` (low average verify tokens), it stays slightly faster than AR even at `B=128`. Unit tests verify explicit fallback to `none` when `allow_ngram=False` on both `mixed_drift` and fixed-depth diurnal `code`.
5. **Known simulation limits & GPU validation path:** Draft weights for multiple resident drafters consume VRAM; discrete buckets `{2, 4, 8, 16}` mitigate CUDA-graph recompilation; `TPOT p99` uses cycle-time expectation (`tpot_p99_factor=1.0`) rather than multi-request queueing jitter; `deepseek_v4_1_flash_763b_a16b` assumes single-GPU offload rather than multi-node EP. Hardware calibration requires sweeping `t_ver(B, L_M)` on real GPUs (e.g., RTX A6000 `sm_86`, H200, or B200) per [`FREE_COMPUTE_PLAYBOOK.md`](../FREE_COMPUTE_PLAYBOOK.md).

## 5. Verification & References

- Unit tests: `OMP_NUM_THREADS=1 .venv/bin/pytest tests/test_adaptive_spec_router.py -q` (`9 passed in 41.52s`).
- Benchmark: `PYTHONPATH=src OMP_NUM_THREADS=1 .venv/bin/python -c "from inference_frontier.adaptive_spec_router import run_benchmark; print(run_benchmark())"` (exit code `0`).
- Core verified references (matching [`spec_compare.md`](spec_compare.md)):
  - Apoorv Saxena (2023), *Prompt Lookup Decoding*, <https://github.com/apoorvumang/prompt-lookup-decoding>
  - Yaniv Leviathan, Matan Kalman, Yossi Matias (2023), *Fast Inference from Transformers via Speculative Decoding*, [`arXiv:2211.17192`](https://arxiv.org/abs/2211.17192)
  - Tianle Cai et al. (2024), *Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads*, [`arXiv:2401.10774`](https://arxiv.org/abs/2401.10774)
  - Yuhui Li, Fangyun Wei, Chao Zhang, Hongyang Zhang (2025), *EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test*, [`arXiv:2503.01840`](https://arxiv.org/abs/2503.01840)
  - Jian Chen, Yesheng Liang, Zhijian Liu (2026), *DFlash: Block Diffusion for Flash Speculative Decoding*, [`arXiv:2602.06036`](https://arxiv.org/abs/2602.06036) (ICML 2026)
- Additional blueprint references listed in [`inference_innovations.md`](inference_innovations.md) (not independently verified here): `arXiv:2604.09557` (MoE expert-union / unified SD context), `arXiv:2601.12212` (Medusa typical-acceptance distribution-shift caveat), and `arXiv:2609.29364`.
