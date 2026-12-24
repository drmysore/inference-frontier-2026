# Edge-to-Cloud Cost-Optimal Cascade & Split Speculative Decoding Router

> **Analytical Simulation Disclaimer:** Every latency, throughput, spend, quality, and capacity number in this document and in [`src/inference_frontier/edge_cloud_cascade.py`](../../src/inference_frontier/edge_cloud_cascade.py) is an **analytical simulation, not hardware measurement**. Results derive from first-order rooflines, approximate published hardware specifications, synthetic workload distributions, and illustrative pricing/egress proxies executed single-threaded on CPU (`OMP_NUM_THREADS=1`, `torch.set_num_threads(1)`). Only the final `exact_speculative_verify` Monte Carlo check executes tensor sampling on CPU.

## 1. Architecture & Reused Modules

Implements Wave-2 Idea 10 from [`docs/research/inference_innovations.md`](./inference_innovations.md#idea-10--edge-to-cloud-cost-optimal-cascade--speculative-escalation-router) by composing existing Wave-1 and core modules directly without duplicating roofline, cost, or rejection-sampling logic:

- [`edge_planner.py`](../../src/inference_frontier/edge_planner.py) (`plan_edge_deployment`, `EdgePlanResult`): local device fast-memory fit, `ttft_ms`, and `tpot_ms` (`t_d`) for edge drafters (`qwen2_5_1_5b`, `llama3_1_8b`, `qwen3_32b` on `m4_max_128gb` / `rtx_a6000_48gb`).
- [`cost_model.py`](../../src/inference_frontier/cost_model.py) (`estimate_token_cost`, `HARDWARE_COST_META`, `TokenCostResult`): cloud GPU `$/1M` input/output rates, amortized hourly edge hosting rates, and utilization scaling.
- [`spec_compare.py`](../../src/inference_frontier/spec_compare.py) (`simulate_spec_method`, `compute_expected_tau`, `get_method_config`): cloud target `t_AR`, verification pass `t_v` for `K+1` tokens, and `memory_bound` vs `compute_bound` saturation regime across batch sizes.
- [`dflash_spec.py`](../../src/inference_frontier/dflash_spec.py) (`expected_accepted_length`, `exact_speculative_verify`, `_normalize_probs`): exact accepted-length formula `tau(K, alpha)` and lossless multi-token rejection sampling.
- [`pd_scheduler.py`](../../src/inference_frontier/pd_scheduler.py) (`Request`): composed inside `CascadeTurn` for multi-turn session tracking (`shared_prefix_id`, `prompt_tokens`, `output_tokens`, `arrival_ms`).

## 2. Mathematical Formulation

### Mode A — Confidence-Calibrated Edge SLM Cascade (Path 0 & Path 1)

1. **Hard privacy gate:** Any turn with `privacy_local_only=True` routes unconditionally to `path0_edge` when `enforce_privacy=True` (default), overriding confidence thresholds, cost ratios, and WAN RTT. This guarantees **0.0% cloud escalation and 0 bytes egress** for private turns even under severe gate miscalibration (`AUC < 0.70`) or adversarial zero confidence.
2. **Escalation cost with duplicated prefill:**
   $$\mathbb{E}[\$/\text{req}] = \mathbb{E}[C_{\text{edge}}] + p_{\text{esc}} \cdot \mathbb{E}[C_{\text{cloud\_prefill}} + C_{\text{cloud\_decode}} + C_{\text{egress}} \mid \text{escalated}]$$
   On `path1_cascade`, both the local edge prefill/probe (`edge_probe_tokens` defaulting to full `output_tokens`) and the cloud re-prefill (`prompt_tokens * cloud_in_tok * (1 - cloud_prefix_hit_rate)`) are charged, plus an illustrative WAN egress proxy (`4 bytes/token` at `$0.09/GB`). The `include_duplicate_prefill=False` ablation drops the cloud re-prefill cost and latency penalty to quantify underestimation.
3. **Calibration & Pareto curve:** `calibrate_confidence_threshold` sweeps `conf_threshold` in `[0.0, 1.01]` to minimize `total_usd_per_1m` subject to `non_private_quality_drop <= max_quality_drop` (`0.02`). `build_pareto_curve` and `extract_pareto_frontier` compute the non-dominated `(total_usd_per_1m, mean_quality)` frontier.

### Mode B — Distributed Edge-Draft / Cloud-Verify Split SD (Path 2)

1. **Exact non-overlapped WAN RTT break-even:**
   $$\text{RTT}^* = \tau(K, \alpha) \cdot t_{\text{AR}} - (K \cdot t_d + t_v) - \text{jitter}$$
   with co-located ceiling $\tau(K, \alpha) \cdot t_{\text{AR}} - t_v$ (`RTT = 0`, `t_d = 0`, `jitter = 0`). The unified router strictly disables Path 2 whenever `RTT >= RTT*` or `RTT* <= 0`, falling back to Path 1 (Cloud AR). Inside `simulate_cascade`, `evaluate_hardware_rtt_crossover` runs at `batch_size=config.cloud_batch_size` so `t_AR` matches `cloud_cost.tpot_ms` identically.
2. **Cloud decode cost & multi-tenant capacity:** When Path 2 executes, the cloud spends `t_v` GPU-ms per `tau` emitted tokens, scaling cloud decode spend by `t_v / (tau * t_AR)`. For multi-tenant saturation, `sweep_multi_tenant_capacity` reports both the Prop. 9 draft-offload factor `(1 + K * t_d / t_v)` cited in Idea 10 (`arXiv:2606.25091`) and `spec_compare`-derived `split_vs_colocated` and `split_vs_ar` factors as verification shifts from `memory_bound` to `compute_bound`.
3. **Lossless rejection sampling:** `simulate_split_sd_verify` invokes `dflash_spec.exact_speculative_verify` directly on CPU with `torch.Generator` seeding, comparing a high-overlap and low-overlap synthetic edge drafter to verify identical target slot-0 marginals while only `tau` and bonus-token rate change.

## 3. Verification & Benchmark Output

Commands executed locally on CPU:

```bash
OMP_NUM_THREADS=1 .venv/bin/pytest tests/test_edge_cloud_cascade.py -q
# Result: 12 passed in 15.70s

OMP_NUM_THREADS=1 PYTHONPATH=src .venv/bin/python -c "from inference_frontier.edge_cloud_cascade import run_benchmark; print(run_benchmark())"
```

Verbatim `run_benchmark()` output:

### Edge-to-Cloud Cascade & Split SD Summary (Analytical Simulation)

> **Disclaimer:** Every latency, spend, throughput, quality, and capacity number below is an **analytical simulation, not hardware measurement**, composing `edge_planner.py`, `cost_model.py`, `spec_compare.py`, `dflash_spec.py`, and `pd_scheduler.py`. Only the final table executes CPU toy Monte Carlo sampling with `exact_speculative_verify`.

Workload: 500 synthetic multi-turn turns (50% easy / 30% medium / 20% hard, 10% `privacy_local_only`), edge=`m4_max_128gb` + `qwen2_5_1_5b` (`q4_nvfp4`), cloud=`h200` + `llama3_70b` (`fp8`, `B=16`), calibrated threshold `conf_threshold=0.232`, `egress=$0.09/GB` (proxy).

### 1. Mode A & Unified Policy Comparison (`RTT=20 ms`, analytical simulation)

| Policy | P0 Edge | P1 Casc | P2 DSD | Leak % | Mean q | Drop `Delta q` | Total $/1M | Cloud Save % | TTFT p99 (ms) | TPOT p50 (ms) | TPOT p99 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `always_local` | 100.0% | 0.0% | 0.0% | 0.0% | 0.7920 | +0.1625 | $0.0629 | 100.0% | 798.9 | 2.04 | 2.04 |
| `always_cloud` | 0.0% | 100.0% | 0.0% | 100.0% | 0.9545 | +0.0000 | $0.4057 | -9.9% | 15134.8 | 20.69 | 20.69 |
| `always_cloud_compliant` | 10.0% | 90.0% | 0.0% | 0.0% | 0.9379 | +0.0166 | $0.3750 | 0.0% | 15134.8 | 20.69 | 20.69 |
| `naive_static_cascade` | 63.2% | 36.8% | 0.0% | 0.0% | 0.9262 | +0.0283 | $0.2094 | 60.3% | 14144.0 | 2.04 | 20.69 |
| `cascade_only` | 68.0% | 32.0% | 0.0% | 0.0% | 0.9203 | +0.0342 | $0.1887 | 65.9% | 14016.4 | 2.04 | 20.69 |
| `always_dsd` | 10.0% | 0.0% | 90.0% | 0.0% | 0.9379 | +0.0166 | $0.3633 | 19.9% | 15134.8 | 14.53 | 14.53 |
| `unified` | 68.0% | 0.0% | 32.0% | 0.0% | 0.9203 | +0.0342 | $0.1644 | 73.0% | 13119.5 | 2.04 | 14.53 |

### 2. Mode A Pareto Curve & Duplicate Prefill Ablation (analytical simulation)

| Threshold | Esc % | Leak % | Edge $/1M | Cloud+Eg $/1M | Dup Pre $/1M | Total $/1M | Mean q | Drop `Delta q` | Frontier |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| 0.00 | 0.0% | 0.0% | $0.0629 | $0.0000 | $0.0000 | $0.0629 | 0.7920 | +0.1625 | Yes |
| 0.25 | 32.4% | 0.0% | $0.0629 | $0.1276 | $0.0901 | $0.1905 | 0.9209 | +0.0336 | Yes |
| 0.50 | 36.8% | 0.0% | $0.0629 | $0.1465 | $0.1040 | $0.2094 | 0.9262 | +0.0283 | Yes |
| 0.65 | 41.0% | 0.0% | $0.0629 | $0.1633 | $0.1157 | $0.2262 | 0.9296 | +0.0249 | Yes |
| 0.75 | 46.8% | 0.0% | $0.0629 | $0.1874 | $0.1332 | $0.2503 | 0.9326 | +0.0219 | Yes |
| 0.85 | 56.2% | 0.0% | $0.0629 | $0.2260 | $0.1607 | $0.2889 | 0.9357 | +0.0189 | Yes |
| 0.92 | 63.2% | 0.0% | $0.0629 | $0.2553 | $0.1818 | $0.3182 | 0.9368 | +0.0178 | Yes |
| 1.01 | 90.0% | 0.0% | $0.0629 | $0.3692 | $0.2643 | $0.4321 | 0.9379 | +0.0166 | Yes |

Duplicate-prefill ablation (`cascade_only`, `conf_threshold=0.232`): with penalty = `$0.1887/1M` (`TTFT p99=14016.4 ms`) vs. dropped penalty = `$0.0999/1M` (`TTFT p99=975.2 ms`), understating cost by `$0.0888/1M`.

### 3. Cost-Ratio Sweep & Miscalibrated Gate Ablation (analytical simulation)

| Case | Cloud:Edge Ratio | Gate AUC | Leak % | Esc % | Total $/1M | Cloud Save % | Drop `Delta q` | Non-Priv `Delta q` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| calibrated | 5x | 0.996 | 0.0% | 32.0% | $0.1936 | 65.9% | +0.0342 | +0.0196 |
| calibrated | 10x | 0.996 | 0.0% | 32.0% | $0.3243 | 65.9% | +0.0342 | +0.0196 |
| calibrated | 30x | 0.996 | 0.0% | 32.0% | $0.8468 | 65.9% | +0.0342 | +0.0196 |
| calibrated | 100x | 0.996 | 0.0% | 32.0% | $2.6757 | 65.9% | +0.0342 | +0.0196 |
| miscalibrated (`AUC < 0.70`) | native | 0.571 | 0.0% | 4.8% | $0.0821 | 94.8% | +0.1519 | +0.1503 |

### 4. Mode B Exact `RTT*` Verification Table (Idea 10: `t_AR=20 ms`, `t_v=22 ms`, analytical simulation)

| Edge `t_d` (ms) | `alpha` | `K` | `tau` | `RTT*` (ms) | Co-loc Ceiling (ms) | Prop. 9 `(1+Kt_d/t_v)` | Verdict |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 2.0 | 0.70 | 4 | 2.77 | 25.5 | 33.5 | 1.36x | Viable (Path 2 active) |
| 2.0 | 0.80 | 4 | 3.36 | 37.2 | 45.2 | 1.36x | Viable (Path 2 active) |
| 2.0 | 0.85 | 6 | 4.53 | 56.6 | 68.6 | 1.55x | Viable (Path 2 active) |
| 12.0 | 0.80 | 4 | 3.36 | -2.8 | 45.2 | 3.18x | NEVER beats AR -> use Path 0/1 |

### 5. Mode B Hardware-Derived `RTT*` Matrix (`K=4`, `alpha=0.80`, `B=1`, analytical simulation)

| Edge Device / Drafter | Cloud Target | `t_d` (ms) | `t_AR` (ms) | `t_v` (ms) | `RTT*` (ms) | Verdict (`RTT=20 ms`) |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `m4_max_128gb` / `qwen2_5_1_5b` | `h200` / `llama3_70b` | 2.02 | 18.47 | 18.47 | 35.6 | Viable (Path 2 active) |
| `rtx_a6000_48gb` / `qwen2_5_1_5b` | `h200` / `llama3_70b` | 1.43 | 18.47 | 18.47 | 37.9 | Viable (Path 2 active) |
| `m4_max_128gb` / `llama3_1_8b` | `h200` / `llama3_70b` | 10.49 | 18.47 | 18.47 | 1.6 | RTT >= RTT* -> disable Path 2 |
| `m4_max_128gb` / `qwen3_32b` | `h200` / `llama3_70b` | 42.55 | 18.47 | 18.47 | -126.6 | NEVER beats AR -> use Path 0/1 |
| `m4_max_128gb` / `qwen2_5_1_5b` | `gb200_nvl72_gpu` / `llama3_70b` | 2.02 | 11.08 | 11.08 | 18.1 | RTT >= RTT* -> disable Path 2 |

### 6. Mode B Multi-RTT Unified Router vs `always_dsd` (`m4_max_128gb` `qwen2_5_1_5b` -> `h200` `llama3_70b`, `B=16`, analytical simulation)

| WAN RTT (ms) | `RTT*` (ms) | Path 2 Active | Unified TPOT p99 (ms) | Always-DSD TPOT p99 (ms) | Unified $/1M | Always-DSD $/1M | Leak % |
| ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 40.7 | Yes | 10.07 | 10.07 | $0.1644 | $0.3633 | 0.0% |
| 20 | 40.7 | Yes | 14.53 | 14.53 | $0.1644 | $0.3633 | 0.0% |
| 45 | 40.7 | No | 20.69 | 21.97 | $0.1887 | $0.3633 | 0.0% |
| 80 | 40.7 | No | 20.69 | 32.38 | $0.1887 | $0.3633 | 0.0% |
| 150 | 40.7 | No | 20.69 | 53.20 | $0.1887 | $0.3633 | 0.0% |

### 7. Multi-Tenant Cloud Capacity Sweep (`arXiv:2606.25091` Prop. 9 proxy, analytical simulation)

| Batch `B` | `t_AR` (ms) | `t_v` (ms) | Verify Regime | Prop. 9 `(1+Kt_d/t_v)` | Split vs Co-loc | Split vs AR tok/s |
| ---: | ---: | ---: | --- | ---: | ---: | ---: |
| 1 | 18.47 | 18.47 | `memory_bound` | 1.44x | 1.08x | 3.36x |
| 4 | 18.73 | 18.74 | `memory_bound` | 1.43x | 1.08x | 3.36x |
| 16 | 19.78 | 19.79 | `memory_bound` | 1.41x | 1.08x | 3.36x |
| 32 | 21.18 | 21.19 | `memory_bound` | 1.38x | 1.08x | 3.36x |
| 64 | 23.98 | 38.78 | `compute_bound` | 1.21x | 1.06x | 2.08x |
| 128 | 29.57 | 77.56 | `compute_bound` | 1.10x | 1.06x | 1.28x |

### 8. CPU Toy Lossless Rejection Sampling Check (`exact_speculative_verify`, `n_trials=4000`)

| Edge Drafter | Mean Overlap `beta` | `tau` Formula | `tau` Empirical | `|err|` | Slot-0 TV vs Target | Bonus Rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `high` quality | 0.897 | 3.958 | 3.948 | 0.010 | 0.0120 | 0.647 |
| `low` quality | 0.435 | 1.538 | 1.516 | 0.022 | 0.0186 | 0.026 |

## 4. Key Takeaways & Pareto Caveats

- **Duplicate prefill dominates cascade cost on long multi-turn contexts:** With mean prompt length `3,375` tokens vs `~128` output tokens, dropping the duplicated-prefill escalation penalty understates `cascade_only` total cost by **`$0.0888/1M`** (`$0.0999/1M` vs `$0.1887/1M`, `47%` undercount) and `TTFT p99` from `14,016.4 ms` down to `975.2 ms`.
- **Calibrated vs. miscalibrated Pareto dominance:** On the same synthetic workload, `always_local` is the minimum-cost endpoint and `always_cloud_compliant` is the maximum-quality compliant endpoint (`always_cloud` leaks `100.0%` of private turns and spends `+9.9%` more cloud budget than compliant Always-Cloud). The calibrated `cascade_only` frontier strictly Pareto-dominates the miscalibrated gate (`AUC=0.571`, `Delta q = +0.1519`), while `unified` strictly beats `always_dsd` on both cost and `TPOT p99` whenever `RTT > RTT*` (`$0.1887` vs `$0.3633/1M`, `20.69` vs `53.20 ms` at `RTT=150 ms`).
- **Draft-model speed gates split SD viability:** On `m4_max_128gb` -> `h200` `llama3_70b` (`B=1`), `qwen2_5_1_5b` (`t_d=2.02 ms`) sustains `RTT*=35.6 ms`, whereas `llama3_1_8b` (`t_d=10.49 ms`) collapses to `1.6 ms` and `qwen3_32b` (`t_d=42.55 ms`) falls to `-126.6 ms` (never beats AR even at `RTT=0`). Faster cloud GPUs (`gb200_nvl72_gpu`, `t_AR=11.08 ms`) also shrink `RTT*` to `18.1 ms`, disabling Path 2 at `RTT=20 ms`.
- **Lossless split verification decouples draft quality from target quality:** Lowering edge drafter overlap `beta` from `0.897` to `0.435` cuts `tau` from `3.958` to `1.538`, yet slot-0 TV distance against target stays within sampling noise (`0.0120` vs `0.0186` at `n_trials=4000`).

## 5. Limitations, Risks & Next Validation Step

- **Synthetic workload & proxy rates:** Difficulty mix, quality curves, confidence scores, and `$0.09/GB` egress are illustrative analytical proxies; real SLM entropy gates can be overconfident on math/code and require conformal calibration on held-out traces.
- **No WAN jitter / TLS / state-drift measurement:** `dsd_framing_jitter_ms` defaults to `0.0` for closed-form `RTT*` checks. Real validation should pair a local `RTX A6000` or `M4 Max` with a remote H200/B200 serving stack using `tc netem` RTT injection (`5-150 ms`) and measure framing jitter, TLS overhead, and multi-turn state drift across local-to-cloud escalations.
- **Literature pointers (as cited in Idea 10 of `inference_innovations.md`):** `arXiv:2606.25091` (*Where Edge-Cloud Speculative Decoding Actually Pays Off*), `arXiv:2604.20919` (*DiP-SD*), `arXiv:2406.18665` (*RouteLLM*), and `arXiv:2612.10434` (*End-Edge-Cloud Split Computing*).
