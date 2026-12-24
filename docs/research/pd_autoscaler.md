# Trace-Driven SLO-Goodput Autoscaler & Dynamic P:D Pool Rebalancer

> **Disclaimer:** Every latency, throughput, goodput, GPU-second, and dollar
> figure in this note is an **analytical simulation, not hardware measurement**,
> produced by [`pd_autoscaler.py`](../../src/inference_frontier/pd_autoscaler.py)
> using approximate published cloud pricing and interconnect specifications.

## 1. Problem & Architecture

Disaggregated prefill/decode (`P:D`) serving eliminates prefill-induced decode
stalls, but any static worker split breaks under shifting input/output length
ratios and prefix-cache hit rates. Using the `pd_scheduler.py` default service
rates ($\mu_P = 32$ uncached tok/ms/worker, $\mu_D = 16 / (12 + 0.6 \times 16)
\approx 0.741$ out tok/ms/worker at $B_{\text{eff}} = 16$), an 8-GPU cluster's
ideal `P:D` split swings from `5.6P:2.4D` (Cold RAG) to `0.1P:7.9D` (Reasoning).

[`pd_autoscaler.py`](../../src/inference_frontier/pd_autoscaler.py) implements
Idea 8 from [`inference_innovations.md`](inference_innovations.md) by composing
five existing repository modules without duplicating their logic:

- [`traces.py`](../../src/inference_frontier/traces.py): `TraceRecord`,
  `generate_bursty_trace` (2-state MMBP arrivals + lognormal lengths + shared
  Zipf prefix hashes), `summarize_trace`, and deterministic token-id helpers.
- [`pd_scheduler.py`](../../src/inference_frontier/pd_scheduler.py):
  `RadixPrefixCache`, `Request`, and `_build_request_tokens` for per-worker
  radix prefix trees, cache-aware victim selection, and optional host-DRAM
  backing-store persistence.
- [`slo_scheduler.py`](../../src/inference_frontier/slo_scheduler.py):
  `SLORequest`, `TPOTSLOMode`, `_req_tpot_value`, `build_gpu_profile`, and
  default SLO/model/hardware constants.
- [`cost_model.py`](../../src/inference_frontier/cost_model.py):
  `HARDWARE_COST_META` (`h200` at `$4.39/GPU-hr`, plus heterogeneous P/D
  pricing support). Draining and warming GPUs stay billed; scaled-down `off`
  GPUs bill `$0/hr`.
- [`kv_transfer.py`](../../src/inference_frontier/kv_transfer.py):
  `TRANSPORT_PRESETS` (`ib_400g` for P->D RDMA transfers and live KV migration;
  `pcie_gen5_x16` single-hop for host-DRAM prefix reloads) and
  `simulate_kv_transfer` for reference transfer profiling.

### Worker State Machine & MPC Objective

Each GPU transitions through explicit non-dropping states:
`active` -> `draining_to_{d,p,off}` -> `warming_{d,p}` (or `off`) -> `active`.
New traffic is never routed to draining, warming, or `off` workers. Active
floors (`min_prefill_workers >= 1`, `min_decode_workers >= 1`) prevent
starvation or deadlock during transitions.

The sliding-horizon MPC controller maximizes predicted **SLO-Goodput per Dollar**:

$$G_{\$} = \frac{\text{Requests completing with } (\text{TTFT} \le T_{\text{TTFT}} \;\land\; \text{TPOT}_{p95} \le T_{\text{TPOT}})}{\int_0^T \bigl(n_P(t) c_P + n_D(t) c_D\bigr)\,dt}$$

accounting for:

1. **Drain & warmup downtime** on the source/target pool over horizon `H`
   (`role_flip_warmup_ms = 250 ms`, `scale_up_warmup_ms = 1500 ms`).
2. **Cold radix-cache eviction loss** on `P -> D` flips when host-DRAM
   persistence is disabled (cache-aware victim selection drains the
   least-loaded, coldest-cache P worker first).
3. **Optional mechanisms:** host-DRAM radix persistence (`dram_reload_transport_key = pcie_gen5_x16`),
   live decode KV migration (`live_kv_migration`, honestly preserving
   `last_token_ms` so migration pauses appear in TBT), queue-triggered hybrid
   colocated-overflow (`enable_hybrid_overflow`, firing when `best_queue_ms >
   overflow_prefill_threshold_ms`), and elastic scaling `N(t) in [2, 8]`.

## 2. Cited Prior Work

As referenced in [`inference_innovations.md`](inference_innovations.md) and
module docstrings:

- **DistServe** (OSDI 2024, `arXiv:2401.09670`): disaggregated P/D serving and
  joint TTFT/TPOT goodput metric.
- **Splitwise** (ISCA 2024, `arXiv:2311.18677`): split prefill/decode pools.
- **TaiChi** (`arXiv:2508.01989`): hybrid colocated-overflow ("latency
  shifting") under pool imbalance.
- **Workload-Router-Pool Architecture** (`arXiv:2603.21354`, provisional
  preprint): two-pool P/D cost and rebalancing theory.
- **Sarathi-Serve** (OSDI 2024, `arXiv:2403.02310`) and **Llumnix** (OSDI 2024,
  `arXiv:2406.03243`): chunked prefill and SLO-aware scheduling background.

## 3. Analytical Simulation Results

Reproduce with:

```bash
OMP_NUM_THREADS=1 PYTHONPATH=src .venv/bin/python -c \
  "from inference_frontier.pd_autoscaler import run_benchmark; print(run_benchmark())"
```

Measured CPU-only runtime: `54.23 s` (`x86_64`, `Python 3.12.16`, `PyTorch
2.16.0+cpu`, `NumPy 2.5.5`, 1 thread). Every figure below is **analytical
simulation, not hardware measurement**.

- Cluster pricing: `8x h200` @ `$4.39/GPU-hr` (`cost_model.HARDWARE_COST_META`).
- Reference `slo_scheduler.build_gpu_profile`: `Qwen3 32B` `fp8` (`32.8 GB`
  weights, `825,500` KV tokens/GPU).
- Reference `kv_transfer.simulate_kv_transfer` (`ib_400g`, `fp16`, `16K`,
  `qwen3_32b`): blocking `99.90 ms` vs. pipelined exposed `1.56 ms` (payload
  `4295.0 MB`).

### Analytical P:D Share Table (analytical simulation, not hardware measurement)

| Workload Regime | Uncached Prompt | Output Tokens | P Load (ms) | D Load (ms) | Ideal P:D Share (8 GPUs) |
|---|---:|---:|---:|---:|---:|
| RAG Cold `20K:200` (0% hit) | 20,000 | 200 | 625.0 | 270.0 | 69.8% P (`5.6P:2.4D`) |
| RAG Warm `20K:200` (50% hit) | 10,000 | 200 | 312.5 | 270.0 | 53.6% P (`4.3P:3.7D`) |
| Multi-turn Chat `2K:300` (50% hit) | 1,000 | 300 | 31.2 | 405.0 | 7.2% P (`0.6P:7.4D`) |
| Reasoning `4K:2K` (75% hit) | 1,000 | 2,000 | 31.2 | 2700.0 | 1.1% P (`0.1P:7.9D`) |

### 4-Phase Trace Summary (`traces.generate_bursty_trace`, 1,000 requests)

- Total requests: `1000`, unique sessions: `72`, unique prefixes: `392`,
  shared-prefix req %: `62.0%`, IAT mean: `276.8 ms`, IAT CV: `1.63`.
- Prompt p50/p95/max: `3200 / 17112 / 24576` tok; Output p50/p95/max:
  `256 / 1888 / 2560` tok.
- Oracle hindsight fixed 8-GPU splits: `(('cold_rag', 6, 2), ('multiturn_agent', 1, 7), ('long_reasoning', 1, 7), ('low_trough', 2, 6))`.
- Oracle hindsight elastic `[2,8]` splits: `(('cold_rag', 5, 2), ('multiturn_agent', 1, 4), ('long_reasoning', 1, 7), ('low_trough', 1, 1))`.

### Main Policy Comparison vs. Static P:D Splits (analytical simulation, not hardware measurement)

> Best static split: **Static 4P:4D** (`277.2` good req/$). Delta % is vs. best
> static split. Goodput counts requests meeting both `TTFT <= req.slo_ttft_ms`
> and `45 ms` `p95` TBT. Draining/warming GPUs remain billed; `off` GPUs bill
> `$0/hr`.

| Policy | Goodput/$ | vs. Best Static | Joint SLO % | TTFT p99 (ms) | TPOT p99 (ms) | Cost ($) | HBM Hit % | Flips (Up/Dn) | Drain+Warm GPU-s | Drop/Stuck |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Static `2P:6D` | 178.3 | -35.7% | 48.3% | 24,199 | 41.4 | $2.709 | 17.0% | 0 (0/0) | 0.0 | 0/0 |
| Static `4P:4D` | 277.2 | +0.0% | 75.1% | 1,819 | 47.4 | $2.709 | 16.9% | 0 (0/0) | 0.0 | 0/0 |
| Static `6P:2D` | 118.5 | -57.3% | 32.1% | 88,105 | 50.4 | $2.709 | 17.0% | 0 (0/0) | 0.0 | 0/0 |
| Colocated RR (8 GPU) | 356.6 | +28.6% | 96.6% | 2,298 | 38.2 | $2.709 | 15.0% | 0 (0/0) | 0.0 | 0/0 |
| Naive Zero-Hysteresis | 340.7 | +22.9% | 92.3% | 3,241 | 27.6 | $2.709 | 16.9% | 29 (0/0) | 26.6 | 0/0 |
| MPC `5s` (cold radix) | 330.8 | +19.3% | 89.6% | 5,279 | 27.0 | $2.709 | 16.9% | 9 (0/0) | 9.1 | 0/0 |
| MPC `5s` (DRAM persist) | 330.8 | +19.3% | 89.6% | 5,217 | 27.0 | $2.709 | 16.9% | 9 (0/0) | 9.3 | 0/0 |
| MPC `5s` Elastic `[2,8]` (DRAM) | 516.6 | +86.3% | 91.3% | 2,777 | 28.8 | $1.767 | 16.9% | 3 (4/10) | 21.2 | 0/0 |
| Oracle Phase Split (8 GPU, DRAM) | 369.2 | +33.2% | 100.0% | 1,180 | 27.0 | $2.709 | 17.1% | 6 (0/0) | 38.3 | 0/0 |
| Oracle Elastic `[2,8]` (DRAM) | 592.2 | +113.6% | 99.8% | 1,371 | 27.6 | $1.685 | 17.1% | 2 (3/8) | 213.1 | 0/0 |

### Ablations: Cache Persistence, Cooldown, Hybrid Overflow & Live KV Migration (analytical simulation, not hardware measurement)

| Variant | Goodput/$ | Joint SLO % | Flips | Drain+Warm GPU-s | Evicted Tok (P->D) | Post-Flip Hit Dip | DRAM Hit / Reload | Mig / Ovfl (P,D) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Naive Zero-Hysteresis | 340.7 | 92.3% | 29 | 26.6 | 630,755 | -11.1 pp | 0.0% / 0.0 ms | 0 / (0P,0D) |
| Cooldown `1s` (cold) | 361.8 | 98.0% | 17 | 21.7 | 391,999 | -12.3 pp | 0.0% / 0.0 ms | 0 / (0P,0D) |
| MPC `5s` (cold radix) | 330.8 | 89.6% | 9 | 9.1 | 320,224 | -2.2 pp | 0.0% / 0.0 ms | 0 / (0P,0D) |
| Cooldown `20s` (cold) | 348.1 | 94.3% | 7 | 7.4 | 285,448 | -1.4 pp | 0.0% / 0.0 ms | 0 / (0P,0D) |
| MPC `5s` (DRAM persist) | 330.8 | 89.6% | 9 | 9.3 | 315,860 | -2.6 pp | 16.6% / 2.6 ms | 0 / (0P,0D) |
| MPC `5s` DRAM + Hybrid Overflow | 368.4 | 99.8% | 9 | 9.1 | 372,031 | -8.3 pp | 16.5% / 2.4 ms | 0 / (36P,0D) |
| MPC `5s` DRAM + Live KV Mig | 350.0 | 94.8% | 9 | 3.0 | 370,709 | -8.3 pp | 16.5% / 2.4 ms | 8 / (0P,0D) |
| MPC `5s` Elastic `[2,8]` (DRAM) | 516.6 | 91.3% | 3 | 21.2 | 292,336 | -1.1 pp | 16.5% / 2.4 ms | 0 / (0P,0D) |

### Per-Phase Breakdown: Joint SLO % (TTFT p99 / TPOT p99 ms) (analytical simulation, not hardware measurement)

| Policy | Cold RAG | Multi-turn Agent | Long Reasoning | Low Trough |
|---|---:|---:|---:|---:|
| Static `2P:6D` | 4.4% (24,366/15.6) | 0.0% (24,264/42.0) | 90.7% (6,021/40.2) | 100.0% (104/31.8) |
| Static `4P:4D` | 95.2% (2,189/22.8) | 98.0% (1,442/25.2) | 27.7% (234/48.0) | 92.5% (109/46.8) |
| Static `6P:2D` | 100.0% (1,362/34.8) | 8.8% (2,985/50.4) | 0.0% (88,126/50.4) | 24.5% (89,754/50.4) |
| MPC `5s` (cold radix) | 76.4% (5,512/22.2) | 82.0% (5,488/24.0) | 100.0% (310/27.6) | 100.0% (104/28.2) |
| MPC `5s` (DRAM persist) | 76.4% (5,507/22.8) | 82.0% (5,373/24.0) | 100.0% (310/27.0) | 100.0% (104/27.0) |
| MPC `5s` Elastic `[2,8]` (DRAM) | 79.2% (3,054/29.4) | 86.0% (2,598/30.0) | 100.0% (293/28.2) | 100.0% (113/28.8) |
| Oracle Elastic `[2,8]` (DRAM) | 100.0% (1,535/25.8) | 99.2% (1,146/25.2) | 100.0% (307/28.2) | 100.0% (109/28.8) |

### Idea 8 Criterion Check (analytical simulation, not hardware measurement)

- Best static split (`Static 4P:4D`): `277.2` good req/$
- MPC `1s` (cold radix, 8 GPU) vs. best static: `+30.5%` (PASS vs. >= +15% target)
- MPC `5s` (cold radix, 8 GPU) vs. best static: `+19.3%` (PASS vs. >= +15% target)
- MPC `5s` (DRAM persist, 8 GPU) vs. best static: `+19.3%` (PASS vs. >= +15% target)
- MPC `5s` Elastic `[2,8]` (DRAM persist) vs. best static: `+86.3%` (PASS vs. >= +15% target)
- Drain/cache-loss MPC `1s` (cold) beats naive zero-hysteresis: `PASS` (17 vs. 29 flips; `361.8` vs. `340.7` good req/$)
- Drain/cache-loss MPC `5s` (cold) beats naive zero-hysteresis: `FAIL` (9 vs. 29 flips; `330.8` vs. `340.7` good req/$)
- Zero dropped/stuck requests across all runs: `PASS`

## 4. Key Analytical Observations & Caveats

1. **Dynamic rebalancing beats every static split:** Static `4P:4D` reaches
   `277.2` good req/$ (`75.1%` Joint SLO) because `long_reasoning` saturates
   `4D` (`27.7%` SLO, TPOT p99 `48.0 ms`). Even cold-radix fixed-8-GPU MPC
   reaches `330.8` (`+19.3%` at `5s` cooldown) and `361.8` (`+30.5%` at `1s`
   cooldown). Elastic scaling `[2,8]` during `low_trough` cuts total cost from
   `$2.709` to `$1.767` (`-34.8%`), lifting MPC to `516.6` good req/$ (`+86.3%`
   vs. best static; Oracle Elastic reaches `592.2`, `+113.6%`).
2. **Cooldown trade-off (honest `5s` vs. `1s` comparison):** With
   `max_concurrent_transitions=1`, a `5s` cooldown slows multi-worker shifts
   (`4P -> 6P` takes `10s`, `6P -> 1P` takes `25s`), causing Cold RAG and
   Multi-turn Agent queue spikes (`330.8` good req/$, failing to beat Naive's
   `340.7`). Lowering cooldown to `1s` keeps MPC hysteresis and cuts flips from
   `29` to `17` (`-41%`) and drain+warmup overhead from `26.6` to `21.7` GPU-s
   while reaching `361.8` good req/$ (`+6.2%` vs. Naive).
3. **Hybrid overflow & live KV migration recover transition lag:** Adding
   queue-triggered TaiChi-style overflow (`best_queue_ms > 400 ms`) to `MPC 5s`
   offloads `36` burst prefills onto idle decode workers, lifting Joint SLO from
   `89.6%` to `99.8%` (`368.4` good req/$, within `0.8` of fixed-8-GPU Oracle's
   `369.2`). Live KV migration (`8` migrated requests) cuts drain+warmup GPU-s
   from `9.3` to `3.0` and lifts `MPC 5s` from `330.8` to `350.0` good req/$.
4. **Why `Colocated RR` performs strongly here (`356.6`, `96.6%` SLO):** In the
   default `pd_scheduler.py` alternating model, a `512`-token prefill chunk
   takes `16 ms` with zero P->D transfer and zero KV re-read attention penalty
   (unlike `slo_scheduler.estimate_iteration_ms`), giving fluid 8-GPU capacity
   sharing with TPOT p99 `38.2 ms < 45 ms`. Tighter TPOT SLOs, larger chunks, or
   full KV re-read modeling widen disaggregated P:D's advantage over colocated.
5. **Post-flip hit dip & DRAM persistence caveats:** `Post-Flip Hit Dip` values
   are negative (`-1.1 pp` to `-12.3 pp`) because `P -> D` flips predominantly
   fire at the `cold_rag` (`0%` prefix reuse) -> `multiturn_agent` (`~60%`
   reuse) phase boundary, so post-flip hit rate rises even while `285K-631K`
   cached tokens are evicted. Host-DRAM persistence (`16.5-16.6%` DRAM hit rate,
   `2.4-2.6 ms` reload) yields neutral Goodput/$ (`330.8` vs. `330.8`) on this
   trace because `multiturn_agent` and `long_reasoning` are decode-bound rather
   than prefill-bound. Real hardware validation requires replaying BurstGPT /
   ShareGPT traces on `llm-d` / `ai-dynamo/dynamo` to measure live KV migration,
   container/CUDA-graph warm-start, and scrape lag.
