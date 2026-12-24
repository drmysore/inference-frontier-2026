# Chunked Prefill & SLO-Aware Admission Control

> **Disclaimer:** Every latency, throughput, goodput, and GPU-hour figure from
> `slo_scheduler.py` in this note is an **analytical discrete-event simulation,
> not hardware measurement**, derived from approximate published specifications
> in `src/inference_frontier/hw_sim.py`. Paper numbers are cited separately
> with their published venues and arXiv identifiers.

## 1. Problem & Technique

Iteration-level (continuous) batching, introduced by **Orca** (OSDI 2022), lets
requests enter and leave a batch after each forward pass instead of waiting for
the longest sequence in a static batch. However, when a serving engine schedules
full unchunked prefills ahead of or alongside ongoing decodes, long prompts
create **generation stalls**: a single 4,096- to 8,192-token prefill holds the
GPU in a compute-bound forward pass for hundreds of milliseconds, spiking
time-between-tokens (TBT / TPOT) for every co-running decode stream.

**Sarathi-Serve** (OSDI 2024, `arXiv:2403.02310`) resolves this tension with
two mechanisms modeled in [`slo_scheduler.py`](../../src/inference_frontier/slo_scheduler.py):

1. **Chunked prefill:** split long prompts into bounded chunks so no single
   iteration exceeds a per-iteration token budget $B$ (e.g., `256`, `512`, or
   `1024`). Each subsequent chunk pays a KV-cache re-read over previously
   prefilled prompt tokens, modeling the real attention bandwidth overhead of
   smaller chunks.
2. **Stall-free hybrid batching:** every iteration packs ongoing decode tokens
   first (1 token each), then fills the leftover budget `max(0, B - len(decodes))`
   with prefill chunk tokens. Active decodes execute every step without waiting
   for an entire prompt to finish.

Even with stall-free chunking, **overload causes congestive collapse**: when
bursty arrivals exceed prefill capacity, an unbounded FCFS queue grows past
TTFT deadlines so almost every completed request violates its latency SLO—burning
GPU compute on doomed work. **DistServe** (OSDI 2024, `arXiv:2401.09670`)
formalized **goodput** as the sustainable request rate meeting *both* TTFT and
TPOT SLOs, and **Llumnix** (OSDI 2024, `arXiv:2406.03243`) showed the value of
priority- and SLO-aware scheduling under heterogeneous requests. Our
`slo_admit_chunked` policy layers three non-oracle controls onto Sarathi-style
chunking at the same token budget `B=512`:

- **Priority / Earliest-Deadline-First (EDF) ordering** over `(-priority,
  arrival_ms + slo_ttft_ms, arrival_idx)`, allowing urgent short requests to
  step between materialized KV chunks of lower-priority long prompts with zero
  recompute.
- **Arrival-time early shedding:** predicts TTFT from the current backlog of
  ahead-ranked prefill tokens and the analytical iteration latency model; if
  predicted TTFT exceeds `slo_ttft_ms * 0.95`, the request is rejected before
  consuming any GPU cycles.
- **Unstarted queue-head expiration:** if newly arriving higher-priority bursts
  push an already-queued, *unstarted* low-priority request past its TTFT
  deadline, it is shed before prefill begins rather than wasting FLOPs.

### Single-GPU Roofline Step Model

Reusing `HARDWARE_PRESETS["h200"]`, `MODEL_PRESETS["qwen3_32b"]`,
`COMPUTE_EFFICIENCY = 0.60`, and `MEMORY_EFFICIENCY = 0.80` from `hw_sim.py`
(`fp8` storage and compute: `32.8 GB` weights, `131.1 KB/tok` KV,
`825,500` KV-token HBM capacity, `1187.4 TFLOPS`, `3840.0 GB/s`, plus
`0.5 ms` fixed per-iteration scheduling/launch overhead):

- One iteration reads active weights once and reads KV for active decodes plus
  `(prior_len + chunk_len)` for each prefill chunk (capturing KV re-read cost).
- Step latency is `0.5 + max(total_flops / eff_tflops, total_bytes / eff_bw)`.
- For `Qwen3 32B (fp8)` on 1× `H200` with `B_dec = 16`, `ctx = 1024`:
  decode-only takes `9.6 ms`, `chunk=256` takes `15.6 ms`, `chunk=512` takes
  `29.8 ms`, `chunk=1024` takes `58.6 ms`, and an unchunked `4096`-token prompt
  takes `237.0 ms` (`8192` tokens: `491.0 ms`).

`SLORequest` matches the planned `traces.py` schema `(timestamp_ms, session_id,
prefix_hash, prompt_tokens, output_tokens)` plus optional `(priority,
slo_ttft_ms, slo_tpot_ms)` and accepts duck-typed records directly.

## 2. Analytical Simulation Results

Generated via:

```bash
OMP_NUM_THREADS=1 PYTHONPATH=src .venv/bin/python -c \
  "from inference_frontier.slo_scheduler import run_benchmark; print(run_benchmark())"
```

Runtime: `3.41 s` (CPU-only, 1 thread). Goodput counts a completed request as
good iff `TTFT <= req.slo_ttft_ms` (`600 ms` short/high-priority, `1500 ms`
long/low-priority) **and** per-request `p95` TBT `<= 45 ms`. `TPOT p50/p99`
reports the aggregate per-token decode inter-token latency (TBT) distribution.

> **Disclaimer:** Analytical discrete-event simulation, not hardware measurement.
> Profiled analytically from `hw_sim` specs for `Qwen3 32B` (`fp8`) on 1x
> `NVIDIA H200 SXM` (weights `32.8 GB`, KV capacity `825,500` tokens, eff
> `1187.4 TFLOPS` / `3840.0 GB/s`, kernel overhead `0.5 ms`/iter).

### Load: `low` (25 requests over 15s, ~1.67 req/s offered, avg prompt 1516 tok, ~2,527 prefill tok/s)

| Policy | Total req/s | Goodput req/s | Goodput % | TTFT p50 (ms) | TTFT p99 (ms) | TPOT p50 (ms) | TPOT p99 (ms) | Shed % | Hi-Prio Good % | Lo-Prio Good % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FCFS Unchunked | 1.60 | 1.60 | 100.0% | 35.1 | 365.4 | 9.2 | 24.8 | 0.0% | 100.0% | 100.0% |
| Sarathi Chunked (B=256) | 1.60 | 1.60 | 100.0% | 53.7 | 387.2 | 9.2 | 15.3 | 0.0% | 100.0% | 100.0% |
| Sarathi Chunked (B=512) | 1.60 | 1.60 | 100.0% | 36.2 | 379.4 | 9.2 | 30.4 | 0.0% | 100.0% | 100.0% |
| Sarathi Chunked (B=1024) | 1.60 | 1.35 | 84.0% | 55.3 | 376.5 | 9.2 | 59.2 | 0.0% | 76.5% | 100.0% |
| SLO Admit + Chunked (B=512) | 1.60 | 1.60 | 100.0% | 37.0 | 390.0 | 9.2 | 30.4 | 0.0% | 100.0% | 100.0% |

### Load: `medium` (88 requests over 15s, ~5.87 req/s offered, avg prompt 1322 tok, ~7,758 prefill tok/s)

| Policy | Total req/s | Goodput req/s | Goodput % | TTFT p50 (ms) | TTFT p99 (ms) | TPOT p50 (ms) | TPOT p99 (ms) | Shed % | Hi-Prio Good % | Lo-Prio Good % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FCFS Unchunked | 5.60 | 3.43 | 61.4% | 216.3 | 804.3 | 9.7 | 236.1 | 0.0% | 56.5% | 73.1% |
| Sarathi Chunked (B=256) | 5.59 | 4.83 | 86.4% | 239.6 | 897.6 | 9.5 | 16.1 | 0.0% | 80.6% | 100.0% |
| Sarathi Chunked (B=512) | 5.59 | 4.96 | 88.6% | 229.1 | 856.8 | 9.7 | 31.7 | 0.0% | 83.9% | 100.0% |
| Sarathi Chunked (B=1024) | 5.59 | 2.48 | 44.3% | 241.9 | 846.7 | 9.7 | 61.9 | 0.0% | 45.2% | 42.3% |
| SLO Admit + Chunked (B=512) | 5.59 | 5.59 | 100.0% | 47.4 | 953.1 | 9.7 | 31.8 | 0.0% | 100.0% | 100.0% |

### Load: `overload` (239 requests over 15s, ~15.93 req/s offered, avg prompt 1216 tok, ~19,376 prefill tok/s)

| Policy | Total req/s | Goodput req/s | Goodput % | TTFT p50 (ms) | TTFT p99 (ms) | TPOT p50 (ms) | TPOT p99 (ms) | Shed % | Hi-Prio Good % | Lo-Prio Good % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FCFS Unchunked | 12.66 | 0.11 | 0.8% | 2527.6 | 4655.4 | 21.9 | 363.9 | 0.0% | 1.1% | 0.0% |
| Sarathi Chunked (B=256) | 12.51 | 1.52 | 12.1% | 2697.2 | 5006.9 | 15.0 | 16.2 | 0.0% | 8.0% | 23.1% |
| Sarathi Chunked (B=512) | 12.62 | 1.53 | 12.1% | 2631.4 | 4811.7 | 29.4 | 31.8 | 0.0% | 8.0% | 23.1% |
| Sarathi Chunked (B=1024) | 12.68 | 0.11 | 0.8% | 2564.5 | 4677.4 | 58.2 | 62.8 | 0.0% | 1.1% | 0.0% |
| SLO Admit + Chunked (B=512) | 13.69 | 13.69 | 93.3% | 57.9 | 1426.5 | 29.2 | 31.7 | 6.7% | 100.0% | 75.4% |

### Overload Goodput Efficiency (GPU-hours per 10,000 Goodput Requests)

| Policy | Goodput req/s | GPU-hr / 10k good req | Relative GPUs Needed (vs. FCFS) |
|---|---:|---:|---:|
| FCFS Unchunked | 0.11 | 26.221 | 1.00x |
| Sarathi Chunked (B=512) | 1.53 | 1.814 | 0.07x |
| SLO Admit + Chunked (B=512) | 13.69 | 0.203 | 0.01x |

### Key Observations & Uniform-Priority Ablation

- **Oversized chunk budgets hurt even at low load:** `B=1024` yields `~58–63 ms`
  TPOT p99 across all loads, exceeding the `45 ms` SLO and cutting `medium`
  goodput to `44.3%` even though its TTFT p99 (`846.7 ms`) beats `B=512`.
- **Small chunk overhead:** `B=256` keeps TPOT p99 at `15.3–16.2 ms`, but pays
  more per-iteration launch overhead and KV re-reads, lifting `overload` TTFT
  p99 from `4811.7 ms` (`B=512`) to `5006.9 ms`.
- **Stall-free decoding vs. queue collapse:** at `overload`, `Sarathi Chunked
  (B=512)` meets the TPOT SLO for `239/239` requests (`tpot_p99=31.8 ms`), yet
  loses `210/239` requests to TTFT violations (`goodput=1.53 req/s`).
- **Peak KV footprint drops:** `slo_admit_chunked` peaks at `39,826` KV tokens
  vs. `45,554` (`Sarathi B=512`) and `89,305` (`FCFS Unchunked`).
- **Shedding alone (uniform-priority ablation):** setting all `239` overload
  requests to `priority=0` and `slo_ttft_ms=1200 ms` still gives
  `fcfs_unchunked = 0.11 req/s (0.8%)`, `sarathi_chunked (B=512) = 2.27 req/s
  (18.0%)`, and `slo_admit_chunked (B=512) = 13.77 req/s (93.7%, 15 early sheds,
  0 expired, TTFT p99 = 1151.3 ms)`. Rejecting just `6.3–6.7%` of requests
  (mostly 4k–6k-token prompts during bursts) frees enough prefill FLOPs to keep
  the remaining ~93% inside SLO.
- **Note on `mean` TPOT:** under the looser per-request `mean` TPOT criterion,
  overload goodput is `0.85 req/s` (`FCFS`), `1.53 req/s` (`Sarathi B=512`),
  and `13.69 req/s` (`SLO Admit B=512`).

## 3. Cost Implications (Goodput per GPU-Hour)

Fleet cost scales inversely with sustainable **goodput**, not raw completed
requests, because a request that violates TTFT or freezes mid-stream wastes
GPU-hours without delivering usable service. Writing GPU rental rate as `$C`
per GPU-hour:

- At **medium load** (`0%` shed for all policies), `SLO Admit + Chunked (B=512)`
  delivers `5.59 / 4.96 = 1.13×` the goodput of `Sarathi B=512` and
  `5.59 / 3.43 = 1.63×` the goodput of `FCFS Unchunked` (reducing effective
  cost per good request by `11.3%` vs. `Sarathi B=512` and `38.6%` vs. `FCFS`).
- At **overload**, `FCFS Unchunked`'s `0.11 req/s` reflects finite-window
  congestive collapse (an infinite steady-state queue would trend toward
  `0.00 req/s`). The operationally meaningful comparison is against `Sarathi
  B=512`: `slo_admit_chunked` moves from `1.814` to `0.203 GPU-hr / 10k good
  req` (**`8.9×` more goodput per GPU-hour**, or `0.11×` the GPUs needed to
  serve the same SLO-compliant volume—noting that `6.7%` of requests receive
  fast HTTP 429/503 shed responses rather than degraded multi-second waits).

These simulated ratios are directionally consistent with the cited systems
literature (hardware-measured on different models/GPUs/traces): Sarathi-Serve
reports up to `2.6×` higher serving capacity on Mistral-7B (1× A100), up to
`3.7×` on Yi-34B (2× A100), and up to `5.6×` with pipeline parallelism on
Falcon-180B vs. vLLM; DistServe reports up to `7.4×` more requests or `12.6×`
tighter SLO (>90% attainment) via P/D disaggregation; Llumnix reports up to
`1.5×` faster high-priority requests and up to `36%` cost savings at similar
tail latencies via dynamic live migration.

## 4. Limitations & Assumptions

- Analytical roofline step time ignores tensor-core tile quantization (e.g.,
  misaligned chunks), kernel dispatch jitter, and dynamic KV paging overhead.
- Single-GPU model only: no tensor/pipeline parallelism, P/D disaggregation,
  or multi-replica load balancing (e.g., Llumnix migration).
- `prefix_hash` and `session_id` are preserved on `SLORequest`, but prefix-cache
  reuse (`pd_scheduler.RadixPrefixCache`) is not coupled into this simulator.
- Early shedding assumes accurate latency estimation and prompt-length
  visibility at request arrival; real deployments require online calibration
  and a small safety margin (`0.95` here).

## 5. Cited Sources

- A. Agrawal, N. Kedia, A. Panwar, J. Mohan, N. Kwatra, B. S. Gulavani,
  A. Tumanov, and R. Ramjee, *"Taming Throughput-Latency Tradeoff in LLM
  Inference with Sarathi-Serve,"* OSDI 2024,
  [arXiv:2403.02310](https://arxiv.org/abs/2403.02310).
- G.-I. Yu, J. S. Jeong, G.-W. Kim, S. Kim, and B.-G. Chun, *"Orca: A
  Distributed Serving System for Transformer-Based Generative Models,"* OSDI
  2022, pp. 521–538.
- Y. Zhong, S. Liu, J. Chen, J. Hu, Y. Zhu, X. Liu, X. Jin, and H. Zhang,
  *"DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large
  Language Model Serving,"* OSDI 2024,
  [arXiv:2401.09670](https://arxiv.org/abs/2401.09670).
- B. Sun, Z. Huang, H. Zhao, W. Xiao, X. Zhang, Y. Li, and W. Lin, *"Llumnix:
  Dynamic Scheduling for Large Language Model Serving,"* OSDI 2024,
  [arXiv:2406.03243](https://arxiv.org/abs/2406.03243).
