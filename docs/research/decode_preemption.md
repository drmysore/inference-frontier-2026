# Paged-KV Decode-Pool Preemption, Host DDR5 Swap & Recompute Policies

> **Disclaimer:** Every latency, throughput, goodput, utilization, swap, and recompute figure from [`src/inference_frontier/decode_preemption.py`](../../src/inference_frontier/decode_preemption.py) is an **analytical simulation, not hardware measurement**. Simulations ran CPU-only (`OMP_NUM_THREADS=1`, `torch.set_num_threads(1)`) using approximate published hardware and interconnect specifications from [`src/inference_frontier/hw_sim.py`](../../src/inference_frontier/hw_sim.py) and [`src/inference_frontier/kv_transfer.py`](../../src/inference_frontier/kv_transfer.py).

## 1. Motivation and Policy Design

Previous modules in this repository isolated prefill-pool paging ([`paged_kv.py`](../../src/inference_frontier/paged_kv.py)), chunked hybrid scheduling without mid-decode eviction ([`slo_scheduler.py`](../../src/inference_frontier/slo_scheduler.py)), and disaggregated KV-transfer fabrics ([`kv_transfer.py`](../../src/inference_frontier/kv_transfer.py)). When heavy variable-length output bursts hit **100% pinned page exhaustion** inside a single decode worker's fixed paged-KV pool, a serving engine must choose how to recover pages without leaking memory, deadlocking, or starving long low-priority requests.

[`decode_preemption.py`](../../src/inference_frontier/decode_preemption.py) composes four existing modules directly:

- [`paged_kv.py`](../../src/inference_frontier/paged_kv.py): `KVPageLayout`, `KVPageMode`, and `PagedBlockTable` (block-aligned radix tree, refcounting, CoW tail pages, demand-driven eviction, and `verify_invariants()`).
- [`slo_scheduler.py`](../../src/inference_frontier/slo_scheduler.py): `SLORequest`, `GPUProfile`, `build_gpu_profile`, `estimate_iteration_ms` (Sarathi-style chunked hybrid iteration roofline), and default SLO thresholds.
- [`kv_transfer.py`](../../src/inference_frontier/kv_transfer.py): `TRANSPORT_PRESETS["pcie_gen5_x16"]` (`64.0 GB/s` raw, `0.82` utilization, `0.04` header framing -> `50.46 GB/s` effective unidirectional, `25 us` handshake, `8 us`/chunk, `64 MB` max chunk).
- [`traces.py`](../../src/inference_frontier/traces.py): `TraceRecord`, `generate_bursty_trace` (MMBP bursty arrivals + Zipf shared prefix IDs), `_gen_token_ids`, and `_stable_seed`.

### Compared Policies

1. **`reject_only`**: Admission-only control with no victim preemption. Under the default `prompt_plus_headroom` mode, new arrivals are rejected once free+reclaimable capacity falls below `prompt_blocks + headroom`; if co-running long outputs still push the pool to 100% exhaustion mid-decode, the blocked sequence aborts (`aborted_oom`) and releases its pages. (An optional `prompt_plus_full_output` mode reserves worst-case full output upfront to eliminate mid-decode OOM aborts.)
2. **`preempt_recompute`**: Drops victim pages back to `PagedBlockTable` and re-prefills `prompt_tokens + emitted_before_preemption` later in hybrid chunks, reusing any surviving radix prefix blocks.
3. **`preempt_swap_cpu`**: Snapshots all physical victim blocks D2H to a finite pinned host DDR5 swap pool over PCIe Gen5 x16 and restores uncached blocks H2D before resuming decode. If the host DDR5 swap pool is full, falls back to recompute (`host_full_fallback_count`).
4. **`adaptive_swap_or_recompute`**: Evaluates the analytical breakeven `t_swap_ms < t_recompute_ms` per victim using `estimate_swap_vs_recompute`:
   - `t_swap_ms = queue_delay_ms + t_d2h(swap_bytes) + t_h2d(h2d_bytes)`, where `swap_bytes = num_blocks * bytes_per_block` (full snapshot for durability even if other sequences referencing a shared prefix finish later) and `h2d_bytes` skips still-cached block-aligned prefix blocks, capped by `min(transport.effective_bw_gbs, host_ram_bw_gbs)`.
   - `t_recompute_ms` sums marginal batched chunked-prefill latency (`estimate_iteration_ms` delta alongside active decodes) over `seq_len - matched_prefix_tokens` uncached tokens.
   - Falls back to recompute whenever `host_swap_used + swap_bytes > host_swap_capacity`, PCIe queueing inflates `t_swap_ms`, or surviving radix prefix / short tail length makes marginal recompute cheaper.

### Structural Invariants (Zero Leaks, Zero Deadlocks, Zero Starvation)

- **Exact cached-idle exclusion:** `_available_blocks_excluding` subtracts any `ref_count == 0` radix prefix blocks that `allocate_sequence` is about to pin before counting evictable space, preventing double-counting during allocation and resumption.
- **Pending prefill reservation & full recompute gating:** Admitted prefills not yet allocated into `PagedBlockTable` reserve their estimated new blocks within the step so multiple waiters cannot over-subscribe the same free pages; `recompute_pending` waiters also require room for their full uncached history before re-entering `active_prefills`, preventing mid-recompute thrashing.
- **Pool & host conservation:** `allocated + free == capacity_blocks` is checked every step; `PagedBlockTable.verify_invariants()` runs on every preemption/swap-in and periodically; at completion, `pinned_blocks == 0`, `allocated_blocks == cached_idle_blocks`, and `host_swap_bytes == 0`.
- **Anti-starvation & anti-livelock:** Resuming preempted work (`swapped_out` / `recompute_pending`) is strictly gated ahead of admitting new arrivals. Effective priority escalates by `+1` every `starvation_age_ms` without progress (`2,000 ms` default), requests reaching `max_preemptions_per_req` (`8` default) receive a flat `+1000` shield boost, ties break on original `arrival_ms` (not re-admit time) so resumed victims retain seniority, and `_resume_eviction_priority` omits the shield boost so queued shielded waiters cannot ping-pong active runners.

## 2. Key Implementation Findings

1. **Demand eviction (`low_watermark=1.0`) vs. hysteresis (`0.85`):** An initial run using `low_watermark=0.85` swept 15% of unpinned cached radix blocks every time the pool touched 100%, triggering repeated radix-tree scans and discarding reusable prefix pages during recompute waves (`129` preemptions / `3,746.6 ms` recompute overhead on `2048 MB` `GQA-b16`; `132` / `4,023.0 ms` on `8,192`-token `GQA-b16`). Switching to demand-driven eviction (`low_watermark=1.0`, peeling one unpinned leaf only when a free page is actually needed) preserved cached prefix blocks across waves (`51` / `1,194.5 ms` and `108` / `2,760.6 ms` before resume gating). Note that with `low_watermark=1.0`, uncontested cached-idle blocks stay resident, so `Exh Steps` reports iterations where `allocated_blocks == capacity_blocks` (including cached-idle pages) or preemption occurred.
2. **Flat shield boost + `arrival_ms` seniority + full uncached recompute gating:** An initial prototype broke ties on `admitted_ms` (resetting seniority on resume) and allowed `shield_boost`-ed waiters to preempt active runners in Phase A1; on our 19-request starvation test (`cap=96`), a single request hit `17` preemptions (dropping to `9` with `arrival_ms` ties, and finally `4` for `preempt_recompute` / `2` for `preempt_swap_cpu` once `_resume_eviction_priority` and full uncached recompute reservation were added). On the `8,192`-token benchmark stress test, these fixes further cut `preempt_recompute` preemptions from `108 -> 61` (`GQA-b16`) and `108 -> 53` (`MLA-b16`), and cut recompute overhead from `2,760.6 -> 1,250.2 ms` (`GQA-b16`) and `2,779.3 -> 1,142.6 ms` (`MLA-b16`).

## 3. Analytical Benchmark Output

Command:

```bash
OMP_NUM_THREADS=1 PYTHONPATH=src .venv/bin/python -c "from inference_frontier.decode_preemption import run_benchmark; print(run_benchmark())"
```

Exact output (`real 0m36.765s`, `user 0m36.170s`, CPU-only, 1 thread):

### Decode-Pool Preemption, Swap & Recompute Simulation (analytical simulation, not hardware measurement)

Model: `llama3_70b` (`fp8`, `gb200_nvl72_gpu`, GQA-8 `163,840 B/tok` vs. counterfactual MLA-8.0x `20,480 B/tok` ablation). Swap transport: `pcie_gen5_x16` (`50.46 GB/s` eff unidirectional, `25 us` handshake, `8 us`/chunk, `64 MB` max chunk). Workload: 64 MMBP bursty requests (`28 rps` mean, `5x` burst, `40%` long-output `384-896` tok). Invariants across all runs: `conservation_ok & zero_starvation_ok = True`.

#### 1. Analytical Swap vs. Recompute Breakeven (`B_dec=8`, `ctx=1024`, marginal batched recompute)

| Layout | Seq Len | Matched Pfx | Swap (MB) | Swap Out/In (ms) | Recompute (ms) | Winner |
|---|---:|---:|---:|---:|---:|---|
| `GQA-b16` | 128 | 0 | 21.0 | 0.90 | 0.00 | `recompute` |
| `GQA-b16` | 256 | 0 | 41.9 | 1.73 | 2.61 | `swap` |
| `GQA-b16` | 512 | 0 | 83.9 | 3.41 | 16.09 | `swap` |
| `GQA-b16` | 1024 | 0 | 167.8 | 6.75 | 42.85 | `swap` |
| `GQA-b16` | 2048 | 0 | 335.5 | 13.45 | 86.69 | `swap` |
| `GQA-b16` | 4096 | 0 | 671.1 | 26.82 | 177.40 | `swap` |
| `GQA-b16` (pfx 75%) | 128 | 96 | 21.0 | 0.59 | 0.00 | `recompute` |
| `GQA-b16` (pfx 75%) | 256 | 192 | 41.9 | 1.10 | 0.01 | `recompute` |
| `GQA-b16` (pfx 75%) | 512 | 384 | 83.9 | 2.15 | 0.01 | `recompute` |
| `GQA-b16` (pfx 75%) | 1024 | 768 | 167.8 | 4.24 | 2.80 | `recompute` |
| `GQA-b16` (pfx 75%) | 2048 | 1536 | 335.5 | 8.43 | 16.85 | `swap` |
| `GQA-b16` (pfx 75%) | 4096 | 3072 | 671.1 | 16.79 | 45.95 | `swap` |
| `MLA-b16` | 128 | 0 | 2.6 | 0.17 | 0.00 | `recompute` |
| `MLA-b16` | 256 | 0 | 5.2 | 0.27 | 2.79 | `swap` |
| `MLA-b16` | 512 | 0 | 10.5 | 0.48 | 16.27 | `swap` |
| `MLA-b16` | 1024 | 0 | 21.0 | 0.90 | 43.01 | `swap` |
| `MLA-b16` | 2048 | 0 | 41.9 | 1.73 | 87.01 | `swap` |
| `MLA-b16` | 4096 | 0 | 83.9 | 3.41 | 178.04 | `swap` |

#### 2. Fixed HBM Pool Budget (`2048 MB`, `block_size=16`: `GQA` holds `781` blks / `12,496` tok; `MLA` holds `6,250` blks / `100,000` tok)

| Layout | Policy | Comp/Rej/OOM | Goodput % (req/s) | TTFT p50/p99 (ms) | TPOT p50/p99 (ms) | Preempt (Sw/Rc/HF) | Swap OH (ms) | Recomp OH (ms) | Peak Util | Exh Steps |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `GQA-b16` | `reject_only` | 31/28/5 | 35.9% (2.13) | 58.5/247.6 | 11.8/36.9 | 0 (0/0/0) | 0.0 | 0.0 | 100.0% | 825 |
| `GQA-b16` | `preempt_recompute` | 64/0/0 | 32.8% (0.88) | 322.3/12888.4 | 11.8/54.4 | 43 (0/43/0) | 0.0 | 996.0 | 100.0% | 1784 |
| `GQA-b16` | `preempt_swap_cpu` | 64/0/0 | 43.8% (1.27) | 333.5/10863.0 | 11.8/45.4 | 39 (39/0/0) | 167.1 | 0.0 | 100.0% | 1722 |
| `GQA-b16` | `adaptive_swap_or_recompute` | 64/0/0 | 43.8% (1.27) | 333.5/10863.0 | 11.8/45.4 | 39 (39/0/0) | 167.1 | 0.0 | 100.0% | 1722 |
| `MLA-b16` | `reject_only` | 64/0/0 | 48.4% (2.68) | 100.0/474.0 | 11.6/54.5 | 0 (0/0/0) | 0.0 | 0.0 | 48.4% | 0 |
| `MLA-b16` | `preempt_recompute` | 64/0/0 | 48.4% (2.68) | 100.0/474.0 | 11.6/54.5 | 0 (0/0/0) | 0.0 | 0.0 | 48.4% | 0 |
| `MLA-b16` | `preempt_swap_cpu` | 64/0/0 | 48.4% (2.68) | 100.0/474.0 | 11.6/54.5 | 0 (0/0/0) | 0.0 | 0.0 | 48.4% | 0 |
| `MLA-b16` | `adaptive_swap_or_recompute` | 64/0/0 | 48.4% (2.68) | 100.0/474.0 | 11.6/54.5 | 0 (0/0/0) | 0.0 | 0.0 | 48.4% | 0 |

#### 3. Equal-Capacity Exhaustion Stress (`8,192` token pool: `512` blks x `16` tok; 100% exhaustion on both `GQA` and `MLA`)

| Layout | Policy | Comp/Rej/OOM | Goodput % (req/s) | TTFT p50/p99 (ms) | TPOT p50/p99 (ms) | Preempt (Sw/Rc/HF) | Swap OH (ms) | Recomp OH (ms) | Peak Util | Exh Steps |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `GQA-b16` | `reject_only` | 28/34/2 | 35.9% (2.10) | 66.1/248.6 | 11.7/25.8 | 0 (0/0/0) | 0.0 | 0.0 | 100.0% | 871 |
| `GQA-b16` | `preempt_recompute` | 64/0/0 | 31.2% (0.60) | 1052.4/22879.6 | 11.7/54.2 | 61 (0/61/0) | 0.0 | 1250.2 | 100.0% | 2612 |
| `GQA-b16` | `preempt_swap_cpu` | 64/0/0 | 32.8% (0.65) | 1213.6/21869.6 | 11.7/37.5 | 54 (54/0/0) | 208.4 | 0.0 | 100.0% | 2647 |
| `GQA-b16` | `adaptive_swap_or_recompute` | 64/0/0 | 32.8% (0.65) | 1213.6/21869.6 | 11.7/37.5 | 54 (54/0/0) | 208.4 | 0.0 | 100.0% | 2647 |
| `MLA-b16` | `reject_only` | 30/33/1 | 39.1% (2.42) | 66.1/247.9 | 11.6/22.3 | 0 (0/0/0) | 0.0 | 0.0 | 100.0% | 831 |
| `MLA-b16` | `preempt_recompute` | 64/0/0 | 31.2% (0.61) | 1034.2/23086.0 | 11.6/54.3 | 53 (0/53/0) | 0.0 | 1142.6 | 100.0% | 2623 |
| `MLA-b16` | `preempt_swap_cpu` | 64/0/0 | 34.4% (0.69) | 1169.9/21385.7 | 11.6/37.4 | 54 (54/0/0) | 29.3 | 0.0 | 100.0% | 2647 |
| `MLA-b16` | `adaptive_swap_or_recompute` | 64/0/0 | 34.4% (0.69) | 1169.9/21385.7 | 11.6/37.4 | 54 (54/0/0) | 29.3 | 0.0 | 100.0% | 2647 |

#### 4. Block Size & Prefix-Aware Adaptive Policy (`8,192` tok pool, `shared_prefix_tokens=256`, `4 GB` DDR5 swap cap)

| Layout | Policy | Comp/Rej/OOM | Goodput % (req/s) | TTFT p50/p99 (ms) | TPOT p50/p99 (ms) | Preempt (Sw/Rc/HF) | Swap OH (ms) | Recomp OH (ms) | Peak Util | Exh Steps |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `GQA-b16` | `adaptive_swap_or_recompute` | 64/0/0 | 53.1% (1.13) | 143.2/20003.2 | 11.7/24.1 | 48 (47/1/0) | 200.7 | 6.7 | 100.0% | 2412 |
| `GQA-b64` | `adaptive_swap_or_recompute` | 64/0/0 | 46.9% (0.96) | 517.2/20118.8 | 11.7/25.3 | 40 (39/1/0) | 187.0 | 2.7 | 100.0% | 2378 |
| `MLA-b16` | `adaptive_swap_or_recompute` | 64/0/0 | 54.7% (1.18) | 157.6/20055.3 | 11.6/23.4 | 47 (47/0/0) | 28.3 | 0.0 | 100.0% | 2423 |
| `MLA-b64` | `adaptive_swap_or_recompute` | 64/0/0 | 46.9% (0.99) | 492.3/20627.9 | 11.6/25.7 | 44 (44/0/0) | 28.6 | 0.0 | 100.0% | 2421 |

## 4. Analytical Findings & Systems Implications

- **When swap wins vs. when recompute wins:** On `llama3_70b` (`fp8`) + `gb200_nvl72_gpu`, `pcie_gen5_x16` (`50.46 GB/s` effective) moves `GQA-8` KV at `~6.5 us/tok` round-trip (`0.8 us/tok` for `MLA-8.0x`), whereas compute-bound prefill recomputation costs `~43 us/tok`. Marginal batched recompute wins when `seq_len <= ~128` tokens (`0.00 ms` vs. `0.90 ms` GQA / `0.17 ms` MLA), when a large shared prefix remains pinned in the radix tree (at 75% cached prefix, `GQA-b16` favors recompute up through `seq_len=1024`: `2.80 ms` vs. `4.24 ms`), or when PCIe queues / host DDR5 saturate.
- **Swap cuts overhead and TPOT p99 under 100% exhaustion:** On the `8,192`-token pool, `preempt_swap_cpu` lowers exposed overhead by `6.0x` on `GQA-b16` (`208.4` vs. `1,250.2 ms`) and `39.0x` on `MLA-b16` (`29.3` vs. `1,142.6 ms`), cuts `TPOT p99` from `54.2–54.3 ms` down to `37.4–37.5 ms` (well under the `45 ms` SLO), and improves `goodput_pct` from `31.2% -> 32.8%` (`GQA-b16`) and `31.2% -> 34.4%` (`MLA-b16`). On the `2048 MB` `GQA-b16` pool, `preempt_swap_cpu` reaches `43.8%` goodput (`1.27 req/s`) vs. `32.8%` (`0.88 req/s`) for `preempt_recompute` and `35.9%` for `reject_only`.
- **MLA transforms both capacity and swap cost:** In a fixed `2048 MB` HBM pool, `GQA-b16` holds `781` blocks (`12,496` tokens) and hits `100.0%` exhaustion (`reject_only` rejects `28` + OOM-aborts `5` requests). Counterfactual `MLA-8.0x` fits `6,250` blocks (`100,000` tokens), peaking at `48.4%` with `0` preemptions across all policies (`48.4%` goodput / `2.68 req/s`). Notably, `MLA-b16`'s `TPOT p99` hits `54.5 ms` with zero preemptions because admitting all 64 bursty arrivals simultaneously lets `token_budget=1024` fill with large prefill chunks (`~54 ms` compute step on GB200 FP8) — showing why KV capacity gains should be paired with smaller chunk budgets (e.g., `token_budget=512`) or SLO admission control. Under equal `8,192`-token exhaustion, `MLA-b16` cuts PCIe swap overhead by `7.1x` (`208.4 -> 29.3 ms`; slightly under `8.0x` due to fixed `25 us` handshake and `8 us`/chunk overhead).
- **Block-size fragmentation penalty under exhaustion:** In Table 4 (`shared_prefix_tokens=256`, `8,192`-token pool), increasing `block_size` from `16` to `64` wastes up to `63` tail slots per active sequence, dropping goodput from `53.1% -> 46.9%` on `GQA` and `54.7% -> 46.9%` on `MLA`, and lifting `GQA` median TTFT from `143.2 -> 517.2 ms`. `MLA-b16` selects `0` recomputes (`47/0`) even with a 256-token shared prefix because its `8x` smaller swap payload keeps `t_swap_ms` cheaper than recomputing the unshared suffix, whereas `GQA-b16` switches to recompute (`47/1`) when the uncached tail is small enough.
- **`reject_only` vs. preemption goodput trade-off:** `reject_only` reports higher `goodput_req_s` (`2.13` vs. `1.27` in Table 2) solely because shedding `33/64` requests shortens makespan while serving survivors quickly; counting all `64` offered requests, `preempt_swap_cpu` completes `64/64` (`100%`) and raises `goodput_pct` from `35.9% -> 43.8%`.

## 5. Limitations

- Metadata-only discrete-event simulation: no physical HBM tensors, CUDA copy engines, PCIe Gen5 tail jitter, or NUMA contention are measured.
- Swap DMA is modeled as conservatively exposed (`swap_overlap_frac=0.0`); engines that overlap background D2H prefetch ahead of 100% exhaustion can hide part of swap-out latency.
- Single decode worker with `llama3_70b` (`fp8`); `MLA-8.0x` rows are a counterfactual latent-compression ablation using the `8.0x` ratio from `mla_kv.py` / `paged_kv.py`.
- Victim swap-in allocates all restored blocks before advancing the H2D clock (`pcie_h2d_free_at`) without modeling per-layer partial restoration.

## 6. Verification and References

Tests: `OMP_NUM_THREADS=1 .venv/bin/pytest tests/test_decode_preemption.py -q` (`18 passed in 41.68s`).

1. Kwon, W., Li, Z., Zhuang, S., et al. *Efficient Memory Management for Large Language Model Serving with PagedAttention* (vLLM, SOSP 2023). [arXiv:2309.06180](https://arxiv.org/abs/2309.06180)
2. Agrawal, A., Kedia, N., Panwar, A., et al. *Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve* (OSDI 2024). [arXiv:2403.02310](https://arxiv.org/abs/2403.02310)
3. Zhong, Y., Liu, S., Chen, J., et al. *DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving* (OSDI 2024). [arXiv:2401.09670](https://arxiv.org/abs/2401.09670)
4. Zheng, L., Yin, L., Xie, Z., et al. *SGLang: Efficient Execution of Structured Language Model Programs* (RadixAttention, NeurIPS 2024). [arXiv:2312.07104](https://arxiv.org/abs/2312.07104)
5. DeepSeek-AI. *DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model* (MLA, 2024). [arXiv:2405.04434](https://arxiv.org/abs/2405.04434)
