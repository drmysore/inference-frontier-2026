# Paged KV Block Table: Unifying Radix Prefix Caching, MLA Pages, and High-Watermark Eviction

> **Disclaimer:** Every latency, throughput, utilization, fragmentation, and KV-transfer figure from [`src/inference_frontier/paged_kv.py`](../../src/inference_frontier/paged_kv.py) is an **analytical simulation, not hardware measurement**. Simulations ran CPU-only (`OMP_NUM_THREADS=1`, `torch.set_num_threads(1)`) using approximate published interconnect bandwidths from [`src/inference_frontier/hw_sim.py`](../../src/inference_frontier/hw_sim.py).

## 1. Motivation and Technique

Earlier modules in this repo isolated three interacting KV-cache mechanisms:

1. **Prefix caching and P/D routing** ([`pd_scheduler.py`](../../src/inference_frontier/pd_scheduler.py)): token-level `RadixPrefixCache` with ideal per-token transfer sizing and no physical page table or internal fragmentation.
2. **Low-rank latent KV compression** ([`mla_kv.py`](../../src/inference_frontier/mla_kv.py)): `MLAAttention.kv_cache_bytes` computes `(c_kv, k_r)` byte footprints (`8.0x` reduction for the default `kv_lora_rank=32, qk_rope_head_dim=8` config in `RESULTS.md`).
3. **Attention-importance eviction** ([`kv_eviction.py`](../../src/inference_frontier/kv_eviction.py)): `evict_kv_cache` implements `fifo`, `sink_recent`, and `sink_h2o` selection over flat token sequences.

[`PagedBlockTable`](../../src/inference_frontier/paged_kv.py) couples all three behind a single fixed-size physical page pool:

- **Shared page geometry (`KVPageLayout`):** Fixed `block_size` pages (e.g., 16 or 64 tokens/page) parameterized by `MLAAttention.kv_cache_bytes` or `hw_sim.MODEL_PRESETS` (`KV_BYTES_PER_ELEM`). Both standard GQA pages and compressed MLA latent pages share the same block allocator and radix index.
- **Block-aligned Radix prefix tree + refcounting:** Full blocks (`num_tokens == block_size`) are indexed in a tree keyed by exact `tuple[int, ...]` token chunks along the causal prefix path, eliminating hash collisions and keeping every cached node mapped 1:1 to a physical `block_id`. Matching prefixes increments `ref_count` zero-copy.
- **Copy-on-Write (CoW) and prefix deduplication:** Partial tail blocks remain private until `fork_sequence` shares them via refcount; the next `append_tokens` call clones the shared tail page (`cow_copies`). Whenever an appended tail reaches `block_size`, it checks the radix parent and deduplicates against any identical cached block (`dedup_hits`).
- **Hysteresis high-watermark eviction hook:** When `allocated_blocks >= ceil(capacity_blocks * high_watermark)`, `_evict_to_target` invokes `kv_eviction.evict_kv_cache` over unpinned (`ref_count == 0`) radix leaves down to `int(capacity_blocks * low_watermark)`. Policies map cleanly:
  - `lru` -> `evict_kv_cache(..., policy="fifo")` ordered oldest-to-newest access tick.
  - `sink_recent` -> `policy="sink_recent"` with leading `seq_position == 0` sink leaves protected up to `num_sink_blocks`.
  - `sink_h2o` -> `policy="sink_h2o"` protecting leading sinks, `recent_window_blocks` newest leaves, and top cumulative `attention_weight` heavy-hitter leaves.
  - If soft eviction leaves only protected sinks and the free list is empty, a hard fallback evicts one sink leaf before raising `MemoryError` (only when live pinned sequences exhaust 100% of `capacity_blocks`).
- **Allocated-block P/D transfer timing:** In `simulate_paged_disagg_serving`, prefill workers hold per-worker pin-release min-heaps with admission backpressure at `p_start`, and inter-worker KV transfer latency is computed directly from allocated physical pages:
  `base_xfer_latency_ms + (allocated_bytes / 1e9) / interconnect_bw_gbs * 1000.0`.

## 2. Key Implementation Finding: Tree-Aware Leaf Peeling

An early prototype passed `keep_budget = max(0, len(leaves) - num_to_evict)` directly to `evict_kv_cache`. Whenever the hysteresis target `needed` exceeded the current number of exposed tree leaves (common with deep multi-block sessions under `block_size=64`), `keep_budget` collapsed to `0`, wiping out hot heavy-hitter leaves alongside cold leaves in a single pass before newly exposed cold parents could compete.

Peeling **one victim per `evict_kv_cache` call** (`step_evict = min(num_to_evict, 1)`) ensures that removing a cold tail immediately exposes its cold parent on the next iteration, allowing high-weight shared prefix leaves to survive cold bursts. Likewise, when traffic interleaves hot and cold requests uniformly (with only 2 cold arrivals between hot hits and `num_sink_blocks=3`), `lru` can tie or outperform sink-pinning policies because one-shot cold roots occupy sink-protection slots; `sink_h2o` shines specifically when cold bursts outpace the pool watermark and push hot prompts past LRU recency.

## 3. Analytical Benchmark Output

Command:

```bash
OMP_NUM_THREADS=1 PYTHONPATH=src .venv/bin/python -c "from inference_frontier.paged_kv import run_benchmark; print(run_benchmark())"
```

Exact output:

### Paged Block-Table Disaggregated P/D Simulation (analytical simulation, not hardware measurement)

Model preset: `deepseek_v4_1_flash_763b_a16b` (`bf16`, GQA-8 `249,856 B/tok` vs. MLA-8.0x `31,232 B/tok`). Interconnect: `gb200_nvl72_gpu` (`900 GB/s` uni NVLink + `0.15 ms` base latency). Workload: 64 multi-turn agent requests, 8 sessions, 16 rps, `base=1510`, `turn_growth=173` (non-multiple of 16/64).

| Layout | Block | Pool (MB/P) | Cap (blks) | HWM/LWM | Block Util (Peak/Mean) | Frag Waste % | Evictions | Prefix Hit % | Alloc KV (MB) | KV Xfer Mean (ms) | TTFT p50 (ms) |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `GQA` | 16 | 1999 | 500 | 0.85/0.65 | 84.8% / 70.3% | 0.31% | 3439 | 55.1% | 589.2 | 0.812 | 40.42 |
| `GQA` | 64 | 1999 | 125 | 0.85/0.65 | 85.6% / 72.0% | 1.19% | 806 | 56.8% | 594.4 | 0.818 | 18.16 |
| `MLA` | 16 | 2000 | 4002 | 0.85/0.65 | 19.1% / 13.2% | 0.31% | 0 | 84.4% | 73.6 | 0.233 | 5.89 |
| `MLA` | 64 | 1999 | 1000 | 0.85/0.65 | 19.0% / 13.2% | 1.19% | 0 | 83.7% | 74.3 | 0.234 | 6.57 |
| `MLA` | 16 | 250 | 500 | 0.80/0.55 | 79.2% / 64.6% | 0.31% | 3750 | 51.9% | 73.6 | 0.377 | 52.20 |
| `MLA` | 64 | 250 | 125 | 0.80/0.55 | 79.2% / 65.0% | 1.19% | 960 | 50.5% | 74.3 | 0.370 | 40.37 |

#### High-Watermark Eviction Policy Comparison (`MLA`, `block_size=64`, `cap=36 blks/worker`, `HWM/LWM=0.80/0.55`, hot prompts + 10-req cold bursts)

| Eviction Policy | Block Util (Peak/Mean) | Frag Waste % | Evictions (Sink) | Hook Calls | Prefix Hit % | KV Xfer Mean (ms) | TTFT p50 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `lru` | 80.6% / 66.5% | 5.83% | 320 (88) | 32 | 17.7% | 0.160 | 7.16 |
| `sink_recent` | 80.6% / 66.4% | 5.83% | 310 (80) | 31 | 19.2% | 0.160 | 7.16 |
| `sink_h2o` | 80.6% / 65.9% | 5.83% | 250 (74) | 25 | 32.5% | 0.160 | 6.16 |

## 4. Cost and Systems Implications

- **Same HBM budget buys 8.0x logical KV capacity with MLA:** At `~2000 MB` per prefill worker, `GQA-8` holds only 125–500 pages, saturating the `0.85` high watermark (`806–3439` evictions, `55.1%–56.8%` prefix hit rate). `MLA-8.0x` fits the entire 8-session working set at `19.1%` peak utilization with `0` evictions, lifting prefix hit rate to `83.7%–84.4%` and cutting simulated `TTFT p50` by `2.8x–6.9x` (`18.16–40.42 ms` -> `5.89–6.57 ms`). Equivalently, `MLA` achieves similar eviction pressure in **8x less HBM** (`250 MB/P` vs. `1999 MB/P`).
- **Disaggregated P/D interconnect savings scale with compressed page bytes:** Mean allocated transfer drops from `589.2–594.4 MB` (`GQA`) to `73.6–74.3 MB` (`MLA`), cutting total mean transfer latency on `900 GB/s` NVLink from `0.812–0.818 ms` to `0.233–0.234 ms` (and wire-only time by `8.0x`, since `0.15 ms` base latency dominates once transfers shrink to ~74 MB). On slower cross-node links (e.g., 50 GB/s RDMA), this `~515 MB/req` reduction would dominate TTFT and NIC saturation cost.
- **Block-size trade-off (`16` vs. `64`):** On non-aligned multi-turn prompts (`base=1510, turn_growth=173`), raising `block_size` from `16` to `64` increases internal fragmentation waste from `0.31%` to `1.19%` (`+5.2 MB/req` transferred on `GQA`, `+0.7 MB/req` on `MLA`) and trims full-block prefix hit rate by `0.7` pts at zero eviction (`84.4%` -> `83.7%`). On shorter `192–352` token prompts in the burst test, waste rises to `5.83%` at `block_size=64`. Production engines trade this waste off against `4x` smaller block tables and better GPU kernel coalescing/occupancy at `block_size=64`.
- **Eviction policy matters most during cold bursts:** On 8 cycles of hot shared prompts interrupted by 10-request cold bursts, `sink_h2o` retains hot prefix branches to lift hit rate from `17.7%` (`lru`) and `19.2%` (`sink_recent`) to `32.5%`, cuts evictions by `21.9%` (`320` -> `250`), reduces eviction hook invocations (`32` -> `25`), and trims `TTFT p50` by `1.00 ms` (`7.16` -> `6.16 ms`).

## 5. Limitations

- Metadata-only simulation: no real HBM tensors, CUDA/Triton paging kernels, DMA scheduling overhead, or PCIe/NVLink tail jitter are measured.
- `attention_weight` uses a cumulative scalar proxy per block rather than layer/head-specific softmax attention scores from live forward passes.
- Only prefill-pool KV pages are modeled in `PagedBlockTable`; decode-pool block allocation and dynamic preemption are omitted.

## 6. Verification and References

Tests: `OMP_NUM_THREADS=1 .venv/bin/pytest tests/test_paged_kv.py -v` (`9 passed in 5.46s`).

1. Kwon, W., Li, Z., Zhuang, S., et al. *Efficient Memory Management for Large Language Model Serving with PagedAttention* (vLLM, SOSP 2023). [arXiv:2309.06180](https://arxiv.org/abs/2309.06180)
2. Zheng, L., Yin, L., Xie, Z., et al. *SGLang: Efficient Execution of Structured Language Model Programs* (RadixAttention, NeurIPS 2024). [arXiv:2312.07104](https://arxiv.org/abs/2312.07104)
3. DeepSeek-AI. *DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model* (MLA reduces KV cache by 93.3% and boosts max generation throughput to 5.76x vs. DeepSeek 67B). [arXiv:2405.04434](https://arxiv.org/abs/2405.04434)
4. DeepSeek-AI. *FlashMLA: Efficient Multi-head Latent Attention Kernels*. [github.com/deepseek-ai/FlashMLA](https://github.com/deepseek-ai/FlashMLA)
5. Zhang, Z., Sheng, Y., Zhou, T., et al. *H2O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models* (NeurIPS 2023). [arXiv:2306.14048](https://arxiv.org/abs/2306.14048)
6. Xiao, G., Tian, Y., Chen, B., Han, S., & Lewis, M. *Efficient Streaming Language Models with Attention Sinks* (StreamingLLM, ICLR 2024; up to 22.2x speedup over sliding-window recomputation). [arXiv:2309.17453](https://arxiv.org/abs/2309.17453)
