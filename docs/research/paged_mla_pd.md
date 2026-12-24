# Stacked MLA + FP8 + Paged Radix P/D Transfer Optimizer

> **Disclaimer:** Every throughput, latency, transfer, fragmentation, doorbell, concurrency, and `$/1M`-token cost figure produced by [`src/inference_frontier/paged_mla_pd.py`](../../src/inference_frontier/paged_mla_pd.py) is an **analytical simulation, not hardware measurement**. Simulations ran CPU-only (`OMP_NUM_THREADS=1`, `torch.set_num_threads(1)`) on `x86_64`, `Python 3.12.16`, `PyTorch 2.16.0+cpu`, composing Wave-1 modules with approximate published hardware/interconnect specs. Only Section 5 reports CPU-measured tensor error metrics on synthetic sequences.

## 1. Motivation and Module Composition

Wave-1 shipped physical paged radix allocation ([`paged_kv.py`](../../src/inference_frontier/paged_kv.py)), analytical layer-wise P/D transfer pipelining ([`kv_transfer.py`](../../src/inference_frontier/kv_transfer.py)), FP8 KV quantization ([`kv_lowbit.py`](../../src/inference_frontier/kv_lowbit.py), [`fp8_kv.py`](../../src/inference_frontier/fp8_kv.py)), latent attention ([`mla_kv.py`](../../src/inference_frontier/mla_kv.py)), and token cost modeling ([`cost_model.py`](../../src/inference_frontier/cost_model.py)) independently. None jointly selected **(page size `P`, storage/wire KV format, pipelining mode)** under shared HBM, RDMA doorbell, and attention-quality constraints.

`paged_mla_pd.py` composes those modules directly without duplicating their core logic:

- **Exact page & scale byte accounting (`build_stacked_page_layout`):** Reuses `KVPageLayout.from_model_preset` and `KV_FORMAT_PRESETS[...].scale_overhead_frac` (`2 / 128 = 1.5625%` block-128 FP16 scale metadata) across five formats: `gqa_fp16`, `gqa_fp8`, `mla_fp16`, `mla_fp8`, and `mla_fp8_kr16`. For `mla_fp8_kr16`, the decoupled RoPE key fraction follows `fp8_kv.DEFAULT_KV_GEOMETRY` (`d_r / (d_c + d_r) = 64 / 576 = 1/9`), keeping `k_r` in FP16 and `c_kv` in FP8 + block-128 scale.
- **Physical paging + prefix alignment tracking (`simulate_stacked_paged_pd`):** Drives `PagedBlockTable` alongside a same-token-capacity `RadixPrefixCache` per prefill worker to measure both page-aligned and token-exact prefix hit rates, internal fragmentation, eviction pressure, `32-bit` page-table entry metadata (`4 B/page`), and strict post-drain conservation (`verify_invariants()`, `leaked_blocks_post_drain == 0`). Single requests exceeding `cap_blocks` raise `MemoryError` explicitly.
- **Page-aware RDMA doorbell + layer-pipelined P/D transfer:** Reuses `kv_transfer.TRANSPORT_PRESETS`, `_scale_hw_for_prefill_gpus`, and `_run_layer_pipeline`. Each transfer stage charges `max(ceil(layer_payload_mb / max_chunk_mb), ceil(xfer_pages / coalesce_pages_per_doorbell))` descriptors across `ceil(n_layers / layer_coalesce_factor)` stages, with optional `wire_compression_ratio >= 1.0` and `quantize_on_wire` HBM cast/dequant overhead (skipping the FP16 `k_r` slice when `kr_fp16=True`).
- **Quality-gated joint optimizer (`optimize_paged_mla_pd`):** Evaluates:
  $$J(P, \text{fmt}, \text{pipe}) = w_1 \cdot \text{TTFT}_{p99} + w_2 \cdot \frac{\text{Bytes}_{\text{page}}(P, \text{fmt}) + \text{Bytes}_{\text{pt}}(P)}{\text{HBM\_cap}} \cdot c_{\text{gpu}} \quad \text{s.t.} \quad \text{cos\_sim} \ge \theta_q$$
  using `cost_model.estimate_token_cost` and `HARDWARE_COST_META` (`8x GB200` proxy node cost), recording tight-pool OOM candidates transparently in `skipped_oom`.
- **CPU tensor fidelity & `k_r` protection (`evaluate_mla_fp8_fidelity`):** Reuses `MLAAttention`, `kv_lowbit.quantize_fp8_kv` / `dequantize_fp8_kv` (4D wrapper over `(B, 1, T, D)`), and `fp8_kv.evaluate_attention_quant_error` (plus `_build_synthetic_kv`, `_decode_mla_absorbed`, `_error_metrics`), isolating RoPE positional logit error (`q_rope @ k_r^T * scale`).

## 2. Exact Byte Accounting vs. `GQA-FP16`

For `deepseek_v4_1_flash_763b_a16b` (`L=61`, `n_kv_heads=8`, `head_dim=128`, `default_mla_ratio=8.0`):

- **`GQA-FP16`:** `249,856 B/tok` (`1.00x`).
- **`GQA-FP8` (block-128 scale):** `124,928 + 1,952 = 126,880 B/tok` (`1.97x`).
- **`MLA-FP16`:** `31,232 B/tok` (`8.00x`).
- **`MLA-FP8` (block-128 scale):** `15,616 + 244 = 15,860 B/tok` (**`15.75x`** exact `249,856 / 15,860 = 15.7538x`, counting scale metadata).
- **`MLA-FP8 (k_r FP16)` (`d_r/(d_c+d_r) = 1/9`):** `13,880.9 + 216.9 + 3,470.2 = 17,568 B/tok` (**`14.22x`** exact `249,856 / 17,568 = 14.2222x`).

On the default `MLAAttention` CPU module (`d_model=128, H=8, d_c=32, d_nope=16, d_rope=8, d_v=16`, `MHA-8-FP16 = 640 B/tok/L`) with `per_token=True` FP32 scales: `mla_fp8` uses `48.00 B/tok/L` (`13.33x` vs. `MHA-8-FP16`) and `mla_fp8_kr16` uses `52.00 B/tok/L` (`12.31x` vs. `MHA-8-FP16`). Per-token FP32 scale metadata explains the exact gap relative to naive `16.0x` headline arithmetic.

## 3. Verbatim Analytical Benchmark Output

Command:

```bash
OMP_NUM_THREADS=1 PYTHONPATH=src .venv/bin/python -c "from inference_frontier.paged_mla_pd import run_benchmark; print(run_benchmark())"
```

Exact output:

### Stacked MLA + FP8 + Paged Radix P/D Optimizer (Analytical Simulation, Not Hardware Measurement)

> Environment: `x86_64`, `Python 3.12.16`, `PyTorch 2.16.0+cpu`, CPU-only (`torch.set_num_threads(1)`), runtime `31.27s`.
> **Disclaimer:** All throughput, latency, transfer, fragmentation, doorbell, and `$/1M` cost figures are **analytical simulation, not hardware measurement**, reusing `paged_kv`, `kv_transfer`, `cost_model`, `hw_sim`, `pd_scheduler`, and `traces`. Only Section 5 reports CPU-measured tensor error metrics on synthetic sequences.

### 1. Stacked KV Format Footprint & 32K Analytical Wire Time (`deepseek_v4_1_flash_763b_a16b`, `61L`)

| Format | B/tok (Total) | Scale B/tok | `k_r` FP16 B/tok | Reduction vs `GQA-FP16` | 32K KV (MB) | `ib_400g` Wire* (ms) | `rocev2_100g` Wire* (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `GQA-FP16` | 249,856 | 0.0 | 0.0 | 1.00x | 8,187.3 | 187.46 | 809.22 |
| `GQA-FP8` | 126,880 | 1952.0 | 0.0 | 1.97x | 4,157.6 | 95.22 | 410.99 |
| `MLA-FP16` | 31,232 | 0.0 | 0.0 | 8.00x | 1,023.4 | 23.48 | 101.26 |
| `MLA-FP8` | 15,860 | 244.0 | 0.0 | 15.75x | 519.7 | 11.96 | 51.48 |
| `MLA-FP8 (k_r FP16)` | 17,568 | 216.9 | 3470.2 | 14.22x | 575.7 | 13.24 | 57.01 |

*\*Wire time uses effective link BW (`43.69 GB/s` IB-400G, `10.12 GB/s` RoCEv2-100G) + handshake; excludes per-page doorbells (modeled in Sections 2-4).*

### 2. Fabric x Format x Pipelining Sweep (Mixed 128-req Workload, `P=64`, `1500 MB/P`, `8x GB200` proxy, `coal=1`)

| Fabric | Format | B/tok | Doorbells/req | Page Hit % | Evictions | Block Exp (ms) | Pipe Exp (ms) | Hidden % | TTFT p50 (Blk / Pipe ms) | Pipe Gain | Est $/1M* |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| `nvlink` | `GQA-FP16` | 249,856 | 966 | 31.9% | 1789 | 4.40 | 0.37 | 98.3% | 20.19 / 17.58 | 1.15x | $0.1360 |
| `nvlink` | `GQA-FP8` | 126,880 | 722 | 49.6% | 1140 | 3.19 | 0.28 | 98.3% | 19.07 / 17.56 | 1.09x | $0.0959 |
| `nvlink` | `MLA-FP16` | 31,232 | 487 | 66.7% | 0 | 2.15 | 0.23 | 98.3% | 18.53 / 17.55 | 1.06x | $0.0641 |
| `nvlink` | `MLA-FP8` | 15,860 | 487 | 66.7% | 0 | 2.14 | 0.23 | 98.3% | 18.52 / 17.55 | 1.06x | $0.0602 |
| `nvlink` | `MLA-FP8 (k_r FP16)` | 17,568 | 487 | 66.7% | 0 | 2.14 | 0.23 | 98.3% | 18.52 / 17.55 | 1.06x | $0.0606 |
| `ib_400g` | `GQA-FP16` | 249,856 | 966 | 31.9% | 1752 | 21.37 | 10.81 | 58.4% | 30.22 / 17.75 | 1.70x | $0.1360 |
| `ib_400g` | `GQA-FP8` | 126,880 | 722 | 49.6% | 1140 | 12.69 | 4.85 | 70.8% | 23.87 / 17.64 | 1.35x | $0.0959 |
| `ib_400g` | `MLA-FP16` | 31,232 | 487 | 66.7% | 0 | 6.76 | 1.60 | 85.4% | 21.09 / 17.59 | 1.20x | $0.0641 |
| `ib_400g` | `MLA-FP8` | 15,860 | 487 | 66.7% | 0 | 6.54 | 1.48 | 86.4% | 20.95 / 17.59 | 1.19x | $0.0602 |
| `ib_400g` | `MLA-FP8 (k_r FP16)` | 17,568 | 487 | 66.7% | 0 | 6.56 | 1.49 | 86.3% | 20.97 / 17.59 | 1.19x | $0.0606 |
| `rocev2_100g` | `GQA-FP16` | 249,856 | 983 | 30.6% | 1855 | 93.86 | 77.77 | 31.3% | 95.53 / 81.08 | 1.18x | $0.1366 |
| `rocev2_100g` | `GQA-FP8` | 126,880 | 722 | 49.6% | 1140 | 38.71 | 26.17 | 48.2% | 38.89 / 22.55 | 1.72x | $0.0959 |
| `rocev2_100g` | `MLA-FP16` | 31,232 | 487 | 66.7% | 0 | 14.28 | 5.85 | 70.4% | 24.74 / 17.65 | 1.40x | $0.0641 |
| `rocev2_100g` | `MLA-FP8` | 15,860 | 487 | 66.7% | 0 | 13.03 | 5.05 | 71.8% | 24.25 / 17.64 | 1.37x | $0.0602 |
| `rocev2_100g` | `MLA-FP8 (k_r FP16)` | 17,568 | 487 | 66.7% | 0 | 13.17 | 5.14 | 71.7% | 24.31 / 17.64 | 1.38x | $0.0606 |

### 3. Page-Size Trade-Off & Joint `(P*, fmt*, pipe*)` Regime Shift (`ib_400g`, `8x GB200` proxy)

Short RAG optimal: **`P*=16`**, **`mla_fp8`**, **`pipelined`** (`J=81.94`, `TTFT p99=81.70 ms`, `cos_sim=0.999312`, `skipped_oom=8` `GQA-FP16` configs). Long Agent optimal: **`P*=128`**, **`mla_fp8`**, **`pipelined`** (`J=74.24`, `TTFT p99=68.39 ms`, `cos_sim=0.999312`, `skipped_oom=8`).

| Regime | Format | Page `P` | Frag % | Exact / Page Hit % | Evictions | Doorbells/req | TTFT p50 / p99 (ms) | Obj `J` | Leaked Blks |
|---|---|---:|---:|---|---:|---:|---|---:|---:|
| Short RAG (30 MB/P, coal=16) | `MLA-FP8` | 16 ** | 1.89% | 33.2% / 31.3% | 2100 | 102 | 17.56 / 81.70 | 81.94 | 0 |
| Short RAG (30 MB/P, coal=16) | `MLA-FP8` | 32 | 3.44% | 32.1% / 28.7% | 1053 | 68 | 17.55 / 90.99 | 91.23 | 0 |
| Short RAG (30 MB/P, coal=16) | `MLA-FP8` | 64 | 6.91% | 32.6% / 28.6% | 497 | 61 | 17.55 / 90.99 | 91.24 | 0 |
| Short RAG (30 MB/P, coal=16) | `MLA-FP8` | 128 | 13.15% | 32.1% / 29.4% | 216 | 61 | 17.55 / 90.99 | 91.26 | 0 |
| Long Agent (2000 MB/P, coal=1) | `MLA-FP8` | 16 | 0.00% | 82.0% / 82.0% | 0 | 7,259 | 23.90 / 700.33 | 706.17 | 0 |
| Long Agent (2000 MB/P, coal=1) | `MLA-FP8` | 32 | 0.00% | 82.0% / 82.0% | 0 | 3,630 | 17.73 / 317.66 | 323.51 | 0 |
| Long Agent (2000 MB/P, coal=1) | `MLA-FP8` | 64 | 0.00% | 82.0% / 82.0% | 0 | 1,815 | 17.63 / 141.54 | 147.38 | 0 |
| Long Agent (2000 MB/P, coal=1) | `MLA-FP8` | 128 ** | 0.00% | 82.0% / 82.0% | 0 | 907 | 17.58 / 68.39 | 74.24 | 0 |

### 4. Mixed Workload Baselines vs. Optimal Stacked Configuration (`ib_400g`, `1500 MB/P`, `8x GB200` proxy)

| Policy | Page `P` | Mode | B/tok | Reduction | Evictions | Page Hit % | Doorbells/req | TTFT p50 (ms) | TTFT p99 (ms) | KV Slots/Node | Est $/1M* |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Unpaged `GQA-FP16` | 1 | `blocking` | 249,856 | 1.00x | 123 | 34.4% | 61 | 21.32 | 40.98 | 2,145 | $0.1348 |
| Paged `MLA-FP16` | 64 | `blocking` | 31,232 | 8.00x | 0 | 66.7% | 487 | 21.09 | 48.36 | 16,808 | $0.0641 |
| Optimal `MLA-FP8` | 128 | `pipelined` | 15,860 | 15.75x | 0 | 64.4% | 273 | 17.57 | 32.09 | 32,470 | $0.0611 |

*(Reference `paged_kv.simulate_paged_disagg_serving` cross-check on NVLink `MLA-FP16` `P=64`: `prefix_hit=75.4%`, `frag=2.07%`, `evictions=0`.)*

### 5. CPU-Measured MLA + FP8 E4M3 Fidelity & `k_r` FP16 Protection Ablation (`per_token=True`)

Synthetic sequence with 4 sinks (8x) and sparse outliers (1% tokens, 15% channels, 30x std) on default `MLAAttention` (`d_model=128, H=8, d_c=32, d_nope=16, d_rope=8, d_v=16`, exact `8.0x` MLA ratio vs `MHA-8-FP16`).

| Seq Len | FP8 Impl | Format | B/tok/L | Ratio vs `MHA-8-FP16` | Cos Sim | Max \|dLogit\| | RoPE Max \|dLogit\| | Rel L2 |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 128 | `kv_lowbit` | `mla_fp8` | 48.00 | 13.33x | 0.999450 | 0.0871 | 0.0858 | 0.0333 |
| 128 | `kv_lowbit` | `mla_fp8_kr16` | 52.00 | 12.31x | 0.999428 | 0.0584 | 0.0000 | 0.0340 |
| 128 | `fp8_kv` | `mla_fp8` | 48.00 | 13.33x | 0.999450 | 0.0871 | - | 0.0333 |
| 128 | `fp8_kv` | `mla_fp8_kr16` | 52.00 | 12.31x | 0.999428 | 0.0584 | 0.0000 | 0.0340 |
| 512 | `kv_lowbit` | `mla_fp8` | 48.00 | 13.33x | 0.999312 | 0.1586 | 0.1624 | 0.0412 |
| 512 | `kv_lowbit` | `mla_fp8_kr16` | 52.00 | 12.31x | 0.999845 | 0.0781 | 0.0000 | 0.0177 |
| 512 | `fp8_kv` | `mla_fp8` | 48.00 | 13.33x | 0.999312 | 0.1586 | - | 0.0412 |
| 512 | `fp8_kv` | `mla_fp8_kr16` | 52.00 | 12.31x | 0.999845 | 0.0781 | 0.0000 | 0.0177 |
| 1K | `kv_lowbit` | `mla_fp8` | 48.00 | 13.33x | 0.999216 | 0.1413 | 0.1142 | 0.0425 |
| 1K | `kv_lowbit` | `mla_fp8_kr16` | 52.00 | 12.31x | 0.999392 | 0.1037 | 0.0000 | 0.0371 |
| 1K | `fp8_kv` | `mla_fp8` | 48.00 | 13.33x | 0.999216 | 0.1413 | - | 0.0425 |
| 1K | `fp8_kv` | `mla_fp8_kr16` | 52.00 | 12.31x | 0.999392 | 0.1037 | 0.0000 | 0.0371 |

## 4. Key Findings

- **Uncoalesced per-page RDMA doorbells can negate compression gains:** On the mixed workload over `ib_400g`, blocking `MLA-FP16` (`P=64`, `487` doorbells/req) cuts KV bytes `8.00x` and eliminates evictions (`123 -> 0`), yet raises `TTFT p99` from `40.98 ms` (unpaged `GQA-FP16`, `61` doorbells/req) to `48.36 ms`. Raising `P` to `128` + FP8 + layer-pipelining cuts doorbells to `273/req`, shrinks `TTFT p50/p99` to `17.57 / 32.09 ms`, expands KV slots/node `15.14x` (`2,145 -> 32,470`), and lowers estimated blended `$/1M` from `$0.1348` to `$0.0611` (`2.21x`).
- **Pipelining payoff depends on link speed and format:** Layer-wise pipelining hides `98.3%` of transfer on `nvlink` (small `1.06x–1.15x` TTFT p50 gain because transfer is already tiny), versus `1.70x` on `ib_400g` `GQA-FP16` and `1.72x` on `rocev2_100g` `GQA-FP8` (`1.37x–1.40x` for `MLA` on `rocev2_100g`).
- **Clean optimizer regime shift:** On the HBM-tight short RAG workload (`30 MB/P`, `coal=16`), `GQA-FP16` OOM-skips all 8 configs, and `P*=16` beats `P=128` (`TTFT p99=81.70` vs. `90.99 ms`, internal frag `1.89%` vs. `13.15%`, hit rate `31.3%` vs. `29.4%`). On the long-context agent workload (`2000 MB/P`, `coal=1`), `GQA-FP16` again OOM-skips all 8 configs (a 12K-token `GQA-FP16` prompt needs `~3.0 GB`), and `P*=128` slashes `TTFT p99` by `10.2x` (`700.33 -> 68.39 ms`) by cutting doorbells from `7,259` to `907` per request.
- **Note on `paged_kv` cross-check difference:** The `paged_kv.simulate_paged_disagg_serving` reference run reports `75.4%` prefix hit vs. `66.7%` in Section 2 because `paged_kv` uses a linear `prefill_tokens_per_ms=32.0` model, whereas Section 2 uses `hw_sim.estimate_roofline` (flat `17.532 ms` MoE weight-read floor for `tok <= 6554`), which shifts KV-aware worker routing slightly.
- **`k_r` FP16 protection eliminates RoPE logit error:** Keeping `k_r` in FP16 holds CPU output cosine similarity at `0.999392–0.999845` (well above `0.995`), zeroes isolated RoPE positional logit error (`0.0000` vs. `0.0858–0.1624` with `k_r` FP8), and cuts overall peak logit error by `26.6%–50.8%` across `128–1K` tokens, at a modest `1.71 KB/tok` cost on `deepseek_v4_1_flash_763b_a16b` (`15.75x -> 14.22x`). At `seq=128`, `cos_sim` differs by `-0.000022` (`0.999450 -> 0.999428`) due to error cancellation, even though peak logit error falls from `0.0871` to `0.0584`.

## 5. Limitations

- Analytical serving simulation only: no real CUDA/Triton FlashMLA FP8 kernels, NIXL/Mooncake RDMA queues, PCIe/NVLink tail jitter, or GPU HBM allocators are measured.
- Cost estimates reuse `hw_sim.estimate_roofline` and `cost_model.HARDWARE_COST_META` (`8x GB200` proxy node); actual multi-node TP/EP scaling and decode/prefill pool ratios vary.
- CPU fidelity checks run on default `MLAAttention` dims with synthetic sink/outlier sequences, not trained DeepSeek-V3/V4 weights or downstream perplexity benchmarks. (`kv_lowbit` and `fp8_kv` agreed to `0.0` cosine/logit diff on these seeds.)
- The shadow `RadixPrefixCache` evicts immediately at `100%` token capacity without hysteresis, whereas `PagedBlockTable` uses `0.85 / 0.65` HWM/LWM hysteresis with pinned in-flight blocks; under heavy eviction their hit rates can diverge slightly (zero-eviction runs satisfy `exact > page_aligned` strictly on non-aligned prefixes).

## 6. Verification and References

Tests: `OMP_NUM_THREADS=1 .venv/bin/pytest tests/test_paged_mla_pd.py -q` (`8 passed in 43.22s`).

1. Kwon, W., Li, Z., Zhuang, S., et al. *Efficient Memory Management for Large Language Model Serving with PagedAttention* (vLLM, SOSP 2023). [arXiv:2309.06180](https://arxiv.org/abs/2309.06180)
2. Zheng, L., Yin, L., Xie, Z., et al. *SGLang: Efficient Execution of Structured Language Model Programs* (RadixAttention, NeurIPS 2024). [arXiv:2312.07104](https://arxiv.org/abs/2312.07104)
3. DeepSeek-AI. *DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model* (MLA, [arXiv:2405.04434](https://arxiv.org/abs/2405.04434)) and *DeepSeek-V3 Technical Report* ([arXiv:2412.19437](https://arxiv.org/abs/2412.19437)).
4. DeepSeek-AI. *FlashMLA: Efficient Multi-head Latent Attention Kernels*. [github.com/deepseek-ai/FlashMLA](https://github.com/deepseek-ai/FlashMLA)
5. Qin, R., Li, Z., He, W., et al. *Mooncake: Trading More Storage for Less Computation* (USENIX FAST 2025). [arXiv:2407.00079](https://arxiv.org/abs/2407.00079)
6. Zhong, Y., Liu, S., Chen, J., et al. *DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving* (USENIX OSDI 2024). [arXiv:2401.09670](https://arxiv.org/abs/2401.09670)
7. Patel, P., Choukse, E., Zhang, C., et al. *Splitwise: Efficient Generative LLM Inference Using Phase Splitting* (ISCA 2024). [arXiv:2311.18677](https://arxiv.org/abs/2311.18677)
8. Micikevicius, P., et al. *FP8 Formats for Deep Learning* (2022). [arXiv:2209.05433](https://arxiv.org/abs/2209.05433)
9. NVIDIA. *NVIDIA Inference Xfer Library (NIXL)*. [github.com/ai-dynamo/nixl](https://github.com/ai-dynamo/nixl)
