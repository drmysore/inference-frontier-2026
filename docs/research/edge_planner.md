# Edge Deployment Planner: "Will It Fit / How Fast"

> **Analytical Simulation Disclaimer:** Every throughput, latency, memory-headroom, and offload number in this document and in [`src/inference_frontier/edge_planner.py`](../../src/inference_frontier/edge_planner.py) is an **analytical simulation, not hardware measurement**, derived from approximate published hardware specifications, model architecture metadata, and first-order roofline equations on a CPU-only environment. Real-world decode speed varies with kernel launch overhead, attention backends, thermal throttling, OS memory pressure, and quantization kernel efficiency.

## 1. Methodology

The planner reuses `HardwareSpec`, `ModelSpec`, `COMPUTE_EFFICIENCY` (`0.60`), `MEMORY_EFFICIENCY` (`0.80`), and overlapping presets directly from [`src/inference_frontier/hw_sim.py`](../../src/inference_frontier/hw_sim.py) without modifying it, then adds edge-specific overhead and tiering:

1. **Memory Accounting (decimal GB, `1e9` bytes, matching vendor GB/s specs):**
   - `usable_fast_gb = fast_capacity_gb - os_reserved_fast_gb`
   - `usable_ram_gb = 0` on unified memory, else `ram_capacity_gb - os_reserved_ram_gb`
   - `total_required_gb = weights_gb + kv_cache_gb + activation_gb + runtime_buffer_gb`
   - `runtime_buffer_gb` covers CUDA/Metal/NPU context, compiled graphs/shaders, and allocator workspace (`0.8-1.5 GB`).
   - `activation_gb` models chunked prefill (`prefill_chunk = min(context_len, 512)`) with `16 * d_model` FP16 live intermediate elements plus a 128K-vocab FP32 logits buffer.
2. **Quantization Precision (`weight_bytes_per_param` incl. scale metadata / `kv_bytes_per_elem`):**
   - `fp16_bf16`: `2.0` B/param (`16.0` bpw) weights, `2.0` B/elem KV.
   - `q8_fp8`: `1.0625` B/param (`8.5` bpw, Q8_0 block-32 scale overhead) weights, `1.0` B/elem KV.
   - `q4_nvfp4`: `0.5625` B/param (`4.5` bpw, matching both `hw_sim.py` NVFP4 block-16+E4M3 and GGUF Q4_0) weights, `0.5` B/elem KV.
   - `q3`: `0.4375` B/param (`3.5` bpw, Q3_K-class incl. scales) weights, `0.5` B/elem KV floor.
   - `q2`: `0.3125` B/param (`2.5` bpw, Q2_K/IQ2-class incl. scales) weights, `0.5` B/elem KV floor (sub-4-bit KV severely degrades attention).
3. **KV Cache Geometry (`compute_kv_cache_gb`):**
   - **GQA (`gqa`)**: `2 * n_layers * n_kv_heads * head_dim * kv_bytes * context_len`.
   - **MLA (`mla`)**: divides GQA-equivalent bytes by `mla_ratio` (`8.0x` default for DeepSeek-V4.1-Flash, consistent with `hw_sim.py` and [`mla_kv.py`](../../src/inference_frontier/mla_kv.py)).
   - **Hybrid SWA + global K=V (`hybrid_swa_gqa`)**: models Gemma-4 26B-A4B's published layout (25 sliding-window layers capped at `min(context_len, 1024)` with 8 KV heads and `head_dim=256`, plus 5 global full-attention layers with 2 KV heads, `head_dim=512`, and `attention_k_eq_v` sharing K and V).
4. **Tiered Offload Bandwidth & Roofline:**
   - Runtime buffers, activations, and KV cache are placed in fast memory first, followed by weights; if overflowing, reads fall through `fast_only -> fast_plus_ram -> fast_ram_nvme` (discrete GPUs) or `unified_flash_spill` (unified memory / mobile).
   - Effective bandwidth is the harmonic mean across fast, RAM, and storage read fractions.
   - Discrete GPU RAM paging is capped by `min(ram_bw_gbs, interconnect_gbs)` (PCIe 4.0 x16 `32 GB/s` unidirectional on both RTX tiers) and multiplied by `RAM_OFFLOAD_EFFICIENCY = 0.75` for staging/sync overhead. (CPU-side DDR5 execution can exceed PCIe bandwidth for offloaded layers when host sync costs are low.)
   - Storage spill multiplies sequential peak bandwidth by `NVME_OFFLOAD_EFFICIENCY = 0.45` to reflect random page-fault reads and SSD/flash controller queueing.
   - Decode throughput takes the roofline minimum of compute and memory time: `tpot_ms = max(decode_flops / eff_tflops, decode_bytes / eff_bw)`. No speculative Zipf hot-expert caching is assumed by default (`moe_hot_expert_hit=None`); when supplied, it is capped by the active weights physically fitting in fast memory.
5. **Recommendations (`recommend_configs`):** Filters to fast-memory fits clearing `min_tok_s` at `context_len`, ranking largest parameter count first, then highest precision, then decode speed (defaulting to best quant per model).

## 2. Cited Hardware & Model Specifications

| Preset | Key Published / Approximate Specs | Primary Sources |
|---|---|---|
| `m4_max_128gb` | 128 GB unified LPDDR5X, `546 GB/s` bandwidth, 40-core GPU (~`54 TFLOPS` BF16 proxy from `hw_sim.py`, no native FP8/FP4), ~`7 GB/s` NVMe swap; macOS defaults GPU wired cap (`iogpu.wired_limit_mb`) to ~75% (~`96 GB`, reserving ~`32 GB`). | [Apple MacBook Pro M4 Max specs](https://support.apple.com/en-us/121553), [Mac Studio 2025 specs](https://support.apple.com/en-us/122211), [`hw_sim.py`](../../src/inference_frontier/hw_sim.py) |
| `consumer_rtx_12gb_nvme` | 12 GB GDDR6X @ `504 GB/s` (RTX 4070-class), `58` BF16 / `116` FP8 TFLOPS, 64 GB DDR5 @ `80 GB/s`, Gen4 NVMe @ `7 GB/s`, PCIe 4.0 x16 (`32 GB/s` uni). | [`hw_sim.py`](../../src/inference_frontier/hw_sim.py) |
| `rtx_a6000_48gb` | 48 GB ECC GDDR6 (384-bit) @ `768 GB/s`, `154.8 TFLOPS` dense BF16/FP16 Tensor Core (`309.7` sparse), `300 W` TBP, PCIe 4.0 x16 (~`32 GB/s` uni), no native FP8/FP4; paired w/ 128 GB DDR5 + Gen4 NVMe. | [NVIDIA RTX A6000 datasheet](https://www.nvidia.com/content/dam/en-zz/Solutions/design-visualization/quadro-product-literature/proviz-print-nvidia-rtx-a6000-datasheet-us-nvidia-1454980-r9-web%20(1).pdf), [NVIDIA Ada Professional Whitepaper](https://images.nvidia.com/aem-dam/en-zz/Solutions/technologies/NVIDIA-ADA-GPU-PROVIZ-Architecture-Whitepaper_1.1.pdf) |
| `mobile_phone_npu_12gb` | Snapdragon 8 Gen 3-class proxy: 12 GB shared LPDDR5X-9600 (64-bit @ 4800 MHz = `76.8 GB/s` peak), Hexagon NPU `45 TOPS` INT8/INT4 (proxied in `fp8`/`fp4_tflops`), Adreno 750 ~`6.1 TFLOPS` FP16 fallback, UFS 4.0 up to `4.2 GB/s` sequential read. Sustained BW factor `0.70` models shared SoC bus + thermal envelope. | [Qualcomm Adreno 750 specs](https://en.wikipedia.org/wiki/Adreno), [Samsung UFS 4.0 announcement](https://semiconductor.samsung.com/news-events/tech-blog/samsung-develops-first-ufs-4-0-storage-solution-compliant-with-new-industry-standard/), [Edge Inference Compendium](https://henryndubuaku.github.io/intelligent-systems-compendium/chapter%2020%20-%20AI%20inference/04.%20edge%20inference/) |

Model architecture dimensions are drawn from published configs and `hw_sim.py`: Qwen2.5 1.5B (`1.54B`, 28L, 2 KV heads, `d=1536`, `head_dim=128`), Llama-3.2 3B (`3.21B`, 28L, 8 KV heads, `d=3072`, `head_dim=128`), Llama-3.1 8B (`8.03B`, 32L, 8 KV heads, `d=4096`, `head_dim=128`), Gemma-4 26B-A4B (`25.2B` total / `3.8B` active, 25 SWA-1024 + 5 full `k_eq_v` layers; [HF model card](https://huggingface.co/Jlfn/gemma-4-26b-a4b-vq-gguf)), Qwen3 32B (`32.8B`), Llama-3 70B (`70.6B`), and DeepSeek-V4.1-Flash 763B-A16B (`763B` / `16B` active, `mla_ratio=8.0`).

## 3. Exact Analytical Planner Output

Generated via:

```bash
OMP_NUM_THREADS=1 PYTHONPATH=src .venv/bin/python -c "from inference_frontier.edge_planner import run_benchmark; print(run_benchmark())"
```

Verified test suite: `OMP_NUM_THREADS=1 .venv/bin/pytest tests/test_edge_planner.py -v` -> `9 passed in 6.78s`.

# Edge Deployment Planner Report (Analytical Simulation)

> **Disclaimer:** Every number below is an **analytical simulation, not hardware measurement**, derived from approximate published hardware specifications, model architecture dimensions, and first-order memory/bandwidth roofline equations.
> Global constants: `COMPUTE_EFFICIENCY=0.60`, `MEMORY_EFFICIENCY=0.80`, `RAM_OFFLOAD_EFFICIENCY=0.75`, `NVME_OFFLOAD_EFFICIENCY=0.45` (mobile sustained BW factor `0.70`).

## 1. Edge Hardware Profiles

| Device | Fast Mem (GB) | OS Resv (GB) | Runtime Buf (GB) | Usable Fast (GB) | Usable RAM (GB) | Peak Fast BW (GB/s) | Sustained BW (GB/s) | Storage Peak (GB/s) | Compute Proxy (TFLOPS/TOPS) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Apple M4 Max (128 GB) | 128 | 32.0 | 1.5 | 96.0 | 0.0 | 546.0 | 436.8 | 7.0 (NVMe) | 54.0 BF16 (no native FP8/FP4) |
| Consumer 12 GB VRAM + 64 GB DDR5 + NVMe | 12 | 0.5 | 0.8 | 11.5 | 56.0 | 504.0 | 403.2 | 7.0 (NVMe) | 58 BF16 / 116 FP8 |
| NVIDIA RTX A6000 (48 GB) | 48 | 0.5 | 1.2 | 47.5 | 112.0 | 768.0 | 614.4 | 7.0 (NVMe) | 154.8 BF16 (no native FP8/FP4) |
| Mobile Phone NPU (12 GB LPDDR5X) | 12 | 5.5 | 0.8 | 6.5 | 0.0 | 76.8 | 53.8 | 4.2 (UFS 4.0) | 45 TOPS INT8/4 (Adreno 6.1 FP16) |

## 2. Model Matrix & KV Cache Scaling (`q4_nvfp4`, batch=1)

| Model | Total / Active (B) | KV Mode | Q4 Weights (GB) | KV 4K (GB) | KV 32K (GB) | KV 128K (GB) |
|---|---:|---|---:|---:|---:|---:|
| Qwen2.5 1.5B | 1.54 / 1.54 | `gqa` | 0.87 | 0.029 | 0.235 | 0.940 |
| Llama-3.2 3B | 3.21 / 3.21 | `gqa` | 1.81 | 0.117 | 0.940 | 3.758 |
| Llama-3.1 8B | 8.03 / 8.03 | `gqa` | 4.52 | 0.134 | 1.074 | 4.295 |
| Gemma-4 26B-A4B | 25.20 / 3.80 | `hybrid_swa_gqa` | 14.17 | 0.063 | 0.136 | 0.388 |
| Qwen3 32B | 32.80 / 32.80 | `gqa` | 18.45 | 0.268 | 2.147 | 8.590 |
| Llama-3 70B | 70.60 / 70.60 | `gqa` | 39.71 | 0.336 | 2.684 | 10.737 |
| DeepSeek-V4.1-Flash 763B-A16B | 763.00 / 16.00 | `mla` | 429.19 | 0.032 | 0.256 | 1.023 |

## 3. Cross-Device Fit & Decode `tok/s` at `Q4/NVFP4` (4K / 32K / 128K)

Tags: `FIT` = fast memory only (VRAM / unified), `RAM` = VRAM -> DDR5 spill, `NVMe` = VRAM -> DDR5 -> NVMe spill, `FLASH` = unified memory -> SSD/UFS spill.

| Model | Ctx | Req Mem (GB) | M4 Max 128GB | RTX 12GB+64GB | RTX A6000 48GB | Phone NPU 12GB |
|---|---:|---:|---:|---:|---:|---:|
| Qwen2.5 1.5B | 4K | 0.92 | 488 (FIT) | 450 (FIT) | 686 (FIT) | 60.0 (FIT) |
| Qwen2.5 1.5B | 32K | 1.13 | 397 (FIT) | 366 (FIT) | 558 (FIT) | 48.8 (FIT) |
| Qwen2.5 1.5B | 128K | 1.83 | 242 (FIT) | 223 (FIT) | 340 (FIT) | 29.8 (FIT) |
| Llama-3.2 3B | 4K | 1.97 | 227 (FIT) | 210 (FIT) | 319 (FIT) | 28.0 (FIT) |
| Llama-3.2 3B | 32K | 2.80 | 159 (FIT) | 147 (FIT) | 224 (FIT) | 19.6 (FIT) |
| Llama-3.2 3B | 128K | 5.61 | 78.5 (FIT) | 72.5 (FIT) | 110 (FIT) | 9.66 (FIT) |
| Llama-3.1 8B | 4K | 4.72 | 93.9 (FIT) | 86.7 (FIT) | 132 (FIT) | 11.6 (FIT) |
| Llama-3.1 8B | 32K | 5.66 | 78.1 (FIT) | 72.1 (FIT) | 110 (FIT) | 9.62 (FIT) |
| Llama-3.1 8B | 128K | 8.88 | 49.6 (FIT) | 45.8 (FIT) | 69.7 (FIT) | 0.40 (FLASH) |
| Gemma-4 26B-A4B | 4K | 14.28 | 199 (FIT) | 31.0 (RAM) | 279 (FIT) | 1.00 (FLASH) |
| Gemma-4 26B-A4B | 32K | 14.36 | 192 (FIT) | 30.3 (RAM) | 270 (FIT) | 1.00 (FLASH) |
| Gemma-4 26B-A4B | 128K | 14.61 | 173 (FIT) | 28.2 (RAM) | 243 (FIT) | 0.96 (FLASH) |
| Qwen3 32B | 4K | 18.80 | 23.3 (FIT) | 2.23 (RAM) | 32.8 (FIT) | 0.10 (FLASH) |
| Qwen3 32B | 32K | 20.68 | 21.2 (FIT) | 1.83 (RAM) | 29.8 (FIT) | 0.09 (FLASH) |
| Qwen3 32B | 128K | 27.12 | 16.2 (FIT) | 1.13 (RAM) | 22.7 (FIT) | 0.06 (FLASH) |
| Llama-3 70B | 4K | 40.18 | 10.9 (FIT) | 0.64 (RAM) | 15.3 (FIT) | 0.04 (FLASH) |
| Llama-3 70B | 32K | 42.53 | 10.3 (FIT) | 0.59 (RAM) | 14.5 (FIT) | 0.04 (FLASH) |
| Llama-3 70B | 128K | 50.58 | 8.66 (FIT) | 0.48 (RAM) | 3.35 (RAM) | 0.03 (FLASH) |
| DeepSeek-V4.1-Flash 763B-A16B | 4K | 429.34 | 0.36 (FLASH) | 0.32 (NVMe) | 0.42 (NVMe) | 0.15 (FLASH) |
| DeepSeek-V4.1-Flash 763B-A16B | 32K | 429.56 | 0.36 (FLASH) | 0.32 (NVMe) | 0.42 (NVMe) | 0.15 (FLASH) |
| DeepSeek-V4.1-Flash 763B-A16B | 128K | 430.33 | 0.36 (FLASH) | 0.32 (NVMe) | 0.42 (NVMe) | 0.15 (FLASH) |

## 4. Quantization Sweep at 32K Context (Analytical Decode `tok/s`)

| Model | Quant | Weights (GB) | M4 Max 128GB | RTX 12GB+64GB | RTX A6000 48GB | Phone NPU 12GB |
|---|---|---:|---:|---:|---:|---:|
| Qwen2.5 1.5B | FP16/BF16 | 3.08 | 109 (FIT) | 100 (FIT) | 153 (FIT) | 13.4 (FIT) |
| Qwen2.5 1.5B | Q8/FP8 | 1.64 | 207 (FIT) | 191 (FIT) | 292 (FIT) | 25.5 (FIT) |
| Qwen2.5 1.5B | Q4/NVFP4 | 0.87 | 397 (FIT) | 366 (FIT) | 558 (FIT) | 48.8 (FIT) |
| Qwen2.5 1.5B | Q3 | 0.67 | 481 (FIT) | 444 (FIT) | 676 (FIT) | 59.2 (FIT) |
| Qwen2.5 1.5B | Q2 | 0.48 | 610 (FIT) | 563 (FIT) | 858 (FIT) | 75.1 (FIT) |
| Llama-3.2 3B | FP16/BF16 | 6.42 | 42.9 (FIT) | 39.6 (FIT) | 60.4 (FIT) | 0.28 (FLASH) |
| Llama-3.2 3B | Q8/FP8 | 3.41 | 82.6 (FIT) | 76.2 (FIT) | 116 (FIT) | 10.2 (FIT) |
| Llama-3.2 3B | Q4/NVFP4 | 1.81 | 159 (FIT) | 147 (FIT) | 224 (FIT) | 19.6 (FIT) |
| Llama-3.2 3B | Q3 | 1.40 | 186 (FIT) | 172 (FIT) | 262 (FIT) | 22.9 (FIT) |
| Llama-3.2 3B | Q2 | 1.00 | 225 (FIT) | 208 (FIT) | 316 (FIT) | 27.7 (FIT) |
| Llama-3.1 8B | FP16/BF16 | 16.06 | 21.5 (FIT) | 1.88 (RAM) | 30.2 (FIT) | 0.09 (FLASH) |
| Llama-3.1 8B | Q8/FP8 | 8.53 | 40.9 (FIT) | 34.7 (RAM) | 57.5 (FIT) | 0.26 (FLASH) |
| Llama-3.1 8B | Q4/NVFP4 | 4.52 | 78.1 (FIT) | 72.1 (FIT) | 110 (FIT) | 9.62 (FIT) |
| Llama-3.1 8B | Q3 | 3.51 | 95.2 (FIT) | 87.9 (FIT) | 134 (FIT) | 11.7 (FIT) |
| Llama-3.1 8B | Q2 | 2.51 | 122 (FIT) | 113 (FIT) | 171 (FIT) | 15.0 (FIT) |
| Gemma-4 26B-A4B | FP16/BF16 | 50.40 | 53.6 (FIT) | 3.11 (RAM) | 20.4 (RAM) | 0.19 (FLASH) |
| Gemma-4 26B-A4B | Q8/FP8 | 26.77 | 101 (FIT) | 7.50 (RAM) | 143 (FIT) | 0.41 (FLASH) |
| Gemma-4 26B-A4B | Q4/NVFP4 | 14.17 | 192 (FIT) | 30.3 (RAM) | 270 (FIT) | 1.00 (FLASH) |
| Gemma-4 26B-A4B | Q3 | 11.03 | 243 (FIT) | 121 (RAM) | 342 (FIT) | 1.55 (FLASH) |
| Gemma-4 26B-A4B | Q2 | 7.88 | 330 (FIT) | 305 (FIT) | 464 (FIT) | 3.49 (FLASH) |
| Qwen3 32B | FP16/BF16 | 65.60 | 5.89 (FIT) | 0.17 (NVMe) | 0.65 (RAM) | 0.02 (FLASH) |
| Qwen3 32B | Q8/FP8 | 34.85 | 11.2 (FIT) | 0.66 (RAM) | 15.7 (FIT) | 0.04 (FLASH) |
| Qwen3 32B | Q4/NVFP4 | 18.45 | 21.2 (FIT) | 1.83 (RAM) | 29.8 (FIT) | 0.09 (FLASH) |
| Qwen3 32B | Q3 | 14.35 | 26.5 (FIT) | 3.01 (RAM) | 37.2 (FIT) | 0.12 (FLASH) |
| Qwen3 32B | Q2 | 10.25 | 35.2 (FIT) | 8.39 (RAM) | 49.6 (FIT) | 0.19 (FLASH) |
| Llama-3 70B | FP16/BF16 | 141.20 | 0.04 (FLASH) | 0.03 (NVMe) | 0.18 (RAM) | 0.01 (FLASH) |
| Llama-3 70B | Q8/FP8 | 75.01 | 5.43 (FIT) | 0.12 (NVMe) | 0.54 (RAM) | 0.02 (FLASH) |
| Llama-3 70B | Q4/NVFP4 | 39.71 | 10.3 (FIT) | 0.59 (RAM) | 14.5 (FIT) | 0.04 (FLASH) |
| Llama-3 70B | Q3 | 30.89 | 13.0 (FIT) | 0.82 (RAM) | 18.3 (FIT) | 0.05 (FLASH) |
| Llama-3 70B | Q2 | 22.06 | 17.7 (FIT) | 1.31 (RAM) | 24.8 (FIT) | 0.07 (FLASH) |
| DeepSeek-V4.1-Flash 763B-A16B | FP16/BF16 | 1526.00 | 0.08 (FLASH) | 0.08 (NVMe) | 0.09 (NVMe) | 0.04 (FLASH) |
| DeepSeek-V4.1-Flash 763B-A16B | Q8/FP8 | 810.69 | 0.17 (FLASH) | 0.16 (NVMe) | 0.18 (NVMe) | 0.08 (FLASH) |
| DeepSeek-V4.1-Flash 763B-A16B | Q4/NVFP4 | 429.19 | 0.36 (FLASH) | 0.32 (NVMe) | 0.42 (NVMe) | 0.15 (FLASH) |
| DeepSeek-V4.1-Flash 763B-A16B | Q3 | 333.81 | 0.50 (FLASH) | 0.44 (NVMe) | 0.63 (NVMe) | 0.19 (FLASH) |
| DeepSeek-V4.1-Flash 763B-A16B | Q2 | 238.44 | 0.83 (FLASH) | 0.67 (NVMe) | 1.26 (NVMe) | 0.27 (FLASH) |

## 5. Recommended Configs (`min_tok_s=10.0`, `context_len=8192`, fast-memory fit)

| Device | Model | Quant | Quality Tier | Req (GB) | Headroom (GB) | Decode tok/s | TTFT (ms) |
|---|---|---|---|---:|---:|---:|---:|
| M4 Max 128GB | Llama-3 70B | Q4/NVFP4 | sweet-spot | 42.02 | 53.98 | 10.8 | 38416 |
| M4 Max 128GB | Qwen3 32B | Q8/FP8 | near-lossless | 37.51 | 58.49 | 12.2 | 17944 |
| M4 Max 128GB | Gemma-4 26B-A4B | FP16/BF16 | reference | 52.24 | 43.76 | 55.3 | 2272 |
| M4 Max 128GB | Llama-3.1 8B | FP16/BF16 | reference | 18.70 | 77.30 | 25.5 | 4604 |
| M4 Max 128GB | Llama-3.2 3B | FP16/BF16 | reference | 8.91 | 87.09 | 59.4 | 1980 |
| M4 Max 128GB | Qwen2.5 1.5B | FP16/BF16 | reference | 4.84 | 91.16 | 131.8 | 957 |
| RTX 12GB+64GB | Gemma-4 26B-A4B | Q2 | heavy-loss | 8.80 | 2.70 | 319.8 | 1057 |
| RTX 12GB+64GB | Llama-3.1 8B | Q8/FP8 | near-lossless | 9.94 | 1.56 | 44.5 | 2143 |
| RTX 12GB+64GB | Llama-3.2 3B | FP16/BF16 | reference | 8.21 | 3.29 | 54.8 | 1843 |
| RTX 12GB+64GB | Qwen2.5 1.5B | FP16/BF16 | reference | 4.14 | 7.36 | 121.6 | 891 |
| RTX A6000 48GB | Llama-3 70B | Q4/NVFP4 | sweet-spot | 41.72 | 5.78 | 15.2 | 13401 |
| RTX A6000 48GB | Qwen3 32B | Q8/FP8 | near-lossless | 37.21 | 10.29 | 17.1 | 6259 |
| RTX A6000 48GB | Gemma-4 26B-A4B | Q8/FP8 | near-lossless | 28.17 | 19.33 | 146.8 | 792 |
| RTX A6000 48GB | Llama-3.1 8B | FP16/BF16 | reference | 18.40 | 29.10 | 35.9 | 1606 |
| RTX A6000 48GB | Llama-3.2 3B | FP16/BF16 | reference | 8.61 | 38.89 | 83.5 | 691 |
| RTX A6000 48GB | Qwen2.5 1.5B | FP16/BF16 | reference | 4.54 | 42.96 | 185.3 | 334 |
| Phone NPU 12GB | Llama-3.1 8B | Q4/NVFP4 | sweet-spot | 5.65 | 0.85 | 11.2 | 5524 |
| Phone NPU 12GB | Llama-3.2 3B | Q8/FP8 | near-lossless | 4.73 | 1.77 | 13.9 | 2375 |
| Phone NPU 12GB | Qwen2.5 1.5B | FP16/BF16 | reference | 4.14 | 2.36 | 16.2 | 8471 |

## 4. Key Analytical Observations & Edge Cost/Privacy Trade-Offs

- **Long-context KV cliffs dominate fit:** At `Q4/NVFP4`, Llama-3 70B fits on RTX A6000 48 GB at 4K (`15.3 tok/s`) and 32K (`14.5 tok/s`), then spills to host RAM at 128K (`3.35 tok/s`, a `4.3x` drop) once its `10.74 GB` KV cache pushes total required memory past `47.5 GB` usable VRAM. By contrast, Gemma-4 26B-A4B's hybrid sliding-window + K=V attention grows from `0.063 GB` (4K) to only `0.388 GB` (128K), and DeepSeek-V4.1-Flash's `8x` MLA cache holds 128K context in `1.023 GB`.
- **Small active MoE caveat:** Analytic bandwidth ceilings for Gemma-4 26B-A4B (`192-279 tok/s` at Q4) omit Python/runtime kernel launch, router dispatch, and scatter/gather overheads, which take a larger share when active weights are only `2.14 GB`.
- **Offload cliffs without hot-expert caching:** Without Zipf expert reuse, DeepSeek-V4.1-Flash 763B-A16B (`429 GB` at Q4) drops to `0.15-0.42 tok/s` across all four devices. Raising hot-expert cache hits (as modeled in `moe_tiering.py`) is essential for interactive sparse-MoE streaming.
- **Cost, power, and privacy trade-offs across tiers:**
  - **Mobile Phone NPU (12 GB, ~5-10 W class):** Zero incremental capex when running on an existing handset, full offline operation, and strongest data locality (prompts never leave the device). Hard-capped to `1.5B-8B` Q4 models due to `~5.7 GB` usable RAM after OS/NPU buffers, and thermally throttled on sustained generation. Notice `Qwen2.5 1.5B FP16` TTFT (`8471 ms`) is slower than `Llama-3.2 3B Q8` (`2375 ms`) because FP16 falls back from the `45 TOPS` INT8/INT4 Hexagon NPU to the Adreno 750 GPU (`6.1 TFLOPS` FP16).
  - **Consumer RTX 12 GB + 64 GB DDR5 + NVMe:** Lowest dedicated desktop GPU cost (e.g., ~$549 reference price cited for a 12 GB RTX 5070-class card), excellent for `<=8B` (`72-147 tok/s` Q4@32K), but hits a steep PCIe-offload wall above `11.5 GB` usable VRAM (`Qwen3 32B Q4` drops to `1.83 tok/s`).
  - **Apple M4 Max 128 GB unified (~$4,699 reference laptop config per [GPUHunter VRAM chart](https://www.gpuhunter.io/vram)):** Trades peak TFLOPS and discrete CUDA support for `96 GB` default GPU-usable unified memory (`~114 GB` with tuned `iogpu.wired_limit_mb`), allowing `Llama-3 70B Q4` (`10.3 tok/s@32K`) and `Qwen3 32B Q8` (`11.2 tok/s@32K`) silently and locally with low idle power — at the cost of long `8K` prompt prefill (`TTFT ~38.4 s` for 70B Q4).
  - **RTX A6000 48 GB (`300 W` TBP):** Faster single-card decode and `2.9x` faster prefill than M4 Max for models up to `~45 GB` (`Llama-3 70B Q4` at `15.2 tok/s`, `13.4 s` TTFT@8K) plus ECC VRAM and mature CUDA tooling. Cloud rental alternatives (e.g., ~$0.69/hr reference RunPod rate cited by [RunLocalCalc](https://runlocalcalc.leonsyv.workers.dev/)) lower upfront capex for bursty workloads, whereas local ownership eliminates recurring per-token/per-hour billing and avoids transmitting sensitive PII, regulated healthcare/financial records, or proprietary code to third-party APIs.
