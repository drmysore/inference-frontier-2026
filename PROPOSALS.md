# Engineering Proposals

Five concrete engineering upgrades for this repo — **all 5 implemented and verified** on CPU (58 passing tests) while keeping the CPU-verifiable eager path as the numerical reference.

## 1. Triton Kernel for Packed 4-bit E2M1 Dequant + GEMV — **Implemented**

- **Where:** [`src/inference_frontier/nvfp4.py`](src/inference_frontier/nvfp4.py) (`pack_e2m1_nibbles`, `unpack_e2m1_nibbles`, `PackedNVFP4Weight`, `nvfp4_gemv_cpu`), [`src/inference_frontier/triton_nvfp4.py`](src/inference_frontier/triton_nvfp4.py) (`_nvfp4_dequant_gemv_kernel`, `nvfp4_gemv`), [`scripts/gpu_benchmarks_mi_gb200.py`](scripts/gpu_benchmarks_mi_gb200.py)
- **Result:** Exact `0.00e+00` relative L2 parity vs. eager `dequantize_nvfp4` GEMV, `4.5001` bits/element (`288.0 KB` vs. `1024.0 KB` FP16 on `512×1024`), fused Triton GPU kernel + runnable MI/GB200 GB/s benchmark script.

## 2. Paged Block-Table Integration (`pd_scheduler` ↔ `mla_kv` ↔ `kv_eviction`) — **Implemented**

- **Where:** [`src/inference_frontier/paged_kv.py`](src/inference_frontier/paged_kv.py) (`PagedBlockTable`, `simulate_paged_disagg_serving`)
- **Result:** Integrates physical 64-token page allocation, internal fragmentation, high-watermark eviction, and compressed RDMA transfer latency across `GQA-FP16`, `GQA-FP8`, `MLA-FP16`, and `MLA-FP8` (`0.403 ms` → `0.213 ms` mean KV transfer).

## 3. Real Prompt-Trace Replay Loader — **Implemented**

- **Where:** [`src/inference_frontier/trace_loader.py`](src/inference_frontier/trace_loader.py) (`load_serving_trace`, `load_moe_trace`), [`benchmarks/run_all.py`](benchmarks/run_all.py) (`--trace`, `--moe-trace`)
- **Result:** Replays external JSONL/CSV/JSON serving and MoE router traces directly into `simulate_serving` and `simulate_moe_tiering`, emitting identical `ServingResult` / `TieringResult` dataclasses while preserving synthetic CI defaults.

## 4. DFlash2 Online Drafter Alignment Simulator — **Implemented**

- **Where:** [`src/inference_frontier/dflash_spec.py`](src/inference_frontier/dflash_spec.py) (`expected_accepted_length_vector`, `DFlash2AlignmentResult`, `simulate_dflash2_online_alignment`)
- **Result:** Models decaying per-position acceptance `α[0..B-1]` across 3 drifting domains with online refresh cost & adaptive `B`/`γ`, delivering `2.91×` vs. `2.51×` static (`1.16×` gain).

## 5. FP8 KV-Cache vs. MLA Compression Benchmark — **Implemented**

- **Where:** [`src/inference_frontier/mla_kv.py`](src/inference_frontier/mla_kv.py) (`quantize_kv_fp8`, `dequantize_kv_fp8`, `benchmark_kv_compression`), [`benchmarks/run_all.py`](benchmarks/run_all.py), [`RESULTS.md`](RESULTS.md)
- **Result:** Apples-to-apples `GQA-FP16`, `GQA-FP8`, `MLA-FP16`, and `MLA-FP8` table across 8K–128K contexts (`MLA-FP8` reduces 128K KV cache `671.1 → 167.8 MB` at `0.99975` cosine sim and cuts 128K RDMA transfer `13.57 → 3.51 ms`).
