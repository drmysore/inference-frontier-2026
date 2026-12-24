# Disaggregated KV-Cache Transfer & Layer-Wise Pipelining

> **Methodological Disclaimer:** All simulation tables below are **analytical simulation, not hardware measurement**, produced by `src/inference_frontier/kv_transfer.py` using `hw_sim.estimate_roofline` prefill compute times and first-order link, framing, chunking, hop, and FIFO pipeline equations. Published numbers cited in the literature sections come directly from their respective primary papers or repository documentation.

## 1. Technique Overview

Prefill-decode (PD) disaggregation separates compute-bound prompt processing from memory-bandwidth-bound token generation onto independent GPU pools (DistServe, Splitwise, Mooncake). Separating the pools eliminates continuous-batching interference between long prefills and decode TPOT SLOs, at the cost of migrating the prompt's KV cache from the prefill replica to the decode replica before decoding continues.

This module models five mechanisms that govern real transfer cost in **Mooncake**, **NIXL**, and **LMCache**-style pipelines:

1. **Fabric Bandwidth, Utilization & Framing:** Unidirectional raw link rate ($B_{\text{raw}}$, decimal GB/s = $10^9$ B/s) is discounted by sustained link utilization ($u \in (0, 1]$) and protocol header framing ($h \ge 0$):
   $$B_{\text{eff}} = \frac{B_{\text{raw}} \cdot u}{1 + h}$$
2. **Protocol & Per-Chunk Overhead:** Each transfer incurs a one-time handshake latency ($t_{\text{init}}$, e.g., QP/MR/metadata exchange) plus a per-chunk descriptor/CQE/sync latency ($t_{\text{chunk}}$) across $\lceil P_{\text{layer}} / S_{\text{chunk}} \rceil$ chunks per layer. Small blocks multiply software posting overhead dramatically even when aggregate payload bytes stay constant.
3. **Multi-Hop Staging:** Direct zero-copy GPU-to-GPU links (`nvlink`, GPUDirect RDMA `ib_400g` / `rocev2_100g`, P2P `pcie_gen5_x16`) traverse 1 hop. Host DDR5 staging traverses 2 symmetric PCIe Gen5 x16 store-and-forward hops (D2H → pinned DDR5 → H2D). Kernel-socket TCP (`tcp_25g`) traverses 3 asymmetric hops (PCIe D2H → 25 Gb/s TCP wire → PCIe H2D).
4. **KV Serialization / Compression:** Compares standard `FP16` (2 B/elem), `FP8` (1 B/elem + 2 B/128-elem scale metadata = +1.56%), and `MLA-FP8` (8× latent reduction matching DeepSeek-V3/V4 class architecture and `mla_kv.py`, stored in FP8). An optional `quantize_on_wire` path charges sender cast and receiver dequant HBM traffic (read 2 B + write 1 B = 3 B/elem at effective HBM bandwidth, pipelined per layer).
5. **Blocking vs. Layer-Wise Pipelining Overlap:**
   - **Blocking (end-of-prefill):** Handshake and KV migration start only after all $L$ layers finish prefill, exposing 100% of transfer time in TTFT ($T_{\text{TTFT}} = T_{\text{prefill}} + T_{\text{xfer}}$).
   - **Pipelined (layer-wise async, Splitwise §IV-C / Mooncake / NIXL):** Handshake begins at $t = 0$, and layer $i$ enters the multi-hop FIFO transfer pipeline immediately after its compute completes at $C_i = (i + 1) \cdot c$ (plus optional serialization $q_i$). Only latency past $T_{\text{prefill}}$ is exposed:
     $$T_{\text{exposed}} = \max\!\left(0,\; T_{\text{rx}, L-1} - T_{\text{prefill}}\right)$$
     For uniform single-hop transfers without serialization, if per-layer transfer $t_{\text{layer}} \le c$, $(L-1)/L$ of the transfer hides behind subsequent layers and only $t_{\text{layer}}$ (the tail layer) is exposed; if $t_{\text{layer}} > c$, the link saturates and $L \cdot t_{\text{layer}} - (L-1) \cdot c$ is exposed.

## 2. Key Findings from the Analytical Simulation

- **Pipelining collapses RDMA exposure to a single tail layer** on compute-heavy prefills: for `llama3_70b` `fp16` on `1x GB200` at 128K (`42,949.67 MB` = `40.00 GiB`), `ib_400g` blocking adds `991.77 ms` (`3.16%` of TTFT), whereas layer-wise pipelining hides `98.8%` (`79/80` layers), leaving `12.40 ms` (`0.04%` of TTFT). Even `rocev2_100g` drops from `4,271.76 ms` (`12.32%`) to `53.40 ms` (`0.18%`).
- **Faster prefill nodes shift the bottleneck to the fabric:** scaling `llama3_70b` `fp16` to an `8x GB200` TP=8 proxy (`tp_efficiency=0.85`) cuts prefill compute ~6.8×. At 4K context (`65.40 ms` prefill), `ib_400g` blocking becomes `32.68%` of TTFT (`31.74 ms`), though pipelining still hides `98.8%` (`0.40 ms`). By contrast, `rocev2_100g` saturates the link (`69.66 ms` exposed, `51.58%` of TTFT even when pipelined), and `tcp_25g` dominates TTFT (`530.58 ms` exposed, `89.03%`).
- **MLA + FP8 flips saturated links back into compute-hidden regimes:** on `deepseek_v4_1_flash_763b_a16b` (`8x GB200` proxy, 16K), `fp8` without MLA (`mla=1`, `2,078.80 MB`) saturates `ib_400g` (`7.65 ms` exposed, `15.61%` of TTFT) and severely stalls `rocev2_100g` (`167.21 ms` exposed, `80.18%`). With `mla_fp8` (`mla=8`, `259.85 MB`), both drop below per-layer compute (`0.11 ms` / `0.26%` on `ib_400g`; `0.44 ms` / `1.06%` on `rocev2_100g`).
- **Small chunking breaks 400 Gb/s link saturation:** for `llama3_70b` `fp16` at 128K (`536.87 MB/layer`) on `ib_400g`, `0.25 MB` chunks create `171,840` descriptor postings (`2,062.08 ms` overhead = `67.7%` of total transfer), exceeding pure wire time (`983.07 ms`) by >2×. Coalescing to `64 MB` cuts overhead share to `0.9%`.

## 3. Reproducible Benchmark Output

Command run on `x86_64` CPU-only VM (`Python 3.12.16`, `PyTorch 2.16.0+cpu`, `OMP_NUM_THREADS=1`):

```bash
OMP_NUM_THREADS=1 PYTHONPATH=src .venv/bin/python -c "from inference_frontier.kv_transfer import run_benchmark; print(run_benchmark())"
```

Verbatim output:

# Disaggregated KV-Cache Transfer Model (Analytical Simulation, Not Hardware Measurement)

> **Disclaimer:** Every value below is an **analytical simulation, not hardware measurement**,
> combining `hw_sim.estimate_roofline` prefill compute times with first-order protocol, chunking,
> framing, staging-hop, and layer-wise pipeline models.
> Payloads are reported in decimal MB (`1e6 bytes`); for `llama3_70b` FP16 at 128K (`131,072` tokens),
> `42,949.67 MB` equals `40.00 GiB`.

## 1. Transport Fabric Assumptions (Unidirectional per Link)

| Transport | Raw GB/s | Util | Header Frac | Eff GB/s | Handshake (µs) | Per-Chunk (µs/hop) | Max Chunk (MB) | Hops |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `nvlink` | 900.000 | 0.88 | 0.01 | 784.16 | 10 | 4 | 64 | 1 |
| `ib_400g` | 50.000 | 0.90 | 0.03 | 43.69 | 60 | 12 | 64 | 1 |
| `rocev2_100g` | 12.500 | 0.85 | 0.05 | 10.12 | 120 | 20 | 32 | 1 |
| `tcp_25g` | 3.125 | 0.78 | 0.06 | 2.30 | 350 | 45 | 8 | 3 (D2H/W/H2D) |
| `pcie_gen5_x16` | 64.000 | 0.82 | 0.04 | 50.46 | 25 | 8 | 64 | 1 |
| `host_ddr5_staging` | 64.000 | 0.70 | 0.04 | 43.08 | 180 | 18 | 32 | 2 |

## 2. Context-Length & Transport Sweep (`llama3_70b`, `fp16`, `1x gb200_nvl72_gpu`, `hbm_only`)

Blocking = transfer starts after prefill finishes. Pipelined = layer-wise async transfer overlapped with prefill compute.

| Ctx | KV Payload (MB) | Prefill (ms) | Transport | Block Xfer (ms) | Block Exposed (ms) | Block % TTFT | Pipe Exposed (ms) | Pipe % TTFT | Hidden % |
|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 4K | 1,342.18 | 444.70 | `nvlink` | 2.04 | 2.04 | 0.46% | 0.03 | 0.01% | 98.8% |
| 4K | 1,342.18 | 444.70 | `ib_400g` | 31.74 | 31.74 | 6.66% | 0.40 | 0.09% | 98.8% |
| 4K | 1,342.18 | 444.70 | `rocev2_100g` | 134.36 | 134.36 | 23.20% | 1.68 | 0.38% | 98.8% |
| 4K | 1,342.18 | 444.70 | `tcp_25g` | 595.51 | 595.51 | 57.25% | 156.02 | 25.97% | 73.8% |
| 4K | 1,342.18 | 444.70 | `pcie_gen5_x16` | 27.26 | 27.26 | 5.78% | 0.34 | 0.08% | 98.8% |
| 4K | 1,342.18 | 444.70 | `host_ddr5_staging` | 33.19 | 33.19 | 6.94% | 0.81 | 0.18% | 97.5% |
| 16K | 5,368.71 | 1,974.27 | `nvlink` | 7.50 | 7.50 | 0.38% | 0.09 | 0.00% | 98.8% |
| 16K | 5,368.71 | 1,974.27 | `ib_400g` | 124.86 | 124.86 | 5.95% | 1.56 | 0.08% | 98.8% |
| 16K | 5,368.71 | 1,974.27 | `rocev2_100g` | 535.47 | 535.47 | 21.34% | 6.69 | 0.34% | 98.8% |
| 16K | 5,368.71 | 1,974.27 | `tcp_25g` | 2,370.18 | 2,370.18 | 54.56% | 420.24 | 17.55% | 82.3% |
| 16K | 5,368.71 | 1,974.27 | `pcie_gen5_x16` | 107.70 | 107.70 | 5.17% | 1.35 | 0.07% | 98.8% |
| 16K | 5,368.71 | 1,974.27 | `host_ddr5_staging` | 130.74 | 130.74 | 6.21% | 3.22 | 0.16% | 97.5% |
| 64K | 21,474.84 | 11,024.58 | `nvlink` | 29.00 | 29.00 | 0.26% | 0.36 | 0.00% | 98.8% |
| 64K | 21,474.84 | 11,024.58 | `ib_400g` | 496.40 | 496.40 | 4.31% | 6.20 | 0.06% | 98.8% |
| 64K | 21,474.84 | 11,024.58 | `rocev2_100g` | 2,136.74 | 2,136.74 | 16.23% | 26.71 | 0.24% | 98.8% |
| 64K | 21,474.84 | 11,024.58 | `tcp_25g` | 9,472.46 | 9,472.46 | 46.21% | 129.18 | 1.16% | 98.6% |
| 64K | 21,474.84 | 11,024.58 | `pcie_gen5_x16` | 428.79 | 428.79 | 3.74% | 5.36 | 0.05% | 98.8% |
| 64K | 21,474.84 | 11,024.58 | `host_ddr5_staging` | 518.06 | 518.06 | 4.49% | 12.79 | 0.12% | 97.5% |
| 128K | 42,949.67 | 30,389.16 | `nvlink` | 57.66 | 57.66 | 0.19% | 0.72 | 0.00% | 98.8% |
| 128K | 42,949.67 | 30,389.16 | `ib_400g` | 991.77 | 991.77 | 3.16% | 12.40 | 0.04% | 98.8% |
| 128K | 42,949.67 | 30,389.16 | `rocev2_100g` | 4,271.76 | 4,271.76 | 12.32% | 53.40 | 0.18% | 98.8% |
| 128K | 42,949.67 | 30,389.16 | `tcp_25g` | 18,944.57 | 18,944.57 | 38.40% | 258.35 | 0.84% | 98.6% |
| 128K | 42,949.67 | 30,389.16 | `pcie_gen5_x16` | 856.92 | 856.92 | 2.74% | 10.71 | 0.04% | 98.8% |
| 128K | 42,949.67 | 30,389.16 | `host_ddr5_staging` | 1,034.48 | 1,034.48 | 3.29% | 25.54 | 0.08% | 97.5% |

## 3. Serialization / Quantization Sweep (`FP16` vs. `FP8` vs. `MLA-FP8` at 16K & 128K)

Note: `llama3_70b` is native GQA-8 (`mla=1`). `deepseek_v4_1_flash_763b_a16b` is modeled on an `8x GB200` node proxy (`tp_efficiency=0.85`, 1,536 GB HBM3e so FP8 weights fit without host offload); `fp8 (no MLA)` is a counterfactual `mla=1` ablation. `Cast+Dequant` reports total per-GPU HBM cast+dequant work (pipelined per layer). Wire-cast rows model FP16-resident prefill (`bf16` compute) cast to FP8 on the wire, which doubles prefill compute time relative to native FP8.

| Model / Node | Format | Ctx | KV Payload (MB) | Transport | Block Xfer (ms) | Block % TTFT | Pipe Exposed (ms) | Pipe % TTFT | Cast+Dequant (ms) |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|
| L3-70B (1x GB200) | FP16 | 16K | 5,368.71 | `ib_400g` | 124.86 | 5.95% | 1.56 | 0.08% | 0.00 |
| L3-70B (1x GB200) | FP8 native | 16K | 2,726.30 | `ib_400g` | 63.42 | 6.04% | 0.79 | 0.08% | 0.00 |
| L3-70B (1x GB200) | FP8 wire-cast | 16K | 2,726.30 | `ib_400g` | 63.45 | 3.11% | 0.82 | 0.04% | 2.52 |
| DSv4.1-763B (8x GB200*) | FP8 (no MLA, mla=1) | 16K | 2,078.80 | `ib_400g` | 48.37 | 53.92% | 7.65 | 15.61% | 0.00 |
| DSv4.1-763B (8x GB200*) | MLA-FP8 (mla=8) | 16K | 259.85 | `ib_400g` | 6.74 | 14.02% | 0.11 | 0.26% | 0.00 |
| DSv4.1-763B (8x GB200*) | MLA-FP8 wire-cast | 16K | 259.85 | `ib_400g` | 6.74 | 7.54% | 0.11 | 0.13% | 0.04 |
| L3-70B (1x GB200) | FP16 | 16K | 5,368.71 | `rocev2_100g` | 535.47 | 21.34% | 6.69 | 0.34% | 0.00 |
| L3-70B (1x GB200) | FP8 native | 16K | 2,726.30 | `rocev2_100g` | 272.74 | 21.65% | 3.41 | 0.34% | 0.00 |
| L3-70B (1x GB200) | FP8 wire-cast | 16K | 2,726.30 | `rocev2_100g` | 272.77 | 12.14% | 3.44 | 0.17% | 2.52 |
| DSv4.1-763B (8x GB200*) | FP8 (no MLA, mla=1) | 16K | 2,078.80 | `rocev2_100g` | 207.99 | 83.42% | 167.21 | 80.18% | 0.00 |
| DSv4.1-763B (8x GB200*) | MLA-FP8 (mla=8) | 16K | 259.85 | `rocev2_100g` | 27.02 | 39.52% | 0.44 | 1.06% | 0.00 |
| DSv4.1-763B (8x GB200*) | MLA-FP8 wire-cast | 16K | 259.85 | `rocev2_100g` | 27.02 | 24.63% | 0.44 | 0.53% | 0.04 |
| L3-70B (1x GB200) | FP16 | 16K | 5,368.71 | `tcp_25g` | 2,370.18 | 54.56% | 420.24 | 17.55% | 0.00 |
| L3-70B (1x GB200) | FP8 native | 16K | 2,726.30 | `tcp_25g` | 1,205.33 | 54.98% | 230.18 | 18.91% | 0.00 |
| L3-70B (1x GB200) | FP8 wire-cast | 16K | 2,726.30 | `tcp_25g` | 1,205.36 | 37.91% | 16.47 | 0.83% | 2.52 |
| DSv4.1-763B (8x GB200*) | FP8 (no MLA, mla=1) | 16K | 2,078.80 | `tcp_25g` | 919.48 | 95.70% | 878.46 | 95.51% | 0.00 |
| DSv4.1-763B (8x GB200*) | MLA-FP8 (mla=8) | 16K | 259.85 | `tcp_25g` | 116.27 | 73.77% | 75.26 | 64.54% | 0.00 |
| DSv4.1-763B (8x GB200*) | MLA-FP8 wire-cast | 16K | 259.85 | `tcp_25g` | 116.27 | 58.44% | 34.60 | 29.50% | 0.04 |
| L3-70B (1x GB200) | FP16 | 16K | 5,368.71 | `host_ddr5_staging` | 130.74 | 6.21% | 3.22 | 0.16% | 0.00 |
| L3-70B (1x GB200) | FP8 native | 16K | 2,726.30 | `host_ddr5_staging` | 67.18 | 6.37% | 1.65 | 0.17% | 0.00 |
| L3-70B (1x GB200) | FP8 wire-cast | 16K | 2,726.30 | `host_ddr5_staging` | 67.21 | 3.29% | 1.69 | 0.09% | 2.52 |
| DSv4.1-763B (8x GB200*) | FP8 (no MLA, mla=1) | 16K | 2,078.80 | `host_ddr5_staging` | 51.46 | 55.45% | 10.62 | 20.43% | 0.00 |
| DSv4.1-763B (8x GB200*) | MLA-FP8 (mla=8) | 16K | 259.85 | `host_ddr5_staging` | 7.43 | 15.23% | 0.23 | 0.56% | 0.00 |
| DSv4.1-763B (8x GB200*) | MLA-FP8 wire-cast | 16K | 259.85 | `host_ddr5_staging` | 7.43 | 8.24% | 0.23 | 0.28% | 0.04 |
| L3-70B (1x GB200) | FP16 | 128K | 42,949.67 | `ib_400g` | 991.77 | 3.16% | 12.40 | 0.04% | 0.00 |
| L3-70B (1x GB200) | FP8 native | 128K | 21,810.38 | `ib_400g` | 504.08 | 3.21% | 6.30 | 0.04% | 0.00 |
| L3-70B (1x GB200) | FP8 wire-cast | 128K | 21,810.38 | `ib_400g` | 504.33 | 1.63% | 6.55 | 0.02% | 20.13 |
| DSv4.1-763B (8x GB200*) | FP8 (no MLA, mla=1) | 128K | 16,630.42 | `ib_400g` | 384.37 | 26.86% | 6.30 | 0.60% | 0.00 |
| DSv4.1-763B (8x GB200*) | MLA-FP8 (mla=8) | 128K | 2,078.80 | `ib_400g` | 48.37 | 4.42% | 0.79 | 0.08% | 0.00 |
| DSv4.1-763B (8x GB200*) | MLA-FP8 wire-cast | 128K | 2,078.80 | `ib_400g` | 48.38 | 2.26% | 0.80 | 0.04% | 0.28 |
| L3-70B (1x GB200) | FP16 | 128K | 42,949.67 | `rocev2_100g` | 4,271.76 | 12.32% | 53.40 | 0.18% | 0.00 |
| L3-70B (1x GB200) | FP8 native | 128K | 21,810.38 | `rocev2_100g` | 2,169.90 | 12.50% | 27.12 | 0.18% | 0.00 |
| L3-70B (1x GB200) | FP8 wire-cast | 128K | 21,810.38 | `rocev2_100g` | 2,170.15 | 6.67% | 27.37 | 0.09% | 20.13 |
| DSv4.1-763B (8x GB200*) | FP8 (no MLA, mla=1) | 128K | 16,630.42 | `rocev2_100g` | 1,654.58 | 61.25% | 624.88 | 37.38% | 0.00 |
| DSv4.1-763B (8x GB200*) | MLA-FP8 (mla=8) | 128K | 2,078.80 | `rocev2_100g` | 207.99 | 16.58% | 3.41 | 0.32% | 0.00 |
| DSv4.1-763B (8x GB200*) | MLA-FP8 wire-cast | 128K | 2,078.80 | `rocev2_100g` | 208.00 | 9.04% | 3.41 | 0.16% | 0.28 |
| L3-70B (1x GB200) | FP16 | 128K | 42,949.67 | `tcp_25g` | 18,944.57 | 38.40% | 258.35 | 0.84% | 0.00 |
| L3-70B (1x GB200) | FP8 native | 128K | 21,810.38 | `tcp_25g` | 9,622.16 | 38.77% | 131.22 | 0.86% | 0.00 |
| L3-70B (1x GB200) | FP8 wire-cast | 128K | 21,810.38 | `tcp_25g` | 9,622.41 | 24.05% | 131.47 | 0.43% | 20.13 |
| DSv4.1-763B (8x GB200*) | FP8 (no MLA, mla=1) | 128K | 16,630.42 | `tcp_25g` | 7,339.61 | 87.52% | 6,309.69 | 85.77% | 0.00 |
| DSv4.1-763B (8x GB200*) | MLA-FP8 (mla=8) | 128K | 2,078.80 | `tcp_25g` | 919.48 | 46.76% | 16.44 | 1.55% | 0.00 |
| DSv4.1-763B (8x GB200*) | MLA-FP8 wire-cast | 128K | 2,078.80 | `tcp_25g` | 919.48 | 30.52% | 16.44 | 0.78% | 0.28 |
| L3-70B (1x GB200) | FP16 | 128K | 42,949.67 | `host_ddr5_staging` | 1,034.48 | 3.29% | 25.54 | 0.08% | 0.00 |
| L3-70B (1x GB200) | FP8 native | 128K | 21,810.38 | `host_ddr5_staging` | 525.94 | 3.35% | 12.98 | 0.09% | 0.00 |
| L3-70B (1x GB200) | FP8 wire-cast | 128K | 21,810.38 | `host_ddr5_staging` | 526.19 | 1.70% | 13.23 | 0.04% | 20.13 |
| DSv4.1-763B (8x GB200*) | FP8 (no MLA, mla=1) | 128K | 16,630.42 | `host_ddr5_staging` | 402.62 | 27.78% | 12.98 | 1.23% | 0.00 |
| DSv4.1-763B (8x GB200*) | MLA-FP8 (mla=8) | 128K | 2,078.80 | `host_ddr5_staging` | 51.46 | 4.69% | 1.65 | 0.16% | 0.00 |
| DSv4.1-763B (8x GB200*) | MLA-FP8 wire-cast | 128K | 2,078.80 | `host_ddr5_staging` | 51.47 | 2.40% | 1.66 | 0.08% | 0.28 |

## 4. Multi-GPU Prefill Node Sensitivity (`llama3_70b`, `fp16`, `8x GB200`, `tp_efficiency=0.85`)

Faster TP=8 prefill shrinks compute time per layer (~6.8x), exposing slow fabrics and highlighting layer-wise pipelining gains.

| Ctx | KV Payload (MB) | Prefill (ms) | Transport | Block Xfer (ms) | Block Exposed (ms) | Block % TTFT | Pipe Exposed (ms) | Pipe % TTFT | Hidden % |
|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 4K | 1,342.18 | 65.40 | `nvlink` | 2.04 | 2.04 | 3.03% | 0.03 | 0.04% | 98.8% |
| 4K | 1,342.18 | 65.40 | `ib_400g` | 31.74 | 31.74 | 32.68% | 0.40 | 0.60% | 98.8% |
| 4K | 1,342.18 | 65.40 | `rocev2_100g` | 134.36 | 134.36 | 67.26% | 69.66 | 51.58% | 48.2% |
| 4K | 1,342.18 | 65.40 | `tcp_25g` | 595.51 | 595.51 | 90.11% | 530.58 | 89.03% | 10.9% |
| 4K | 1,342.18 | 65.40 | `pcie_gen5_x16` | 27.26 | 27.26 | 29.42% | 0.34 | 0.52% | 98.8% |
| 4K | 1,342.18 | 65.40 | `host_ddr5_staging` | 33.19 | 33.19 | 33.66% | 0.81 | 1.23% | 97.5% |
| 16K | 5,368.71 | 290.33 | `nvlink` | 7.50 | 7.50 | 2.52% | 0.09 | 0.03% | 98.8% |
| 16K | 5,368.71 | 290.33 | `ib_400g` | 124.86 | 124.86 | 30.07% | 1.56 | 0.53% | 98.8% |
| 16K | 5,368.71 | 290.33 | `rocev2_100g` | 535.47 | 535.47 | 64.84% | 248.65 | 46.13% | 53.6% |
| 16K | 5,368.71 | 290.33 | `tcp_25g` | 2,370.18 | 2,370.18 | 89.09% | 2,083.13 | 87.77% | 12.1% |
| 16K | 5,368.71 | 290.33 | `pcie_gen5_x16` | 107.70 | 107.70 | 27.06% | 1.35 | 0.46% | 98.8% |
| 16K | 5,368.71 | 290.33 | `host_ddr5_staging` | 130.74 | 130.74 | 31.05% | 3.22 | 1.10% | 97.5% |
| 64K | 21,474.84 | 1,621.26 | `nvlink` | 29.00 | 29.00 | 1.76% | 0.36 | 0.02% | 98.8% |
| 64K | 21,474.84 | 1,621.26 | `ib_400g` | 496.40 | 496.40 | 23.44% | 6.20 | 0.38% | 98.8% |
| 64K | 21,474.84 | 1,621.26 | `rocev2_100g` | 2,136.74 | 2,136.74 | 56.86% | 535.62 | 24.83% | 74.9% |
| 64K | 21,474.84 | 1,621.26 | `tcp_25g` | 9,472.46 | 9,472.46 | 85.39% | 7,871.12 | 82.92% | 16.9% |
| 64K | 21,474.84 | 1,621.26 | `pcie_gen5_x16` | 428.79 | 428.79 | 20.92% | 5.36 | 0.33% | 98.8% |
| 64K | 21,474.84 | 1,621.26 | `host_ddr5_staging` | 518.06 | 518.06 | 24.22% | 12.79 | 0.78% | 97.5% |
| 128K | 42,949.67 | 4,468.99 | `nvlink` | 57.66 | 57.66 | 1.27% | 0.72 | 0.02% | 98.8% |
| 128K | 42,949.67 | 4,468.99 | `ib_400g` | 991.77 | 991.77 | 18.16% | 12.40 | 0.28% | 98.8% |
| 128K | 42,949.67 | 4,468.99 | `rocev2_100g` | 4,271.76 | 4,271.76 | 48.87% | 53.40 | 1.18% | 98.8% |
| 128K | 42,949.67 | 4,468.99 | `tcp_25g` | 18,944.57 | 18,944.57 | 80.91% | 14,531.09 | 76.48% | 23.3% |
| 128K | 42,949.67 | 4,468.99 | `pcie_gen5_x16` | 856.92 | 856.92 | 16.09% | 10.71 | 0.24% | 98.8% |
| 128K | 42,949.67 | 4,468.99 | `host_ddr5_staging` | 1,034.48 | 1,034.48 | 18.80% | 25.54 | 0.57% | 97.5% |

## 5. Per-Layer Chunking & Protocol Overhead (`llama3_70b`, `fp16`, `128K`, blocking)

Layer payload is `536.87 MB` (`512 MiB`). Small chunk/block sizes multiply descriptor/posting overhead.

| Transport | Chunk (MB) | Chunks/Layer | Total Chunks | Wire (ms) | Chunk Overhead (ms) | Total Xfer (ms) | Overhead Share |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ib_400g` | 0.25 | 2,148 | 171,840 | 983.07 | 2,062.08 | 3,045.21 | 67.7% |
| `ib_400g` | 1.00 | 537 | 42,960 | 983.07 | 515.52 | 1,498.65 | 34.4% |
| `ib_400g` | 8.00 | 68 | 5,440 | 983.07 | 65.28 | 1,048.41 | 6.2% |
| `ib_400g` | 64.00 | 9 | 720 | 983.07 | 8.64 | 991.77 | 0.9% |
| `ib_400g` | 537.00 | 1 | 80 | 983.07 | 0.96 | 984.09 | 0.1% |
| `rocev2_100g` | 0.25 | 2,148 | 171,840 | 4,244.44 | 3,436.80 | 7,681.36 | 44.7% |
| `rocev2_100g` | 1.00 | 537 | 42,960 | 4,244.44 | 859.20 | 5,103.76 | 16.8% |
| `rocev2_100g` | 8.00 | 68 | 5,440 | 4,244.44 | 108.80 | 4,353.36 | 2.5% |
| `rocev2_100g` | 64.00 | 9 | 720 | 4,244.44 | 14.40 | 4,258.96 | 0.3% |
| `rocev2_100g` | 537.00 | 1 | 80 | 4,244.44 | 1.60 | 4,246.16 | 0.0% |

## 4. Cost & Infrastructure Implications

No speculative cloud instance pricing is assumed here; cost trade-offs follow directly from exposed idle ratios in our simulation and published disaggregation results:

- **When disaggregation pays off vs. fabric capex:** DistServe reports up to 7.4× higher request rate or 12.6× tighter SLOs (>90% attainment) over colocated serving, Splitwise reports 1.4× throughput at 20% lower cost (or 2.35× at equal cost and power) by pairing compute-dense prefill hardware with memory/cost-optimized decode hardware, and Mooncake reports handling 75% more requests in production on Kimi (up to 525% in simulated long-context scenarios). However, those savings evaporate if prefill/decode pools stall waiting on an undersized network: on `8x GB200` `llama3_70b` `fp16` at 4K–16K, `tcp_25g` leaves prefill/decode handoff stalled for `87.77%–89.03%` of TTFT even with layer-wise pipelining, wasting the reserved GPU slots.
- **RDMA + coalesced chunks dominate ROI over naive NIC upgrades:** Moving from `tcp_25g` (`2.30 GB/s` effective) to single-rail `ib_400g` (`43.69 GB/s` effective) with layer-wise pipelining cuts exposed transfer at 128K (`8x GB200`) from `14,531.09 ms` (`76.48%`) to `12.40 ms` (`0.28%`). At the same time, Section 5 shows that uncoalesced `0.25 MB` blocks give away two-thirds of a 400 Gb/s link's wall-clock transfer time to descriptor posting overhead—consistent with `llm-d`'s June 2026 `nixlbench` findings that per-block posting latency caps Mooncake's NIXL plugin around ~84% (~38–42 GB/s) on 400 Gb/s IB versus ~99% (~49.5 GB/s) for UCX/UCCL.
- **Model-level KV compression substitutes for network bandwidth:** Combining MLA (8× latent compression) and native FP8 slashes payload 16× vs. FP16 without MLA, letting a 100 Gb/s RoCEv2 fabric sustain `deepseek_v4_1_flash_763b_a16b` (`8x GB200`) at 16K–128K with `<1.1%` pipelined TTFT overhead (`0.44 ms` / `3.41 ms`)—reducing pressure to over-provision multi-rail 400 Gb/s fabrics strictly for KV migration.
- **Host DRAM staging as a low-capex reuse tier:** `host_ddr5_staging` preserves `97.5%` overlap efficiency on compute-bound `llama3_70b` prefills (`0.81–25.54 ms` exposed across 4K–128K on `1x GB200`), explaining why LMCache and Mooncake Store monetize otherwise idle cluster DRAM/SSD capacity to skip repeated prefill computation rather than paying solely for higher GPU HBM capacity.

## 5. Cited Sources

1. Ruoyu Qin, Zheming Li, Weiran He, Jialei Cui, Feng Ren, Mingxing Zhang, Yongwei Wu, Weimin Zheng, and Xinran Xu. *Mooncake: Trading More Storage for Less Computation — A KVCache-centric Architecture for Serving LLM Chatbot.* USENIX FAST 2025 (Best Paper), [arXiv:2407.00079](https://arxiv.org/abs/2407.00079); repository [kvcache-ai/Mooncake](https://github.com/kvcache-ai/Mooncake) (README reports 87 GB/s on 4×200 Gb/s RoCE and 190 GB/s on 8×400 Gb/s RoCE for 40 GB / 128K Llama-3 70B KV cache, 2.4× and 4.6× faster than TCP).
2. Yinmin Zhong, Shengyu Liu, Junda Chen, Jianbo Hu, Yibo Zhu, Xuanzhe Liu, Xin Jin, and Hao Zhang. *DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving.* USENIX OSDI 2024, [arXiv:2401.09670](https://arxiv.org/abs/2401.09670).
3. Pratyush Patel, Esha Choukse, Chaojie Zhang, Aashaka Shah, Íñigo Goiri, Saeed Maleki, and Ricardo Bianchini. *Splitwise: Efficient Generative LLM Inference Using Phase Splitting.* ACM/IEEE ISCA 2024, [arXiv:2311.18677](https://arxiv.org/abs/2311.18677) (layer-wise KV-cache transfer overlap, §IV-C).
4. NVIDIA. *NVIDIA Inference Xfer Library (NIXL).* [ai-dynamo/nixl](https://github.com/ai-dynamo/nixl) (Apache-2.0); `llm-d` evaluation, *Networking for Distributed Inference in llm-d* (June 23, 2026), [llm-d.ai/blog/networking-for-distributed-inference-llm-d](https://llm-d.ai/blog/networking-for-distributed-inference-llm-d).
5. Yihua Cheng, Yuhan Liu, Jiayi Yao, Yuwei An, Xiaokun Chen, Shaoting Feng, Yuyang Huang, Samuel Shen, Kuntai Du, and Junchen Jiang. *LMCache: An Efficient KV Cache Layer for Enterprise-Scale LLM Inference.* [arXiv:2510.09665](https://arxiv.org/abs/2510.09665); repository [LMCache/LMCache](https://github.com/LMCache/LMCache) (also cites CacheGen, SIGCOMM 2024, and CacheBlend, EuroSys 2025).
6. Internal reference modules: `src/inference_frontier/hw_sim.py` (`MODEL_PRESETS`, `HARDWARE_PRESETS`, `estimate_roofline`) and `src/inference_frontier/mla_kv.py` (MLA latent KV compression).
