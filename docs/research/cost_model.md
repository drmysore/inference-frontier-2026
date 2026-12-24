# Analytical Cost-per-Token & Energy Model (`cost_model.py`)

> **Disclaimer:** Every throughput, cost (`$/1M tokens`), and energy (`J/token`) number in this document is an **analytical simulation, not hardware measurement**. Throughput and memory-tier behavior reuse [`hw_sim.estimate_roofline`](../../src/inference_frontier/hw_sim.py) without modification; cloud pricing and TDP values are sourced from published pages cited below (secondary estimates are explicitly marked approximate).

## 1. Methodology & Equations

The model in [`src/inference_frontier/cost_model.py`](../../src/inference_frontier/cost_model.py) evaluates prefill (input) and decode (output) economics separately across **10 accelerators**: the 5 existing presets in `hw_sim.HARDWARE_PRESETS` (`gb200_nvl72_gpu`, `mi355x`, `h200`, `m4_max_128gb`, `consumer_rtx_12gb_nvme`) plus 5 newly modeled inference tiers (`rtx_a6000_48gb`, `nvidia_l4_24gb`, `nvidia_t4_16gb`, `tpu_v5e`, `tpu_v6e`).

Given `RooflineResult` from `hw_sim.estimate_roofline(...)` (which already applies `COMPUTE_EFFICIENCY = 0.60`, `MEMORY_EFFICIENCY = 0.80`, contention penalties, and tiered harmonic bandwidth on HBM overflow):

- **Sustained serving throughput** (billing duty-cycle / MFU multiplier $u \in (0, 1]$, default $u = 0.50$):
  $$\text{prefill\_tok\_s} = \frac{B \cdot L}{\text{ttft\_ms} / 1000} \cdot u, \qquad \text{decode\_tok\_s} = \frac{B \cdot 1000}{\text{tpot\_ms}} \cdot u$$
  Combining `hw_sim` kernel efficiencies with $u = 0.50$ yields effective sustained utilization of 30% peak compute and 40% peak HBM bandwidth.
- **Cost per 1M tokens** at hourly rental price $C$ (`cloud_usd_per_hr`, overridable) and prefix cache hit rate $p \in [0, 1]$:
  $$\text{input\_usd\_per\_1m} = \frac{(C / 3600) \cdot 10^6}{\text{prefill\_tok\_s}} \cdot (1 - p), \qquad \text{output\_usd\_per\_1m} = \frac{(C / 3600) \cdot 10^6}{\text{decode\_tok\_s}}$$
  $$\text{blended\_usd\_per\_1m} = \frac{r}{r + 1}\cdot\text{input\_usd\_per\_1m} + \frac{1}{r + 1}\cdot\text{output\_usd\_per\_1m}$$
  where $r =$ `input_output_ratio` (default $3.0$, i.e., 75% input / 25% output).
- **Nameplate TDP-envelope energy per token** (`J/token = W / (tok/s)`):
  $$\text{energy\_j\_per\_input\_token} = \frac{P_{\text{TDP}}}{\text{prefill\_tok\_s}} \cdot (1 - p), \qquad \text{energy\_j\_per\_output\_token} = \frac{P_{\text{TDP}}}{\text{decode\_tok\_s}}$$

**Key modeling caveats:**
1. Prefix caching skips prompt prefill compute/energy (`1 - p`) with zero lookup/reload overhead (lower bound at very high hit rates); decode still reads the full `seq_len` KV cache.
2. Energy uses nameplate accelerator TDP without PUE (~1.1–1.4×) or host CPU/NIC overhead (+15–30%), while real runtime GPU power is typically 70–90% of TDP (e.g., Dell measured 943–1,256 W vs. 1,400 W TDP on MI355X).
3. `hw_sim.HardwareSpec` has no native `INT8` slot: NVIDIA T4, RTX A6000, TPU v5e, and TPU v6e publish INT8 TOPS rather than FP8 TFLOPS, so `fp8_tflops=None` triggers explicit BF16 compute fallback for `precision="fp8"`. T4's 65 TFLOPS FP16 Tensor Core rate is mapped into the `bf16_tflops` slot (Turing lacks native BF16).

## 2. Cited Hardware Pricing, Specs & TDP Sources

All snapshots verified **2026-12-24**. Representative defaults favor single-node neocloud/GCP on-demand list rates where published; callers can override `cloud_usd_per_hr` and `tdp_watts`.

| Key | Memory / BW | Default $/hr | Published $/hr Range | TDP (W) | INT8 TOPS | Primary Pricing & TDP / Spec Sources |
|---|---|---:|---|---:|---:|---|
| `gb200_nvl72_gpu` | 192 GB / 8,000 GB/s | $6.690 | $3.50–$16.11 (B200) | ~1,000* | — | Lambda B200 SXM6 [gpusmith](https://gpusmith.com/articles/en/nvidia-data-center-gpu-pricing-guide) (2026-07-14); B200 TDP [Thunder Compute](https://www.thundercompute.com/blog/nvidia-h200-pricing) (2026-12-18). *Full GB200 NVL72 rack: 120–130 kW / 72 GPUs (~1,667–1,806 W/GPU) & $10.50–$27.00/hr.* |
| `mi355x` | 288 GB / 8,000 GB/s | $5.990 | $3.56–$8.60 | 1,400 | — | Daytona [Coloprice](https://coloprice.com/gpu/) (2026-12-11), Oracle $8.60 [ComputePrices](https://computeprices.com/providers/oracle/gpus/mi355x) (2026-12-20); TDP & runtime power [Dell InfoHub](https://www.dell.com/en-us/infohub/articles/the-tco-titan-mi355x-vs-mi300x-on-dell-poweredge-tm-servers-with-amd-instinct-tm-gpus) (2026-10-20). |
| `h200` | 141 GB / 4,800 GB/s | $4.390 | $3.82–$10.85 | 700 | — | RunPod $4.31–$4.39 [Jarvislabs](https://jarvislabs.ai/blog/h200-price) (2026-10); SXM TDP & AWS/Azure rates [Thunder Compute](https://www.thundercompute.com/blog/nvidia-h200-pricing) (2026-12-18). |
| `m4_max_128gb` | 128 GB / 546 GB/s | $0.645 | $0.548–$6.25 | ~92* | 38 (NPU) | Macyou dedicated $471/mo ÷ 730 hr ($400/mo promo; AWS EC2 Mac $4,563/mo) [Macyou](https://macyou.co/blog/aws-ec2-mac-pricing-explained) (2026-09-10); *approx. SoC TDP* [MadeByAgents](https://www.madebyagents.com/hardware/apple-m4-max-40-core-gpu) (2026-12-24). |
| `consumer_rtx_12gb_nvme` | 12 GB / 504 GB/s | $0.124 | $0.096–$0.222 | 200 | — | RTX 4070 Vast.ai community listings & 200 W TDP [gpu-cli.sh](https://gpu-cli.sh/rent/rtx_4070) (2026-12-24). Unmanaged host; excludes enterprise SLA. |
| `rtx_a6000_48gb` | 48 GB / 768 GB/s | $0.690 | $0.50–$1.89 | 300 | 309.7 | RunPod Secure Cloud [RunPod](https://www.runpod.io/pricing) (2026-12-15); 300 W TDP [NVIDIA Datasheet](https://www.nvidia.com/content/dam/en-zz/Solutions/design-visualization/quadro-product-literature/proviz-print-nvidia-rtx-a6000-datasheet-us-nvidia-1454980-r9-web%20(1).pdf) (2021-01); 154.8 TFLOPS dense [QuantaCloud](https://quantacloud.net/compare/rtx-a6000-vs-rtx-5090) (2026-12-03). |
| `nvidia_l4_24gb` | 24 GB / 300 GB/s | $0.707 | $0.39–$0.805 | 72 | 242.5 | GCP `g2-standard-4` [Spheron](https://www.spheron.network/blog/nvidia-l4-vs-l40s-cheapest-gpu-inference-2026/) (2026-07-13); specs & 72 W TDP [Lenovo ThinkSystem](https://lenovopress.lenovo.com/lp1717-thinksystem-nvidia-l4-24gb-pcie-gen4-passive-gpu) (2026-12-24). |
| `nvidia_t4_16gb` | 16 GB / 300 GB/s | $0.526 | $0.35–$0.64 | 70 | 130.0 | AWS `g4dn.xlarge` [Spheron](https://www.spheron.network/blog/nvidia-a10g-vs-t4-cheapest-gpu-for-small-model-inference-2026/) (2026-07-31); specs & 70 W max power [PNY](https://www.pny.com/nvidia-tesla-t4) (2026-12-24). |
| `tpu_v5e` | 16 GiB / 819 GB/s | $1.200 | $0.60–$1.20 | ~200* | 393.0 | GCP list [Thunder Compute](https://www.thundercompute.com/blog/tpu-vs-gpu-for-ai) (2026-12-24); specs [Google Cloud Docs](https://docs.cloud.google.com/tpu/docs/v5e) (2026-12-17); *approx. TDP (unpublished by Google)* [Massed Compute](https://massedcompute.com/faq-answers/?question=What%20is%20the%20power%20efficiency%20of%20Google's%20TPUs%20in%20terms%20of%20FLOPS%20per%20watt?) (2026-12-24). |
| `tpu_v6e` | 32 GB* / 1,638 GB/s | $2.700 | $1.22–$3.24 | ~300* | 1,836.0 | GCP `us-east1` list [Safeguard.sh](https://safeguard.sh/resources/blog/how-to-estimate-ai-training-and-inference-cost-for-any-model-and-chip-formulas-and-a-python-calculator) (2026-10-25); specs (*31.25 GiB allocatable*) [Google Cloud Docs](https://docs.cloud.google.com/tpu/docs/v6e) (2026-12-18); *approx. TDP* [Thunder Compute](https://www.thundercompute.com/blog/tpu-vs-gpu-for-ai) (2026-12-24). |

## 3. Analytical Benchmark Results

Generated by:
```bash
OMP_NUM_THREADS=1 PYTHONPATH=src .venv/bin/python -c "from inference_frontier.cost_model import run_benchmark; print(run_benchmark())"
```

### 3.1 Hardware Sweep — Qwen3 32B (FP4, B=32, L=4096, 0% prefix hit, u=0.50)

| Hardware | $/hr | TDP (W) | Fit HBM | Tier | Pre tok/s | Dec tok/s | In $/1M | Out $/1M | Blend 3:1 $/1M | In J/tok | Out J/tok |
|---|---:|---:|:---:|---|---:|---:|---:|---:|---:|---:|---:|
| `gb200_nvl72_gpu` | $6.690 | ~1000 | Yes | `hbm_only` | 26,990 | 1,962.2 | $0.0689 | $0.9471 | $0.2884 | 0.0371 | 0.510 |
| `mi355x` | $5.990 | 1400 | Yes | `hbm_only` | 29,989 | 1,962.2 | $0.0555 | $0.8480 | $0.2536 | 0.0467 | 0.713 |
| `h200` | $4.390 | 700 | Yes | `hbm_only` | 5,935 | 1,177.3 | $0.2055 | $1.036 | $0.4131 | 0.118 | 0.595 |
| `m4_max_128gb` | $0.645 | ~92 | Yes | `hbm_only` | 162 | 122.9 | $1.107 | $1.458 | $1.195 | 0.568 | 0.748 |
| `consumer_rtx_12gb_nvme` | $0.124 | 200 | No* | `hbm_plus_ram` | 348 | 31.3 | $0.0988 | $1.097 | $0.3484 | 0.575 | 6.387 |
| `rtx_a6000_48gb` | $0.690 | 300 | Yes | `hbm_only` | 464 | 188.4 | $0.4129 | $1.018 | $0.5640 | 0.646 | 1.593 |
| `nvidia_l4_24gb` | $0.707 | 72 | No* | `hbm_plus_ram` | 727 | 56.2 | $0.2700 | $3.494 | $1.076 | 0.0990 | 1.281 |
| `nvidia_t4_16gb` | $0.526 | 70 | No* | `hbm_plus_ram` | 195 | 24.2 | $0.7496 | $6.039 | $2.072 | 0.359 | 2.893 |
| `tpu_v5e` | $1.200 | ~200 | No* | `hbm_plus_ram` | 591 | 18.2 | $0.5642 | $18.322 | $5.004 | 0.339 | 10.99 |
| `tpu_v6e` | $2.700 | ~300 | Yes | `hbm_only` | 2,753 | 401.8 | $0.2724 | $1.867 | $0.6710 | 0.109 | 0.747 |

### 3.2 Quantization Sweep — Llama-3 70B (B=32, L=4096, 0% prefix hit, u=0.50)

| Hardware | Prec | Comp | Fit HBM | Pre tok/s | Dec tok/s | In $/1M | Out $/1M | Blend 3:1 $/1M | Out J/tok |
|---|---|---|:---:|---:|---:|---:|---:|---:|---:|
| `gb200_nvl72_gpu` | `bf16` | `bf16` | Yes | 3,144 | 288.1 | $0.5912 | $6.450 | $2.056 | 3.471 |
| `gb200_nvl72_gpu` | `fp8` | `fp8` | Yes | 6,287 | 576.2 | $0.2956 | $3.225 | $1.028 | 1.735 |
| `gb200_nvl72_gpu` | `fp4` | `fp4` | Yes | 12,574 | 1,051.7 | $0.1478 | $1.767 | $0.5526 | 0.951 |
| `mi355x` | `bf16` | `bf16` | Yes | 3,493 | 288.1 | $0.4764 | $5.775 | $1.801 | 4.859 |
| `mi355x` | `fp8` | `fp8` | Yes | 6,986 | 576.2 | $0.2382 | $2.888 | $0.9005 | 2.430 |
| `mi355x` | `fp4` | `fp4` | Yes | 13,971 | 1,051.7 | $0.1191 | $1.582 | $0.4849 | 1.331 |
| `h200` | `bf16` | `bf16` | No* | 1,382 | 46.4 | $0.8825 | $26.280 | $7.232 | 15.09 |
| `h200` | `fp8` | `fp8` | Yes | 2,765 | 345.7 | $0.4410 | $3.527 | $1.213 | 2.025 |
| `h200` | `fp4` | `fp8 (fb)` | Yes | 2,765 | 631.0 | $0.4410 | $1.933 | $0.8139 | 1.109 |
| `m4_max_128gb` | `bf16` | `bf16` | No* | 75 | 0.8 | $2.376 | $223.1 | $57.557 | 114.52 |
| `m4_max_128gb` | `fp8` | `bf16 (fb)` | Yes | 75 | 39.3 | $2.376 | $4.557 | $2.921 | 2.339 |
| `m4_max_128gb` | `fp4` | `bf16 (fb)` | Yes | 75 | 57.3 | $2.376 | $3.130 | $2.564 | 1.606 |
| `rtx_a6000_48gb` | `bf16` | `bf16` | No* | 216 | 2.3 | $0.8862 | $81.692 | $21.088 | 127.87 |
| `rtx_a6000_48gb` | `fp8` | `bf16 (fb)` | No* | 216 | 10.8 | $0.8862 | $17.728 | $5.097 | 27.75 |
| `rtx_a6000_48gb` | `fp4` | `bf16 (fb)` | No* | 216 | 71.2 | $0.8862 | $2.691 | $1.337 | 4.212 |
| `tpu_v6e` | `bf16` | `bf16` | No* | 1,283 | 2.8 | $0.5848 | $271.1 | $68.202 | 108.42 |
| `tpu_v6e` | `fp8` | `bf16 (fb)` | No* | 1,283 | 6.9 | $0.5848 | $108.4 | $27.528 | 43.34 |
| `tpu_v6e` | `fp4` | `bf16 (fb)` | No* | 1,283 | 21.5 | $0.5848 | $34.810 | $9.141 | 13.92 |

### 3.3 Prefix Hit Rate Sweep — Llama-3 70B (FP8, B=32, L=8192, u=0.50)

| Hardware | Prefix Hit | In $/1M | Out $/1M | Blend 3:1 $/1M | In J/tok | Out J/tok |
|---|---:|---:|---:|---:|---:|---:|
| `gb200_nvl72_gpu` | 0% | $0.3064 | $3.977 | $1.224 | 0.165 | 2.140 |
| `gb200_nvl72_gpu` | 50% | $0.1532 | $3.977 | $1.109 | 0.0824 | 2.140 |
| `gb200_nvl72_gpu` | 80% | $0.0613 | $3.977 | $1.040 | 0.0330 | 2.140 |
| `gb200_nvl72_gpu` | 90% | $0.0306 | $3.977 | $1.017 | 0.0165 | 2.140 |
| `gb200_nvl72_gpu` | 95% | $0.0153 | $3.977 | $1.006 | 0.0082 | 2.140 |
| `mi355x` | 0% | $0.2469 | $3.561 | $1.075 | 0.208 | 2.996 |
| `mi355x` | 50% | $0.1235 | $3.561 | $0.9828 | 0.104 | 2.996 |
| `mi355x` | 80% | $0.0494 | $3.561 | $0.9273 | 0.0415 | 2.996 |
| `mi355x` | 90% | $0.0247 | $3.561 | $0.9088 | 0.0208 | 2.996 |
| `mi355x` | 95% | $0.0123 | $3.561 | $0.8995 | 0.0104 | 2.996 |
| `h200` | 0% | $0.4572 | $4.350 | $1.430 | 0.262 | 2.497 |
| `h200` | 50% | $0.2286 | $4.350 | $1.259 | 0.131 | 2.497 |
| `h200` | 80% | $0.0914 | $4.350 | $1.156 | 0.0525 | 2.497 |
| `h200` | 90% | $0.0457 | $4.350 | $1.122 | 0.0262 | 2.497 |
| `h200` | 95% | $0.0229 | $4.350 | $1.105 | 0.0131 | 2.497 |

### 3.4 Batch Size & Speculative Decoding — GB200 Llama-3 70B (FP8, L=4096, u=0.50)

| Batch | Spec Speedup | Dec tok/s | TPOT (ms) | Out $/1M | Blend 3:1 $/1M | Out J/tok |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.0x | 44.9 | 11.14 | $41.389 | $10.499 | 22.27 |
| 1 | 3.0x | 134.7 | 3.71 | $13.796 | $3.600 | 7.424 |
| 8 | 1.0x | 278.5 | 14.36 | $6.673 | $1.835 | 3.591 |
| 8 | 3.0x | 835.5 | 4.79 | $2.224 | $0.7233 | 1.197 |
| 32 | 1.0x | 576.2 | 27.77 | $3.225 | $1.028 | 1.735 |
| 32 | 3.0x | 1,728.7 | 9.26 | $1.075 | $0.4904 | 0.578 |
| 128 | 1.0x | 1,046.9 | 61.13 | $1.775 | $0.6859 | 0.955 |
| 128 | 3.0x | 3,140.7 | 20.38 | $0.5917 | $0.3900 | 0.318 |

*`No*` denotes HBM/VRAM overflow triggering tiered host-RAM or SSD offload in `hw_sim`.*

## 4. Cost-Optimization Insights

1. **Avoid the HBM overflow cliff at all costs.** Moving Llama-3 70B on H200 from BF16 (barely overflowing 141 GB HBM) to FP8 cuts output cost **7.5×** (`$26.280` → `$3.527/1M`) and energy **7.5×** (`15.09` → `2.025 J/tok`). Similarly, `nvidia_l4_24gb` fits Qwen3-32B FP4 at `B=1` (~18.7 GB), but KV cache pushes `B=32, L=4096` to ~27.0 GB, triggering RAM spill (`$3.494/1M` out vs. `$1.018` on `rtx_a6000_48gb` in-VRAM).
2. **Weight-only quantization pays off even without native FP8/FP4 Tensor Cores.** On `rtx_a6000_48gb`, `m4_max_128gb`, and `tpu_v6e`, prefill throughput is flat across `bf16`/`fp8`/`fp4` (compute fallback to `bf16`), yet FP4 cuts Llama-3 70B decode cost by **30.4×** on A6000 (`$81.692` → `$2.691/1M`) and **71.3×** on M4 Max (`$223.1` → `$3.130/1M`, eliminating SSD spill).
3. **Output tokens dominate 3:1 blended cost; prefix caching shines on input-heavy workloads.** At `L=8192` on GB200 FP8, uncached input costs `$0.3064/1M` while output costs `$3.977/1M` (**13.0×** higher). A 95% prefix hit cuts input cost and energy **20×** (`$0.0153/1M`, `0.0082 J/tok`), reducing 3:1 blended cost by **17.8%** (`$1.224` → `$1.006/1M`) — savings compound steeply in RAG/agentic traffic with 20:1+ input:output ratios.
4. **Co-optimize batching and speculative decoding for SLA-constrained cost.** On GB200 Llama-3 70B FP8, ideal `3.0×` speculative decoding at `B=32` (`$1.075/1M out`, `9.26 ms` TPOT) is **39% cheaper and 6.6× faster per stream** than unspeculated `B=128` (`$1.775/1M out`, `61.13 ms` TPOT). Real high-batch deployments see sub-linear `spec_speedup` as verification turns compute-bound.
5. **Cloud `$/1M` and energy `J/token` can diverge sharply.** `consumer_rtx_12gb_nvme` looks competitive on output `$/1M` (`$1.097` vs. `$1.036` on H200) solely due to its `$0.124/hr` community rate, yet burns **`6.387 J/tok`** — **12.5×** GB200 chip-envelope (`0.510 J/tok`) and **8.5×** M4 Max (`0.748 J/tok`). Meanwhile, `rtx_a6000_48gb` (`$0.69/hr`) matches H200 on Qwen3-32B FP4 output `$/1M` (`$1.018` vs. `$1.036`) when 6× slower decode latency is acceptable.
6. **Provider pricing spread can outweigh silicon choice.** H200 ranges `$3.82–$10.85/hr` (2.8×) and B200 spans `$3.50–$16.11/hr` (4.6×). Choosing a committed or neocloud tier (`tpu_v6e` 3-yr CUD `$1.22` vs. `$2.70` on-demand) shifts `$/1M` more than moving from FP8 to FP4.

## 5. Interactive Explorer Export (`export_json`)

`export_json(path)` emits a self-contained JSON file containing:
- `hardware` (10 accelerators with `hw_sim` specs, `cloud_usd_per_hr`, `cloud_usd_range`, `tdp_watts`, `tdp_is_approximate`, `int8_tops`, and cited `sources`)
- `models` (4 `hw_sim.MODEL_PRESETS` architectures with `default_mla_ratio`)
- `constants` & `formulas` (exact analytical expressions enabling live browser recalculation for arbitrary `seq_len`, `utilization`, `cloud_usd_per_hr`, `input_output_ratio`, and `mla_ratio`)
- `grid` (4,320 precomputed points across `10 hardware × 4 models × 3 precisions × 4 batch_sizes × 3 spec_speedups × 3 prefix_hit_rates`)
