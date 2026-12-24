# Multi-GPU TP Scaling, INT8 Compute Tier & Self-Hosted TCO Model (`cost_model_tco.py`)

> **Disclaimer:** Every throughput, latency, cost (`$/1M tokens`), energy (`J/token`), and TCO (`$/GPU-hr`) number in this document is an **analytical simulation, not hardware measurement**. Roofline physics, hardware presets, cloud pricing snapshots, TDP figures, and cited `INT8 TOPS` ratings are reused directly from [`hw_sim.py`](../../src/inference_frontier/hw_sim.py) and [`cost_model.py`](../../src/inference_frontier/cost_model.py) without modifying either file. All CapEx, colocation, operations, maintenance, PUE, electricity tariff, depreciation, financing, and collective-latency parameters are explicitly documented **illustrative assumptions**, not vendor quotes or measured cluster telemetry.

## 1. Methodology & Equations

[`src/inference_frontier/cost_model_tco.py`](../../src/inference_frontier/cost_model_tco.py) extends `cost_model.py` analytically along three axes while preserving **bit-for-bit parity at `TP=1`, `pricing_mode="cloud"`, and `precision in ("bf16", "fp8", "fp4")`**:

### 1.1 Multi-GPU Tensor-Parallel Scaling (`TP = 1, 2, 4, 8`)

To reuse `hw_sim.estimate_roofline` verbatim, each rank evaluates a sharded `ModelSpec`:
- Weights and active weights shard evenly: `total_params_b / TP`, `active_params_b / TP`.
- Attention projection/FLOPs shard evenly: `d_model / TP` (integer division when divisible).
- KV cache shards up to `n_kv_heads`: `kv_shard_factor = min(TP, max(1, n_kv_heads))`, passed via `mla_ratio * kv_shard_factor`. All 4 `hw_sim.MODEL_PRESETS` have `n_kv_heads = 8`, so KV shards cleanly across `TP = 1, 2, 4, 8`; custom GQA models with `n_kv_heads < TP` automatically replicate KV heads across ranks.
- Non-ideal TP efficiency captures smaller GEMM wave quantization, kernel launch overhead, and replicated norms/routers:
  $$\eta_{\text{TP}}(P) = \frac{1}{1 + \alpha_{\text{tp}} \log_2(P)}, \qquad \alpha_{\text{tp}} = 0.04 \text{ (illustrative default)}$$
  giving $\eta_{\text{TP}} \in \{1.000, 0.962, 0.926, 0.893\}$ for $P \in \{1, 2, 4, 8\}$.
- **Ring AllReduce overhead** (standard Megatron-LM 2 AllReduces per layer — attention `O_proj` and MLP `down_proj` — applied to both dense and MoE layers as a first-order proxy):
  $$t_{\text{AR}} = 2 L_{\text{layers}} \cdot \left[2(P - 1)\alpha_{\text{hop}} + \frac{2(P - 1)}{P} \cdot \frac{N_{\text{tok}} \cdot d_{\text{model}} \cdot b_{\text{act}}}{BW_{\text{uni}} \cdot \eta_{\text{coll}}}\right]$$
  where $b_{\text{act}} = 2.0$ bytes (BF16/FP16 residual-stream activations, overridable), $N_{\text{tok}} = B \cdot L$ for prefill and $N_{\text{tok}} = B$ per decode/verification step, and `tpot_ms = (decode_compute_step_ms + decode_ar_ms) / spec_speedup`.
- Cluster hourly cost and chip-TDP envelope energy scale by `TP`. When `TP=1` overflows HBM (`requires_offload=True`), sharding weights + KV across `TP > 1` ranks can eliminate offload and yield superlinear speedup.

### 1.2 INT8 Compute Tier (W8A8 / W8A16 Proxy)

Storage uses `WEIGHT_BYTES_PER_PARAM["fp8"] = 1.0` B/param and `KV_BYTES_PER_ELEM["fp8"] = 1.0` B/elem (reused from `hw_sim.py`). Compute maps onto `hw_sim`'s `fp8_tflops` slot via `dataclasses.replace` according to explicit provenance rules:

| Source Flag | Accelerators | Compute Rate Used | Basis / Caveat |
|---|---|---|---|
| `cited_int8_tops` | `rtx_a6000_48gb` (309.7), `nvidia_l4_24gb` (242.5), `nvidia_t4_16gb` (130.0), `tpu_v5e` (393.0), `tpu_v6e` (1,836.0) | `meta.int8_tops` | Reused directly with citations from `cost_model.HARDWARE_COST_META`. Unlocks ~2× prefill over `fp8 → bf16` fallback on A6000, T4, TPU v5e, and TPU v6e. |
| `fp8_proxy` | `gb200_nvl72_gpu`, `mi355x`, `h200`, `consumer_rtx_12gb_nvme` | `hw.fp8_tflops` | **Illustrative 8-bit Tensor Core proxy** reusing `hw_sim.py`'s `fp8_tflops` (no separate `int8_tops` cited in `cost_model.py`). |
| `bf16_fallback_npu_excluded` | `m4_max_128gb` | `hw.bf16_tflops` (54.0) | `cost_model.py` notes `38 TOPS INT8` is the 16-core Neural Engine rating, while LLM execution runs primarily on GPU. Modeled as weight-only W8A16 (`native_compute_supported=False`). |

W8A8 dynamic/static activation quantization and dequantization scale overhead (~1–5% in practice) is not separately subtracted beyond `hw_sim.COMPUTE_EFFICIENCY = 0.60`.

### 1.3 Amortized Self-Hosted CapEx + OpEx TCO

Per-GPU fixed-clock hourly cost decomposes into five non-overlapping line items (zero double-counting of metered electricity inside colocation fees):

1. **Amortized CapEx ($/hr)**: straight-line depreciation `(CapEx * (1 - salvage)) / (years * 8760)` when `annual_interest_rate = 0.0`, or Capital Recovery Factor (CRF) when `annual_interest_rate > 0`:
   $$\text{CapEx}_{\text{annual}} = \frac{(\text{CapEx} \cdot (1 + r)^n - \text{Salvage}) \cdot r}{(1 + r)^n - 1}$$
2. **Electricity OpEx ($/hr)**: linear idle-to-active IT power scaled by `server_power_overhead_factor` and `PUE`:
   $$P_{\text{IT}}(u) = P_{\text{TDP}} \cdot f_{\text{host}} \cdot \bigl(p_{\text{idle}} + (p_{\text{active}} - p_{\text{idle}}) u\bigr), \qquad C_{\text{pwr}}(u) = \frac{P_{\text{IT}}(u) \cdot \text{PUE}}{1000} \cdot C_{\text{kWh}}$$
   At `u=0.50` with defaults (`p_idle=0.35`, `p_active=0.80`, `f_host=1.25`, `PUE=1.25`), `facility_watts = 0.898 × TDP` — slightly below `cost_model.py`'s conservative `1.00 × TDP` nameplate envelope (at `u=1.00`, `facility_watts = 1.25 × TDP`).
3. **Colocation Base Fee ($/hr)**: `colocation_usd_per_gpu_mo / (annual_hours / 12)` (rack space, cage, security, excluding metered power).
4. **Operations / SRE Labor ($/hr)**: `ops_usd_per_gpu_mo / (annual_hours / 12)`.
5. **Maintenance / RMA / Spares ($/hr)**: `(CapEx * annual_maintenance_frac) / annual_hours`.

Effective cost per **utilized** GPU-hour and closed-form **break-even utilization** $u^*$ against elastic cloud on-demand `cloud_usd_per_hr` ($C_{\text{cloud}}$):
$$C_{\text{util}}(u) = \frac{F + V \cdot u}{u}, \qquad u^* = \frac{F}{C_{\text{cloud}} - V}$$
where $F$ sums CapEx + colo + ops + maintenance + idle electricity, and $V$ is the incremental active-power cost at `u=1`.

## 2. Parameter Provenance (Cited vs. Illustrative Assumptions)

### 2.1 Interconnect Profiles

| Key | Uni BW (GB/s) | $\alpha_{\text{hop}}$ ($\mu$s)* | $\eta_{\text{coll}}$* | Bandwidth Source |
|---|---:|---:|---:|---|
| `native` | `hw.interconnect_gbs` | 0.5 (≥100 GB/s) / 3.0 (<100) | 0.85 / 0.80 | Reused from `hw_sim` / `cost_model` |
| `nvlink5` | 900.0 | 0.5 | 0.85 | Reused from `hw_sim.HARDWARE_PRESETS["gb200_nvl72_gpu"]` |
| `nvlink4` | 450.0 | 0.5 | 0.85 | Reused from `hw_sim.HARDWARE_PRESETS["h200"]` |
| `pcie_gen4` | 32.0 | 3.0 | 0.80 | Reused from `hw_sim.HARDWARE_PRESETS["consumer_rtx_12gb_nvme"]` |
| `pcie_gen5` | 64.0 | 2.5 | 0.80 | **Illustrative** 2× PCIe Gen4 x16 proxy |
| `ib_ndr_400g` | 50.0 | 3.5 | 0.80 | **Illustrative** 400 Gb/s wire-rate proxy |
| `ib_xdr_800g` | 100.0 | 3.0 | 0.80 | **Illustrative** 800 Gb/s wire-rate proxy |

*\*All $\alpha_{\text{hop}}$ latencies and $\eta_{\text{coll}}$ collective efficiencies are illustrative analytical assumptions. Note: `m4_max_128gb` has `interconnect_gbs = 0.0` in `hw_sim.py` and therefore fails closed at `TP > 1` under `native` unless overridden; `rtx_a6000_48gb` only supports 2-way NVLink bridge physically (multi-GPU `TP > 2` requires PCIe).*

### 2.2 Global & Per-Hardware TCO Defaults (**Illustrative Assumptions**)

Global defaults in `SelfHostedTcoConfig`:
- `depreciation_years = 3.0`, `annual_hours = 8760.0`, `pue = 1.25`, `electricity_usd_per_kwh = $0.10/kWh`, `idle_power_fraction = 0.35`, `active_power_fraction = 0.80`, `salvage_value_frac = 0.0`, `annual_interest_rate = 0.0`.
- `tdp_watts` and `cloud_usd_per_hr` are reused verbatim from `cost_model.HARDWARE_COST_META` (snapshot date 2026-12-24).

| Hardware | Self-Hosted? | CapEx* ($/GPU) | Host Pwr Mult* | Colo* ($/mo) | Ops/SRE* ($/mo) | Maint* (%/yr) | Provenance Note |
|---|:---:|---:|---:|---:|---:|---:|---|
| `gb200_nvl72_gpu` | Yes | $50,000 | 1.25× | $75 | $120 | 5% | Illustrative B200 8-GPU node share. (`cost_model.py` notes full NVL72 rack envelope is ~1,667–1,806 W/GPU incl. Grace CPU/switches/cooling.) |
| `mi355x` | Yes | $42,000 | 1.25× | $75 | $120 | 5% | Illustrative 8-GPU MI355X server share. TDP 1,400 W from `cost_model.py` (Dell measured 943–1,256 W runtime). |
| `h200` | Yes | $38,000 | 1.25× | $65 | $110 | 5% | Illustrative 8-GPU H200 SXM node share. |
| `m4_max_128gb` | Yes | $4,999 | 1.20× | $25 | $20 | 3% | Illustrative config within `cost_model.py`'s cited `$1,999–$5,999` purchase range (`compute-market.com`). |
| `consumer_rtx_12gb_nvme` | Yes | $1,600 | 1.45× | $0 | $0 | 3% | Illustrative RTX 4070-class PC build; zero colo/ops assumes unmanaged desk hosting (excl. operator labor). |
| `rtx_a6000_48gb` | Yes | $6,500 | 1.25× | $25 | $40 | 5% | Illustrative workstation/server share. |
| `nvidia_l4_24gb` | Yes | $3,500 | 1.25× | $20 | $30 | 5% | Illustrative L4 card + PCIe host share. |
| `nvidia_t4_16gb` | Yes | $1,800 | 1.25× | $20 | $30 | 5% | Illustrative secondary/depreciated T4 + host share. |
| `tpu_v5e` | **No** | N/A | — | — | — | — | Cloud-exclusive Google ASIC; refused without explicit `capex_per_gpu_usd` override. |
| `tpu_v6e` | **No** | N/A | — | — | — | — | Cloud-exclusive Google ASIC; refused without explicit `capex_per_gpu_usd` override. |

## 3. Analytical Benchmark Results

Generated verbatim by:
```bash
OMP_NUM_THREADS=1 PYTHONPATH=src .venv/bin/python -c "from inference_frontier.cost_model_tco import run_benchmark; print(run_benchmark())"
```

> **Disclaimer:** Analytical simulation, not hardware measurement. Reuses `hw_sim.py` roofline constants (60% compute, 80% memory), `cost_model.py` cloud pricing/TDP/INT8-TOPS snapshots, `utilization=0.50`, `seq_len=4096`, and `input:output = 3:1`. All CapEx, PUE, power-tariff, colo, ops, maintenance, and collective-latency values are **illustrative assumptions** (not vendor quotes).

### Multi-GPU TP Scaling — Llama-3 70B (FP8, B=32, L=4096, u=0.50)

| Hardware | Interconnect | TP | TP Eff | Pre tok/s | Pre AR% | Dec tok/s | Dec AR% | TPOT (ms) | Dec Spdup | Out $/1M | Blend 3:1 $/1M |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `gb200_nvl72_gpu` | `nvlink5` | 1 | 1.000 | 6,287 | 0.0% | 576.2 | 0.0% | 27.77 | 1.00x | $3.225 | $1.028 |
| `gb200_nvl72_gpu` | `nvlink5` | 2 | 0.962 | 11,165 | 7.7% | 1,087.8 | 1.8% | 14.71 | 1.89x | $3.417 | $1.104 |
| `gb200_nvl72_gpu` | `nvlink5` | 4 | 0.926 | 18,786 | 19.3% | 1,965.3 | 7.9% | 8.14 | 3.41x | $3.782 | $1.242 |
| `gb200_nvl72_gpu` | `nvlink5` | 8 | 0.893 | 29,173 | 35.0% | 3,077.4 | 25.2% | 5.20 | 5.34x | $4.831 | $1.590 |
| `h200` | `nvlink4` | 1 | 1.000 | 2,765 | 0.0% | 345.7 | 0.0% | 46.28 | 1.00x | $3.527 | $1.213 |
| `h200` | `nvlink4` | 2 | 0.962 | 4,956 | 6.8% | 654.6 | 1.6% | 24.44 | 1.89x | $3.726 | $1.301 |
| `h200` | `nvlink4` | 4 | 0.926 | 8,459 | 17.4% | 1,202.7 | 6.1% | 13.30 | 3.48x | $4.056 | $1.446 |
| `h200` | `nvlink4` | 8 | 0.893 | 13,398 | 32.2% | 2,004.4 | 18.8% | 7.98 | 5.80x | $4.867 | $1.763 |
| `h200` | `ib_ndr_400g` | 2 | 0.962 | 3,133 | 41.1% | 586.5 | 11.8% | 27.28 | 1.70x | $4.159 | $1.623 |
| `h200` | `ib_ndr_400g` | 4 | 0.926 | 3,398 | 66.8% | 842.1 | 34.2% | 19.00 | 2.44x | $5.793 | $2.525 |
| `h200` | `ib_ndr_400g` | 8 | 0.893 | 3,570 | 81.9% | 889.4 | 64.0% | 17.99 | 2.57x | $10.968 | $4.792 |
| `h200` | `pcie_gen4` | 2 | 0.962 | 2,545 | 52.1% | 565.4 | 15.0% | 28.30 | 1.64x | $4.314 | $1.797 |
| `h200` | `pcie_gen4` | 4 | 0.926 | 2,470 | 75.9% | 788.6 | 38.4% | 20.29 | 2.28x | $6.186 | $3.028 |
| `h200` | `pcie_gen4` | 8 | 0.893 | 2,444 | 87.6% | 845.1 | 65.8% | 18.93 | 2.44x | $11.544 | $5.880 |

### HBM Overflow Cliff Relief via TP — H200 Llama-3 70B (BF16, B=32, L=4096, NVLink 4, u=0.50)

| TP | Fit HBM | Mem/GPU (GB) | Tier | Pre tok/s | Dec tok/s | Dec Spdup | Dec AR% | Out $/1M | Blend 3:1 $/1M |
|---:|:---:|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | No* | 184.1 | `hbm_plus_ram` | 1,382 | 46.4 | 1.00x | 0.0% | $26.280 | $7.232 |
| 2 | Yes | 92.1 | `hbm_only` | 2,564 | 329.8 | 7.11x | 0.8% | $7.394 | $2.562 |
| 4 | Yes | 46.0 | `hbm_only` | 4,630 | 620.2 | 13.37x | 3.1% | $7.865 | $2.756 |
| 8 | Yes | 23.0 | `hbm_only` | 7,979 | 1,106.4 | 23.84x | 10.4% | $8.817 | $3.121 |

### INT8 Compute Tier vs FP8 — Qwen3 32B (B=32, L=4096, TP=1, u=0.50)

| Hardware | FP8 Comp | INT8 Comp | INT8 Source | FP8 Pre tok/s | INT8 Pre tok/s | Pre Gain | Dec tok/s | FP8 In $/1M | INT8 In $/1M | INT8 In J/tok |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `rtx_a6000_48gb` | `bf16 (fb)` | `int8` | `cited_int8_tops` | 464 | 929 | 2.00x | 76.0 | $0.4129 | $0.2064 | 0.323 |
| `nvidia_l4_24gb` | `fp8` | `int8` | `cited_int8_tops` | 727 | 727 | 1.00x | 16.4 | $0.2700 | $0.2700 | 0.0990 |
| `nvidia_t4_16gb` | `bf16 (fb)` | `int8` | `cited_int8_tops` | 195 | 390 | 2.00x | 9.0 | $0.7496 | $0.3748 | 0.180 |
| `tpu_v5e` | `bf16 (fb)` | `int8` | `cited_int8_tops` | 591 | 1,179 | 1.99x | 6.1 | $0.5642 | $0.2828 | 0.170 |
| `tpu_v6e` | `bf16 (fb)` | `int8` | `cited_int8_tops` | 2,753 | 5,506 | 2.00x | 22.1 | $0.2724 | $0.1362 | 0.0545 |
| `m4_max_128gb` | `bf16 (fb)` | `bf16 (fb)` | `bf16_fallback_npu_excluded` | 162 | 162 | 1.00x | 72.5 | $1.107 | $1.107 | 0.568 |
| `h200` | `fp8` | `int8` | `fp8_proxy` | 5,935 | 5,935 | 1.00x | 636.9 | $0.2055 | $0.2055 | 0.118 |
| `gb200_nvl72_gpu` | `fp8` | `int8` | `fp8_proxy` | 13,495 | 13,495 | 1.00x | 1,061.6 | $0.1377 | $0.1377 | 0.0741 |

### Self-Hosted CapEx + OpEx TCO vs Cloud On-Demand (3-yr, PUE=1.25, $0.10/kWh, u=0.50)

| Hardware | CapEx* ($/GPU) | CapEx $/hr | Power $/hr | Colo $/hr | Ops+Maint $/hr | Self Clock $/hr | Self @50% $/hr | Cloud $/hr | BE Util |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `gb200_nvl72_gpu` | $50,000 | $1.903 | $0.090 | $0.103 | $0.450 | $2.545 | $5.090 | $6.690 | 37.9% |
| `mi355x` | $42,000 | $1.598 | $0.126 | $0.103 | $0.404 | $2.231 | $4.462 | $5.990 | 37.0% |
| `h200` | $38,000 | $1.446 | $0.063 | $0.089 | $0.368 | $1.965 | $3.931 | $4.390 | 44.7% |
| `m4_max_128gb` | $4,999 | $0.190 | $0.008 | $0.034 | $0.045 | $0.277 | $0.554 | $0.645 | 42.9% |
| `consumer_rtx_12gb_nvme` | $1,600 | $0.061 | $0.021 | $0.000 | $0.005 | $0.087 | $0.174 | $0.124 | 73.6% |
| `rtx_a6000_48gb` | $6,500 | $0.247 | $0.027 | $0.034 | $0.092 | $0.400 | $0.801 | $0.690 | 58.3% |
| `nvidia_l4_24gb` | $3,500 | $0.133 | $0.006 | $0.027 | $0.061 | $0.228 | $0.456 | $0.707 | 32.1% |
| `nvidia_t4_16gb` | $1,800 | $0.068 | $0.006 | $0.027 | $0.051 | $0.154 | $0.307 | $0.526 | 29.0% |
| `tpu_v5e` | N/A (cloud-only) | — | — | — | — | — | — | $1.200 | — |
| `tpu_v6e` | N/A (cloud-only) | — | — | — | — | — | — | $2.700 | — |

### Self-Hosted Utilization Sweep — Effective $/Utilized-hr vs Cloud (3-yr, PUE=1.25, $0.10/kWh)

| Hardware | u=20% | u=35% | u=50% | u=70% | u=90% | Cloud $/hr | BE Util |
|---|---:|---:|---:|---:|---:|---:|---:|
| `gb200_nvl72_gpu` | $12.619 | $7.241 | $5.090 | $3.656 | $2.859 | $6.690 | 37.9% |
| `mi355x` | $11.006 | $6.332 | $4.462 | $3.215 | $2.522 | $5.990 | 37.0% |
| `h200` | $9.754 | $5.595 | $3.931 | $2.822 | $2.206 | $4.390 | 44.7% |
| `rtx_a6000_48gb` | $1.971 | $1.135 | $0.801 | $0.578 | $0.454 | $0.690 | 58.3% |
| `nvidia_l4_24gb` | $1.133 | $0.650 | $0.456 | $0.327 | $0.256 | $0.707 | 32.1% |
| `m4_max_128gb` | $1.375 | $0.789 | $0.554 | $0.397 | $0.310 | $0.645 | 42.9% |

### End-to-End Token Cost: Cloud vs Self-Hosted Clock — Llama-3 70B (FP8, B=32, L=4096, u=0.50)

| Hardware | TP | Dec tok/s | Cloud Out $/1M | Self Out $/1M | Cloud Blend $/1M | Self Blend $/1M | Chip Out J/tok | Facility Out J/tok |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `gb200_nvl72_gpu` | 1 | 576.2 | $3.225 | $1.227 | $1.028 | $0.3910 | 1.735 | 1.559 |
| `gb200_nvl72_gpu` | 2 | 1,087.8 | $3.417 | $1.300 | $1.104 | $0.4199 | 1.839 | 1.652 |
| `gb200_nvl72_gpu` | 4 | 1,965.3 | $3.782 | $1.439 | $1.242 | $0.4726 | 2.035 | 1.829 |
| `gb200_nvl72_gpu` | 8 | 3,077.4 | $4.831 | $1.838 | $1.590 | $0.6048 | 2.600 | 2.336 |
| `h200` | 1 | 345.7 | $3.527 | $1.579 | $1.213 | $0.5429 | 2.025 | 1.819 |
| `h200` | 2 | 654.6 | $3.726 | $1.668 | $1.301 | $0.5823 | 2.139 | 1.922 |
| `h200` | 4 | 1,202.7 | $4.056 | $1.816 | $1.446 | $0.6476 | 2.328 | 2.092 |
| `h200` | 8 | 2,004.4 | $4.867 | $2.179 | $1.763 | $0.7893 | 2.794 | 2.510 |

*`CapEx*` values are illustrative assumptions (not vendor quotes). `No*` indicates per-GPU weights + KV exceed HBM capacity and trigger tiered offload in `hw_sim`. Analytical simulation, not hardware measurement.*

## 4. Analytical Insights & Caveats

1. **TP is a latency knob, not a cost knob — unless it clears the HBM overflow cliff.** When Llama-3 70B FP8 already fits on 1× GPU, `TP=8` buys lower TPOT (`27.77 → 5.20 ms` on GB200 NVLink 5; `46.28 → 7.98 ms` on H200 NVLink 4) while **raising output `$/1M` by 50% (GB200) and 38% (H200)** due to non-ideal TP efficiency plus 25.2% / 18.8% decode AllReduce overhead. By contrast, for Llama-3 70B BF16 on H200 (`184.1 GB > 141 GB`), `TP=2` clears RAM offload for a **7.11× decode speedup** and **3.55× lower output `$/1M`** (`$26.280 → $7.394`).
2. **Interconnect bandwidth makes or breaks TP scaling.** At `B=32, L=4096` on H200 Llama-3 70B FP8, switching from NVLink 4 to PCIe Gen4 (`32 GB/s` uni) turns prefill **slower at `TP=2` (`2,545 tok/s`) than `TP=1` (`2,765 tok/s`)** and drives `TP=8` AllReduce to **87.6% of prefill** and **65.8% of decode** (`$11.544/1M` out vs. `$4.867/1M` on NVLink 4). Even on NVLink 5, `TP=8` prefill for 131k prompt tokens transmits ~601 GB/GPU of BF16 activations (35.0% of TTFT), explaining why production stacks prefer DP/PP or FP8 collectives over wide TP for large-batch prefill.
3. **INT8 W8A8 restores 2× prefill on legacy/TPU-class accelerators without native FP8.** Because `cost_model.py` fell back to BF16 on `rtx_a6000_48gb`, `nvidia_t4_16gb`, `tpu_v5e`, and `tpu_v6e`, modeling their cited `INT8 TOPS` doubles prefill throughput (`2.00×` on A6000/T4/v6e, `1.99×` on v5e) and halves input `$/1M` and `J/tok`. Decode stays memory-bound at 1 B/param (unchanged vs. FP8 storage).
4. **Utilization governs the buy-vs-rent decision.** Under illustrative 3-year assumptions (`PUE=1.25`, `$0.10/kWh`), CapEx dominates fixed-clock cost (~70–75% on H200/GB200/MI355X; power is only ~3–6% of clock TCO). Against elastic cloud on-demand billed only while busy, `gb200_nvl72_gpu`, `mi355x`, and `h200` break even around **37–45% utilization** (`$5.09`, `$4.46`, `$3.93/utilized-hr` at `u=0.50`). Below ~20% duty cycle, owning costs **~1.9–2.2× more** than on-demand cloud. Against the cheapest cloud floors in `cost_model.py` (e.g., `$3.50/hr` B200 or `$0.33/hr` spot A6000), break-even utilization shifts sharply higher (~70%+).
5. **Always-on vs. elastic cloud comparison discipline.** In Table 3.6, `Cloud Out $/1M = $3.225` (GB200 `TP=1`) charges 100% of hours at `u=0.50` always-on. An **elastic** cloud deployment that scales to zero during idle troughs bills only `u=0.50` of those hours (`$1.613/1M` out) — directly matching the `Self Clock` (`$1.227/1M`, 23.9% cheaper) vs. `Self @50%` (`$5.090`) vs. `Cloud` (`$6.690`) ratio.
6. **Duty-cycled facility power vs. nameplate TDP.** At `u=0.50`, `Facility Out J/tok` (`1.559` GB200 `TP=1`) is `0.898×` `Chip Out J/tok` (`1.735`) because `cost_model.py` charges `100%` TDP even during idle time, whereas the TCO model uses `0.35 + 0.45 * 0.50 = 0.575 × TDP` multiplied by `1.25` host overhead and `1.25` PUE. At `u=1.00`, facility energy exceeds chip TDP by `1.25×` (`0.80 × 1.25 × 1.25`).
7. **Unmodeled factors:** reserved cloud commitments / CUDs (1–3 yr), networking fabric/storage/switch redundancy beyond allocated server CapEx, software engineering costs, water/carbon externalities, and MoE All-to-All communication (proxied here as 2 AllReduces/layer).
