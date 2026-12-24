# Disaggregated Prefill/Decode Precision Asymmetry & Quantized Draft Matching

> **Disclaimer:** All throughput, latency (`TTFT`, `TPOT`, `E2E-256`), `$/1M`-token cost, pool-share, break-even, and Pareto frontier numbers below are **analytical simulation, not hardware measurement**. Hardware specifications come from approximate published presets in [`src/inference_frontier/hw_sim.py`](../../src/inference_frontier/hw_sim.py) (`COMPUTE_EFFICIENCY = 0.60`, `MEMORY_EFFICIENCY = 0.80`) and pricing snapshots (`2026-12-24`: `gb200_nvl72_gpu=$6.69/hr`, `mi355x=$5.99/hr`, `h200=$4.39/hr`, `utilization=0.50`) in [`src/inference_frontier/cost_model.py`](../../src/inference_frontier/cost_model.py). Only Sections 6 and 7 in the executed output run live single-threaded CPU PyTorch code (no GPU measurements).

## 1. Motivation & Module Architecture

Implemented in [`src/inference_frontier/pd_precision_asymmetry.py`](../../src/inference_frontier/pd_precision_asymmetry.py) (Wave-2 Idea 7), composing six existing modules without duplicating core logic:

- [`hw_sim.py`](../../src/inference_frontier/hw_sim.py): `estimate_roofline`, `HARDWARE_PRESETS`, `MODEL_PRESETS`, `WEIGHT_BYTES_PER_PARAM`, `KV_BYTES_PER_ELEM`.
- [`cost_model.py`](../../src/inference_frontier/cost_model.py): `HARDWARE_COST_META`, `estimate_token_cost`, `DEFAULT_UTILIZATION`, `DEFAULT_INPUT_OUTPUT_RATIO`.
- [`nvfp4.py`](../../src/inference_frontier/nvfp4.py): `quantize_nvfp4`, `dequantize_nvfp4`, `quantize_mxfp4`, `dequantize_mxfp4`, `quantize_mixfp4`, `dequantize_mixfp4`, `quantize_fp8_e4m3`, `FP4_E2M1_CODEBOOK`, `FP4_E2M1_MAX`, `FP8_E4M3_MAX`.
- [`weight_quant.py`](../../src/inference_frontier/weight_quant.py): `estimate_weight_memory_gb`, `quantize_rtn`, `quantize_hqq`, `dequantize_weight`.
- [`dflash_spec.py`](../../src/inference_frontier/dflash_spec.py): `DFlashBlockDrafter`, `exact_speculative_verify`, `expected_accepted_length`.
- [`spec_compare.py`](../../src/inference_frontier/spec_compare.py): `get_method_config`, `compute_expected_tau`, `estimate_draft_params_b`, `simulate_spec_method`.

Disaggregated P/D separates compute-bound prefill from memory-bandwidth-bound decode (`Splitwise`, `arXiv:2311.18677`; `DistServe`, `arXiv:2401.09670`), unlocking two asymmetric levers:

1. **Compute-matched heterogeneous P/D precision pairing:** `(hw_P, prec_P, prec_KV_wire, hw_D, prec_D)` optimizes `TFLOPS/$` on prefill and `GB/s/$` on decode independently. Native FP4 Tensor Cores on Blackwell (`GB200`) and `MI355X` accelerate prefill, while `H200` (which lacks native FP4 Tensor Cores) still captures weight-only FP4/W4/W3 HBM-bandwidth reductions on decode.
2. **Lossless quantized-draft speculative verification:** Running `DFlash` (`arXiv:2602.06036`) or `EAGLE-3` (`arXiv:2503.01840`) drafters in `NVFP4` (`arXiv:2509.25149`), `MXFP4`, `MixFP4` (`arXiv:2605.31035`), or `INT4` against `FP8`/`BF16`/`FP32` target verification preserves the exact target marginal distribution via `exact_speculative_verify` (Leviathan et al., 2023, `arXiv:2211.17192`).

## 2. Analytical Formulation

- **Scale-inclusive phase precision accounting (`PHASE_PREC_SPECS`):**
  - `bf16`: 16 bpe weights / 16 bpe KV.
  - `fp8`: 8 bpe weights / 8 bpe KV.
  - `nvfp4`: `4.50` bpe weights & KV (4-bit E2M1 + FP8 E4M3 scale per block of 16). Note: `hw_sim.KV_BYTES_PER_ELEM["fp4"]` uses bare `4.0` bpe; `scale_inclusive_kv=True` (default) adds the `+12.5%` scale overhead (`13.4 ms` vs `11.9 ms` NVLink transfer on `L3-70B`, `B=16`, `seq=8192`). Passing `scale_inclusive_kv=False` recovers exact `hw_sim` parity.
  - `mxfp4`: `4.25` bpe weights & KV (4-bit E2M1 + power-of-two E8M0 scale per block of 32).
  - `mixfp4`: `4.5625` bpe weights & KV (adds 1-bit E2M1 vs symmetric INT4/E1M2 selector per block of 16).
  - `w4_g128` / `w3_g128`: weight-only asymmetric integer decode (`4.25` / `3.25` bpw via `weight_quant.estimate_weight_memory_gb`) paired with `fp8` compute fallback (never crediting native FP4 Tensor Cores to integer weights).
- **KV wire transfer & requantization overhead:**
  - `wire_bw_gbs` defaults to `min(hw_p.interconnect_gbs, hw_d.interconnect_gbs)` (or explicit override such as `50 GB/s` cross-node RDMA).
  - In `fused` mode, format conversions ride the store/attention epilogue (`0` extra HBM passes). In `unfused` mode, crossing `prefill_prec != kv_wire_prec` or `kv_wire_prec != decode_kv_prec` charges `passes * (kv_src_gb + kv_dst_gb) / effective_bw_gbs`.
  - Prefill busy time excludes wire DMA wait (`prefill_compute_ms + requant_p_ms`), while `ttft_ms = prefill_compute_ms + requant_p_ms + kv_wire_ms + requant_d_ms`. Decode setup requantization `requant_d_ms` is amortized over `target_osl_for_e2e` (`256`) output tokens.
- **Price-ratio crossover (`c_GB200 / c_H200`):**
  - On bandwidth-bound decode with identical NVFP4 bytes, `GB200` (`8,000 GB/s`) beats `H200` (`4,800 GB/s`) by `1.667x`. Consequently, `(GB200 FP4-P, H200 FP4-D)` beats **all** symmetric homogeneous baselines (`GB200 FP8`, `H200 FP8`, `GB200 FP4`, `H200 FP4`) strictly above `c_GB200 / c_H200 > 1.667x`. Note that full GB200 NVL72 rack pricing noted in `cost_model.py` (`$10.50-$27.00/GPU-hr`) sits well above this `1.667x` threshold relative to neocloud H200 rates (`$4.39/hr`).
- **Linear TP/EP pool scaling (`tp > 1`):**
  - For `deepseek_v4_1_flash_763b_a16b` (`763B` total, `16B` active, `MLA=8x`), `TP=4` ideal linear pool scaling (zero collective overhead) places both prefill and decode inside HBM across all three accelerators.
- **Quantized-draft break-even (`draft_breakeven_cost_ratio`):**
  - Break-even requires `tau(B, alpha - delta_alpha) / (1 + c_d') > tau(B, alpha) / (1 + c_d)`, equivalently `c_d' / c_d < ((tau_q / tau_fp) * (1 + c_d) - 1) / c_d`.
  - `evaluate_quantized_draft_cost` applies this exact inequality using `spec_compare.compute_expected_tau` (accounting for per-position `alpha_decay`), so `breaks_even == (c_d'/c_d < breakeven_ratio)` holds identically.

## 3. Executed Output (`run_benchmark()`)

Command executed on CPU-only VM (`OMP_NUM_THREADS=1`, single-threaded PyTorch, `mc_trials=16000`):

```bash
OMP_NUM_THREADS=1 .venv/bin/python -c "from inference_frontier.pd_precision_asymmetry import run_benchmark; print(run_benchmark())"
```

> **Disclaimer:** All throughput, latency (`TTFT`/`TPOT`), `$/1M`-token cost, pool-share, break-even, and Pareto frontier numbers below are **analytical simulation, not hardware measurement**, built from `hw_sim.py` (`COMPUTE_EFFICIENCY=0.60`, `MEMORY_EFFICIENCY=0.80`) and `cost_model.py` pricing snapshots (`2026-12-24`: `gb200_nvl72_gpu=$6.69/hr`, `mi355x=$5.99/hr`, `h200=$4.39/hr`, `utilization=0.50`). Scale-inclusive KV bytes (`NVFP4=4.50 bpe`, `MXFP4=4.25 bpe`, `MixFP4=4.5625 bpe`) are used unless noted. Only the final two tables execute live single-threaded CPU PyTorch code.

### 1. Heterogeneous P/D Pairing & Pareto Frontier — `llama3_70b` (`B=16`, `seq=8192`, `in:out=3:1`, fused KV; analytical simulation)

| Configuration | Fit | TTFT (ms) | KV Xfer (ms) | TPOT (ms) | E2E-256 (ms) | KV Wire (GB) | In $/1M | Out $/1M | Blend $/1M | P-Share | Pareto (E2E) |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `(mi355x:mxfp4-P, mxfp4-KV, mi355x:mxfp4-D)` | Yes | 3,331.9 | 12.7 | 7.64 | 5,288.4 | 11.41 | $0.0843 | $1.590 | $0.4606 | 13.7% | YES |
| `(mi355x:mxfp4-P, fp8-KV, mi355x:w3_g128-D)` | Yes | 3,343.1 | 24.0 | 7.84 | 5,349.3 | 21.47 | $0.0843 | $1.630 | $0.4707 | 13.4% | - |
| `(gb200:nvfp4-P, nvfp4-KV, mi355x:mxfp4-D)` | Yes | 3,701.4 | 13.5 | 7.75 | 5,684.8 | 12.08 | $0.1046 | $1.611 | $0.4813 | 16.3% | - |
| `(gb200:nvfp4-P, fp8-KV, mi355x:w3_g128-D)` | Yes | 3,711.9 | 24.0 | 7.84 | 5,718.1 | 21.47 | $0.1046 | $1.630 | $0.4859 | 16.1% | - |
| `(gb200:nvfp4-P, nvfp4-KV, gb200:nvfp4-D)` | Yes | 3,701.3 | 13.4 | 8.09 | 5,773.0 | 12.08 | $0.1046 | $1.880 | $0.5484 | 14.3% | - |
| `(mi355x:mxfp4-P, mxfp4-KV, h200:mxfp4-D)` | Yes | 3,344.5 | 25.4 | 12.74 | 6,605.5 | 11.41 | $0.0843 | $1.942 | $0.5486 | 11.5% | - |
| `(mi355x:mxfp4-P, fp8-KV, h200:w3_g128-D)` | Yes | 3,366.8 | 47.7 | 13.06 | 6,710.6 | 21.47 | $0.0843 | $1.991 | $0.5609 | 11.3% | - |
| `(gb200:mxfp4-P, mxfp4-KV, h200:mxfp4-D)` | Yes | 3,713.3 | 25.4 | 12.74 | 6,974.3 | 11.41 | $0.1046 | $1.942 | $0.5639 | 13.9% | - |
| `(gb200:nvfp4-P, fp8-KV, h200:w3_g128-D)` | Yes | 3,735.6 | 47.7 | 13.06 | 7,079.4 | 21.47 | $0.1046 | $1.991 | $0.5762 | 13.6% | - |
| `(gb200:nvfp4-P, nvfp4-KV, h200:nvfp4-D)` | Yes | 3,714.8 | 26.8 | 13.49 | 7,167.6 | 12.08 | $0.1046 | $2.056 | $0.5924 | 13.2% | - |
| `(gb200:nvfp4-P, fp8-KV, h200:w4_g128-D)` | Yes | 3,735.6 | 47.7 | 15.36 | 7,667.7 | 21.47 | $0.1046 | $2.341 | $0.6638 | 11.8% | - |
| `(gb200:nvfp4-P, fp8-KV, h200:nvfp4-D)` | Yes | 3,735.6 | 47.7 | 15.93 | 7,814.8 | 21.47 | $0.1046 | $2.429 | $0.6856 | 11.4% | - |
| `(h200:nvfp4-P, nvfp4-KV, h200:nvfp4-D)` | Yes | 16,798.6 | 26.8 | 13.49 | 20,251.4 | 12.08 | $0.3121 | $2.056 | $0.7480 | 31.3% | - |
| `(gb200:fp8-P, fp8-KV, h200:nvfp4-D)` | Yes | 7,423.6 | 47.7 | 15.93 | 11,502.7 | 21.47 | $0.2091 | $2.429 | $0.7641 | 20.5% | - |
| `(h200:fp8-P, fp8-KV, h200:w4_g128-D)` | Yes | 16,819.4 | 47.7 | 15.36 | 20,751.5 | 21.47 | $0.3121 | $2.341 | $0.8194 | 28.6% | - |
| `(mi355x:fp8-P, fp8-KV, mi355x:fp8-D)` | Yes | 6,662.2 | 24.0 | 14.39 | 10,345.2 | 21.47 | $0.1685 | $2.992 | $0.8745 | 14.5% | - |
| `(gb200:nvfp4-P, nvfp4-KV, h200:fp8-D)` | Yes | 3,714.8 | 26.8 | 21.53 | 9,226.7 | 12.08 | $0.1046 | $3.282 | $0.8989 | 8.7% | - |
| `(gb200:fp8-P, fp8-KV, gb200:fp8-D)` | Yes | 7,399.7 | 23.9 | 14.39 | 11,082.7 | 21.47 | $0.2091 | $3.342 | $0.9923 | 15.8% | - |
| `(h200:fp8-P, fp8-KV, h200:fp8-D)` | Yes | 16,819.4 | 47.7 | 23.98 | 22,957.8 | 21.47 | $0.3121 | $3.655 | $1.1478 | 20.4% | - |
| `(mi355x:bf16-P, bf16-KV, mi355x:bf16-D)` | Yes | 13,324.4 | 47.9 | 28.77 | 20,690.4 | 42.95 | $0.3371 | $5.984 | $1.7489 | 14.5% | - |
| `(gb200:bf16-P, bf16-KV, gb200:bf16-D)` | Yes | 14,799.4 | 47.7 | 28.77 | 22,165.4 | 42.95 | $0.4183 | $6.684 | $1.9847 | 15.8% | - |

> **Pareto (`tpot_ms`, in-HBM, snapshot rates):** 1 points — `(mi355x:mxfp4-P, mxfp4-KV, mi355x:mxfp4-D)` (7.64ms, $0.4606)
> **Pareto (`tpot_ms`, NVIDIA-only, `c_GB200/c_H200=2.0x` = $8.78/$4.39):** 2 points — `(gb200:nvfp4-P, nvfp4-KV, gb200:nvfp4-D)` (8.09ms, $0.7197) -> `(gb200:mxfp4-P, mxfp4-KV, h200:mxfp4-D)` (12.74ms, $0.5884)

### 2. Sparse MoE Pairing — `deepseek_v4_1_flash_763b_a16b` (`TP=4` P & D, `MLA=8x`, `B=16`, `seq=8192`, `in:out=32:1`; analytical simulation)

| Configuration | Fit | TTFT (ms) | TPOT (ms) | E2E-256 (ms) | In $/1M | Out $/1M | Blend $/1M | P-Share | Pareto |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `(mi355x:mxfp4-P, fp8-KV, mi355x:w3_g128-D)` | Yes | 214.5 | 0.33 | 299.9 | $0.0217 | $0.278 | $0.0295 | 71.4% | YES |
| `(mi355x:mxfp4-P, mxfp4-KV, mi355x:mxfp4-D)` | Yes | 214.2 | 0.37 | 310.1 | $0.0217 | $0.312 | $0.0305 | 69.0% | - |
| `(mi355x:mxfp4-P, fp8-KV, h200:w3_g128-D)` | Yes | 215.0 | 0.56 | 357.5 | $0.0217 | $0.339 | $0.0313 | 67.2% | - |
| `(mi355x:mxfp4-P, mxfp4-KV, h200:mxfp4-D)` | Yes | 214.5 | 0.62 | 374.3 | $0.0217 | $0.381 | $0.0326 | 64.6% | - |
| `(gb200:nvfp4-P, fp8-KV, mi355x:w3_g128-D)` | Yes | 238.2 | 0.33 | 323.7 | $0.0270 | $0.278 | $0.0346 | 75.6% | - |
| `(gb200:nvfp4-P, nvfp4-KV, mi355x:mxfp4-D)` | Yes | 238.0 | 0.38 | 334.5 | $0.0270 | $0.314 | $0.0356 | 73.3% | - |
| `(gb200:nvfp4-P, fp8-KV, h200:w3_g128-D)` | Yes | 238.8 | 0.56 | 381.2 | $0.0270 | $0.339 | $0.0364 | 71.8% | - |
| `(gb200:nvfp4-P, nvfp4-KV, gb200:nvfp4-D)` | Yes | 238.0 | 0.40 | 339.5 | $0.0270 | $0.368 | $0.0373 | 70.1% | - |
| `(gb200:mxfp4-P, mxfp4-KV, h200:mxfp4-D)` | Yes | 238.3 | 0.62 | 398.0 | $0.0270 | $0.381 | $0.0377 | 69.4% | - |
| `(gb200:nvfp4-P, nvfp4-KV, h200:nvfp4-D)` | Yes | 238.3 | 0.66 | 407.5 | $0.0270 | $0.403 | $0.0383 | 68.2% | - |

### 3. Price-Ratio Sweep `c_GB200 / c_H200` (`llama3_70b`, `B=16`, `seq=8192`, `h200=$4.39/hr`; analytical simulation)

| `in:out` | `c_GB/c_H` | GB200 $/hr | GB200 FP8 | H200 FP8 | GB200 FP4 | H200 FP4 | Het FP4/FP4 | Het FP4/W3 | Het FP4 vs GB-FP8 | Het FP4 vs Best-FP4-Sym |
| :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `3:1` | 1.00x | $4.39 | $0.6512 | $1.1478 | $0.3599 | $0.7480 | $0.5654 | $0.5492 | +13.2% | -57.1% |
| `3:1` | 1.25x | $5.49 | $0.8140 | $1.1478 | $0.4498 | $0.7480 | $0.5783 | $0.5621 | +29.0% | -28.6% |
| `3:1` | 1.50x | $6.58 | $0.9768 | $1.1478 | $0.5398 | $0.7480 | $0.5912 | $0.5749 | +39.5% | -9.5% |
| `3:1` | 1.75x | $7.68 | $1.1396 | $1.1478 | $0.6297 | $0.7480 | $0.6040 | $0.5878 | +47.0% | +4.1% |
| `3:1` | 2.00x | $8.78 | $1.3024 | $1.1478 | $0.7197 | $0.7480 | $0.6169 | $0.6007 | +52.6% | +14.3% |
| `3:1` | 2.50x | $10.97 | $1.6279 | $1.1478 | $0.8996 | $0.7480 | $0.6426 | $0.6264 | +60.5% | +14.1% |
| `32:1` | 1.00x | $4.39 | $0.1995 | $0.4134 | $0.1039 | $0.3649 | $0.1288 | $0.1269 | +35.4% | -24.0% |
| `32:1` | 1.25x | $5.49 | $0.2494 | $0.4134 | $0.1299 | $0.3649 | $0.1455 | $0.1435 | +41.7% | -12.0% |
| `32:1` | 1.50x | $6.58 | $0.2993 | $0.4134 | $0.1559 | $0.3649 | $0.1621 | $0.1601 | +45.8% | -4.0% |
| `32:1` | 1.75x | $7.68 | $0.3492 | $0.4134 | $0.1819 | $0.3649 | $0.1787 | $0.1768 | +48.8% | +1.7% |
| `32:1` | 2.00x | $8.78 | $0.3991 | $0.4134 | $0.2078 | $0.3649 | $0.1954 | $0.1934 | +51.0% | +6.0% |
| `32:1` | 2.50x | $10.97 | $0.4988 | $0.4134 | $0.2598 | $0.3649 | $0.2287 | $0.2267 | +54.2% | +12.0% |

### 4. KV Requantization & Wire-Bandwidth Sweep (`llama3_70b`, `B=16`, `seq=8192`, `in:out=32:1`; analytical simulation)

| Pairing | Requant Mode | Passes | Wire BW (GB/s) | Req-P (ms) | Wire (ms) | Req-D (ms) | TTFT (ms) | Blend $/1M |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `nvfp4-P -> fp8-KV -> nvfp4-D/nvfp4-KV` | `fused` | 0 | 450 | 0.00 | 47.7 | 0.00 | 3,735.6 | $0.1637 |
| `nvfp4-P -> fp8-KV -> nvfp4-D/nvfp4-KV` | `unfused` | 1 | 450 | 5.24 | 47.7 | 8.74 | 3,749.6 | $0.1640 |
| `nvfp4-P -> fp8-KV -> nvfp4-D/nvfp4-KV` | `unfused` | 2 | 450 | 10.49 | 47.7 | 17.48 | 3,763.6 | $0.1643 |
| `nvfp4-P -> fp8-KV -> nvfp4-D/nvfp4-KV` | `unfused` | 1 | 50 | 5.24 | 429.5 | 8.74 | 4,131.4 | $0.1640 |
| `nvfp4-P -> nvfp4-KV -> fp8-D/fp8-KV` | `fused` | 0 | 450 | 0.00 | 26.8 | 0.00 | 3,714.8 | $0.2122 |
| `nvfp4-P -> nvfp4-KV -> fp8-D/fp8-KV` | `unfused` | 1 | 450 | 0.00 | 26.8 | 8.74 | 3,723.5 | $0.2123 |
| `nvfp4-P -> nvfp4-KV -> fp8-D/fp8-KV` | `unfused` | 2 | 450 | 0.00 | 26.8 | 17.48 | 3,732.2 | $0.2125 |
| `nvfp4-P -> nvfp4-KV -> fp8-D/fp8-KV` | `unfused` | 1 | 50 | 0.00 | 241.6 | 8.74 | 3,938.2 | $0.2123 |
| `nvfp4-P -> fp8-KV -> w3_g128-D/fp8-KV` | `fused` | 0 | 450 | 0.00 | 47.7 | 0.00 | 3,735.6 | $0.1617 |
| `nvfp4-P -> fp8-KV -> w3_g128-D/fp8-KV` | `unfused` | 1 | 450 | 5.24 | 47.7 | 0.00 | 3,740.9 | $0.1619 |
| `nvfp4-P -> fp8-KV -> w3_g128-D/fp8-KV` | `unfused` | 2 | 450 | 10.49 | 47.7 | 0.00 | 3,746.1 | $0.1620 |
| `nvfp4-P -> fp8-KV -> w3_g128-D/fp8-KV` | `unfused` | 1 | 50 | 5.24 | 429.5 | 0.00 | 4,122.7 | $0.1619 |

### 5. Quantized-Draft Speculation Break-Even (`llama3_70b`, `seq=2048`, `general`; analytical simulation)

| Method | Target HW/Prec | Draft Prec | B | `d_ms` FP->Q | `c_d` | `c_d'/c_d` | `da` | BE `c_d'/c_d` | Max `da` | Spd FP->Q | BE? |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `dflash` | `gb200/fp8` | `nvfp4` | 1 | 0.92->0.53 | 0.083 | 0.577 | 0.01 | 0.646 | 0.0120 | 3.47->3.49x | YES |
| `dflash` | `gb200/fp8` | `nvfp4` | 1 | 0.92->0.53 | 0.083 | 0.577 | 0.03 | -0.018 | 0.0120 | 3.47->3.31x | NO |
| `dflash` | `gb200/fp8` | `mxfp4` | 4 | 0.93->0.51 | 0.083 | 0.546 | 0.01 | 0.645 | 0.0129 | 3.47->3.50x | YES |
| `dflash` | `gb200/fp8` | `nvfp4` | 16 | 1.12->0.58 | 0.077 | 0.513 | 0.01 | 0.622 | 0.0130 | 2.85->2.88x | YES |
| `dflash` | `h200/bf16` | `nvfp4` | 1 | 3.20->0.92 | 0.081 | 0.288 | 0.02 | 0.292 | 0.0201 | 3.47->3.48x | YES |
| `eagle3` | `gb200/fp8` | `nvfp4` | 1 | 2.16->1.29 | 0.195 | 0.599 | 0.01 | 0.854 | 0.0283 | 3.34->3.49x | YES |
| `eagle3` | `gb200/fp8` | `nvfp4` | 4 | 2.17->1.30 | 0.193 | 0.599 | 0.01 | 0.853 | 0.0281 | 3.35->3.49x | YES |

### 6. CPU 2-Layer P -> KV-Wire -> D Scale-Drift Check (executed locally, post-projection KV `outlier_scale=12x`, flag if min cos < 0.99)

| Case | Drift `D/P amax` | KV Clip % | KV L2 (P) | KV L2 (D) | Logit Cos (mean) | Logit Cos (min) | Logit Rel L2 | Flag `<0.99` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `FP32 ref (outlier 12x)` | 5.92x | 0.00% | 0.0000 | 0.0000 | 1.0000 | 1.0000 | 0.0000 | OK |
| `FP8 P/KV/D (outlier 12x)` | 5.86x | 0.00% | 0.0267 | 0.0150 | 0.9950 | 0.9853 | 0.0925 | FLAG |
| `NVFP4 static s_32 KV (12x)` | 5.90x | 2.34% | 0.0960 | 0.6915 | 0.8553 | 0.6208 | 0.4624 | FLAG |
| `NVFP4 dynamic s_32 KV (12x)` | 5.90x | 0.00% | 0.0960 | 0.1024 | 0.9841 | 0.9496 | 0.1673 | FLAG |
| `MXFP4 E8M0 KV (12x)` | 6.82x | 0.00% | 0.1144 | 0.1651 | 0.9801 | 0.9297 | 0.1827 | FLAG |
| `MixFP4 KV (12x)` | 6.48x | 0.00% | 0.0784 | 0.0915 | 0.9843 | 0.9432 | 0.1577 | FLAG |
| `NVFP4-P/dyn-KV/W4-RTN-D` | 6.06x | 0.00% | 0.0960 | 0.0885 | 0.9798 | 0.9655 | 0.1974 | FLAG |
| `NVFP4-P/dyn-KV/W4-HQQ-D` | 6.36x | 0.00% | 0.0960 | 0.0867 | 0.9733 | 0.9508 | 0.2257 | FLAG |
| `NVFP4-P/dyn-KV/W3-RTN-D` | 5.95x | 0.00% | 0.0960 | 0.1012 | 0.9393 | 0.8265 | 0.3328 | FLAG |

### 7. CPU Quantized `DFlashBlockDrafter` Lossless Verify (executed locally, `n_trials=16000`, `exact_speculative_verify`, TV <= 0.01)

| Draft Format | bpp | W Rel L2 | KL vs FP32 | `alpha_q` | `delta_alpha` | `tau` (theo/emp) | Slot-0 TV | BE `c_d'/c_d` (`c_d=0.08`) | Pass |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `fp32` | 32.00 | 0.0000 | 0.00000 | 0.9173 | 0.0000 | 3.437 / 3.430 | 0.0017 | 1.000 | PASS |
| `fp8_e4m3` | 8.00 | 0.0262 | 0.00487 | 0.9194 | 0.0000 | 3.416 / 3.412 | 0.0014 | 1.000 | PASS |
| `nvfp4` | 4.50 | 0.0950 | 0.29698 | 0.6310 | 0.2863 | 1.895 / 1.912 | 0.0011 | -3.781 | PASS |
| `mxfp4` | 4.25 | 0.1183 | 0.18720 | 0.7282 | 0.1891 | 2.210 / 2.201 | 0.0012 | -2.388 | PASS |
| `mixfp4` | 4.56 | 0.0785 | 0.19829 | 0.9062 | 0.0112 | 3.322 / 3.317 | 0.0004 | 0.773 | PASS |
| `w4_rtn` | 6.00 | 0.0652 | 0.10184 | 0.7775 | 0.1398 | 2.709 / 2.721 | 0.0041 | -1.595 | PASS |
| `w4_hqq` | 6.00 | 0.0608 | 0.04141 | 0.8804 | 0.0370 | 3.299 / 3.295 | 0.0038 | 0.262 | PASS |

_Total benchmark elapsed (CPU, 1 thread): 63.90s_

## 4. Key Findings & Failure Modes

1. **Price-ratio crossover governs NVIDIA heterogeneous P/D:** At `cost_model.py` snapshot rates (`$6.69` vs `$4.39` = `1.524x < 1.667x`), homogeneous `GB200 FP4` (`$0.5484/1M` at `3:1`) edges out `(GB200 FP4-P, H200 FP4-D)` (`$0.5924/1M`). Above `c_GB200 / c_H200 = 8000 / 4800 = 1.667x` (e.g., `2.0x` rack rates `$8.78/$4.39`), `(GB200 FP4-P, H200 FP4-D)` saves **`+14.3%`** vs the best homogeneous FP4 baseline (`$0.6169` vs `$0.7197`) and **`+52.6%`** vs homogeneous `GB200 FP8` (`$1.3024`). On the NVIDIA-only `2.0x` Pareto frontier, `(gb200:nvfp4 -> gb200:nvfp4)` (`8.09 ms`, `$0.7197/1M`) trades off against `(gb200:mxfp4 -> h200:mxfp4)` (`12.74 ms`, `$0.5884/1M`).
2. **Unfused requantization is minor on NVLink, wire BW dominates on RDMA:** Across `16 x 8192` `L3-70B` KV, unfused 1-pass requantization adds `5.24 ms` (P) + `8.74 ms` (D), shifting blended `$/1M` by `+$0.0003` (`<0.2%`). Dropping wire bandwidth from `450 GB/s` NVLink to `50 GB/s` RDMA increases KV wire latency `9x` (`47.7 -> 429.5 ms` in FP8 vs `26.8 -> 241.6 ms` in NVFP4).
3. **Frozen NVFP4 `s_32` clips unseen decode KV outliers:** Because `FP4_E2M1_MAX * FP8_E4M3_MAX * s_32_prefill = prefill_amax`, any decode outlier above `prefill_amax` hard-clips. In the live 2-layer CPU test (`12x` post-projection decode KV spike, `5.90x` realized `D/P amax` drift), `nvfp4_static` clips **`2.34%`** of decode KV elements, inflating decode KV relative L2 error to **`0.6915`** and collapsing min logit cosine similarity to **`0.6208`**. Switching to per-step `nvfp4_dynamic` (`0.00%` clip, KV L2 `0.1024`, min cos `0.9496`), `mxfp4` (`0.00%` clip, KV L2 `0.1651`), or `mixfp4` (`0.00%` clip, KV L2 `0.0915`) eliminates clipping entirely.
4. **Quantized drafting stays strictly lossless (`TV <= 0.01`):** Across all 7 `DFlashBlockDrafter` formats (`fp32`, `fp8_e4m3`, `nvfp4`, `mxfp4`, `mixfp4`, `w4_rtn`, `w4_hqq`) verified with `16,000` trials of `exact_speculative_verify`, slot-0 TV distance stays within **`0.0004 - 0.0041`** even when `nvfp4` suffers `delta_alpha = 0.2863` on random Gaussian weights. Under analytical cost modeling, `EAGLE-3`'s 6 serial draft passes (`c_d = 0.195`) tolerate larger `delta_alpha` (`0.0283`) than 1-pass `DFlash` (`c_d = 0.083`, max `delta_alpha = 0.0120`).
5. **Minor artifact note:** On the single random initialization in Table 7, `fp8_e4m3` slightly increased overlap acceptance (`0.9194` vs `0.9173` FP32), clamped to `delta_alpha = 0.0000`. That reflects benign quantization noise on a single synthetic sample, not a general accuracy gain.

## 5. Limitations & GPU Validation Next Steps

- **No hardware measurements:** Analytical rooflines omit kernel-launch tails on small tensors, dynamic KV page fragmentation, EP all-to-all/all-reduce collectives (`TP=4`), dual-checkpoint HBM/host staging overhead, and real network congestion.
- **Synthetic CPU checks only:** Table 6 uses a 2-layer randomly initialized GQA model; Table 7 uses a randomly initialized `DFlashBlockDrafter` with `V=4, B=3`. Production accuracy (`MMLU-Pro`, `GSM8K`, `LiveCodeBench`), acceptance rate (`delta_alpha`) on trained drafters, and fused P->KV epilogue kernels require real GPU validation (e.g., Blackwell `sm_100`/`sm_120` prefill + `H200` weight-only FP4 decode over `NIXL`/`llm-d`/`Dynamo`).

## 6. Cited Literature & Sources

- `Splitwise` (`arXiv:2311.18677`)
- `DistServe` (`arXiv:2401.09670`)
- `NVFP4` (`arXiv:2509.25149`)
- `MixFP4` (`arXiv:2605.31035`)
- `DFlash` (Chen et al., 2026, `arXiv:2602.06036`)
- `EAGLE-3` (Li et al., 2025, `arXiv:2503.01840`)
- Speculative decoding rejection sampling (Leviathan et al., 2023, `arXiv:2211.17192`)
- `HQQ` (Badri & Shaji, 2023)
- Hardware specs & cloud pricing/TDP URLs: see [`src/inference_frontier/cost_model.py`](../../src/inference_frontier/cost_model.py) (`PRICING_SNAPSHOT_DATE = "2026-12-24"`).
