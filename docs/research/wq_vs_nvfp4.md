# Head-to-Head Comparison: Weight-Only INT4 (`RTN`/`AWQ`/`GPTQ`/`HQQ`) vs. Microscaling FP4 (`MXFP4`/`NVFP4`/`MixFP4`)

Reference implementation: [`src/inference_frontier/wq_vs_nvfp4.py`](../../src/inference_frontier/wq_vs_nvfp4.py) · Tests: [`tests/test_wq_vs_nvfp4.py`](../../tests/test_wq_vs_nvfp4.py) · Reuses exact quantizers from [`weight_quant.py`](../../src/inference_frontier/weight_quant.py) and [`nvfp4.py`](../../src/inference_frontier/nvfp4.py).

> **Scope note:** All benchmarks below measure a synthetic PyTorch CPU linear layer `Y = X @ W^T` (`(512, 512)`, `n_cal=1024`, `n_eval=512`, `seed=0`, 1 CPU thread). These are **not** full-LLM perplexity evaluations or physical GPU Tensor Core latencies.

## 1. Motivation & Experimental Setup

Both weight-only INT4 PTQ and hardware microscaling FP4 target the **`4.25–4.56` bits/weight** envelope, yet they allocate bits very differently:

- **Weight-only asymmetric INT4** (`weight_quant.py`) uses coarse groups (`g=128` at `4.2500` bpw; `g=64` at `4.5000` bpw), 16 uniform asymmetric levels, and high-precision FP16 scale + FP16 continuous zero-point metadata (`+32/g` bpw). Calibration-aware methods (`AWQ`, `GPTQ`) exploit activation statistics `X_cal`; `HQQ` applies calibration-free `L_0.7` shrinkage.
- **Microscaling FP4** (`nvfp4.py`) uses fine blocks (`b=32` for `MXFP4` at `4.2500` bpw; `b=16` for `NVFP4` at `4.5001` bpw and `MixFP4` at `4.5626` bpw), 15 distinct symmetric levels (`E2M1`, or adaptive `E2M1` vs. symmetric `INT4/E1M2` `{-7..7}` in `MixFP4`), and compact 8-bit block scales (`E8M0` power-of-two or `FP8 E4M3fn` + scalar `FP32`). Because they are symmetric and fine-grained, these formats also apply directly to dynamic **`W4A4` activations**.

To isolate distribution vs. calibration effects without confounding scale differences, all three regimes normalize `W` to `std = 1 / sqrt(in_features)` on the exact same `(512, 512)` shape:

1. **Regime (a) — Gaussian weights + isotropic activations:** `W ~ N(0, 1/512)`, `X_cal, X_eval ~ N(0, 1)`. Zero outliers, well-conditioned isotropic Hessian (`H ≈ 2I`).
2. **Regime (b) — Heavy-tailed Student-t weights + correlated salient channels:** Delegates directly to [`weight_quant.generate_synthetic_layer`](../../src/inference_frontier/weight_quant.py#L533-L613) (`df=3.5`, low-rank `X` with `rank=128`, `noise=0.25`, `8` salient channels at `10x-20x` variance).
3. **Regime (c) — Uniform weights + activation outliers:** `W ~ U(-sqrt(3/512), +sqrt(3/512))`, independent Gaussian `X` with `8` salient channels (`1.56%`) at `10x-20x` variance.

Row-major flattening in `nvfp4.py` keeps every 16- or 32-element block strictly inside a single row (along `in_features`, matching `weight_quant.py`'s grouping axis for `W` and per-token blocks along the contraction axis for `X_eval`).

## 2. Reproducible CPU Benchmark Output

Command:
```bash
OMP_NUM_THREADS=1 PYTHONPATH=src .venv/bin/python -c "from inference_frontier.wq_vs_nvfp4 import run_benchmark; print(run_benchmark())"
```

Exact output:

### Head-to-Head: Weight-Only INT4 vs. Microscaling FP4 (CPU, 1 Thread)

> Environment: `x86_64`, `Python 3.12.16`, `PyTorch 2.16.0+cpu`, CPU-only (1 thread), runtime `7.69s`.
>
> **Scope note:** Synthetic PyTorch CPU linear-layer check `Y = X @ W^T` on `W` shape `(512, 512)` with `n_cal=1024` and held-out `n_eval=512` (`seed=0`), reusing the exact quantizers from `weight_quant.py` and `nvfp4.py`. These are **not** full-LLM perplexity evaluations or physical GPU Tensor Core latency measurements. `NVFP4`/`MixFP4` row-major flattening keeps blocks contiguous along `in_features` whenever `in_features` is divisible by 16/32.

### Exact Metadata & Effective BPW Accounting (`(512, 512)` Weight Matrix)

| Format | Family | G/B | Code | Block Scale | Zero-Pt | Tag | Tensor Scale | Pad | Eff. bpw | vs. FP16 | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `INT4 asym (g=128)` | RTN / AWQ / GPTQ / HQQ | 128 | 4.0000 | 0.1250 | 0.1250 | 0.0000 | 0.000000 | 0.0000 | 4.2500 | 3.76x | FP16 scale + FP16 zero; AWQ/GPTQ use X_cal |
| `INT4 asym (g=64)` | RTN / AWQ / GPTQ / HQQ | 64 | 4.0000 | 0.2500 | 0.2500 | 0.0000 | 0.000000 | 0.0000 | 4.5000 | 3.56x | FP16 scale + FP16 zero; AWQ/GPTQ use X_cal |
| `MXFP4 (b=32)` | Microscaling FP4 | 32 | 4.0000 | 0.2500 | 0.0000 | 0.0000 | 0.000000 | 0.0000 | 4.2500 | 3.76x | E2M1 + E8M0 pow2 scale |
| `NVFP4 (b=16)` | Microscaling FP4 | 16 | 4.0000 | 0.5000 | 0.0000 | 0.0000 | 0.000122 | 0.0000 | 4.5001 | 3.56x | E2M1 + E4M3 scale + FP32 s_32 |
| `MixFP4 (b=16)` | Microscaling FP4 | 16 | 4.0000 | 0.5000 | 0.0000 | 0.0625 | 0.000122 | 0.0000 | 4.5626 | 3.51x | E2M1/INT4 + 1b tag + E4M3 + FP32 s_32 |

> **Accounting notes:** `MixFP4Tensor` in `nvfp4.py` stores an explicit 1-bit `format_tag` per 16-element block (`+0.0625` bpw) plus one FP32 `global_scale` (`+32/262144 = +0.000122` bpw); `NVFP4Tensor` adds the same FP32 `global_scale` (excluded from its `.bits_per_element` property). `AWQ` assumes `s_c` is fused into the preceding layer (unfused FP16 adds `+0.0312` bpw). `GPTQ` uses `act_order=True` (unpermuted `int32 g_idx` adds `+0.0625` bpw). Packing INT4 zero-points instead of FP16 reduces `INT4 asym` to `4.1563` bpw (`g=128`) / `4.3125` bpw (`g=64`).

### Regime (a): Gaussian Weights + Isotropic Activations (Weight-Only, W4A32)

> `W ~ N(0, 1/in_features)`, `X_cal, X_eval ~ N(0, 1)` (no outliers, isotropic well-conditioned Hessian).

| Format | Mode | Calib | Group/Block | Eff. bpw | Weight SQNR (dB) | Output SQNR (dB) | Rel. L2 Out | W Quant (ms) | Notes |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| `RTN (g=128)` | `W4A32` | No | 128 | 4.2500 | 20.00 | 20.01 | 0.0999 | 7.5 | FP16 s+z |
| `AWQ (g=128)` | `W4A32` | Yes | 128 | 4.2500 | 19.99 | 20.02 | 0.0998 | 403.0 | FP16 s+z; s_c fused |
| `GPTQ (g=128)` | `W4A32` | Yes | 128 | 4.2500 | 18.57 | 18.57 | 0.1178 | 249.3 | FP16 s+z; act_order |
| `HQQ (g=128)` | `W4A32` | No | 128 | 4.2500 | 20.55 | 20.56 | 0.0937 | 396.8 | FP16 s+z |
| `RTN (g=64)` | `W4A32` | No | 64 | 4.5000 | 20.94 | 20.95 | 0.0897 | 2.1 | FP16 s+z |
| `AWQ (g=64)` | `W4A32` | Yes | 64 | 4.5000 | 20.94 | 20.94 | 0.0897 | 301.1 | FP16 s+z; s_c fused |
| `GPTQ (g=64)` | `W4A32` | Yes | 64 | 4.5000 | 19.51 | 19.54 | 0.1054 | 202.3 | FP16 s+z; act_order |
| `HQQ (g=64)` | `W4A32` | No | 64 | 4.5000 | 21.46 | 21.48 | 0.0844 | 417.5 | FP16 s+z |
| `MXFP4 (b=32)` | `W4A32` | No | 32 | 4.2500 | 18.52 | 18.54 | 0.1183 | 14.1 | E2M1 + E8M0 |
| `NVFP4 (b=16)` | `W4A32` | No | 16 | 4.5001 | 20.42 | 20.42 | 0.0952 | 16.6 | E2M1 + E4M3 + FP32 |
| `MixFP4 (b=16)` | `W4A32` | No | 16 | 4.5626 | 22.08 | 22.07 | 0.0788 | 34.3 | E2M1/INT4 + 1b tag (63.5% INT4) |

### Regime (b): Heavy-Tailed Student-t Weights + Correlated Salient Channels (Weight-Only, W4A32)

> Delegates to `weight_quant.generate_synthetic_layer`: Student-t `W` (`df=3.5`), correlated low-rank `X` (rank `128`, noise `0.25`), and `8` salient channels (`1.56%`) at `10x-20x` variance.

| Format | Mode | Calib | Group/Block | Eff. bpw | Weight SQNR (dB) | Output SQNR (dB) | Rel. L2 Out | W Quant (ms) | Notes |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| `RTN (g=128)` | `W4A32` | No | 128 | 4.2500 | 16.29 | 16.28 | 0.1535 | 2.1 | FP16 s+z |
| `AWQ (g=128)` | `W4A32` | Yes | 128 | 4.2500 | 16.21 | 16.73 | 0.1457 | 302.4 | FP16 s+z; s_c fused |
| `GPTQ (g=128)` | `W4A32` | Yes | 128 | 4.2500 | 13.10 | 22.66 | 0.0736 | 218.9 | FP16 s+z; act_order |
| `HQQ (g=128)` | `W4A32` | No | 128 | 4.2500 | 16.88 | 16.87 | 0.1433 | 453.4 | FP16 s+z |
| `RTN (g=64)` | `W4A32` | No | 64 | 4.5000 | 18.24 | 18.19 | 0.1232 | 2.0 | FP16 s+z |
| `AWQ (g=64)` | `W4A32` | Yes | 64 | 4.5000 | 18.12 | 18.67 | 0.1166 | 329.0 | FP16 s+z; s_c fused |
| `GPTQ (g=64)` | `W4A32` | Yes | 64 | 4.5000 | 14.97 | 24.61 | 0.0588 | 266.6 | FP16 s+z; act_order |
| `HQQ (g=64)` | `W4A32` | No | 64 | 4.5000 | 18.73 | 18.77 | 0.1152 | 505.4 | FP16 s+z |
| `MXFP4 (b=32)` | `W4A32` | No | 32 | 4.2500 | 16.84 | 16.84 | 0.1440 | 10.7 | E2M1 + E8M0 |
| `NVFP4 (b=16)` | `W4A32` | No | 16 | 4.5001 | 20.75 | 20.76 | 0.0916 | 22.2 | E2M1 + E4M3 + FP32 |
| `MixFP4 (b=16)` | `W4A32` | No | 16 | 4.5626 | 21.45 | 21.48 | 0.0844 | 28.6 | E2M1/INT4 + 1b tag (41.3% INT4) |

### Regime (c): Uniform Weights + Activation Outliers (Weight-Only, W4A32)

> `W ~ U(-sqrt(3/in_features), +sqrt(3/in_features))` (matched variance `1/in_features`), independent Gaussian `X` with `8` salient channels (`1.56%`) at `10x-20x` variance.

| Format | Mode | Calib | Group/Block | Eff. bpw | Weight SQNR (dB) | Output SQNR (dB) | Rel. L2 Out | W Quant (ms) | Notes |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| `RTN (g=128)` | `W4A32` | No | 128 | 4.2500 | 23.73 | 23.73 | 0.0651 | 2.5 | FP16 s+z |
| `AWQ (g=128)` | `W4A32` | Yes | 128 | 4.2500 | 23.64 | 23.95 | 0.0634 | 404.6 | FP16 s+z; s_c fused |
| `GPTQ (g=128)` | `W4A32` | Yes | 128 | 4.2500 | 21.57 | 21.93 | 0.0801 | 241.1 | FP16 s+z; act_order |
| `HQQ (g=128)` | `W4A32` | No | 128 | 4.2500 | 24.26 | 24.27 | 0.0612 | 472.3 | FP16 s+z |
| `RTN (g=64)` | `W4A32` | No | 64 | 4.5000 | 23.94 | 23.92 | 0.0637 | 7.7 | FP16 s+z |
| `AWQ (g=64)` | `W4A32` | Yes | 64 | 4.5000 | 23.82 | 24.25 | 0.0613 | 355.2 | FP16 s+z; s_c fused |
| `GPTQ (g=64)` | `W4A32` | Yes | 64 | 4.5000 | 21.80 | 22.15 | 0.0781 | 225.7 | FP16 s+z; act_order |
| `HQQ (g=64)` | `W4A32` | No | 64 | 4.5000 | 24.50 | 24.49 | 0.0596 | 479.9 | FP16 s+z |
| `MXFP4 (b=32)` | `W4A32` | No | 32 | 4.2500 | 19.37 | 19.36 | 0.1076 | 14.2 | E2M1 + E8M0 |
| `NVFP4 (b=16)` | `W4A32` | No | 16 | 4.5001 | 19.87 | 19.91 | 0.1011 | 20.3 | E2M1 + E4M3 + FP32 |
| `MixFP4 (b=16)` | `W4A32` | No | 16 | 4.5626 | 23.63 | 23.63 | 0.0658 | 34.8 | E2M1/INT4 + 1b tag (93.1% INT4) |

### W4A4 & NVFP4-Activation Comparison (Quantized Activations — Not Weight-Only)

> `W4A4-FP4` quantizes both `W` and held-out `X_eval` with the matching microscaling format (`MXFP4`/`NVFP4`/`MixFP4`); `W4A4-hybrid` pairs `weight_quant` (`g=64`) weights with `NVFP4` (`b=16`) activations in simulated FP32 matmul (NOT a fused hardware kernel). `W32A4-ref` isolates `NVFP4` activation quantization error with exact FP32 weights. `Act Quant (ms)` is dynamic per-batch `X_eval` quantization time, separate from offline `W Quant (ms)`.

| Regime | Format | Mode | W Eff. bpw | Act SQNR (dB) | Output SQNR (dB) | Rel. L2 Out | W Quant (ms) | Act Quant (ms) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| (a) Gaussian + Iso | `MXFP4 (W+A, b=32)` | `W4A4-FP4` | 4.2500 | 18.74 | 15.65 | 0.1651 | 14.1 | 13.8 |
| (a) Gaussian + Iso | `FP32 W + NVFP4 A` | `W32A4-ref` | 32.0000 | 20.44 | 20.42 | 0.0952 | 0.0 | 15.7 |
| (a) Gaussian + Iso | `NVFP4 (W+A, b=16)` | `W4A4-FP4` | 4.5001 | 20.44 | 17.41 | 0.1348 | 16.6 | 15.7 |
| (a) Gaussian + Iso | `MixFP4 (W+A, b=16)` | `W4A4-FP4` | 4.5626 | 22.10 | 19.08 | 0.1112 | 34.3 | 30.6 |
| (a) Gaussian + Iso | `RTN (g=64) + NVFP4 A` | `W4A4-hybrid` | 4.5000 | 20.44 | 17.69 | 0.1304 | 2.1 | 15.7 |
| (a) Gaussian + Iso | `AWQ (g=64) + NVFP4 A` | `W4A4-hybrid` | 4.5000 | 20.44 | 17.68 | 0.1306 | 301.1 | 15.7 |
| (a) Gaussian + Iso | `GPTQ (g=64) + NVFP4 A` | `W4A4-hybrid` | 4.5000 | 20.44 | 16.95 | 0.1420 | 202.3 | 15.7 |
| (a) Gaussian + Iso | `HQQ (g=64) + NVFP4 A` | `W4A4-hybrid` | 4.5000 | 20.44 | 17.95 | 0.1266 | 417.5 | 15.7 |
| (b) Student-t + Corr | `MXFP4 (W+A, b=32)` | `W4A4-FP4` | 4.2500 | 17.48 | 14.15 | 0.1961 | 10.7 | 11.0 |
| (b) Student-t + Corr | `FP32 W + NVFP4 A` | `W32A4-ref` | 32.0000 | 20.63 | 20.63 | 0.0930 | 0.0 | 38.6 |
| (b) Student-t + Corr | `NVFP4 (W+A, b=16)` | `W4A4-FP4` | 4.5001 | 20.63 | 17.71 | 0.1302 | 22.2 | 38.6 |
| (b) Student-t + Corr | `MixFP4 (W+A, b=16)` | `W4A4-FP4` | 4.5626 | 21.88 | 18.67 | 0.1166 | 28.6 | 64.1 |
| (b) Student-t + Corr | `RTN (g=64) + NVFP4 A` | `W4A4-hybrid` | 4.5000 | 20.63 | 16.24 | 0.1542 | 2.0 | 38.6 |
| (b) Student-t + Corr | `AWQ (g=64) + NVFP4 A` | `W4A4-hybrid` | 4.5000 | 20.63 | 16.54 | 0.1490 | 329.0 | 38.6 |
| (b) Student-t + Corr | `GPTQ (g=64) + NVFP4 A` | `W4A4-hybrid` | 4.5000 | 20.63 | 19.09 | 0.1110 | 266.6 | 38.6 |
| (b) Student-t + Corr | `HQQ (g=64) + NVFP4 A` | `W4A4-hybrid` | 4.5000 | 20.63 | 16.62 | 0.1476 | 505.4 | 38.6 |
| (c) Uniform + Outliers | `MXFP4 (W+A, b=32)` | `W4A4-FP4` | 4.2500 | 17.42 | 15.41 | 0.1697 | 14.2 | 16.9 |
| (c) Uniform + Outliers | `FP32 W + NVFP4 A` | `W32A4-ref` | 32.0000 | 20.62 | 20.64 | 0.0929 | 0.0 | 19.0 |
| (c) Uniform + Outliers | `NVFP4 (W+A, b=16)` | `W4A4-FP4` | 4.5001 | 20.62 | 17.23 | 0.1376 | 20.3 | 19.0 |
| (c) Uniform + Outliers | `MixFP4 (W+A, b=16)` | `W4A4-FP4` | 4.5626 | 21.83 | 19.62 | 0.1044 | 34.8 | 27.7 |
| (c) Uniform + Outliers | `RTN (g=64) + NVFP4 A` | `W4A4-hybrid` | 4.5000 | 20.62 | 18.96 | 0.1128 | 7.7 | 19.0 |
| (c) Uniform + Outliers | `AWQ (g=64) + NVFP4 A` | `W4A4-hybrid` | 4.5000 | 20.62 | 19.06 | 0.1114 | 355.2 | 19.0 |
| (c) Uniform + Outliers | `GPTQ (g=64) + NVFP4 A` | `W4A4-hybrid` | 4.5000 | 20.62 | 18.31 | 0.1215 | 225.7 | 19.0 |
| (c) Uniform + Outliers | `HQQ (g=64) + NVFP4 A` | `W4A4-hybrid` | 4.5000 | 20.62 | 19.15 | 0.1103 | 479.9 | 19.0 |

### Cross-Regime Summary (Best Output SQNR by Bit Budget & Mode)

| Regime | Best W4A32 @ <=4.25 bpw | Best W4A32 @ 4.50-4.56 bpw | Best W4A4 (incl. hybrid) | Best W4A4-FP4 (symmetric) |
|---|---|---|---|---|
| (a) Gaussian + Iso | `HQQ (g=128)` (20.56 dB) | `MixFP4 (b=16)` (22.07 dB) | `MixFP4 (W+A, b=16)` (19.08 dB) | `MixFP4 (W+A, b=16)` (19.08 dB) |
| (b) Student-t + Corr | `GPTQ (g=128)` (22.66 dB) | `GPTQ (g=64)` (24.61 dB) | `GPTQ (g=64) + NVFP4 A` (19.09 dB) | `MixFP4 (W+A, b=16)` (18.67 dB) |
| (c) Uniform + Outliers | `HQQ (g=128)` (24.27 dB) | `HQQ (g=64)` (24.49 dB) | `MixFP4 (W+A, b=16)` (19.62 dB) | `MixFP4 (W+A, b=16)` (19.62 dB) |

## 3. Key Observations

1. **No single 4-bit format wins across all weight distributions (W4A32):**
   - **Heavy-tailed + correlated activations (`(b)`):** `GPTQ` dominates by a wide margin — `+5.82 dB` over `MXFP4` at `4.2500` bpw (`22.66` vs. `16.84 dB`) and `+3.13 dB` over `MixFP4` / `+3.85 dB` over `NVFP4` at `4.50–4.56` bpw (`24.61` vs. `21.48` / `20.76 dB`). All eight `RTN`/`AWQ`/`GPTQ`/`HQQ` rows reproduce [`docs/research/weight_quant.md`](weight_quant.md) identically.
   - **Calibration-free heavy tails (`(b)` excluding `GPTQ`/`AWQ`):** Microscaling flips the ranking. `NVFP4 (b=16)` beats `HQQ (g=64)` by **`+1.99 dB`** (`20.76` vs. `18.77 dB`) and `RTN (g=64)` by `+2.57 dB`, because block-16 `E2M1` isolates Student-t outliers far better than group-64 uniform INT4. At `4.2500` bpw, `MXFP4 (b=32)` nearly ties `HQQ (g=128)` (`16.84` vs. `16.87 dB`) and beats `RTN` by `+0.56 dB`.
   - **Gaussian isotropic (`(a)`):** At `4.2500` bpw, `HQQ (g=128)` leads (`20.56 dB`, `+2.02 dB` over `MXFP4`, `+0.55 dB` over `RTN`); at `4.5000` bpw, `HQQ (g=64)` beats `NVFP4 (b=16)` by `+1.06 dB` (`21.48` vs. `20.42 dB`). Only `MixFP4 (b=16)` (`4.5626` bpw, `63.5%` INT4 blocks) edges past `HQQ (g=64)` (`22.07 dB`, `+0.59 dB`).
   - **Uniform weights (`(c)`):** Uniform asymmetric INT4 shines: `HQQ (g=128)` beats `MXFP4` by **`+4.91 dB`** (`24.27` vs. `19.36 dB`), and `HQQ (g=64)` beats `NVFP4` by **`+4.58 dB`** (`24.49` vs. `19.91 dB`) and `MixFP4` by `+0.86 dB`. `MixFP4` switches **`93.1%`** of blocks to `INT4/E1M2`, recovering **`+3.72 dB`** over `NVFP4` (matching `RESULTS.md §1`).
2. **`GPTQ` hurts when activations are uncorrelated:** At `n_cal=1024, d=512`, `GPTQ (g=128)` drops `-1.44 dB` below `RTN` in `(a)` (`18.57` vs. `20.01 dB`) and `GPTQ (g=64)` drops `-1.77 dB` in `(c)` (`22.15` vs. `23.92 dB`). Without cross-channel activation redundancy to absorb projected weight errors, empirical off-diagonal Hessian noise degrades weight quality.
3. **`MixFP4` adapts automatically across tails:** Its `INT4/E1M2` block share tracks weight kurtosis monotonically: **`41.3%`** on heavy-tailed Student-t `(b)` -> **`63.5%`** on Gaussian `(a)` -> **`93.1%`** on uniform `(c)`, delivering `+0.72 dB` / `+1.65 dB` / `+3.72 dB` over `NVFP4` for `+0.0625` bpw (`+1.4%` bits) in `nvfp4.py`.
4. **In `W4A4`, activation quantization becomes the ceiling:** Adding `NVFP4` activations caps output SQNR at `~20.4–20.6 dB` (`W32A4-ref`). Consequently, `GPTQ (g=64) + NVFP4 A` drops **`-5.52 dB`** from `GPTQ W4A32` in `(b)` (`24.61 -> 19.09 dB`), though it still leads `NVFP4 (W+A)` (`17.71 dB`) by `+1.38 dB`. Under outlier channels, `MXFP4` activation SQNR drops `-1.32 dB` (`18.74 dB` in `(a)` -> `17.42 dB` in `(c)`), while `NVFP4` (`20.44 -> 20.62 dB`) and `MixFP4` (`21.83–22.10 dB`) stay resilient due to `block_size=16` + `E4M3` scaling.
5. **CPU quantization runtime (reference PyTorch, not GPU kernels):** Calibration-free `RTN` (`2.0–7.7 ms`), `MXFP4` (`10.7–14.2 ms`), `NVFP4` (`16.6–22.2 ms`), and `MixFP4` (`28.6–34.8 ms`) are ~6–250× faster to quantize than iterative/Cholesky `GPTQ` (`202.3–266.6 ms`), grid-search `AWQ` (`301.1–404.6 ms`), and `HQQ` (`396.8–505.4 ms`). Note `MixFP4` and `NVFP4` dynamic `Act Quant (ms)` reflect CPU simulation overhead (`11.0–64.1 ms`, including visible single-thread CPU jitter on `(b)`); native Blackwell FP4 Tensor Cores target fused W4A4 throughput rather than weight-only bandwidth savings.

## 4. Cited Sources

Only verified sources already documented in this repository are cited:

1. **AWQ:** Ji Lin et al., *"AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration,"* MLSys 2024, [`arXiv:2306.00978`](https://arxiv.org/abs/2306.00978).
2. **GPTQ:** Elias Frantar et al., *"GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers,"* ICLR 2023, [`arXiv:2210.17323`](https://arxiv.org/abs/2210.17323).
3. **HQQ:** Hicham Badri and Appu Shaji, *"Half-Quadratic Quantization of Large Machine Learning Models,"* Mobius Labs, November 2023, [mobiusml.github.io/hqq_blog](https://mobiusml.github.io/hqq_blog/).
4. **NVFP4:** NVIDIA et al., *"Pretraining Large Language Models with NVFP4,"* [`arXiv:2509.25149`](https://arxiv.org/abs/2509.25149) (cited in [`docs/COST_EFFECTIVE_INFERENCE_2026.md`](../COST_EFFECTIVE_INFERENCE_2026.md)).
5. **MixFP4:** Zou et al., *"MixFP4: Enhancing NVFP4 with Adaptive FP4/INT4 Block Representations,"* [`arXiv:2605.31035`](https://arxiv.org/abs/2605.31035) (cited in [`docs/COST_EFFECTIVE_INFERENCE_2026.md`](../COST_EFFECTIVE_INFERENCE_2026.md)). Note: the paper proposes repurposing the `E4M3` sign bit as the mode flag, whereas `nvfp4.MixFP4Tensor` stores an explicit 1-bit `format_tag` (`4.5626` eff. bpw including `global_scale`).
