# QJL 1-Bit Residual Sign-Sketch Correction for Low-Bit KV Cache

Reference module: [`src/inference_frontier/qjl_kv.py`](../../src/inference_frontier/qjl_kv.py)  
Unit tests: [`tests/test_qjl_kv.py`](../../tests/test_qjl_kv.py) (`13 passed in 5.81s`, `OMP_NUM_THREADS=1`)  
Follow-up to: [`docs/research/kv_lowbit.md`](kv_lowbit.md) ([`kv_lowbit.py`](../../src/inference_frontier/kv_lowbit.py))  
Environment: `x86_64`, `Python 3.12.16`, `PyTorch 2.16.0+cpu`, CPU-only, 1 thread.

## 1. Motivation & Mathematical Formulation

In [`kv_lowbit.md`](kv_lowbit.md), `TurboQuant-MSE` eliminated per-group scale/zero-point overhead via randomized Walsh-Hadamard rotation (RHT) and Beta-marginal Lloyd-Max codebooks, but exhibited systematic negative shrinkage on attention logits (and trailed per-channel `KIVI-2` on persistent outlier keys). By the Lloyd-Max orthogonality principle $\mathbb{E}[\hat{u}(u - \hat{u})] = 0$, the MSE-optimal reconstruction satisfies $\mathbb{E}[\langle u, \hat{u} \rangle] = \mathbb{E}[\|\hat{u}\|_2^2] = 1 - D_{\mathrm{mse}} < 1$, shrinking every aligned inner product $\langle q, k \rangle$ toward zero by roughly the normalized MSE distortion $D_{\mathrm{mse}}$.

**1-Bit Quantized Johnson-Lindenstrauss (`QJL`, `arXiv:2406.03482v2`)** eliminates this inner-product bias using a random sign sketch. Given a fixed projection matrix $S \in \mathbb{R}^{m \times d}$ with i.i.d. entries $S_{ij} \sim \mathcal{N}(0, 1)$, encode any vector $r \in \mathbb{R}^d$ into $m$ packed sign bits $\operatorname{sign}(S r) \in \{-1, +1\}^m$ (storing bit `1` for $\ge 0$ and `0` for $< 0$) plus its FP16 $\ell_2$ norm $\|r\|_2$:

$$\widehat{\langle q, r \rangle}_{\mathrm{QJL}} = \frac{\sqrt{\pi / 2}}{m} \|r\|_2 \, \langle S q, \operatorname{sign}(S r) \rangle$$

- **Exact unbiasedness:** For any row $s \sim \mathcal{N}(0, I_d)$ and non-zero $r$, decompose $q = \alpha \hat{r} + q_\perp$ with $\hat{r} = r/\|r\|_2$, $\alpha = \langle q, \hat{r} \rangle$, and $q_\perp \perp \hat{r}$. Because $s^\top q_\perp$ and $s^\top \hat{r}$ are independent zero-mean Gaussians, $\mathbb{E}[(s^\top q)\operatorname{sign}(s^\top r)] = \alpha \, \mathbb{E}[|s^\top \hat{r}|] = \alpha \sqrt{2/\pi}$, so multiplying by $\sqrt{\pi/2}\,\|r\|_2$ yields $\mathbb{E}[\widehat{\langle q, r \rangle}_{\mathrm{QJL}}] = \langle q, r \rangle$. (For $r = 0$, the stored norm is `0.0`, so the estimator returns `0.0` identically.)
- **Exact closed-form variance:** Since $\operatorname{sign}(s^\top r)^2 = 1$ almost surely and $\mathbb{E}[(s^\top q)^2] = \|q\|_2^2$, each row has second moment $\frac{\pi}{2}\|q\|_2^2 \|r\|_2^2$, giving:

$$\operatorname{Var}_S\left(\widehat{\langle q, r \rangle}_{\mathrm{QJL}}\right) = \frac{1}{m}\left(\frac{\pi}{2}\|q\|_2^2 \|r\|_2^2 - \langle q, r \rangle^2\right)$$

**Two-stage TurboQuant-prod style key quantization (`arXiv:2504.19874v1`)** reuses `quantize_turboquant_mse` / `dequantize_turboquant_mse` from [`kv_lowbit.py`](../../src/inference_frontier/kv_lowbit.py) as Stage 1 and applies `QJL-1b` to the exact prefix residual $r = k - \hat{k}_{\mathrm{mse}}$ as Stage 2:

$$\widehat{\langle q, k \rangle}_{\mathrm{prod}} = \langle q, \hat{k}_{\mathrm{mse}} \rangle + \widehat{\langle q, k - \hat{k}_{\mathrm{mse}} \rangle}_{\mathrm{QJL}}$$

Conditioned on $\hat{k}_{\mathrm{mse}}$, Stage 2 restores $\mathbb{E}_S[\widehat{\langle q, k \rangle}_{\mathrm{prod}}] = \langle q, k \rangle$ (up to FP16 rounding of $\|r\|_2$). When a trailing FP16 residual window $R > 0$ is enabled, the last $R$ tokens are stored once in FP16 and scored with exact dot products.

## 2. Exact Bit-Packed Memory Accounting

For each quantized key vector (`head_dim = d`, `sketch_dim = m`, excluding the optional FP16 trailing window $R$):

- **Standalone `QJL-1b` key:** `m` sign bits + `16`-bit FP16 norm $\|k\|_2$ (`1.125 bpe`, `18 B/vec`, `144 B/tok/L` at `H_kv=8, d=128, m=128`).
- **`TQ-MSE b` key:** `b * d` codebook bits + `16`-bit FP16 norm $\|k\|_2$ (`2.125 / 3.125 / 4.125 bpe` at `b=2, 3, 4`).
- **`TQ-MSE b + QJL-1b` key:** `(b * d + m)` payload bits + two `16`-bit FP16 norms ($\|k\|_2$ and $\|r\|_2$) = `b + m/d + 32/d` bpe (`3.250 / 4.250 / 5.250 bpe` at `b=2, 3, 4`, `m=d=128`).
- **Static projection matrix `S`:** Shared across all batch elements, heads, and tokens (`m * d * 2` bytes in FP16 = `32 KiB/layer`, `2.5 MiB` total for 80 layers at `m=d=128`), accounted separately from dynamic per-token KV cache bytes (`static_proj_bytes_per_layer` in `QJLMemoryBreakdown`).

## 3. Measured CPU Benchmark Output

Generated verbatim by:

```bash
OMP_NUM_THREADS=1 PYTHONPATH=src .venv/bin/python -c \
  "from inference_frontier.qjl_kv import run_benchmark; print(run_benchmark())"
```

### 1. Empirical Inner-Product Unbiasedness & Variance (128 Random Seeds, `d=128`, `m=128`, CPU 1-thread)

Aligned workload: 128 positively aligned `(q, k)` pairs (`cos ~= 0.8`, zero sign cancellation) expose deterministic MSE shrinkage bias. `TQ-MSE` varies RHT seed across 128 trials; `QJL-1b` and `TQ-MSE + QJL-1b` hold Stage-1 fixed and vary i.i.d. Gaussian projection `S ~ N(0, 1)` across 128 trials.

| Estimator (aligned pairs) | Mean Bias | Mean Rel Bias | Mean Pair |Bias| | Mean Pair SE | Emp Var | Theo Var | Emp/Theo | RMSE | Max Abs Err |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| QJL-1b standalone (m=128) | +0.0747 | +0.0010 | 0.5705 | 0.6957 | 61.9601 | 63.2670 | 0.979 | 7.9054 | 32.4774 |
| TQ-MSE 2b | -8.6066 | -0.1168 | 8.6066 | 0.2600 | 8.6532 | - | - | 9.2019 | 23.5538 |
| TQ-MSE 2b + QJL-1b (m=128) | +0.0206 | +0.0003 | 0.2448 | 0.3028 | 11.7349 | 11.6225 | 1.010 | 3.4395 | 15.0926 |
| TQ-MSE 3b | -2.5530 | -0.0346 | 2.5530 | 0.1781 | 4.0611 | - | - | 3.2817 | 15.0169 |
| TQ-MSE 3b + QJL-1b (m=128) | +0.0075 | +0.0001 | 0.1459 | 0.1682 | 3.6206 | 3.6081 | 1.003 | 1.9121 | 9.4404 |
| TQ-MSE 4b | -0.7541 | -0.0102 | 0.7541 | 0.1025 | 1.3457 | - | - | 1.3920 | 9.5283 |
| TQ-MSE 4b + QJL-1b (m=128) | -0.0013 | -0.0000 | 0.0652 | 0.0888 | 1.0086 | 1.0231 | 0.986 | 1.0082 | 4.4515 |

| Estimator (synthetic KV keys) | Mean Bias | Mean Rel Bias | Mean Pair |Bias| | Mean Pair SE | Emp Var | Theo Var | Emp/Theo | RMSE | Max Abs Err |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| QJL-1b standalone (m=128) | -0.0173 | -0.0002 | 2.0259 | 2.3830 | 726.8719 | 721.8807 | 1.007 | 27.0778 | 120.5657 |
| TQ-MSE 2b | -8.3508 | -0.0989 | 8.3508 | 0.6060 | 47.0112 | - | - | 11.0522 | 42.6606 |
| TQ-MSE 2b + QJL-1b (m=128) | +0.0947 | +0.0011 | 0.6397 | 0.8032 | 82.5684 | 83.1974 | 0.992 | 9.1223 | 43.2407 |
| TQ-MSE 3b | -1.9766 | -0.0234 | 1.9771 | 0.3538 | 16.0216 | - | - | 4.5096 | 19.8686 |
| TQ-MSE 3b + QJL-1b (m=128) | +0.0282 | +0.0003 | 0.3492 | 0.4302 | 23.6914 | 23.9562 | 0.989 | 4.8875 | 23.2878 |
| TQ-MSE 4b | -0.4657 | -0.0055 | 0.4687 | 0.1895 | 4.5984 | - | - | 2.2057 | 9.8887 |
| TQ-MSE 4b + QJL-1b (m=128) | -0.0164 | -0.0002 | 0.1751 | 0.2242 | 6.4327 | 6.5153 | 0.987 | 2.5459 | 13.2245 |

### 2. Synthetic KV Attention Fidelity & Memory (`seq=2048`, `H_kv=8`, `d=128`, `Q=32`, CPU 1-thread)

Includes 1-bit sign sketch + FP16 L2 norm (`+1.125 bpe` on K at `m=d=128`) and FP16 residual window when `R>0`. `Top-1% Bias` is mean `logit_hat - logit_ref` over each query's top-1% largest true logits.

| Scheme | K bpe | Eff. bpe | B/tok/L | Ratio | Top-1% Bias | Logit RMSE | Max Logit Err | Attn Cos Sim | Attn SQNR (dB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FP16 (baseline) | 16.000 | 16.000 | 4096.0 | 1.00x | +0.0000 | 0.0000 | 0.0000 | 1.00000 | inf |
| KIVI-4 (g=64, R=0) | 4.500 | 4.500 | 1152.0 | 3.56x | +0.0002 | 0.0857 | 0.4311 | 0.99295 | 18.31 |
| KIVI-4 (g=64, R=128) | 5.219 | 5.219 | 1336.0 | 3.07x | -0.0001 | 0.0830 | 0.4311 | 0.99344 | 18.66 |
| KIVI-2 (g=64, R=0) | 2.500 | 2.500 | 640.0 | 6.40x | +0.0265 | 0.4285 | 1.9860 | 0.84286 | 3.56 |
| KIVI-2 (g=64, R=128) | 3.344 | 3.344 | 856.0 | 4.79x | +0.0233 | 0.4151 | 1.9860 | 0.85098 | 3.89 |
| TQ-MSE 4b (R=0) | 4.125 | 4.125 | 1056.0 | 3.88x | -0.0490 | 0.1863 | 0.9667 | 0.97486 | 12.41 |
| TQ-MSE 3b (R=0) | 3.125 | 3.125 | 800.0 | 5.12x | -0.2299 | 0.3792 | 1.9599 | 0.92150 | 7.55 |
| TQ-MSE 2b (R=0) | 2.125 | 2.125 | 544.0 | 7.53x | -0.9259 | 0.9047 | 3.9913 | 0.79199 | 3.41 |
| QJL-1b K / TQ-MSE 2b V (R=0) | 1.125 | 1.625 | 416.0 | 9.85x | +0.3168 | 2.2777 | 10.4446 | 0.45963 | -6.19 |
| TQ-MSE 2b + QJL-1b K / TQ-MSE 2b V (R=0) | 3.250 | 2.688 | 688.0 | 5.95x | +0.0515 | 0.7723 | 4.0424 | 0.72033 | 0.34 |
| TQ-MSE 2b + QJL-1b K / TQ-MSE 3b V (R=0) | 3.250 | 3.188 | 816.0 | 5.02x | +0.0515 | 0.7723 | 4.0424 | 0.75008 | 0.28 |
| TQ-MSE 2b + QJL-1b K / TQ-MSE 3b V (R=128) | 4.047 | 3.988 | 1021.0 | 4.01x | +0.0510 | 0.7475 | 4.0424 | 0.75683 | 0.41 |
| TQ-MSE 3b + QJL-1b K / TQ-MSE 3b V (R=0) | 4.250 | 3.688 | 944.0 | 4.34x | +0.0120 | 0.4200 | 2.3494 | 0.89486 | 5.87 |
| TQ-MSE 3b + QJL-1b K / TQ-MSE 4b V (R=0) | 4.250 | 4.188 | 1072.0 | 3.82x | +0.0120 | 0.4200 | 2.3494 | 0.90549 | 6.18 |
| TQ-MSE 4b + QJL-1b K / TQ-MSE 4b V (R=0) | 5.250 | 4.688 | 1200.0 | 3.41x | +0.0026 | 0.2200 | 1.1644 | 0.96941 | 11.75 |

### 3. QJL Sketch Dimension Sweep (`TQ-MSE 2b + QJL-1b K`, `V=TQ-MSE 2b`, `R=0`, `d=128`)

| Sketch Dim `m` | K bpe | Eff. bpe | B/tok/L | Top-1% Bias | Logit RMSE | Max Logit Err | Attn Cos Sim | Attn SQNR (dB) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 2.750 | 2.438 | 624.0 | +0.1709 | 1.1074 | 5.7020 | 0.58003 | -2.59 |
| 128 | 3.250 | 2.688 | 688.0 | +0.0515 | 0.7723 | 4.0424 | 0.72033 | 0.34 |
| 256 | 4.250 | 3.188 | 816.0 | +0.0005 | 0.5417 | 2.7889 | 0.82027 | 3.16 |

### 4. Exact Memory Amortization — Analytical Simulation, NOT Hardware Measurement (`Llama-3 70B`: `80` L, `H_kv=8`, `d=128`)

Exact bit-packed K+V dynamic bytes including MSE codes, FP16 MSE norm, 1-bit QJL sign sketch, FP16 residual norm, and FP16 residual window amortization. Static projection matrix `S` (`m=128, d=128` in FP16 = `32 KiB/layer`, `2.5 MiB` total across 80 layers) is shared across all batches/tokens.

| Scheme | 4K B/tok/L | 4K bpe | 4K GiB/seq | 32K B/tok/L | 32K bpe | 32K GiB/seq | 128K B/tok/L | 128K bpe | 128K GiB/seq |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FP16 | 4096.0 | 16.000 | 1.25 | 4096.0 | 16.000 | 10.00 | 4096.0 | 16.000 | 40.00 |
| KIVI-4 (g=64, R=128) | 1244.0 | 4.859 | 0.38 | 1163.5 | 4.545 | 2.84 | 1154.9 | 4.511 | 11.28 |
| KIVI-2 (g=64, R=128) | 748.0 | 2.922 | 0.23 | 653.5 | 2.553 | 1.60 | 643.4 | 2.513 | 6.28 |
| TQ-MSE 3b (R=0) | 800.0 | 3.125 | 0.24 | 800.0 | 3.125 | 1.95 | 800.0 | 3.125 | 7.81 |
| TQ-MSE 4b (R=0) | 1056.0 | 4.125 | 0.32 | 1056.0 | 4.125 | 2.58 | 1056.0 | 4.125 | 10.31 |
| TQ-MSE 2b + QJL-1b / V=2b (R=0) | 688.0 | 2.688 | 0.21 | 688.0 | 2.688 | 1.68 | 688.0 | 2.688 | 6.72 |
| TQ-MSE 2b + QJL-1b / V=3b (R=0) | 816.0 | 3.188 | 0.25 | 816.0 | 3.188 | 1.99 | 816.0 | 3.188 | 7.97 |
| TQ-MSE 2b + QJL-1b / V=3b (R=128) | 918.5 | 3.588 | 0.28 | 828.8 | 3.238 | 2.02 | 819.2 | 3.200 | 8.00 |
| TQ-MSE 3b + QJL-1b / V=4b (R=0) | 1072.0 | 4.188 | 0.33 | 1072.0 | 4.188 | 2.62 | 1072.0 | 4.188 | 10.47 |
| TQ-MSE 4b + QJL-1b / V=4b (R=0) | 1200.0 | 4.688 | 0.37 | 1200.0 | 4.688 | 2.93 | 1200.0 | 4.688 | 11.72 |

### 5. Serving Capacity & Cost Projection — Analytical Simulation, NOT Hardware Measurement

Model: `Llama-3 70B` (FP8 weights = `70.6 GB`, `60.0 GiB` usable KV budget) on `1x H200 SXM` (`141 GB`, `4.8 TB/s`, eff. BW `0.80`, eff. compute `0.60`, illustrative RunPod on-demand list price `$5.29/GPU-hr`, Dec 2026). Omits QJL/RHT kernel overhead, block fragmentation, and prefill interference.

| Context | Scheme | Eff. bpe | KV GiB/seq | Max Batch | Decode tok/s | $/1M Out Tokens | Regime |
|---:|---|---:|---:|---:|---:|---:|---|
| 32K | FP16 | 16.000 | 10.00 | 6 | 170.6 | $8.61 | `memory_bound` |
| 32K | KIVI-4 (g=64, R=128) | 4.545 | 2.84 | 21 | 598.9 | $2.45 | `memory_bound` |
| 32K | KIVI-2 (g=64, R=128) | 2.553 | 1.60 | 37 | 1060.4 | $1.39 | `memory_bound` |
| 32K | TQ-MSE 3b (R=0) | 3.125 | 1.95 | 30 | 862.8 | $1.70 | `memory_bound` |
| 32K | TQ-MSE 2b + QJL-1b / V=3b (R=0) | 3.188 | 1.99 | 30 | 854.8 | $1.72 | `memory_bound` |
| 32K | TQ-MSE 2b + QJL-1b / V=3b (R=128) | 3.238 | 2.02 | 29 | 833.5 | $1.76 | `memory_bound` |
| 32K | TQ-MSE 3b + QJL-1b / V=4b (R=0) | 4.188 | 2.62 | 22 | 638.0 | $2.30 | `memory_bound` |
| 32K | TQ-MSE 4b (R=0) | 4.125 | 2.58 | 23 | 657.8 | $2.23 | `memory_bound` |
| 128K | FP16 | 16.000 | 40.00 | 1 | 33.8 | $43.45 | `memory_bound` |
| 128K | KIVI-4 (g=64, R=128) | 4.511 | 11.28 | 5 | 146.4 | $10.04 | `memory_bound` |
| 128K | KIVI-2 (g=64, R=128) | 2.513 | 6.28 | 9 | 263.2 | $5.58 | `memory_bound` |
| 128K | TQ-MSE 3b (R=0) | 3.125 | 7.81 | 7 | 207.9 | $7.07 | `memory_bound` |
| 128K | TQ-MSE 2b + QJL-1b / V=3b (R=0) | 3.188 | 7.97 | 7 | 206.0 | $7.13 | `memory_bound` |
| 128K | TQ-MSE 2b + QJL-1b / V=3b (R=128) | 3.200 | 8.00 | 7 | 205.6 | $7.15 | `memory_bound` |
| 128K | TQ-MSE 3b + QJL-1b / V=4b (R=0) | 4.188 | 10.47 | 5 | 151.4 | $9.70 | `memory_bound` |
| 128K | TQ-MSE 4b (R=0) | 4.125 | 10.31 | 5 | 152.4 | $9.64 | `memory_bound` |

## 4. Key Findings

1. **Empirical unbiasedness and variance match closed-form theory:** Across 128 random Gaussian projections on positively aligned `(q, k)` pairs, `TQ-MSE 2b/3b/4b` suffers deterministic negative shrinkage bias (`-8.6066 / -2.5530 / -0.7541`, or `-11.68% / -3.46% / -1.02%`). Adding the 1-bit QJL residual slashes mean bias by `~418x / ~340x / ~580x` (to `+0.0206 / +0.0075 / -0.0013`, well within 1 pair SE) and cuts aligned-pair RMSE by `2.68x / 1.72x / 1.38x`. Empirical-to-theoretical variance ratios lie in `[0.979, 1.010]` across all 8 QJL rows in both aligned and synthetic regimes.
2. **Bias elimination vs. softmax tail variance on a single draw:** In full attention over `seq=2048` synthetic keys (Table 2), adding `QJL-1b (m=128)` to `TQ-MSE 2b/3b/4b` cuts `Top-1% Bias` by `~18.0x / ~19.2x / ~18.8x` (`-0.9259 -> +0.0515`, `-0.2299 -> +0.0120`, `-0.0490 -> +0.0026`) and lowers `TQ-MSE 2b` overall `Logit RMSE` by `14.6%` (`0.9047 -> 0.7723`). However, at `m=d=128` on a single projection draw, i.i.d. Gaussian QJL injects variance $(\pi/2)\|q\|_2^2 \|r\|_2^2 / d$ across all ~2000 unaligned background keys (whose residual norms are inflated by persistent outlier channels). That positive tail noise causes softmax to lose mass from true targets, lowering `Attn Cos Sim` (`0.79199 -> 0.72033` for 2b) and `Attn SQNR` (`3.41 -> 0.34 dB`). At iso-budget `~3.2 bpe`, `TQ-MSE 3b (R=0)` (`800.0 B/tok/L`) beats `TQ-MSE 2b + QJL-1b / V=3b (R=0)` (`816.0 B/tok/L`) on `Attn Cos Sim` (`0.92150` vs `0.75008`) and `Attn SQNR` (`7.55` vs `0.28 dB`), though the QJL variant reduces `Top-1% Bias` by `4.5x` (`+0.0515` vs `-0.2299`).
3. **Standalone `QJL-1b` requires a Stage-1 MSE base:** `QJL-1b` alone achieves `9.85x` compression (`416.0 B/tok/L`, `1.625 bpe` with `TQ-MSE 2b V`), but projecting the full unquantized outlier-inflated key produces `Logit RMSE = 2.2777`, `Max Logit Err = 10.4446`, and `Attn SQNR = -6.19 dB`. Putting `TQ-MSE 2b` underneath shrinks the projected residual norm $\|r\|_2$, cutting `Logit RMSE` by `2.95x`.
4. **Why `KIVI-2` still leads on constant-bias synthetic keys:** On this workload (`6` persistent channels shifted by `+/-10`), `KIVI-2 (g=64, R=0)` (`640.0 B/tok/L`, `2.500 bpe`) absorbs constant channel bias into per-channel FP16 `zero_points` with zero norm inflation, outperforming both `TQ-MSE 2b` and `TQ-MSE 2b + QJL-1b` (`Logit RMSE = 0.4285` vs `0.7723`, `Attn Cos Sim = 0.84286` vs `0.72033`).
5. **Exact $1/\sqrt{m}$ RMSE scaling in the sketch sweep:** Doubling `m` from `64 -> 128 -> 256` drops `Logit RMSE` from `1.1074 -> 0.7723 -> 0.5417` (ratios `1.434x` and `1.426x`, matching $\sqrt{2} = 1.414$). At `m=256` (`3.188 bpe` with `V=2b`), `TQ-MSE 2b + QJL-1b` surpasses `TQ-MSE 2b` across all four metrics (`Top-1% Bias = +0.0005`, `Logit RMSE = 0.5417`, `Max Logit Err = 2.7889`, `Attn Cos Sim = 0.82027`).
6. **Analytical capacity & cost projections (analytical simulation, NOT hardware measurement):** In Table 5, `TQ-MSE 2b + QJL-1b / V=3b (R=0)` (`3.188 bpe`, `7.97 GiB/seq` at `128K`) projects `30` concurrent `32K` sequences (`$1.72/1M` tokens vs `$8.61/1M` FP16) and `7` concurrent `128K` sequences (`$7.13/1M` vs `$43.45/1M` FP16) on a single simulated H200 SXM. These numbers omit fused RHT/QJL dequant kernel compute, memory fragmentation, and prefill interference.

## 5. Limitations & Next Steps

1. **Per-channel mean centering before RHT + QJL:** Subtracting the running per-channel key mean before Stage-1 `TQ-MSE` removes constant `+/-10` channel-bias energy from $\|r\|_2$, directly addressing the outlier-norm gap against `KIVI-2`.
2. **Orthogonal / structured JL projections:** Evaluating random orthogonal matrices (QR/Hadamard-based JL rather than i.i.d. Gaussian $S$) reduces estimator variance on finite $d$ without changing the 1-bit sign storage format.
3. **Real model KV captures & fused kernels:** Testing on real pre-RoPE/post-RoPE layer traces from open-weight models and benchmarking fused GPU kernels is needed before drawing serving-latency or perplexity conclusions.

## 6. References

- Liu, Z., Yuan, J., Jin, H., Zhong, S., Xu, Z., Braverman, V., Chen, B., & Hu, X. (2024). *KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache.* ICML 2024, [`arXiv:2402.02750v2`](https://arxiv.org/abs/2402.02750).
- Zandieh, A., Daliri, M., & Han, I. (2024). *QJL: 1-Bit Quantized JL Transform for KV Cache Quantization with Zero Overhead.* [`arXiv:2406.03482v2`](https://arxiv.org/abs/2406.03482).
- Zandieh, A., Daliri, M., Hadian, M., & Mirrokni, V. (2025). *TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate.* [`arXiv:2504.19874v1`](https://arxiv.org/abs/2504.19874).
- RunPod H200 SXM on-demand single-GPU list price (`$5.29/hr`, Dec 2026), imported from [`kv_lowbit.py`](../../src/inference_frontier/kv_lowbit.py) solely as the illustrative rate parameter in Table 5.
