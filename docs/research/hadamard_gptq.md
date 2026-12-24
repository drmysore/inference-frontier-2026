# Randomized Hadamard Rotation Preprocessing (QuaRot / SpinQuant-Style)

Reference implementation: [`src/inference_frontier/hadamard_gptq.py`](../../src/inference_frontier/hadamard_gptq.py) · Tests: [`tests/test_hadamard_gptq.py`](../../tests/test_hadamard_gptq.py)

Reuses the groupwise integer quantizers in [`weight_quant.py`](../../src/inference_frontier/weight_quant.py) (`RTN`, `GPTQ`) and the 4-bit microscaling quantizers in [`nvfp4.py`](../../src/inference_frontier/nvfp4.py) (`NVFP4`, `MXFP4`, `MixFP4`).

## 1. Method and Computational Invariance

Given a normalized Sylvester Walsh-Hadamard matrix $H_d \in \{\pm 1/\sqrt{d}\}^{d \times d}$ ($H_d = H_d^T$, $H_d^2 = I_d$) and a deterministic Rademacher sign vector $s \in \{-1, +1\}^d$, define the randomized orthogonal Hadamard rotation:

$$Q = H_d \operatorname{diag}(s), \qquad Q^T Q = Q Q^T = I_d.$$

For a linear layer $Y = X W^T$ with row-major activations $X \in \mathbb{R}^{N \times d}$ and weights $W \in \mathbb{R}^{d_{\text{out}} \times d}$, rotating both operands by the same orthogonal transform leaves the full-precision output strictly invariant:

$$(X Q)(W Q)^T = X (Q Q^T) W^T = X W^T, \qquad (X Q^T)(W Q^T)^T = X (Q^T Q) W^T = X W^T.$$

**Input-side vs. output-side signing:** Viewing each row $v^T$ as a column vector $v$, QuaRot applies $v \mapsto Q v = H_d (s \odot v)$, which in row-major layout is $X Q^T = \operatorname{FWHT}(X \odot s)$ (`apply_hadamard_rotation`). Randomizing signs *before* $H_d$ breaks alignment with Walsh basis vectors (e.g., constant all-ones vectors), whereas right-multiplying directly by $Q$ (`fwht(x) * s`) only flips signs after $H_d$ and leaves Walsh-aligned vectors spiked (see the `ones(1, 512)` row in Section 3).

Because $Q$ is orthogonal:
- **Offline weight fusion:** For weight-only quantization (W4A16/W3A16/W2A16), $W_R = W Q^T$ is quantized once offline; at inference, either $X$ is rotated online with an $O(N d \log_2 d)$ FWHT or weights are fused with adjacent layers where architecture symmetries allow (as in QuaRot and SpinQuant).
- **Frobenius-norm preservation:** $\|W - \widehat{W}_R Q\|_F = \|W_R - \widehat{W}_R\|_F$, so weight SQNR in original space equals weight SQNR in rotated space up to floating-point rounding.
- **Dimension constraint:** Standard Sylvester FWHT requires power-of-two $d$; non-power-of-two hidden dimensions in production systems use factored/block Hadamard constructions (e.g., Paley/Kronecker factors), which are outside this reference module.

## 2. Verified Citations

1. **QuaRot:** Saleh Ashkboos, Amirkeivan Mohtashami, Maximilian L. Croci, Bo Li, Pashmina Cameron, Martin Jaggi, Dan Alistarh, Torsten Hoefler, and James Hensman. *"QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs."* NeurIPS 2024. [`arXiv:2404.00456`](https://arxiv.org/abs/2404.00456). (Reports end-to-end 4-bit LLaMA2-70B with at most 0.47 WikiText-2 perplexity loss, 99% zero-shot retention, up to 3.33x prefill speedup, and up to 3.89x decoding peak memory saving.)
2. **SpinQuant:** Zechun Liu, Changsheng Zhao, Igor Fedorov, Bilge Soran, Dhruv Choudhary, Raghuraman Krishnamoorthi, Vikas Chandra, Yuandong Tian, and Tijmen Blankevoort. *"SpinQuant: LLM Quantization with Learned Rotations."* ICLR 2025. [`arXiv:2405.16406`](https://arxiv.org/abs/2405.16406). (Finds up to 13 points spread across random rotations in zero-shot reasoning and learns orthogonal rotations to narrow the LLaMA-2 7B W4A4KV4 gap to 2.9 points vs. FP16 and reduce the LLaMA-3 8B gap by up to 45.1% relative to QuaRot.)
3. **GPTQ:** Elias Frantar, Saleh Ashkboos, Torsten Hoefler, and Dan Alistarh. *"GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers."* ICLR 2023. [`arXiv:2210.17323`](https://arxiv.org/abs/2210.17323).
4. **NVFP4:** *"Pretraining Large Language Models with NVFP4."* [`arXiv:2509.25149`](https://arxiv.org/abs/2509.25149). (Already referenced in [`nvfp4.py`](../../src/inference_frontier/nvfp4.py) and [`docs/COST_EFFECTIVE_INFERENCE_2026.md`](../COST_EFFECTIVE_INFERENCE_2026.md).)
5. **MXFP4:** Open Compute Project Foundation. *"OCP Microscaling Formats (MX) Specification Version 1.0."* September 2023. [opencompute.org PDF](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf/).

## 3. Reproducible CPU Benchmark Output

Command: `OMP_NUM_THREADS=1 PYTHONPATH=src .venv/bin/python -c "from inference_frontier.hadamard_gptq import run_benchmark; print(run_benchmark())"` (`x86_64`, `Python 3.12.16`, `PyTorch 2.16.0+cpu`, 1 thread).

### Synthetic Hadamard Rotation Benchmark (CPU, 1 Thread)

> **Scope note:** Measured on a synthetic PyTorch CPU linear layer `Y = X @ W^T` with `W` shape `(512, 512)` (heavy-tailed Student-t `df=3.5`), `1024` calibration / `512` held-out evaluation tokens, correlated activations (rank `128` + noise `0.25`), and `8` salient activation channels (`1.56%`) at `10x-20x` variance. Randomized Hadamard rotation uses `Q = H @ diag(s)` (`seed=42`). These are **not** full-LLM perplexity or physical GPU kernel latency measurements.
> `RTN` and `GPTQ` reuse `weight_quant.py` (`group_size=128`, FP16 scale + FP16 continuous zero-point, `act_order=True` for GPTQ). `NVFP4` (`block_size=16`, FP8 E4M3 + FP32 tensor scale) and `MXFP4` (`block_size=32`, power-of-two E8M0 scale) reuse `nvfp4.py` and are fixed 4-bit `E2M1` formats (no 3-bit or 2-bit variant exists in OCP MX v1.0 or Blackwell).

### Orthogonality and Linear-Layer Invariance Check

| Check | Dtype | Error |
|---|---|---:|
| `max |Q^T Q - I|` | float64 | `1.11e-16` |
| `max |Q Q^T - I|` | float64 | `1.11e-16` |
| `||(X Q)(W Q)^T - X W^T||_F / ||X W^T||_F` (FWHT) | float64 | `6.80e-16` |
| `||(X Q)(W Q)^T - X W^T||_F / ||X W^T||_F` (explicit `Q`) | float64 | `9.52e-16` |
| `||(X Q^T)(W Q^T)^T - X W^T||_F / ||X W^T||_F` (`fwht(X*s)`) | float64 | `6.79e-16` |
| `||fwht(X*s) - X Q^T||_F / ||X Q^T||_F` | float64 | `4.79e-16` |
| `||unrotate(rotate(X)) - X||_F / ||X||_F` | float64 | `2.63e-16` |
| `||(X Q^T)(W Q^T)^T - X W^T||_F / ||X W^T||_F` (`fwht(X*s)`) | float32 | `3.57e-07` |

### Distribution Statistics Before vs. After Rotation

> Pearson kurtosis (`Gaussian = 3.0`), excess kurtosis (`Gaussian = 0.0`), and crest factor (`max |x| / RMS`). The constant all-ones check illustrates why input-side sign flipping (`x @ Q^T = fwht(x * s)`) is required to break alignment with Walsh basis vectors, whereas post-`H` signing (`x @ Q = fwht(x) * s`) does not.

| Tensor | Stage | Kurtosis (Gauss=3) | Excess Kurtosis | Mean Row Kurt. | Crest Factor |
|---|---|---:|---:|---:|---:|
| `W` | Raw | 18.67 | 15.67 | 13.14 | 20.82 |
| `W` | Rotated (`fwht(W*s)`) | 3.02 | 0.02 | 2.93 | 4.77 |
| `X_eval` | Raw | 9.66 | 6.66 | 8.33 | 14.82 |
| `X_eval` | Rotated (`fwht(X*s)`) | 3.05 | 0.05 | 2.97 | 4.97 |
| `ones(1, 512)` | Raw | N/A (const) | N/A (const) | N/A (const) | 1.00 |
| `ones(1, 512)` | `fwht(x)*s` (`x @ Q`) | 510.00 | 507.00 | 510.00 | 22.63 |
| `ones(1, 512)` | `fwht(x*s)` (`x @ Q^T`) | 2.86 | -0.14 | 2.86 | 2.92 |

### Weight-Only Quantization: Baseline vs. Randomized Hadamard Rotation

| Method | Bits | Group | Eff. bpw | Weight SQNR (dB): Raw -> Rot | Output SQNR (dB): Raw -> Rot | Delta Out (dB) | Rel. L2 Out: Raw -> Rot | Quant ms (Raw / Rot) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `RTN` | 4 | 128 | 4.25 | 16.29 -> 20.13 | 16.28 -> 20.12 | +3.84 | 0.1535 -> 0.0986 | 3.4 / 3.0 |
| `GPTQ` | 4 | 128 | 4.25 | 13.10 -> 17.22 | 22.66 -> 26.62 | +3.96 | 0.0736 -> 0.0467 | 278.1 / 243.3 |
| `NVFP4` | 4 | 16 | 4.50 | 20.75 -> 20.40 | 20.76 -> 20.39 | -0.38 | 0.0916 -> 0.0956 | 17.9 / 17.4 |
| `MXFP4` | 4 | 32 | 4.25 | 16.84 -> 18.59 | 16.84 -> 18.56 | +1.72 | 0.1440 -> 0.1180 | 12.5 / 13.6 |
| `RTN` | 3 | 128 | 3.25 | 9.69 -> 13.51 | 9.68 -> 13.49 | +3.82 | 0.3282 -> 0.2115 | 3.4 / 2.5 |
| `GPTQ` | 3 | 128 | 3.25 | 6.43 -> 10.50 | 15.93 -> 19.75 | +3.83 | 0.1599 -> 0.1029 | 332.7 / 279.0 |
| `RTN` | 2 | 128 | 2.25 | 2.17 -> 6.12 | 2.15 -> 6.15 | +4.00 | 0.7804 -> 0.4924 | 4.0 / 2.5 |
| `GPTQ` | 2 | 128 | 2.25 | -1.40 -> 2.57 | 7.89 -> 11.44 | +3.55 | 0.4030 -> 0.2678 | 273.3 / 314.7 |

### Joint Weight + Activation Quantization: Baseline vs. Rotation

> Both `W` and `X_eval` are quantized (for `GPTQ`, weights use GPTQ while `X_eval` uses `RTN` at the same bitwidth and `group_size=128`). `NVFP4` (`bs=16`) and `MXFP4` (`bs=32`) are evaluated at 4-bit (`W4A4`) only.

| Method | Mode | Group | Act SQNR (dB): Raw -> Rot | Weight SQNR (dB): Raw -> Rot | Output SQNR (dB): Raw -> Rot | Delta Out (dB) |
|---|---|---:|---:|---:|---:|---:|
| `RTN` | W4A4 | 128 | 17.42 -> 20.05 | 16.29 -> 20.13 | 13.74 -> 17.04 | +3.30 |
| `GPTQ` | W4A4 (GPTQ+RTN-A) | 128 | 17.42 -> 20.05 | 13.10 -> 17.22 | 16.12 -> 19.11 | +2.99 |
| `NVFP4` | W4A4 | 16 | 20.63 -> 20.42 | 20.75 -> 20.40 | 17.71 -> 17.40 | -0.31 |
| `MXFP4` | W4A4 | 32 | 17.48 -> 18.62 | 16.84 -> 18.59 | 14.15 -> 15.60 | +1.45 |
| `RTN` | W3A3 | 128 | 10.77 -> 13.43 | 9.69 -> 13.51 | 6.96 -> 10.34 | +3.37 |
| `RTN` | W2A2 | 128 | 3.40 -> 6.03 | 2.17 -> 6.12 | -1.62 -> 2.48 | +4.10 |

### Microscaling Block-Size, Codebook, and GPTQ `act_order` Diagnostics (4-bit, Weight-Only)

| Config | Block/Group | Weight SQNR (dB): Raw -> Rot | Output SQNR (dB): Raw -> Rot | Delta Out (dB) | Note |
|---|---:|---:|---:|---:|---|
| `NVFP4` | 16 | 20.75 -> 20.40 | 20.76 -> 20.39 | -0.38 | FP8 E4M3 + E2M1 |
| `NVFP4` | 32 | 19.52 -> 19.83 | 19.46 -> 19.77 | +0.30 | non-standard NVFP4 block |
| `NVFP4` | 64 | 18.32 -> 19.49 | 18.28 -> 19.43 | +1.14 | non-standard NVFP4 block |
| `NVFP4` | 128 | 17.08 -> 19.28 | 17.04 -> 19.27 | +2.23 | non-standard NVFP4 block |
| `MIXFP4` | 16 | 21.45 -> 22.13 | 21.48 -> 22.09 | +0.61 | INT4 blocks: 41.3% -> 64.5% |
| `GPTQ` (`act_order=True`) | 128 | 13.10 -> 17.22 | 22.66 -> 26.62 | +3.96 | descending diag(H) |
| `GPTQ` (`act_order=False`) | 128 | 13.16 -> 17.30 | 21.97 -> 26.29 | +4.33 | no g_idx permutation |

### FWHT Rotation Overhead vs. Linear Layer (CPU Eager Reference, 1 Thread)

> **Analytical vs. eager CPU note:** Offline weight rotation `fwht(W * s)` is precomputed once before serving (`0` runtime cost). Online activation FWHT adds `N * d * log2(d)` additions/subtractions versus `2 * N * d * d_out` FLOPs for the GEMM (`analytical_flop_pct`). Measured eager PyTorch CPU times are dominated by `log2(d)` kernel/tensor-allocation dispatches and do **not** represent fused CUDA/SIMD FWHT latency.

| Tokens (`N`) | FWHT (ms) | `F.linear` (ms) | Eager CPU Ratio (%) | Analytical FLOP Ratio (%) |
|---:|---:|---:|---:|---:|
| 1 | 0.905 | 0.041 | 2203.0% | 0.88% |
| 16 | 1.430 | 0.982 | 145.6% | 0.88% |
| 128 | 2.946 | 1.936 | 152.2% | 0.88% |
| 512 | 9.816 | 7.796 | 125.9% | 0.88% |

## 4. Key Observations

1. **Machine-epsilon orthogonality and invariance:** In `float64`, `Q = H @ diag(s)` satisfies `max |Q^T Q - I| = 1.11e-16`, `max |Q Q^T - I| = 1.11e-16`, and relative L2 linear-layer invariance error `6.79e-16` (`fwht(X*s)`) to `9.52e-16` (explicit `Q`). In `float32`, relative L2 invariance error is `3.57e-07`.
2. **Near-complete outlier Gaussianization:** Input-side randomized Hadamard rotation drops Pearson kurtosis of `W` from `18.67` (`15.67` excess) to `3.02` (`0.02` excess) and crest factor from `20.82` to `4.77`. On `X_eval`, kurtosis drops from `9.66` (`6.66` excess) to `3.05` (`0.05` excess) and crest factor from `14.82` to `4.97`. On a Walsh-aligned constant vector `ones(1, 512)`, `fwht(x)*s` spikes kurtosis to `510.00` (crest `22.63`), whereas `fwht(x*s)` reduces kurtosis to `2.86` (crest `2.92`).
3. **Uniform integer PTQ (`RTN`, `GPTQ`) gains `+3.55` to `+4.00 dB` at every bitwidth:** At `group_size=128` weight-only, rotation lifts `RTN` output SQNR by `+3.84 dB` at 4-bit (`16.28 -> 20.12 dB`), `+3.82 dB` at 3-bit (`9.68 -> 13.49 dB`), and `+4.00 dB` at 2-bit (`2.15 -> 6.15 dB`). `GPTQ` gains `+3.96 dB` at 4-bit (`22.66 -> 26.62 dB`, cutting relative L2 error from `0.0736` to `0.0467`), `+3.83 dB` at 3-bit (`15.93 -> 19.75 dB`), and `+3.55 dB` at 2-bit (`7.89 -> 11.44 dB`). In joint W+A mode, `RTN` gains `+3.30 dB` (`W4A4`), `+3.37 dB` (`W3A3`), and `+4.10 dB` (`W2A2`), while `GPTQ+RTN-A` gains `+2.99 dB` (`W4A4`).
4. **Why `NVFP4 (bs=16)` slightly drops (`-0.38 dB` WO, `-0.31 dB` W4A4) while `MXFP4 (bs=32)` gains (`+1.72 dB` WO, `+1.45 dB` W4A4):** Two mechanisms drive the divergence on this synthetic layer:
   - *Block size and scale precision:* `MXFP4` shares a coarse power-of-two `E8M0` scale across `32` elements, so isolated outliers inflate the block exponent by up to 2x; rotation recovers `+1.72 dB` (WO) and `+1.45 dB` (W4A4). Sweeping `NVFP4` block size shows rotation crosses from `-0.38 dB` (`bs=16`) to `+0.30 dB` (`bs=32`), `+1.14 dB` (`bs=64`), and `+2.23 dB` (`bs=128`).
   - *Codebook-distribution match:* `E2M1` is a floating-point codebook better matched to heavy-tailed blocks than Gaussian blocks at small `bs=16`. In `MIXFP4 (bs=16)`, rotation improves output SQNR by `+0.61 dB` (`21.48 -> 22.09 dB`) specifically by shifting blocks from `E2M1` to symmetric `INT4`: `int4_fraction` jumps from `41.3%` to `64.5%`.
5. **Reduced sensitivity to `GPTQ` `act_order`:** Because rotation equalizes activation channel variances across columns, the output SQNR gap between `act_order=True` and `act_order=False` halves from `0.69 dB` (`22.66` vs. `21.97 dB`) to `0.33 dB` (`26.62` vs. `26.29 dB`). Rotated `GPTQ` without `act_order` (`26.29 dB`) outperforms unrotated `GPTQ` with `act_order` (`22.66 dB`) by `+3.63 dB`.
6. **FWHT overhead — analytical vs. eager CPU:** On a `(512, 512)` layer, online FWHT requires only `log2(512) / (2 * 512) = 0.88%` of the linear layer's GEMM FLOPs (and offline weight rotation has zero runtime cost). In unoptimized eager PyTorch CPU execution, `9` Python-loop butterfly stages take `0.905-9.816 ms` (`125.9%-2203.0%` of BLAS `F.linear`), underscoring that production deployments rely on fused CUDA/SIMD FWHT kernels or architecture-fused rotations rather than eager tensor ops.
