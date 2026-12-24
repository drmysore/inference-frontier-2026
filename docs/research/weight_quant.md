# Low-Bit Weight-Only Quantization: RTN vs. AWQ vs. GPTQ vs. HQQ

Reference implementation: [`src/inference_frontier/weight_quant.py`](../../src/inference_frontier/weight_quant.py) · Tests: [`tests/test_weight_quant.py`](../../tests/test_weight_quant.py)

## 1. Techniques

All four methods compress a weight matrix $W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ into groupwise asymmetric $b$-bit integer codes $q \in \{0, \dots, 2^b - 1\}$ along the input dimension ($g \in \{64, 128\}$), dequantized via $\widehat{W} = s \cdot (q - z)$ with FP16 group scale $s$ and FP16 continuous zero-point $z$. Metadata overhead is $+32/g$ bits/weight (`+0.25` bpw at $g=128$; `+0.50` bpw at $g=64$). Packing $z$ as a $b$-bit integer reduces overhead to $(16+b)/g$, matching common serving kernels (`+0.156` bpw for W4/$g=128$).

- **RTN (Round-to-Nearest, calibration-free):** Per-group min-max $s = (w_{\max} - w_{\min}) / (2^b - 1)$, $z = -w_{\min} / s$. Fast baseline, but a single outlier weight widens $s$ for the whole group and ignores activation saliency.
- **AWQ (Activation-aware Weight Quantization):** Uses calibration activations $X_{\text{cal}}$ to compute per-channel mean magnitude $s_X = \mathbb{E}[|X_{\text{cal}}|]$ and grid-searches $\alpha \in [0, 1]$ for $s_c = s_X^{\alpha}$ (normalized by $\sqrt{\min \cdot \max}$) minimizing $\|X_{\text{cal}} W^T - X_{\text{cal}} (Q(W \odot s_c) / s_c)^T\|_F^2$. Scaling up salient channels protects them from rounding error without mixed-precision kernels; $s_c$ folds into the preceding norm/linear layer at zero storage overhead (unfused standalone overhead is $16/d_{\text{out}}$ bpw).
- **GPTQ (Blocked Cholesky OBS):** Forms the damped empirical Hessian $H = \frac{2}{N} X_{\text{cal}}^T X_{\text{cal}} + \lambda I$, computes the upper Cholesky factor of $H^{-1}$, and quantizes columns sequentially in lazy blocks (`block_size=128`), propagating each column's error to unquantized columns via $W_{:, k} \leftarrow W_{:, k} - \frac{w_j - \hat{q}_j}{U_{jj}} U_{j, k}$. Default `act_order=True` orders columns by descending $\operatorname{diag}(H)$ so high-activation channels are quantized first (runtime kernels may incur a small `g_idx` overhead unless permuted offline).
- **HQQ (Half-Quadratic Quantization, calibration-free):** Minimizes the sparsity-promoting hyper-Laplacian objective $\|W - \widehat{W}\|_p^p$ ($p=0.7$) via half-quadratic splitting without calibration data. Alternating updates apply the closed-form generalized soft-thresholding operator $W_e \leftarrow \operatorname{sign}(e)\operatorname{relu}(|e| - |e|^{p-1}/\beta)$ in grid units ($e = (W - \widehat{W})/s$), followed by closed-form zero-point averaging and optional least-squares scale refinement (`refine_scale=True`), shrinking $s$ onto the dense weight core while isolating heavy-tailed outliers in $W_e$.

## 2. Cited Sources

1. **AWQ:** Ji Lin, Jiaming Tang, Haotian Tang, Shang Yang, Wei-Ming Chen, Wei-Chen Wang, Guangxuan Xiao, Xingyu Dang, Chuang Gan, and Song Han. *"AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration."* MLSys 2024 Best Paper Award. [`arXiv:2306.00978`](https://arxiv.org/abs/2306.00978). (Notes protecting ~1% salient weights yields strong gains; TinyChat reports >3x speedup over HF FP16 on desktop/mobile GPUs.)
2. **GPTQ:** Elias Frantar, Saleh Ashkboos, Torsten Hoefler, and Dan Alistarh. *"GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers."* ICLR 2023. [`arXiv:2210.17323`](https://arxiv.org/abs/2210.17323). (Quantizes 175B models in ~4 GPU hours; reports ~3.25x A100 and ~4.5x A6000 end-to-end speedups over FP16.)
3. **HQQ:** Hicham Badri and Appu Shaji. *"Half-Quadratic Quantization of Large Machine Learning Models."* Mobius Labs, November 2023. [mobiusml.github.io/hqq_blog](https://mobiusml.github.io/hqq_blog/) ([mirror](https://dropbox.github.io/hqq_blog/)) · [github.com/mobiusml/hqq](https://github.com/mobiusml/hqq). (Default solver `p=0.7, beta=1, kappa=1.01, iterations=20`; reports quantizing Llama-2-70B in <5 minutes, >50x faster than GPTQ, with no calibration data.)

## 3. Reproducible CPU Benchmark Output

Command: `OMP_NUM_THREADS=1 PYTHONPATH=src .venv/bin/python -c "from inference_frontier.weight_quant import run_benchmark; print(run_benchmark())"` (`x86_64`, `Python 3.12.16`, `PyTorch 2.16.0+cpu`, 1 thread).

### Synthetic Weight-Only Quantization Benchmark (CPU, 1 Thread)

> **Scope note:** Measured on a synthetic PyTorch CPU linear layer `Y = X @ W^T` with `W` shape `(512, 512)` (heavy-tailed Student-t `df=3.5`), `1024` calibration / `512` held-out evaluation tokens, correlated activations (rank `128` + noise `0.25`), and `8` salient activation channels (`1.56%`) at `10x-20x` variance. These are **not** full-LLM perplexity or GPU kernel latency measurements.
> Effective bits/weight assume FP16 group scale + FP16 continuous zero-point (`+32 / group_size` bpw). AWQ per-channel scales are assumed fused into the preceding layer (`0` extra storage); GPTQ uses `act_order=True` (note: runtime kernels may incur a small `g_idx` index overhead if not permuted offline).

| Method | Calib | Bits | Group | Eff. bpw | Weight SQNR (dB) | Output SQNR (dB) | Rel. L2 Out | Quant (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `RTN` | No | 4 | 128 | 4.25 | 16.29 | 16.28 | 0.1535 | 2.5 |
| `AWQ` | Yes | 4 | 128 | 4.25 | 16.21 | 16.73 | 0.1457 | 352.8 |
| `GPTQ` | Yes | 4 | 128 | 4.25 | 13.10 | 22.66 | 0.0736 | 205.6 |
| `HQQ` | No | 4 | 128 | 4.25 | 16.88 | 16.87 | 0.1433 | 393.6 |
| `RTN` | No | 4 | 64 | 4.50 | 18.24 | 18.19 | 0.1232 | 2.1 |
| `AWQ` | Yes | 4 | 64 | 4.50 | 18.12 | 18.67 | 0.1166 | 288.4 |
| `GPTQ` | Yes | 4 | 64 | 4.50 | 14.97 | 24.61 | 0.0588 | 237.5 |
| `HQQ` | No | 4 | 64 | 4.50 | 18.73 | 18.77 | 0.1152 | 416.5 |
| `RTN` | No | 3 | 128 | 3.25 | 9.69 | 9.68 | 0.3282 | 3.0 |
| `AWQ` | Yes | 3 | 128 | 3.25 | 9.47 | 10.10 | 0.3125 | 337.7 |
| `GPTQ` | Yes | 3 | 128 | 3.25 | 6.43 | 15.93 | 0.1599 | 232.4 |
| `HQQ` | No | 3 | 128 | 3.25 | 10.95 | 11.08 | 0.2793 | 396.6 |
| `RTN` | No | 3 | 64 | 3.50 | 11.63 | 11.59 | 0.2632 | 2.2 |
| `AWQ` | Yes | 3 | 64 | 3.50 | 11.43 | 12.02 | 0.2506 | 296.1 |
| `GPTQ` | Yes | 3 | 64 | 3.50 | 8.29 | 17.89 | 0.1275 | 216.1 |
| `HQQ` | No | 3 | 64 | 3.50 | 12.69 | 12.55 | 0.2357 | 409.3 |
| `RTN` | No | 2 | 128 | 2.25 | 2.17 | 2.15 | 0.7804 | 2.1 |
| `AWQ` | Yes | 2 | 128 | 2.25 | 2.02 | 2.68 | 0.7348 | 407.0 |
| `GPTQ` | Yes | 2 | 128 | 2.25 | -1.40 | 7.89 | 0.4030 | 237.2 |
| `HQQ` | No | 2 | 128 | 2.25 | 6.41 | 6.42 | 0.4777 | 439.0 |
| `RTN` | No | 2 | 64 | 2.50 | 4.13 | 4.09 | 0.6246 | 2.2 |
| `AWQ` | Yes | 2 | 64 | 2.50 | 3.97 | 4.59 | 0.5894 | 344.3 |
| `GPTQ` | Yes | 2 | 64 | 2.50 | 0.34 | 9.67 | 0.3285 | 263.0 |
| `HQQ` | No | 2 | 64 | 2.50 | 7.22 | 7.26 | 0.4333 | 475.1 |

### Calibration Regime Diagnostic: Isotropic & Underdetermined (W4, g=128)

> Same `W` shape `(512, 512)`, independent Gaussian channels with `10x-20x` outlier variance, and underdetermined calibration `n_cal=128 < in_features=512`. Empirical off-diagonal Hessian entries are sampling noise, causing GPTQ to overfit `X_cal` while calibration-free `HQQ` and low-DOF `AWQ` generalize.

| Method | Weight SQNR (dB) | Calib Out SQNR (dB) | Eval Out SQNR (dB) | Eval Rel. L2 |
|---|---:|---:|---:|---:|
| `RTN` | 16.29 | 16.29 | 16.29 | 0.1532 |
| `AWQ` | 16.17 | 16.75 | 16.76 | 0.1453 |
| `GPTQ` | 12.77 | 26.96 | 13.25 | 0.2176 |
| `HQQ` | 16.88 | 16.88 | 16.89 | 0.1430 |

## 4. Key Observations

1. **Second-order error compensation dominates when $H$ is well-conditioned and correlated:** At W4/$g=128$, `GPTQ` improves held-out output SQNR by `+6.38 dB` over `RTN` (`22.66` vs. `16.28 dB`), halving relative L2 error (`0.0736` vs. `0.1535`) even though raw weight SQNR drops `-3.19 dB`. At W2/$g=128$, the gain is `+5.74 dB`.
2. **GPTQ requires sufficient calibration rank:** Under independent channels with $n_{\text{cal}}=128 < d_{\text{in}}=512$, `GPTQ` hits `26.96 dB` on $X_{\text{cal}}$ yet collapses to `13.25 dB` on $X_{\text{eval}}$ (`-3.04 dB` below `RTN`). Production GPTQ pipelines avoid this by accumulating $H$ over hundreds of sequences ($N \gg d_{\text{in}}$).
3. **HQQ excels without calibration, especially at 2-3 bits:** With zero calibration data, `HQQ` beats `RTN` across every bitwidth and group size on both weight and output SQNR: `+0.59 dB` at W4/$g=128$, `+1.40 dB` at W3/$g=128$, and **`+4.27 dB`** at W2/$g=128$ (`6.42` vs. `2.15 dB`), because $L_{0.7}$ proximal shrinkage prevents Student-t tail outliers from inflating group step sizes.
4. **AWQ trades weight SQNR for activation fidelity with minimal overfitting risk:** Across all rows, `AWQ` drops weight SQNR by `0.08-0.22 dB` relative to `RTN` while gaining `+0.42` to `+0.53 dB` on held-out output SQNR—and generalizes cleanly even in the underdetermined diagnostic (`16.75` calib vs. `16.76 dB` eval).
5. **Overhead parity with Blackwell microscaling:** In [`nvfp4.py`](../../src/inference_frontier/nvfp4.py), MXFP4 (`4.25` bpe) and NVFP4 (`4.50` bpe) match the exact storage density of W4/$g=128$ (`4.25` bpw) and W4/$g=64$ (`4.50` bpw) with FP16 scale+zero metadata.

## 5. Analytical Memory Footprint & GPU-Tier Cost Implications

> **Analytical simulation, not hardware measurement.** Decimal GB = `params_B * effective_bpw / 8` (weights + FP16 scale/zero metadata only; excludes KV cache, activations, and runtime workspace). Tier selection reserves 20% VRAM headroom (80% weight budget).

| Format | Eff. bpw | Ratio vs FP16 | 8B Weights (GB) | 32B Weights (GB) | 70B Weights (GB) | Min Tier (70B, 80% budget) |
|---|---:|---:|---:|---:|---:|---|
| FP16/BF16 | 16.00 | 1.00x | 16.0 | 64.0 | 140.0 | 192 GB (GB200/B200) |
| W4 (g=128) | 4.25 | 3.76x | 4.25 | 17.00 | 37.19 | 48 GB (L40S/A6000-class) |
| W4 (g=64) | 4.50 | 3.56x | 4.50 | 18.00 | 39.38 | 80 GB (A100/H100 80GB) |
| W3 (g=128) | 3.25 | 4.92x | 3.25 | 13.00 | 28.44 | 48 GB (L40S/A6000-class) |
| W3 (g=64) | 3.50 | 4.57x | 3.50 | 14.00 | 30.62 | 48 GB (L40S/A6000-class) |
| W2 (g=128) | 2.25 | 7.11x | 2.25 | 9.00 | 19.69 | 48 GB (L40S/A6000-class) |
| W2 (g=64) | 2.50 | 6.40x | 2.50 | 10.00 | 21.88 | 48 GB (L40S/A6000-class) |

- **GPU tier downshifts (capacity-only, no cloud pricing assumed):**
  - **70B:** Moving from FP16 (`140.0 GB`, needing a 192 GB GPU or 2x 80 GB) to W4/$g=128$ (`37.19 GB`, `3.76x` reduction) brings the model onto a single 48 GB class card (`37.19 <= 38.40 GB` at 80% budget) or leaves ~43 GB of KV-cache headroom on a single 80 GB H100/A100. W4/$g=64$ (`39.38 GB`) crosses the 80% threshold of 48 GB and stays on an 80 GB card. W2/$g=128$ (`19.69 GB`, `7.11x` reduction) sits at `82.0%` of a 24 GB RTX 4090-class GPU—just over an 80% budget, leaving ~4.3 GB raw headroom for short-context serving.
  - **32B:** FP16 (`64.0 GB`) requires an 80 GB datacenter GPU; W4/$g=128$ (`17.00 GB`) fits on a single 24 GB consumer card (`70.8%`), and W2/$g=128$ (`9.00 GB`) fits within 80% of a 12 GB card (`9.60 GB`).
  - **8B:** FP16 (`16.0 GB`) exceeds 80% of 12 GB, whereas W4/$g=128$ (`4.25 GB`) leaves ample KV-cache headroom on a 12 GB consumer GPU.
- **Bandwidth-bound decode bonus:** Because single-batch autoregressive decode is memory-bandwidth bound, shrinking weights by `3.56x-7.11x` lowers per-token weight bytes read proportionally; actual speedup depends on fused dequant-GEMV kernels and stays below the compression ratio once KV-cache reads and dequantization compute become significant (compare measured literature speedups cited in Section 2).
