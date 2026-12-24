# Low-Bit KV-Cache Quantization: KIVI (2/4-bit), FP8 E4M3, and TurboQuant-MSE

Reference module: [`src/inference_frontier/kv_lowbit.py`](../../src/inference_frontier/kv_lowbit.py)  
Unit tests: [`tests/test_kv_lowbit.py`](../../tests/test_kv_lowbit.py) (`17 passed in 5.14s`, `OMP_NUM_THREADS=1`)  
Environment: `x86_64`, `Python 3.12.16`, `PyTorch 2.16.0+cpu`, CPU-only, 1 thread.

## 1. Motivation & Technique

For long-context autoregressive decoding, the KV cache grows linearly with both sequence length and batch size, dominating GPU HBM capacity and turning attention decode into a memory-bandwidth-bound workload. Standard FP8 KV caching cuts footprint by `2x`, whereas sub-byte asymmetric quantization reaches `3x-7.5x` compression.

**KIVI (`arXiv:2402.02750v2`)** exploits an empirical asymmetry in Transformer KV distributions without calibration or fine-tuning:

- **Keys (`K`) are quantized per-channel** (groups of $G$ consecutive tokens along the sequence axis): certain fixed feature channels exhibit persistent large magnitudes across tokens. Grouping along time gives each outlier channel its own narrow $[\min, \max]$ range instead of crushing the remaining channels.
- **Values (`V`) are quantized per-token** (groups of $G$ channels along the head dimension): value outliers appear as sparse token-wise spikes rather than persistent channels. Grouping along channels isolates each spiked token.
- **Asymmetric uniform groupwise quantization** with $B \in \{2, 4\}$ bits: for each group $x$ of size $G$, store FP16 zero-point $z = \min(x)$ and FP16 scale $s = (\max(x) - \min(x)) / (2^B - 1)$, quantize $q = \mathrm{clamp}(\mathrm{round}((x - z)/s), 0, 2^B - 1)$, and dequantize $\hat{x} = q \cdot s + z$.
- **FP16 residual window ($R$):** the most recent $R$ tokens stay in FP16 to preserve local attention fidelity and buffer streaming arrivals. For per-channel `K`, any incomplete prefix tail `(T - R) % G` also stays in the FP16 buffer until a full group of $G$ tokens accumulates.

We compare KIVI against three baselines in the same module:

1. **FP16:** unquantized reference (`4096 B/tok/layer` for `H_kv=8, d=128`).
2. **FP8 E4M3fn:** reuses `quantize_fp8_e4m3` from [`nvfp4.py`](../../src/inference_frontier/nvfp4.py) with one FP32 per-tensor scale for `K` and one for `V` per layer (matching standard runtime `k_scale`/`v_scale` layouts).
3. **TurboQuant-MSE style (`arXiv:2504.19874v1`):** normalizes each `(batch, head, token)` vector to unit $\ell_2$ norm (storing one FP16 norm, `16 / d = 0.125 bpe` at `d=128`), applies an orthonormal randomized Walsh-Hadamard transform $R = \frac{1}{\sqrt{d}} H D$, and quantizes rotated coordinates with the exact numerical Lloyd-Max scalar codebook for the unit-sphere marginal Beta density $(1 - u^2)^{(d-3)/2}$ on $[-1, 1]$. This eliminates per-group scale/zero-point metadata entirely.

## 2. Exact Bit-Packed Memory Accounting

For a single KV head tensor (`K` or `V`) with `H_kv` heads, head dimension `d`, group size `G`, bit-width `B`, and residual window `R`:

- **FP16:** `16.0 bpe` (`2 * H_kv * d * 2` B/tok/layer combined for `K+V`).
- **FP8 E4M3:** `1 B/elem` + `8 B/layer` (two FP32 scales per layer).
- **KIVI:** `B` bits/elem payload + `4 B/group` metadata (FP16 scale + FP16 zero-point = `32 / G` bpe overhead: `+1.0 bpe` at `G=32`, `+0.5 bpe` at `G=64`), plus `16.0 bpe` on the `R + ((T - R) % G)` FP16 residual tokens.
- **TurboQuant-MSE:** `B` bits/elem payload + `16 / d` bpe (one FP16 norm per vector; `2.125 bpe` at 2-bit and `4.125 bpe` at 4-bit for `d=128`, `R=0`).

## 3. Measured CPU Benchmark Output

Generated verbatim by:

```bash
OMP_NUM_THREADS=1 PYTHONPATH=src .venv/bin/python -c \
  "from inference_frontier.kv_lowbit import run_benchmark; print(run_benchmark())"
```

### 1. KV-Cache Quantization Quality & Memory (`seq=2048`, `H_kv=8`, `d=128`, `Q=32`, CPU 1-thread)

Synthetic workload: 6 persistent channel-wise K outlier channels/head (`bias=+/-10`, `std=2.0`) + 3% sparse token-wise V spikes (`scale=6x`) + 4 sink tokens.

| Scheme | Eff. bpe | Bytes/tok/layer | Ratio vs FP16 | Attn Cos Sim | Max Logit Err | K SQNR (dB) | V SQNR (dB) | Attn SQNR (dB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FP16 (baseline) | 16.000 | 4096.0 | 1.00x | 1.00000 | 0.0000 | inf | inf | inf |
| FP8 E4M3 (per-tensor scale) | 8.000 | 2048.0 | 2.00x | 0.99380 | 0.5371 | 31.27 | 31.54 | 18.70 |
| KIVI-4 (g=32, R=0) | 5.000 | 1280.0 | 3.20x | 0.99423 | 0.3563 | 29.41 | 22.35 | 19.26 |
| KIVI-4 (g=32, R=128) | 5.688 | 1456.0 | 2.81x | 0.99460 | 0.3563 | 29.69 | 22.65 | 19.58 |
| KIVI-4 (g=64, R=0) | 4.500 | 1152.0 | 3.56x | 0.99295 | 0.4311 | 28.23 | 21.19 | 18.31 |
| KIVI-4 (g=64, R=128) | 5.219 | 1336.0 | 3.07x | 0.99344 | 0.4311 | 28.50 | 21.49 | 18.66 |
| KIVI-2 (g=32, R=0) | 3.000 | 768.0 | 5.33x | 0.87418 | 1.9631 | 15.38 | 8.34 | 4.78 |
| KIVI-2 (g=32, R=128) | 3.812 | 976.0 | 4.20x | 0.88067 | 1.9631 | 15.66 | 8.64 | 5.03 |
| KIVI-2 (g=64, R=0) | 2.500 | 640.0 | 6.40x | 0.84286 | 1.9860 | 14.21 | 7.17 | 3.56 |
| KIVI-2 (g=64, R=128) | 3.344 | 856.0 | 4.79x | 0.85098 | 1.9860 | 14.48 | 7.47 | 3.89 |
| TurboQuant-MSE 4-bit (R=0) | 4.125 | 1056.0 | 3.88x | 0.97486 | 0.9667 | 20.71 | 20.32 | 12.41 |
| TurboQuant-MSE 2-bit (R=0) | 2.125 | 544.0 | 7.53x | 0.79199 | 3.9913 | 9.74 | 9.36 | 3.41 |

### 2. Granularity Ablation: Per-Channel vs. Per-Token (`g=64`, `R=0`)

| Bits | K Granularity | V Granularity | Attn Cos Sim | Max Logit Err | K SQNR (dB) | V SQNR (dB) | Attn SQNR (dB) |
|---:|---|---|---:|---:|---:|---:|---:|
| 4 | `per_channel` | `per_token` | 0.99295 | 0.4311 | 28.23 | 21.19 | 18.31 |
| 4 | `per_token` | `per_token` | 0.95945 | 1.4723 | 17.12 | 21.19 | 10.52 |
| 4 | `per_channel` | `per_channel` | 0.98607 | 0.4311 | 28.23 | 17.17 | 15.54 |
| 4 | `per_token` | `per_channel` | 0.95259 | 1.4723 | 17.12 | 17.17 | 9.84 |
| 2 | `per_channel` | `per_token` | 0.84286 | 1.9860 | 14.21 | 7.17 | 3.56 |
| 2 | `per_token` | `per_token` | 0.36096 | 8.5977 | 1.92 | 7.17 | -14.20 |
| 2 | `per_channel` | `per_channel` | 0.53958 | 1.9860 | 14.21 | 2.77 | -3.89 |
| 2 | `per_token` | `per_channel` | 0.28045 | 8.5977 | 1.92 | 2.77 | -16.37 |

### 3. Exact Memory Amortization (`Llama-3 70B`: `80` layers, `H_kv=8`, `d=128`)

Includes packed codes, FP16 scale/zero-point (or FP32 scale for FP8 / FP16 L2 norm for TurboQuant-MSE), and FP16 residual window amortization.

| Scheme | 4K B/tok/L | 4K bpe | 4K GiB/seq | 32K B/tok/L | 32K bpe | 32K GiB/seq | 128K B/tok/L | 128K bpe | 128K GiB/seq |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FP16 | 4096.0 | 16.000 | 1.25 | 4096.0 | 16.000 | 10.00 | 4096.0 | 16.000 | 40.00 |
| FP8 E4M3 | 2048.0 | 8.000 | 0.63 | 2048.0 | 8.000 | 5.00 | 2048.0 | 8.000 | 20.00 |
| KIVI-4 (g=32, R=128) | 1368.0 | 5.344 | 0.42 | 1291.0 | 5.043 | 3.15 | 1282.8 | 5.011 | 12.53 |
| KIVI-4 (g=64, R=128) | 1244.0 | 4.859 | 0.38 | 1163.5 | 4.545 | 2.84 | 1154.9 | 4.511 | 11.28 |
| KIVI-2 (g=32, R=128) | 872.0 | 3.406 | 0.27 | 781.0 | 3.051 | 1.91 | 771.2 | 3.013 | 7.53 |
| KIVI-2 (g=64, R=128) | 748.0 | 2.922 | 0.23 | 653.5 | 2.553 | 1.60 | 643.4 | 2.513 | 6.28 |
| TurboQuant-MSE 4-bit | 1056.0 | 4.125 | 0.32 | 1056.0 | 4.125 | 2.58 | 1056.0 | 4.125 | 10.31 |
| TurboQuant-MSE 2-bit | 544.0 | 2.125 | 0.17 | 544.0 | 2.125 | 1.33 | 544.0 | 2.125 | 5.31 |

### 4. Serving Cost Implications — Analytical Simulation, NOT Hardware Measurement

Model: `Llama-3 70B` (FP8 weights = `70.6 GB`, `60.0 GiB` usable KV budget) on `1x H200 SXM` (`141 GB`, `4.8 TB/s`, eff. BW `0.80`, eff. compute `0.60`, illustrative RunPod on-demand list price `$5.29/GPU-hr`, Dec 2026).

| Context | Scheme | KV GiB/seq | Max Batch | Decode tok/s | $/1M Out Tokens | Regime |
|---:|---|---:|---:|---:|---:|---|
| 32K | FP16 | 10.00 | 6 | 170.6 | $8.61 | `memory_bound` |
| 32K | FP8 E4M3 | 5.00 | 11 | 325.8 | $4.51 | `memory_bound` |
| 32K | KIVI-4 (g=64, R=128) | 2.84 | 21 | 598.9 | $2.45 | `memory_bound` |
| 32K | KIVI-2 (g=64, R=128) | 1.60 | 37 | 1060.4 | $1.39 | `memory_bound` |
| 32K | TurboQuant-MSE 4b | 2.58 | 23 | 657.8 | $2.23 | `memory_bound` |
| 32K | TurboQuant-MSE 2b | 1.33 | 45 | 1282.2 | $1.15 | `memory_bound` |
| 128K | FP16 | 40.00 | 1 | 33.8 | $43.45 | `memory_bound` |
| 128K | FP8 E4M3 | 20.00 | 2 | 67.6 | $21.73 | `memory_bound` |
| 128K | KIVI-4 (g=64, R=128) | 11.28 | 5 | 146.4 | $10.04 | `memory_bound` |
| 128K | KIVI-2 (g=64, R=128) | 6.28 | 9 | 263.2 | $5.58 | `memory_bound` |
| 128K | TurboQuant-MSE 4b | 10.31 | 5 | 152.4 | $9.64 | `memory_bound` |
| 128K | TurboQuant-MSE 2b | 5.31 | 11 | 316.8 | $4.64 | `memory_bound` |

## 4. Key Findings

1. **KIVI-4 beats per-tensor FP8 E4M3 at lower memory:** `KIVI-4 (g=32, R=0)` achieves higher attention cosine similarity (`0.99423` vs `0.99380`), lower max logit error (`0.3563` vs `0.5371`), and higher attention SQNR (`19.26` vs `18.70 dB`) while consuming `37.5%` fewer bytes (`1280` vs `2048 B/tok/layer`).
2. **Axis assignment is decisive:** At 2-bit (`g=64, R=0`), switching `K` from `per_channel` to `per_token` drops K SQNR by `12.29 dB` (`14.21 -> 1.92 dB`) and spikes max logit error from `1.9860` to `8.5977` (attention cosine `0.84286 -> 0.36096`). Switching `V` from `per_token` to `per_channel` drops V SQNR by `4.40 dB` (`7.17 -> 2.77 dB`) and collapses attention SQNR to `-3.89 dB`. At 4-bit, `per_token` K loses `11.11 dB` K SQNR and increases max logit error `3.4x`.
3. **Why KIVI-2 still trails TurboQuant-MSE on `V` but leads on `K`:** Without group scale/zp overhead, TurboQuant-MSE 2-bit (`2.125 bpe`, `544 B/tok/L`) is `15.0%` smaller than KIVI-2 (`g=64, R=0`, `640 B/tok/L`), beats KIVI-2 on `V` (`9.36` vs `7.17 dB`, `+2.19 dB`), and beats unrotated `per_token` KIVI-2 on `K` (`9.74` vs `1.92 dB`, `+7.82 dB`). However, because TurboQuant-MSE is data-oblivious per vector, persistent constant-bias `K` channels inflate the vector norm before rotation, leaving KIVI-2 `per_channel` ahead on `K` (`14.21` vs `9.74 dB`) and max logit error (`1.9860` vs `3.9913`). Adding per-channel mean centering or a 1-bit QJL inner-product residual (`arXiv:2406.03482`, `arXiv:2504.19874`) closes that gap.
4. **Residual window amortization:** At `4K` context, `R=128` adds `+0.42 bpe` to KIVI-2 `g=64` (`2.500 -> 2.922`). By `32K` it shrinks to `+0.053 bpe` (`2.553`), and at `128K` to `+0.013 bpe` (`2.513`, `6.28 GiB/seq` vs `40.00 GiB/seq` FP16).

## 5. Cost & Capacity Implications (Analytical Simulation, NOT Hardware Measurement)

Because `Llama-3 70B` decode remains memory-bandwidth-bound across all batches shown (`t_mem > t_gemm + t_attn` on H200), shrinking KV cache increases concurrent batch size `B_max` without proportionally growing weight reads (`70.6 GB` FP8 amortized across `B_max` requests):

- At `32K` context, `KIVI-2 (g=64, R=128)` lifts `B_max` from `6` (`FP16`) to `37`, projecting `~6.2x` lower output-token cost (`$8.61 -> $1.39 / 1M` tokens). `KIVI-4` reaches `B_max = 21` (`$2.45 / 1M`, `~3.5x` lower) with near-FP8/better-than-FP8 synthetic fidelity.
- At `128K` context, `FP16` fits only `1` sequence (`$43.45 / 1M`), whereas `KIVI-2` fits `9` (`$5.58 / 1M`, `~7.8x` lower).
- Note on `32K FP8 E4M3`: `Max Batch` is `11` rather than `12` because `80 * 8 = 640 B` of per-layer FP32 scales pushes one sequence slightly above `5.00 GiB`, triggering exact integer-floor capacity rounding against the `60.0 GiB` pool.
- **Real-world caveats:** Analytical estimates omit dequantization/repacking kernel overhead, PagedAttention block fragmentation, and prefill/TTFT interference. For reference, the KIVI paper reports `2.6x` lower peak memory (including weights), up to `4x` larger batch sizes, and `2.35x-3.47x` throughput on Llama, Falcon, and Mistral workloads (`arXiv:2402.02750v2`).

## 6. Follow-Up Proposals

1. **Pre-RoPE centering + QJL 1-bit residual:** Add `(B-1)`-bit TurboQuant-MSE + 1-bit sign-projected QJL residual (`arXiv:2406.03482v2`, `arXiv:2504.19874v1`) and compare unbiased inner-product error against KIVI-2/3 on persistent-bias keys.
2. **Mixed K/V precision & sink pinning:** Evaluate `K=4b per_channel, V=2b per_token` (or pinning `num_sinks=4` tokens in FP16 alongside the recent window) to test whether asymmetric bit allocation outperforms uniform 2-bit on logit stability.
3. **Real model trace validation:** Replace synthetic outlier tensors with real layer-wise `K`/`V` captures from a small open model (e.g., Qwen/Llama-class pre-RoPE and post-RoPE keys) and benchmark fused CUDA/Triton dequant-attention kernels when GPU hardware is available.

## 7. References

- Liu, Z., Yuan, J., Jin, H., Zhong, S., Xu, Z., Braverman, V., Chen, B., & Hu, X. (2024). *KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache.* ICML 2024, [`arXiv:2402.02750v2`](https://arxiv.org/abs/2402.02750).
- Hooper, C., Kim, S., Mohammadzadeh, H., Mahoney, M. W., Shao, Y. S., Keutzer, K., & Gholami, A. (2024). *KVQuant: Towards 10 Million Context Length LLM Inference with KV Cache Quantization.* NeurIPS 2024, [`arXiv:2401.18079v6`](https://arxiv.org/abs/2401.18079) (reports `<0.1` perplexity degradation at 3-bit and up to `1M` context on A100-80GB / `~1.7x` matvec speedup over FP16).
- Zandieh, A., Daliri, M., & Han, I. (2024). *QJL: 1-Bit Quantized JL Transform for KV Cache Quantization with Zero Overhead.* [`arXiv:2406.03482v2`](https://arxiv.org/abs/2406.03482) (eliminates per-block scale/zero-point overhead via JL sign sketches; reports `>5x` KV reduction at 3 bits).
- Zandieh, A., Daliri, M., Hadian, M., & Mirrokni, V. (2025). *TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate.* [`arXiv:2504.19874v1`](https://arxiv.org/abs/2504.19874) (reports quality neutrality at `3.5` bits/channel and marginal degradation at `2.5` bits/channel for KV cache quantization).
- RunPod H200 SXM on-demand single-GPU list price (`$5.29/hr`, Dec 2026), used solely as the illustrative rate parameter in Section 5.
