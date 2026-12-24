# Entropy- & Head-Importance-Guided Dynamic KV Bitwidth Allocator

Reference module: [`src/inference_frontier/entropy_kv_quant.py`](../../src/inference_frontier/entropy_kv_quant.py)  
Unit tests: [`tests/test_entropy_kv_quant.py`](../../tests/test_entropy_kv_quant.py)  
Source proposal: Idea 6 in [`docs/research/inference_innovations.md`](inference_innovations.md)  
Environment: `x86_64`, `Python 3.12.16`, `PyTorch 2.16.0+cpu`, CPU-only (`OMP_NUM_THREADS=1`, 1 thread).

> **Evidence boundary:** Sections 3.1-3.3 report **real CPU PyTorch measurements** on deterministic synthetic multi-role KV tensors. Section 3.4 reports **analytical simulation, not hardware measurement**, derived from exact bit-packed byte accounting on `Llama-3 70B` geometry in `hw_sim.MODEL_PRESETS`.

## 1. Motivation & Method

Uniform KV-cache quantization (`FP8`, `NVFP4`, or `KIVI-2/4`) allocates the same bitwidth to every KV head even though attention heads play heterogeneous roles: sharp retrieval/induction heads focus sharply on a handful of distant tokens, entity heads attend moderately across several mid-context tokens, and diffuse/local streaming heads spread attention broadly or within the recent window.

`entropy_kv_quant` composes Wave-1 primitives without duplicating quantization or RoPE logic:

- **Per-KV-head-group scoring (`score_kv_heads`)**:
  - Reuses [`kv_eviction._reduce_token_scores`](../../src/inference_frontier/kv_eviction.py) to aggregate per-key attention mass inside each GQA group.
  - Excludes the `num_sinks` FP16 tokens and optional `residual_window` recent tokens so scores reflect only the *quantized body* `[num_sinks : T - R]`.
  - Combines conditional distant sharpness (`1 - H_dist / log(L_dist)`) and top-`k` distant heavy-hitter share (`heavy_hitter_share`, optionally weighted by normalized value L2 norm), gated by `distant_frac`.
  - Takes `max` across sibling query heads in each GQA group so a single retrieval query head protects the shared KV head.
- **Exact-budget multiple-choice knapsack allocator (`allocate_head_bitwidths`)**:
  - Assigns each KV head a tier from hardware-aligned Wave-1 quantizers:
    - `fp8`: [`kv_lowbit.quantize_fp8_kv`](../../src/inference_frontier/kv_lowbit.py) (plus cross-check via [`fp8_kv.quantize_fp8`](../../src/inference_frontier/fp8_kv.py) IEEE E4M3fn).
    - `nvfp4`: [`nvfp4.quantize_nvfp4`](../../src/inference_frontier/nvfp4.py) (`block_size=16`, FP8 E4M3 block scale + FP32 global scale).
    - `kivi4` / `kivi2`: [`kv_lowbit.quantize_groupwise_asymmetric`](../../src/inference_frontier/kv_lowbit.py) (`per_channel` K / `per_token` V, `g=64`, FP16 scale + zero-point, exact streaming tail residual).
    - `fp16`: unquantized `num_sinks` tokens (and optional full-precision tier).
  - Evaluates all direct upward jumps `(head, cur_tier -> cand_tier)` ranked by `priority * dUtility / dBytes` using nominal payload bit capacity as utility (`2, 4, 4, 8, 16`), which naturally handles non-convex metadata ratios (`fp8`'s ~0.001 bpe scale vs. `nvfp4`/`kivi`'s 0.5 bpe metadata).
  - Computes exact bytes with `compute_head_packed_bytes` and asserts `cache.total_bytes() == plan.total_bytes`.
- **RoPE & MLA safety checks**:
  - Quantizes keys **pre-RoPE** and applies [`mla_kv.apply_rope`](../../src/inference_frontier/mla_kv.py) after dequantization so persistent channel outliers are not smeared sinusoidally across sequence tokens.
  - Tests MLA's decoupled shared RoPE key `k_r` via [`mla_kv.MLAAttention`](../../src/inference_frontier/mla_kv.py) and [`fp8_kv._decode_mla_absorbed`](../../src/inference_frontier/fp8_kv.py).
  - Supports optional Walsh-Hadamard Rademacher rotation via [`kv_lowbit.make_rademacher_signs`](../../src/inference_frontier/kv_lowbit.py) and `randomized_hadamard_rotate` / `unrotate`.

## 2. Prior Work Referenced

Cited identifiers follow [`docs/research/inference_innovations.md`](inference_innovations.md) (no unverified numerical claims repeated here):

- `KIVI` (`arXiv:2402.02750`): tuning-free asymmetric per-channel K / per-token V KV quantization with residual window.
- `Ada-KV` (`arXiv:2407.11550`): head-adaptive KV budget allocation intuition using attention mass / value norms.
- `StreamingLLM` (`arXiv:2309.17453`): preserving initial attention-sink tokens at full precision.
- `Adaptive KV-Cache Quantization` (`arXiv:2604.04722`) and `Rate-Distortion Memory Compaction` (`arXiv:2607.08032`): listed in Idea 6 for dynamic bitwidth allocation context.

## 3. Verbatim `run_benchmark()` Output

Reproduce with:

```bash
OMP_NUM_THREADS=1 PYTHONPATH=src .venv/bin/python -c \
  "from inference_frontier.entropy_kv_quant import run_benchmark; print(run_benchmark())"
```

### Entropy- & Head-Importance-Guided Dynamic KV Bitwidth Allocator

> Environment: `x86_64`, `Python 3.12.16`, `PyTorch 2.16.0+cpu`, CPU-only (1 thread), runtime `1.10s`.
> Workload: `B=1, H_kv=8, seq=516` (`4` FP16 sinks + `512` body tokens = `8 x g=64` full groups), `d=64, Q=16`, persistent pre-RoPE K outliers (`4 ch, +/-8`), sparse V spikes (`2.5%, 5x`), RoPE applied.

### 1. Per-Head Sensitivity Scoring & Assigned Tiers

| Head | Role | H (nats) | Norm H | Dist Frac | Dist Sharp | HH Share | Sensitivity | <=4.5 (NVFP4) | <=4.5 (KIVI-4) | <=4.0 |
|---:|---|---:|---:|---:|---:|---:|---:|---|---|---|
| 0 | `retrieval` | 0.167 | 0.027 | 0.996 | 0.978 | 0.993 | 0.981 | `fp8` | `fp8` | `fp8` |
| 1 | `streaming_diffuse` | 6.125 | 0.981 | 0.990 | 0.019 | 0.045 | 0.032 | `kivi2` | `kivi2` | `kivi2` |
| 2 | `entity` | 3.106 | 0.497 | 1.000 | 0.502 | 0.211 | 0.357 | `nvfp4` | `kivi4` | `kivi2` |
| 3 | `streaming_local` | 5.159 | 0.826 | 0.997 | 0.174 | 0.128 | 0.151 | `kivi2` | `kivi2` | `kivi2` |
| 4 | `retrieval` | 1.685 | 0.270 | 1.000 | 0.730 | 0.841 | 0.786 | `fp8` | `fp8` | `fp8` |
| 5 | `streaming_diffuse` | 6.082 | 0.974 | 0.988 | 0.026 | 0.055 | 0.040 | `kivi2` | `kivi2` | `kivi2` |
| 6 | `entity` | 4.269 | 0.683 | 0.998 | 0.316 | 0.060 | 0.188 | `nvfp4` | `kivi4` | `kivi2` |
| 7 | `streaming_local` | 5.505 | 0.881 | 0.999 | 0.118 | 0.068 | 0.093 | `kivi2` | `kivi2` | `kivi2` |

### 2. Multi-Role Attention Comparison (CPU PyTorch Measured Metrics)

Effective bpe includes FP16 sinks, FP32/FP8/FP16 scales, zero-points, and any residual tail. `Needle->V Cos` measures retrieval output alignment to the planted needle value vector.

| Policy | Tier Mix | Eff. bpe | vs FP16 | vs FP8 | Output Cos | Needle Cos | Needle->V Cos | Stream Cos | Needle Rel L2 | Max \|dLogit\| | KL Proxy |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Uniform FP16 | 8 fp16 | 16.000 | 1.00x | 0.50x | 1.00000 | 1.00000 | 0.99903 | 1.00000 | 0.0000 | 0.0000 | 0.00000 |
| Uniform FP8 (`kv_lowbit`) | 8 fp8 | 8.063 | 1.98x | 0.99x | 0.99707 | 0.99944 | 0.99766 | 0.99881 | 0.0674 | 1.0501 | 0.00705 |
| Uniform NVFP4 (g=16) | 8 nvfp4 | 4.590 | 3.49x | 1.74x | 0.97656 | 0.98913 | 0.98483 | 0.99106 | 0.2056 | 1.6862 | 0.04388 |
| Uniform KIVI-4 (g=64) | 8 kivi4 | 4.589 | 3.49x | 1.74x | 0.99551 | 0.99493 | 0.99394 | 0.99621 | 0.0973 | 0.3170 | 0.00085 |
| Uniform KIVI-2 (g=64) | 8 kivi2 | 2.605 | 6.14x | 3.07x | 0.90630 | 0.89701 | 0.89288 | 0.92172 | 0.4487 | 1.6049 | 0.01676 |
| Entropy-Guided (<=4.5, NVFP4) | 2 fp8, 2 nvfp4, 4 kivi2 | 4.466 | 3.58x | 1.79x | 0.94447 | 0.99944 | 0.99766 | 0.92172 | 0.0674 | 1.0501 | 0.02704 |
| Entropy-Guided (<=4.5, KIVI-4) | 2 fp8, 2 kivi4, 4 kivi2 | 4.465 | 3.58x | 1.79x | 0.95939 | 0.99944 | 0.99766 | 0.92172 | 0.0674 | 1.0501 | 0.00656 |
| Entropy-Guided (<=4.0, NVFP4) | 2 fp8, 6 kivi2 | 3.969 | 4.03x | 2.02x | 0.93190 | 0.99944 | 0.99766 | 0.92172 | 0.0674 | 1.0501 | 0.01440 |
| Entropy-Only (<=4.5, NVFP4) | 2 fp8, 2 nvfp4, 4 kivi2 | 4.466 | 3.58x | 1.79x | 0.94447 | 0.99944 | 0.99766 | 0.92172 | 0.0674 | 1.0501 | 0.02704 |
| Random (matched bpe, s=123) | 2 fp8, 2 nvfp4, 4 kivi2 | 4.466 | 3.58x | 1.79x | 0.93935 | 0.89701 | 0.89288 | 0.97488 | 0.4487 | 1.6049 | 0.02136 |
| Uniform FP8-E4M3 (`fp8_kv` IEEE, 0 sinks) | 8 fp8 | 8.001 | - | - | 0.99692 | 0.99932 | - | - | - | 1.0501 | - |

### 3. Component Ablations (CPU PyTorch Measured Metrics)

| Ablation | Eff. bpe | Output Cos | Needle Cos | Needle Rel L2 | Max \|dLogit\| | K SQNR (dB) | V SQNR (dB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Pre-RoPE K (default) | 4.466 | 0.94447 | 0.99944 | 0.0674 | 1.0501 | 20.57 | 10.76 |
| Post-RoPE K | 4.466 | 0.94131 | 0.99940 | 0.0353 | 1.0091 | 16.50 | 10.76 |
| KIVI-2 (K:per_ch, V:per_tok) | 2.605 | 0.90630 | 0.89701 | 0.4487 | 1.6049 | 18.84 | 7.88 |
| KIVI-2 (K:per_tok, V:per_ch) | 2.605 | 0.55595 | 0.49220 | 0.7098 | 7.3821 | 2.17 | 3.79 |
| Mixed w/ num_sinks=0 | 4.402 | 0.94165 | 0.99932 | 0.0694 | 1.0501 | 20.55 | 10.31 |
| KIVI-2 + RHT rotation | 2.605 | 0.91231 | 0.91764 | 0.4645 | 1.4234 | 18.83 | 7.60 |
| Mixed (<=4.5) + RHT on KIVI | 4.466 | 0.93847 | 0.99944 | 0.0674 | 1.0501 | 20.56 | 10.43 |

MLA decoupled `k_r` safety check (`c_kv` in `kivi2`, `seq=260` = `4` FP16 sinks + `256` body tokens, `d_c=64`, `d_rope=16`):

| `k_r` Tier | `c_kv` Tier | Eff. bpe | Output Cos | Max \|dLogit\| | `k_r` SQNR (dB) |
|---|---|---:|---:|---:|---:|
| `fp16` | `kivi2` | 5.366 | 0.97975 | 0.3153 | inf |
| `fp8` | `kivi2` | 3.792 | 0.97973 | 0.3174 | 32.46 |
| `kivi2` | `kivi2` | 2.708 | 0.97836 | 0.5990 | 7.85 |

### 4. Analytical KV GiB/seq Scaling — analytical simulation, not hardware measurement

Model: `Llama-3 70B` (`80` layers, `H_kv=8`, `d=128`, `num_sinks=4` FP16, `g=64`, `R=0`). All bytes include packed codes, scales, zero-points, FP16 sinks, and any unaligned KIVI per-channel tail (`(ctx - 4) % 64 = 60` FP16 tokens).

| Ctx | Policy | Eff. bpe | B/tok/L | KV GiB/seq | vs FP16 | vs FP8 | GiB Saved vs FP8 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 4K | Uniform FP16 | 16.000 | 4096.0 | 1.25 | 1.00x | 0.50x | -0.62 |
| 4K | Uniform FP8 | 8.008 | 2050.0 | 0.63 | 2.00x | 1.00x | 0.00 |
| 4K | Uniform NVFP4 (g=16) | 4.511 | 1154.9 | 0.35 | 3.55x | 1.78x | 0.27 |
| 4K | Uniform KIVI-4 (g=64) | 4.595 | 1176.4 | 0.36 | 3.48x | 1.74x | 0.27 |
| 4K | Uniform KIVI-2 (g=64) | 2.612 | 668.7 | 0.20 | 6.13x | 3.07x | 0.42 |
| 4K | Mixed: 2 FP8 + 2 NVFP4 + 4 KIVI-2 | 4.436 | 1135.6 | 0.35 | 3.61x | 1.81x | 0.28 |
| 4K | Mixed: 2 FP8 + 2 KIVI-4 + 4 KIVI-2 | 4.457 | 1141.0 | 0.35 | 3.59x | 1.80x | 0.28 |
| 4K | Mixed: 2 FP8 + 6 KIVI-2 | 3.961 | 1014.0 | 0.31 | 4.04x | 2.02x | 0.32 |
| 32K | Uniform FP16 | 16.000 | 4096.0 | 10.00 | 1.00x | 0.50x | -5.00 |
| 32K | Uniform FP8 | 8.001 | 2048.3 | 5.00 | 2.00x | 1.00x | 0.00 |
| 32K | Uniform NVFP4 (g=16) | 4.501 | 1152.4 | 2.81 | 3.55x | 1.78x | 2.19 |
| 32K | Uniform KIVI-4 (g=64) | 4.512 | 1155.1 | 2.82 | 3.55x | 1.77x | 2.18 |
| 32K | Uniform KIVI-2 (g=64) | 2.514 | 643.6 | 1.57 | 6.36x | 3.18x | 3.43 |
| 32K | Mixed: 2 FP8 + 2 NVFP4 + 4 KIVI-2 | 4.383 | 1121.9 | 2.74 | 3.65x | 1.83x | 2.26 |
| 32K | Mixed: 2 FP8 + 2 KIVI-4 + 4 KIVI-2 | 4.385 | 1122.6 | 2.74 | 3.65x | 1.82x | 2.26 |
| 32K | Mixed: 2 FP8 + 6 KIVI-2 | 3.886 | 994.8 | 2.43 | 4.12x | 2.06x | 2.57 |
| 128K | Uniform FP16 | 16.000 | 4096.0 | 40.00 | 1.00x | 0.50x | -20.00 |
| 128K | Uniform FP8 | 8.000 | 2048.1 | 20.00 | 2.00x | 1.00x | 0.00 |
| 128K | Uniform NVFP4 (g=16) | 4.500 | 1152.1 | 11.25 | 3.56x | 1.78x | 8.75 |
| 128K | Uniform KIVI-4 (g=64) | 4.503 | 1152.8 | 11.26 | 3.55x | 1.78x | 8.74 |
| 128K | Uniform KIVI-2 (g=64) | 2.504 | 640.9 | 6.26 | 6.39x | 3.20x | 13.74 |
| 128K | Mixed: 2 FP8 + 2 NVFP4 + 4 KIVI-2 | 4.377 | 1120.5 | 10.94 | 3.66x | 1.83x | 9.06 |
| 128K | Mixed: 2 FP8 + 2 KIVI-4 + 4 KIVI-2 | 4.378 | 1120.7 | 10.94 | 3.66x | 1.83x | 9.06 |
| 128K | Mixed: 2 FP8 + 6 KIVI-2 | 3.878 | 992.7 | 9.69 | 4.13x | 2.06x | 10.31 |

## 4. Key Findings & Honest Tradeoffs

1. **Needle preservation within <= 4.5 bpe:** On interleaved multi-role heads (`2 retrieval, 2 entity, 4 streaming`), `Entropy-Guided (<=4.5, NVFP4)` (`4.466 bpe`, `1.79x` vs `FP8`, `3.58x` vs `FP16`) matches `Uniform FP8` exactly on retrieval heads (`Needle Cos = 0.99944`, `Needle->V Cos = 0.99766`, `Needle Rel L2 = 0.0674`), beating `Uniform NVFP4` (`0.98913`, `0.2056` L2, `4.590 bpe`) and matched-byte `Random` (`0.89701`, `0.4487` L2, `4.466 bpe`).
2. **KIVI-4 vs. NVFP4 under persistent channel outliers:** Flat 16-element `NVFP4` blocks run along `head_dim` (per-token), so persistent channel-wise `K` outliers raise the block scale for neighboring channels. Swapping the mid-tier from `NVFP4` to `KIVI-4 (g=64)` (`4.465 bpe`) improves `Output Cos` (`0.94447 -> 0.95939`) and cuts `KL Proxy` by `4.1x` (`0.02704 -> 0.00656`). For the same reason, `Entropy-Guided (<=4.0, NVFP4)` (`2 FP8 + 6 KIVI-2`, `3.969 bpe`, `2.02x` vs `FP8`) achieves lower `KL Proxy` (`0.01440`) than `<=4.5` with `NVFP4` on entity heads (`0.02704`).
3. **Uniform KIVI-4 tradeoff:** While mixed `2 FP8 + 2 KIVI-4 + 4 KIVI-2` beats `Uniform KIVI-4` on needle fidelity (`0.99944` vs `0.99493`, `0.0674` vs `0.0973` L2) and memory (`4.465` vs `4.589 bpe`), `Uniform KIVI-4` achieves higher overall `Output Cos` (`0.99551` vs `0.95939`) and lower `KL Proxy` (`0.00085` vs `0.00656`) because all 4 streaming heads stay at 4-bit instead of dropping to `KIVI-2`.
4. **Pre-RoPE K, axis granularity, sinks, and MLA `k_r`:**
   - Quantizing keys pre-RoPE lifts overall `K SQNR` by `+4.07 dB` (`16.50 -> 20.57 dB`) and `Output Cos` (`0.94131 -> 0.94447`).
   - Swapping `KIVI-2` axes (`K:per_token, V:per_channel`) collapses `K SQNR` by `16.67 dB` (`18.84 -> 2.17 dB`), `V SQNR` by `4.09 dB` (`7.88 -> 3.79 dB`), and `Needle Cos` (`0.89701 -> 0.49220`).
   - Retaining `4` FP16 sinks improves `Output Cos` (`0.94165 -> 0.94447`) and `V SQNR` (`10.31 -> 10.76 dB`) for `+0.064 bpe` at `seq=516`.
   - On MLA (`seq=260`), keeping `k_r` in `fp8` (`3.792 bpe`) retains `32.46 dB` `k_r SQNR` and `0.3174` max logit error (matching `fp16` `0.3153`); quantizing `k_r` to `kivi2` drops `k_r SQNR` to `7.85 dB` and raises max logit error to `0.5990`.
5. **Analytical KV savings (analytical simulation, not hardware measurement):** On `Llama-3 70B` at `128K`, `2 FP8 + 2 NVFP4/KIVI-4 + 4 KIVI-2` shrinks KV footprint from `20.00 GiB/seq` (`FP8`) and `40.00 GiB/seq` (`FP16`) to `10.94 GiB/seq` (`9.06 GiB` saved vs `FP8`, `1.83x`). At `3.878 bpe` (`2 FP8 + 6 KIVI-2`), footprint falls to `9.69 GiB/seq` (`10.31 GiB` saved vs `FP8`, `2.06x`).

## 5. Limitations & GPU Validation Next Steps

- Synthetic multi-role heads do not capture mid-generation head-role switching (a streaming head suddenly becoming a retrieval head while stored at `KIVI-2`).
- Managing three bitwidth pools (`fp8`, `nvfp4`/`kivi4`, `kivi2`) adds page-allocator complexity and potential warp/wave imbalance in custom Triton/TileLang decode kernels; short-context workloads also suffer KIVI per-channel tail alignment (`(4096 - 4) % 64 = 60` FP16 tokens unless sink slots are allocated outside 64-token pages).
- Hardware validation on GPU with RULER / Needle-in-a-Haystack / GSM8K-CoT and fused head-grouped mixed-precision paged decode kernels remains future work.
