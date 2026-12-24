# FP8 (`E4M3fn` / `E5M2`) KV-Cache Quantization vs. MLA Compression (8K–128K)

Reference implementation: [`src/inference_frontier/fp8_kv.py`](../../src/inference_frontier/fp8_kv.py) · Tests: [`tests/test_fp8_kv.py`](../../tests/test_fp8_kv.py) · Proposal: [`PROPOSALS.md`](../../PROPOSALS.md) #5.

> **Disclaimer:** KV-cache byte counts, compression ratios, concurrency slots, and H200/GB200 P/D transfer latencies below are **analytical simulation, not hardware measurement**, derived from published specs in [`hw_sim.py`](../../src/inference_frontier/hw_sim.py) (`HARDWARE_PRESETS`). Attention cosine similarity, max logit error, logit RMSE, and relative L2 error are **CPU-measured tensor metrics** (1 thread) on a deterministic synthetic sequence with attention sinks and sparse outliers.

## 1. Technique & Format Details

Long-context autoregressive serving is bounded by KV-cache capacity, HBM bandwidth, and prefill-to-decode (P/D) transfer latency across disaggregated clusters. Two orthogonal levers shrink the cache:

1. **Architectural latent compression — MLA** ([DeepSeek-V2](https://arxiv.org/abs/2405.04434), [DeepSeek-V3](https://arxiv.org/abs/2412.19437)): projects KV states into a single low-rank latent `c_kv` (`d_c = 512`) plus a decoupled shared RoPE key `k_r` (`d_R = 64`), caching `576` elements/token/layer instead of `2,048` (`GQA-8, d=128`, a `3.56x` reduction) or `32,768` (`MHA-128, d=128`, `56.89x`). During decode, `W_UK` and `W_UV` are absorbed into queries and latent outputs (`src/inference_frontier/mla_kv.py`), avoiding KV materialization. *(Note: `hw_sim.py` uses `default_mla_ratio=8.0` as an aggressive proxy on `deepseek_v4_1_flash_763b_a16b`, whereas DeepSeek-V2/V3's published geometry yields `3.56x` vs. `GQA-8`.)*
2. **8-bit floating-point storage — FP8 KV cache** ([Micikevicius et al., 2022](https://arxiv.org/abs/2209.05433); [OCP OFP8 Rev 1.0/1.1](https://www.opencompute.org/documents/ocp-8-bit-floating-point-specification-ofp8-revision-1-1-final-pdf)): replaces 16-bit elements with 1-byte floats paired with FP32 scale factors. Because latent compression shrinks element count and FP8 shrinks element width, **MLA + FP8 stacks multiplicatively** (`3.56x * 1.97x ≈ 7.01x` vs. `GQA-8 FP16` including per-token FP32 scales).

| Format | Bits (`S/E/M`) | Bias | Max Normal | Min Normal | Min Subnormal | Special Encodings & Implementation Handling |
|---|---|---:|---:|---:|---:|---|
| **`E4M3fn`** (`torch.float8_e4m3fn`) | `1 / 4 / 3` | 7 | `448.0` | `2^-6` (`0.015625`) | `2^-9` (`0.001953`) | No infinities; `exp=15, mant=7` is `NaN`. Finite overflows and `+-inf` saturate to `+-448.0`; `NaN` stays `NaN`. |
| **`E5M2`** (`torch.float8_e5m2`) | `1 / 5 / 2` | 15 | `57344.0` | `2^-14` (`6.10e-5`) | `2^-16` (`1.53e-5`) | IEEE-like `exp=31, mant=0` (`+-inf`), `mant!=0` (`NaN`). `fp8_kv.py` clamps to `+-57344.0` before cast so saturated KV entries cannot create `inf - inf = NaN` logits. |

**Implementation choices in `fp8_kv.py`:**
- **Real 1-byte storage & RNE rounding:** Stores `torch.float8_e4m3fn` / `torch.float8_e5m2` directly (`element_size() == 1`) with IEEE round-to-nearest-even (RNE). We reuse `FP8_E4M3_MAX` and `FP8_E4M3_POS_TABLE` from `nvfp4.py`, but intentionally wrap PyTorch's native RNE cast instead of calling `nvfp4.quantize_fp8_e4m3` (which uses round-down `torch.bucketize` and maps `NaN` to `0.0`).
- **Subnormals & non-finite isolation:** Subnormals are preserved by default per OFP8/IEEE 754 (`flush_subnormals=True` enables FTZ for ablation/hardware parity). Dynamic `amax` reductions ignore `NaN`/`+-inf` so one corrupt entry cannot poison sibling elements; all-zero slices use `scale = 1.0`.
- **Scaling granularities:** Supports `per_tensor`, `per_head`, `per_token`, and `per_token_head` (mirroring vLLM's scalar, calibrated per-head, and dynamic `fp8_per_token_head` modes; [vLLM docs](https://docs.vllm.ai/en/latest/features/quantization/quantized_kvcache/)). For `MLA` `(B, T, R)`, there is one shared latent head, so `per_token_head` coincides with `per_token` (`2 * 4 = 8 B/tok/L` FP32 scales for `c_kv` and `k_r`), versus `2 * 8 * 4 = 64 B/tok/L` for `GQA-8`.

## 2. Reproducible Benchmark Output

Command:
```bash
OMP_NUM_THREADS=1 PYTHONPATH=src .venv/bin/python -c "from inference_frontier.fp8_kv import run_benchmark; print(run_benchmark())"
```

Exact output:

### FP8 KV-Cache Quantization vs. MLA Compression (8K-128K)

> Environment: `x86_64`, `Python 3.12.16`, `PyTorch 2.16.0+cpu`, CPU-only (1 thread), runtime `14.33s`.
>
> **Methodology note:** Columns marked `*` (`B/tok/L`, `Total GB`, `Ratio`, and `H200`/`GB200` P/D transfer `ms`) are **analytical simulation, not hardware measurement** using DeepSeek-V3-class 61L (GQA-8 d=128 vs. MLA d_c=512 + d_R=64) (decimal `1e9` bytes/GB, FP32 scale metadata included, unidirectional NVLink bandwidth from `hw_sim.HARDWARE_PRESETS`, batch size 1). `Cos Sim`, `Max |dLogit|`, `Logit RMSE`, and `Out Rel L2` are **CPU-measured tensor metrics** from single-token decode attention on a synthetic sequence with attention sinks (`4` tokens, `8x`) and sparse outliers (`1%` tokens, `15%` channels, `30x` std), using `MLAAttention` (`d_model=256, H=16, d_c=32, d_nope=16, d_rope=8, d_v=16`) vs. matched `nn.Linear` GQA-4 (`H_kv=4`) against each architecture's own FP16 KV reference. Reference logit stds: 8K: GQA=0.515/MLA=0.370, 32K: GQA=0.548/MLA=0.415, 64K: GQA=0.518/MLA=0.380, 128K: GQA=0.496/MLA=0.375.

#### 1. Context Sweep (`scale_mode=per_token_head`)

| Ctx | Variant | B/tok/L* | Total GB* | Ratio* | H200 NVLink (450 GB/s) ms* | GB200 NVLink (900 GB/s) ms* | Cos Sim | Max \|dLogit\| | Logit RMSE | Out Rel L2 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8K | `GQA-FP16` | 4096.0 | 2.05 | 1.00x | 4.55 | 2.27 | 1.000000 | 0.0000 | 0.0000 | 0.0000 |
| 8K | `GQA-FP8-E4M3` | 2112.0 | 1.06 | 1.94x | 2.35 | 1.17 | 0.999323 | 0.4111 | 0.0118 | 0.0380 |
| 8K | `GQA-FP8-E5M2` | 2112.0 | 1.06 | 1.94x | 2.35 | 1.17 | 0.997836 | 0.6596 | 0.0236 | 0.0659 |
| 8K | `MLA-FP16` | 1152.0 | 0.58 | 3.56x | 1.28 | 0.64 | 1.000000 | 0.0000 | 0.0000 | 0.0000 |
| 8K | `MLA-FP8-E4M3` | 584.0 | 0.29 | 7.01x | 0.65 | 0.32 | 0.998778 | 0.2554 | 0.0082 | 0.0505 |
| 8K | `MLA-FP8-E5M2` | 584.0 | 0.29 | 7.01x | 0.65 | 0.32 | 0.985739 | 0.4513 | 0.0168 | 0.1736 |
| 32K | `GQA-FP16` | 4096.0 | 8.19 | 1.00x | 18.19 | 9.10 | 1.000000 | 0.0000 | 0.0000 | 0.0000 |
| 32K | `GQA-FP8-E4M3` | 2112.0 | 4.22 | 1.94x | 9.38 | 4.69 | 0.997838 | 0.6395 | 0.0127 | 0.0672 |
| 32K | `GQA-FP8-E5M2` | 2112.0 | 4.22 | 1.94x | 9.38 | 4.69 | 0.994050 | 0.9719 | 0.0256 | 0.1089 |
| 32K | `MLA-FP16` | 1152.0 | 2.30 | 3.56x | 5.12 | 2.56 | 1.000000 | 0.0000 | 0.0000 | 0.0000 |
| 32K | `MLA-FP8-E4M3` | 584.0 | 1.17 | 7.01x | 2.59 | 1.30 | 0.999351 | 0.3096 | 0.0088 | 0.0360 |
| 32K | `MLA-FP8-E5M2` | 584.0 | 1.17 | 7.01x | 2.59 | 1.30 | 0.992699 | 0.8121 | 0.0181 | 0.1282 |
| 64K | `GQA-FP16` | 4096.0 | 16.37 | 1.00x | 36.39 | 18.19 | 1.000000 | 0.0000 | 0.0000 | 0.0000 |
| 64K | `GQA-FP8-E4M3` | 2112.0 | 8.44 | 1.94x | 18.76 | 9.38 | 0.999157 | 0.5044 | 0.0122 | 0.0418 |
| 64K | `GQA-FP8-E5M2` | 2112.0 | 8.44 | 1.94x | 18.76 | 9.38 | 0.995451 | 1.0670 | 0.0241 | 0.0962 |
| 64K | `MLA-FP16` | 1152.0 | 4.61 | 3.56x | 10.23 | 5.12 | 1.000000 | 0.0000 | 0.0000 | 0.0000 |
| 64K | `MLA-FP8-E4M3` | 584.0 | 2.33 | 7.01x | 5.19 | 2.59 | 0.998051 | 0.2839 | 0.0081 | 0.0699 |
| 64K | `MLA-FP8-E5M2` | 584.0 | 2.33 | 7.01x | 5.19 | 2.59 | 0.996529 | 0.5912 | 0.0162 | 0.0922 |
| 128K | `GQA-FP16` | 4096.0 | 32.75 | 1.00x | 72.78 | 36.39 | 1.000000 | 0.0000 | 0.0000 | 0.0000 |
| 128K | `GQA-FP8-E4M3` | 2112.0 | 16.89 | 1.94x | 37.53 | 18.76 | 0.997517 | 0.5264 | 0.0116 | 0.0707 |
| 128K | `GQA-FP8-E5M2` | 2112.0 | 16.89 | 1.94x | 37.53 | 18.76 | 0.992434 | 1.0742 | 0.0232 | 0.1407 |
| 128K | `MLA-FP16` | 1152.0 | 9.21 | 3.56x | 20.47 | 10.23 | 1.000000 | 0.0000 | 0.0000 | 0.0000 |
| 128K | `MLA-FP8-E4M3` | 584.0 | 4.67 | 7.01x | 10.38 | 5.19 | 0.998305 | 0.3825 | 0.0080 | 0.0585 |
| 128K | `MLA-FP8-E5M2` | 584.0 | 4.67 | 7.01x | 10.38 | 5.19 | 0.993329 | 0.5994 | 0.0160 | 0.1153 |

#### 2. Scaling-Mode, `k_r` Precision, and Uncalibrated `scale=1.0` Ablation (`32K`)

Cells show `Cos Sim (Max |dLogit|)` measured on CPU; `B/tok/L*` is analytical (includes FP32 scales).

| Mode | GQA B/tok/L* | GQA-E4M3 | GQA-E5M2 | MLA B/tok/L* | MLA-E4M3 | MLA-E5M2 |
|---|---:|---:|---:|---:|---:|---:|
| `per_tensor` | 2048.0 | 0.997232 (0.537) | 0.988452 (0.960) | 576.0 | 0.997131 (0.389) | 0.993510 (1.334) |
| `per_head` | 2048.0 | 0.995747 (0.537) | 0.979403 (1.341) | 576.0 | 0.997131 (0.389) | 0.993510 (1.334) |
| `per_token` | 2056.0 | 0.996909 (0.639) | 0.990121 (0.945) | 584.0 | 0.999351 (0.310) | 0.992699 (0.812) |
| `per_token_head` | 2112.0 | 0.997838 (0.639) | 0.994050 (0.972) | 584.0 | 0.999351 (0.310) | 0.992699 (0.812) |
| `per_token_head` (`k_r` FP16) | - | - | - | 644.0 | 0.999354 (0.221) | 0.997424 (0.430) |
| `static scale=1.0` | 2048.0 | 0.998105 (0.570) | 0.987289 (1.156) | 576.0 | 0.998973 (0.557) | 0.991484 (0.848) |

#### 3. Intra-Slice Extreme Dynamic Range Probe (`[1e4, 0.1, -0.1, 0.05, 0.01]`, `per_tensor`)

- Max relative error on the small entries (`0.01..0.1` alongside `1e4`, `1e6x` span): **E4M3fn = `100.0%`** (subnormal/underflow regime) vs. **E5M2 = `9.0%`** (stays normal).

## 3. Key Takeaways

- **E4M3fn consistently halves logit RMSE vs. E5M2:** Across 8K–128K, E4M3fn's extra mantissa bit cuts `Logit RMSE` by `~2.0x` on both GQA (`0.0116–0.0127` vs. `0.0232–0.0256`) and MLA (`0.0080–0.0088` vs. `0.0160–0.0181`), keeping cosine similarity `>= 0.9975` even with `30x` outlier spikes.
- **When E5M2 wins:** If a single unsplit scaling slice spans `>= 10^5x` (`1e4` alongside `0.01`), E4M3fn drops small entries into subnormals/zero (`100.0%` max rel error), while E5M2 stays normal (`9.0%`). Real workloads with uncalibrated `scale=1.0` and activations `> 448` also clip in E4M3fn; in our 32K synthetic check, projected KV magnitudes peaked at `26.3–32.5` (`std ≈ 0.90`), which explains why `static scale=1.0` remained accurate here without clipping.
- **Keeping MLA's RoPE key `k_r` in FP16 is a cheap accuracy lever:** Adding `60 B/tok/L` (`584 -> 644 B/tok/L`, `+10.3%`) cuts `Max |dLogit|` at 32K from `0.310 -> 0.221` (E4M3) and `0.812 -> 0.430` (E5M2), lifting E5M2 cosine similarity from `0.992699 -> 0.997424`.
- **Metadata overhead matters more for GQA than MLA:** Dynamic `per_token_head` FP32 scales add `3.1%` overhead on `GQA-8` (`2048 -> 2112 B/tok/L`, `1.94x` vs. `2.00x`) vs. only `1.4%` on `MLA` (`576 -> 584 B/tok/L`, `7.01x` vs. `7.11x`).

## 4. Cost & Disaggregated Serving Implications (Analytical Estimate)

Using `128K` (`131,072` tokens) per request on the `61L` DeepSeek-V3-class geometry (all figures below are **analytical capacity estimates, not end-to-end throughput benchmarks**):

| Scheme (`per_token_head`) | KV GB / 128K Req | H200 (60 GB KV budget) Slots | H200 `$/slot-hr`* | GB200 (100 GB KV budget) Slots | GB200 `$/slot-hr`* | H200 / GB200 P/D Xfer (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `GQA-FP16` | 32.75 | 1 | $6.00 | 3 | $4.59 | 72.78 / 36.39 |
| `GQA-FP8-E4M3` | 16.89 | 3 | $2.00 | 5 | $2.75 | 37.53 / 18.76 |
| `MLA-FP16` | 9.21 | 6 | $1.00 | 10 | $1.38 | 20.47 / 10.23 |
| `MLA-FP8-E4M3` | 4.67 | 12 | $0.50 | 21 | $0.66 | 10.38 / 5.19 |

*\*Indicative KV-slot-hour share = external GPU-hour list rate ÷ concurrent 128K slots (ignoring prefill compute, weights, attention FLOPs, and SLA queueing). Rates cited from Dec 2026 snapshots: H200 `$6.00/GPU-hr` list ([Fal.ai](https://fal.ai/learn/serverless/nvidia-h200-price)) and GB200 `$13.77/GPU-hr` typical on-demand ([GetDeploying](https://getdeploying.com/gpus/nvidia-gb200)); actual reserved rates vary materially.*

At 128K context, stacking **MLA + FP8-E4M3** cuts single-request P/D KV transfer latency over unidirectional NVLink from `72.78 ms -> 10.38 ms` on H200 (`450 GB/s`) and `36.39 ms -> 5.19 ms` on GB200 (`900 GB/s`), turning a noticeable TTFT tax into a sub-11 ms hop while expanding KV-capacity concurrency `7x–12x` on a fixed HBM budget.

## 5. Sources

- Micikevicius et al. (2022), *FP8 Formats for Deep Learning*, [arXiv:2209.05433](https://arxiv.org/abs/2209.05433).
- Open Compute Project (2023), *OCP 8-bit Floating Point Specification (OFP8) Revision 1.0 / 1.1*, [opencompute.org](https://www.opencompute.org/documents/ocp-8-bit-floating-point-specification-ofp8-revision-1-1-final-pdf).
- DeepSeek-AI (2024), *DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model*, [arXiv:2405.04434](https://arxiv.org/abs/2405.04434) (reported `93.3%` KV cache reduction and `5.76x` max generation throughput vs. DeepSeek 67B MHA).
- DeepSeek-AI (2024/2025), *DeepSeek-V3 Technical Report*, [arXiv:2412.19437](https://arxiv.org/abs/2412.19437) (`61` layers, `128` heads, `d_c = 512`, `d_R = 64`).
- vLLM Documentation, *Quantized KV Cache*, [docs.vllm.ai](https://docs.vllm.ai/en/latest/features/quantization/quantized_kvcache/).
- NVIDIA, *H200 Tensor Core GPU Specifications* (`141 GB` HBM3e, `4.8 TB/s`, `900 GB/s` bidirectional NVLink), [nvidia.com](https://www.nvidia.com/en-us/data-center/h200/).
- Indicative cloud GPU-hour snapshots (Dec 2026): [Fal.ai H200 Pricing](https://fal.ai/learn/serverless/nvidia-h200-price) (`$6.00/GPU-hr` list) and [GetDeploying GB200 Pricing](https://getdeploying.com/gpus/nvidia-gb200) (`$13.77/GPU-hr` typical on-demand).
