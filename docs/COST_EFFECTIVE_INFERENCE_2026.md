# Cost-Effective LLM Inference Techniques (Late 2026 Survey)

**Snapshot date:** December 24, 2026  
**Scope:** Practical `$/1M-token` impact, quality risk, production maturity, hardware fit, and evidence provenance across the late-2026 inference stack — from quantization and KV-cache compression to sparse/hybrid architectures, block-diffusion speculation, disaggregated P/D serving, scheduling/goodput, hierarchical MoE offloading, and accelerator cost curves.

---

## Evidence Provenance Legend

Every quantitative claim in this survey is tagged by source type to separate marketing headlines from reproducible measurements:

| Tag | Meaning |
|---|---|
| **`[Independent/InferenceX]`** | Continuous open-source benchmark suite (SemiAnalysis InferenceX, formerly InferenceMAX) using published containers, GitHub PRs, and transparent cost formulas. |
| **`[Repo CPU-Verified]`** | Measured directly on CPU in this repository (`PYTHONPATH=src python -m benchmarks.run_all`, `Python 3.12.16`, `PyTorch 2.16.0+cpu`, 1 thread — see [`RESULTS.md`](../RESULTS.md)). Validates math/policy behavior, **not** GPU wall-clock speed. |
| **`[Academic-Reported]`** | Published in peer-reviewed venues (OSDI, ISCA, EuroSys, FAST, ICLR, ICML, MLSys, ACL) or arXiv preprints; subject to each paper's baseline and hardware setup. |
| **`[Vendor-Claimed]`** | Reported by the chipmaker, cloud provider, or model lab in launch blogs/tech reports. Often reflects optimal batch sizes, internal TCO assumptions, or favorable comparisons. |
| **`[Analytical Sim]`** | Roofline / queueing model output (e.g., `hw_sim.py` in [`RESULTS.md §6`](../RESULTS.md)) — **not** physical hardware measurements. |
| **`[Secondary/Unverified]`** | Reported only by third-party blogs or derivative summaries without direct verification of raw primary data; treated as directional only. |

> **Golden rule of late-2026 inference economics:** Never compare `$/1M tokens` without fixing **four coordinates**: (1) **interactivity target** (`tok/s/user` or TPOT p99), (2) **ISL/OSL** (input/output length split), (3) **cost basis** (hyperscaler amortized TCO vs. actual on-demand rental rate), and (4) **batch size / concurrency**. Changing any one routinely flips a 1.4x advantage or turns a 6x speedup into a slowdown.

---

## 1. Executive Ranking Table

Ranked by **practical `$/1M-token` impact** across real production deployments (compounding efficiency × deployment reach × maturity), rather than single-stream peak speedups.

| Rank | Technique | $/1M-Token Impact | Quality Risk | Maturity | Best Hardware | Key Citation / Repo |
|---:|---|---|---|---|---|---|
| 1 | **PagedAttention + Continuous Batching** | **2×–4×** vs. static/contiguous KV `[Academic-Reported]` (now universal baseline) | None (exact) | Universal default | All datacenter GPUs/TPUs | `vllm-project/vllm`, [arXiv:2309.06180](https://arxiv.org/abs/2309.06180) |
| 2 | **FP8 Weight + Activation Quantization (E4M3)** | **~1.5×–2.0×** vs. BF16; default cost floor where FP4 is unavailable | Very low (<0.1–0.5% typical) | Production default | H100/H200, B200/GB200, MI355X, TPU7x, Trainium3 | NVIDIA Transformer Engine, `vllm-project/llm-compressor` |
| 3 | **Radix / Prefix KV Caching** | **Up to 5×–6.4×** throughput on shared-prefix traffic `[Academic-Reported]`; DeepSeek-V3.2 bills cache hits at **0.10×** (`$0.028` vs. `$0.28`/M) | None (exact) | Production default | All serving clusters (HBM + DRAM) | `sgl-project/sglang`, [arXiv:2312.07104](https://arxiv.org/abs/2312.07104) |
| 4 | **Ultra-Sparse MoE + Hybrid Linear/MLA Architecture** | **3×–10×** lower active compute & KV at frontier scale `[Vendor-Claimed]` (model-level multiplier) | Model-design choice (matches/beats dense) | Production frontier | NVL72 EP, MI355X (288 GB), TPU7x | [Qwen3-Next](https://qwen.ai/blog?id=qwen3-next), [arXiv:2510.26692](https://arxiv.org/abs/2510.26692), [arXiv:2512.02556](https://arxiv.org/abs/2512.02556) |
| 5 | **NVFP4 / MXFP4 Native 4-Bit Serving** | **~1.4×–1.8×** over FP8 (~3.5× memory cut vs. FP16) on Blackwell `[Vendor-Claimed]` / `[Secondary]` | Low–moderate (needs task eval; QAD helps agentic/math) | Production on Blackwell / MI355X (maturing) | B200, B300, GB200/GB300, RTX 5090, MI355X (MXFP4) | [NVIDIA NVFP4 Blog](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/), [arXiv:2509.25149](https://arxiv.org/abs/2509.25149) |
| 6 | **Multi-head Latent Attention (MLA) + FP8 KV Cache** | **~2×** (FP8 KV) × **8×–57×** (MLA) KV memory cut; unlocks huge batch sizes | Very low (watch kernel accumulation bugs) | Production default | H100/H200, B200/GB200, MI355X (TileLang) | `deepseek-ai/FlashMLA`, [`sglang` PR #21511 / InferenceX PR #1440](https://inferencex.semianalysis.com/blog/mi355x-glm5-fp8-sglang-40-cheaper-than-b200) |
| 7 | **Chunked Prefill (Sarathi-Serve)** | **2.6×–5.6×** serving capacity under tail-latency SLOs vs. unchunked vLLM `[Academic-Reported]` | None (exact) | Universal default | Single-node & small multi-GPU clusters | [arXiv:2403.02310](https://arxiv.org/abs/2403.02310), `vllm`, `sglang` |
| 8 | **Prefill/Decode Disaggregation + KV-Aware Routing** | **1.4×–7×** SLO-compliant goodput `[Academic/Vendor]`; **20–40%+** lower cost on heterogeneous pools | None (exact) | Production (multi-node) | NVLink racks (GB200 NVL72), RDMA/IB clusters | `ai-dynamo/dynamo`, `llm-d/llm-d`, `kvcache-ai/Mooncake`, `ai-dynamo/nixl` |
| 9 | **Native / Dynamic Sparse Attention (NSA / DSA)** | Near-constant decode & ~linear prefill at 64K–200K+ (helped drive DeepSeek-V3.2 to **`$0.42`/M output**) | Low (when natively trained/continued-trained) | Production (DeepSeek-V3.2/V4, GLM-5) | B200/GB200, MI355X (TileLang), H200 | [arXiv:2502.11089](https://arxiv.org/abs/2502.11089), [arXiv:2512.02556](https://arxiv.org/abs/2512.02556) |
| 10 | **Native MTP / EAGLE-3 Speculative Decoding** | **1.2×–2.0×** on MoE even at high concurrency; **1.38×** dense @ BS=64; up to **6.5×** @ BS=1 `[Academic/Secondary]` | None (lossless rejection sampling) | Production (opt-in; measure `α` first) | Memory-BW-bound GPUs & MoE serving | [arXiv:2503.01840](https://arxiv.org/abs/2503.01840), `sgl-project/SpecForge` |
| 11 | **Tiered KV Offloading (GPU → DRAM → SSD) + CacheBlend** | **2.2×–3.3×** TTFT & **2.8×–5×** throughput on multi-doc RAG `[Academic-Reported]`; up to **73×** sessions/GPU (sim) | None (exact reuse); low (CacheBlend ~15% recompute) | Production (LMCache / Mooncake / HiCache) | Multi-turn & RAG hosts with high-BW PCIe/RDMA | `LMCache/LMCache`, [arXiv:2405.16444](https://arxiv.org/abs/2405.16444), [arXiv:2609.16215](https://arxiv.org/abs/2609.16215) |
| 12 | **W4A16 INT4 Weight-Only (AWQ / GPTQ / HQQ)** | **~2×–3.5×** lower VRAM & bandwidth decode cost vs. FP16 (where native FP4 lacks) | Low–moderate (math/code degrade first) | Mature production | Ampere/Hopper, RTX 3090/4090, Apple Silicon, CPU | [arXiv:2306.00978](https://arxiv.org/abs/2306.00978), [arXiv:2210.17323](https://arxiv.org/abs/2210.17323), `dropbox/hqq` |
| 13 | **Sleep/Wake, Scale-to-Zero & Idle-GPU Lending** | **Up to ~38%** fleet GPU-time reclaimable on long-tail traffic (idealized trace bound) `[Academic-Reported]` | None | Early production (`vLLM` sleep; research orchestrators) | Shared multi-tenant / serverless GPU fleets | [arXiv:2611.32634](https://arxiv.org/abs/2611.32634), `vllm` sleep mode |
| 14 | **DFlash Block-Diffusion Speculative Decoding** | **Up to >6×** @ BS=1 (**~2.5×** over EAGLE-3) `[Academic-Reported]`; **1.35×** over serial EAGLE in repo sim | None (lossless) | Emerging production (ICML 2026; SGLang/SpecForge) | Single-stream & low–mid concurrency GPUs | [arXiv:2602.06036](https://arxiv.org/abs/2602.06036), `z-lab/dflash` |
| 15 | **N-gram / Prompt-Lookup / SuffixDecoding** | **2×–4×** on copy-heavy RAG/code edits; **~1.0×** (or slight loss) on creative text | None (lossless) | Mature production (zero VRAM) | Single-node coding, doc Q&A, structured RL | Saxena (2023), `vllm`, `sglang`, `llama.cpp` |
| 16 | **Hierarchical MoE Offloading (`GPU → RAM → NVMe`)** | **Enables 700B–2.8T MoE on consumer rigs** (~0 cloud CapEx; `3.66×` policy swing in sim) | None (exact) unless substituting experts | Rapidly maturing OSS (late 2026 wave) | Consumer 12–24 GB GPUs + 64–128 GB RAM + NVMe | `Niko1221/Strata`, `JustVugg/colibri`, `magnitudedev/magnitude`, `FlashML-org/FreeToken` |
| 17 | **3–4 Bit Rotation KV Quant (TurboQuant / PolarQuant / QJL)** | **4.2×–5×+** KV memory cut (vs. FP16) at 3–3.5 bits/ch `[Academic-Reported]` | Low at 3.5-bit; moderate at 2.5-bit | Emerging / early integration | Long-context GPU servers & vector search | [arXiv:2504.19874](https://arxiv.org/abs/2504.19874), [arXiv:2502.02617](https://arxiv.org/abs/2502.02617), [arXiv:2406.03482](https://arxiv.org/abs/2406.03482) |
| 18 | **KIVI 2-Bit Asymmetric KV & Eviction (H2O / StreamingLLM)** | **2.6×** peak mem / **2.35×–3.47×** tput (KIVI); up to **29×** vs. Accelerate (H2O) `[Academic-Reported]` | **High** on reasoning (2-bit) & credential recall (eviction) | Niche / research-heavy | Extreme-context, non-exact streaming/chat | [arXiv:2402.02750](https://arxiv.org/abs/2402.02750), [arXiv:2306.14048](https://arxiv.org/abs/2306.14048), [arXiv:2309.17453](https://arxiv.org/abs/2309.17453) |
| 19 | **MixFP4 Adaptive Block Format (`E2M1`/`E1M2`)** | **+3.7 dB SQNR** on uniform blocks at +1.4% bits (`4.5625` bpe) `[Repo CPU-Verified]` | Lower than NVFP4 | Hardware proposal (not yet taped out) | Next-gen Tensor Cores (+3.1% area, +1.5% power) | [arXiv:2605.31035](https://arxiv.org/abs/2605.31035) |
| 20 | **Medusa-1 / Medusa-2 Multi-Head Drafting** | **2.2×–3.6×** `[Academic-Reported]`, largely superseded by EAGLE-3 / MTP / DFlash | None (Medusa-1); slight (Medusa-2) | Mature, legacy-leaning | Custom fine-tuned models without EAGLE/MTP heads | [arXiv:2401.10774](https://arxiv.org/abs/2401.10774) |

---

## 2. Weight & Activation Quantization

Quantization remains the most broadly applicable lever because it simultaneously reduces **weight memory footprint** (freeing HBM for KV cache and larger batch sizes) and **bytes moved per decode step** (raising memory-bandwidth-bound token rates), while unlocking higher-throughput Tensor Core / matrix-core paths on newer silicon.

### 2.1 FP8 (E4M3) — The Production Default
- **Why it won:** Neural weights and activations cluster near zero with heavy tails. `FP8 E4M3` concentrates quantization levels densely around zero, unlike uniform `INT8`, making per-tensor or block-scaled FP8 nearly lossless across frontier dense and MoE models (`[Academic/Industry Consensus]`).
- **Hardware reach:** Native on Hopper (`H100`/`H200`), Blackwell (`B200`/`B300`/`GB200`/`GB300`), AMD `MI300X`/`MI355X`, Google `TPU7x (Ironwood)`, and AWS `Trainium2`/`Trainium3`.
- **Practical impact:** Cuts memory by 2× vs. BF16 and doubles peak matrix throughput over BF16 on Hopper/Blackwell/Ironwood. On SemiAnalysis InferenceX GLM-5 benchmarks (Section 9), FP8 is the standard cross-vendor baseline (`$0.22–$0.34`/M total tokens at moderate interactivity on single nodes with MTP `[Independent/InferenceX]`).

### 2.2 Microscaled FP4: `NVFP4` vs. `MXFP4` vs. `MixFP4`
"4-bit FP4" is **not** a single format. Late-2026 production bifurcates between two microscaling formats plus a hardware-co-designed successor:

| Format | Payload | Block Size | Block Scale | Global Scale | Effective Bits/Elem | Native Hardware Support (Late 2026) |
|---|---|---|---|---|---:|---|
| **MXFP4** (OCP) | `E2M1` | 32 | `E8M0` (power-of-two, 8b) | None | `4.2500` | Blackwell, AMD CDNA 4 (`MI355X`) |
| **NVFP4** (NVIDIA) | `E2M1` | 16 | `E4M3` (FP8, 8b) | `FP32` / tensor | `4.5000` | Blackwell (`B200`/`B300`/`GB200`/`GB300`/`RTX 5090`/`RTX PRO 6000`), Rubin (2026–2027) |
| **MixFP4** ([arXiv:2605.31035](https://arxiv.org/abs/2605.31035)) | `E2M1` or `E1M2` per block | 16 | `E4M3` (sign bit repurposed as mode flag) | `FP32` / tensor | `4.5625` (uniform test in repo uses `INT4`/mode flag) | **Proposal only** (+3.1% Tensor Core area, +1.5% power `[Academic-Reported]`) |

- **Why NVFP4 beats MXFP4 on outliers:** Halving block size (`32 → 16`) and upgrading scale precision (`E8M0` power-of-2 → `E4M3` mantissa-bearing scale + `FP32` global scalar) prevents a single outlier from coarsely rescaling 31 neighbors. NVIDIA reports ~3.5× memory reduction vs. FP16 (~1.8× vs. FP8) and ≤1% accuracy degradation vs. FP8 on DeepSeek-R1-0528 `[Vendor-Claimed]` ([NVIDIA NVFP4 Blog, Jun 24, 2025](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/)).
- **Pretraining & QAT validation:** [arXiv:2509.25149](https://arxiv.org/abs/2509.25149) (*Pretraining Large Language Models with NVFP4*, Sep 29, 2025; rev. Mar 4, 2026) used Random Hadamard Transforms (RHT), 2D quantization, stochastic rounding, and selective high-precision layers to train a 12B model for 10T tokens in NVFP4 matching an FP8 baseline `[Vendor-Claimed]`.
- **Reconciling cost claims on Blackwell:** A March 2026 cloud estimate placed B200 FP4 at ~12,841 tok/s vs. ~6,972 tok/s FP8 (~1.8× throughput) on a 70B model, yielding `~$0.130/M` vs. `~$0.182/M` on H100 SXM FP8 (`~1.4×` cheaper) `[Secondary/Unverified — Spheron Mar 15, 2026 blog estimate]`. Note that Hopper (`H100`/`H200`) has **no** native FP4 Tensor Cores; running NVFP4 checkpoints on Hopper requires software bridges such as `NVFP4A8` ([arXiv:2612.39491](https://arxiv.org/html/2612.39491), Dec 24, 2026), which keep packed 4.5-bit weights in HBM and expand to FP8 inside registers for `WGMMA` `[Academic-Reported]`.
- **Independent CPU verification (`NVFP4` vs. `MXFP4` vs. `MixFP4`):** From [`RESULTS.md §1`](../RESULTS.md) `[Repo CPU-Verified]`:

| Format | Bits/Elem | Heavy-Tailed Outlier SQNR (dB) | Uniform `[-7, 7]` SQNR (dB) | Heavy-Tailed Rel L2 |
|---|---:|---:|---:|---:|
| **MXFP4** (`E2M1`, block=32, `E8M0`) | 4.2500 | 15.70 | 19.32 | 0.1640 |
| **NVFP4** (`E2M1`, block=16, `E4M3` + `FP32`) | 4.5000 | **21.09** (`+5.39 dB` vs. MXFP4) | 19.90 | 0.0882 |
| **MixFP4** (adaptive `E2M1`/`INT4`, block=16) | 4.5625 | **21.45** | **23.62** (`+3.72 dB` vs. NVFP4) | **0.0846** |

> **Takeaway:** `NVFP4` is a clear accuracy win over `MXFP4` on outlier-heavy activations/weights, while `MixFP4` shows strong promise for future ASICs/GPUs on flatter weight blocks.

### 2.3 PTQ vs. QAT / QAD
- **PTQ (Post-Training Quantization):** Zero training cost, minutes to hours of calibration. Works remarkably well for FP8 and conservative NVFP4 recipes (protecting sensitive outer blocks and MLP up/down projections).
- **QAT / QAD (Quantization-Aware Training / Distillation):** Recovers accuracy on hard reasoning, math, and agentic coding where aggressive 4-bit PTQ slips. NVIDIA reported QAD recovering **4–22%** accuracy over PTQ on Llama Nemotron Super (Math-500, AIME 2024) in Sep 2025 `[Vendor-Claimed]` ([NVIDIA QAT Blog](https://developer.nvidia.com/blog/how-quantization-aware-training-enables-low-precision-accuracy-recovery/)). On conservative NVFP4 quantization of Nemotron 3.5 Lightning 30B-A3B (Aug 17, 2026), median score recovery was already high for both (`99.24%` PTQ vs. `98.97%` QAD), yet QAD outperformed PTQ on agentic/coding benchmarks: **`+3.79` pts on Terminal-Bench v2.1**, `+1.07` on SWE-Bench Multilingual, and `+0.65` on HLE `[Vendor-Claimed]` ([NVIDIA Blog](https://developer.nvidia.com/blog/developing-nemotron-3-5-lightning-nvfp4-with-qad-using-nvidia-model-optimizer/)).
- **Rule of thumb:** Always evaluate quantized checkpoints on **hard coding/math/long-context tasks**, not aggregate MMLU — quantization damage concentrates in the tail.

### 2.4 INT4 Weight-Only (`GPTQ`, `AWQ`, `HQQ`) & Tooling
Where hardware lacks native FP4 Tensor Cores (Ampere, Hopper, consumer RTX 3090/4090, Apple Silicon, CPUs), `W4A16` (4-bit weights, 16-bit activations) remains the dominant memory-saving path:
- **GPTQ** ([arXiv:2210.17323](https://arxiv.org/abs/2210.17323), ICLR 2023): Approximate second-order (Hessian) column-wise error compensation. Quantizes 175B models in ~4 GPU-hours with reported `3.25×` (A100) to `4.5×` (A6000) speedups over FP16 `[Academic-Reported]`. `vllm-project/llm-compressor` (v0.14.0, Sep 2026) added ~15× faster Triton GPTQ alongside NVFP4 and REAP MoE pruning (`docs/TOP_30_INFERENCE_REPOS_2026.md`).
- **AWQ** ([arXiv:2306.00978](https://arxiv.org/abs/2306.00978), MLSys 2024 Best Paper; rev. Apr 25, 2026): Protects ~1% salient weight channels by per-channel scaling derived from activation magnitudes, avoiding overfitting to calibration data. Paired with `TinyChat`, reported `>3×` speedup over HF FP16 `[Academic-Reported]`.
- **HQQ** ([`dropbox/hqq`](https://github.com/dropbox/hqq), Badri 2023; Dropbox blog Oct 2025): **Calibration-free** half-quadratic weight-outlier optimization (8/4/3/2/1-bit). Quantizes Llama-2-70B to 2-bit in `<5 minutes` `[Vendor/Author-Claimed]`, useful for rapid on-the-fly quantization or when representative calibration sets are unavailable.
- **Note on sub-4-bit weights:** 2-bit/3-bit weight-only (e.g., GGUF `IQ2`/`Q2_K`, EXL3) makes extreme consumer fits possible (`turbo-fieldfare` Gemma 4 26B-A4B in ~2 GB RAM), but carries substantial quality risk for general server-side production unless validated with QAT.

---

## 3. KV-Cache Compression & Memory Efficiency

For a standard decoder-only Transformer with $L$ layers, $H_{kv}$ KV heads, head dimension $D$, sequence length $S$, and $b$ bytes per element, per-request KV footprint scales linearly as $2 \cdot L \cdot H_{kv} \cdot D \cdot S \cdot b$. At 32K–1M tokens, KV cache — not weights — caps batch size and starves HBM bandwidth (e.g., Qwen3-8B BF16 needs 144 KB/token, limiting an 80 GB H100 to ~14 concurrent 32K requests vs. the ~300 batch size needed to hit compute saturation, per [arXiv:2612.16243](https://arxiv.org/html/2612.16243v1) Dec 11, 2026).

### 3.1 Paged Allocation & Radix Prefix Sharing (Exact, Zero Quality Loss)
- **PagedAttention (`vLLM`)** ([arXiv:2309.06180](https://arxiv.org/abs/2309.06180), SOSP 2023): Replaces contiguous max-length reservations with fixed-size OS-style virtual-memory blocks (typically 16 tokens), eliminating fragmentation and unlocking `2×–4×` throughput at equal latency `[Academic-Reported]`.
- **RadixAttention (`SGLang`)** ([arXiv:2312.07104](https://arxiv.org/abs/2312.07104)): Stores reusable KV blocks in an LRU radix tree keyed by token IDs for automatic longest-prefix matching across system prompts, tool definitions, few-shot examples, and multi-turn histories — up to `6.4×` throughput on sharing-heavy workloads `[Academic-Reported]`. `vLLM` Automatic Prefix Caching (APC) and `TensorRT-LLM` provide equivalent hash-keyed block reuse.

### 3.2 Multi-head Latent Attention (MLA)
Introduced by DeepSeek-V2 and carried into DeepSeek-V3/R1/V3.2, Kimi K2/Linear, and GLM-5, MLA projects keys and values into a single low-rank latent vector (`kv_lora_rank`) plus a decoupled RoPE key slice (`qk_rope`). During decode, **weight absorption** folds the up-projection matrices into `Q` and `O` so the KV cache stays compressed in HBM.
- **Production footprint:** In GLM-5 (744B MoE, 200K context), MLA shrinks KV cache to 576 floats/token (`~57×` smaller than naive MHA equivalents cited in `colibri` writeups `[Secondary]`).
- **Repo CPU verification ([`RESULTS.md §5`](../RESULTS.md)):** With `kv_lora_rank=32`, `qk_rope=8`, 8 heads, 32 layers, `seq=4096`, `fp16`: MHA `83.9 MB` → MLA **`10.5 MB` (`8.0×` compression, `87.5%` saved)**; absorbed vs. decompressed max abs diff **`1.64e-07`** `[Repo CPU-Verified]`.
- **Kernel ecosystem:** `deepseek-ai/FlashMLA` (13.4k ★ as of Dec 2026) and `TileLang` kernels power Hopper/Blackwell/MI355X MLA decode.

### 3.3 FP8 KV Cache vs. 2–4 Bit Quantization (`KIVI`, `QJL`, `PolarQuant`, `TurboQuant`)
- **FP8 (E4M3) KV Cache (Production Default):** Cuts KV memory in half vs. BF16/FP16 with typically negligible quality loss (`<0.1%` perplexity impact in published evaluations).
  - *Kernel caveat:* Fused quantization matters! AMD's `sgl-project/sglang` PR `#21511` (merged Apr 3, 2026) fused QK RoPE concat + MLA cache write + FP8 quant in TileLang, lifting MI355X throughput `>5%` (`>10%` on MI300) with zero GSM8K drop (`0.945 → 0.946` DeepSeek-V3.2; `0.946 → 0.950` GLM-5) `[Independent/InferenceX]`. Conversely, a secondary assessment notes a historical Hopper FA3 FP8 bug collapsing 128K needle-in-a-haystack (`91% → 13%`) before two-level accumulation fixes `[Secondary/Unverified]` — always run a long-context NIAH sanity check after enabling FP8 KV on a new kernel version.
- **KIVI (2-bit asymmetric)** ([arXiv:2402.02750](https://arxiv.org/abs/2402.02750), ICML 2024): Tuning-free discovery that **keys must be quantized per-channel** (outliers live in fixed channels) and **values per-token**. Reports `2.6×` less peak memory (including weights), up to `4×` larger batch size, and `2.35×–3.47×` throughput `[Academic-Reported]`. *Caveat:* Independent evaluations `[Secondary]` flag severe 2-bit degradation on math/reasoning (e.g., MATH-Algebra collapsing sharply), whereas 4-bit closely tracks FP16.
- **QJL (1-bit residual sketching)** ([arXiv:2406.03482](https://arxiv.org/abs/2406.03482), Jun 2024; rev. Jul 2024): Applies a Johnson-Lindenstrauss (JL) random transform + sign-bit quantization to eliminate per-block scale/zero-point metadata overhead (`1–2 bpe` in naive schemes). Reports `>5×` KV memory reduction at 3 bits with faster CUDA kernel runtime `[Academic-Reported]`.
- **PolarQuant** ([arXiv:2502.02617](https://arxiv.org/abs/2502.02617), Feb 4, 2025): Random preconditioning followed by recursive polar-coordinate transform (`L=4` levels). Angles follow tightly bounded, analytically known distributions, removing explicit normalization constants and delivering `>4.2×` KV compression `[Academic-Reported]`.
- **TurboQuant (Google Research, ICLR 2026)** ([arXiv:2504.19874](https://arxiv.org/abs/2504.19874), Apr 28, 2025; Google blog Mar 24, 2026): Combines random rotation (inducing near-independent Beta-distributed coordinates) with an optimal scalar MSE quantizer **plus** a 1-bit QJL transform on the residual to yield an unbiased inner-product estimator. Proven within a `~2.7×` factor of information-theoretic distortion lower bounds; **data-oblivious** (no calibration/retraining). Paper reports **quality neutrality at `3.5 bits/channel`** and marginal degradation at `2.5 bits/channel` `[Academic-Reported]`. By late 2026, ecosystem adoption is emerging across vLLM/llama.cpp/SGLang presets `[Secondary]`, though native FlashAttention kernel fusion remains less mature than FP8 KV.

### 3.4 Token Eviction (`StreamingLLM`, `H2O`, `SnapKV`) & Compiler Abstractions (`KVCC`)
- **StreamingLLM** ([arXiv:2309.17453](https://arxiv.org/abs/2309.17453), ICLR 2024): Keeps initial "attention sink" tokens + sliding window, enabling stable streaming over `4M+` tokens and `22.2×` speedup over sliding-window recomputation `[Academic-Reported]`.
- **H2O (Heavy-Hitter Oracle)** ([arXiv:2306.14048](https://arxiv.org/abs/2306.14048), Jun 2023): Retains recent tokens + highest cumulative attention-mass "heavy hitters". With a 20% budget, reported up to `29×` throughput over HF Accelerate / DeepSpeed ZeRO-Inference and `3×` over FlexGen `[Academic-Reported]`.
- **Repo CPU verification ([`RESULTS.md §5`](../RESULTS.md)):** (`seq=128`, `budget=32`, `needle=24`) `[Repo CPU-Verified]`:

| Eviction Policy | Needle Retained | Output Cosine Sim | Needle Cosine Sim | L2 Error |
|---|---|---:|---:|---:|
| **`sink_h2o`** (Sink + Heavy-Hitter) | **Yes** | **0.9996** | **1.0000** | **0.0891** |
| `fifo` | No | 0.1759 | 0.1732 | 0.8951 |
| `sink_recent` | No | 0.0746 | 0.0719 | 0.9225 |

- **Critical agentic caveat:** Secondary evaluations (e.g., Jul 2026 agentic KV audit `[Secondary]`) warn that attention-score eviction policies (`H2O`, `SnapKV`, `StreamingLLM`, etc.) systematically discard **dormant tokens** — API keys, credentials, variable definitions, or rare config lines — that receive near-zero attention until suddenly queried, collapsing exact retrieval. **Avoid lossy KV eviction for coding agents or compliance/RAG workloads.**
- **KVCC (Dec 2026)** ([arXiv:2612.16243](https://arxiv.org/html/2612.16243v1), Dec 11, 2026): Solves the "research-to-engine integration wall" by compiling 14 KV optimizations (eviction, quantization, non-prefix reuse, sparse attention) from a Python DSL into unmodified `vLLM`/`SGLang` engines with `22–631×` fewer LOC `[Academic-Reported]`.

---

## 4. Architectural Efficiency

In 2025–2026, the single largest multiplier on `$/1M tokens` moved **upstream into model architecture**: ultra-sparse MoE cuts active FLOPs/weight-bytes per token, hybrid linear/SSM layers collapse KV-cache growth by 4×–12×, and native sparse attention eliminates the quadratic long-context wall.

### 4.1 Ultra-Sparse Mixture-of-Experts (MoE)
- **Active-to-total parameter ratio** collapsed to ~3.5–5.5% in 2025–2026 open frontier models:
  - **Qwen3-Next-80B-A3B** (Sep 10, 2025, [`qwen.ai`](https://qwen.ai/blog?id=qwen3-next)): `80B` total / `~3B` active, **512 routed experts (top-10 + 1 shared)**, native 262K context (1M via YaRN).
  - **GLM-5** (Feb 11, 2026, per [InferenceX May 25, 2026](https://inferencex.semianalysis.com/blog/mi355x-glm5-fp8-sglang-40-cheaper-than-b200)): `744B` total / `~40B` active, **256 experts (top-8 + shared)**, `glm_moe_dsa` (MLA + DSA).
  - **Kimi Linear** (Oct 30, 2025, [arXiv:2510.26692](https://arxiv.org/abs/2510.26692)): `48B` total / `3B` active.
- **Systems trade-off:** Ultra-sparse MoE slashes compute and decode bandwidth **at the cost of total HBM capacity and all-to-all dispatch latency**. That trade-off directly drives two late-2026 hardware trends: (a) **wide expert parallelism (`EP32`/`EP72`)** inside `GB200 NVL72`'s 130 TB/s NVLink domain, and (b) **high-HBM single chips** like `MI355X` (288 GB) that fit larger MoEs with lower tensor parallelism (`TP=4` vs. `TP=8`).

### 4.2 Hybrid Linear / SSM Attention
Pure SSM/linear-attention models struggle on exact needle retrieval, so production labs converged on **interleaving ~3–12 linear/recurrent layers per 1 full-attention layer**:

| Model / Architecture | Linear Layer Type | Mix Ratio | Reported Efficiency Gain | Source / Status |
|---|---|---|---|---|
| **Mamba-2** (foundation) | Structured State Space Duality (SSD) | Pure block | Core layer `2×–8×` faster than Mamba-1 | [arXiv:2405.21060](https://arxiv.org/abs/2405.21060) `[Academic-Reported]` |
| **Nemotron-H** (8B, 56B/47B) | Mamba-2 | ~8% self-attention | Up to **`3×` faster inference** vs. dense peers; MiniPuzzle 56B→47B adds +20% | [arXiv:2504.03624](https://arxiv.org/abs/2504.03624) `[Vendor-Claimed]` |
| **Nemotron Nano 2** (9B/12B) | Mamba-2 (28 Mamba-2 + 6 Attn + 28 FFN) | ~10% attention | **`3×–6×` higher throughput** than Qwen3-8B on `1k/8k` & `8k/16k` reasoning | [arXiv:2508.14444](https://arxiv.org/abs/2508.14444) `[Vendor-Claimed]` |
| **Qwen3-Next-80B-A3B** | **Gated DeltaNet** ([arXiv:2412.06464](https://arxiv.org/abs/2412.06464)) | 36 GDN : 12 Gated Attn (3:1) | `<10%` (`9.3%`) train compute vs. Qwen3-32B; `~7×` prefill / `~4×` decode @ 4K; **`>10×` @ 32K+** | [Qwen Blog Sep 2025](https://qwen.ai/blog?id=qwen3-next) `[Vendor-Claimed]` |
| **Kimi Linear** (48B-A3B) | **Kimi Delta Attention (KDA)** | 3:1 KDA : MLA | Outperforms full MLA; **`-75%` KV cache**, up to **`6×` decode tput @ 1M** | [arXiv:2510.26692](https://arxiv.org/abs/2510.26692) `[Vendor-Claimed]` |
| **Nemotron 3 Super** (2026) | Hybrid Mamba + MoE | — | Combines hybrid constant-state + sparse MoE | [arXiv:2604.12374](https://arxiv.org/abs/2604.12374) (Apr 2026) |

- **Why Gated DeltaNet & KDA matter:** Combining Mamba-2's exponential decay gate (bulk forgetting) with the delta rule (targeted key-value overwrite) — and refining per-head scalar gates (`Gated DeltaNet`) to per-channel gates (`KDA`) — delivers exact-retrieval hybrids with constant recurrent state in 75% of layers.
- **Hidden systems cost:** Hybrid models complicate **prefix caching** (recurrent state is non-additive/harder to fork than paged KV blocks) and **pipeline parallelism** (see `Tessera`, OSDI 2026, noting heterogeneity breaks uniform A2A overlap assumptions). Furthermore, recurrent-state precision matters: late-2026 analysis (`arXiv:2611.40077`, Nov 29, 2026) cites work finding BF16 recurrent state causes hybrid reasoning models (e.g., Qwen3.5-9B) to reason longer than FP32 state.

### 4.3 Native & Dynamic Sparse Attention (`NSA`, `DSA`)
At 64K+ context, attention dominates decode latency (`~70–80%` estimate cited in NSA summaries). Post-hoc masking of dense-trained models fails on recall; late-2025/2026 frontier models **train sparsity end-to-end**:
- **NSA (Native Sparse Attention)** ([arXiv:2502.11089](https://arxiv.org/abs/2502.11089), Feb 2025; ACL 2025 Best Paper): Three learned-gated branches — coarse-grained token compression, fine-grained selected token blocks, and local sliding window — with hardware-aligned kernels yielding substantial 64K prefill/decode/backward speedups over FlashAttention `[Academic-Reported]`.
- **DSA (DeepSeek Sparse Attention)** ([arXiv:2512.02556](https://arxiv.org/abs/2512.02556), Dec 2, 2025; debuted in `V3.2-Exp` Sep 29, 2025): Adds a lightweight "lightning indexer" token-selection step **on top of MLA**. Adopted by DeepSeek-V3.2, DeepSeek-V4, and GLM-5/5.1/5.2/5.3.
  - **Commercial cost floor signal:** DeepSeek-V3.2 API launched at **`$0.28`/M input miss, `$0.028`/M input cache hit, and `$0.42`/M output** (`openrouter.ai`, `deepinfra.com`, verified Dec 2026).
  - **Emerging bottleneck:** At extreme context lengths, the *selector itself* can dominate decode time — motivating late-2026 overlapping multi-layer indexers ([arXiv:2611.03768](https://arxiv.org/html/2611.03768), Nov 2, 2026).

---

## 5. Speculative & Parallel Decoding

Speculative decoding exploits the decode roofline gap: reading model weights from HBM takes nearly the same wall time for 1 token as for $K+1$ verification tokens at low arithmetic intensity. Rejection sampling makes verification **mathematically lossless** (identical distribution to the target model).

### 5.1 Method Taxonomy

| Method | Drafter Mechanism | Reported BS=1 Speedup | Key Strength / Limitation | Source |
|---|---|---|---|---|
| **MTP (Multi-Token Prediction)** | Co-trained auxiliary heads inside target checkpoint | ~1.5×–3×+ (model-dependent) | Zero separate checkpoint; built into DeepSeek-V3/V3.2, Qwen3-Next, GLM-5 (`mtp` / `NEXTN` flags). | [arXiv:2512.02556](https://arxiv.org/abs/2512.02556), [InferenceX](https://inferencex.semianalysis.com/blog/mi355x-glm5-fp8-sglang-40-cheaper-than-b200) |
| **EAGLE-3** | Single-layer AR head predicting tokens directly from fused multi-layer hidden states (train-time test) | Up to **6.5×** (1.4× over EAGLE-2); **1.38× @ BS=64** (SGLang) | Current production champion; still drafts *autoregressively* (serial). | [arXiv:2503.01840](https://arxiv.org/abs/2503.01840) `[Academic-Reported]` |
| **DFlash** (ICML 2026) | Lightweight **block-diffusion** model drafting an entire block in **one parallel forward pass**, conditioned on target context KV | **>6×** lossless; up to **2.5× faster than EAGLE-3** | Eliminates serial draft loop; trained via `sgl-project/SpecForge` (DFlash2 online alignment added Aug 2026). | [arXiv:2602.06036](https://arxiv.org/abs/2602.06036), `z-lab/dflash` `[Academic-Reported]` |
| **Medusa-1 / -2** | Parallel MLP heads on frozen (`-1`) or jointly trained (`-2`) backbone + tree verify | `>2.2×` (`-1`), `2.3×–3.6×` (`-2`) | Easy to bolt on without target features, lower acceptance than EAGLE-3/DFlash. | [arXiv:2401.10774](https://arxiv.org/abs/2401.10774) `[Academic-Reported]` |
| **N-gram / Prompt Lookup / SuffixDecoding** | Model-free string/suffix-tree matching against prompt & prior outputs | `2×–4×` on copy-heavy code/RAG; ~1× on novel text | **Zero VRAM, zero training**; degrades on creative text and high-temperature sampling. | Saxena (2023); SuffixDecoding (2026) |

### 5.2 Repo CPU Verification: DFlash vs. Serial EAGLE ([`RESULTS.md §2`](../RESULTS.md))
`B=8`, `draft_cost=0.04` `[Repo CPU-Verified]`:

| Method | Expected Accept Length τ | Cycle Cost | Speedup vs. AR |
|---|---:|---:|---:|
| **DFlash** (parallel block, α=0.78) | **4.06** | **1.04** | **3.90×** |
| Serial EAGLE-style (4 steps, α=0.80) | 3.36 | 1.16 | 2.90× |

*Measured DFlash/EAGLE speedup ratio: **1.35×**; lossless rejection-sampling Monte Carlo total-variation distance over 20k skewed trials: **`0.00525`**.* (Note why the paper's `2.5×` claim is higher than `1.35×`: real GPU runs suffer larger kernel-launch overhead per serial EAGLE step than the simplified `draft_cost=0.04` model.)

### 5.3 Batch-Size Crossover Economics (Dense vs. MoE)
- **The batch-size trap on dense models:** *Speculative Decoding: Performance or Illusion?* ([arXiv:2601.11580](https://arxiv.org/abs/2601.11580), MLSys 2026 Oral) systematically swept batch sizes and showed that raising batch size pushes dense targets toward compute saturation, shrinking the free verification slack — e.g., EAGLE-3's `6.5×` BS=1 headline falls to **`1.38×` at BS=64** on SGLang. Separately, *When Does Better Acceptance Pay?* ([arXiv:2610.24993](https://arxiv.org/abs/2610.24993), Oct 25, 2026) retrained six drafter recipes under identical data/serving conditions and found that large published acceptance-length gaps **shrink substantially** once training/evaluation parity is enforced `[Academic-Reported]`.
- **The MoE high-concurrency exception:** Unlike dense models, sparse MoE layers activate few parameters per token and remain **memory-bandwidth-bound on expert weights to much higher concurrency** (different requests hit different experts, reducing weight reuse across a batch!). Secondary production reports (`[Secondary/Vendor-Reported]`, Neuroscale Dec 1, 2026 summary) show:
  - Red Hat on **`gpt-oss-120B` (H200)** held gains up to 200 concurrent requests; at concurrency 100, output jumped `2,621 → 3,250 tok/s`, cutting output cost **`$4.41 → $3.56/M` (`-19.4%`)**.
  - AMD on **MI355X (Jul 2026, vLLM)** reported EAGLE-3 lifting `Kimi-K2.5` `1.69×–2.00×` and `MiniMax-M2.5` `1.38×–1.79×`.
  - **SemiAnalysis InferenceX (`GLM-5 FP8`, May 2026 `[Independent/InferenceX]`):** Adding **MTP** on B200 TP=8 at concurrency 32 raised throughput `933.7 → 1,296.8 tok/s/GPU` and **cut `$/M tokens` from `$0.58` to `$0.42` (`-27.6%`)**, and at concurrency 64 from `$0.42 → $0.34` (`-19.0%`). Even at concurrency 128–256, MTP still beat non-MTP (`$0.28` vs. `$0.31–$0.32`).

> **Rule of thumb:** Measure acceptance rate `α` **on your own traffic at your target concurrency** before turning speculation on. On dense models at BS ≥ 64, it often breaks even or loses; on sparse MoE models, native MTP/EAGLE-3 pays off all the way past concurrency 100.

---

## 6. Disaggregated Serving & KV Sharing

Prefill is **compute-bound** (large GEMMs, wants modest TP to meet TTFT); decode is **memory-bandwidth-bound** (wants high HBM bandwidth/capacity, wide EP, and large batches to meet TPOT). Colocating both causes long prefills to stall active decode streams, inflating tail TPOT and forcing GPU overprovisioning.

### 6.1 Prefill/Decode (P/D) Disaggregation Ecosystem (Late 2026)

| System | Role & Transport | Notable Milestone / Scale (2026) | Reported Gains |
|---|---|---|---|
| **DistServe** ([arXiv:2401.09670](https://arxiv.org/abs/2401.09670)) | Foundational P/D separation, phase-tuned parallelism (OSDI 2024) | Reference design | Up to **`7.4×`** requests or `12.6×` tighter SLOs (`>90%` goodput) `[Academic-Reported]` |
| **Splitwise** ([arXiv:2311.18677](https://arxiv.org/abs/2311.18677)) | Heterogeneous P/D pools + layer pipelining (ISCA 2024) | Reference design | `1.4×` throughput at **`20%` lower cost** (or `2.35×` at same cost/power) `[Academic-Reported]` |
| **Mooncake** ([arXiv:2407.00079](https://arxiv.org/abs/2407.00079), FAST 2025; rev. Oct 2026) | KV-centric disaggregated cluster (`CPU`/`DRAM`/`SSD`/`RDMA`), powers Kimi | Late 2026: **PyTorch 2.16** `torch.distributed._transport` (Dec 18), vLLM Mooncake EP (Nov 28), TorchTitan RL (Nov 25) | Up to **`525%`** sim throughput under SLOs; **`+75%`** real Kimi requests `[Production/Vendor-Claimed]` |
| **NVIDIA Dynamo 1.0 → 1.6** (`ai-dynamo/dynamo`) | Rust/Python orchestrator above vLLM/SGLang/TRT-LLM + **NIXL** + SLO Planner + E/P/D multimodal split | **v1.0 GA Mar 16, 2026**; v1.6.0 GA Oct 22, 2026; 8.7k ★ | Up to **`7×`** requests served on GB200 NVL72 (DeepSeek R1-0528 FP4, 1k/1k, ~50 tok/s/user) `[Vendor-Claimed citing InferenceX]` |
| **llm-d 1.0** (`llm-d/llm-d`) | Kubernetes-native (Gateway API Inference Extension) over vLLM/SGLang + NIXL | CNCF Sandbox Mar 2026; **v1.0 GA Oct 20, 2026** (500+ contributors) | Production K8s multi-node P/D & KV-aware endpoint picking |
| **NIXL** (`ai-dynamo/nixl`) | Async P2P KV transfer over NVLink, IB/RoCE RDMA, TCP, NVMe-oF, S3 | Adopted by vLLM, SGLang, TRT-LLM, Dynamo, llm-d | Standard KV wire-speed transport layer |
| **Cloudflare Infire** ([blog, Dec 11, 2026](https://blog.cloudflare.com/open-sourcing-infire)) | Apache-2.0 **Rust** research reference engine + custom CUDA + Mooncake RDMA | Open-sourced Dec 11, 2026 | Up to `~44%` faster prefill & `~14%` faster decode vs. SGLang 0.5 on Kimi K2 `[Vendor-Claimed]` |

- **When *not* to disaggregate:** Small models, short prompts, low concurrency, or clusters lacking NVLink / RDMA (InfiniBand / RoCE). If KV transfer latency exceeds saved interference, disaggregation loses to colocated chunked prefill.

### 6.2 Repo CPU Verification: Disaggregated `2P+2D` + KV-Aware Routing ([`RESULTS.md §4`](../RESULTS.md))
64 multi-turn agent requests, 8 sessions, 16 rps, 1536 base + 192 growth/turn, 64 output tokens `[Repo CPU-Verified]`:

| Mode | Prefix Hit Rate | TTFT p50 (ms) | TTFT p99 (ms) | TPOT p99 (ms) | Throughput (tok/s) | Mean KV Xfer (ms) |
|---|---:|---:|---:|---:|---:|---:|
| **Disagg KV-Aware (`2P+2D`)** | **84.4%** | **10.45** (`5.46×` faster) | **59.06** (`3.60×` faster) | **21.19** (`-33%`) | **765.9** | 4.14 |
| Colocated Round-Robin (`4`) | 47.6% | 57.03 | 212.67 | 31.60 | 764.2 | 0.00 |

### 6.3 Non-Prefix Reuse (`CacheBlend`) & Tiered KV Placement Policies
Standard prefix caching misses whenever retrieved documents appear in **different orders** or after a variable query.
- **CacheBlend (`LMCache`)** ([arXiv:2405.16444](https://arxiv.org/abs/2405.16444), **ACM EuroSys 2025 Best Paper**): Concatenates precomputed non-prefix chunk KV caches (from DRAM/SSD), updates positional encodings, and selectively recomputes cross-attention for the small subset (~15%) of tokens whose KV values drift most — pipelining recompute with KV fetch. Delivers **`2.2×–3.3×` lower TTFT** and **`2.8×–5×` higher throughput** vs. full recompute with negligible quality drop `[Academic-Reported]`.
- **Where should the KV cache live?** A calibrated tiered simulator study ([arXiv:2609.16215](https://arxiv.org/html/2609.16215v1), Sep 14, 2026) highlights two sobering systems facts `[Academic-Reported / Sim]`:
  1. **Capacity win vs. bandwidth limit:** Extending KV to DRAM/SSD multiplies sessions/GPU up to **`73.02×`** (cutting cost/session `62.04×` in sim), *but* PCIe Gen5 x16 (`~64 GB/s`) is `~50×` slower than H100 HBM (`~3.35 TB/s`) and `~125×` slower than B200 HBM (`8 TB/s`). Tiering pays only when **reuse distance amortizes the fetch** — never for per-step HBM misses during decode.
  2. **Policy beats heuristics:** **Recency (LRU)** wins for concurrent chat; **reuse-frequency** wins for repeated document QA; and speculative KV **prefetching hurt on contended PCIe links**.

---

## 7. Scheduling & Goodput

Raw `tok/s` without latency bounds is a vanity metric. Production cost efficiency is measured in **goodput**: requests/sec/dollar meeting *both* TTFT and TPOT SLOs.

- **Continuous batching (iteration-level scheduling):** Admits and retires requests at every decode step rather than waiting for the longest sequence in a static batch. Universal baseline in `vLLM`, `SGLang`, `TRT-LLM`.
- **Chunked Prefill (`Sarathi-Serve`)** ([arXiv:2403.02310](https://arxiv.org/abs/2403.02310), OSDI 2024): Slices long prompts into uniform chunks and piggybacks active decode tokens up to a **token budget** per step (eliminating long-prefill decode stalls without cross-GPU network transfer). Reported **`2.6×`** serving capacity (Mistral-7B, 1× A100), up to **`3.7×`** (Yi-34B, 2× A100) vs. unchunked vLLM, and up to **`5.6×`** with pipeline parallelism (Falcon-180B) `[Academic-Reported]`.
  - *Tuning note:* The roofline saturation knee shifts with compute-to-bandwidth ratio — roughly `2,048` tokens on A100 vs. `8,192` tokens on H100 ([arXiv:2511.04791](https://arxiv.org/html/2511.04791v2), May 2026). For moderate-length single-node workloads, chunked prefill captures most of disaggregation's benefit with far less operational complexity.
- **SLO-aware admission & early rejection:** Under overload, admitting every request destroys goodput (everyone misses SLOs). Production systems like `Mooncake` use **prediction-based early rejection** (shedding requests whose projected TTFT/TPOT exceeds SLA before wasting prefill FLOPs). Autoscalers (e.g., Dynamo Planner) track **queue depth + KV pressure + P/D imbalance** rather than raw GPU utilization, and must explicitly model container/weight-load startup time ([arXiv:2606.07362](https://arxiv.org/html/2606.07362v3), Jun 2026).
- **Sleep/Wake, Scale-to-Zero & Multi-Tier GPU Lending:** Real enterprise fleets exhibit massive idle troughs between traffic bursts. **ModelLess** ([arXiv:2611.32634](https://arxiv.org/html/2611.32634v1), Nov 24, 2026) leverages `vLLM`/engine-style **sleep/wake** (keeping weights and compiled CUDA graphs parked in host RAM so recovery takes *seconds*, not minutes) to lend idle GPUs from online endpoints to batch/flex jobs. Replaying a week of traces from **1,100 H20 GPUs** showed **`~38%` of GPU-time (417 equivalent GPUs)** is lendable — an idealized upper bound that collapses to **`<8%`** if cold-start recovery takes `240 s` `[Academic-Reported / Trace Replay]`. Pausing/resuming borrower requests yielded `+22%` more borrower tokens than abort-and-requeue on a single node.
- **Low-overhead C++/Rust control planes:** Late-2026 engines (`ai-dynamo/dynamo`, `lightseekorg/tokenspeed`, `cloudflareresearch/infire`, `jesdga95/basalt`) strip Python scheduling jitter out of the hot path for bursty agentic tool-calling loops.

---

## 8. MoE Offloading & Heterogeneous Tiers (`GPU → RAM → NVMe`)

Ultra-sparse MoEs (700B–2.8T total, 3B–40B active) created an explosion of post-mid-2026 single-machine inference engines (`docs/TOP_30_INFERENCE_REPOS_2026.md`, GitHub API verified Dec 21–22, 2026):

- **`Niko1221/Strata`** (`67,424 ★`, created Sep 2026): Cross-platform (NVIDIA/AMD/Intel/Apple) local engine running 763B DeepSeek-V4.1-Flash on consumer 12 GB GPUs + RAM.
- **`JustVugg/colibri`** (`57,371 ★`, created Jul 2026): Pure-C 3-tier engine (GPU hot / RAM warm / NVMe cold) running 744B GLM-5.2 on consumer rigs (~10–25 GB RAM).
- **`magnitudedev/magnitude`** (`23,923 ★`, created Jun 2026): Auto-stripes models across GPU/RAM/SSD on Macs and PCs.
- **`FlashML-org/FreeToken`** (`18,128 ★`, created Jul 2026): Datacenter-style scheduling/offloading brought to single-machine desktops.
- **`FareedKhan-dev/kimi-k3-in-c`** (`13,435 ★`, created Aug 2026): Zero-dependency C99 engine running 2.78T Kimi K3 on CPU in 8.24 GB RAM (proof of extreme mmap/streaming feasibility — single-digit/sub-1 tok/s, not interactive production).
- **`drumih/turbo-fieldfare`** (`7,511 ★`, created Jul 2026): Runs Gemma 4 26B-A4B in ~2 GB RAM on M-series MacBooks (Swift/Metal).

### 8.1 Why Cache Policy Dominates Offloaded Speed
From [`RESULTS.md §3`](../RESULTS.md) `[Repo CPU-Verified]` (`384` experts, top-6, `48 MB`/expert, `32` GPU slots, `128` RAM slots, `400` tokens):

| Workload / Policy | GPU Hit Rate | Fast-Tier (GPU+RAM) | NVMe Miss Rate | Mean Step Latency (ms) | Effective tok/s |
|---|---:|---:|---:|---:|---:|
| Zipf (α=1.25) · **LFU** | **70.1%** | **86.8%** | **13.2%** | **7.16** | **139.72** |
| Zipf (α=1.25) · Frequency Prefetch | 68.6% | 86.0% | 14.0% | 7.89 | 126.68 |
| Zipf (α=1.25) · LRU | 61.0% | 85.8% | 14.2% | 7.95 | 125.83 |
| Uniform Random · LRU | 8.8% | 40.0% | 60.0% | 26.22 | 38.13 |

**`3.66×` throughput swing** purely from Zipfian locality + LFU caching over uniform random LRU.

### 8.2 Router-Lookahead Prefetch: Theory vs. Disk-Bound Reality
- **Research advances (2025–2026):** `PreScope` ([arXiv:2509.23638](https://arxiv.org/abs/2509.23638), Sep 2025) pairs lightweight layer-aware predictors with cross-layer scheduling; `ReMoE` ([arXiv:2605.27081](https://arxiv.org/abs/2605.27081), ICML 2026) fine-tunes MoE router gates post-training for expert reuse (+8.4% vLLM GPU-CPU offload throughput; `1.77×–1.99×` Jetson Orin NX decode speedup `[Academic-Reported]`); `VisMMOE` ([arXiv:2605.05899](https://arxiv.org/abs/2605.05899), May 2026) shows pruning redundant visual tokens concentrates scattered VL-MoE routing (`1.61×–2.68×` `[Academic-Reported]`); `LUMI` ([arXiv:2612.29160](https://arxiv.org/abs/2612.29160), Dec 18, 2026) prefills in GPU-pool-sized waves to avoid re-reading layers per chunk.
- **Crucial negative result (real-world hardware):** On a disk-bound Strix Halo box running GLM-5.2, **`PILOT=1` router-lookahead prefetch was `-12%` net-negative** (`1,214` prefetches used vs. **`12,636` discarded** — over-fetching saturated NVMe bandwidth) ([Mayflower Blog, Nov 17, 2026](https://blog.mayflower.de/31667-strix-halo-glm-5-2-expert-streaming.html)). Similarly, `colibri` issue `#200` (Jul 14, 2026) lifted lookahead recall `73.6% → 76.7%` (+3.1%) by computing the RAM-resident shared expert first, **yet saw zero `tok/s` gain** on a 24 GB disk-saturated host. **Lesson:** Speculative prefetching only pays when spare I/O bandwidth exists *and* precision is high; otherwise it evicts useful warm experts and worsens tail latency.

---

## 9. Hardware Cost Curves (Late 2026)

### 9.1 Verified Accelerator Specs & Pricing Snapshot

| Accelerator | Memory & Bandwidth | Peak Compute (Dense / Sparse) | Scale-Up Domain | Pricing / TCO Basis (Dec 2026) | Evidence / Notes |
|---|---|---|---|---|---|
| **NVIDIA HGX B200** (SXM6) | 180 GB HBM3e · `7.7 TB/s` | ~`9` / `18` PF FP4; `4.5` / `9` PF FP8 (8-GPU: 72/144 PF FP4) | 8 GPUs (`1.8 TB/s`/GPU NVLink) | TCO **`$1.95/GPU/hr`** (SemiAnalysis May 2026); on-demand `$5.50–$8.39/hr` (Nodus/Spheron Dec 2026) | Air/liquid 8-GPU node (`14.3 kW`); `1,000 W` GPU max |
| **NVIDIA GB200 NVL72** | 192 GB HBM3e · `8.0 TB/s` (rack: `13.5 TB` HBM + Grace LPDDR5X) | `10` / `20` PF FP4; `5` / `10` PF FP8 per GPU | **72 GPUs** (`130 TB/s` agg. NVLink) | Rental **`~$10.50/GPU-hr`** (CoreWeave 4-GPU slice `[Secondary — Morph Dec 9, 2026]`) | `~120 kW` DLC rack; king of wide-EP MoE (`EP32`/`EP72`) |
| **AMD Instinct MI355X** | **288 GB HBM3e** · `8.0 TB/s` | ~`10` / `20.1` PF FP4; ~`5` PF BF16 `[Secondary]` | 8-GPU OAM (7×153.6 GB/s IF) | TCO **`$1.48–$1.50/GPU/hr`** (SemiAnalysis May/Oct 2026); **real on-demand `$8.60/hr` (OCI only)** `[Secondary — Spheron Nov 3, 2026]` | `1,400 W` max; 288 GB fits 744B FP8 at `TP=4` |
| **Google TPU v5e** | 16 GiB HBM · `819 GB/s` | `197` TF BF16 · `393–394` TOPS INT8 | 256 chips (2D torus, 400 GB/s bidir ICI) | **`$1.20/chip-hr`** US on-demand | Official Google Cloud docs; budget/high-density serving |
| **Google TPU v6e (Trillium)** | 32 GiB HBM · `1,638 GB/s` | `918` TF BF16/FP8 (no native FP8 gain listed in v7x table) | 256 chips (`800 GB/s` bidir ICI) | **`$2.70/chip-hr`** on-demand; `$1.35` Flex-start; `$1.22` 3-yr CUD | Verified via [GCP TPU7x docs](https://docs.cloud.google.com/tpu/docs/tpu7x) & Clarigital Sep 2026 |
| **Google TPU v7 (`TPU7x`/Ironwood)** | **192 GiB HBM** (2×96 GiB chiplets) · `7,380 GB/s` | **`2,307` TF BF16 · `4,614` TF FP8** (no FP4 `[Secondary]`) | **9,216 chips** (3D torus + OCS, `1,200 GB/s` bidir ICI) | **No public retail rate.** Est. `$1.03` internal TCO (OCP Oct 2026) / `~$1.60/chip-hr` negotiated `[Secondary/Est.]` | Official specs verified Dec 17, 2026 ([GCP docs](https://docs.cloud.google.com/tpu/docs/tpu7x)); note conflicting `$12/hr` rumor `[Unverified]` |
| **AWS Trainium2** | 96 GB HBM3 · `2.9 TB/s` | `1,299` TF FP8 dense | NeuronLink v2 | Capacity Blocks / EC2 Trn2 | First major hyperscaler ASIC alt to GPU |
| **AWS Trainium3** (`Trn3`) | **144 GB HBM3e** · `4.9 TB/s` | **`2.52` PF FP8** (144-chip UltraServer: `362` PF) | Up to 144 chips | 64-chip Capacity Block **`$286.08/hr`** (`~$4.47/chip-hr`) `[Secondary citing AWS]` | GA Dec 2, 2025 ([AWS](https://aws.amazon.com/about-aws/whats-new/2025/12/amazon-ec2-trn3-ultraservers/)); `Trainium3SR` SRAM decode chip preview Dec 1, 2026; `Covex-Code/covex-neuron` (Dec 2026) |
| **Apple M4 Max** (40c GPU) | Up to **128 GB unified** · `546 GB/s` | ~96 GB default GPU-allocatable | Single SoC | **CapEx `~$3,499`** (Mac Studio 128 GB launch price; discontinued post-Sep 2026) | Zero marginal API fee; desktop wattage. Replaced Sep 2026 by **M5 Max** (`614 GB/s`, faster PP Neural Accelerators `[Secondary]`) |

### 9.2 Verified Iso-Interactivity Benchmark: `MI355X` vs. `B200` on GLM-5 FP8 (`[Independent/InferenceX]`)
Source: [SemiAnalysis InferenceX, May 25, 2026 (corrected Oct 25, 2026)](https://inferencex.semianalysis.com/blog/mi355x-glm5-fp8-sglang-40-cheaper-than-b200).  
Workload: **GLM-5 (744B MoE, ~40B active, MLA + DSA), FP8 weights + FP8 KV, ISL 8192 / OSL 1024**, single non-disaggregated node, `SGLang v0.5.12` (CUDA B200 run `2026-05-18`, ROCm MI355X run `2026-05-19`), TCO basis: `B200 = $1.95/GPU/hr`, `MI355X = $1.48/GPU/hr`. *(Oct 25, 2026 correction explicitly retracted an earlier overstated "40%" headline down to **29.6%** max interpolated saving.)*

| Interactivity (`tok/s/user`) | B200 SGLang MTP `$/M tok` (TP=8) | MI355X SGLang MTP `$/M tok` (TP=4/TP=8) | B200 / MI355X Ratio | MI355X Cost Saving |
|---:|---:|---:|---:|---:|
| 18.1 | `$0.2987` | `$0.2159` | 1.384× | **+27.7%** |
| **24.3** (max saving) | `$0.3388` | `$0.2384` | **1.421×** | **+29.6%** |
| 35.0 | `$0.3982` | `$0.3325` | 1.197× | +16.5% |
| 55.0 | `$0.5500` | `$0.4538` | 1.212× | +17.5% |
| 77.0 | `$0.8203` | `$0.6608` | 1.241× | +19.4% |
| **90.0** (crossover past 89.1) | **`$1.0475`** | `$1.0765` | 0.973× | **−2.8% (B200 wins)** |

- **Two mandatory caveats on the table above:**
  1. **TCO vs. real rental prices:** SemiAnalysis uses hyperscaler TCO (`$1.48` vs. `$1.95/GPU/hr`). If you pay *actual on-demand cloud rates* (e.g., OCI MI355X at `$8.60/hr` vs. B300 median `$7.85/hr` `[Secondary — Spheron Nov 3, 2026]`), AMD's modeled 29–45% cost advantage shrinks to single digits or reverses!
  2. **Composability & rack-scale gap:** The May 2026 snapshot above is **single-node FP8** — it predates B200 NVFP4 parity and excludes `GB200 NVL72` wide-EP disaggregation (which SemiAnalysis notes offers `~3×` throughput/GPU on Kimi K2.5). Conversely, late-2026 AgentX sweeps (Dec 2026 InferenceX news) show software cadence flipping individual models back and forth (e.g., `GLM-5.3` MI355X TokenSpeed KV sharding beats B300 by `1.12×–1.58×` tok/$ across 35–290 tok/s/user, while earlier `GLM-5.3` NVL72 runs favored NVIDIA at 150 tok/s/user). **The moat is kernel + runtime shipping speed, not raw FLOPs.**

### 9.3 Analytical Roofline Context (`[Analytical Sim]`)
[`RESULTS.md §6`](../RESULTS.md) provides a 30-repo roofline simulation across GB200, MI355X, H200, M4 Max 128 GB, and RTX 12 GB + NVMe. Remember those figures are **analytical simulations, NOT measured hardware runs**: they correctly illustrate *regime shifts* (e.g., `MI355X`'s 288 GB HBM3e avoiding host-RAM offload on `DSv4.1-763B/fp8`, and `M4 Max 128 GB` capping dense decode speed by its `546 GB/s` bus — e.g., ~`11 tok/s` for 70B-class Q4 models in real MLX community runs `[Secondary]`).

---

## 10. Practical Workload Decision Matrix

Combine **3–5 orthogonal techniques** tuned to your bottleneck. Adding every technique blindly increases tail latency, bugs, and ops cost.

| Workload | Primary Bottleneck | Recommended 3–5 Technique Stack | Expected Win Mechanism | **Avoid / Watch Out** |
|---|---|---|---|---|
| **Interactive Chat** (multi-turn, 4K–32K ctx, 40–80 tok/s/user SLO) | TPOT jitter + HBM BW + idle troughs | 1. **FP8** (or **NVFP4** on Blackwell)<br>2. **FP8 KV + MLA** (if model uses MLA)<br>3. **Radix/Prefix caching** (system prompt + history)<br>4. **Chunked prefill** (single-node) or **P/D disagg + KV-aware routing** (multi-node)<br>5. **MTP / EAGLE-3** (measure `α` at target concurrency) | Cuts decode bytes + eliminates prefill stalls + reuses chat history | Don't deploy P/D disagg for `<8` GPUs or without RDMA/NVLink. Don't force EAGLE-3 on dense models at BS ≥ 64 without checking net gain. |
| **Coding Agent** (long repo context 32K–200K+, bursty tool loops, high exactness) | TTFT + exact long-context recall + high-turn prefix churn | 1. **FP8** (or **QAD-tuned NVFP4** — check SWE/Terminal-Bench!)<br>2. **MLA + DSA** or **Gated DeltaNet/KDA hybrid** model + **FP8 KV**<br>3. **Radix caching + DRAM/SSD KV tier** (`LMCache`/`HiCache`/`Mooncake`) + **KV-aware routing**<br>4. **N-gram / SuffixDecoding** (or **DFlash** / **MTP** for fast edits)<br>5. **Low-jitter C++/Rust control plane** (Dynamo / TokenSpeed) | Near-instant tool-loop TTFT (`0.1×` prefix cost) + huge speedup on code-copy edits + zero lost symbols | **NEVER use aggressive KV eviction (`H2O`/`StreamingLLM`)** — silently drops credentials, variable names, and rare file lines. Avoid uncalibrated 2-bit KV. |
| **Multi-Document RAG** (repeated chunks in varied orders, 16K–128K ctx) | Redundant non-prefix prefill FLOPs | 1. **FP8 / NVFP4** weights + **FP8 KV**<br>2. **CacheBlend** (`LMCache`) selective recompute + **reuse-frequency** DRAM/SSD tier<br>3. **Prompt-Lookup / N-gram** decoding (verbatim citations)<br>4. **Chunked prefill** (or **P/D disagg** if high QPS)<br>5. **KV-aware routing** (pin doc clusters to replica pools) | Converts ~3% prefix hit rates into high non-prefix reuse (`2.2×–3.3×` TTFT cut) + free copy drafting | Don't enable speculative KV prefetch on contended PCIe links. Validate answer faithfulness after tuning CacheBlend recompute ratio (~15%). |
| **Batch Offline** (evals, synthetic data, summarization, relaxed latency) | Peak `tokens/s/$` & cluster fill factor | 1. **Aggressive FP8 or NVFP4** (eval-gated)<br>2. **Ultra-sparse MoE / Hybrid** model + **FP8 KV**<br>3. **Large continuous batches** (no strict TPOT cap; maximize arithmetic intensity)<br>4. **Spot / Preemptible / Flex-start capacity** (`v6e` `$1.35`/hr, Capacity Blocks) or **Idle-GPU lending** (ModelLess sleep/wake)<br>5. **Prefix-sorted batching** (group shared prompts/docs) | Hits compute roofline ceiling + harvests 40–60% cheaper off-peak/borrowed silicon | **Skip speculative decoding on dense models** (hurts peak throughput at huge BS). Skip P/D disagg unless prefill/decode skew leaves HBM starved. |
| **Edge / Local Consumer** (12–24 GB VRAM GPU or 64–128 GB Mac, 1 user) | VRAM capacity + PCIe/NVMe BW + zero cloud fee | 1. **4-bit `GGUF` / `AWQ` / `MLX` / `NVFP4`** (RTX 5090 / Blackwell desktop)<br>2. **Ultra-sparse MoE** (e.g., Qwen3-Next-80B-A3B, Gemma 4 26B-A4B) + **3-tier `GPU → RAM → NVMe` LFU** (`Strata`/`colibri`/`FreeToken`/`magnitude`)<br>3. **DFlash / N-gram lookup / MTP** (BS=1 is maximum speculative payoff!)<br>4. **Persistent SSD KV cache** (`oMLX` / `colibri`) across restarts<br>5. **3–4 bit KV quant** (TurboQuant / Q4 KV) when long ctx squeezes VRAM | Makes 26B–750B models run interactively/locally on owned CapEx hardware | **Disable router-lookahead prefetch (`PILOT`)** if disk-saturated (measured `-12%` regression). Note unified-memory Macs decode at `BW / active_GB` (M4 Max `546 GB/s` → fast for 3B–4B active MoE, ~11 tok/s for 70B Q4 dense). |

---

## 11. Verified Primary References

All dates verified against arXiv submission/revision history, official blogs, documentation, or live GitHub metadata as of December 24, 2026:

**Quantization**
- NVIDIA. *Introducing NVFP4 for Efficient and Accurate Low-Precision Inference* (Jun 24, 2025). https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/
- NVIDIA et al. *Pretraining Large Language Models with NVFP4* (`arXiv:2509.25149v2`, Sep 29, 2025; rev. Mar 4, 2026). https://arxiv.org/abs/2509.25149
- NVIDIA. *How Quantization Aware Training Enables Low-Precision Accuracy Recovery* (Sep 11, 2025) & *Developing Nemotron 3.5 Lightning NVFP4 with QAD* (Aug 17, 2026). https://developer.nvidia.com/blog/developing-nemotron-3-5-lightning-nvfp4-with-qad-using-nvidia-model-optimizer/
- Zou et al. *MixFP4: Enhancing NVFP4 with Adaptive FP4/INT4 Block Representations* (`arXiv:2605.31035v1`, May 29, 2026). https://arxiv.org/abs/2605.31035
- *Bridging Microscaled FP4 Weights to FP8 Tensor Cores for LLM Inference* (`arXiv:2612.39491`, Dec 24, 2026). https://arxiv.org/html/2612.39491
- Frantar et al. *GPTQ* (`arXiv:2210.17323v2`, ICLR 2023). https://arxiv.org/abs/2210.17323
- Lin et al. *AWQ* (`arXiv:2306.00978v6`, MLSys 2024 Best Paper; rev. Apr 25, 2026). https://arxiv.org/abs/2306.00978
- Badri / Dropbox. *Half-Quadratic Quantization (HQQ)*. https://github.com/dropbox/hqq

**KV-Cache Compression & Memory**
- Kwon et al. *PagedAttention / vLLM* (`arXiv:2309.06180`, SOSP 2023). https://arxiv.org/abs/2309.06180
- Zheng et al. *SGLang / RadixAttention* (`arXiv:2312.07104`). https://arxiv.org/abs/2312.07104
- Liu et al. *KIVI: Tuning-Free Asymmetric 2bit Quantization for KV Cache* (`arXiv:2402.02750v2`, ICML 2024). https://arxiv.org/abs/2402.02750
- Zandieh, Daliri, Han. *QJL: 1-Bit Quantized JL Transform* (`arXiv:2406.03482v2`, Jul 18, 2024). https://arxiv.org/abs/2406.03482
- Han et al. *PolarQuant: Quantizing KV Caches with Polar Transformation* (`arXiv:2502.02617v1`, Feb 4, 2025). https://arxiv.org/abs/2502.02617
- Zandieh et al. *TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate* (`arXiv:2504.19874v1`, Apr 28, 2025; Google blog Mar 24, 2026). https://arxiv.org/abs/2504.19874
- Xiao et al. *StreamingLLM* (`arXiv:2309.17453v4`, ICLR 2024). https://arxiv.org/abs/2309.17453
- Zhang et al. *H2O: Heavy-Hitter Oracle* (`arXiv:2306.14048v3`, Dec 2023). https://arxiv.org/abs/2306.14048
- *Compiling KV Cache Optimizations into Production Inference Engines (KVCC)* (`arXiv:2612.16243v1`, Dec 11, 2026). https://arxiv.org/html/2612.16243v1

**Architectures**
- Qwen Team. *Qwen3-Next: Towards Ultimate Training & Inference Efficiency* (Sep 10, 2025). https://qwen.ai/blog?id=qwen3-next
- Dao & Gu. *Mamba-2: Transformers are SSMs* (`arXiv:2405.21060`, May 31, 2024). https://arxiv.org/abs/2405.21060
- Yang, Kautz, Hatamizadeh. *Gated Delta Networks* (`arXiv:2412.06464v3`, ICLR 2025). https://arxiv.org/abs/2412.06464
- Kimi Team. *Kimi Linear: An Expressive, Efficient Attention Architecture* (`arXiv:2510.26692v2`, Nov 1, 2025). https://arxiv.org/abs/2510.26692
- NVIDIA. *Nemotron-H* (`arXiv:2504.03624v4`, Sep 5, 2025) & *Nemotron Nano 2* (`arXiv:2508.14444v4`, Sep 2, 2025). https://arxiv.org/abs/2504.03624
- Yuan et al. (DeepSeek). *Native Sparse Attention (NSA)* (`arXiv:2502.11089v2`, ACL 2025 Best Paper). https://arxiv.org/abs/2502.11089
- DeepSeek-AI. *DeepSeek-V3.2* (`arXiv:2512.02556v1`, Dec 2, 2025). https://arxiv.org/abs/2512.02556
- *Overlapping Selection and Attention in DeepSeek Sparse Attention* (`arXiv:2611.03768`, Nov 2, 2026). https://arxiv.org/html/2611.03768

**Speculative Decoding**
- Cai et al. *Medusa* (`arXiv:2401.10774v3`, Jun 14, 2024). https://arxiv.org/abs/2401.10774
- Li et al. *EAGLE-3* (`arXiv:2503.01840v3`, Apr 23, 2025). https://arxiv.org/abs/2503.01840
- Chen, Liang, Liu. *DFlash: Block Diffusion for Flash Speculative Decoding* (`arXiv:2602.06036v2`, ICML 2026). https://arxiv.org/abs/2602.06036
- Liu et al. *Speculative Decoding: Performance or Illusion?* (`arXiv:2601.11580`, MLSys 2026 Oral). https://arxiv.org/abs/2601.11580
- Long et al. *When Does Better Acceptance Pay? A Controlled Study of Speculative Decoding* (`arXiv:2610.24993v3`, Oct 25, 2026). https://arxiv.org/abs/2610.24993

**Disaggregated Serving, Reuse & Scheduling**
- Agrawal et al. *Sarathi-Serve* (`arXiv:2403.02310v3`, OSDI 2024). https://arxiv.org/abs/2403.02310
- Patel et al. *Splitwise* (`arXiv:2311.18677`, ISCA 2024) & Zhong et al. *DistServe* (`arXiv:2401.09670`, OSDI 2024).
- Qin et al. *Mooncake* (`arXiv:2407.00079v5`, FAST 2025; rev. Oct 8, 2026). https://arxiv.org/abs/2407.00079 · https://github.com/kvcache-ai/Mooncake
- Yao et al. *CacheBlend* (`arXiv:2405.16444v3`, ACM EuroSys 2025 Best Paper). https://arxiv.org/abs/2405.16444
- NVIDIA. *Dynamo 1.0 Production-Ready* (Mar 16, 2026). https://developer.nvidia.com/blog/nvidia-dynamo-1-production-ready/
- Cloudflare. *Open-sourcing Infire* (Dec 11, 2026). https://blog.cloudflare.com/open-sourcing-infire
- *Where Should the KV Cache Live?* (`arXiv:2609.16215v1`, Sep 14, 2026). https://arxiv.org/html/2609.16215v1
- *A Serverless System for Multi-Tier LLM Inference on Shared GPUs (ModelLess)* (`arXiv:2611.32634v1`, Nov 24, 2026). https://arxiv.org/html/2611.32634v1

**MoE Offloading & Hardware Cost Curves**
- *PreScope* (`arXiv:2509.23638v1`, Sep 28, 2025), *VisMMOE* (`arXiv:2605.05899v1`, May 7, 2026), *ReMoE* (`arXiv:2605.27081`, ICML 2026), *LUMI* (`arXiv:2612.29160v1`, Dec 18, 2026).
- Mayflower Blog. *Hosting GLM 5.2 via Expert Streaming (Strix Halo)* (Nov 17, 2026). https://blog.mayflower.de/31667-strix-halo-glm-5-2-expert-streaming.html
- SemiAnalysis InferenceX. *AMD MI355X GLM-5 Inference* (May 25, 2026; corrected Oct 25, 2026). https://inferencex.semianalysis.com/blog/mi355x-glm5-fp8-sglang-40-cheaper-than-b200
- Google Cloud Documentation. *TPU7x (Ironwood)* (Dec 17, 2026). https://docs.cloud.google.com/tpu/docs/tpu7x
- AWS. *Announcing Amazon EC2 Trn3 UltraServers* (Dec 2, 2025). https://aws.amazon.com/about-aws/whats-new/2025/12/amazon-ec2-trn3-ultraservers/
- Internal repository dossier & CPU measurements: [`RESULTS.md`](../RESULTS.md) and [`docs/TOP_30_INFERENCE_REPOS_2026.md`](TOP_30_INFERENCE_REPOS_2026.md).
