# Inference Frontier 2026: Cost-Focused Research Innovations (Wave-2 Blueprint)

This document proposes **10 distinct, cost-focused inference research ideas** designed to compose directly with **both** the 7 core reference modules **and** the 14 newly landed Wave-1 modules in `src/inference_frontier/` — turning them into **Wave-2 CPU-verifiable orchestration/co-design modules, pytest suites, and reproducible benchmarks** without rebuilding any Wave-1 primitive.

> **Epistemic Hygiene & Baseline Boundary**
> - **Measured repo baselines** refer strictly to existing CPU-only results recorded in [`RESULTS.md`](../../RESULTS.md) (`Python 3.12.16`, `PyTorch 2.16.0+cpu`, 1 thread).
> - **Analytical calculations** in this document were verified in Python against the exact formulas in `src/inference_frontier/` (`hw_sim.py`, `dflash_spec.py`, `mla_kv.py`, `moe_tiering.py`). They are **first-order models**, **NOT** physical GPU, Apple Silicon, RDMA, or NVMe measurements.
> - **Expected impacts** are explicitly labeled as **hypotheses / analytical estimates** awaiting Wave-2 CPU simulation and subsequent hardware validation (see [`FREE_COMPUTE_PLAYBOOK.md`](../FREE_COMPUTE_PLAYBOOK.md)).
> - **Four-coordinate cost rule** (matching [`COST_EFFECTIVE_INFERENCE_2026.md`](../COST_EFFECTIVE_INFERENCE_2026.md)): every Wave-2 `$/1M` token comparison must fix **(1) interactivity target (`TPOT p99` / `tok/s/user`)**, **(2) ISL/OSL split**, **(3) cost basis** (symbolic hourly prices $c_P, c_D, c_{\text{gpu}}, c_{\text{edge}}, c_{\text{egress}}$ or explicit `cost_model.HardwareCostMeta`), and **(4) batch size / concurrency**.
> - **Cited preprints** carry verified arXiv IDs and should be treated as provisional where unrefereed.

## Repository Starting Point (Read-Only Inventory)

### Original Core Modules (`src/inference_frontier/`)

| Module | Key Symbols Reused in Wave 2 | Link |
|---|---|---|
| [`nvfp4.py`](../../src/inference_frontier/nvfp4.py) | `quantize_fp8_e4m3`, `quantize_mxfp4`, `quantize_nvfp4`, `quantize_mixfp4`, `quantize_to_codebook`, `compare_fp4_formats` | [`PROPOSALS.md`](../../PROPOSALS.md) #1 |
| [`dflash_spec.py`](../../src/inference_frontier/dflash_spec.py) | `SpecVerifyResult`, `exact_speculative_verify`, `expected_accepted_length`, `simulate_dflash_vs_eagle`, `DFlashBlockDrafter`, `early_position_weights` | [`PROPOSALS.md`](../../PROPOSALS.md) #4 |
| [`moe_tiering.py`](../../src/inference_frontier/moe_tiering.py) | `TierConfig`, `TieringResult`, `generate_zipf_moe_trace`, `generate_uniform_moe_trace`, `simulate_moe_tiering` | [`PROPOSALS.md`](../../PROPOSALS.md) #3 |
| [`pd_scheduler.py`](../../src/inference_frontier/pd_scheduler.py) | `RadixPrefixCache`, `Request`, `ServingResult`, `generate_agent_workload`, `simulate_serving` | [`PROPOSALS.md`](../../PROPOSALS.md) #2, #3 |
| [`mla_kv.py`](../../src/inference_frontier/mla_kv.py) | `MLAAttention`, `apply_rope`, `MLAAttention.kv_cache_bytes`, `compress_kv`, `forward_absorbed` | [`PROPOSALS.md`](../../PROPOSALS.md) #2, #5 |
| [`kv_eviction.py`](../../src/inference_frontier/kv_eviction.py) | `evict_kv_cache`, `eval_eviction_recall`, `_reduce_token_scores` | [`PROPOSALS.md`](../../PROPOSALS.md) #2 |
| [`hw_sim.py`](../../src/inference_frontier/hw_sim.py) | `HARDWARE_PRESETS`, `MODEL_PRESETS`, `HardwareSpec`, `ModelSpec`, `RooflineResult`, `estimate_roofline` | Analytical roofline only |

### Newly Landed Wave-1 Modules & Docs (Read-Only Context)

| Wave-1 Module | Public Symbols Available to Wave 2 (Do NOT Re-implement!) |
|---|---|
| [`cost_model.py`](../../src/inference_frontier/cost_model.py) | `HardwareCostMeta`, `TokenCostResult`, `estimate_token_cost`, `build_export_payload` |
| [`dflash_online.py`](../../src/inference_frontier/dflash_online.py) | `DomainRegime`, `CostModel`, `ControllerConfig`, `OnlineSimResult`, `expected_accepted_length_vec`, `prefix_survival_probs`, `regime_acceptance_vector`, `optimal_block_size` |
| [`spec_compare.py`](../../src/inference_frontier/spec_compare.py) | `SpecMethodConfig`, `SpecSimResult`, `get_method_config`, `compute_expected_tau`, `simulate_spec_method`, `compare_spec_methods`, `optimal_spec_method`, `find_crossover_batch_size` |
| [`paged_kv.py`](../../src/inference_frontier/paged_kv.py) | `KVPageLayout`, `PhysicalPage`, `PrefixMatch`, `BlockTableStats`, `PagedBlockTable`, `PagedServingResult`, `simulate_paged_disagg_serving` |
| [`kv_transfer.py`](../../src/inference_frontier/kv_transfer.py) | `TransportSpec`, `KVFormatSpec`, `LayerTransferSlot`, `KVTransferResult`, `simulate_kv_transfer`, `sweep_kv_transfer`, `sweep_chunk_sizes` |
| [`hybrid_attn.py`](../../src/inference_frontier/hybrid_attn.py) | `recurrent_gated_delta_rule`, `chunk_gated_delta_rule`, `verify_gated_delta_parity`, `HybridArchSpec`, `build_default_architectures`, `bytes_per_sequence`, `decode_mixer_hbm_bytes_per_token` |
| [`moe_prefetch.py`](../../src/inference_frontier/moe_prefetch.py) | `LookaheadConfig`, `PrefetchResult`, `generate_bursty_moe_trace`, `generate_multilayer_moe_trace`, `aggregate_baseline_tiering`, `simulate_router_lookahead` |
| [`weight_quant.py`](../../src/inference_frontier/weight_quant.py) | `QuantizedWeight`, `dequantize_weight`, `quantized_linear`, `quantize_rtn`, `quantize_awq`, `quantize_gptq`, `quantize_hqq` |
| [`kv_blend.py`](../../src/inference_frontier/kv_blend.py) | `realign_rope`, `KVLayerCache`, `CausalRAGBlock`, `TinyRAGTransformer`, `compute_kv_deviation`, `run_blend_strategy`, `make_synthetic_rag_inputs` |
| [`slo_scheduler.py`](../../src/inference_frontier/slo_scheduler.py) | `SLORequest`, `SchedulerConfig`, `GPUProfile`, `SchedulingResult`, `build_gpu_profile`, `estimate_iteration_ms`, `simulate_slo_scheduling`, `generate_bursty_workload` |
| [`kv_lowbit.py`](../../src/inference_frontier/kv_lowbit.py) | `QuantizedKVGroupTensor`, `FP8KVTensor`, `RotatedKVTensor`, `quantize_groupwise_asymmetric`, `quantize_fp8_kv`, `dequantize_fp8_kv`, `make_rademacher_signs` |
| [`sparse_attn.py`](../../src/inference_frontier/sparse_attn.py) | `SparseAttnMetrics`, `DecodeCostSpec`, `dense_causal_attention`, `sliding_window_sink_attention`, `nsa_sparse_attention`, `LightningIndexer`, `dsa_lightning_indexer_attention`, `evaluate_sparse_methods` |
| [`traces.py`](../../src/inference_frontier/traces.py) | `TraceRecord`, `load_trace`, `save_trace`, `generate_bursty_trace`, `replay_pd_serving`, `replay_moe_tiering`, `summarize_trace` |
| [`edge_planner.py`](../../src/inference_frontier/edge_planner.py) | `QuantSpec`, `EdgeRuntimeProfile`, `HybridKVSpec`, `EdgePlanResult`, `compute_kv_cache_gb`, `plan_edge_deployment`, `build_edge_matrix`, `recommend_configs` |

Related Wave-1 docs: [`COST_EFFECTIVE_INFERENCE_2026.md`](../COST_EFFECTIVE_INFERENCE_2026.md) (survey & cost taxonomy), [`FREE_COMPUTE_PLAYBOOK.md`](../FREE_COMPUTE_PLAYBOOK.md) (RTX A6000 `sm_86`, Colab/Kaggle T4 & TPU v5e, burst H200/B200/RTX PRO 6000 `sm_120`), and [`LOCAL_FORKS_TECHNIQUES.md`](../LOCAL_FORKS_TECHNIQUES.md) (48-repo reverse index).

---

## Idea 1 — Cost-Aware Adaptive Speculative Decoding Switcher

- **Target Wave-2 Module:** `src/inference_frontier/adaptive_spec_router.py`
- **Recommended Priority Rank:** **1** *(highest standalone ROI, zero blockers, 100% composable over Wave-1)*
- **Effort Estimate:** Low (~0.5–1 day)

### Hypothesis & First-Order Math

Wave-1 built static batch-crossover analysis (`spec_compare.py`) and online `DFlash` alignment (`dflash_online.py`) separately. Neither dynamically switches *across* speculative families (`DFlash` vs. `EAGLE-3` vs. `Medusa-RS` vs. `AR`) under simultaneous **batch-size ramps** and **domain-shift acceptance drift** to minimize `$/1M` emitted tokens under a hard `TPOT p99 <= T_SLO` constraint.

Let $M \in \{\text{AR}, \text{Medusa-RS}, \text{EAGLE-3}, \text{DFlash}\}$, draft length $L_M$, per-position acceptance vector $\alpha_M = (\alpha_{M,0}, \dots, \alpha_{M,L_M-1})$, and live decode batch size $B$:

1. **Position-dependent expected yield** (matches `dflash_online.expected_accepted_length_vec` and `arXiv:2604.09557`):
   $$\tau_M(L_M; \alpha_M) = 1 + \sum_{i=1}^{L_M} \prod_{j=0}^{i-1} \alpha_{M,j}$$
2. **Batch-dependent verification roofline cost:**
   $$\text{AI}_{\text{ver}}(B, L_M) \approx (L_M + 1) \cdot \text{AI}_{\text{AR}}(B), \qquad t_{\text{ver}}(B, L_M) = \max\!\left(\frac{(L_M + 1) F_{\text{AR}}(B)}{\text{TFLOPS}_{\text{eff}}},\; \frac{D_{\text{AR}}(B)}{\text{BW}_{\text{eff}}}\right)$$
   For `llama3_70b` FP8 (`seq=2048`, fits HBM) on `gb200_nvl72_gpu` in `hw_sim.py`, `ridge_point = 421.9 FLOPs/byte`, while `AR_AI = 2.0` at $B=1$ and `30.3` at $B=16$. Verifying `B_d + 1 = 9` tokens (`DFlash`) pushes approximate verification AI to `272.7` at $B=16$, `395.1` at $B=24$, and `509.5` at $B=32$ — crossing the compute-bound wall **5–9× earlier in batch size** than AR (still `162.2` at $B=128$). On sparse MoE (`deepseek_v4_1_flash_763b_a16b`), sparse active experts defer compute saturation while inflating expert-union reads (`arXiv:2604.09557`).
3. **Closed-loop `$/1M` objective with hysteresis $\delta$:**
   $$M^*, L^* = \arg\min_{M, L_M} \; \frac{c_{\text{gpu}}}{3600} \cdot \frac{10^6 \cdot \big(t_{\text{draft}}(M, L_M, B) + t_{\text{ver}}(B, L_M)\big)}{B \cdot \tau_M(L_M; \hat{\alpha}_M(t))} \quad \text{s.t.} \quad \text{TPOT}_{p99} \le T_{\text{SLO}}$$
4. **Illustrative low-batch cycle comparison** (verified via `dflash_spec.expected_accepted_length`; analytical, `draft_cost_ratio = 0.04`/pass, `DFlash B=8`, `EAGLE-3 K=4` serial = `0.16`, lossless `Medusa-RS K=4` head = `0.02`):

| $\alpha$ (DFlash) | DFlash (`B=8`, `c=0.04`) | EAGLE-3 (`K=4`, `c=0.16`, $\alpha{+}0.02$) | Medusa-RS (`K=4`, `c=0.02`, $\alpha{-}0.12$) | Winner (Low-$B$) |
|---:|---:|---:|---:|---|
| 0.50 | 1.92× ($\tau$=2.00) | 1.73× ($\tau$=2.00) | 1.57× ($\tau$=1.60) | DFlash |
| 0.65 | 2.69× ($\tau$=2.80) | 2.26× ($\tau$=2.62) | 2.00× ($\tau$=2.04) | DFlash |
| 0.78 | 3.90× ($\tau$=4.06) | 2.90× ($\tau$=3.36) | 2.52× ($\tau$=2.57) | DFlash *(matches `RESULTS.md`)* |
| 0.88 | 5.48× ($\tau$=5.70) | 3.53× ($\tau$=4.10) | 3.05× ($\tau$=3.11) | DFlash |

   *Crucial caveat:* Original Medusa (`arXiv:2401.10774`) uses relaxed "typical acceptance", which is **not distribution-preserving** under non-greedy sampling (flagged in `arXiv:2601.12212`). `adaptive_spec_router.py` evaluates **lossless rejection-sampled Medusa-RS** by default so every arm emits the exact target distribution.

- **Key Literature:** `DFlash` (`arXiv:2602.06036`), `EAGLE-3` (`arXiv:2503.01840`), `Medusa` (`arXiv:2401.10774`), `Unified SD Benchmark` (`arXiv:2604.09557`), `NebulaSD` (`arXiv:2609.29364`), `z-lab/dflash`, `sgl-project/SpecForge`.

### Module Composition

- Composes **directly** over Wave-1 [`spec_compare.py`](../../src/inference_frontier/spec_compare.py) (`SpecMethodConfig`, `simulate_spec_method`, `optimal_spec_method`, `find_crossover_batch_size`), [`dflash_online.py`](../../src/inference_frontier/dflash_online.py) (`DomainRegime`, `expected_accepted_length_vec`, `regime_acceptance_vector`, `optimal_block_size`), and [`cost_model.py`](../../src/inference_frontier/cost_model.py) (`estimate_token_cost`, `HardwareCostMeta`).
- Reuses [`dflash_spec.py`](../../src/inference_frontier/dflash_spec.py) (`exact_speculative_verify`, `SpecVerifyResult`) for lossless Monte Carlo TV verification and [`hw_sim.py`](../../src/inference_frontier/hw_sim.py) (`HARDWARE_PRESETS`, `MODEL_PRESETS`, `estimate_roofline`).

### CPU-Verifiable Experiment Design

- **Inputs:** Two deterministic 10,000-cycle streams: (1) diurnal batch ramp $B(t): 1 \to 128 \to 4 \to 64 \to 1$ across `llama3_70b` FP8 (`seq=2048`) and `deepseek_v4_1_flash_763b_a16b` FP8 (`seq=4096`); (2) domain-shift stream alternating `DomainRegime` profiles (code / chat / high-entropy math-creative) + `(V=16)` Monte Carlo verifier test with mid-stream method switches.
- **Baselines:** Static `AR`, static `DFlash (B=8)`, static `EAGLE-3 (K=4)`, static `Medusa-RS (K=4)`, and **hindsight oracle switcher**.
- **Ablations:** (a) Acceptance-only (drop roofline crossover); (b) zero hysteresis ($\delta=0$); (c) fixed $L_M$ (no block trimming); (d) dense vs. MoE expert-union verification penalty.
- **Metrics:** `$/1M` emitted tokens (via `cost_model.estimate_token_cost`), effective `tok/s/GPU`, `TPOT p99` SLO compliance (%), oracle regret (%), switches per 1,000 cycles, and marginal TV distance.
- **Pass/Fail Criterion:** (1) `<= 1.05x` oracle cost and strictly beats every static policy on mixed diurnal + drift trace; (2) **0% regression below 1.0× AR** at dense $B \ge 64$; (3) **≥ 99% TPOT SLO compliance** where oracle is feasible; (4) TV distance **≤ 0.01** across 20k trials containing mid-stream switches; (5) hysteresis cuts switches **≥ 50%** at **≤ 2%** cost penalty.

### GPU/TPU Validation Step

Per [`FREE_COMPUTE_PLAYBOOK.md`](../FREE_COMPUTE_PLAYBOOK.md): prototype batch-sweep `t_ver(B, L_M)` on local **RTX A6000 (`sm_86`)** (with Qwen3-8B/14B + SGLang), then burst to **H200 / B200** for native FP8/FP4 Tensor Core crossover calibration (CUDA-graph bucket dispatch + MoE `all-to-all` expert-union blowup).

### Expected Impact & Key Failure Modes

- **Expected Impact *(Hypothesis / Analytical Estimate — NOT measured)*:** On mixed diurnal + multi-domain traffic, switching to AR at compute-bound batches and trimming $L_M$ under drift could cut `$/1M` tokens by **~15–35% vs. any single static policy**.
- **Failure Modes / Risks:** (1) Multiple resident drafters consume VRAM (mitigate by sharing target LM head or switching `{DFlash-B, AR}`); (2) CUDA-graph recompilation when $L_M$ varies (bucket $L_M \in \{0, 2, 4, 8\}$); (3) noisy $\hat{\alpha}$ on short turns causes lagged switching; (4) MoE expert-union inflation invalidates dense FLOP crossover estimates.

---

## Idea 2 — Stacked MLA + FP8 + Paged Radix P/D Transfer Optimizer

- **Target Wave-2 Module:** `src/inference_frontier/paged_mla_pd.py`
- **Recommended Priority Rank:** **2** *(jointly optimizes Wave-1 `paged_kv` + `kv_transfer` + `kv_lowbit`)*
- **Effort Estimate:** Low–Medium (~1 day)

### Hypothesis & First-Order Math

Wave-1 delivered physical paged allocation (`paged_kv.py`), analytical layer-wise pipelining (`kv_transfer.py`), and FP8 KV quantization (`kv_lowbit.py`) as **separate modules**. None jointly selects **(page size $P$, storage/wire KV format, pipelining mode)** to minimize end-to-end `$/1M` tokens and `TTFT p99` under shared HBM + RDMA constraints.

For `L=61` layers, `n_kv_heads=8`, `head_dim=128` (`deepseek_v4_1_flash_763b_a16b` dims in `hw_sim.py`), `mla_ratio=8.0`, `seq=32,768` (**analytical bytes/tok & RDMA latency**, `rdma_base=0.15 ms`):

| Format | Bytes/tok (model) | 32K KV Footprint | RDMA @ 50 GB/s | Serial TTFT* | Layer-Pipelined TTFT* | Pipeline Gain (50 / 12.5 GB/s) |
|---|---:|---:|---:|---:|---:|---:|
| `GQA-FP16` | 249,856 B | 8,187.3 MB | 163.90 ms | 368.7 ms | 207.6 ms | **1.78×** / 1.29× |
| `GQA-FP8` | 124,928 B | 4,093.6 MB | 82.02 ms | 286.8 ms | 206.3 ms | **1.39×** / **1.60×** |
| `MLA-FP16` | 31,232 B | 1,023.4 MB | 20.62 ms | 225.4 ms | 205.3 ms | 1.10× / **1.39×** |
| `MLA-FP8` | **15,616 B** | **511.7 MB** | **10.38 ms** | **215.2 ms** | **205.1 ms** | 1.05× / 1.20× |

*\*Assuming 80% radix prefix hit -> 6,554 uncached tokens at `32 tok/ms` = `T_p = 204.8 ms`; pipelined tail adds 1 layer transfer + `0.15 ms` setup.*

**Key analytical catch:** On a fast 50 GB/s link with `MLA-FP8`, transfer (`10.38 ms`) is already hidden behind a `204.8 ms` prefill, so pipelining yields only `1.05×` — its major wins appear on **GQA (`1.39–1.78×`)**, **congested 100GbE/NVMe links (`12.5 GB/s`, `1.20–1.60×`)**, or **95%-hit short-append turns**.

**Page-size trade-off $P \in \{16, 32, 64, 128\}$:** Average internal fragmentation is $(P-1)/2$ tokens (`0.37%` at 2K / `1.46%` at 512 for $P=16$ vs. `3.10%` at 2K / **`12.40%` at 512** for $P=128$). Smaller $P$ increases page-table metadata and RDMA doorbell counts (`ceil(L_xfer / P)`). Optimal $(P^*, \text{fmt}^*, \text{pipe}^*)$ minimizes:
$$J(P, \text{fmt}, \text{pipe}) = w_1 \cdot \text{TTFT}_{p99} + w_2 \cdot \frac{\text{Bytes}_{\text{page}}(P, \text{fmt})}{\text{HBM\_cap}} \cdot c_{\text{gpu}} \quad \text{s.t.} \quad \text{cos\_sim}(\text{attn}_{\text{fmt}}, \text{attn}_{\text{fp16}}) \ge \theta_q$$

- **Key Literature:** `FlashMLA` (`deepseek-ai/FlashMLA`), `Mooncake` (`kvcache-ai/Mooncake`), `NIXL` (`ai-dynamo/nixl`), `Infire` (`cloudflareresearch/infire`), `SplitZip` (`arXiv:2605.01708`), `DistServe` (`arXiv:2401.09670`).

### Module Composition

- Composes Wave-1 [`paged_kv.py`](../../src/inference_frontier/paged_kv.py) (`KVPageLayout`, `PagedBlockTable`, `simulate_paged_disagg_serving`), [`kv_transfer.py`](../../src/inference_frontier/kv_transfer.py) (`TransportSpec`, `KVFormatSpec`, `simulate_kv_transfer`, `sweep_chunk_sizes`), [`kv_lowbit.py`](../../src/inference_frontier/kv_lowbit.py) (`quantize_fp8_kv`, `dequantize_fp8_kv`), [`mla_kv.py`](../../src/inference_frontier/mla_kv.py) (`MLAAttention`), and [`cost_model.py`](../../src/inference_frontier/cost_model.py).
- Adds a joint `(P, fmt, pipe)` optimizer + `k_r` (decoupled RoPE key) FP16-preservation check + optional `SplitZip`-style lossless wire-compression ratio parameter.

### CPU-Verifiable Experiment Design

- **Inputs:** Mixed short-RAG (512 tok) + long-context multi-turn agent trace (`traces.generate_bursty_trace` / `pd_scheduler.generate_agent_workload`, 128 reqs, 16 sessions) + PyTorch `MLAAttention` (`seq=128..1024`) fidelity check.
- **Baselines:** Unpaged `GQA-FP16` serialized P/D and fixed-page `P=64` `MLA-FP16` serialized P/D.
- **Ablations:** `P ∈ {16, 32, 64, 128}` × `{GQA-FP16, GQA-FP8, MLA-FP16, MLA-FP8}` × `{serialized, layer_pipelined}` × `BW ∈ {12.5, 50, 400} GB/s`; **`k_r` in FP8 vs. FP16**.
- **Metrics:** Block utilization (%), internal fragmentation (%), page-aligned vs. token-exact prefix hit rate, eviction count, RDMA doorbell count, `TTFT p50/p99`, `$/1M` tokens, attention cosine sim, and max logit error.
- **Pass/Fail Criterion:** (1) Strict block-table conservation (zero refcount leaks / orphan blocks post-drain); (2) `MLA-FP8` yields **~15–16× lower bytes vs. `GQA-FP16`** (counting scale metadata!) with cosine sim **≥ 0.995** and `k_r`-FP16 beating `k_r`-FP8 on positional logit error; (3) optimizer shifts $P$ down on short-turn HBM-tight traces and up on doorbell-bound long-context traces.

### GPU/TPU Validation Step

Benchmark real `NIXL`/`Mooncake` RDMA scatter-gather transfer throughput vs. chunk size (`16`–`128` tok/page) across 2× H200/B200 nodes (or dual-GPU intra-node NVLink/PCIe on RTX A6000/T4×2 Kaggle first for functional pipelining tests per [`FREE_COMPUTE_PLAYBOOK.md`](../FREE_COMPUTE_PLAYBOOK.md)), plus FlashMLA FP8 overlap in Nsight Systems.

### Expected Impact & Key Failure Modes

- **Expected Impact *(Hypothesis / Analytical Estimate — NOT measured)*:** Stacking `MLA` (`8×`) + `FP8` (`~1.9–2.0×` net of scales) cuts KV bytes/tok **~15–16×** vs. `GQA-FP16`, lifting KV-limited concurrency and cutting KV-transfer TTFT tail **~2–10×** depending on link BW; pipelining adds **1.2–1.8×** TTFT reduction on GQA or 100GbE links.
- **Failure Modes / Risks:** (1) FP8 quantization of decoupled `k_r` harms long-range RoPE logits (keep `k_r` in FP16/BF16); (2) page rounding drops tail prefix hits (`< P` tokens); (3) per-layer RDMA launches inflate doorbell overhead unless layers are coalesced; (4) unfused FP8 dequant inside FlashMLA adds extra HBM traffic.

---

## Idea 3 — Hybrid Gated DeltaNet/SSM + MLA + H2O Per-Layer Cache Budget Allocator

- **Target Wave-2 Module:** `src/inference_frontier/hybrid_cache_budget.py`
- **Recommended Priority Rank:** **9**
- **Effort Estimate:** Low–Medium (~1–1.5 days — *reduced because Wave-1 `hybrid_attn.py` already ships Gated DeltaNet!*)

### Hypothesis & First-Order Math

Hybrid architectures interleave constant-state linear-attention layers (`Gated DeltaNet` / `Gated DeltaNet-2`, `arXiv:2412.06464`, `arXiv:2605.22791`) with latent softmax layers (`MLA`) at recommended **3:1 to 6:1** ratios (`arXiv:2507.06457`). Per-sequence state memory is:
$$M_{\text{seq}}(L) = \underbrace{N_{\text{lin}} \cdot H_r \cdot d_k d_v \cdot b_s}_{\text{constant } O(1) \text{ recurrent state}} \;+\; \underbrace{\sum_{\ell \in \mathcal{A}} k_\ell \cdot (d_c + d_r) \cdot b_\ell}_{\text{variable } O(L) \text{ MLA KV budget}}$$

Illustrative 61-layer comparison (`d_c + d_r = 576` FP16; `51` GDN layers with `16` heads, $d_k=d_v=128$, FP16 state = `26.7 MB` fixed vs. `10` MLA layers):

| Context Length $L$ | All-MLA (61 layers) | Hybrid (10 MLA + 51 GDN) | Reduction |
|---:|---:|---:|---:|
| 4,096 | 287.8 MB | 47.2 + 26.7 = **73.9 MB** | **3.89×** |
| 32,768 | 2,302.7 MB | 377.5 + 26.7 = **404.2 MB** | **5.70×** |
| 131,072 | 9,210.7 MB | 1,509.9 + 26.7 = **1,536.7 MB** | **5.99×** |

Within the remaining MLA layers $\mathcal{A}$, uniform `H2O` budgeting wastes slots on local/diffuse layers while starving sharp retrieval layers (cf. PyramidKV / Ada-KV in `arXiv:2607.08032`). Solve a bounded Lagrangian / greedy water-filling allocation over $\{k_\ell\}_{\ell \in \mathcal{A}}$ and recurrent-state precision $b_s$:
$$\min_{\{k_\ell\}, b_s} \sum_{\ell \in \mathcal{A}} w_\ell \cdot \big(1 - \text{mass}_\ell(k_\ell)\big) \quad \text{s.t.} \quad M_{\text{lin}}(b_s) + \sum_{\ell \in \mathcal{A}} k_\ell c_{\text{MLA}} \le B_{\text{tot}},\;\; k_{\min} \le k_\ell \le L$$
where $w_\ell$ weights each layer's unretained attention mass sensitivity and retrieval-entropy score. Crucially, add explicit **state-snapshot overhead accounting** for prefix caching (because GDN state $S_t$ cannot be sliced mid-sequence!).

- **Key Literature:** `Gated DeltaNet` (`arXiv:2412.06464`), `Gated DeltaNet-2` (`arXiv:2605.22791`), `Hybrid Linear Attention Analysis` (`arXiv:2507.06457`), `H2O` (`arXiv:2306.14048`), `StreamingLLM` (`arXiv:2309.17453`), `Ada-KV` (`arXiv:2407.11550`), `Rate-Distortion Memory Compaction` (`arXiv:2607.08032`).

### Module Composition

- Reuses Wave-1 [`hybrid_attn.py`](../../src/inference_frontier/hybrid_attn.py) (`recurrent_gated_delta_rule`, `chunk_gated_delta_rule`, `HybridArchSpec`, `build_default_architectures`, `bytes_per_sequence`), [`kv_lowbit.py`](../../src/inference_frontier/kv_lowbit.py) (`quantize_fp8_kv`), and [`edge_planner.py`](../../src/inference_frontier/edge_planner.py) (`HybridKVSpec`).
- Reuses [`mla_kv.py`](../../src/inference_frontier/mla_kv.py) (`MLAAttention`) and [`kv_eviction.py`](../../src/inference_frontier/kv_eviction.py) (`evict_kv_cache`).

### CPU-Verifiable Experiment Design

- **Inputs:** Toy hybrid stack (`6` `recurrent_gated_delta_rule` + `2` `MLAAttention` or `9:3` ratio) on multi-key associative recall (`seq ∈ {128, 256, 512}`, `K_needles ∈ {1, 4, 8, 16}`), with heterogeneous MLA layer entropies (one sharp retrieval, others diffuse/local).
- **Baselines:** Pure Gated DeltaNet (`0` MLA layers); All-MLA with uniform `sink_h2o`; Hybrid with uniform `sink_h2o` across MLA layers.
- **Ablations:** (a) Water-filling vs. PyramidKV monotonic decay vs. uniform at equal $B_{\text{tot}}$; (b) `FP16` vs. `FP8` recurrent state $S_t$ over 512 steps; (c) ratio `{3:1, 5:1, 6:1}`; (d) periodic state-checkpoint stride $C \in \{64, 256, \infty\}$ overhead in prefix reuse.
- **Metrics:** Multi-key recall (cosine ≥ 0.9), output L2 error, total bytes/seq (including snapshot overhead), FP8 recurrent drift, and simulated batch concurrency (`edge_planner` / `hw_sim`).
- **Pass/Fail Criterion:** (1) Non-uniform water-filling beats uniform hybrid `sink_h2o` by **≥ +0.10 cosine sim** (or **≥ +15 pp** needle retention) at tight equal $B_{\text{tot}}$; (2) pure linear baseline exhibits the expected multi-key recall cliff while hybrid stays intact; (3) explicitly reports whether FP8 $S_t$ drift stays within tolerance (no silent pass).

### GPU/TPU Validation Step

Validate on **RTX A6000 (`sm_86`)** / **H200** with real hybrid checkpoints (e.g. Qwen3-Next / Gated DeltaNet-MLA hybrids via `flash-linear-attention` + `FlashMLA`) on RULER/LongBench, measuring actual recurrent-state snapshot latency in prefix-cached multi-turn serving.

### Expected Impact & Key Failure Modes

- **Expected Impact *(Hypothesis / Analytical Estimate — NOT measured)*:** A `5:1` hybrid cuts per-sequence state memory **~3.9–6.0×** vs. all-MLA (4K–128K), and non-uniform MLA budgeting targets an additional estimated **~15–30% savings at iso-recall** (hypothesis).
- **Failure Modes / Risks:** (1) **FP8 recurrent-state error compounds over sequence length** (keep $S_t$ BF16/FP32 unless validated); (2) **prefix-cache snapshot overhead** erodes memory savings on branching agent trees; (3) non-uniform per-layer budgets require a shared physical page pool (as in `paged_kv.py`) rather than static per-layer slabs.

---

## Idea 4 — Router-Lookahead Prefetch + Zipf-LFU + Dynamic-Precision MoE Expert Tiering

- **Target Wave-2 Module:** `src/inference_frontier/dynamic_precision_moe.py`
- **Recommended Priority Rank:** **3** *(composes repo's strongest MoE + quantization axes)*
- **Effort Estimate:** Medium (~1–1.5 days — *reduced because Wave-1 `moe_prefetch.py` & `weight_quant.py` already exist!*)

### Hypothesis & First-Order Math

[`moe_tiering.py`](../../src/inference_frontier/moe_tiering.py) charges a flat `48 MB`/expert across tiers (`139.72 tok/s` LFU vs. `126.68 tok/s` reactive EWMA prefetch in `RESULTS.md`), and Wave-1 [`moe_prefetch.py`](../../src/inference_frontier/moe_prefetch.py) adds cross-layer router lookahead **at fixed precision**. Coupling **tier-dependent dynamic expert precision** with **router-lookahead + Zipf-LFU admission** expands effective slot capacity *and* cuts per-miss PCIe/NVMe bytes simultaneously (keeping byte budgets fixed at `32×48 MB = 1.536 GB` GPU, `128×48 MB = 6.144 GB` RAM):

| Tier Format | Bits/Param | Expert Size (vs. 48 MB FP8) | Eq. GPU Slots (1.536 GB) | Eq. RAM Slots (6.144 GB) | PCIe @ 32 GB/s | NVMe @ 7 GB/s |
|---|---:|---:|---:|---:|---:|---:|
| `FP8` *(hot pinned)* | 8.00 | 48.00 MB | 32 | 128 | 1.500 ms | 6.857 ms |
| `NVFP4` *(warm/hot)* | 4.50 | 27.00 MB | **56** | **227** | 0.844 ms | 3.857 ms |
| `MXFP4` *(warm)* | 4.25 | 25.50 MB | **60** | **240** | 0.797 ms | 3.643 ms |
| `INT2.5-grp` *(cold tail proxy)* | 2.50 | 15.00 MB | **102** | **409** | **0.469 ms** | **2.143 ms** |

Hot experts remain in `FP8`/`NVFP4` (`21.09 dB` heavy-tail SQNR vs. `15.70 dB` MXFP4 in `RESULTS.md`), warm experts reside in `NVFP4`/`MXFP4`, and cold tail experts store in **2/3-bit** (via `weight_quant.py` AWQ/GPTQ/HQQ) — delivering **1.78–3.20×** lower transfer latency per miss *plus* absorbing much more of the Zipf tail. When a cold expert warms up, compare **serve-degraded-then-upgrade** vs. **block-for-master-upgrade**.

- **Key Literature:** `NVFP4` (`arXiv:2509.25149`), `MixFP4` (`arXiv:2605.31035`), `Niko1221/Strata`, `JustVugg/colibri`, `FareedKhan-dev/kimi-k3-in-c`, `drumih/turbo-fieldfare`, `FlashML-org/FreeToken`.

### Module Composition

- Composes Wave-1 [`moe_prefetch.py`](../../src/inference_frontier/moe_prefetch.py) (`LookaheadConfig`, `generate_bursty_moe_trace`, `generate_multilayer_moe_trace`, `simulate_router_lookahead`) and [`weight_quant.py`](../../src/inference_frontier/weight_quant.py) (`quantize_awq`, `quantize_gptq`, `quantize_hqq`, `compute_error_metrics`) with core [`moe_tiering.py`](../../src/inference_frontier/moe_tiering.py) (`TierConfig`, `generate_zipf_moe_trace`) and [`nvfp4.py`](../../src/inference_frontier/nvfp4.py) (`quantize_nvfp4`, `quantize_mxfp4`, `quantize_mixfp4`).
- Optional real-trace replay hook via Wave-1 [`traces.py`](../../src/inference_frontier/traces.py) (`replay_moe_tiering`).

### CPU-Verifiable Experiment Design

- **Inputs:** Stationary Zipf($\alpha=1.25$, 384 experts, top-6, 400 tokens), topic-shifting Zipf (`topic_shift_at=200`), and `generate_bursty_moe_trace` / `generate_multilayer_moe_trace`; synthetic heavy-tailed `(64, 64)` bank of 384 expert matrices for **activation-weighted SQNR**.
- **Baselines:** Uniform `FP8` LFU (`139.72 tok/s` in `RESULTS.md`); uniform `NVFP4` LFU; fixed-precision `moe_prefetch.simulate_router_lookahead`.
- **Ablations:** (a) Dynamic precision with lookahead accuracy $\rho=0$; (b) lookahead without dynamic precision; (c) `FP8/NVFP4/HQQ-2b` vs. `NVFP4/MXFP4/AWQ-3b`; (d) **degraded-first vs. wait-for-upgrade**; (e) dual-precision NVMe storage overhead (`~1.31×` SSD check).
- **Metrics:** Effective `tok/s`, GPU/RAM/NVMe byte-hit rate, PCIe/NVMe GB transferred, `p95` step latency, **activation-weighted expert SQNR (dB)**, NVMe storage multiplier, and prefetch hit/waste rate.
- **Pass/Fail Criterion:** (1) Byte-conservation & disjointness invariants on every step; (2) hybrid `FP8(top-16)/NVFP4/2.5b` achieves **≥ 2.0× effective `tok/s`** vs. uniform `FP8` LFU on Zipf($\alpha=1.25$) with **activation-weighted SQNR ≥ 19 dB**; (3) lookahead beats reactive prefetch on `topic_shift_at=200` for $\rho \ge 0.75$.

### GPU/TPU Validation Step

Measure real `DirectIO`/`mmap` NVMe tail latency, Triton mixed-precision grouped MoE GEMV kernel switching overhead, and perplexity/MMLU impact of 2/3-bit cold experts on **RTX A6000 (48 GB)** or consumer `12 GB + NVMe` (`colibri`/`Strata`/`FreeToken`), noting [`FREE_COMPUTE_PLAYBOOK.md`](../FREE_COMPUTE_PLAYBOOK.md).

### Expected Impact & Key Failure Modes

- **Expected Impact *(Hypothesis / Analytical Estimate — NOT measured)*:** On offloaded 700B+ MoEs (`consumer_rtx_12gb_nvme` or single rented small GPU), effective `tok/s` could climb **~2.5–4×** with proportional `$/1M` savings.
- **Failure Modes / Risks:** (1) Dual-copy NVMe storage bloat (~`1.31×`); (2) mispredicted lookahead burns PCIe slack (remember `RESULTS.md`: reactive prefetch lost to LFU at `126.7` vs. `139.7 tok/s`); (3) kernel-launch fragmentation across precision buckets; (4) outlier-heavy cold experts at 2–2.5 bit causing rare quality spikes.

---

## Idea 5 — `CacheBlend` HKVD + FP8 KV + Queue-Aware SLO Admission Control

- **Target Wave-2 Module:** `src/inference_frontier/cacheblend_slo.py`
- **Recommended Priority Rank:** **5** *(cleanly couples Wave-1 `kv_blend` + `slo_scheduler` + `kv_transfer`)*
- **Effort Estimate:** Low–Medium (~1 day)

### Hypothesis & First-Order Math

Exact prefix caching misses reordered RAG chunks. Wave-1 built `CacheBlend` HKVD (`kv_blend.py`), SLO admission scheduling (`slo_scheduler.py`), and KV transfer (`kv_transfer.py`) independently. **Coupling them unlocks a critical I/O-vs-compute regime flip!**

$$\text{TTFT}_{\text{CB}}(r, q) \approx t_{\text{queue}}(q) + \max\!\left(\frac{\text{KV}_{\text{bytes}}(\text{fmt})}{\text{BW}_{\text{tier}}},\; r \cdot t_{\text{prefill}}(L)\right)$$

**Analytical check (16K context, `full_prefill = 512 ms` at `32 tok/ms`, NVMe tier at `7 GB/s`):**

| Stored Chunk Format | 16K KV Size | DRAM Read @ 200 GB/s | NVMe Read @ 7 GB/s | `r=15%` Overlap Time (NVMe) | Speedup vs. Full Prefill (512 ms) |
|---|---:|---:|---:|---:|---:|
| `GQA-FP16` | 4.09 GB | 20.47 ms | **584.8 ms** | 584.8 ms *(I/O-bound!)* | **0.88× (SLOWER!)** |
| `GQA-FP8` | 2.05 GB | 10.23 ms | 292.4 ms | 292.4 ms *(I/O-bound!)* | 1.75× |
| `MLA-FP8` | **0.26 GB** | **1.28 ms** | **36.6 ms** | **76.8 ms** *(recompute-bound!)* | **6.67×** |

*Crucial insight:* Tuning the HKVD recompute fraction $r(q)$ does **nothing** for `GQA-FP16` over NVMe (SSD read already dominates full prefill!). Only once chunk caches use **`MLA-FP8`** (or DRAM/fast RDMA) does prefill flip **recompute-bound**, allowing queue-aware SLO admission to dial $r(q) \in [r_{\min}, r_{\max}]$ (`25% -> 15% -> 10% -> 5%`) under burst spikes — and emit an explicit `slo_degraded` flag or shed when $r_{\min}$ still breaches `TTFT_SLO`.

- **Key Literature:** `CacheBlend` (`arXiv:2405.16444`, EuroSys 2025), `LMCache` (`LMCache/LMCache`), `Mooncake` (`kvcache-ai/Mooncake`).

### Module Composition

- Composes Wave-1 [`kv_blend.py`](../../src/inference_frontier/kv_blend.py) (`TinyRAGTransformer`, `realign_rope`, `compute_kv_deviation`, `run_blend_strategy`, `make_synthetic_rag_inputs`), [`slo_scheduler.py`](../../src/inference_frontier/slo_scheduler.py) (`SLORequest`, `SchedulerConfig`, `simulate_slo_scheduling`, `generate_bursty_workload`), [`kv_transfer.py`](../../src/inference_frontier/kv_transfer.py) (`simulate_kv_transfer`), and [`kv_lowbit.py`](../../src/inference_frontier/kv_lowbit.py) (`quantize_fp8_kv`).
- Reuses [`pd_scheduler.py`](../../src/inference_frontier/pd_scheduler.py) `RadixPrefixCache` for exact prefix hits before invoking non-prefix chunk blending.

### CPU-Verifiable Experiment Design

- **Inputs:** `kv_blend.make_synthetic_rag_inputs` (`4` reordered 128-tok chunks, `seq=512`) with FP8-quantized cached chunk KVs vs. FP16; bursty RAG queue trace (`slo_scheduler.generate_bursty_workload`, 128 reqs, 80% chunk reuse, 1×–4× Poisson spikes, DRAM vs. NVMe tier).
- **Baselines:** Full recompute; naive stitching (`r=0%`); static `CacheBlend` (`r=25%`, `r=15%`, FP16 chunks).
- **Ablations:** (a) `GQA-FP16` vs. `GQA-FP8` vs. `MLA-FP8` on DRAM (`200 GB/s`) & NVMe (`7 GB/s`); (b) adaptive $r(q)$ vs. static $r=15\%$; (c) **Spearman rank correlation of HKVD scores on FP8 vs. FP16 cached KVs** (does FP8 noise mask true deviation tokens?); (d) gradual layer filtering vs. layer-0-only selection.
- **Metrics:** Output cosine sim & L2 error, HKVD Spearman correlation (FP8 vs. FP16), `TTFT p50/p99`, SLO goodput (%), skipped prefill FLOPs (%), `$/1M` prefill tokens, and `degraded_count`.
- **Pass/Fail Criterion:** (1) `r=15–25%` cuts L2 error **≥ 50% vs. `r=0%`**; (2) on NVMe burst trace, `MLA-FP8 + r(q)` beats `GQA-FP16 CacheBlend` by **≥ 2× `TTFT p99`** and strictly beats static `r=25%` on SLO goodput; (3) flags if FP8 noise pushes HKVD Spearman **< 0.85** (triggering FP16 norm/score metadata fallback).

### GPU/TPU Validation Step

Integrate into `LMCache` + `vLLM` on **RTX A6000** / **H200** with HotpotQA / multi-doc synthesis: measure **non-contiguous scatter/gather recompute kernel overhead**, real NVMe/GDS latency, and downstream QA F1 vs. $r(q)$.

### Expected Impact & Key Failure Modes

- **Expected Impact *(Hypothesis / Analytical Estimate — NOT measured)*:** On RAG/multi-doc agent workloads with high non-prefix chunk reuse, `CacheBlend + MLA-FP8 + r(q)` could skip **~75–90% of redundant prefill FLOPs** (`~4–7×` prefill compute cost reduction once I/O is off the critical path).
- **Failure Modes / Risks:** (1) Scattered partial recompute loses dense FlashAttention efficiency; (2) FP8 noise corrupts HKVD token ranking; (3) silent quality drop if $r(q)$ stays pinned at $r_{\min}$ without `slo_degraded` alerting/error budget; (4) missing `realign_rope` invalidates moved chunks.

---

## Idea 6 — Entropy- & Head-Importance-Guided Dynamic KV Bitwidth Allocator

- **Target Wave-2 Module:** `src/inference_frontier/entropy_kv_quant.py`
- **Recommended Priority Rank:** **7**
- **Effort Estimate:** Medium (~1–1.5 days — *reduced by reusing Wave-1 `kv_lowbit.py`!*)

### Hypothesis & First-Order Math

Uniform KV bitwidth (`FP8` or `NVFP4`) overspends bits on diffuse local heads and risks breaking sharp retrieval/sink heads. Assign per-KV-head-group bitwidths from a hardware-aligned menu `{FP8 (8b), NVFP4 (4.5b), KIVI-2b (2.5b, g=64)}` using **attention entropy $H_{\ell,h} = -\sum_j p_j \log p_j$** and **heavy-hitter importance $I_{\ell,h}$** (Ada-KV output-error intuition, `arXiv:2407.11550`), keeping `num_sinks` tokens in `FP16` and protecting **pre-RoPE keys** (or decoupled `k_r` in MLA) (`arXiv:2402.02750`, `arXiv:2607.08032`):

| Allocation Policy (8 KV heads) | Avg Bits/Elem *(excl. ~0.05 bpe sink)* | vs. `BF16` | vs. `FP8` |
|---|---:|---:|---:|
| Uniform `BF16` | 16.000 bpe | 1.00× | 0.50× |
| Uniform `FP8` | 8.000 bpe | 2.00× | 1.00× |
| `2 FP8 + 2 NVFP4 + 4 KIVI-2b(g=64)` | **4.375 bpe** | **3.66×** | **1.83×** |
| `1 FP8 + 3 NVFP4 + 4 KIVI-2b(g=64)` | **3.938 bpe** | **4.06×** | **2.03×** |
| `2 FP8 + 6 KIVI-2b(g=64)` | **3.875 bpe** | **4.13×** | **2.06×** |

- **Key Literature:** `KIVI` (`arXiv:2402.02750`), `Ada-KV` (`arXiv:2407.11550`), `Adaptive KV-Cache Quantization` (`arXiv:2604.04722`), `Rate-Distortion Memory Compaction` (`arXiv:2607.08032`), `StreamingLLM` (`arXiv:2309.17453`).

### Module Composition

- Composes Wave-1 [`kv_lowbit.py`](../../src/inference_frontier/kv_lowbit.py) (`quantize_fp8_kv`, `quantize_groupwise_asymmetric`, `make_rademacher_signs`), [`nvfp4.py`](../../src/inference_frontier/nvfp4.py) (`quantize_nvfp4`), [`kv_eviction.py`](../../src/inference_frontier/kv_eviction.py) (`_reduce_token_scores`), and [`mla_kv.py`](../../src/inference_frontier/mla_kv.py) (decoupled `k_r` safety check).
- **Important:** Reuse `kv_lowbit.quantize_groupwise_asymmetric` directly (per-channel K / per-token V) — do **not** create a duplicate KIVI quantizer.

### CPU-Verifiable Experiment Design

- **Inputs:** Synthetic 8-head KV trace (`head_dim=64`, `seq=512`, `num_sinks=4`): 2 sharp retrieval heads + 2 entity heads + 4 diffuse heads, with channel-wise K outliers, token-wise V outliers, and RoPE applied.
- **Baselines:** Uniform `BF16`, uniform `FP8`, uniform `NVFP4`, uniform `KIVI-2b (g=64)`, and random head assignment at matched `4.375 bpe`.
- **Ablations:** (a) Entropy-guided vs. random at equal bpe; (b) **pre-RoPE vs. post-RoPE** K quantization; (c) per-channel K / per-token V vs. swapped axes; (d) sinks in FP16 vs. quantized; (e) optional Rademacher rotation (`kv_lowbit.make_rademacher_signs`) vs. asymmetric KIVI on outlier heads.
- **Metrics:** Exact avg bpe (**including scales/zeros/sink metadata**), needle-head cosine sim & logit error, mean output cosine sim, cross-entropy proxy drift, and KV-read BW cut.
- **Pass/Fail Criterion:** (1) At matched `≤ 4.5 bpe`, entropy-guided beats uniform `NVFP4` and random assignment on needle-head cosine sim (**≥ 0.995**) and L2 error; (2) pre-RoPE K beats post-RoPE under RoPE; (3) per-channel K / per-token V beats swapped axes on outlier-injected tensors.

### GPU/TPU Validation Step

Profile 3-pool head-grouped mixed-precision paged decode kernels (Triton/TileLang) on **RTX A6000** / **H200** / **B200** checking tensor-core alignment, wave quantization, and RULER / Needle-in-a-Haystack / GSM8K-CoT accuracy (and dynamic head-role switching).

### Expected Impact & Key Failure Modes

- **Expected Impact *(Hypothesis / Analytical Estimate — NOT measured)*:** Estimated **~1.8–2.1× smaller KV footprint & read bytes vs. uniform `FP8`** (**~3.7–4.1× vs. `BF16`**), lifting long-context KV-bound concurrency ~1.8–2×.
- **Failure Modes / Risks:** (1) Mid-generation head-role shifts can leave a newly active retrieval head in 2-bit; (2) GQA sharing forces scoring at **KV-head-group** level; (3) managing 3 bitwidth pools fragments memory and complicates kernels at short context.

---

## Idea 7 — Disaggregated Prefill-Precision / Decode-Precision Asymmetry & Draft Matching

- **Target Wave-2 Module:** `src/inference_frontier/pd_precision_asymmetry.py`
- **Recommended Priority Rank:** **6**
- **Effort Estimate:** Low–Medium (~1 day)

### Hypothesis & First-Order Math

Disaggregated P/D separates **compute-bound prefill** from **memory-bandwidth-bound decode** (`hw_sim.py`, `llama3_70b`, `B=16`, `seq=8192`):

| Hardware | Precision | Prefill Regime | TTFT (KV Xfer) | Decode Regime | TPOT | Decode tok/s | KV Size |
|---|---|---|---:|---|---:|---:|---:|
| `gb200_nvl72_gpu` | `bf16` | `compute_bound` | 14,799.4 ms (47.7 ms) | `memory_bound` | 28.77 ms | 556.1 | 42.95 GB |
| `gb200_nvl72_gpu` | `fp8` | `compute_bound` | 7,399.7 ms (23.9 ms) | `memory_bound` | 14.39 ms | 1,112.1 | 21.47 GB |
| `gb200_nvl72_gpu` | `fp4` | `compute_bound` | **3,699.8 ms (11.9 ms)** | `memory_bound` | **7.88 ms** | **2,029.7** | **10.74 GB** |
| `h200` *(no native FP4)* | `fp8` | `compute_bound` | 16,819.4 ms (47.7 ms) | `memory_bound` | 23.98 ms | 667.3 | 21.47 GB |
| `h200` *(no native FP4)* | `fp4` | `compute_bound` | 16,795.6 ms (23.9 ms) | `memory_bound` | **13.14 ms** | **1,217.8** | **10.74 GB** |

Two asymmetric levers emerge:
1. **Compute-matched heterogeneous pairing** (`Splitwise`, `arXiv:2311.18677`, extended to Blackwell FP4): `GB200` native FP4 cuts prefill TTFT `2.0×` vs. `FP8` and **`4.5×` vs. `H200`**, while `H200` **weight-only FP4 decode** jumps **`1.82×`** (`667 -> 1,218 tok/s`) without native FP4 Tensor Cores! Pairing `(hw_P, prec_P, prec_KV_wire, hw_D, prec_D)` optimizes `TFLOPS/$` on P and `GB/s/$` on D independently.
2. **Lossless quantized-draft speculation:** Running `DFlash`/`EAGLE-3` drafters in `NVFP4`/`MXFP4`/`INT4` against `FP8`/`BF16` target verification **preserves exact target marginals** via `exact_speculative_verify`; break-even requires $\frac{\tau(B, \alpha - \Delta\alpha)}{1 + c_d'} > \frac{\tau(B, \alpha)}{1 + c_d}$.

- **Key Literature:** `Splitwise` (`arXiv:2311.18677`), `DistServe` (`arXiv:2401.09670`), `NVFP4` (`arXiv:2509.25149`), `MixFP4` (`arXiv:2605.31035`), `DFlash` (`arXiv:2602.06036`).

### Module Composition

- Composes Wave-1 [`cost_model.py`](../../src/inference_frontier/cost_model.py) (`HardwareCostMeta`, `estimate_token_cost`), [`weight_quant.py`](../../src/inference_frontier/weight_quant.py) (weight-only INT4/3b decode proxy), and [`spec_compare.py`](../../src/inference_frontier/spec_compare.py) with core [`hw_sim.py`](../../src/inference_frontier/hw_sim.py), [`nvfp4.py`](../../src/inference_frontier/nvfp4.py), and [`dflash_spec.py`](../../src/inference_frontier/dflash_spec.py) (`DFlashBlockDrafter`, `exact_speculative_verify`).

### CPU-Verifiable Experiment Design

- **Inputs:** Phase grid `{bf16, fp8, nvfp4, mxfp4}` × `(gb200, h200, mi355x)` for `L3-70B` and `DSv4.1-763B` (`B ∈ {4, 16, 32}`, `seq ∈ {4K, 8K, 32K}`); tiny 2-layer PyTorch P->KV->D mismatch test with heavy-tailed outliers; `DFlashBlockDrafter` with quantized FP32 / `NVFP4` / `MXFP4` weights verified against FP32 target.
- **Baselines:** Symmetric `(BF16, BF16)` and `(FP8, FP8)` on homogeneous GPUs.
- **Ablations:** `(FP4-P, FP8-KV, FP4-D)` vs. `(FP8-P, FP8-KV, FP4-D)` vs. `(FP4-P, FP4-KV, FP8-D)`; `NVFP4` vs. `MXFP4` outlier amplification across P->D; hourly price ratio sweep $c_{\text{GB200}}/c_{\text{H200}} \in [1.0, 2.5]$.
- **Metrics:** `$/1M` tokens (P + D + wire), `TTFT`/`TPOT`, cross-phase decode logit cosine sim / L2 error, draft $\Delta\alpha$, and Monte Carlo TV distance.
- **Pass/Fail Criterion:** (1) Emits clean analytical Pareto frontier across $c_{\text{GB200}}/c_{\text{H200}}$; (2) flags any phase combo with logit cosine sim `< 0.99`; (3) verifies quantized `DFlashBlockDrafter` holds **TV ≤ 0.01** and computes exact $\Delta\alpha$ break-even $c_d'/c_d$.

### GPU/TPU Validation Step

Test on burst **RTX PRO 6000 Blackwell (`sm_120`)** / **B200** (native FP4 prefill) + **H200 / A100** (weight-only FP4 decode via `llm-d` / `Dynamo` / `NIXL`), measuring fused epilogue requant overhead and MMLU-Pro/GSM8K/LiveCodeBench deltas.

### Expected Impact & Key Failure Modes

- **Expected Impact *(Hypothesis / Analytical Estimate — NOT measured)*:** Heterogeneous asymmetric precision could cut combined `$/1M` cost by **~20–45% vs. symmetric FP8 homogeneous clusters** when $c_{\text{GB200}}/c_{\text{H200}} \ge 1.5$.
- **Failure Modes / Risks:** (1) `NVFP4` global tensor scale `s_32` calibrated on prefill clips new decode outliers (use per-block/page dynamic scaling); (2) unfused P->KV requantization adds HBM round-trips; (3) dual weight checkpoints increase storage/ops; (4) tiny launch-bound drafters see marginal speedup from 4-bit weights.

---

## Idea 8 — Trace-Driven SLO-Goodput Autoscaler & Dynamic P:D Pool Rebalancer

- **Target Wave-2 Module:** `src/inference_frontier/pd_autoscaler.py`
- **Recommended Priority Rank:** **4** *(high fleet-cost leverage; directly reuses Wave-1 `slo_scheduler` + `traces`)*
- **Effort Estimate:** Medium (~1–1.5 days)

### Hypothesis & First-Order Math

Static `2P + 2D` splits (`pd_scheduler.py`) break under shifting ISL/OSL ratios! With `pd_scheduler.py` defaults ($\mu_P = 32$ uncached tok/ms/worker, $\mu_D \approx 0.741$ out tok/ms/worker at $B_{\text{eff}}=16$, 8-GPU cluster):

| Workload Regime | Uncached Prompt | Output Tokens | $P$ Load (ms) | $D$ Load (ms) | Ideal `P:D` Share (8 GPUs) |
|---|---:|---:|---:|---:|---:|
| RAG Cold `20K:200` (0% hit) | 20,000 | 200 | 625.0 | 270.0 | **69.8% P** (`5.6P : 2.4D`) |
| RAG Warm `20K:200` (50% hit) | 10,000 | 200 | 312.5 | 270.0 | **53.6% P** (`4.3P : 3.7D`) |
| Multi-turn Chat `2K:300` (50% hit) | 1,000 | 300 | 31.2 | 405.0 | **7.2% P** (`0.6P : 7.4D`) |
| Reasoning `4K:2K` (75% hit) | 1,000 | 2,000 | 31.2 | 2,700.0 | **1.1% P** (`0.1P : 7.9D`) |

A sliding-horizon MPC / EWMA controller maximizes **SLO-Goodput per Dollar**:
$$G_{\$} = \frac{\text{Requests completing with } (\text{TTFT} \le T_{\text{TTFT}} \;\land\; \text{TPOT} \le T_{\text{TPOT}})}{\int_0^T (n_P(t) c_P + n_D(t) c_D)\,dt}$$
explicitly modeling **drain time, live KV migration, and cold radix-cache loss** on `P -> D` flips, plus optional **hybrid colocated-overflow ("latency shifting")** (`TaiChi`, `arXiv:2508.01989`; two-pool cost theory, `arXiv:2603.21354`).

- **Key Literature:** `DistServe` (`arXiv:2401.09670`), `Splitwise` (`arXiv:2311.18677`), `TaiChi` (`arXiv:2508.01989`), `Workload-Router-Pool Architecture` (`arXiv:2603.21354`), `ai-dynamo/dynamo`, `llm-d/llm-d`.

### Module Composition

- Composes Wave-1 [`traces.py`](../../src/inference_frontier/traces.py) (`TraceRecord`, `load_trace`, `generate_bursty_trace`, `replay_pd_serving`), [`slo_scheduler.py`](../../src/inference_frontier/slo_scheduler.py) (`SLORequest`, `SchedulerConfig`, `simulate_slo_scheduling`), [`cost_model.py`](../../src/inference_frontier/cost_model.py), and optionally Rank 2 `paged_mla_pd.py` / Wave-1 [`kv_transfer.py`](../../src/inference_frontier/kv_transfer.py).
- Wraps [`pd_scheduler.py`](../../src/inference_frontier/pd_scheduler.py) (`RadixPrefixCache`) with worker role state transitions (`P -> draining -> D`, `D -> draining -> P`).

### CPU-Verifiable Experiment Design

- **Inputs:** 4-phase diurnal + agentic trace (1,000 reqs: Cold RAG -> Multi-turn Agent -> Long Reasoning -> Low-traffic trough) generated with `traces.generate_bursty_trace` (plus optional `--trace` CSV/JSONL replay).
- **Baselines:** Static `2P:6D`, `4P:4D`, `6P:2D`; colocated RR (8 GPUs); oracle hindsight per-phase split; naive zero-hysteresis autoscaler.
- **Ablations:** (a) Cold radix-cache eviction loss on `P -> D` flips vs. host-DRAM cache persistence; (b) cooldown `{1s, 5s, 20s}`; (c) strict P/D vs. hybrid colocated-overflow; (d) elastic fleet scaling $N(t) \in [N_{\min}, N_{\max}]$ during trough.
- **Metrics:** **SLO-Goodput/$**, joint SLO attainment (%), `TTFT/TPOT p99`, GPU-seconds spent draining/idle, flip count, and post-flip radix hit dip.
- **Pass/Fail Criterion:** (1) Beats every static split by **≥ 15% SLO-Goodput/$**; (2) drain/cache-loss modeling beats naive zero-hysteresis flipping (fewer flips, higher actual goodput/$); (3) zero stuck/dropped requests post-drain.

### GPU/TPU Validation Step

Replay real BurstGPT / ShareGPT traces on `llm-d` / `ai-dynamo/dynamo` (small 4–8× GPU burst cluster), measuring real live KV migration latency, pod warm-start / weight copy time, and control-loop scrape lag.

### Expected Impact & Key Failure Modes

- **Expected Impact *(Hypothesis / Analytical Estimate — NOT measured)*:** Dynamic P:D rebalancing + elastic scaling could lift **SLO-Goodput/$ by ~20–50%** vs. static splits on bursty multi-phase traffic (directionally aligned with `arXiv:2603.21354`, provisional preprint).
- **Failure Modes / Risks:** (1) **Cascading overload spiral** when flipping a warm P worker drops its radix cache (persist radix state in DRAM/`LMCache`/Mooncake Store); (2) **control lag vs. 50 ms microbursts** (pair with hybrid overflow); (3) unpredictable reasoning output lengths $\hat{L}_D$ cause decode under-provisioning.

---

## Idea 9 — Joint DSA/NSA Sparse Token Budget + KIVI 2-Bit Compression with Recall Guardrails

- **Target Wave-2 Module:** `src/inference_frontier/sparse_kivi_kv.py`
- **Recommended Priority Rank:** **8**
- **Effort Estimate:** Low–Medium (~1 day — *reduced because Wave-1 `sparse_attn.py` & `kv_lowbit.py` already exist!*)

### Hypothesis & First-Order Math

Compounding `DSA`/`NSA` (`arXiv:2512.02556`, `arXiv:2502.11089`) with `KIVI-2b` (`arXiv:2402.02750`, `2.5 bpe` at `g=64`) requires **separating capacity savings from read-bandwidth savings**:
- `KIVI-2b` cuts **both** HBM capacity and read BW (~`6.4×` vs. FP16, excl. residual $R$).
- `DSA`/`NSA` cuts **decode KV read BW** by $L/k$, **NOT HBM capacity** (unless cold pages are offloaded!).

**Analytical 64K-context table** (`80` layers, `8` KV heads, `d=128`, excl. residual $R$ & indexer scan):

| Sparse Top-$k$ | Storage Format | HBM Capacity (64K seq) | KV Read/Step | Compound BW Cut vs. Full FP16 |
|---:|---|---:|---:|---:|
| 65,536 *(dense)* | `FP16` | 21.47 GB (1.00×) | 21.4748 GB | 1.0× |
| 65,536 *(dense)* | `KIVI-2b (g=64)` | **3.36 GB (6.40×)** | 3.3554 GB | 6.4× |
| 4,096 *(6.25%)* | `FP16` | 21.47 GB (1.00×) | 1.3422 GB | 16.0× |
| 4,096 *(6.25%)* | `KIVI-2b (g=64)` | **3.36 GB (6.40×)** | **0.2097 GB** | **102.4×** |
| 2,048 *(3.13%)* | `KIVI-2b (g=64)` | **3.36 GB (6.40×)** | **0.1049 GB** | **204.8×** |
| 1,024 *(1.56%)* | `KIVI-2b (g=64)` | **3.36 GB (6.40×)** | **0.0524 GB** | **409.6×** |

Actual step read is $B_{\text{step}} = L \cdot d_{\text{idx}} b_{\text{idx}} + k \cdot d_{\text{kv}} b_{\text{kv}} + R \cdot d_{\text{kv}} \cdot 2$ — **the indexer scan stays linear in $L$**! Because noisy/low-rank indexers wreck context-intensive extraction (`arXiv:2604.08426`), add a **two-stage recall guardrail**: monitor attention-mass coverage / indexer entropy and **adaptively widen $k$** (`1024 -> 2048 -> 4096`) when a query looks diffuse!

- **Key Literature:** `DeepSeek-V3.2 DSA` (`arXiv:2512.02556`), `DeepSeek NSA` (`arXiv:2502.11089`), `KIVI` (`arXiv:2402.02750`), `KV Cache Offloading for Context-Intensive Tasks` (`arXiv:2604.08426`), `FlashMLA` (`deepseek-ai/FlashMLA`).

### Module Composition

- Composes Wave-1 [`sparse_attn.py`](../../src/inference_frontier/sparse_attn.py) (`LightningIndexer`, `nsa_sparse_attention`, `dsa_lightning_indexer_attention`, `DecodeCostSpec`, `evaluate_sparse_methods`) and [`kv_lowbit.py`](../../src/inference_frontier/kv_lowbit.py) (`quantize_groupwise_asymmetric`, `quantize_fp8_kv`), plus [`mla_kv.py`](../../src/inference_frontier/mla_kv.py) (decoupled `k_r` protection) and [`hw_sim.py`](../../src/inference_frontier/hw_sim.py).

### CPU-Verifiable Experiment Design

- **Inputs:** Long synthetic haystack (`seq=2048` CPU fast, `8192` analytical cost), `head_dim=64`: (a) 1–4 sparse needles; (b) **32-fact dense extraction query** (`arXiv:2604.08426` proxy).
- **Baselines:** Dense `FP16`; dense `KIVI-2b`; sparse `DSA-FP16`; static `DSA + KIVI-2b` (no guardrail).
- **Ablations:** (a) `LightningIndexer` precision `{FP16, FP8, 4-bit, 2-bit}`; (b) fixed $k \in \{64, 128, 256, 512\}$ vs. entropy/coverage-triggered widening; (c) residual window $R \in \{0, 32, 64\}$; (d) `GQA` vs. `MLA` stacked.
- **Metrics:** Exact **Recall@k**, 32-fact extraction recall, output cosine sim & L2 error, **separate capacity GB vs. read-BW GB/step (incl. indexer + $R$)**, and adaptive-$k$ trigger rate (%).
- **Pass/Fail Criterion:** (1) Asserts `capacity_saving == quant_saving` (never `sparsity * quant`); (2) `DSA + KIVI-2b + 4-bit indexer` yields **≥ 15× net read-BW cut** and **≥ 5× capacity cut** vs. dense FP16 at **Recall@k ≥ 0.90** on sparse needles; (3) adaptive guardrail lifts 32-fact recall by **≥ +0.15** over fixed tight $k$.

### GPU/TPU Validation Step

Benchmark fused **block-sparse** NSA gather + KIVI-2b dequant Triton/TileLang kernels on **RTX A6000** / **H200** / **B200** (random single-token gathers kill coalesced HBM BW!), validated on RULER / Text2JSON / LongBench.

### Expected Impact & Key Failure Modes

- **Expected Impact *(Hypothesis / Analytical Estimate — NOT measured)*:** Compound `KIVI-2b` (~5–6× net capacity) × `DSA/NSA` (~10–16× net BW after indexer scan & block coalescing) could yield **~50–100× KV read-BW cut** at 64K–1M context, keeping long-context decode weight-bound.
- **Failure Modes / Risks:** (1) Uncoalesced single-token gathers erode HBM efficiency (use 16/64-token NSA blocks); (2) noisy 2-bit indexer silently collapses dense extraction recall (`arXiv:2604.08426`); (3) linear-$L$ indexer scan dominates at extreme $L/k$; (4) KIVI per-channel K requires FP16 flush buffer.

---

## Idea 10 — Edge-to-Cloud Cost-Optimal Cascade & Speculative Escalation Router

- **Target Wave-2 Module:** `src/inference_frontier/edge_cloud_cascade.py`
- **Recommended Priority Rank:** **10** *(high practical interest; ready to parallelize after Ranks 1 & 6)*
- **Effort Estimate:** Medium (~1.5 days)

### Hypothesis & First-Order Math

Sending every turn to cloud `GB200`/`H200` wastes money on easy turns, while naive edge-cloud speculative decoding loses latency on high-RTT WANs (`arXiv:2606.25091`). A unified router selects among **three paths** per turn:
- **Path 0 (Edge-Only):** `M4 Max 128GB` / `RTX A6000` / `RTX 12GB` answers easy or `privacy_local_only` turns at $c_{\text{edge}}$ (zero cloud egress).
- **Path 1 (Quality-Gated Cascade):** Escalates uncertain turns w.p. $p_{\text{esc}}$ (entropy/margin or typed-decision gate like `laya-mlx`), paying **duplicated prefill + egress**:
  $$\mathbb{E}[\$/\text{req}] = C_{\text{edge}} + p_{\text{esc}} \cdot \big(C_{\text{cloud\_prefill}} + C_{\text{cloud\_decode}} + C_{\text{egress}}\big)$$
- **Path 2 (Lossless Edge-Draft / Cloud-Verify `DSD`):** Small edge SLM (`0.6–1.7B`, $t_d \approx 2\text{ ms}$) drafts $K$ tokens over WAN (`arXiv:2604.20919`, `arXiv:2606.25091`), with non-overlapped single-client break-even $\text{RTT}^* = \tau(K, \alpha) t_{\text{AR}} - (K t_d + t_v)$.

**Verified analytical check exposing a crucial hardware mismatch** (illustrative cloud `t_AR=20 ms`, `t_v=22 ms`):

| Edge Drafter Speed $t_d$ | $\alpha$ | $K$ | $\tau$ | Break-Even $\text{RTT}^*$ (vs. Cloud AR) | Co-located SD Ceiling ($\tau t_{\text{AR}} - t_v$) | Verdict |
|---:|---:|---:|---:|---:|---:|---|
| `2.0 ms` *(~1.5B SLM)* | 0.70 | 4 | 2.77 | **25.5 ms** | 33.5 ms | Viable on LAN/regional |
| `2.0 ms` *(~1.5B SLM)* | 0.80 | 4 | 3.36 | **37.2 ms** | 45.2 ms | Viable on metro WAN |
| `2.0 ms` *(~1.5B SLM)* | 0.85 | 6 | 4.53 | **56.6 ms** | 68.6 ms | Viable on wide WAN |
| `12.0 ms` *(~32B local)* | 0.80 | 4 | 3.36 | **−2.8 ms** | 45.2 ms | **NEVER beats AR -> use Path 0/1!** |

Even above single-user $\text{RTT}^*$, `arXiv:2606.25091` Prop. 9 shows **multi-tenant server capacity** still expands by $(1 + K t_d / t_v)\times$ when cross-client draft compute moves to edges.

- **Key Literature:** `Where Edge-Cloud Speculative Decoding Actually Pays Off` (`arXiv:2606.25091`), `DiP-SD` (`arXiv:2604.20919`), `RouteLLM` (`arXiv:2406.18665`), `End-Edge-Cloud Split Computing` (`arXiv:2612.10434`), `mizorewww/laya-mlx`, `drumih/turbo-fieldfare`, `jundot/omlx`.

### Module Composition

- Composes Wave-1 [`edge_planner.py`](../../src/inference_frontier/edge_planner.py) (`plan_edge_deployment`, `build_edge_matrix`, `recommend_configs`), [`cost_model.py`](../../src/inference_frontier/cost_model.py) (`estimate_token_cost`), and [`spec_compare.py`](../../src/inference_frontier/spec_compare.py) with core [`hw_sim.py`](../../src/inference_frontier/hw_sim.py), [`dflash_spec.py`](../../src/inference_frontier/dflash_spec.py) (`exact_speculative_verify`), and [`pd_scheduler.py`](../../src/inference_frontier/pd_scheduler.py) (`Request`).

### CPU-Verifiable Experiment Design

- **Inputs:** 500 synthetic multi-turn requests (50% easy, 30% medium, 20% hard; 10% `privacy_local_only`), RTT in `{5, 20, 45, 80, 150} ms`, cloud:edge cost ratio `{5, 10, 30, 100}`.
- **Baselines:** Cloud-only AR; Edge-only; Always-DSD; RouteLLM-style static cascade ignoring RTT & duplicated prefill.
- **Ablations:** (a) Drop duplicated-prefill escalation penalty; (b) `32B` (`t_d=12 ms`) vs. `1.5B` (`t_d=2 ms`) in Path 2; (c) multi-tenant cloud-saturation sweep (Prop. 9); (d) miscalibrated confidence gate (AUC < 0.70).
- **Metrics:** Total `$/1M` tokens (cloud + egress + amortized edge), quality retention `Δq`, `TTFT/TPOT p99`, $\text{RTT}^*$ boundary accuracy, clients/GPU, and privacy compliance (100% hard check).
- **Pass/Fail Criterion:** (1) Pareto-dominates Cloud-only, Edge-only, and Always-DSD across `RTT ∈ [5, 150] ms`; (2) disables Path 2 whenever `RTT > RTT*` or `RTT* <= 0`; (3) **0% cloud leakage** on `privacy_local_only=True`; (4) explicitly exposes quality collapse under miscalibration.

### GPU/TPU Validation Step

Pair local **RTX A6000** (`sm_86`) or MacBook `M4 Max` (`omlx` / `laya-mlx` / `turbo-fieldfare`) with a remote H200/B200 vLLM/SGLang node using `tc netem` RTT injection (`5–150 ms`): measure framing/TLS jitter, migration state consistency, and MT-Bench/GSM8K/coding retention.

### Expected Impact & Key Failure Modes

- **Expected Impact *(Hypothesis / Analytical Estimate — NOT measured)*:** When 50–65% of turns are edge-solvable, Path 0/1 cascading could cut **cloud GPU spend by ~40–65%** at ≤ 1–2% target quality drop (consistent with `RouteLLM`, `arXiv:2406.18665`, net of duplicated-prefill penalty). Path 2 aids multi-tenant capacity on low/medium RTT with small edge drafters.
- **Failure Modes / Risks:** (1) Overconfident SLM entropy misses subtle code/math errors (needs conformal calibration); (2) duplicated long-context prefill on mid-turn escalations; (3) WAN jitter erodes narrow `RTT*` margins; (4) multi-turn state drift across local Turn 1 -> cloud Turn 2.

---

## Notable Cross-Module Interactions & Compositional Pitfalls

Six non-obvious interactions span the Wave-1/Wave-2 stack and deserve explicit integration tests:

1. **`MLA-FP8` flips `CacheBlend` from NVMe I/O-bound to recompute-bound (Ideas 2 ↔ 5, `kv_blend` ↔ `kv_transfer`):**
   On 16K context over 7 GB/s NVMe, `GQA-FP16` CacheBlend (`584.8 ms` fetch) is **0.88× slower than full prefill (`512 ms`)** at *any* HKVD ratio `r`. `MLA-FP8` drops fetch to `36.6 ms`, flipping the bottleneck to recompute (`76.8 ms`, `6.67×`) so queue-aware `r(q)` finally pays off.
2. **Quantization noise vs. token-saliency ranking (Ideas 2/6/9 ↔ 5, `kv_lowbit` ↔ `kv_blend` / `sparse_attn`):**
   Both HKVD deviation (`kv_blend`) and `LightningIndexer` (`sparse_attn`) depend on ranking fidelity. Wave-2 tests must assert **Spearman rank correlation / Recall@k against FP16**, not just average MSE/L2.
3. **RoPE smearing forces pre-RoPE or decoupled `k_r` protection (Ideas 2 ↔ 6 ↔ 9):**
   `KIVI-2b` per-channel K quantization and `FP8` compression break positional logits if applied post-RoPE. Keeping MLA's tiny decoupled `k_r` (`64/576 ≈ 11%` of latent dims) in `FP16`/`BF16` safeguards all three modules at once.
4. **MoE sparsity couples speculative block size to expert-miss latency (Ideas 1 ↔ 4 ↔ 7, `spec_compare` ↔ `moe_prefetch`):**
   Sparse MoEs delay dense compute saturation yet cause **active-expert union blowup** when verifying $B_d+1$ tokens per stream — directly amplifying PCIe/NVMe misses in offloaded MoE tiering. Adaptive `B_d` must incorporate active-expert miss cost.
5. **Lossless rejection sampling decouples draft precision from target quality (Ideas 1 ↔ 7 ↔ 10):**
   Running `DFlash`/`EAGLE-3`/edge drafters in `NVFP4`/`MXFP4` or 1.5B weights stays **100% distribution-exact** under `exact_speculative_verify`; non-lossless paths (original Medusa typical acceptance, Mode A cascade escalation) must carry explicit `Δq` gates.
6. **Recurrent state breaks naive radix prefix slicing (Ideas 2/8 ↔ 3, `hybrid_attn` ↔ `paged_kv` / `pd_scheduler`):**
   Gated DeltaNet state $S_t$ cannot be truncated to an earlier token $t'<t$ like KV pages. Prefix reuse needs periodic state snapshots, and `P -> D` worker flips in `pd_autoscaler.py` must persist warm radix/state caches in host DRAM/Mooncake Store to avoid cascading cold-start spirals.

---

## Prioritized Wave-2 Execution Matrix

*(All Wave-1 dependencies already exist on disk; Wave-2 workers should import them rather than duplicate logic.)*

| Rank | Target Module (`src/inference_frontier/...`) | Idea | Wave-1 + Core Reuse | Batch / Parallelism | Effort | Key Risk | Core CPU Verification Hook | Headline Cost Lever *(Hypothesis)* |
|---:|---|---|---|---|---|---|---|---|
| **1** | `adaptive_spec_router.py` | #1 Adaptive Spec Switcher | `spec_compare`, `dflash_online`, `cost_model`, `dflash_spec`, `hw_sim` | **Batch 2A (Immediate)** | 0.5–1 d | Draft VRAM; CUDA-graph buckets; MoE union | ≤ 1.05× oracle cost; TV ≤ 0.01; 0% high-$B$ slowdown | ~15–35% lower `$/1M` tok vs. static SD policy |
| **2** | `paged_mla_pd.py` | #2 Stacked MLA+FP8+Paged Radix P/D | `paged_kv`, `kv_transfer`, `kv_lowbit`, `mla_kv`, `cost_model` | **Batch 2A (Immediate)** | 1 d | `k_r` FP8 loss; doorbell overhead | Page invariant + `16×` bytes + cosine ≥ 0.995 | ~15–16× KV byte cut + 1.2–1.8× pipelined TTFT on GQA/100GbE |
| **3** | `dynamic_precision_moe.py` | #4 Lookahead + LFU + Dynamic-Precision MoE | `moe_prefetch`, `moe_tiering`, `weight_quant`, `nvfp4`, `traces` | **Batch 2A (Immediate)** | 1–1.5 d | Dual-weight SSD bloat; prefetch waste | ≥ 2.0× tok/s vs. FP8 LFU; SQNR ≥ 19 dB | ~2.5–4× effective tok/s on offloaded 700B+ MoE |
| **4** | `pd_autoscaler.py` | #8 SLO-Goodput Autoscaler & P:D Rebalancer | `slo_scheduler`, `pd_scheduler`, `traces`, `cost_model`, `kv_transfer` | **Batch 2A (Immediate)** *(opt. Rank 2)* | 1–1.5 d | Cold-cache thrash on `P -> D` flips | ≥ +15% Goodput/$ vs. static splits; 0 stuck reqs | ~20–50% higher SLO-Goodput/$ on diurnal/mixed traces |
| **5** | `cacheblend_slo.py` | #5 CacheBlend HKVD + FP8 KV + SLO Admission | `kv_blend`, `slo_scheduler`, `kv_transfer`, `kv_lowbit`, `pd_scheduler` | **Batch 2A (Immediate)** *(or post Rank 2)* | 1 d | Gather scatter cost; FP8 masks HKVD | ≥ 50% L2 drop vs. `r=0%`; Spearman ≥ 0.85 | ~4–7× lower prefill compute on RAG non-prefix reuse |
| **6** | `pd_precision_asymmetry.py` | #7 Disagg P/D Precision Asymmetry & Draft Match | `cost_model`, `hw_sim`, `nvfp4`, `weight_quant`, `dflash_spec`, `spec_compare` | **Batch 2B** *(independent)* | 1 d | Scale drift across P->D; requant latency | Pareto curve over $c_{\text{GB200}}/c_{\text{H200}}$; TV ≤ 0.01 | ~20–45% cost cut via FP4-P / weight-only FP4-D pairing |
| **7** | `entropy_kv_quant.py` | #6 Entropy- & Head-Guided Dynamic KV Bitwidth | `kv_lowbit`, `kv_eviction`, `mla_kv`, `nvfp4` | **Batch 2B** *(independent)* | 1–1.5 d | Role shift mid-gen; GQA group clash | ≤ 4.5 bpe beats uniform NVFP4; needle cos ≥ 0.995 | ~1.8–2.1× KV compression vs. FP8 (~3.7–4.1× vs. BF16) |
| **8** | `sparse_kivi_kv.py` | #9 Joint DSA/NSA Sparse + KIVI-2b + Guardrails | `sparse_attn`, `kv_lowbit`, `kv_eviction`, `mla_kv`, `hw_sim` | **Batch 2B** *(independent)* | 1 d | Uncoalesced gather; noisy 2-bit indexer | Recall@k ≥ 0.90; exact cap vs. BW accounting | ~5–6× capacity + ~10–16× sparse read BW cut (compound) |
| **9** | `hybrid_cache_budget.py` | #3 Hybrid Gated DeltaNet + MLA + H2O Allocator | `hybrid_attn`, `mla_kv`, `kv_eviction`, `kv_lowbit`, `edge_planner` | **Batch 2B** *(independent)* | 1–1.5 d | FP8 state drift; prefix snapshot cost | Non-uniform beats uniform on multi-key recall | ~3.9–6.0× state cut vs. all-MLA (5:1 hybrid, 4K–128K) |
| **10** | `edge_cloud_cascade.py` | #10 Edge-to-Cloud Cascade & Split-SD Router | `edge_planner`, `cost_model`, `spec_compare`, `dflash_spec`, `pd_scheduler` | **Batch 2B** *(best after Ranks 1 & 6)* | 1.5 d | Overconfident SLM; dup prefill on escalations | Pareto dominates baselines; 0% privacy leak | ~40–65% cloud spend cut (Mode A) + DSD where RTT < RTT* |

**Note on parallelism:** Because Wave-1 already landed all 14 shared primitives (`spec_compare`, `dflash_online`, `paged_kv`, `kv_transfer`, `kv_lowbit`, `moe_prefetch`, `weight_quant`, `kv_blend`, `slo_scheduler`, `sparse_attn`, `hybrid_attn`, `traces`, `cost_model`, `edge_planner`), **Ranks 1–9 are mutually independent** and can be fanned out in full parallel across Wave-2 workers (with Rank 10 optionally consuming final helper curves from Ranks 1 and 6).
