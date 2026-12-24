# Joint DSA/NSA Sparse Token Budget + KIVI 2-Bit Compression with Recall Guardrails

Reference module: [`src/inference_frontier/sparse_kivi_kv.py`](../../src/inference_frontier/sparse_kivi_kv.py)  
Unit tests: [`tests/test_sparse_kivi_kv.py`](../../tests/test_sparse_kivi_kv.py)  
Wave-2 Idea: Idea 9 (Priority Rank 8) in [`docs/research/inference_innovations.md`](inference_innovations.md)

## 1. Motivation & Compositional Architecture

Combining sparse token selection (`DSA` / `NSA`) with low-bit KV compression (`KIVI-2/4`) requires **strictly separating capacity savings from read-bandwidth savings**:

- **Quantization (`KIVI-2b`, `g=64`)** reduces *both* resident HBM capacity and decode bytes read per selected token (`6.40x` vs. FP16 before FP16 sinks and residual window `R`).
- **Sparse selection (`DSA` / `NSA`)** reduces *only* decode KV bytes read per step (minus the linear-`L` indexer scan or compressed-block scan). It does **not** reduce resident HBM capacity because unselected tokens must remain resident for future decode steps.

The module composes five existing repository modules directly without duplicating logic:

| Dependency | Reused Primitives | Role in `sparse_kivi_kv` |
|---|---|---|
| [`sparse_attn.py`](../../src/inference_frontier/sparse_attn.py) | `LightningIndexer`, `dense_causal_attention`, `nsa_sparse_attention`, `make_synthetic_needle_task`, `DECODE_COST_SPECS` | MQA top-`k` selection, NSA block-sparse baseline, synthetic needle tasks, exact FP8 MLA/indexer byte specs (`656 B` / `132 B`) |
| [`kv_lowbit.py`](../../src/inference_frontier/kv_lowbit.py) | `quantize_groupwise_asymmetric`, `dequantize_groupwise_asymmetric`, `quantize_fp8_kv`, `dequantize_fp8_kv`, `kv_memory_breakdown` | KIVI-2/4 KV & INT4/INT2/FP8 indexer key quantization, exact bit-packed byte accounting |
| [`kv_eviction.py`](../../src/inference_frontier/kv_eviction.py) | `evict_kv_cache` | `sink_recent` protection index set & eviction baseline |
| [`mla_kv.py`](../../src/inference_frontier/mla_kv.py) | `apply_rope`, `MLAAttention` | Pre-RoPE vs. post-RoPE KIVI-2b smearing ablation & decoupled `k_r` FP16 protection |
| [`hw_sim.py`](../../src/inference_frontier/hw_sim.py) | `HARDWARE_PRESETS`, `MODEL_PRESETS`, `MEMORY_EFFICIENCY` | GB200 / H200 analytical capacity, bandwidth, and OOM simulation |

### Recall Guardrails (Pitfalls #2 and #3)

1. **Disjoint FP16 sinks + residual window `R`:** `top_k` selects from the KIVI-quantized middle pool `[num_sinks : L - R]`, while FP16 sinks (`4` tokens) and trailing residual `R` (`64` tokens) are retained *in addition* so `R` never starves distant needle selection. Step traffic obeys `B_step = L * b_idx + k_mid * b_kv_q + (sinks + R_eff) * b_fp16`.
2. **Two-stage adaptive-`k` guardrail (zero oracle leakage):** Evaluates normalized entropy `H_norm` and top-`k` coverage over z-scored indexer scores on the middle pool only. Stage 1 stays at `k_ladder[0]=64` when `H_norm <= 0.35` and `cov@64 >= 0.95`. Stage 2 widens along `(64, 128, 256, 512)` until `cov(k) >= 0.95` (or max ladder).
3. **RoPE & decoupled `k_r` protection:** Applies `apply_rope` *after* KIVI-2b dequantization in GQA mode (pre-RoPE K quantization) and keeps MLA's decoupled `k_r` (`64/576 = 11.1%` of dims in DeepSeek-V3.2; `16/144 = 11.1%` in our CPU MLA test) in FP16.

### Literature Referenced (from repository notes)

- `DeepSeek-V3.2 DSA` (`arXiv:2512.02556v1`, Dec 2025) — see [`sparse_attn.md`](sparse_attn.md)
- `DeepSeek NSA` (`arXiv:2502.11089v2`, Feb 2025) — see [`sparse_attn.md`](sparse_attn.md)
- `KIVI` (`arXiv:2402.02750v2`) — see [`kv_lowbit.md`](kv_lowbit.md)
- `KV Cache Offloading for Context-Intensive Tasks` (`arXiv:2604.08426`) — cited in [`inference_innovations.md`](inference_innovations.md)
- `FlashMLA` (`deepseek-ai/FlashMLA`) — cited in [`inference_innovations.md`](inference_innovations.md)

### CPU Proxy Caveats

- All PyTorch accuracy runs execute on CPU (`Python 3.12.16`, `PyTorch 2.16.0+cpu`, `OMP_NUM_THREADS=1`) on synthetic haystacks without trained checkpoints.
- The DSA `LightningIndexer` uses a deterministic Johnson-Lindenstrauss projection proxy (`d_head=64 -> d_index=64`), not a KL-warmed-up trained indexer.
- `dense_32fact` plants 32 mutually orthogonal unit-norm facts across `H_q=8` query heads (`4` facts/head, `SNR ≈ 4.0 sigma` against 2048 isotropic haystack keys in `R^64`) so facts are recoverable by dense FP16 attention (`tgt_mass = 0.623` on seed 0) yet defeat tight fixed `k=64` budgets.

## 2. Verbatim Benchmark Output

Command:

```bash
OMP_NUM_THREADS=1 PYTHONPATH=src .venv/bin/python -c \
  "from inference_frontier.sparse_kivi_kv import run_benchmark; print(run_benchmark())"
```

### 1. Real CPU PyTorch: Dense vs. Sparse vs. KIVI-2 vs. Joint Sparse+KIVI-2+Guardrails

Config: `L=2048`, `H_q=8`, `H_kv=1` (GQA-8), `d_head=64`, `d_index=64` (JL proxy), `g=64`, `sinks=4`, `R=64`, `k_ladder=(64,128,256,512)`, 5 seeds/cell (CPU, 1 thread).
Notes: For guarded methods, `top_k` selects from the KIVI-quantized middle pool while FP16 `sinks+R` are kept in addition (`Mean k = k_mid + sinks + R`), matching `B_step = L*b_idx + k*b_kv_q + (sinks+R)*b_fp16`. `Recall@k` measures fraction of dense FP16 head-mean top-64 recovered (for `dense_kivi2`, top-64 logit preservation). `Target Rec` is planted needle hit rate or 32-fact extraction recall. `Spearman` correlates dense FP16 head-mean logits vs. candidate indexer/quantized logits. `Trig%` is adaptive-k widening rate above `k_mid=64`.

| Task | Method | Mean k | KV b | Idx | R | Recall@k | Target Rec | Mass Rec | Spearman | Cos Sim | L2 Err | Trig% |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| single_needle | dense_fp16 | 2048.0 | 16 | none | 0 | 1.0000 | 1.00 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0% |
| single_needle | dense_kivi2_no_guard | 2048.0 | 2 | none | 0 | 0.6250 | 1.00 | 1.0000 | 0.9112 | 0.8979 | 0.3436 | 0% |
| single_needle | dsa_fp16_k64 | 64.0 | 16 | fp16 | 0 | 0.3344 | 1.00 | 0.8688 | 0.6128 | 0.9999 | 0.1064 | 0% |
| single_needle | dsa_kivi2_int4idx_no_guard | 64.0 | 2 | int4 | 0 | 0.3344 | 1.00 | 0.8686 | 0.6144 | 0.8982 | 0.4103 | 0% |
| single_needle | dsa_kivi2_int4idx_guarded | 324.0 | 2 | int4 | 64 | 0.6719 | 1.00 | 0.9186 | 0.6144 | 0.9080 | 0.3309 | 0% |
| single_needle | dsa_kivi2_int4idx_adaptive | 170.4 | 2 | int4 | 64 | 0.4531 | 1.00 | 0.8856 | 0.6144 | 0.9081 | 0.3522 | 20% |
| single_needle | nsa_fp16_k64 | 64.0 | 16 | nsa_cmp | 16 | 0.1500 | 0.20 | 0.2878 | 0.0895 | 0.3085 | 0.6625 | 0% |
| single_needle | dsa_kivi4_int4idx_adaptive | 170.4 | 4 | int4 | 64 | 0.4531 | 1.00 | 0.8856 | 0.6144 | 0.9959 | 0.1173 | 20% |
| single_needle | sink_recent_evict_k64 | 64.0 | 16 | none | 60 | 0.0875 | 0.00 | 0.1443 | 0.0309 | 0.1318 | 0.8108 | 0% |
| multi_needle | dense_fp16 | 2048.0 | 16 | none | 0 | 1.0000 | 1.00 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0% |
| multi_needle | dense_kivi2_no_guard | 2048.0 | 2 | none | 0 | 0.6531 | 1.00 | 1.0000 | 0.9115 | 0.9016 | 0.3376 | 0% |
| multi_needle | dsa_fp16_k64 | 64.0 | 16 | fp16 | 0 | 0.3312 | 0.25 | 0.3354 | 0.6608 | 0.3389 | 0.6177 | 0% |
| multi_needle | dsa_kivi2_int4idx_no_guard | 64.0 | 2 | int4 | 0 | 0.3375 | 0.20 | 0.3009 | 0.6599 | 0.2463 | 0.7299 | 0% |
| multi_needle | dsa_kivi2_int4idx_guarded | 324.0 | 2 | int4 | 64 | 0.7219 | 0.85 | 0.7981 | 0.6599 | 0.8036 | 0.4076 | 0% |
| multi_needle | dsa_kivi2_int4idx_adaptive | 285.6 | 2 | int4 | 64 | 0.6344 | 0.60 | 0.6160 | 0.6599 | 0.5893 | 0.5204 | 80% |
| multi_needle | nsa_fp16_k64 | 64.0 | 16 | nsa_cmp | 16 | 0.1594 | 0.05 | 0.1830 | 0.1009 | 0.1491 | 0.7701 | 0% |
| multi_needle | dsa_kivi4_int4idx_adaptive | 285.6 | 4 | int4 | 64 | 0.6344 | 0.60 | 0.6160 | 0.6599 | 0.6392 | 0.3702 | 80% |
| multi_needle | sink_recent_evict_k64 | 64.0 | 16 | none | 60 | 0.1219 | 0.00 | 0.1441 | 0.0357 | 0.0966 | 0.8168 | 0% |
| dense_32fact | dense_fp16 | 2048.0 | 16 | none | 0 | 1.0000 | 1.00 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0% |
| dense_32fact | dense_kivi2_no_guard | 2048.0 | 2 | none | 0 | 0.6062 | 1.00 | 1.0000 | 0.9122 | 0.7033 | 0.3232 | 0% |
| dense_32fact | dsa_fp16_k64 | 64.0 | 16 | fp16 | 0 | 0.1562 | 0.04 | 0.0830 | 0.6454 | 0.1653 | 0.4991 | 0% |
| dense_32fact | dsa_kivi2_int4idx_no_guard | 64.0 | 2 | int4 | 0 | 0.1531 | 0.04 | 0.0795 | 0.6448 | 0.1010 | 0.5576 | 0% |
| dense_32fact | dsa_kivi2_int4idx_guarded | 324.0 | 2 | int4 | 64 | 0.3688 | 0.24 | 0.2963 | 0.6448 | 0.3654 | 0.5092 | 0% |
| dense_32fact | dsa_kivi2_int4idx_adaptive | 528.8 | 2 | int4 | 64 | 0.5531 | 0.41 | 0.4667 | 0.6448 | 0.4822 | 0.4751 | 100% |
| dense_32fact | nsa_fp16_k64 | 64.0 | 16 | nsa_cmp | 16 | 0.0969 | 0.04 | 0.0467 | 0.0903 | 0.0765 | 0.5241 | 0% |
| dense_32fact | dsa_kivi4_int4idx_adaptive | 528.8 | 4 | int4 | 64 | 0.5531 | 0.41 | 0.4667 | 0.6448 | 0.6128 | 0.3242 | 100% |
| dense_32fact | sink_recent_evict_k64 | 64.0 | 16 | none | 60 | 0.0625 | 0.00 | 0.0197 | 0.0419 | -0.0008 | 0.4920 | 0% |

### 2. Ablation: LightningIndexer Key Precision (`L=2048`, `k=128`, KIVI-2b + `sinks=4, R=64`)

| Task | Idx Prec | Idx B/tok/L (d=128) | Recall@k | Target Rec | Spearman vs FP16-idx | Spearman vs Dense | Cos Sim |
|---|---|---:|---:|---:|---:|---:|---:|
| multi_needle | fp16 | 256 | 0.4406 | 0.50 | 1.0000 | 0.6608 | 0.5149 |
| multi_needle | fp8 | 132 | 0.4422 | 0.55 | 0.9995 | 0.6607 | 0.5625 |
| multi_needle | int4 | 72 | 0.4453 | 0.50 | 0.9971 | 0.6599 | 0.5142 |
| multi_needle | int2 | 40 | 0.4391 | 0.45 | 0.9516 | 0.6348 | 0.4745 |
| dense_32fact | fp16 | 256 | 0.2531 | 0.11 | 1.0000 | 0.6454 | 0.2131 |
| dense_32fact | fp8 | 132 | 0.2531 | 0.11 | 0.9998 | 0.6452 | 0.2108 |
| dense_32fact | int4 | 72 | 0.2516 | 0.10 | 0.9979 | 0.6448 | 0.2020 |
| dense_32fact | int2 | 40 | 0.2469 | 0.09 | 0.9545 | 0.6206 | 0.2318 |

### 3. Ablation: FP16 Residual Window `R` (`multi_needle`, `L=2048`, `k=128`, `sinks=4`, KIVI-2b + INT4 idx)

| Task | R | Sinks | Eff. bpe | Recall@k | Target Rec | Spearman | Cos Sim | L2 Err |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| multi_needle | 0 | 4 | 2.724 | 0.4016 | 0.50 | 0.6599 | 0.5160 | 0.5607 |
| multi_needle | 32 | 4 | 2.830 | 0.4266 | 0.50 | 0.6599 | 0.5148 | 0.5591 |
| multi_needle | 64 | 4 | 3.146 | 0.4453 | 0.50 | 0.6599 | 0.5142 | 0.5575 |

### 4. Ablation: RoPE Smearing (GQA pre- vs. post-RoPE) & MLA Decoupled `k_r` Protection (`L=1024`)

| Arch | Mode | B/tok/L | Comp vs FP16 | Cos Sim | Spearman | L2 Err | Max Logit Err |
|---|---|---:|---:|---:|---:|---:|---:|
| gqa_rope_d64 | fp16_ref | 256.0 | 1.00x | 1.0000 | 1.0000 | 0.0000 | 0.0000 |
| gqa_rope_d64 | post_rope_kivi2_R0 | 40.0 | 6.40x | 0.9190 | 0.9681 | 2.8448 | 6.4533 |
| gqa_rope_d64 | pre_rope_kivi2_R0 | 40.0 | 6.40x | 0.9208 | 0.9984 | 2.7357 | 1.6680 |
| gqa_rope_d64 | pre_rope_kivi2_sinks4_R64 | 60.7 | 4.22x | 1.0000 | 0.9985 | 0.0057 | 1.4466 |
| mla_r128_kr16 | mla_fp16_ref | 288.0 | 1.00x | 1.0000 | 1.0000 | 0.0000 | 0.0000 |
| mla_r128_kr16 | mla_kivi2_quant_kr | 48.0 | 6.00x | 0.9399 | 0.9261 | 0.0251 | 0.2838 |
| mla_r128_kr16 | mla_kivi2_protect_kr_fp16 | 72.0 | 4.00x | 0.9411 | 0.9509 | 0.0251 | 0.2282 |
| mla_r128_kr16 | mla_dsa128_kivi2_protect_kr | 99.0 | 2.91x | 0.2059 | 0.9558 | 0.2660 | 0.2485 |

### 5. Analytical Capacity vs. Read-BW Simulation (GB200 / H200) — analytical simulation, not hardware measurement

Uses `hw_sim.HARDWARE_PRESETS` (`GB200`: 8000 GB/s peak, 6400 GB/s eff.; `H200`: 4800 GB/s peak, 3840 GB/s eff. at `MEMORY_EFFICIENCY=0.80`). `Main GB` excludes auxiliary indexer/compressed blocks (`Cap Main` = quant-only saving, never `sparsity * quant`). `Read GB` includes selected quantized KV + FP16 sinks/residual + linear-L indexer/compressed scan (excludes weights, compute, launch overhead, and random-gather coalescing penalties). `*` = resident total cache exceeds single-GPU HBM.

#### Llama-3 70B GQA-8 (80L, H_kv=8, d=128, FP16=4096 B/tok/L, d_idx=128)

| Context | Method | Main GB | Aux GB | Total GB | Cap Main | Cap Tot | Read GB | Idx/Cmp GB | Net BW Cut | Naive Q*L/k | GB200 ms | H200 ms |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8K | dense_fp16 | 2.684 | 0.000 | 2.684 | 1.00x | 1.00x | 2.684 | 0.000 | 1.00x | 1.0x | 0.419 | 0.699 |
| 8K | dense_kivi2_g64_R0 | 0.419 | 0.000 | 0.419 | 6.40x | 6.40x | 0.419 | 0.000 | 6.40x | 6.4x | 0.066 | 0.109 |
| 8K | dense_kivi2_g64_R64_s4 | 0.447 | 0.000 | 0.447 | 6.01x | 6.01x | 0.456 | 0.000 | 5.88x | 6.0x | 0.071 | 0.119 |
| 8K | dsa_fp16_k2048_fp8idx | 2.684 | 0.087 | 2.771 | 1.00x | 0.97x | 0.758 | 0.087 | 3.54x | 4.0x | 0.118 | 0.197 |
| 8K | dsa_kivi2_k2048_R0_no_idx | 0.419 | 0.000 | 0.419 | 6.40x | 6.40x | 0.105 | 0.000 | 25.60x | 25.6x | 0.016 | 0.027 |
| 8K | dsa_kivi2_k2048_R64_s4_fp8idx | 0.447 | 0.087 | 0.533 | 6.01x | 5.04x | 0.234 | 0.087 | 11.49x | 22.6x | 0.037 | 0.061 |
| 8K | dsa_kivi2_k2048_R64_s4_int4idx | 0.447 | 0.047 | 0.494 | 6.01x | 5.44x | 0.194 | 0.047 | 13.81x | 22.6x | 0.030 | 0.051 |
| 8K | dsa_kivi2_k2048_R64_s4_int2idx | 0.447 | 0.026 | 0.473 | 6.01x | 5.68x | 0.173 | 0.026 | 15.48x | 22.6x | 0.027 | 0.045 |
| 8K | dsa_kivi4_k2048_R64_s4_int4idx | 0.778 | 0.047 | 0.825 | 3.45x | 3.25x | 0.279 | 0.047 | 9.64x | 13.0x | 0.044 | 0.073 |
| 8K | nsa_kivi2_b64_R64_s4 | 0.447 | 0.026 | 0.473 | 6.01x | 5.68x | 0.121 | 0.026 | 22.21x | 42.7x | 0.019 | 0.031 |
| 64K | dense_fp16 | 21.475 | 0.000 | 21.475 | 1.00x | 1.00x | 21.475 | 0.000 | 1.00x | 1.0x | 3.355 | 5.592 |
| 64K | dense_kivi2_g64_R0 | 3.355 | 0.000 | 3.355 | 6.40x | 6.40x | 3.355 | 0.000 | 6.40x | 6.4x | 0.524 | 0.874 |
| 64K | dense_kivi2_g64_R64_s4 | 3.383 | 0.000 | 3.383 | 6.35x | 6.35x | 3.392 | 0.000 | 6.33x | 6.3x | 0.530 | 0.883 |
| 64K | dsa_fp16_k2048_fp8idx | 21.475 | 0.692 | 22.167 | 1.00x | 0.97x | 1.363 | 0.692 | 15.75x | 32.0x | 0.213 | 0.355 |
| 64K | dsa_kivi2_k2048_R0_no_idx | 3.355 | 0.000 | 3.355 | 6.40x | 6.40x | 0.105 | 0.000 | 204.80x | 204.8x | 0.016 | 0.027 |
| 64K | dsa_kivi2_k2048_R64_s4_fp8idx | 3.383 | 0.692 | 4.075 | 6.35x | 5.27x | 0.839 | 0.692 | 25.60x | 191.2x | 0.131 | 0.218 |
| 64K | dsa_kivi2_k2048_R64_s4_int4idx | 3.383 | 0.377 | 3.760 | 6.35x | 5.71x | 0.524 | 0.377 | 40.96x | 191.2x | 0.082 | 0.137 |
| 64K | dsa_kivi2_k2048_R64_s4_int2idx | 3.383 | 0.210 | 3.592 | 6.35x | 5.98x | 0.357 | 0.210 | 60.23x | 191.2x | 0.056 | 0.093 |
| 64K | dsa_kivi4_k2048_R64_s4_int4idx | 6.063 | 0.377 | 6.440 | 3.54x | 3.33x | 0.608 | 0.377 | 35.31x | 106.7x | 0.095 | 0.158 |
| 64K | nsa_kivi2_b64_R64_s4 | 3.383 | 0.210 | 3.592 | 6.35x | 5.98x | 0.304 | 0.210 | 70.59x | 361.2x | 0.048 | 0.079 |
| 128K | dense_fp16 | 42.950 | 0.000 | 42.950 | 1.00x | 1.00x | 42.950 | 0.000 | 1.00x | 1.0x | 6.711 | 11.185 |
| 128K | dense_kivi2_g64_R0 | 6.711 | 0.000 | 6.711 | 6.40x | 6.40x | 6.711 | 0.000 | 6.40x | 6.4x | 1.049 | 1.748 |
| 128K | dense_kivi2_g64_R64_s4 | 6.738 | 0.000 | 6.738 | 6.37x | 6.37x | 6.748 | 0.000 | 6.36x | 6.4x | 1.054 | 1.757 |
| 128K | dsa_fp16_k2048_fp8idx | 42.950 | 1.384 | 44.334 | 1.00x | 0.97x | 2.055 | 1.384 | 20.90x | 64.0x | 0.321 | 0.535 |
| 128K | dsa_kivi2_k2048_R0_no_idx | 6.711 | 0.000 | 6.711 | 6.40x | 6.40x | 0.105 | 0.000 | 409.60x | 409.6x | 0.016 | 0.027 |
| 128K | dsa_kivi2_k2048_R64_s4_fp8idx | 6.738 | 1.384 | 8.122 | 6.37x | 5.29x | 1.531 | 1.384 | 28.05x | 384.0x | 0.239 | 0.399 |
| 128K | dsa_kivi2_k2048_R64_s4_int4idx | 6.738 | 0.755 | 7.493 | 6.37x | 5.73x | 0.902 | 0.755 | 47.63x | 384.0x | 0.141 | 0.235 |
| 128K | dsa_kivi2_k2048_R64_s4_int2idx | 6.738 | 0.419 | 7.157 | 6.37x | 6.00x | 0.566 | 0.419 | 75.85x | 384.0x | 0.088 | 0.147 |
| 128K | dsa_kivi4_k2048_R64_s4_int4idx | 12.103 | 0.755 | 12.858 | 3.55x | 3.34x | 0.986 | 0.755 | 43.57x | 213.8x | 0.154 | 0.257 |
| 128K | nsa_kivi2_b64_R64_s4 | 6.738 | 0.420 | 7.158 | 6.37x | 6.00x | 0.514 | 0.420 | 83.57x | 725.2x | 0.080 | 0.134 |
| 1M | dense_fp16 | 343.597 | 0.000 | 343.597* (OOM) | 1.00x | 1.00x | 343.597 | 0.000 | 1.00x | 1.0x | 53.687 | 89.478 |
| 1M | dense_kivi2_g64_R0 | 53.687 | 0.000 | 53.687 | 6.40x | 6.40x | 53.687 | 0.000 | 6.40x | 6.4x | 8.389 | 13.981 |
| 1M | dense_kivi2_g64_R64_s4 | 53.714 | 0.000 | 53.714 | 6.40x | 6.40x | 53.724 | 0.000 | 6.40x | 6.4x | 8.394 | 13.991 |
| 1M | dsa_fp16_k2048_fp8idx | 343.597 | 11.073 | 354.670* (OOM) | 1.00x | 0.97x | 11.744 | 11.073 | 29.26x | 512.0x | 1.835 | 3.058 |
| 1M | dsa_kivi2_k2048_R0_no_idx | 53.687 | 0.000 | 53.687 | 6.40x | 6.40x | 0.105 | 0.000 | 3276.80x | 3276.8x | 0.016 | 0.027 |
| 1M | dsa_kivi2_k2048_R64_s4_fp8idx | 53.714 | 11.073 | 64.787 | 6.40x | 5.30x | 11.220 | 11.073 | 30.62x | 3082.5x | 1.753 | 2.922 |
| 1M | dsa_kivi2_k2048_R64_s4_int4idx | 53.714 | 6.040 | 59.754 | 6.40x | 5.75x | 6.187 | 6.040 | 55.54x | 3082.5x | 0.967 | 1.611 |
| 1M | dsa_kivi2_k2048_R64_s4_int2idx | 53.714 | 3.355 | 57.070 | 6.40x | 6.02x | 3.502 | 3.355 | 98.11x | 3082.5x | 0.547 | 0.912 |
| 1M | dsa_kivi4_k2048_R64_s4_int4idx | 96.660 | 6.040 | 102.700 | 3.55x | 3.35x | 6.270 | 6.040 | 54.80x | 1713.0x | 0.980 | 1.633 |
| 1M | nsa_kivi2_b64_R64_s4 | 53.714 | 3.356 | 57.070 | 6.40x | 6.02x | 3.450 | 3.356 | 99.60x | 5822.5x | 0.539 | 0.898 |

#### DeepSeek-V3.2-class MLA (61L, c_kv=512 + FP16 k_r=64, FP16=1152 B/tok/L, d_idx=128)

| Context | Method | Main GB | Aux GB | Total GB | Cap Main | Cap Tot | Read GB | Idx/Cmp GB | Net BW Cut | Naive Q*L/k | GB200 ms | H200 ms |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8K | dense_fp16 | 0.576 | 0.000 | 0.576 | 1.00x | 1.00x | 0.576 | 0.000 | 1.00x | 1.0x | 0.090 | 0.150 |
| 8K | dense_kivi2_g64_R0 | 0.144 | 0.000 | 0.144 | 4.00x | 4.00x | 0.144 | 0.000 | 4.00x | 4.0x | 0.022 | 0.037 |
| 8K | dense_kivi2_g64_R64_s4 | 0.151 | 0.000 | 0.151 | 3.82x | 3.82x | 0.151 | 0.000 | 3.82x | 3.8x | 0.024 | 0.039 |
| 8K | dsa_fp16_k2048_fp8idx | 0.576 | 0.066 | 0.642 | 1.00x | 0.90x | 0.210 | 0.066 | 2.74x | 4.0x | 0.033 | 0.055 |
| 8K | dsa_kivi2_k2048_R0_no_idx | 0.144 | 0.000 | 0.144 | 4.00x | 4.00x | 0.036 | 0.000 | 16.00x | 16.0x | 0.006 | 0.009 |
| 8K | dsa_kivi2_k2048_R64_s4_fp8idx | 0.151 | 0.066 | 0.217 | 3.82x | 2.66x | 0.111 | 0.066 | 5.19x | 14.4x | 0.017 | 0.029 |
| 8K | dsa_kivi2_k2048_R64_s4_int4idx | 0.151 | 0.036 | 0.187 | 3.82x | 3.08x | 0.081 | 0.036 | 7.11x | 14.4x | 0.013 | 0.021 |
| 8K | dsa_kivi2_k2048_R64_s4_int2idx | 0.151 | 0.020 | 0.171 | 3.82x | 3.37x | 0.065 | 0.020 | 8.86x | 14.4x | 0.010 | 0.017 |
| 8K | dsa_kivi4_k2048_R64_s4_int4idx | 0.214 | 0.036 | 0.250 | 2.69x | 2.31x | 0.097 | 0.036 | 5.94x | 10.1x | 0.015 | 0.025 |
| 8K | nsa_kivi2_b64_R64_s4 | 0.151 | 0.009 | 0.160 | 3.82x | 3.61x | 0.036 | 0.009 | 16.00x | 27.2x | 0.006 | 0.009 |
| 64K | dense_fp16 | 4.605 | 0.000 | 4.605 | 1.00x | 1.00x | 4.605 | 0.000 | 1.00x | 1.0x | 0.720 | 1.199 |
| 64K | dense_kivi2_g64_R0 | 1.151 | 0.000 | 1.151 | 4.00x | 4.00x | 1.151 | 0.000 | 4.00x | 4.0x | 0.180 | 0.300 |
| 64K | dense_kivi2_g64_R64_s4 | 1.158 | 0.000 | 1.158 | 3.98x | 3.98x | 1.158 | 0.000 | 3.98x | 4.0x | 0.181 | 0.302 |
| 64K | dsa_fp16_k2048_fp8idx | 4.605 | 0.528 | 5.133 | 1.00x | 0.90x | 0.672 | 0.528 | 6.86x | 32.0x | 0.105 | 0.175 |
| 64K | dsa_kivi2_k2048_R0_no_idx | 1.151 | 0.000 | 1.151 | 4.00x | 4.00x | 0.036 | 0.000 | 128.00x | 128.0x | 0.006 | 0.009 |
| 64K | dsa_kivi2_k2048_R64_s4_fp8idx | 1.158 | 0.528 | 1.686 | 3.98x | 2.73x | 0.573 | 0.528 | 8.04x | 119.8x | 0.089 | 0.149 |
| 64K | dsa_kivi2_k2048_R64_s4_int4idx | 1.158 | 0.288 | 1.446 | 3.98x | 3.19x | 0.333 | 0.288 | 13.84x | 119.8x | 0.052 | 0.087 |
| 64K | dsa_kivi2_k2048_R64_s4_int2idx | 1.158 | 0.160 | 1.318 | 3.98x | 3.49x | 0.205 | 0.160 | 22.48x | 119.8x | 0.032 | 0.053 |
| 64K | dsa_kivi4_k2048_R64_s4_int4idx | 1.669 | 0.288 | 1.957 | 2.76x | 2.35x | 0.349 | 0.288 | 13.20x | 83.1x | 0.054 | 0.091 |
| 64K | nsa_kivi2_b64_R64_s4 | 1.158 | 0.072 | 1.230 | 3.98x | 3.74x | 0.099 | 0.072 | 46.55x | 226.2x | 0.015 | 0.026 |
| 128K | dense_fp16 | 9.211 | 0.000 | 9.211 | 1.00x | 1.00x | 9.211 | 0.000 | 1.00x | 1.0x | 1.439 | 2.399 |
| 128K | dense_kivi2_g64_R0 | 2.303 | 0.000 | 2.303 | 4.00x | 4.00x | 2.303 | 0.000 | 4.00x | 4.0x | 0.360 | 0.600 |
| 128K | dense_kivi2_g64_R64_s4 | 2.309 | 0.000 | 2.309 | 3.99x | 3.99x | 2.309 | 0.000 | 3.99x | 4.0x | 0.361 | 0.601 |
| 128K | dsa_fp16_k2048_fp8idx | 9.211 | 1.055 | 10.266 | 1.00x | 0.90x | 1.199 | 1.055 | 7.68x | 64.0x | 0.187 | 0.312 |
| 128K | dsa_kivi2_k2048_R0_no_idx | 2.303 | 0.000 | 2.303 | 4.00x | 4.00x | 0.036 | 0.000 | 256.00x | 256.0x | 0.006 | 0.009 |
| 128K | dsa_kivi2_k2048_R64_s4_fp8idx | 2.309 | 1.055 | 3.365 | 3.99x | 2.74x | 1.100 | 1.055 | 8.37x | 240.2x | 0.172 | 0.287 |
| 128K | dsa_kivi2_k2048_R64_s4_int4idx | 2.309 | 0.576 | 2.885 | 3.99x | 3.19x | 0.621 | 0.576 | 14.84x | 240.2x | 0.097 | 0.162 |
| 128K | dsa_kivi2_k2048_R64_s4_int2idx | 2.309 | 0.320 | 2.629 | 3.99x | 3.50x | 0.365 | 0.320 | 25.25x | 240.2x | 0.057 | 0.095 |
| 128K | dsa_kivi4_k2048_R64_s4_int4idx | 3.332 | 0.576 | 3.907 | 2.76x | 2.36x | 0.637 | 0.576 | 14.47x | 166.5x | 0.099 | 0.166 |
| 128K | nsa_kivi2_b64_R64_s4 | 2.309 | 0.144 | 2.453 | 3.99x | 3.75x | 0.171 | 0.144 | 53.89x | 453.8x | 0.027 | 0.045 |
| 1M | dense_fp16 | 73.686 | 0.000 | 73.686 | 1.00x | 1.00x | 73.686 | 0.000 | 1.00x | 1.0x | 11.513 | 19.189 |
| 1M | dense_kivi2_g64_R0 | 18.421 | 0.000 | 18.421 | 4.00x | 4.00x | 18.421 | 0.000 | 4.00x | 4.0x | 2.878 | 4.797 |
| 1M | dense_kivi2_g64_R64_s4 | 18.428 | 0.000 | 18.428 | 4.00x | 4.00x | 18.428 | 0.000 | 4.00x | 4.0x | 2.879 | 4.799 |
| 1M | dsa_fp16_k2048_fp8idx | 73.686 | 8.443 | 82.129 | 1.00x | 0.90x | 8.587 | 8.443 | 8.58x | 512.0x | 1.342 | 2.236 |
| 1M | dsa_kivi2_k2048_R0_no_idx | 18.421 | 0.000 | 18.421 | 4.00x | 4.00x | 0.036 | 0.000 | 2048.00x | 2048.0x | 0.006 | 0.009 |
| 1M | dsa_kivi2_k2048_R64_s4_fp8idx | 18.428 | 8.443 | 26.871 | 4.00x | 2.74x | 8.488 | 8.443 | 8.68x | 1926.8x | 1.326 | 2.210 |
| 1M | dsa_kivi2_k2048_R64_s4_int4idx | 18.428 | 4.605 | 23.033 | 4.00x | 3.20x | 4.650 | 4.605 | 15.85x | 1926.8x | 0.727 | 1.211 |
| 1M | dsa_kivi2_k2048_R64_s4_int2idx | 18.428 | 2.559 | 20.987 | 4.00x | 3.51x | 2.603 | 2.559 | 28.30x | 1926.8x | 0.407 | 0.678 |
| 1M | dsa_kivi4_k2048_R64_s4_int4idx | 26.614 | 4.605 | 31.220 | 2.77x | 2.36x | 4.666 | 4.605 | 15.79x | 1334.2x | 0.729 | 1.215 |
| 1M | nsa_kivi2_b64_R64_s4 | 18.428 | 1.151 | 19.579 | 4.00x | 3.76x | 1.178 | 1.151 | 62.53x | 3639.6x | 0.184 | 0.307 |

## 3. Key Findings & Idea 9 Pass/Fail Summary

1. **Capacity vs. BW separation (Criterion 1 — PASS):** On both Llama-3 70B GQA-8 and DeepSeek-V3.2 MLA across 64K–1M, `Main GB` is strictly invariant to sparse selection (`capacity_saving_main == quant_saving`, never `sparsity * quant`), and auxiliary indexer/compressed blocks make `Total GB` strictly larger than `dense_kivi2`. At 64K GQA-8, `dense_kivi2_g64_R0` matches Idea 9's exact `3.355 GB (6.40x)` and `dsa_kivi2_k2048_R0_no_idx` matches `0.105 GB (204.80x)`.
2. **Compound net BW cut & capacity (Criterion 2 — PASS at 64K–1M):** For Llama-3 70B GQA-8 with `dsa_kivi2_k2048_R64_s4_int4idx`, 64K hits `40.96x` net read-BW cut (vs. `191.2x` naive) and `5.71x` total capacity cut (`6.35x` main); 1M hits `55.54x` net BW cut (vs. `3082.5x` naive) and fits in `59.754 GB` (vs. `343.597 GB` FP16 OOM on both GB200 and H200). On `single_needle`, `Target Rec = 1.00` (`>= 0.90`). Note that fixed `k=2048` on `8K` represents `25%` of context (`13.81x` BW cut).
3. **Adaptive recall guardrail (Criterion 3 — PASS):** Without oracle leakage, the two-stage z-scored entropy/coverage gate triggers on only `20%` of `single_needle` queries (`Mean k = 170.4`, `Target Rec = 1.00`), `80%` of `multi_needle` (`Target Rec: 0.20 -> 0.60`, `+0.40`), and `100%` of `dense_32fact` (`Target Rec: 0.04 -> 0.41`, **`+0.37`**, exceeding the `+0.15` bar).
4. **Pitfall #2 (ranking noise vs. MSE):** `dense_kivi2_no_guard` keeps `Target Rec = 1.00` (reads all tokens) yet drops top-64 logit preservation (`Recall@64`) to `0.6062–0.6531` (`Spearman = 0.9112–0.9122`). On the `LightningIndexer` ablation, `int4` (`72 B/tok/L`) preserves `0.9971–0.9979` Spearman vs. FP16-idx; `int2` (`40 B/tok/L`) drops to `0.9516–0.9545` (`Target Rec` drops `0.50 -> 0.45` on `multi_needle`, `0.11 -> 0.09` on `dense_32fact`). On real heavy-tailed activations, `int2` risk is typically sharper (`arXiv:2604.08426`).
5. **Pitfall #3 (RoPE smearing & MLA `k_r` floor):** Quantizing post-RoPE keys (`post_rope_kivi2_R0`) jumps max logit error to `6.4533` (`Spearman = 0.9681`), whereas pre-RoPE KIVI-2b at the identical `40.0 B/tok/L (6.40x)` cuts max logit error `3.87x` to `1.6680` (`Spearman = 0.9984`). On MLA (`r=128, k_r=16`), keeping `k_r` in FP16 raises Spearman `0.9261 -> 0.9509` and cuts max logit error `0.2838 -> 0.2282`. Note that `mla_dsa128_kivi2_protect_kr` shows `0.2059` cosine sim only because the MLA test input `x` is uniform Gaussian noise without planted needles (`128/1024 = 12.5%` token retention).
6. **Indexer scan dominates 1M MLA:** On DeepSeek-V3.2 MLA at `1M`, KIVI-2b (`c_kv=160 B`) + FP16 `k_r` (`128 B`) = `288 B/tok/L`. The linear-`L` FP8 indexer (`132 B/tok/L`, `8.443 GB`) is `99.5%` of total decode read (`8.488 GB`, capping net BW cut at `8.68x`). Moving the indexer to `int4` (`72 B`) reaches `15.85x`, `int2` (`40 B`) reaches `28.30x`, and block-sparse `nsa_kivi2_b64_R64_s4` reaches `62.53x` (`1.178 GB`).

## 4. Limitations & GPU Validation Next Steps

- **Uncoalesced single-token gathers:** The analytical lower bound uses `MEMORY_EFFICIENCY=0.80` without gather coalescing penalties. Token-level DSA reads scatter across arbitrary quantized rows, eroding real HBM efficiency; GPU validation should benchmark fused block-sparse (`16/64`-token NSA/Quest page) gather + KIVI-2b dequant kernels on H200/B200.
- **No trained checkpoints:** Real validation requires trained KL-warmed-up indexers on RULER, Text2JSON, and LongBench (measuring `int4` vs. `int2` indexer collapse under real outlier distributions) plus streaming FP16 flush buffers for KIVI per-channel `K`.
