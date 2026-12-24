# Speculative Decoding Family Comparison: Analytical Roofline & Toy Check

> **Disclaimer:** Every latency, throughput, crossover batch size (`B*`), FLOPs/token, and `$/token` figure below is an **analytical simulation, not hardware measurement**, run on a 4-CPU VM with no GPU. Hardware specs (`COMPUTE_EFFICIENCY = 0.60`, `MEMORY_EFFICIENCY = 0.80`, HBM bandwidth, dense Tensor Core FLOPs) come from approximate published presets in [`src/inference_frontier/hw_sim.py`](../../src/inference_frontier/hw_sim.py). Acceptance parameters (`alpha_base`, `alpha_decay`, `match_prob`) are illustrative modeling assumptions, not measured target-checkpoint acceptance rates. Only the CPU toy Monte Carlo table executes live PyTorch sampling.

## 1. Technique Comparison Matrix

| Family | Key Mechanism | Training Needed | Serial Draft Passes | Context Conditioning | Verify Topology | Reported Paper / Repo Claims (own setup) |
| --- | --- | --- | ---: | --- | --- | --- |
| **Prompt Lookup / n-gram** ([Saxena, 2023](https://github.com/apoorvumang/prompt-lookup-decoding)) | String/n-gram match against prompt + history; zero draft weights | None (drop-in) | 0 (CPU scan) | Literal token history | Chain (`K` toks on hit) | README reports 2×–4× on input-grounded tasks; no quality loss |
| **Medusa** (Cai et al., 2024, [`arXiv:2401.10774`](https://arxiv.org/abs/2401.10774)) | Extra parallel decoding heads on backbone last hidden state + sparse tree attention | Heads only (Medusa-1) or joint w/ backbone (Medusa-2) | 1 (parallel heads) | Last target hidden state only (heads independent of each other) | Static sparse tree | Medusa-1 >2.2× lossless; Medusa-2 2.3–3.6× (often w/ typical acceptance) |
| **EAGLE-3** (Li et al., 2025, [`arXiv:2503.01840`](https://arxiv.org/abs/2503.01840)) | 1-layer AR draft model doing direct token prediction via multi-layer feature fusion ("training-time test") | Trained draft layer (scaled on target-aligned data) | `D` (depth, e.g. 6 for 70B) | Fused multi-layer target features + previously drafted tokens | Tree (48 toks / depth 6 for 70B; 50–60 for 8B/13B) | Up to 6.5× (~1.4× over EAGLE-2); 1.38× throughput at `B=64` in SGLang |
| **DFlash** (Chen et al., 2026, [`arXiv:2602.06036`](https://arxiv.org/abs/2602.06036), ICML 2026) | Lightweight parallel block-diffusion drafter (default 5 layers, block 16) with per-layer target KV injection | Trained block-diffusion drafter on target outputs | 1 (parallel block) | 5 target hidden layers injected into every draft layer's K/V | Linear block (`K=16`, `10` on Llama 3.1) | >6× lossless speedup; up to 2.5× higher speedup than EAGLE-3 (on H200 evals) |

*Note on comparability:* Paper/README speedups come from different target models, datasets, batch sizes, decoding temperatures, and serving stacks. They motivate structural modeling choices (draft layers, pass counts, tree/block sizes) and are **not** directly comparable to each other or to the uniform `llama3_70b` analytical sweep below.

## 2. Analytical Roofline Model & Verification Formulation

Implemented in [`src/inference_frontier/spec_compare.py`](../../src/inference_frontier/spec_compare.py), reusing [`hw_sim.py`](../../src/inference_frontier/hw_sim.py) (`estimate_roofline`, `HARDWARE_PRESETS`, `MODEL_PRESETS`, precision byte tables) and [`dflash_spec.py`](../../src/inference_frontier/dflash_spec.py) (`expected_accepted_length`, `exact_speculative_verify`).

- **Expected emitted tokens per step (`tau`):**
  For uniform acceptance `alpha`, `tau = (1 - alpha^(D+1)) / (1 - alpha)` (reusing `expected_accepted_length`). To reflect compounding uncertainty (and Medusa's lack of cross-head conditioning), position `pos` decays as `alpha_pos = alpha_base * alpha_decay^pos`, giving `tau_hit = 1 + sum_{k=1..D} prod_{j=0..k-1} alpha_j`. Retrieval methods blend with miss fallback: `tau = (1 - p_hit) * 1 + p_hit * tau_hit`.
- **Target verify roofline (`V = avg_verify_tokens` per sequence):**
  Weights and cached prefix KV are read once per step; `B * V` query tokens execute linear GEMMs (`2 * P_active * B * V`) and attention (`2 * L * B * V * (S + V) * d_model * tree_mask_factor`) plus `B * V * kv_bytes_per_tok` new KV writes. Setting `disagg_pd=True` isolates decode from colocated P/D contention.
- **Draft cost scaling:**
  Draft parameter counts are derived directly from `ModelSpec` (`vocab_size=128256` modeling constant): `ngram` = 0 B (CPU scan `0.02 + 0.008*B` ms on `general`), `medusa` = 4 residual+LM heads (`4.47 B`), `eagle3` = 1 decoder layer + 3-layer fusion + LM head (`2.11 B`, read across `6` serial passes with `0.03 ms` launch each), `dflash` = 5 layers + 5-layer context proj + shared LM head (`5.67 B`, read once in `1` parallel pass).
- **Lossless toy checks:**
  Reuses `dflash_spec.exact_speculative_verify` for chains (Leviathan et al., 2023, [`arXiv:2211.17192`](https://arxiv.org/abs/2211.17192)) and adds `exact_tree_verify_step` (SpecInfer-style sequential residual rejection over `b=3` draft branches at a tree node, preserving exact target marginals with closed-form node accept probability `1 - prod(1 - beta_m)`).

## 3. Executed Output (`run_benchmark()`)

Command run on CPU-only VM (`OMP_NUM_THREADS=1`, single-threaded PyTorch):
```bash
OMP_NUM_THREADS=1 PYTHONPATH=src .venv/bin/python -c "from inference_frontier.spec_compare import run_benchmark; print(run_benchmark())"
```

## Speculative Decoding Family Comparison

> **Disclaimer:** Every throughput, latency, crossover, and cost number below is an **analytical simulation, not hardware measurement**, derived from approximate published hardware/model specs in `hw_sim.py` (`COMPUTE_EFFICIENCY=0.60`, `MEMORY_EFFICIENCY=0.80`) and illustrative acceptance-rate assumptions. Only the final table reports an executed CPU toy Monte Carlo verification check.

### 1. Modeled Family Presets & Expected `tau` (`llama3_70b`, `vocab=128256`)

| Method | Family | Draft Passes | Layers | Depth | Verify Draft Toks | Draft Params (B) | Gen `alpha` / `p_hit` | Gen `tau` | Grd `tau` | Citation |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | --- |
| `none` | autoregressive | 0 | 0 | 0 | 0 | 0.00 | - | 1.00 | 1.00 | Standard decode |
| `ngram` | n-gram / lookup | 0 | 0 | 5 | 5 | 0.00 | 0.58 (x0.92/pos), p=0.12 | 1.14 | 3.74 | Saxena (2023) |
| `medusa` | parallel heads | 1 | 0 | 4 | 24 | 4.47 | 0.68 (x0.84/pos), p=1.00 | 2.33 | 2.64 | arXiv:2401.10774 |
| `eagle3` | serial AR tree | 6 | 1 | 6 | 48 | 2.11 | 0.85 (x0.96/pos), p=1.00 | 3.99 | 4.67 | arXiv:2503.01840 |
| `dflash` | block diffusion | 1 | 5 | 16 | 16 | 5.67 | 0.80 (x0.96/pos), p=1.00 | 3.76 | 4.75 | arXiv:2602.06036 |

### Batch Sweep — `llama3_70b` FP8, `seq_len=2048`, `general` on H200 SXM (analytical simulation; ridge=309.2 FLOPs/byte)

| B | AR (ms) | `ngram` | `medusa` | `eagle3` | `dflash` | Optimal | Best `$/tok` vs AR |
| ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| 1 | 18.47 | 1.13x (M) | 2.19x (M) | 3.36x (M) | 3.47x (M) | `dflash` | 0.29x |
| 4 | 18.73 | 1.13x (M) | 2.19x (M) | 2.74x (C) | 3.47x (M) | `dflash` | 0.29x |
| 16 | 19.78 | 1.13x (M) | 0.93x (C) | 0.80x (C) | 2.09x (C) | `dflash` | 0.48x |
| 32 | 21.18 | 1.12x (M) | 0.50x (C) | 0.43x (C) | 1.12x (C) | `dflash` | 0.89x |
| 64 | 23.98 | 1.11x (M) | 0.29x (C) | 0.24x (C) | 0.64x (C) | `ngram` | 0.90x |
| 128 | 29.57 | 1.10x (M) | 0.18x (C) | 0.15x (C) | 0.39x (C) | `ngram` | 0.91x |

### Batch Sweep — `llama3_70b` FP8, `seq_len=2048`, `general` on GB200/B200 (1 GPU) (analytical simulation; ridge=421.9 FLOPs/byte)

| B | AR (ms) | `ngram` | `medusa` | `eagle3` | `dflash` | Optimal | Best `$/tok` vs AR |
| ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| 1 | 11.08 | 1.13x (M) | 2.19x (M) | 3.34x (M) | 3.47x (M) | `dflash` | 0.29x |
| 4 | 11.24 | 1.13x (M) | 2.19x (M) | 3.35x (M) | 3.47x (M) | `dflash` | 0.29x |
| 16 | 11.87 | 1.12x (M) | 1.25x (C) | 1.07x (C) | 2.85x (C) | `dflash` | 0.35x |
| 32 | 12.71 | 1.11x (M) | 0.68x (C) | 0.59x (C) | 1.53x (C) | `dflash` | 0.65x |
| 64 | 14.39 | 1.09x (M) | 0.39x (C) | 0.33x (C) | 0.87x (C) | `ngram` | 0.91x |
| 128 | 17.74 | 1.07x (M) | 0.24x (C) | 0.21x (C) | 0.53x (C) | `ngram` | 0.93x |

### Grounded Workload Sweep — `llama3_70b` FP8, `seq_len=2048`, `grounded` on H200 SXM (analytical simulation)

| B | AR (ms) | `ngram` | `medusa` | `eagle3` | `dflash` | Optimal | Best `$/tok` vs AR |
| ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| 1 | 18.47 | 3.73x (M) | 2.48x (M) | 3.93x (M) | 4.39x (M) | `dflash` | 0.23x |
| 4 | 18.73 | 3.72x (M) | 2.48x (M) | 3.20x (C) | 4.40x (M) | `dflash` | 0.23x |
| 16 | 19.78 | 3.70x (M) | 1.05x (C) | 0.93x (C) | 2.65x (C) | `ngram` | 0.27x |
| 32 | 21.18 | 2.98x (C) | 0.57x (C) | 0.50x (C) | 1.42x (C) | `ngram` | 0.34x |
| 64 | 23.98 | 1.69x (C) | 0.32x (C) | 0.29x (C) | 0.80x (C) | `ngram` | 0.59x |
| 128 | 29.57 | 1.04x (C) | 0.20x (C) | 0.18x (C) | 0.50x (C) | `ngram` | 0.96x |

### Crossover Batch Size `B*` (first `B` where `speedup < 1.0x`, `llama3_70b`, `seq_len=2048`, `general`; analytical simulation)

| Hardware / Prec | Method | `B=1` Speedup | `B=1` `$/tok` | `B=1` FLOPs/tok | `B=64` Speedup | `B=64` `$/tok` | Crossover `B*` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| H200 FP8 | `ngram` | 1.13x | 0.88x | 1.41x | 1.11x | 0.90x | B=204 |
| H200 FP8 | `medusa` | 2.19x | 0.46x | 10.78x | 0.29x | 3.50x | B=15 |
| H200 FP8 | `eagle3` | 3.36x | 0.30x | 12.65x | 0.24x | 4.09x | B=13 |
| H200 FP8 | `dflash` | 3.47x | 0.29x | 4.87x | 0.64x | 1.57x | B=37 |
| GB200 FP8 | `ngram` | 1.13x | 0.88x | 1.41x | 1.09x | 0.91x | >512 |
| GB200 FP8 | `medusa` | 2.19x | 0.46x | 10.78x | 0.39x | 2.57x | B=21 |
| GB200 FP8 | `eagle3` | 3.34x | 0.30x | 12.65x | 0.33x | 3.00x | B=18 |
| GB200 FP8 | `dflash` | 3.47x | 0.29x | 4.87x | 0.87x | 1.15x | B=54 |
| GB200 FP4 | `ngram` | 1.13x | 0.89x | 1.41x | 1.06x | 0.94x | B=182 |
| GB200 FP4 | `medusa` | 2.18x | 0.46x | 10.78x | 0.43x | 2.35x | B=24 |
| GB200 FP4 | `eagle3` | 3.31x | 0.30x | 12.65x | 0.36x | 2.74x | B=20 |
| GB200 FP4 | `dflash` | 3.46x | 0.29x | 4.87x | 0.95x | 1.05x | B=60 |

### Sensitivity — Padded vs Ragged `ngram` & Compact `eagle3` Tree (H200 FP8, `llama3_70b`, `seq_len=2048`, `general`; analytical simulation)

| Variant | `B=1` | `B=16` | `B=32` | `B=64` | `B=128` | Crossover `B*` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ngram` (ragged avg V=1.60) | 1.13x | 1.13x | 1.12x | 1.11x | 1.10x | B=204 |
| `ngram` (padded V=6.00) | 1.13x | 1.13x | 1.02x | 0.58x | 0.36x | B=33 |
| `eagle3` (static tree-48) | 3.36x | 0.80x | 0.43x | 0.24x | 0.15x | B=13 |
| `eagle3` (compact tree-8) | 2.80x | 2.81x | 1.78x | 1.04x | 0.65x | B=68 |
| `dflash` (block-16) | 3.47x | 2.09x | 1.12x | 0.64x | 0.39x | B=37 |
| `dflash` (block-8) | 3.41x | 3.41x | 2.09x | 1.18x | 0.73x | B=81 |

### CPU Toy Verification Check (executed locally, `n_trials=4000`, `elapsed=2.47s`)

| Check | Formula / Target | Empirical | Error / TV |
| --- | ---: | ---: | ---: |
| Chain `exact_speculative_verify` slot-0 marginal | `p[0]` | MC hist | TV=0.0110 |
| Chain expected `tau` (`K=4`, non-uniform `alpha`) | 4.2387 | 4.2633 | |err|=0.0246 |
| Uniform `expected_accepted_length(4, 0.8)` identity | 3.3616 | 3.3616 | |err|=0.00e+00 |
| Tree-node `exact_tree_verify_step` marginal (`b=3`) | `p_node` | MC hist | TV=0.0195 |
| Tree-node accept prob (`b=3` vs single `b=1`=0.7500) | 0.9794 | 0.9775 | |err|=0.0019 |

## 4. Cost Implications (`$/token`) & Key Caveats

Under fixed `$/GPU-hour` billing, **relative cost per emitted token equals `1 / speedup_vs_ar`**.

1. **Low batch (`B=1..4`) — saving `$/token` using idle FLOPs:** At `B=1`, target decode is deeply memory-bound (`AR ≈ 18.47 ms` on H200 FP8). Speculative methods intentionally burn `4.87×` (`dflash`), `10.78×` (`medusa`), or `12.65×` (`eagle3`) more FLOPs/token because those Tensor Core FLOPs are otherwise idle, cutting wall-clock latency and `$/token` down to `0.29×` (`dflash`)–`0.46×` (`medusa`).
2. **Medium batch (`B=16..32`) — verify token budget dominates:** Static 48-token trees (`eagle3`) cross into compute-bound verification at `B=4` on H200 and fall below `1.0×` at `B*=13` (vs `B*=15` for `medusa`, `B*=37` for `dflash` block-16). DFlash's leaner `V=17` linear verify block gives ~3× better verify efficiency per target FLOP than a 48-token tree.
3. **High batch (`B=64..128`) — wasting `$/token` when left enabled:** On H200 FP8 (`general`), keeping learned speculative methods enabled at `B=64` **multiplies `$/token` by `1.57×` (`dflash` blk-16), `3.50×` (`medusa`), and `4.09×` (`eagle3` tree-48)**. Calling `optimal_spec_method(batch_size, ...)` enforces automatic fallback to `"none"` once speedup drops below threshold (or switches to low-overhead `ngram` when hit rates warrant it).
4. **Workload & serving-stack sensitivity:**
   - **Grounded vs general:** On copy/RAG workloads (`grounded`), zero-parameter `ngram` jumps from `1.13×` to `3.73×` at `B=1` and dominates H200 FP8 from `B=16` through `B=128` (`0.27×`–`0.96×` `$/token`) — **only** if ragged verify avoids padding every batch sequence to `V=6` (`padded ngram` crashes to `0.58×` at `B=64`, `B*=33`).
   - **Dynamic tree/block truncation:** Shrinking `dflash` from `block-16` to `block-8` trades `0.35` expected tokens (`3.76 -> 3.41`) for half the verify slots, more than doubling `B*` on H200 FP8 (`37 -> 81`, `1.18×` at `B=64`). Likewise, compact `eagle3` (`tree-8`) stays `1.04×` at `B=64` (`B*=68`), helping reconcile why tuned SGLang serving in [`arXiv:2503.01840`](https://arxiv.org/abs/2503.01840) can still report `1.38×` at `B=64`.
   - **HBM overflow & host-scan artifacts:** Two subtleties emerged directly in diagnostics on `ngram` (`general`):
     - On `gb200_nvl72_gpu` FP8 (`192 GB` HBM), KV cache overflows HBM into host RAM at `B ≥ 363`, raising the effective ridge point from `424` to `1893.5 FLOPs/byte` by `B=512` (`ar=170.00 ms`). That pushes `ngram` `B*` above `512` only because the AR baseline itself is severely offload-stalled, not because high-batch speculative decoding is healthy.
     - On `gb200_nvl72_gpu` FP4, the GPU step is fast enough (`ar=10.98 ms` at `B=182`) that the linear host CPU lookup overhead (`0.008 * B ≈ 1.50 ms`) pushes `ngram` below `1.0×` at `B*=182` even while verification is still memory-bound (`AI=596.3 < ridge=843.8`).
5. **Energy / power caveat:** `$/GPU-hour` treats power as fixed, which breaks down for power-capped or multi-tenant clusters where `4.87×–12.65×` higher FLOPs/token raises thermal throttling and energy-per-token even at `B=1`.

## 5. Verification & References

- Unit tests: `OMP_NUM_THREADS=1 .venv/bin/pytest tests/test_spec_compare.py -v` (`9 passed in 5.19s`).
- Sources:
  - Apoorv Saxena (2023), *Prompt Lookup Decoding*, <https://github.com/apoorvumang/prompt-lookup-decoding>
  - Yaniv Leviathan, Matan Kalman, Yossi Matias (2023), *Fast Inference from Transformers via Speculative Decoding*, [`arXiv:2211.17192`](https://arxiv.org/abs/2211.17192)
  - Tianle Cai et al. (2024), *Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads*, [`arXiv:2401.10774`](https://arxiv.org/abs/2401.10774)
  - Yuhui Li, Fangyun Wei, Chao Zhang, Hongyang Zhang (2025), *EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test*, [`arXiv:2503.01840`](https://arxiv.org/abs/2503.01840)
  - Jian Chen, Yesheng Liang, Zhijian Liu (2026), *DFlash: Block Diffusion for Flash Speculative Decoding*, [`arXiv:2602.06036`](https://arxiv.org/abs/2602.06036) (ICML 2026)
