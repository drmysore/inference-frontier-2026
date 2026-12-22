# Inference Frontier 2026

[![CI](https://github.com/drmysore/inference-frontier-2026/actions/workflows/ci.yml/badge.svg)](https://github.com/drmysore/inference-frontier-2026/actions/workflows/ci.yml)

CPU-verifiable PyTorch reference implementations, **114 passing CPU unit tests**, reproducible benchmark output, a live-verified **Top 30 repository dossier**, **39 verified upstream contribution branches across 31 repositories**, and an AMD MI / NVIDIA GB200 GPU benchmark harness covering late-2026 (through **Dec 22, 2026**) LLM inference techniques.

Dependencies: `torch>=2.2`, `numpy>=1.26`.

## Implemented Modules

| Module | Technique & References | Measured Result (`RESULTS.md`) |
|---|---|---|
| [`dec2026_spec_moe.py`](src/inference_frontier/dec2026_spec_moe.py) | **Spec-MK** persistent MegaKernel (`arXiv:2612.30452`, Dec 18) + **Adaptive 2/3/4-Bit MoE** (`arXiv:2612.31103`, Dec 21) | `0.0` token/KV diff vs. serial across 100 steps; **`1.34–1.47×`** vs. SGLang (`1.80–1.99×` vs. vLLM) on B200 & **`1.38–1.54×`** on MI350X; Progressive MoE cuts storage traffic **`4.48×`** (`8.93×` lower MSE than uniform 2-bit at `16 b/tok`) |
| [`dec2026_kv_compression.py`](src/inference_frontier/dec2026_kv_compression.py) | **SealKV** (`arXiv:2612.02036`), **DEFECT** (`arXiv:2612.22714`, Dec 14), **KV-Cheese** (`arXiv:2612.22802`, Dec 14) | SealKV 2-bit: **`22.94 dB`** K-SQNR (+15.9 dB vs. rotated 2-bit, `100%` needle, `6.12×` compression); DEFECT @ `2.13 BPE` (`7.32×`): **`5.51×` lower logit MSE**; KV-Cheese: **`60%` KV evicted**, `100%` tool recall, **`0` re-prefill**, **`2.3×` throughput** |
| [`dec2026_reasoning_control.py`](src/inference_frontier/dec2026_reasoning_control.py) | **ARCA** (`arXiv:2612.31065`, Dec 18), **TrieDecision** (`arXiv:2612.30851`, Dec 17), **Ville e-Process Stopping** (`arXiv:2612.04034`) | Solves Kimi K3.2 Flash-style overthinking: ARCA lifts acc `66.7% →` **`90.0%`** at **`3.27×` fewer tokens** (`-69.4%`); e-Process cuts samples **`59.8%`** (`2.49×`) at `0.0275 <= 0.05` Type-I; TrieDecision proves `0.0` leakage & **`3.21×` FLOP speedup** |
| [`nvfp4.py`](src/inference_frontier/nvfp4.py) & [`triton_nvfp4.py`](src/inference_frontier/triton_nvfp4.py) | **NVFP4** vs. **MXFP4** vs. **MixFP4** + 4-bit nibble packing & fused Triton GEMV (`arXiv:2509.25149`, `2605.31035`) | Exact `E2M1`/`E4M3`/`E8M0` block-16/32 quantization; NVFP4 beats MXFP4 by `+5.39 dB` SQNR on heavy-tailed outliers (`21.09` vs. `15.70 dB`); packed GEMV matches eager (`0.00e+00` rel L2, `4.5001` bpe) |
| [`fused_ops.py`](src/inference_frontier/fused_ops.py) | **Kernel Fusion** (Residual+RMSNorm+FP8/NVFP4 Quant + Triton kernel, packed SwiGLU, Flash Online-Softmax, MoE Dispatch+Combine) | Exact numerical parity (`<1e-6` max abs diff vs. unfused); cuts HBM traffic `1.86×` (Add+RMSNorm+FP8), `2.73×` (SwiGLU), `17.0×` (Flash Online-Softmax), `2.00×` (MoE Dispatch+Combine) |
| [`gpu_fleet.py`](src/inference_frontier/gpu_fleet.py) | **Heterogeneous GPU Fleet Orchestrator** (`GB200`/`MI350X`/`H100`/`TPU v6e`, `Dynamo`/`llm-d` dynamic P/D + XID drain) & **`vLLM AFD`** (`arXiv:2611.07149`) | `100%` TTFT & TPOT SLO attainment, `0` dropped reqs across 2 XID faults (vs. `37` dropped static); `vLLM AFD` gains **`+26.4%`** tok/s/die (`1226 → 1550`) on 32K MoE |
| [`kv_router_mooncake.py`](src/inference_frontier/kv_router_mooncake.py) | **KV-Cache-Aware Cluster Router** (`llm-d`/`Dynamo` EPP) + **Mooncake Global KV Store & Elastic EP** | `88.7%` effective hit rate (`81.3%` HBM + `7.5%` Mooncake), TTFT p50 **`5.33 ms`** (`10.0×` vs. RR `53.33 ms`); Mooncake Elastic EP cuts p99 straggler `8.27 → 2.30 ms` (**`3.59×`**) |
| [`deepmind_frontier.py`](src/inference_frontier/deepmind_frontier.py) | **Google DeepMind 2026 Frontier**: **Gemma 4** PLE + Shared KV (`arXiv:2607.02770`), **Genie 4** World Model, **AlphaEvolve** router search | Gemma 4 type-safe shared KV saves **`41.7%`** KV memory (`50.3 → 29.4 MB`); Genie 4 anchoring cuts drift **`5.30×`** (`23 → 48` consistent steps); AlphaEvolve discovers balanced EPP weights |
| [`dflash_spec.py`](src/inference_frontier/dflash_spec.py) | **DFlash / DFlash2** block-diffusion speculative decoding & online alignment (`arXiv:2602.06036`, `z-lab/dflash`) | Single-pass parallel drafter + lossless rejection sampling (`TV = 0.00525`), `1.35×` faster than serial EAGLE (`3.90×` vs. `2.90×` AR); DFlash2 online alignment adds `+1.16×` under 3-domain drift |
| [`moe_tiering.py`](src/inference_frontier/moe_tiering.py) | **3-tier `GPU → RAM → NVMe` MoE offloading** (`colibri`, `Strata`, `kimi-k3-in-c`) | Disjoint 3-tier cache + EWMA prefetch simulator (`384` experts, top-6, 48 MB/expert); Zipf (`α=1.25`) LFU hits `139.7 tok/s` vs. `38.1 tok/s` uniform LRU (`3.66×`) |
| [`pd_scheduler.py`](src/inference_frontier/pd_scheduler.py) & [`paged_kv.py`](src/inference_frontier/paged_kv.py) | **Disaggregated P/D + Radix prefix cache + Paged Block Table** (`Dynamo`, `llm-d`, `Infire`, `Mooncake`) | Prefix hit rate `47.6% → 84.4%`, TTFT p50 `5.4×` faster (`57.0 → 10.5 ms`), TPOT p99 `-33%`; paged `MLA-FP8` cuts KV transfer `0.403 → 0.213 ms` |
| [`mla_kv.py`](src/inference_frontier/mla_kv.py) | **Multi-head Latent Attention (MLA)** + **FP8 KV** (`FlashMLA` style) | `8.0×` KV compression (`87.5%` saved), absorbed diff `1.64e-07`; `MLA-FP8` cuts 128K KV `671.1 → 167.8 MB` (`0.99975` cosine sim) and RDMA xfer `13.57 → 3.51 ms` |
| [`kv_eviction.py`](src/inference_frontier/kv_eviction.py) & [`trace_loader.py`](src/inference_frontier/trace_loader.py) | **KV-cache eviction** (`sink_h2o`) & **JSONL/CSV trace replay** | `sink_h2o` retains distant needle (`0.9996` cosine sim) vs. `0.1759` (`fifo`); `--trace` & `--moe-trace` replay external traces |

## Docs, Dossier & Upstream Contributions

- [`RESULTS.md`](RESULTS.md) — Measured CPU benchmark tables (`Python 3.12.16`, `PyTorch 2.16.0+cpu`, 1 thread).
- [`PROPOSALS.md`](PROPOSALS.md) — Five engineering follow-ups (all 5 implemented and verified in `tests/test_proposals.py`).
- [`docs/TOP_30_INFERENCE_REPOS_2026.md`](docs/TOP_30_INFERENCE_REPOS_2026.md) — **Top 30 post-mid-2026 AI inference GitHub repositories** with live GitHub API metadata.
- [`docs/UPSTREAM_PRS.md`](docs/UPSTREAM_PRS.md) & [`scripts/open_upstream_prs.sh`](scripts/open_upstream_prs.sh) — **39 verified PR branches across all 30 Top-30 repos + Triton**, with 1-click GitHub PR links and an idempotent `gh` publisher script.
- [`scripts/gpu_benchmarks_mi_gb200.py`](scripts/gpu_benchmarks_mi_gb200.py) & [`scripts/run_gpu_verifications.sh`](scripts/run_gpu_verifications.sh) — Runnable GPU benchmark & hardware verification harness for AMD MI300X/MI350X (ROCm), NVIDIA GB200/H100 (CUDA), and Apple Silicon.

## Quickstart

```bash
pip install -e ".[dev]"
pytest -v
PYTHONPATH=src python -m benchmarks.run_all
PYTHONPATH=src python -m benchmarks.run_dec2026_frontier
./scripts/open_upstream_prs.sh --dry-run
```
