# Inference Frontier 2026

[![CI](https://github.com/drmysore/inference-frontier-2026/actions/workflows/ci.yml/badge.svg)](https://github.com/drmysore/inference-frontier-2026/actions/workflows/ci.yml)

CPU-verifiable PyTorch reference implementations, **66 passing CPU unit tests**, reproducible benchmark output, and a live-verified **Top 30 repository dossier** covering late-2026 LLM inference techniques.

Dependencies: `torch>=2.2`, `numpy>=1.26`.

## Implemented Modules

| Module | Technique & References | Measured Result (`RESULTS.md`) |
|---|---|---|
| [`nvfp4.py`](src/inference_frontier/nvfp4.py) | **NVFP4** vs. **MXFP4** vs. **MixFP4** (`arXiv:2509.25149`, `2605.31035`) | Exact `E2M1`/`E4M3`/`E8M0` block-16/32 quantization; NVFP4 beats MXFP4 by `+5.39 dB` SQNR on heavy-tailed outliers (`21.09` vs. `15.70 dB`); `MixFP4` adds `+3.72 dB` on uniform (`23.62` vs. `19.90 dB`) |
| [`dflash_spec.py`](src/inference_frontier/dflash_spec.py) | **DFlash** block-diffusion speculative decoding (`arXiv:2602.06036`, `z-lab/dflash`) | Single-pass parallel drafter with target KV injection, early-position loss weighting, lossless rejection sampling (`TV ≤ 0.0065`, measured `0.00525`), `1.35×` faster than serial EAGLE (`3.90×` vs. `2.90×` over AR) |
| [`moe_tiering.py`](src/inference_frontier/moe_tiering.py) | **3-tier `GPU → RAM → NVMe` MoE offloading** (`colibri`, `Strata`, `kimi-k3-in-c`) | Disjoint 3-tier cache + EWMA prefetch simulator (`384` experts, top-6, 48 MB/expert); Zipf (`α=1.25`) LFU hits `139.7 tok/s` vs. `38.1 tok/s` uniform LRU (`3.66×`) |
| [`pd_scheduler.py`](src/inference_frontier/pd_scheduler.py) | **Disaggregated P/D + Radix prefix cache + KV-aware routing** (`Dynamo`, `llm-d`, `Infire`, `Mooncake`) | Prefix hit rate `47.6% → 84.4%`, TTFT p50 `5.4×` faster (`57.0 → 10.5 ms`), TTFT p99 `3.6×` faster (`212.7 → 59.1 ms`), TPOT p99 `-33%` (`31.6 → 21.2 ms`) |
| [`mla_kv.py`](src/inference_frontier/mla_kv.py) | **Multi-head Latent Attention (MLA)** compressed KV cache (`FlashMLA` style) | `8.0×` KV compression (`87.5%` saved); absorbed vs. decompressed max diff `1.64e-07` |
| [`kv_eviction.py`](src/inference_frontier/kv_eviction.py) | **KV-cache eviction** (`fifo`, `sink_recent`, `sink_h2o`) | `sink_h2o` retains distant needle (`0.9996` cosine sim) vs. `0.1759` (`fifo`) and `0.0746` (`sink_recent`) |
| [`hw_sim.py`](src/inference_frontier/hw_sim.py) | **Analytical roofline simulator** (GB200, MI355X, H200, M4 Max, RTX 12GB+NVMe) | All 30 repos simulated with explicit HBM-offload & fallback modeling *(analytical simulation only, NOT physical GPU measurements)* |

## Docs & Dossier

- [`RESULTS.md`](RESULTS.md) — Measured CPU benchmark tables (`Python 3.12.16`, `PyTorch 2.16.0+cpu`, 1 thread).
- [`PROPOSALS.md`](PROPOSALS.md) — Five concrete engineering follow-ups (Triton E2M1 kernel, paged block table, real trace replay, DFlash2 online alignment, FP8 KV comparison).
- [`docs/TOP_30_INFERENCE_REPOS_2026.md`](docs/TOP_30_INFERENCE_REPOS_2026.md) — **Top 30 post-mid-2026 AI inference GitHub repositories** with live GitHub API star counts, creation/push dates (Dec 2026), and short technical summaries.

## Quickstart

```bash
pip install -e ".[dev]"
pytest -v
PYTHONPATH=src python -m benchmarks.run_all
```
