# Inference Frontier 2026

[![CI](https://github.com/drmysore/inference-frontier-2026/actions/workflows/ci.yml/badge.svg)](https://github.com/drmysore/inference-frontier-2026/actions/workflows/ci.yml)

CPU-verifiable PyTorch reference implementations, **25 passing unit tests**, reproducible benchmarks, and a **live-verified Top 30 repository dossier** covering the biggest post-mid-2026 AI inference breakthroughs.

## Implemented Modules

| Module | Cutting-Edge Tech & Inspiration | Key Results |
|---|---|---|
| [`nvfp4.py`](src/inference_frontier/nvfp4.py) | **NVFP4** vs. **MXFP4** vs. **MixFP4** (`arXiv:2509.25149`, `2605.31035`) | Exact `E2M1`/`E4M3`/`E8M0` two-level block-16 quantization (`+5.40 dB` SQNR vs. MXFP4 on heavy-tailed outliers; `MixFP4` adds `+3.72 dB` on uniform) |
| [`dflash_spec.py`](src/inference_frontier/dflash_spec.py) | **DFlash** block-diffusion speculative decoding (`arXiv:2602.06036`, `z-lab/dflash`) | Single-pass parallel drafter w/ target KV injection, early-position loss weighting, lossless rejection sampling (`TV ≤ 0.0065`), **`1.35×` faster than serial EAGLE** |
| [`moe_tiering.py`](src/inference_frontier/moe_tiering.py) | **Hierarchical `GPU → RAM → NVMe` MoE Offloading** (`colibri`, `Strata`, `kimi-k3-in-c`) | 3-tier disjoint cache + EWMA prefetch simulator (`384` experts, top-6); Zipf LFU achieves **`139.7 tok/s`** vs. `38.1 tok/s` uniform (`3.66×`) |
| [`pd_scheduler.py`](src/inference_frontier/pd_scheduler.py) | **Disaggregated P/D + Radix Prefix Cache + KV-Aware Routing** (`Dynamo`, `llm-d`, `Infire`, `Mooncake`) | Prefix hit rate `47.6% →` **`84.4%`**, TTFT p50 **`5.4×` faster** (`57.0 → 10.5ms`), TTFT p99 **`3.6×` faster** (`212.7 → 59.1ms`), TPOT p99 **`-33%`** |

## Curated Ecosystem Dossier

- [`docs/TOP_30_INFERENCE_REPOS_2026.md`](docs/TOP_30_INFERENCE_REPOS_2026.md) — **Top 30 post-mid-2026 AI inference GitHub repositories** with live GitHub API star counts, creation/push dates (Dec 2026), and concise 2-line technical summaries.
- [`RESULTS.md`](RESULTS.md) — Measured CPU benchmark tables.

## Quickstart

```bash
pip install -e ".[dev]"
pytest -v
PYTHONPATH=src python -m benchmarks.run_all
```
