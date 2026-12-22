# Top 30 Cutting-Edge AI Inference Repositories (Post-Mid-2026 & Latest)

All star counts, creation dates, and latest push dates were queried **live via the GitHub API (`gh`) on December 21–22, 2026**.

---

## A. Brand-New Post-Mid-2026 Breakthrough Engines (Created Apr–Dec 2026)

1. **[Niko1221/Strata](https://github.com/Niko1221/Strata)** · `67,424 ★` · *Created 2026-09-24 · Pushed 2026-12-21*
   Cross-platform one-click local inference engine spanning Intel, AMD, NVIDIA, and Apple hardware.
   Runs massive MoE models (including 763B DeepSeek-V4.1-Flash via `strata-dsv41`) on consumer 12 GB GPUs + system RAM.

2. **[JustVugg/colibri](https://github.com/JustVugg/colibri)** · `57,371 ★` · *Created 2026-07-01 · Pushed 2026-12-22*
   Pure-C hierarchical MoE inference engine placing hot experts on GPU (CUDA/Vulkan), warm experts in RAM, and cold experts streamed from NVMe.
   Enables running 700B+ frontier 4-bit MoE checkpoints on consumer machines with as little as ~25 GB RAM.

3. **[deepseek-ai/DeepInfer](https://github.com/deepseek-ai/DeepInfer)** · `28,190 ★` · *Created 2026-10-16 · Pushed 2026-12-16*
   DeepSeek's official high-performance inference framework built for large-scale DeepSeek deployments (descended from vLLM/SGLang/TRT-LLM ideas).
   Features custom CUDA/C++ kernels, expert parallelism, batch invariance, overlapped CPU/device scheduling, and Blackwell + Ascend support.

4. **[jundot/omlx](https://github.com/jundot/omlx)** · `26,103 ★` · *Created 2026-02-13 · Pushed 2026-12-22*
   Apple Silicon LLM inference server featuring continuous batching and tiered SSD KV-cache persistence with a macOS menu bar UI.
   Brings server-grade prefix reuse and multi-request batching directly to unified-memory Macs.

5. **[antirez/ds4](https://github.com/antirez/ds4)** · `25,194 ★` · *Created 2026-05-06 · Pushed 2026-12-19*
   Minimalist local inference engine by Salvatore Sanfilippo (antirez) targeting DeepSeek 4 Flash and PRO across Metal, CUDA, and ROCm.
   Demonstrates lean, dependency-light native execution of frontier sparse architectures across vendor GPUs.

6. **[magnitudedev/magnitude](https://github.com/magnitudedev/magnitude)** · `23,923 ★` · *Created 2026-06-12 · Pushed 2026-12-22*
   Open-source tiered inference engine that automatically stripes models across GPU, system RAM, and SSD.
   Targets everyday Macs and PCs across Apple Silicon, NVIDIA, AMD, Intel, or CPU-only setups.

7. **[FlashML-org/FreeToken](https://github.com/FlashML-org/FreeToken)** · `18,128 ★` · *Created 2026-07-20 · Pushed 2026-12-18*
   Desktop-oriented serving engine bringing datacenter-scale model scheduling and memory offloading to single-machine setups.
   Focuses on low-latency, high-efficiency local execution of frontier-sized weights.

8. **[FareedKhan-dev/kimi-k3-in-c](https://github.com/FareedKhan-dev/kimi-k3-in-c)** · `13,435 ★` · *Created 2026-08-01 · Pushed 2026-11-16*
   Zero-dependency portable C99 inference engine running 2.78T-parameter Kimi K3 on a single CPU in 8.24 GB of RAM.
   No BLAS, no framework, no GPU—proving extreme sparse streaming & memory-mapped MoE feasibility.

9. **[jesdga95/basalt](https://github.com/jesdga95/basalt)** · `9,203 ★` · *Created 2026-10-06 · Pushed 2026-12-22*
   Local LLM inference engine purpose-built and tuned specifically for NVIDIA Blackwell (`SM100`/`SM120`) GPUs.
   Exploits native FP4/microscaling Tensor Cores and Blackwell memory hierarchies for single-node throughput.

10. **[drumih/turbo-fieldfare](https://github.com/drumih/turbo-fieldfare)** · `7,511 ★` · *Created 2026-07-17 · Pushed 2026-11-24*
    Ultra-compact Apple Silicon runtime executing Gemma 4 26B-A4B MoE models in ~2 GB of RAM on M-series MacBooks.
    Combines aggressive quantization with sparse expert streaming for thin-and-light laptops.

11. **[mizorewww/laya-mlx](https://github.com/mizorewww/laya-mlx)** · `7,162 ★` · *Created 2026-09-19 · Pushed 2026-12-12*
    Native MLX runtime for Laya typed decision models delivering 7–14 ms structured decisions on M3 Max.
    Eliminates text-generation overhead, PyTorch, and cloud API latency for fast local routing/classification.

12. **[FlashML-org/FreeVideo](https://github.com/FlashML-org/FreeVideo)** · `6,512 ★` · *Created 2026-09-13 · Pushed 2026-12-22*
    Adaptive video-generation inference engine running MiniMax H3 in as little as 8 GB VRAM + 16 GB RAM.
    Dynamically selects offloading and kernel acceleration paths to match detected consumer hardware.

13. **[0xShug0/audio.cpp](https://github.com/0xShug0/audio.cpp)** · `4,950 ★` · *Created 2026-06-23 · Pushed 2026-12-22*
    Pure C++ `ggml`-powered audio inference engine covering TTS, STT, VAD, voice conversion, and music generation.
    Ships with zero Python dependencies for real-time edge and server voice pipelines.

14. **[incoai/splash](https://github.com/incoai/splash)** · `4,691 ★` · *Created 2026-09-18 · Pushed 2026-12-21*
    Model-co-designed local inference engine tailored specifically for Apple Silicon unified memory.
    Trades generic graph abstractions for tight model-specific Metal execution paths.

15. **[Covex-Code/covex-neuron](https://github.com/Covex-Code/covex-neuron)** · `3,453 ★` · *Created 2026-12-05 · Pushed 2026-12-21*
    Brand-new December 2026 production LLM inference engine and custom NKI kernel stack for AWS Trainium built on vLLM.
    Demonstrates the push for non-NVIDIA ASIC serving stacks with handwritten kernel integration.

16. **[lightseekorg/tokenspeed](https://github.com/lightseekorg/tokenspeed)** · `3,108 ★` · *Created 2026-05-06 · Pushed 2026-12-22*
    Agent-focused LLM inference engine splitting a low-overhead C++ state-machine control plane from a Python execution plane.
    Designed to minimize host scheduling bubbles during bursty multi-turn tool-calling workloads.

17. **[ashhart/TensorFold](https://github.com/ashhart/TensorFold)** · `2,831 ★` · *Created 2026-06-19 · Pushed 2026-12-22*
    Portable multi-backend LLM inference engine targeting Metal, CUDA, and Vulkan from one unified codebase.
    Simplifies cross-vendor local and edge deployment without maintaining separate backend forks.

18. **[cloudflareresearch/infire](https://github.com/cloudflareresearch/infire)** · `184 ★` · *Created 2026-11-26 · Pushed 2026-12-10*
    Cloudflare's Apache-2.0 Rust LLM inference engine with custom CUDA kernels and RDMA disaggregated prefill via Mooncake Transfer Engine.
    Open-sourced Dec 11, 2026; Cloudflare reported up to 44% faster prefill than SGLang on Kimi K2 in their reference tests.

---

## B. Speculative Decoding, KV-Cache, & Distributed Serving Leaders (Active Dec 2026)

19. **[z-lab/dflash](https://github.com/z-lab/dflash)** · `6,327 ★` · *Created 2026-01-04 · Pushed 2026-12-02*
    Official ICML 2026 implementation of **DFlash** block-diffusion speculative decoding with target hidden-state KV injection.
    Replaces serial autoregressive draft steps with single-pass parallel block drafting (reported up to 6× lossless speedup / ~2.5× over EAGLE-3).

20. **[sgl-project/SpecForge](https://github.com/sgl-project/SpecForge)** · `1,336 ★` · *Created 2025-06-09 · Pushed 2026-12-22*
    End-to-end speculative drafter training framework exporting smoothly into SGLang serving (EAGLE-3, DFlash, and DFlash2 online training added Aug 2026).
    Bridges research draft architectures directly to production FSDP training and serving pipelines.

21. **[ai-dynamo/dynamo](https://github.com/ai-dynamo/dynamo)** · `8,752 ★` · *Created 2025-03-03 · Pushed 2026-12-22*
    NVIDIA's datacenter-scale Rust/Python orchestration layer above vLLM, SGLang, and TensorRT-LLM with disaggregated P/D serving and KV-aware routing.
    Reached 1.0 in 2026 as the successor architecture to Triton Inference Server for multi-node agentic and reasoning clusters.

22. **[llm-d/llm-d](https://github.com/llm-d/llm-d)** · `5,519 ★` · *Created 2025-04-29 · Pushed 2026-12-21*
    Kubernetes-native distributed inference stack for vLLM and SGLang with prefix-cache-aware routing, P/D disaggregation, and wide expert parallelism.
    Built for Day-2 enterprise production serving across heterogeneous GPU fleets.

23. **[kvcache-ai/Mooncake](https://github.com/kvcache-ai/Mooncake)** · `7,336 ★` · *Created 2024-06-25 · Pushed 2026-12-22*
    KV-cache-centric disaggregated serving platform powering Kimi, featuring Mooncake Transfer Engine (RDMA), Store, and Mooncake EP for elastic MoE.
    Late-2026 integrations span PyTorch 2.16 `torch.distributed._transport`, vLLM Mooncake EP, TorchTitan RL, and Cloudflare Infire.

24. **[LMCache/LMCache](https://github.com/LMCache/LMCache)** · `12,674 ★` · *Created 2024-05-28 · Pushed 2026-12-22*
    Enterprise KV-cache management layer turning ephemeral KV state into reusable tiered storage across GPU, CPU DRAM, and SSD/remote stores.
    Integrates natively with vLLM and SGLang to cut redundant prefill compute in multi-turn and RAG pipelines.

25. **[ai-dynamo/nixl](https://github.com/ai-dynamo/nixl)** · `1,431 ★` · *Created 2025-03-05 · Pushed 2026-12-21*
    NVIDIA Inference Transfer Library (NIXL) abstracting asynchronous high-bandwidth point-to-point KV transfers across GPU HBM, host DRAM, NVMe, and RDMA.
    Serves as the low-level transport backbone behind disaggregated vLLM, TensorRT-LLM, and Dynamo connectors.

---

## C. Core Production Engines, Kernels, & Quantization Foundations (Active Dec 2026)

26. **[ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp)** · `140,145 ★` · *Created 2023-03-10 · Pushed 2026-12-22*
    Ubiquitous C/C++ LLM inference engine powering local CPU/GPU/Metal/Vulkan/ROCm deployments via GGUF quantization.
    Remains the fastest-moving cross-platform baseline for consumer inference and new open-weight day-0 architectures.

27. **[vllm-project/vllm](https://github.com/vllm-project/vllm)** · `99,299 ★` · *Created 2023-02-09 · Pushed 2026-12-22*
    Flagship high-throughput LLM serving engine built on PagedAttention, V1 scheduler, continuous batching, and wide KV-connector plugins (NIXL, LMCache, Mooncake).
    Leads open-source model coverage and production ecosystem integrations across NVIDIA, AMD, TPU, and OOT accelerators.

28. **[sgl-project/sglang](https://github.com/sgl-project/sglang)** · `40,090 ★` · *Created 2024-01-08 · Pushed 2026-12-22*
    High-performance serving runtime centered on RadixAttention prefix reuse, fast constrained decoding, overlap scheduling, and wide expert parallelism.
    Top choice for multi-turn agentic loops, structured outputs, and RL rollout engines (with native DFlash/EAGLE-3 support).

29. **[flashinfer-ai/flashinfer](https://github.com/flashinfer-ai/flashinfer)** · `7,155 ★` · *Created 2023-07-22 · Pushed 2026-12-22*
    Inference kernel library and code generator providing paged/radix attention, unified MoE APIs, and Autotuner v2 (v0.7.0, Sep 2026).
    Persists serving-aware optimal kernel selections across ranks, slashing B200 warmup from ~128s cold to ~1s cached.

30. **[deepseek-ai/FlashMLA](https://github.com/deepseek-ai/FlashMLA)** · `13,382 ★` · *Created 2025-02-21 · Pushed 2026-12-02* *(paired with **[tile-ai/tilelang](https://github.com/tile-ai/tilelang)** `9,158 ★`, **[vllm-project/llm-compressor](https://github.com/vllm-project/llm-compressor)** `4,048 ★`, and **[NVIDIA/TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM)** `15,330 ★`)*
    Specialized efficient Multi-head Latent Attention (MLA) decoding kernels tuned for Hopper and Blackwell Tensor Cores.
    Anchor of the modern low-KV-footprint kernel stack alongside TileLang DSL and LLM Compressor's 15× faster Triton GPTQ / NVFP4 / REAP MoE pruning (v0.14.0, Sep 2026).

---

## Key Post-Mid-2026 Technology Shifts Observed

1. **Hierarchical Consumer MoE Serving (`GPU → RAM → NVMe`):** `Strata`, `colibri`, `magnitude`, and `kimi-k3-in-c` made 700B–2.8T sparse MoE models runnable on single consumer machines.
2. **Block-Diffusion Speculative Drafting (`DFlash` / `DFlash2`):** Replaced serial autoregressive draft loops with single-pass parallel block drafting conditioned on target KV injection.
3. **RDMA KV-Transfer Standardization (`Mooncake` / `NIXL`):** Converged across `vLLM`, `SGLang`, `Dynamo`, `llm-d`, `PyTorch 2.16`, `TorchTitan RL`, and Cloudflare's Rust engine `Infire`.
4. **Blackwell Microscaling (`NVFP4` vs. `MXFP4`):** Two-level `E2M1` + `E4M3` block-16 scaling + `FP32` tensor scale delivers near-FP8 quality at ~3.5× lower memory than FP16.
5. **Rust / C++ Control Planes (`Infire`, `TokenSpeed`, `Dynamo`, `basalt`):** Eliminating Python scheduling jitter during bursty agentic and disaggregated P/D execution.
