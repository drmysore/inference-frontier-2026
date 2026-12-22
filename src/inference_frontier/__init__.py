"""Post-mid-2026 LLM Inference Frontier Reference Implementations & Benchmarks.

Covers core breakthroughs defining late-2026 inference systems:
  1. Blackwell microscaling quantization: NVFP4 (with 4-bit nibble packing + Triton kernel), MXFP4, MixFP4
  2. DFlash / DFlash2 block-diffusion speculative decoding with online alignment & lossless verification
  3. Hierarchical GPU -> RAM -> NVMe MoE expert offloading (colibri / Strata style)
  4. Disaggregated P/D serving with Radix prefix caching, KV-aware routing & Paged Block Table
  5. Multi-head Latent Attention (MLA), FP8 KV-cache compression, and Sink/H2O KV eviction
  6. JSONL/CSV real prompt & MoE router trace replay loaders
"""

from inference_frontier.dflash_spec import (
    DFlash2AlignmentResult,
    DFlashBlockDrafter,
    SpecVerifyResult,
    dflash_early_position_loss,
    early_position_weights,
    exact_speculative_verify,
    expected_accepted_length,
    expected_accepted_length_vector,
    simulate_dflash2_online_alignment,
    simulate_dflash_vs_eagle,
)
from inference_frontier.kv_eviction import (
    eval_eviction_recall,
    evict_kv_cache,
)
from inference_frontier.mla_kv import (
    MLAAttention,
    apply_rope,
    benchmark_kv_compression,
    dequantize_kv_fp8,
    quantize_kv_fp8,
)
from inference_frontier.moe_tiering import (
    TierConfig,
    TieringResult,
    generate_uniform_moe_trace,
    generate_zipf_moe_trace,
    simulate_moe_tiering,
)
from inference_frontier.nvfp4 import (
    MXFP4Tensor,
    MixFP4Tensor,
    NVFP4Tensor,
    PackedNVFP4Weight,
    compare_fp4_formats,
    dequantize_mixfp4,
    dequantize_mxfp4,
    dequantize_nvfp4,
    dequantize_packed_nvfp4_weight,
    nvfp4_gemv_cpu,
    pack_e2m1_nibbles,
    pack_nvfp4_linear_weight,
    quantize_e8m0,
    quantize_fp8_e4m3,
    quantize_mixfp4,
    quantize_mxfp4,
    quantize_nvfp4,
    quantize_to_codebook,
    unpack_e2m1_nibbles,
)
from inference_frontier.paged_kv import (
    PagedBlockTable,
    PagedServingResult,
    bytes_per_token_for_format,
    simulate_paged_disagg_serving,
)
from inference_frontier.pd_scheduler import (
    RadixPrefixCache,
    Request,
    ServingResult,
    generate_agent_workload,
    simulate_serving,
)
from inference_frontier.trace_loader import (
    load_moe_trace,
    load_serving_trace,
)
from inference_frontier.fused_ops import (
    FusedSwiGLUMLP,
    FusionBenchmarkRow,
    benchmark_fusion_suite,
    fused_moe_dispatch_combine,
    fused_online_softmax_attention,
    fused_rmsnorm_residual_quant,
    unfused_rmsnorm_residual_quant,
)
from inference_frontier.triton_nvfp4 import (
    HAS_TRITON,
    nvfp4_gemv,
)

__all__ = [
    "MXFP4Tensor",
    "NVFP4Tensor",
    "MixFP4Tensor",
    "PackedNVFP4Weight",
    "quantize_fp8_e4m3",
    "quantize_e8m0",
    "quantize_to_codebook",
    "quantize_mxfp4",
    "dequantize_mxfp4",
    "quantize_nvfp4",
    "dequantize_nvfp4",
    "quantize_mixfp4",
    "dequantize_mixfp4",
    "pack_e2m1_nibbles",
    "unpack_e2m1_nibbles",
    "pack_nvfp4_linear_weight",
    "dequantize_packed_nvfp4_weight",
    "nvfp4_gemv_cpu",
    "nvfp4_gemv",
    "HAS_TRITON",
    "compare_fp4_formats",
    "SpecVerifyResult",
    "DFlash2AlignmentResult",
    "exact_speculative_verify",
    "early_position_weights",
    "dflash_early_position_loss",
    "DFlashBlockDrafter",
    "expected_accepted_length",
    "expected_accepted_length_vector",
    "simulate_dflash_vs_eagle",
    "simulate_dflash2_online_alignment",
    "TierConfig",
    "TieringResult",
    "generate_zipf_moe_trace",
    "generate_uniform_moe_trace",
    "simulate_moe_tiering",
    "MLAAttention",
    "apply_rope",
    "quantize_kv_fp8",
    "dequantize_kv_fp8",
    "benchmark_kv_compression",
    "evict_kv_cache",
    "eval_eviction_recall",
    "PagedBlockTable",
    "PagedServingResult",
    "bytes_per_token_for_format",
    "simulate_paged_disagg_serving",
    "RadixPrefixCache",
    "Request",
    "ServingResult",
    "generate_agent_workload",
    "simulate_serving",
    "load_serving_trace",
    "load_moe_trace",
    "FusedSwiGLUMLP",
    "FusionBenchmarkRow",
    "fused_rmsnorm_residual_quant",
    "unfused_rmsnorm_residual_quant",
    "fused_online_softmax_attention",
    "fused_moe_dispatch_combine",
    "benchmark_fusion_suite",
]
