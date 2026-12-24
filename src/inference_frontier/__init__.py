"""Post-mid-2026 LLM Inference Frontier Reference Implementations & Benchmarks.

Covers four core breakthroughs defining late-2026 inference systems:
  1. Blackwell microscaling quantization: NVFP4, MXFP4, and adaptive MixFP4
  2. DFlash block-diffusion speculative decoding with lossless rejection sampling
  3. Hierarchical GPU -> RAM -> NVMe MoE expert offloading (colibri / Strata style)
  4. Disaggregated P/D serving with Radix prefix caching & KV-aware routing
"""

from inference_frontier.dflash_spec import (
    DFlashBlockDrafter,
    SpecVerifyResult,
    dflash_early_position_loss,
    early_position_weights,
    exact_speculative_verify,
    expected_accepted_length,
    simulate_dflash_vs_eagle,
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
    compare_fp4_formats,
    dequantize_mixfp4,
    dequantize_mxfp4,
    dequantize_nvfp4,
    quantize_e8m0,
    quantize_fp8_e4m3,
    quantize_mixfp4,
    quantize_mxfp4,
    quantize_nvfp4,
    quantize_to_codebook,
)
from inference_frontier.kv_eviction import (
    evict_kv_cache,
    eval_eviction_recall,
)
from inference_frontier.mla_kv import (
    MLAAttention,
    apply_rope,
)
from inference_frontier.hw_sim import (
    DEFAULT_MATRIX_HARDWARE,
    HARDWARE_PRESETS,
    MODEL_PRESETS,
    REPO_PROFILES,
    HardwareSpec,
    ModelSpec,
    RepoProfile,
    RooflineResult,
    estimate_roofline,
    format_top30_summary_table,
    simulate_top30_matrix,
)
from inference_frontier.pd_scheduler import (
    RadixPrefixCache,
    Request,
    ServingResult,
    generate_agent_workload,
    simulate_serving,
)

from inference_frontier import (
    cost_model,
    dflash_online,
    edge_planner,
    fp8_kv,
    hybrid_attn,
    kv_blend,
    kv_lowbit,
    kv_transfer,
    moe_prefetch,
    paged_kv,
    slo_scheduler,
    sparse_attn,
    spec_compare,
    traces,
    weight_quant,
)

__all__ = [
    "MXFP4Tensor",
    "NVFP4Tensor",
    "MixFP4Tensor",
    "quantize_fp8_e4m3",
    "quantize_e8m0",
    "quantize_to_codebook",
    "quantize_mxfp4",
    "dequantize_mxfp4",
    "quantize_nvfp4",
    "dequantize_nvfp4",
    "quantize_mixfp4",
    "dequantize_mixfp4",
    "compare_fp4_formats",
    "SpecVerifyResult",
    "exact_speculative_verify",
    "early_position_weights",
    "dflash_early_position_loss",
    "DFlashBlockDrafter",
    "expected_accepted_length",
    "simulate_dflash_vs_eagle",
    "TierConfig",
    "TieringResult",
    "generate_zipf_moe_trace",
    "generate_uniform_moe_trace",
    "simulate_moe_tiering",
    "MLAAttention",
    "apply_rope",
    "evict_kv_cache",
    "eval_eviction_recall",
    "DEFAULT_MATRIX_HARDWARE",
    "HARDWARE_PRESETS",
    "MODEL_PRESETS",
    "REPO_PROFILES",
    "HardwareSpec",
    "ModelSpec",
    "RepoProfile",
    "RooflineResult",
    "estimate_roofline",
    "simulate_top30_matrix",
    "format_top30_summary_table",
    "RadixPrefixCache",
    "Request",
    "ServingResult",
    "generate_agent_workload",
    "simulate_serving",
    "cost_model",
    "dflash_online",
    "edge_planner",
    "fp8_kv",
    "hybrid_attn",
    "kv_blend",
    "kv_lowbit",
    "kv_transfer",
    "moe_prefetch",
    "paged_kv",
    "slo_scheduler",
    "sparse_attn",
    "spec_compare",
    "traces",
    "weight_quant",
]
