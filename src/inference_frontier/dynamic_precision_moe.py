"""Router-lookahead prefetch + Zipf-LFU + dynamic-precision MoE expert tiering.

Wave-2 composite module coupling:
- Byte-budgeted exclusive 3-tier ``GPU -> RAM -> NVMe`` expert caching
  (reusing :class:`inference_frontier.moe_tiering.TierConfig` and
  :mod:`inference_frontier.moe_prefetch` interval bus queues).
- Cross-layer router-lookahead speculative prefetch with optional bus-idle
  gating, synthetic confidence gating, and cold-format speculative fetches
  (reusing :class:`inference_frontier.moe_prefetch.LookaheadConfig`).
- Tier-dependent dynamic expert precision (e.g., ``FP8`` hot / ``NVFP4`` warm /
  ``HQQ-W2-g64`` cold or ``NVFP4`` / ``MXFP4`` / ``AWQ-W3-g64``) with explicit
  NVMe dual-copy SSD footprint accounting and online ``degraded_first`` vs.
  ``block_for_upgrade`` master-copy promotion.
- Real CPU synthetic quantization SQNR measured over a heavy-tailed expert
  weight bank via :mod:`inference_frontier.nvfp4` and
  :mod:`inference_frontier.weight_quant`.

All throughput, latency, bandwidth, and SSD-capacity numbers are **analytical
simulation, not hardware measurement**. Weight/output SQNR values are measured
on synthetic PyTorch CPU matrices (not full-LLM perplexity).
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
import math
import time
from typing import Literal

import numpy as np
import torch
import torch.nn.functional as F

from inference_frontier.moe_prefetch import (
    LookaheadConfig,
    _BusQueue,
    _min_key_victim,
    aggregate_baseline_tiering,
    generate_bursty_moe_trace,
    generate_multilayer_moe_trace,
    simulate_router_lookahead,
)
from inference_frontier.moe_tiering import TierConfig
from inference_frontier.nvfp4 import (
    FP8_E4M3_MAX,
    dequantize_mixfp4,
    dequantize_mxfp4,
    dequantize_nvfp4,
    quantize_fp8_e4m3,
    quantize_mixfp4,
    quantize_mxfp4,
    quantize_nvfp4,
)
from inference_frontier.traces import TraceRecord
from inference_frontier.weight_quant import (
    compute_error_metrics,
    dequantize_weight,
    generate_synthetic_layer,
    quantize_awq,
    quantize_gptq,
    quantize_hqq,
    quantize_rtn,
)

QuantFamily = Literal["fp8", "nvfp4", "mxfp4", "mixfp4", "rtn", "awq", "gptq", "hqq"]
UpgradeMode = Literal["none", "degraded_first", "block_for_upgrade"]


@dataclass(frozen=True)
class PrecisionFormatSpec:
    """Analytical bit-width and quantization family for an expert weight format."""

    name: str
    effective_bpw: float
    quant_family: QuantFamily
    bits: int
    group_size: int
    description: str = ""

    def __post_init__(self) -> None:
        if self.effective_bpw <= 0.0:
            raise ValueError("effective_bpw must be positive")
        if self.bits not in (2, 3, 4, 8):
            raise ValueError(f"Unsupported bits {self.bits}; expected 2, 3, 4, or 8")
        if self.group_size < 0:
            raise ValueError("group_size must be non-negative")

    def expert_bytes(self, base_fp8_expert_bytes: int) -> int:
        return int(round(base_fp8_expert_bytes * (self.effective_bpw / 8.0)))

    def expert_mb(self, base_fp8_expert_mb: float) -> float:
        return base_fp8_expert_mb * (self.effective_bpw / 8.0)


PRECISION_FORMATS: dict[str, PrecisionFormatSpec] = {
    "fp8": PrecisionFormatSpec(
        name="fp8",
        effective_bpw=8.0,
        quant_family="fp8",
        bits=8,
        group_size=0,
        description="Per-tensor scaled IEEE/NVIDIA FP8 E4M3fn",
    ),
    "mixfp4": PrecisionFormatSpec(
        name="mixfp4",
        effective_bpw=4.5625,
        quant_family="mixfp4",
        bits=4,
        group_size=16,
        description="MixFP4 (g=16, E2M1 vs INT4/E1M2, 1b tag)",
    ),
    "nvfp4": PrecisionFormatSpec(
        name="nvfp4",
        effective_bpw=4.5,
        quant_family="nvfp4",
        bits=4,
        group_size=16,
        description="NVFP4 (g=16, FP8 E4M3 block + FP32 tensor scale)",
    ),
    "mxfp4": PrecisionFormatSpec(
        name="mxfp4",
        effective_bpw=4.25,
        quant_family="mxfp4",
        bits=4,
        group_size=32,
        description="MXFP4 (g=32, E8M0 power-of-two scale)",
    ),
    "awq_w4_g128": PrecisionFormatSpec(
        name="awq_w4_g128",
        effective_bpw=4.25,
        quant_family="awq",
        bits=4,
        group_size=128,
        description="AWQ W4 asymmetric g=128 (FP16 s/z)",
    ),
    "hqq_w4_g64": PrecisionFormatSpec(
        name="hqq_w4_g64",
        effective_bpw=4.5,
        quant_family="hqq",
        bits=4,
        group_size=64,
        description="HQQ W4 asymmetric g=64 (FP16 s/z)",
    ),
    "awq_w3_g64": PrecisionFormatSpec(
        name="awq_w3_g64",
        effective_bpw=3.5,
        quant_family="awq",
        bits=3,
        group_size=64,
        description="AWQ W3 asymmetric g=64 (FP16 s/z)",
    ),
    "awq_w3_g128": PrecisionFormatSpec(
        name="awq_w3_g128",
        effective_bpw=3.25,
        quant_family="awq",
        bits=3,
        group_size=128,
        description="AWQ W3 asymmetric g=128 (FP16 s/z)",
    ),
    "hqq_w3_g64": PrecisionFormatSpec(
        name="hqq_w3_g64",
        effective_bpw=3.5,
        quant_family="hqq",
        bits=3,
        group_size=64,
        description="HQQ W3 asymmetric g=64 (FP16 s/z)",
    ),
    "hqq_w3_g128": PrecisionFormatSpec(
        name="hqq_w3_g128",
        effective_bpw=3.25,
        quant_family="hqq",
        bits=3,
        group_size=128,
        description="HQQ W3 asymmetric g=128 (FP16 s/z)",
    ),
    "rtn_w3_g64": PrecisionFormatSpec(
        name="rtn_w3_g64",
        effective_bpw=3.5,
        quant_family="rtn",
        bits=3,
        group_size=64,
        description="RTN W3 asymmetric g=64 (FP16 s/z)",
    ),
    "awq_w2_g64": PrecisionFormatSpec(
        name="awq_w2_g64",
        effective_bpw=2.5,
        quant_family="awq",
        bits=2,
        group_size=64,
        description="AWQ W2 asymmetric g=64 (FP16 s/z)",
    ),
    "hqq_w2_g64": PrecisionFormatSpec(
        name="hqq_w2_g64",
        effective_bpw=2.5,
        quant_family="hqq",
        bits=2,
        group_size=64,
        description="HQQ W2 asymmetric g=64 (FP16 s/z)",
    ),
    "gptq_w2_g64": PrecisionFormatSpec(
        name="gptq_w2_g64",
        effective_bpw=2.5,
        quant_family="gptq",
        bits=2,
        group_size=64,
        description="GPTQ W2 asymmetric g=64 (FP16 s/z)",
    ),
    "rtn_w2_g64": PrecisionFormatSpec(
        name="rtn_w2_g64",
        effective_bpw=2.5,
        quant_family="rtn",
        bits=2,
        group_size=64,
        description="RTN W2 asymmetric g=64 (FP16 s/z)",
    ),
    "hqq_w2_g128": PrecisionFormatSpec(
        name="hqq_w2_g128",
        effective_bpw=2.25,
        quant_family="hqq",
        bits=2,
        group_size=128,
        description="HQQ W2 asymmetric g=128 (FP16 s/z)",
    ),
}


def _validate_format_name(name: str) -> PrecisionFormatSpec:
    if name not in PRECISION_FORMATS:
        raise ValueError(f"Unknown precision format {name!r}; expected one of {sorted(PRECISION_FORMATS)}")
    return PRECISION_FORMATS[name]


@dataclass(frozen=True)
class DynamicPrecisionPolicy:
    """Hot/warm/cold precision tiering, upgrade mode, and prefetch gating policy."""

    name: str
    hot_format: str = "fp8"
    warm_format: str = "nvfp4"
    cold_format: str = "hqq_w2_g64"
    hot_gpu_count: int = 16
    warm_ram_count: int | None = 112
    upgrade_mode: UpgradeMode = "degraded_first"
    master_copy_on_nvme: bool = True
    store_warm_on_nvme: bool = True
    upgrade_freq_threshold: int = 2
    hot_freq_threshold: int = 4
    upgrade_idle_only: bool = True
    prefetch_in_cold_format: bool = False
    confidence_threshold: float = 0.0
    conf_true_mean: float = 0.80
    conf_false_mean: float = 0.45
    conf_std: float = 0.18
    ssd_static_hot_count: int | None = None
    ssd_static_warm_count: int | None = None

    def __post_init__(self) -> None:
        hot_spec = _validate_format_name(self.hot_format)
        warm_spec = _validate_format_name(self.warm_format)
        cold_spec = _validate_format_name(self.cold_format)
        if not (hot_spec.effective_bpw >= warm_spec.effective_bpw >= cold_spec.effective_bpw):
            raise ValueError(
                "Format bit-widths must be non-increasing (hot >= warm >= cold), got "
                f"{hot_spec.effective_bpw} / {warm_spec.effective_bpw} / {cold_spec.effective_bpw}"
            )
        if self.hot_gpu_count < 0:
            raise ValueError("hot_gpu_count must be non-negative")
        if self.warm_ram_count is not None and self.warm_ram_count < 0:
            raise ValueError("warm_ram_count must be non-negative or None")
        if self.upgrade_mode not in ("none", "degraded_first", "block_for_upgrade"):
            raise ValueError(f"Unsupported upgrade_mode {self.upgrade_mode!r}")
        if self.upgrade_mode != "none" and not self.master_copy_on_nvme:
            raise ValueError("master_copy_on_nvme must be True when upgrade_mode != 'none'")
        if self.upgrade_freq_threshold < 1:
            raise ValueError("upgrade_freq_threshold must be >= 1")
        if self.hot_freq_threshold < 1:
            raise ValueError("hot_freq_threshold must be >= 1")
        if not (0.0 <= self.confidence_threshold <= 1.0):
            raise ValueError("confidence_threshold must be in [0.0, 1.0]")
        if self.conf_std < 0.0:
            raise ValueError("conf_std must be non-negative")
        if self.ssd_static_hot_count is not None and self.ssd_static_hot_count < 0:
            raise ValueError("ssd_static_hot_count must be non-negative or None")
        if self.ssd_static_warm_count is not None and self.ssd_static_warm_count < 0:
            raise ValueError("ssd_static_warm_count must be non-negative or None")

    @property
    def is_uniform(self) -> bool:
        return self.hot_format == self.warm_format == self.cold_format

    @property
    def master_format(self) -> str:
        # __post_init__ enforces hot >= warm >= cold bpw.
        return self.hot_format


@dataclass(frozen=True)
class SSDFootprint:
    """Explicit per-layer NVMe footprint and effective cache-slot accounting (analytical)."""

    policy_name: str
    distinct_formats: tuple[str, ...]
    base_fp8_gb: float
    master_plus_cold_gb: float
    master_plus_cold_mult: float
    all_distinct_copies_gb: float
    all_distinct_copies_mult: float
    static_partitioned_gb: float
    static_partitioned_mult: float
    eq_gpu_slots_hot: int
    eq_gpu_slots_warm: int
    eq_gpu_slots_cold: int
    eq_ram_slots_hot: int
    eq_ram_slots_warm: int
    eq_ram_slots_cold: int


def compute_ssd_footprint(config: TierConfig, policy: DynamicPrecisionPolicy) -> SSDFootprint:
    """Compute analytical per-layer SSD storage multipliers and equivalent slot capacities."""
    base_b = config.expert_size_bytes
    gpu_budget = config.gpu_slots * base_b
    ram_budget = config.ram_slots * base_b
    n_exp = config.num_experts

    hot_spec = PRECISION_FORMATS[policy.hot_format]
    warm_spec = PRECISION_FORMATS[policy.warm_format]
    cold_spec = PRECISION_FORMATS[policy.cold_format]

    hot_b = hot_spec.expert_bytes(base_b)
    warm_b = warm_spec.expert_bytes(base_b)
    cold_b = cold_spec.expert_bytes(base_b)

    distinct_names: list[str] = []
    for nm in (policy.hot_format, policy.warm_format, policy.cold_format):
        if nm not in distinct_names:
            distinct_names.append(nm)

    base_total_b = n_exp * base_b

    # Dual-copy master + fast cold copy (matches ~1.3125x for FP8 + 2.5 bpp).
    mc_bpw = hot_spec.effective_bpw + (
        cold_spec.effective_bpw if policy.cold_format != policy.hot_format else 0.0
    )
    mc_bytes = int(round(n_exp * base_b * (mc_bpw / 8.0)))

    # Materializing every distinct format on NVMe (e.g., FP8 + NVFP4 + 2.5b = 1.875x).
    all_bpw = sum(PRECISION_FORMATS[nm].effective_bpw for nm in distinct_names)
    all_bytes = int(round(n_exp * base_b * (all_bpw / 8.0)))

    # Static offline partition: hot_count + warm_count + remaining cold experts.
    s_hot = min(n_exp, policy.hot_gpu_count if policy.ssd_static_hot_count is None else policy.ssd_static_hot_count)
    rem_after_hot = n_exp - s_hot
    if policy.ssd_static_warm_count is not None:
        s_warm = min(rem_after_hot, policy.ssd_static_warm_count)
    elif policy.warm_ram_count is not None:
        s_warm = min(rem_after_hot, policy.warm_ram_count)
    else:
        s_warm = rem_after_hot
    s_cold = rem_after_hot - s_warm
    static_bytes = s_hot * hot_b + s_warm * warm_b + s_cold * cold_b

    return SSDFootprint(
        policy_name=policy.name,
        distinct_formats=tuple(distinct_names),
        base_fp8_gb=base_total_b / 1e9,
        master_plus_cold_gb=mc_bytes / 1e9,
        master_plus_cold_mult=mc_bytes / base_total_b if base_total_b > 0 else 0.0,
        all_distinct_copies_gb=all_bytes / 1e9,
        all_distinct_copies_mult=all_bytes / base_total_b if base_total_b > 0 else 0.0,
        static_partitioned_gb=static_bytes / 1e9,
        static_partitioned_mult=static_bytes / base_total_b if base_total_b > 0 else 0.0,
        eq_gpu_slots_hot=gpu_budget // hot_b if hot_b > 0 else 0,
        eq_gpu_slots_warm=gpu_budget // warm_b if warm_b > 0 else 0,
        eq_gpu_slots_cold=gpu_budget // cold_b if cold_b > 0 else 0,
        eq_ram_slots_hot=ram_budget // hot_b if hot_b > 0 else 0,
        eq_ram_slots_warm=ram_budget // warm_b if warm_b > 0 else 0,
        eq_ram_slots_cold=ram_budget // cold_b if cold_b > 0 else 0,
    )


@dataclass(frozen=True)
class BankQuantStats:
    """Measured CPU synthetic quantization error bank across ``num_experts`` matrices."""

    format_name: str
    effective_bpw: float
    num_experts: int
    matrix_shape: tuple[int, int]
    per_expert_weight_sig: np.ndarray
    per_expert_weight_err: np.ndarray
    per_expert_output_sig: np.ndarray
    per_expert_output_err: np.ndarray
    per_expert_weight_sqnr_db: np.ndarray
    per_expert_output_sqnr_db: np.ndarray
    mean_weight_sqnr_db: float
    mean_output_sqnr_db: float
    quant_time_ms: float


def _quantize_and_dequantize(
    w: torch.Tensor,
    x_cal: torch.Tensor,
    spec: PrecisionFormatSpec,
) -> tuple[torch.Tensor, float]:
    fam = spec.quant_family
    if fam == "fp8":
        amax = w.abs().amax()
        if float(amax.item()) == 0.0:
            return torch.zeros_like(w), 8.0
        scale = amax / FP8_E4M3_MAX
        return quantize_fp8_e4m3(w / scale) * scale, 8.0
    if fam == "nvfp4":
        q = quantize_nvfp4(w, block_size=spec.group_size)
        return dequantize_nvfp4(q), q.bits_per_element
    if fam == "mxfp4":
        q = quantize_mxfp4(w, block_size=spec.group_size)
        return dequantize_mxfp4(q), q.bits_per_element
    if fam == "mixfp4":
        q = quantize_mixfp4(w, block_size=spec.group_size)
        return dequantize_mixfp4(q), q.bits_per_element
    if fam == "rtn":
        q = quantize_rtn(w, bits=spec.bits, group_size=spec.group_size)
        return dequantize_weight(q), q.effective_bits_per_weight
    if fam == "awq":
        q = quantize_awq(w, x_cal, bits=spec.bits, group_size=spec.group_size, n_grid=10)
        return dequantize_weight(q), q.effective_bits_per_weight
    if fam == "gptq":
        q = quantize_gptq(w, x_cal, bits=spec.bits, group_size=spec.group_size, block_size=max(32, spec.group_size))
        return dequantize_weight(q), q.effective_bits_per_weight
    if fam == "hqq":
        q = quantize_hqq(w, bits=spec.bits, group_size=spec.group_size, iters=12)
        return dequantize_weight(q), q.effective_bits_per_weight
    raise ValueError(f"Unsupported quant_family {fam!r}")


def _sig_and_err(ref: torch.Tensor, approx: torch.Tensor) -> tuple[float, float, float]:
    metrics = compute_error_metrics(ref, approx)
    rf = ref.reshape(-1).to(dtype=torch.float64)
    sig_pow = float((rf * rf).sum().item())
    err_pow = metrics["mse"] * float(rf.numel())
    return sig_pow, err_pow, metrics["sqnr_db"]


def measure_expert_bank_quantization(
    format_names: Sequence[str],
    num_experts: int = 384,
    out_features: int = 64,
    in_features: int = 64,
    n_cal: int = 128,
    n_eval: int = 64,
    weight_df: float = 3.5,
    seed: int = 0,
) -> dict[str, BankQuantStats]:
    """Measure real CPU weight and activation-output SQNR across a synthetic expert bank.

    Uses :func:`inference_frontier.weight_quant.generate_synthetic_layer` for
    heavy-tailed Student-t weights (``df=3.5``) and correlated outlier-channel
    activations shared across the layer's routed experts, matching a single MoE
    layer's residual-stream input distribution.
    """
    torch.set_num_threads(1)
    if num_experts <= 0:
        raise ValueError("num_experts must be positive")
    specs = [_validate_format_name(nm) for nm in dict.fromkeys(format_names)]

    base_layer = generate_synthetic_layer(
        out_features=out_features,
        in_features=in_features,
        n_cal=n_cal,
        n_eval=n_eval,
        weight_df=weight_df,
        act_rank_frac=0.25,
        act_noise_std=0.25,
        seed=seed,
    )
    x_cal = base_layer["x_cal"]
    x_eval = base_layer["x_eval"]

    # Reuse generate_synthetic_layer with minimal activation draws for each expert matrix.
    weights: list[torch.Tensor] = [base_layer["w"]]
    for e_idx in range(1, num_experts):
        w_e = generate_synthetic_layer(
            out_features=out_features,
            in_features=in_features,
            n_cal=1,
            n_eval=1,
            weight_df=weight_df,
            act_rank_frac=None,
            seed=seed + 10_000 + e_idx,
        )["w"]
        weights.append(w_e)
    y_refs = [F.linear(x_eval, w_e) for w_e in weights]

    results: dict[str, BankQuantStats] = {}
    for spec in specs:
        w_sig = np.zeros(num_experts, dtype=np.float64)
        w_err = np.zeros(num_experts, dtype=np.float64)
        y_sig = np.zeros(num_experts, dtype=np.float64)
        y_err = np.zeros(num_experts, dtype=np.float64)
        w_sqnr = np.zeros(num_experts, dtype=np.float64)
        y_sqnr = np.zeros(num_experts, dtype=np.float64)

        t0 = time.perf_counter()
        measured_bpw = spec.effective_bpw
        for e_idx, (w_e, y_ref) in enumerate(zip(weights, y_refs)):
            w_hat, bpw = _quantize_and_dequantize(w_e, x_cal, spec)
            measured_bpw = bpw
            y_hat = F.linear(x_eval, w_hat)
            w_sig[e_idx], w_err[e_idx], w_sqnr[e_idx] = _sig_and_err(w_e, w_hat)
            y_sig[e_idx], y_err[e_idx], y_sqnr[e_idx] = _sig_and_err(y_ref, y_hat)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        results[spec.name] = BankQuantStats(
            format_name=spec.name,
            effective_bpw=measured_bpw,
            num_experts=num_experts,
            matrix_shape=(out_features, in_features),
            per_expert_weight_sig=w_sig,
            per_expert_weight_err=w_err,
            per_expert_output_sig=y_sig,
            per_expert_output_err=y_err,
            per_expert_weight_sqnr_db=w_sqnr,
            per_expert_output_sqnr_db=y_sqnr,
            mean_weight_sqnr_db=float(np.mean(w_sqnr)),
            mean_output_sqnr_db=float(np.mean(y_sqnr)),
            quant_time_ms=elapsed_ms,
        )
    return results


@dataclass(frozen=True)
class DynamicPrecisionResult:
    """Summary metrics from an analytical 3-tier dynamic-precision MoE simulation."""

    policy_name: str
    num_tokens: int
    num_layers: int
    total_lookups: int
    gpu_hits: int
    ram_hits: int
    nvme_misses: int
    gpu_hit_rate: float
    ram_hit_rate: float
    nvme_miss_rate: float
    fast_tier_hit_rate: float
    pcie_bytes: int
    nvme_bytes: int
    mean_step_latency_ms: float
    p95_step_latency_ms: float
    total_latency_ms: float
    tokens_per_sec: float
    gpu_budget_bytes: int
    ram_budget_bytes: int
    max_gpu_bytes_used: int
    max_ram_bytes_used: int
    max_gpu_occupancy: int
    max_ram_occupancy: int
    lookahead_depth: int = 0
    p_hit: float = 0.0
    base_policy: str = "lfu"
    router_predictions: int = 0
    router_correct: int = 0
    prefetch_issued: int = 0
    prefetch_hits: int = 0
    prefetch_wasted: int = 0
    prefetch_full_hits: int = 0
    prefetch_partial_hits: int = 0
    prefetch_skipped_confidence: int = 0
    prefetch_pcie_bytes: int = 0
    prefetch_nvme_bytes: int = 0
    wasted_pcie_bytes: int = 0
    wasted_nvme_bytes: int = 0
    contention_stall_ms: float = 0.0
    upgrades_issued: int = 0
    upgrades_completed: int = 0
    upgrade_pcie_bytes: int = 0
    upgrade_nvme_bytes: int = 0
    degraded_serves: int = 0
    served_counts_by_format: dict[str, int] = None  # type: ignore[assignment]
    effective_served_bpw: float = 0.0
    activation_weighted_weight_sqnr_db: float | None = None
    activation_weighted_output_sqnr_db: float | None = None
    mean_lookup_output_sqnr_db: float | None = None
    p05_lookup_output_sqnr_db: float | None = None
    min_lookup_output_sqnr_db: float | None = None
    ssd_footprint: SSDFootprint | None = None
    notes: str = ""

    @property
    def pcie_gb(self) -> float:
        return self.pcie_bytes / 1_000_000_000.0

    @property
    def nvme_gb(self) -> float:
        return self.nvme_bytes / 1_000_000_000.0

    @property
    def total_bandwidth_gb(self) -> float:
        return (self.pcie_bytes + self.nvme_bytes) / 1_000_000_000.0

    @property
    def wasted_pcie_gb(self) -> float:
        return self.wasted_pcie_bytes / 1_000_000_000.0

    @property
    def wasted_nvme_gb(self) -> float:
        return self.wasted_nvme_bytes / 1_000_000_000.0

    @property
    def wasted_bandwidth_gb(self) -> float:
        return (self.wasted_pcie_bytes + self.wasted_nvme_bytes) / 1_000_000_000.0

    @property
    def upgrade_bandwidth_gb(self) -> float:
        return (self.upgrade_pcie_bytes + self.upgrade_nvme_bytes) / 1_000_000_000.0

    @property
    def router_recall(self) -> float:
        return (self.router_correct / self.router_predictions) if self.router_predictions > 0 else 0.0

    @property
    def prefetch_accuracy(self) -> float:
        return (self.prefetch_hits / self.prefetch_issued) if self.prefetch_issued > 0 else 0.0


@dataclass
class _DynStagedEntry:
    target_step: int
    expert_id: int
    target_tier: Literal["gpu", "ram"]
    fmt: str
    ready_at_ms: float
    pcie_bytes: int
    nvme_bytes: int


def _transfer_ms(n_bytes: int, bw_gbps: float) -> float:
    return (n_bytes / 1_000_000.0) / bw_gbps


def _static_format_for_expert(eid: int, policy: DynamicPrecisionPolicy) -> str:
    if eid < policy.hot_gpu_count:
        return policy.hot_format
    if policy.warm_ram_count is None:
        return policy.warm_format
    if eid < policy.hot_gpu_count + policy.warm_ram_count:
        return policy.warm_format
    return policy.cold_format


def _uncontended_demand_ms(
    demand_ram_pcie_ms: list[float],
    demand_nvme_pairs: list[tuple[float, float]],
) -> float:
    """Exact uncontended pipelined completion time for variable-size demand transfers."""
    if not demand_ram_pcie_ms and not demand_nvme_pairs:
        return 0.0
    n_bus = _BusQueue()
    p_bus = _BusQueue()
    done = 0.0
    for p_ms in demand_ram_pcie_ms:
        _, p_end = p_bus.reserve(0.0, p_ms)
        if p_end > done:
            done = p_end
    for n_ms, p_ms in demand_nvme_pairs:
        _, n_end = n_bus.reserve(0.0, n_ms)
        _, p_end = p_bus.reserve(n_end, p_ms)
        if p_end > done:
            done = p_end
    return done


def _compute_sqnr_summary(
    served_ef: dict[tuple[int, str], int],
    bank_stats: dict[str, BankQuantStats] | None,
) -> tuple[float | None, float | None, float | None, float | None, float | None]:
    if bank_stats is None or not served_ef:
        return None, None, None, None, None

    total_w_sig = 0.0
    total_w_err = 0.0
    total_y_sig = 0.0
    total_y_err = 0.0
    sqnr_vals: list[float] = []
    sqnr_weights: list[int] = []

    for (eid, fmt), count in served_ef.items():
        if count <= 0:
            continue
        if fmt not in bank_stats:
            raise ValueError(f"bank_stats missing format {fmt!r}")
        bs = bank_stats[fmt]
        if not (0 <= eid < bs.num_experts):
            raise ValueError(f"expert id {eid} out of range for bank_stats[{fmt!r}] (n={bs.num_experts})")
        c_f = float(count)
        total_w_sig += c_f * float(bs.per_expert_weight_sig[eid])
        total_w_err += c_f * float(bs.per_expert_weight_err[eid])
        total_y_sig += c_f * float(bs.per_expert_output_sig[eid])
        total_y_err += c_f * float(bs.per_expert_output_err[eid])
        sqnr_vals.append(float(bs.per_expert_output_sqnr_db[eid]))
        sqnr_weights.append(count)

    if not sqnr_weights:
        return None, None, None, None, None

    def _pooled_db(sig: float, err: float) -> float:
        if err == 0.0:
            return float("inf")
        if sig == 0.0:
            return float("-inf")
        return 10.0 * math.log10(sig / err)

    vals_arr = np.asarray(sqnr_vals, dtype=np.float64)
    wts_arr = np.asarray(sqnr_weights, dtype=np.float64)
    order = np.argsort(vals_arr)
    sorted_vals = vals_arr[order]
    cum_wts = np.cumsum(wts_arr[order]) / float(wts_arr.sum())
    p05_idx = int(np.searchsorted(cum_wts, 0.05, side="left"))
    p05_idx = min(p05_idx, len(sorted_vals) - 1)

    mean_out_db = float((vals_arr * wts_arr).sum() / float(wts_arr.sum()))
    return (
        _pooled_db(total_w_sig, total_w_err),
        _pooled_db(total_y_sig, total_y_err),
        mean_out_db,
        float(sorted_vals[p05_idx]),
        float(sorted_vals[0]),
    )


def simulate_dynamic_precision_moe(
    trace: Sequence[Sequence[Sequence[int]]],
    config: TierConfig | None = None,
    policy: DynamicPrecisionPolicy | None = None,
    lookahead: LookaheadConfig | None = None,
    bank_stats: dict[str, BankQuantStats] | None = None,
) -> DynamicPrecisionResult:
    """Simulate a multi-layer byte-budgeted 3-tier MoE cache with dynamic precision and lookahead.

    Invariants enforced on every step:
    - ``gpu_fmt[l]`` and ``ram_fmt[l]`` are strictly disjoint per layer ``l``.
    - ``sum(bytes(gpu_fmt[l])) <= config.gpu_slots * config.expert_size_bytes``.
    - ``sum(bytes(ram_fmt[l])) <= config.ram_slots * config.expert_size_bytes``.
    - ``gpu_hits + ram_hits + nvme_misses == total_lookups``.
    - ``prefetch_hits + prefetch_wasted == prefetch_issued``.

    When ``policy`` uses uniform ``"fp8"``, ``upgrade_mode="none"``, and
    ``confidence_threshold=0.0``, behavior matches
    :func:`inference_frontier.moe_prefetch.simulate_router_lookahead` identically.
    """
    cfg = config if config is not None else TierConfig()
    pol = policy if policy is not None else DynamicPrecisionPolicy(name="hybrid_fp8_nvfp4_w2")
    lh = lookahead if lookahead is not None else LookaheadConfig(lookahead_depth=0)
    ssd_fp = compute_ssd_footprint(cfg, pol)

    base_expert_bytes = cfg.expert_size_bytes
    gpu_budget = cfg.gpu_slots * base_expert_bytes
    ram_budget = cfg.ram_slots * base_expert_bytes

    num_tokens = len(trace)
    if num_tokens == 0:
        return DynamicPrecisionResult(
            policy_name=pol.name,
            num_tokens=0,
            num_layers=0,
            total_lookups=0,
            gpu_hits=0,
            ram_hits=0,
            nvme_misses=0,
            gpu_hit_rate=0.0,
            ram_hit_rate=0.0,
            nvme_miss_rate=0.0,
            fast_tier_hit_rate=0.0,
            pcie_bytes=0,
            nvme_bytes=0,
            mean_step_latency_ms=0.0,
            p95_step_latency_ms=0.0,
            total_latency_ms=0.0,
            tokens_per_sec=0.0,
            gpu_budget_bytes=gpu_budget,
            ram_budget_bytes=ram_budget,
            max_gpu_bytes_used=0,
            max_ram_bytes_used=0,
            max_gpu_occupancy=0,
            max_ram_occupancy=0,
            lookahead_depth=lh.lookahead_depth,
            p_hit=lh.p_hit,
            base_policy=lh.base_policy,
            served_counts_by_format={},
            ssd_footprint=ssd_fp,
        )

    num_layers = len(trace[0])
    if num_layers == 0:
        raise ValueError("trace must contain at least one layer")
    total_steps = num_tokens * num_layers

    for t_idx in range(num_tokens):
        if len(trace[t_idx]) != num_layers:
            raise ValueError(f"token {t_idx} has {len(trace[t_idx])} layers; expected {num_layers}")
        for l_idx in range(num_layers):
            for eid in trace[t_idx][l_idx]:
                if not (0 <= int(eid) < cfg.num_experts):
                    raise ValueError(f"expert id {eid} out of range [0, {cfg.num_experts})")

    rng = np.random.default_rng(lh.seed)
    conf_rng = np.random.default_rng(lh.seed + 999_983)

    fmt_bytes_map: dict[str, int] = {
        nm: spec.expert_bytes(base_expert_bytes) for nm, spec in PRECISION_FORMATS.items()
    }
    fmt_bpw_map: dict[str, float] = {nm: spec.effective_bpw for nm, spec in PRECISION_FORMATS.items()}

    hot_fmt = pol.hot_format
    warm_fmt = pol.warm_format
    cold_fmt = pol.cold_format
    master_fmt = pol.master_format
    master_bytes = fmt_bytes_map[master_fmt]
    cold_bytes = fmt_bytes_map[cold_fmt]
    hbm_ms = cfg.hbm_transfer_ms
    prefetch_cap = cfg.active_k if lh.max_prefetch_per_layer is None else lh.max_prefetch_per_layer

    def _nvme_fetch_bytes(target_fmt: str) -> int:
        if target_fmt == cold_fmt:
            return cold_bytes
        if target_fmt == warm_fmt and pol.store_warm_on_nvme:
            return fmt_bytes_map[warm_fmt]
        return master_bytes

    def _is_higher_fmt(cand: str, cur: str) -> bool:
        return fmt_bpw_map[cand] > fmt_bpw_map[cur] + 1e-12

    # Per-layer exclusive resident cache state.
    gpu_cache: list[OrderedDict[int, str]] = [OrderedDict() for _ in range(num_layers)]
    ram_cache: list[OrderedDict[int, str]] = [OrderedDict() for _ in range(num_layers)]
    gpu_used: list[int] = [0] * num_layers
    ram_used: list[int] = [0] * num_layers
    freq = np.zeros((num_layers, cfg.num_experts), dtype=np.int64)
    last_used = np.full((num_layers, cfg.num_experts), -1, dtype=np.int64)

    marginal_cdfs: list[np.ndarray] | None = None
    if lh.mispred_mode == "marginal" and lh.lookahead_depth > 0:
        marginal_cdfs = []
        for l_idx in range(num_layers):
            counts = np.ones(cfg.num_experts, dtype=np.float64)
            for t_idx in range(num_tokens):
                for eid in trace[t_idx][l_idx]:
                    counts[int(eid)] += 1.0
            probs = counts / counts.sum()
            cdf = np.cumsum(probs)
            cdf[-1] = 1.0
            marginal_cdfs.append(cdf)

    staged_by_step: dict[int, dict[int, _DynStagedEntry]] = {}
    inflight_upgrades: dict[tuple[int, int], tuple[str, float]] = {}
    queued_upgrades: OrderedDict[tuple[int, int], str] = OrderedDict()

    sim_time_ms = 0.0
    nvme_bus = _BusQueue()
    pcie_bus = _BusQueue()

    gpu_hits = 0
    ram_hits = 0
    nvme_misses = 0
    pcie_bytes = 0
    nvme_bytes = 0
    max_gpu_bytes_used = 0
    max_ram_bytes_used = 0
    max_gpu_occ = 0
    max_ram_occ = 0

    router_predictions = 0
    router_correct = 0
    prefetch_issued = 0
    prefetch_hits = 0
    prefetch_wasted = 0
    prefetch_full_hits = 0
    prefetch_partial_hits = 0
    prefetch_skipped_confidence = 0
    prefetch_pcie_bytes = 0
    prefetch_nvme_bytes = 0
    wasted_pcie_bytes = 0
    wasted_nvme_bytes = 0
    contention_stall_ms = 0.0

    upgrades_issued = 0
    upgrades_completed = 0
    upgrade_pcie_bytes = 0
    upgrade_nvme_bytes = 0
    degraded_serves = 0

    served_counts: dict[str, int] = {}
    served_ef: dict[tuple[int, str], int] = {}
    step_latencies: list[float] = []

    def _score(l_idx: int, eid: int) -> tuple[int, int]:
        return (int(freq[l_idx, eid]), int(last_used[l_idx, eid]))

    def _downward_demote_fmt(cur_fmt: str, cap_fmt: str) -> str:
        # Only drop precision downward when a master copy exists on NVMe (or uniform).
        if not pol.master_copy_on_nvme or pol.is_uniform:
            return cur_fmt
        return cap_fmt if fmt_bpw_map[cur_fmt] > fmt_bpw_map[cap_fmt] else cur_fmt

    def _set_tier_entry(
        tier_map: OrderedDict[int, str],
        used_arr: list[int],
        l_idx: int,
        eid: int,
        fmt: str,
    ) -> None:
        old = tier_map.get(eid)
        if old is not None:
            used_arr[l_idx] -= fmt_bytes_map[old]
        tier_map[eid] = fmt
        used_arr[l_idx] += fmt_bytes_map[fmt]

    def _remove_tier_entry(
        tier_map: OrderedDict[int, str],
        used_arr: list[int],
        l_idx: int,
        eid: int,
    ) -> str | None:
        old = tier_map.pop(eid, None)
        if old is not None:
            used_arr[l_idx] -= fmt_bytes_map[old]
        return old

    def _admit_ram_lfu(l_idx: int, eid: int, fmt: str, step_active: set[int]) -> None:
        if ram_budget <= 0:
            return
        ram_map = ram_cache[l_idx]
        if eid in ram_map:
            return
        eff_fmt = _downward_demote_fmt(fmt, warm_fmt)
        need_b = fmt_bytes_map[eff_fmt]
        if need_b > ram_budget:
            return
        if ram_used[l_idx] + need_b <= ram_budget:
            _set_tier_entry(ram_map, ram_used, l_idx, eid, eff_fmt)
            return

        incoming_key = _score(l_idx, eid)
        candidates = [x for x in ram_map if x not in step_active]
        candidates.sort(key=lambda x: (_score(l_idx, x), x))
        freed = 0
        victims: list[int] = []
        avail = ram_budget - ram_used[l_idx]
        for v in candidates:
            if incoming_key < _score(l_idx, v):
                break
            victims.append(v)
            freed += fmt_bytes_map[ram_map[v]]
            if avail + freed >= need_b:
                break
        if avail + freed >= need_b:
            for v in victims:
                _remove_tier_entry(ram_map, ram_used, l_idx, v)
            _set_tier_entry(ram_map, ram_used, l_idx, eid, eff_fmt)

    def _admit_gpu_lfu(l_idx: int, eid: int, fmt: str, was_ram: bool, step_active: set[int]) -> None:
        g_map = gpu_cache[l_idx]
        r_map = ram_cache[l_idx]
        if eid in g_map:
            return
        need_b = fmt_bytes_map[fmt]
        incoming_key = _score(l_idx, eid)

        if gpu_budget > 0 and need_b <= gpu_budget:
            avail = gpu_budget - gpu_used[l_idx]
            if avail >= need_b:
                if was_ram:
                    _remove_tier_entry(r_map, ram_used, l_idx, eid)
                _set_tier_entry(g_map, gpu_used, l_idx, eid, fmt)
                return

            candidates = [x for x in g_map if x not in step_active]
            candidates.sort(key=lambda x: (_score(l_idx, x), x))
            freed = 0
            victims: list[int] = []
            for v in candidates:
                if incoming_key < _score(l_idx, v):
                    break
                victims.append(v)
                freed += fmt_bytes_map[g_map[v]]
                if avail + freed >= need_b:
                    break
            if avail + freed >= need_b:
                evicted: list[tuple[int, str]] = []
                for v in victims:
                    v_fmt = _remove_tier_entry(g_map, gpu_used, l_idx, v)
                    if v_fmt is not None:
                        evicted.append((v, v_fmt))
                if was_ram:
                    _remove_tier_entry(r_map, ram_used, l_idx, eid)
                _set_tier_entry(g_map, gpu_used, l_idx, eid, fmt)
                # Demote evicted GPU experts into RAM (respecting RAM byte budget).
                for v, v_fmt in evicted:
                    if was_ram and ram_budget > 0:
                        d_fmt = _downward_demote_fmt(v_fmt, warm_fmt)
                        if ram_used[l_idx] + fmt_bytes_map[d_fmt] <= ram_budget:
                            _set_tier_entry(r_map, ram_used, l_idx, v, d_fmt)
                            continue
                    _admit_ram_lfu(l_idx, v, v_fmt, step_active)
                return

        if not was_ram:
            _admit_ram_lfu(l_idx, eid, fmt, step_active)

    def _admit_lru(l_idx: int, eid: int, fmt: str) -> None:
        g_map = gpu_cache[l_idx]
        r_map = ram_cache[l_idx]
        if eid in g_map:
            return
        was_ram = eid in r_map
        if was_ram:
            _remove_tier_entry(r_map, ram_used, l_idx, eid)
        need_b = fmt_bytes_map[fmt]
        if gpu_budget > 0 and need_b <= gpu_budget:
            while gpu_used[l_idx] + need_b > gpu_budget and g_map:
                ev_id, ev_fmt = g_map.popitem(last=False)
                gpu_used[l_idx] -= fmt_bytes_map[ev_fmt]
                if ram_budget > 0:
                    d_fmt = _downward_demote_fmt(ev_fmt, warm_fmt)
                    d_b = fmt_bytes_map[d_fmt]
                    if d_b <= ram_budget:
                        while ram_used[l_idx] + d_b > ram_budget and r_map:
                            old_r, old_rf = r_map.popitem(last=False)
                            ram_used[l_idx] -= fmt_bytes_map[old_rf]
                            del old_r
                        _set_tier_entry(r_map, ram_used, l_idx, ev_id, d_fmt)
            _set_tier_entry(g_map, gpu_used, l_idx, eid, fmt)
        elif ram_budget > 0 and not was_ram:
            d_fmt = _downward_demote_fmt(fmt, warm_fmt)
            d_b = fmt_bytes_map[d_fmt]
            if d_b <= ram_budget:
                while ram_used[l_idx] + d_b > ram_budget and r_map:
                    old_r, old_rf = r_map.popitem(last=False)
                    ram_used[l_idx] -= fmt_bytes_map[old_rf]
                    del old_r
                _set_tier_entry(r_map, ram_used, l_idx, eid, d_fmt)

    def _enforce_hot_warm_caps(l_idx: int, step_active: set[int]) -> None:
        if pol.is_uniform or not pol.master_copy_on_nvme:
            return
        g_map = gpu_cache[l_idx]
        if hot_fmt != warm_fmt:
            hot_ids = [x for x, f in g_map.items() if f == hot_fmt]
            if len(hot_ids) > pol.hot_gpu_count:
                hot_ids.sort(key=lambda x: _score(l_idx, x))
                excess = len(hot_ids) - pol.hot_gpu_count
                for x in hot_ids:
                    if excess <= 0:
                        break
                    if x in step_active:
                        continue
                    _set_tier_entry(g_map, gpu_used, l_idx, x, warm_fmt)
                    excess -= 1
                if excess > 0:
                    for x in hot_ids:
                        if excess <= 0:
                            break
                        if g_map.get(x) == hot_fmt:
                            _set_tier_entry(g_map, gpu_used, l_idx, x, warm_fmt)
                            excess -= 1

        if pol.warm_ram_count is not None and warm_fmt != cold_fmt:
            r_map = ram_cache[l_idx]
            warm_ids = [x for x, f in r_map.items() if f != cold_fmt]
            if len(warm_ids) > pol.warm_ram_count:
                warm_ids.sort(key=lambda x: _score(l_idx, x))
                excess = len(warm_ids) - pol.warm_ram_count
                for x in warm_ids:
                    if excess <= 0:
                        break
                    if x in step_active:
                        continue
                    _set_tier_entry(r_map, ram_used, l_idx, x, cold_fmt)
                    excess -= 1

    def _desired_format(l_idx: int, eid: int, next_freq: int) -> str:
        if pol.is_uniform:
            return hot_fmt
        if pol.upgrade_mode == "none":
            return _static_format_for_expert(eid, pol)

        g_map = gpu_cache[l_idx]
        r_map = ram_cache[l_idx]

        # Check hot GPU eligibility.
        if next_freq >= pol.hot_freq_threshold and pol.hot_gpu_count > 0:
            if eid in g_map and g_map[eid] == hot_fmt:
                return hot_fmt
            hot_in_gpu = [x for x, f in g_map.items() if f == hot_fmt]
            if len(hot_in_gpu) < pol.hot_gpu_count:
                return hot_fmt
            coldest_hot = _min_key_victim(set(hot_in_gpu), lambda x: _score(l_idx, x))
            if coldest_hot is not None and (next_freq, last_used[l_idx, eid]) >= _score(l_idx, coldest_hot):
                return hot_fmt

        if next_freq >= pol.upgrade_freq_threshold:
            if eid in g_map:
                return warm_fmt
            if eid in r_map and pol.warm_ram_count == 0:
                return cold_fmt
            if pol.warm_ram_count is None or pol.warm_ram_count > 0:
                return warm_fmt
        return cold_fmt

    def _try_apply_upgrade(l_idx: int, eid: int, target_fmt: str, step_active: set[int]) -> bool:
        need_b = fmt_bytes_map[target_fmt]
        g_map = gpu_cache[l_idx]
        r_map = ram_cache[l_idx]
        if eid in g_map:
            cur_fmt = g_map[eid]
            if not _is_higher_fmt(target_fmt, cur_fmt):
                return False
            extra_b = need_b - fmt_bytes_map[cur_fmt]
            if gpu_used[l_idx] + extra_b <= gpu_budget:
                _set_tier_entry(g_map, gpu_used, l_idx, eid, target_fmt)
                _enforce_hot_warm_caps(l_idx, step_active)
                return True
            # Make room by downgrading excess hot items or evicting lowest-scoring non-active items.
            _enforce_hot_warm_caps(l_idx, step_active)
            if gpu_used[l_idx] + extra_b <= gpu_budget:
                _set_tier_entry(g_map, gpu_used, l_idx, eid, target_fmt)
                return True
            my_key = _score(l_idx, eid)
            cands = [x for x in g_map if x != eid and x not in step_active]
            cands.sort(key=lambda x: _score(l_idx, x))
            freed = 0
            victims: list[int] = []
            avail = gpu_budget - gpu_used[l_idx]
            for v in cands:
                if my_key < _score(l_idx, v):
                    break
                victims.append(v)
                freed += fmt_bytes_map[g_map[v]]
                if avail + freed >= extra_b:
                    break
            if avail + freed >= extra_b:
                for v in victims:
                    v_fmt = _remove_tier_entry(g_map, gpu_used, l_idx, v)
                    if v_fmt is not None:
                        _admit_ram_lfu(l_idx, v, v_fmt, step_active)
                _set_tier_entry(g_map, gpu_used, l_idx, eid, target_fmt)
                _enforce_hot_warm_caps(l_idx, step_active)
                return True
            return False

        if eid in r_map:
            cur_fmt = r_map[eid]
            if not _is_higher_fmt(target_fmt, cur_fmt):
                return False
            capped_fmt = _downward_demote_fmt(target_fmt, warm_fmt)
            if not _is_higher_fmt(capped_fmt, cur_fmt):
                return False
            extra_b = fmt_bytes_map[capped_fmt] - fmt_bytes_map[cur_fmt]
            if ram_used[l_idx] + extra_b <= ram_budget:
                _set_tier_entry(r_map, ram_used, l_idx, eid, capped_fmt)
                _enforce_hot_warm_caps(l_idx, step_active)
                return True
            my_key = _score(l_idx, eid)
            cands = [x for x in r_map if x != eid and x not in step_active]
            cands.sort(key=lambda x: _score(l_idx, x))
            freed = 0
            victims = []
            avail = ram_budget - ram_used[l_idx]
            for v in cands:
                if my_key < _score(l_idx, v):
                    break
                victims.append(v)
                freed += fmt_bytes_map[r_map[v]]
                if avail + freed >= extra_b:
                    break
            if avail + freed >= extra_b:
                for v in victims:
                    _remove_tier_entry(r_map, ram_used, l_idx, v)
                _set_tier_entry(r_map, ram_used, l_idx, eid, capped_fmt)
                _enforce_hot_warm_caps(l_idx, step_active)
                return True
        return False

    def _predict_experts_with_conf(target_layer: int, true_experts: list[int]) -> list[tuple[int, bool]]:
        nonlocal router_predictions, router_correct
        true_set = set(true_experts)
        preds: list[tuple[int, bool]] = []
        pred_set: set[int] = set()
        k = len(true_experts)

        for eid in true_experts:
            router_predictions += 1
            if rng.random() < lh.p_hit:
                preds.append((eid, True))
                pred_set.add(eid)
                router_correct += 1
            else:
                preds.append((-1, False))

        need_wrong = sum(1 for p, _ in preds if p == -1)
        if need_wrong > 0:
            exclude = set(true_set | pred_set)
            wrongs: list[int] = []
            target_wrongs = min(need_wrong, cfg.num_experts - len(exclude))
            if lh.mispred_mode == "marginal" and marginal_cdfs is not None:
                cdf = marginal_cdfs[target_layer]
                attempts = 0
                while len(wrongs) < target_wrongs and attempts < target_wrongs * 32 + 64:
                    cand = int(np.searchsorted(cdf, float(rng.random()), side="right"))
                    if cand >= cfg.num_experts:
                        cand = cfg.num_experts - 1
                    if cand not in exclude:
                        exclude.add(cand)
                        wrongs.append(cand)
                    attempts += 1
            else:
                attempts = 0
                while len(wrongs) < target_wrongs and attempts < target_wrongs * 32 + 64:
                    cand = int(rng.integers(0, cfg.num_experts))
                    if cand not in exclude:
                        exclude.add(cand)
                        wrongs.append(cand)
                    attempts += 1
            if len(wrongs) < target_wrongs:
                for cand in range(cfg.num_experts):
                    if cand not in exclude:
                        exclude.add(cand)
                        wrongs.append(cand)
                        if len(wrongs) >= target_wrongs:
                            break
            w_idx = 0
            out: list[tuple[int, bool]] = []
            for p, is_ok in preds:
                if p == -1:
                    if w_idx < len(wrongs):
                        out.append((wrongs[w_idx], False))
                        w_idx += 1
                else:
                    out.append((p, is_ok))
            preds = out

        assert len(preds) <= k
        return preds

    def _record_served(eid: int, fmt: str) -> None:
        served_counts[fmt] = served_counts.get(fmt, 0) + 1
        key = (eid, fmt)
        served_ef[key] = served_ef.get(key, 0) + 1

    for step in range(total_steps):
        t_idx = step // num_layers
        l_idx = step % num_layers
        experts = [int(e) for e in trace[t_idx][l_idx]]
        step_active = set(experts)

        step_start_ms = sim_time_ms
        nvme_bus.prune(step_start_ms)
        pcie_bus.prune(step_start_ms)
        stage = staged_by_step.pop(step, {})

        # Materialize any completed background upgrades targeting layer l.
        done_upg = [
            key for key, (_, ready_ms) in inflight_upgrades.items()
            if key[0] == l_idx and ready_ms <= step_start_ms
        ]
        for key in done_upg:
            target_fmt, _ = inflight_upgrades.pop(key)
            if _try_apply_upgrade(l_idx, key[1], target_fmt, step_active):
                upgrades_completed += 1

        step_gpu_hits = 0
        step_ram_hits = 0
        step_nvme_misses = 0
        demand_ram_pcie_ms: list[float] = []
        demand_nvme_pairs: list[tuple[float, float]] = []
        prefetch_wait_end_ms = step_start_ms

        admit_plan: list[tuple[int, str, bool]] = []
        pending_upgrades: list[tuple[int, str]] = []

        for eid in experts:
            g_map = gpu_cache[l_idx]
            r_map = ram_cache[l_idx]
            in_gpu = eid in g_map
            in_ram = eid in r_map
            staged = stage.pop(eid, None)
            next_freq = int(freq[l_idx, eid]) + 1
            desired_fmt = _desired_format(l_idx, eid, next_freq)

            if in_gpu:
                cur_fmt = g_map[eid]
                step_gpu_hits += 1
                if lh.base_policy == "lru":
                    g_map.move_to_end(eid)
                if staged is not None:
                    prefetch_wasted += 1
                    wasted_pcie_bytes += staged.pcie_bytes
                    wasted_nvme_bytes += staged.nvme_bytes

                if _is_higher_fmt(desired_fmt, cur_fmt):
                    if pol.upgrade_mode == "block_for_upgrade":
                        u_b = _nvme_fetch_bytes(desired_fmt)
                        n_ms = _transfer_ms(u_b, cfg.nvme_bw_gbps)
                        p_ms = _transfer_ms(u_b, cfg.pcie_bw_gbps)
                        nvme_bytes += u_b
                        pcie_bytes += u_b
                        upgrade_nvme_bytes += u_b
                        upgrade_pcie_bytes += u_b
                        upgrades_issued += 1
                        upgrades_completed += 1
                        demand_nvme_pairs.append((n_ms, p_ms))
                        _record_served(eid, desired_fmt)
                        admit_plan.append((eid, desired_fmt, False))
                    else:
                        if pol.upgrade_mode == "degraded_first":
                            degraded_serves += 1
                            pending_upgrades.append((eid, desired_fmt))
                        elif pol.upgrade_mode == "none":
                            degraded_serves += 1
                        _record_served(eid, cur_fmt)
                else:
                    _record_served(eid, cur_fmt)
            elif staged is not None and staged.target_tier == "gpu":
                cur_fmt = staged.fmt
                step_gpu_hits += 1
                prefetch_hits += 1
                if staged.ready_at_ms <= step_start_ms:
                    prefetch_full_hits += 1
                else:
                    prefetch_partial_hits += 1
                    prefetch_wait_end_ms = max(prefetch_wait_end_ms, staged.ready_at_ms)
                if _is_higher_fmt(desired_fmt, cur_fmt):
                    degraded_serves += 1
                    if pol.upgrade_mode == "degraded_first":
                        pending_upgrades.append((eid, desired_fmt))
                _record_served(eid, cur_fmt)
                admit_plan.append((eid, cur_fmt, in_ram))
            elif staged is not None and staged.target_tier == "ram":
                cur_fmt = staged.fmt
                step_ram_hits += 1
                prefetch_hits += 1
                p_b = fmt_bytes_map[cur_fmt]
                p_ms = _transfer_ms(p_b, cfg.pcie_bw_gbps)
                if staged.ready_at_ms <= step_start_ms:
                    prefetch_full_hits += 1
                    demand_ram_pcie_ms.append(p_ms)
                else:
                    prefetch_partial_hits += 1
                    _, p_end = pcie_bus.reserve(staged.ready_at_ms, p_ms)
                    prefetch_wait_end_ms = max(prefetch_wait_end_ms, p_end)
                pcie_bytes += p_b
                if _is_higher_fmt(desired_fmt, cur_fmt):
                    degraded_serves += 1
                    if pol.upgrade_mode == "degraded_first":
                        pending_upgrades.append((eid, desired_fmt))
                _record_served(eid, cur_fmt)
                admit_plan.append((eid, cur_fmt, False))
            elif in_ram:
                cur_fmt = r_map[eid]
                step_ram_hits += 1
                if pol.upgrade_mode == "block_for_upgrade" and _is_higher_fmt(desired_fmt, cur_fmt):
                    u_b = _nvme_fetch_bytes(desired_fmt)
                    n_ms = _transfer_ms(u_b, cfg.nvme_bw_gbps)
                    p_ms = _transfer_ms(u_b, cfg.pcie_bw_gbps)
                    nvme_bytes += u_b
                    pcie_bytes += u_b
                    upgrade_nvme_bytes += u_b
                    upgrade_pcie_bytes += u_b
                    upgrades_issued += 1
                    upgrades_completed += 1
                    demand_nvme_pairs.append((n_ms, p_ms))
                    _record_served(eid, desired_fmt)
                    admit_plan.append((eid, desired_fmt, True))
                else:
                    p_b = fmt_bytes_map[cur_fmt]
                    p_ms = _transfer_ms(p_b, cfg.pcie_bw_gbps)
                    pcie_bytes += p_b
                    demand_ram_pcie_ms.append(p_ms)
                    if _is_higher_fmt(desired_fmt, cur_fmt):
                        degraded_serves += 1
                        if pol.upgrade_mode == "degraded_first":
                            pending_upgrades.append((eid, desired_fmt))
                    _record_served(eid, cur_fmt)
                    admit_plan.append((eid, cur_fmt, True))
            else:
                step_nvme_misses += 1
                if pol.upgrade_mode == "none":
                    fetch_fmt = hot_fmt if pol.is_uniform else _static_format_for_expert(eid, pol)
                    f_b = fmt_bytes_map[fetch_fmt]
                    if _is_higher_fmt(desired_fmt, fetch_fmt):
                        degraded_serves += 1
                elif pol.upgrade_mode == "degraded_first":
                    fetch_fmt = cold_fmt
                    f_b = cold_bytes
                    if _is_higher_fmt(desired_fmt, fetch_fmt):
                        degraded_serves += 1
                        pending_upgrades.append((eid, desired_fmt))
                else:  # block_for_upgrade
                    fetch_fmt = desired_fmt
                    f_b = _nvme_fetch_bytes(fetch_fmt)
                    if fetch_fmt != cold_fmt:
                        upgrade_nvme_bytes += f_b
                        upgrade_pcie_bytes += f_b
                        upgrades_issued += 1
                        upgrades_completed += 1

                n_ms = _transfer_ms(f_b, cfg.nvme_bw_gbps)
                p_ms = _transfer_ms(f_b, cfg.pcie_bw_gbps)
                nvme_bytes += f_b
                pcie_bytes += f_b
                demand_nvme_pairs.append((n_ms, p_ms))
                _record_served(eid, fetch_fmt)
                admit_plan.append((eid, fetch_fmt, False))

        # Discard unconsumed speculative stage entries targeting this step.
        for leftover in stage.values():
            prefetch_wasted += 1
            wasted_pcie_bytes += leftover.pcie_bytes
            wasted_nvme_bytes += leftover.nvme_bytes

        # Update router stats and persistent exclusive byte-budgeted caches.
        for eid in experts:
            freq[l_idx, eid] += 1
            last_used[l_idx, eid] = t_idx

        if lh.base_policy == "lru":
            for eid, admit_fmt, _ in admit_plan:
                if eid in gpu_cache[l_idx]:
                    if _is_higher_fmt(admit_fmt, gpu_cache[l_idx][eid]):
                        _try_apply_upgrade(l_idx, eid, admit_fmt, step_active)
                    continue
                _admit_lru(l_idx, eid, admit_fmt)
        else:
            for eid, admit_fmt, _ in admit_plan:
                if eid in gpu_cache[l_idx]:
                    if _is_higher_fmt(admit_fmt, gpu_cache[l_idx][eid]):
                        _try_apply_upgrade(l_idx, eid, admit_fmt, step_active)
                    continue
                _admit_gpu_lfu(l_idx, eid, admit_fmt, was_ram=(eid in ram_cache[l_idx]), step_active=step_active)
        _enforce_hot_warm_caps(l_idx, step_active)

        g_u = gpu_used[l_idx]
        r_u = ram_used[l_idx]
        assert g_u <= gpu_budget, f"GPU budget exceeded: {g_u} > {gpu_budget}"
        assert r_u <= ram_budget, f"RAM budget exceeded: {r_u} > {ram_budget}"
        assert gpu_cache[l_idx].keys().isdisjoint(ram_cache[l_idx].keys()), "GPU and RAM tiers must remain disjoint"
        if g_u > max_gpu_bytes_used:
            max_gpu_bytes_used = g_u
        if r_u > max_ram_bytes_used:
            max_ram_bytes_used = r_u
        if len(gpu_cache[l_idx]) > max_gpu_occ:
            max_gpu_occ = len(gpu_cache[l_idx])
        if len(ram_cache[l_idx]) > max_ram_occ:
            max_ram_occ = len(ram_cache[l_idx])

        # Schedule demand transfers onto shared gap-filling NVMe/PCIe queues.
        hbm_done_ms = step_start_ms + cfg.compute_overhead_ms + len(experts) * hbm_ms
        demand_done_ms = step_start_ms
        for p_ms in demand_ram_pcie_ms:
            _, p_end = pcie_bus.reserve(step_start_ms, p_ms)
            if p_end > demand_done_ms:
                demand_done_ms = p_end
        for n_ms, p_ms in demand_nvme_pairs:
            _, n_end = nvme_bus.reserve(step_start_ms, n_ms)
            _, p_end = pcie_bus.reserve(n_end, p_ms)
            if p_end > demand_done_ms:
                demand_done_ms = p_end

        if demand_ram_pcie_ms or demand_nvme_pairs:
            uncontended_ms = _uncontended_demand_ms(demand_ram_pcie_ms, demand_nvme_pairs)
            stall = (demand_done_ms - step_start_ms) - uncontended_ms
            if stall > 1e-12:
                contention_stall_ms += stall

        step_end_ms = max(hbm_done_ms, demand_done_ms, prefetch_wait_end_ms)

        # Enqueue and drain low-priority background master-copy upgrades.
        if pending_upgrades:
            for eid, target_fmt in pending_upgrades:
                u_key = (l_idx, eid)
                if u_key in inflight_upgrades:
                    continue
                prev_t = queued_upgrades.get(u_key)
                if prev_t is None or _is_higher_fmt(target_fmt, prev_t):
                    queued_upgrades[u_key] = target_fmt

        if queued_upgrades:
            stale_keys: list[tuple[int, int]] = []
            gpu_ready: list[tuple[int, int]] = []
            ram_ready: list[tuple[int, int]] = []
            for u_key in queued_upgrades:
                u_l, u_e = u_key
                if u_key in inflight_upgrades:
                    stale_keys.append(u_key)
                elif u_e in gpu_cache[u_l]:
                    gpu_ready.append(u_key)
                elif u_e in ram_cache[u_l]:
                    ram_ready.append(u_key)
                else:
                    stale_keys.append(u_key)
            for k in stale_keys:
                queued_upgrades.pop(k, None)

            launched_upg = 0
            upg_cap = 2 if pol.upgrade_idle_only else len(gpu_ready) + len(ram_ready)
            for u_key in gpu_ready + ram_ready:
                if launched_upg >= upg_cap:
                    break
                u_l, u_e = u_key
                target_fmt = queued_upgrades[u_key]
                in_g = u_e in gpu_cache[u_l]
                eff_target = target_fmt if in_g else _downward_demote_fmt(target_fmt, warm_fmt)
                cur_loc_fmt = gpu_cache[u_l].get(u_e) if in_g else ram_cache[u_l].get(u_e)
                if cur_loc_fmt is None or not _is_higher_fmt(eff_target, cur_loc_fmt):
                    queued_upgrades.pop(u_key, None)
                    continue
                u_b = _nvme_fetch_bytes(eff_target)
                n_ms = _transfer_ms(u_b, cfg.nvme_bw_gbps)
                p_ms = _transfer_ms(u_b, cfg.pcie_bw_gbps)
                if pol.upgrade_idle_only and (
                    not nvme_bus.is_idle(step_start_ms, n_ms) or not pcie_bus.is_idle(step_start_ms + n_ms, p_ms)
                ):
                    continue
                queued_upgrades.pop(u_key, None)
                _, n_end = nvme_bus.reserve(step_start_ms, n_ms)
                _, ready = pcie_bus.reserve(n_end, p_ms)
                inflight_upgrades[u_key] = (eff_target, ready)
                nvme_bytes += u_b
                pcie_bytes += u_b
                upgrade_nvme_bytes += u_b
                upgrade_pcie_bytes += u_b
                upgrades_issued += 1
                launched_upg += 1

        # Router-lookahead speculative prefetch for step s + d.
        target_step = step + lh.lookahead_depth
        if lh.lookahead_depth > 0 and prefetch_cap > 0 and target_step < total_steps:
            target_t = target_step // num_layers
            target_l = target_step % num_layers
            target_true = [int(e) for e in trace[target_t][target_l]]
            preds = _predict_experts_with_conf(target_l, target_true)
            target_stage = staged_by_step.setdefault(target_step, {})

            issued_here = 0
            for eid, is_correct in preds:
                if issued_here >= prefetch_cap:
                    break
                if pol.confidence_threshold > 0.0:
                    mu = pol.conf_true_mean if is_correct else pol.conf_false_mean
                    conf = float(np.clip(conf_rng.normal(mu, pol.conf_std), 0.0, 1.0))
                    if conf < pol.confidence_threshold:
                        prefetch_skipped_confidence += 1
                        continue
                if eid in target_stage:
                    continue
                if eid in gpu_cache[target_l]:
                    continue

                if eid in ram_cache[target_l]:
                    if gpu_budget <= 0:
                        continue
                    pf_fmt = ram_cache[target_l][eid]
                    pf_b = fmt_bytes_map[pf_fmt]
                    p_ms = _transfer_ms(pf_b, cfg.pcie_bw_gbps)
                    if lh.bus_idle_only and not pcie_bus.is_idle(step_start_ms, p_ms):
                        continue
                    _, ready = pcie_bus.reserve(step_start_ms, p_ms)
                    target_stage[eid] = _DynStagedEntry(
                        target_step=target_step,
                        expert_id=eid,
                        target_tier="gpu",
                        fmt=pf_fmt,
                        ready_at_ms=ready,
                        pcie_bytes=pf_b,
                        nvme_bytes=0,
                    )
                    pcie_bytes += pf_b
                    prefetch_pcie_bytes += pf_b
                    prefetch_issued += 1
                    issued_here += 1
                else:
                    if pol.prefetch_in_cold_format:
                        pf_fmt = cold_fmt
                        pf_b = cold_bytes
                    elif pol.upgrade_mode == "none":
                        pf_fmt = hot_fmt if pol.is_uniform else _static_format_for_expert(eid, pol)
                        pf_b = fmt_bytes_map[pf_fmt]
                    else:
                        pf_fmt = _desired_format(target_l, eid, int(freq[target_l, eid]) + 1)
                        pf_b = _nvme_fetch_bytes(pf_fmt)
                    n_ms = _transfer_ms(pf_b, cfg.nvme_bw_gbps)
                    p_ms = _transfer_ms(pf_b, cfg.pcie_bw_gbps)

                    if lh.prefetch_nvme_to_gpu and gpu_budget > 0:
                        if lh.bus_idle_only and not nvme_bus.is_idle(step_start_ms, n_ms):
                            continue
                        _, n_end = nvme_bus.reserve(step_start_ms, n_ms)
                        _, ready = pcie_bus.reserve(n_end, p_ms)
                        target_stage[eid] = _DynStagedEntry(
                            target_step=target_step,
                            expert_id=eid,
                            target_tier="gpu",
                            fmt=pf_fmt,
                            ready_at_ms=ready,
                            pcie_bytes=pf_b,
                            nvme_bytes=pf_b,
                        )
                        nvme_bytes += pf_b
                        pcie_bytes += pf_b
                        prefetch_nvme_bytes += pf_b
                        prefetch_pcie_bytes += pf_b
                        prefetch_issued += 1
                        issued_here += 1
                    elif ram_budget > 0:
                        if lh.bus_idle_only and not nvme_bus.is_idle(step_start_ms, n_ms):
                            continue
                        _, ready = nvme_bus.reserve(step_start_ms, n_ms)
                        target_stage[eid] = _DynStagedEntry(
                            target_step=target_step,
                            expert_id=eid,
                            target_tier="ram",
                            fmt=pf_fmt,
                            ready_at_ms=ready,
                            pcie_bytes=0,
                            nvme_bytes=pf_b,
                        )
                        nvme_bytes += pf_b
                        prefetch_nvme_bytes += pf_b
                        prefetch_issued += 1
                        issued_here += 1

        step_latencies.append(step_end_ms - step_start_ms)
        sim_time_ms = step_end_ms

        gpu_hits += step_gpu_hits
        ram_hits += step_ram_hits
        nvme_misses += step_nvme_misses

    # Tail cleanup for any unreachable staged entries.
    for leftover_map in staged_by_step.values():
        for leftover in leftover_map.values():
            prefetch_wasted += 1
            wasted_pcie_bytes += leftover.pcie_bytes
            wasted_nvme_bytes += leftover.nvme_bytes

    total_lookups = gpu_hits + ram_hits + nvme_misses
    gpu_hit_rate = gpu_hits / total_lookups
    ram_hit_rate = ram_hits / total_lookups
    nvme_miss_rate = nvme_misses / total_lookups
    mean_lat = float(np.mean(step_latencies))
    p95_lat = float(np.percentile(step_latencies, 95))
    total_lat = float(sim_time_ms)
    tokens_per_sec = (num_tokens / (total_lat / 1000.0)) if total_lat > 0.0 else 0.0

    eff_bpw = (
        sum(fmt_bpw_map[f] * c for f, c in served_counts.items()) / float(total_lookups)
        if total_lookups > 0
        else 0.0
    )
    w_sqnr, y_sqnr, mean_y_sqnr, p05_y_sqnr, min_y_sqnr = _compute_sqnr_summary(served_ef, bank_stats)

    return DynamicPrecisionResult(
        policy_name=pol.name,
        num_tokens=num_tokens,
        num_layers=num_layers,
        total_lookups=total_lookups,
        gpu_hits=gpu_hits,
        ram_hits=ram_hits,
        nvme_misses=nvme_misses,
        gpu_hit_rate=gpu_hit_rate,
        ram_hit_rate=ram_hit_rate,
        nvme_miss_rate=nvme_miss_rate,
        fast_tier_hit_rate=gpu_hit_rate + ram_hit_rate,
        pcie_bytes=pcie_bytes,
        nvme_bytes=nvme_bytes,
        mean_step_latency_ms=mean_lat,
        p95_step_latency_ms=p95_lat,
        total_latency_ms=total_lat,
        tokens_per_sec=tokens_per_sec,
        gpu_budget_bytes=gpu_budget,
        ram_budget_bytes=ram_budget,
        max_gpu_bytes_used=max_gpu_bytes_used,
        max_ram_bytes_used=max_ram_bytes_used,
        max_gpu_occupancy=max_gpu_occ,
        max_ram_occupancy=max_ram_occ,
        lookahead_depth=lh.lookahead_depth,
        p_hit=lh.p_hit,
        base_policy=lh.base_policy,
        router_predictions=router_predictions,
        router_correct=router_correct,
        prefetch_issued=prefetch_issued,
        prefetch_hits=prefetch_hits,
        prefetch_wasted=prefetch_wasted,
        prefetch_full_hits=prefetch_full_hits,
        prefetch_partial_hits=prefetch_partial_hits,
        prefetch_skipped_confidence=prefetch_skipped_confidence,
        prefetch_pcie_bytes=prefetch_pcie_bytes,
        prefetch_nvme_bytes=prefetch_nvme_bytes,
        wasted_pcie_bytes=wasted_pcie_bytes,
        wasted_nvme_bytes=wasted_nvme_bytes,
        contention_stall_ms=contention_stall_ms,
        upgrades_issued=upgrades_issued,
        upgrades_completed=upgrades_completed,
        upgrade_pcie_bytes=upgrade_pcie_bytes,
        upgrade_nvme_bytes=upgrade_nvme_bytes,
        degraded_serves=degraded_serves,
        served_counts_by_format=dict(sorted(served_counts.items())),
        effective_served_bpw=eff_bpw,
        activation_weighted_weight_sqnr_db=w_sqnr,
        activation_weighted_output_sqnr_db=y_sqnr,
        mean_lookup_output_sqnr_db=mean_y_sqnr,
        p05_lookup_output_sqnr_db=p05_y_sqnr,
        min_lookup_output_sqnr_db=min_y_sqnr,
        ssd_footprint=ssd_fp,
    )


def replay_dynamic_precision_trace(
    records: Sequence[TraceRecord],
    config: TierConfig | None = None,
    policy: DynamicPrecisionPolicy | None = None,
    lookahead: LookaheadConfig | None = None,
    bank_stats: dict[str, BankQuantStats] | None = None,
) -> DynamicPrecisionResult:
    """Replay per-token ``expert_ids`` from :mod:`inference_frontier.traces` records."""
    if not records:
        return simulate_dynamic_precision_moe([], config=config, policy=policy, lookahead=lookahead, bank_stats=bank_stats)

    ordered = sorted(records, key=lambda r: r.timestamp_ms)
    flat_trace: list[list[int]] = []
    missing_indices: list[int] = []
    for idx, rec in enumerate(ordered):
        if not isinstance(rec, TraceRecord):
            raise TypeError(f"records[{idx}] must be a TraceRecord, got {type(rec).__name__}")
        if rec.expert_ids is None:
            missing_indices.append(idx)
            continue
        flat_trace.extend(rec.expert_ids)

    if missing_indices:
        raise ValueError(
            f"{len(missing_indices)} trace record(s) missing expert_ids required for MoE replay "
            f"(first missing index: {missing_indices[0]})"
        )
    multilayer = [[step] for step in flat_trace]
    return simulate_dynamic_precision_moe(
        multilayer, config=config, policy=policy, lookahead=lookahead, bank_stats=bank_stats
    )


def _fmt_db(val: float | None) -> str:
    return "-" if val is None else f"{val:.2f}"


def run_benchmark() -> str:
    """Run CPU quantization bank + 3-tier dynamic-precision MoE benchmarks.

    Returns clean markdown tables using ``### `` headings only (no ``## ``).
    All throughput, latency, bandwidth, and SSD figures are analytical
    simulation, not hardware measurement.
    """
    torch.set_num_threads(1)

    cfg = TierConfig()
    num_tokens = 400
    num_layers = 6
    seed = 0

    bench_formats = (
        "fp8",
        "mixfp4",
        "nvfp4",
        "mxfp4",
        "awq_w3_g64",
        "hqq_w3_g64",
        "awq_w2_g64",
        "hqq_w2_g64",
        "rtn_w2_g64",
    )
    bank = measure_expert_bank_quantization(
        bench_formats,
        num_experts=cfg.num_experts,
        out_features=64,
        in_features=64,
        n_cal=128,
        n_eval=64,
        weight_df=3.5,
        seed=seed,
    )

    # Policies under evaluation.
    pol_fp8 = DynamicPrecisionPolicy(
        name="uniform_fp8",
        hot_format="fp8",
        warm_format="fp8",
        cold_format="fp8",
        hot_gpu_count=cfg.gpu_slots,
        warm_ram_count=cfg.ram_slots,
        upgrade_mode="none",
        master_copy_on_nvme=False,
    )
    pol_nvfp4 = DynamicPrecisionPolicy(
        name="uniform_nvfp4",
        hot_format="nvfp4",
        warm_format="nvfp4",
        cold_format="nvfp4",
        hot_gpu_count=56,
        warm_ram_count=227,
        upgrade_mode="none",
        master_copy_on_nvme=False,
    )
    pol_hybrid_deg = DynamicPrecisionPolicy(
        name="fp8_nvfp4_hqq2_deg",
        hot_format="fp8",
        warm_format="nvfp4",
        cold_format="hqq_w2_g64",
        hot_gpu_count=16,
        warm_ram_count=112,
        upgrade_mode="degraded_first",
        master_copy_on_nvme=True,
        store_warm_on_nvme=False,
        upgrade_freq_threshold=2,
        hot_freq_threshold=4,
        prefetch_in_cold_format=True,
        confidence_threshold=0.60,
    )
    pol_hybrid_deg_uncond = DynamicPrecisionPolicy(
        name="fp8_nvfp4_hqq2_deg_noconf",
        hot_format="fp8",
        warm_format="nvfp4",
        cold_format="hqq_w2_g64",
        hot_gpu_count=16,
        warm_ram_count=112,
        upgrade_mode="degraded_first",
        master_copy_on_nvme=True,
        store_warm_on_nvme=False,
        upgrade_freq_threshold=2,
        hot_freq_threshold=4,
        upgrade_idle_only=False,
        prefetch_in_cold_format=False,
        confidence_threshold=0.0,
    )
    pol_hybrid_wide = DynamicPrecisionPolicy(
        name="fp8_nvfp4_hqq2_wide",
        hot_format="fp8",
        warm_format="nvfp4",
        cold_format="hqq_w2_g64",
        hot_gpu_count=16,
        warm_ram_count=227,
        upgrade_mode="degraded_first",
        master_copy_on_nvme=True,
        store_warm_on_nvme=True,
        upgrade_freq_threshold=2,
        hot_freq_threshold=4,
        upgrade_idle_only=True,
        prefetch_in_cold_format=True,
        confidence_threshold=0.60,
    )
    pol_hybrid_w3 = DynamicPrecisionPolicy(
        name="fp8_nvfp4_hqq3_deg",
        hot_format="fp8",
        warm_format="nvfp4",
        cold_format="hqq_w3_g64",
        hot_gpu_count=16,
        warm_ram_count=112,
        upgrade_mode="degraded_first",
        master_copy_on_nvme=True,
        store_warm_on_nvme=True,
        upgrade_freq_threshold=2,
        hot_freq_threshold=4,
        upgrade_idle_only=True,
        prefetch_in_cold_format=True,
        confidence_threshold=0.60,
    )
    pol_hybrid_blk = DynamicPrecisionPolicy(
        name="fp8_nvfp4_hqq2_block",
        hot_format="fp8",
        warm_format="nvfp4",
        cold_format="hqq_w2_g64",
        hot_gpu_count=16,
        warm_ram_count=112,
        upgrade_mode="block_for_upgrade",
        master_copy_on_nvme=True,
        store_warm_on_nvme=False,
        upgrade_freq_threshold=2,
        hot_freq_threshold=4,
        prefetch_in_cold_format=True,
        confidence_threshold=0.60,
    )
    pol_hybrid_static = DynamicPrecisionPolicy(
        name="fp8_nvfp4_hqq2_static",
        hot_format="fp8",
        warm_format="nvfp4",
        cold_format="hqq_w2_g64",
        hot_gpu_count=16,
        warm_ram_count=112,
        upgrade_mode="none",
        master_copy_on_nvme=False,
    )
    pol_alt_awq3 = DynamicPrecisionPolicy(
        name="nvfp4_mxfp4_awq3_deg",
        hot_format="nvfp4",
        warm_format="mxfp4",
        cold_format="awq_w3_g64",
        hot_gpu_count=16,
        warm_ram_count=112,
        upgrade_mode="degraded_first",
        master_copy_on_nvme=True,
        store_warm_on_nvme=False,
        upgrade_freq_threshold=2,
        hot_freq_threshold=4,
        upgrade_idle_only=True,
        prefetch_in_cold_format=True,
        confidence_threshold=0.60,
    )
    pol_fp8_conf = DynamicPrecisionPolicy(
        name="fp8_la_conf",
        hot_format="fp8",
        warm_format="fp8",
        cold_format="fp8",
        hot_gpu_count=cfg.gpu_slots,
        warm_ram_count=cfg.ram_slots,
        upgrade_mode="none",
        master_copy_on_nvme=False,
        confidence_threshold=0.60,
    )

    zipf_trace = generate_multilayer_moe_trace(
        num_tokens=num_tokens,
        num_layers=num_layers,
        config=cfg,
        trace_type="zipf",
        alpha=1.25,
        seed=seed,
    )
    shift_trace = generate_multilayer_moe_trace(
        num_tokens=num_tokens,
        num_layers=num_layers,
        config=cfg,
        trace_type="zipf",
        alpha=1.25,
        topic_shift_at=200,
        seed=seed,
    )
    bursty_trace = generate_multilayer_moe_trace(
        num_tokens=num_tokens,
        num_layers=num_layers,
        config=cfg,
        trace_type="bursty",
        burst_length=24,
        hot_pool_size=20,
        burst_prob=0.85,
        seed=seed,
    )

    lh_off = LookaheadConfig(lookahead_depth=0, base_policy="lfu", seed=seed)
    lh_off_lru = LookaheadConfig(lookahead_depth=0, base_policy="lru", seed=seed)

    # Table 1: Real CPU quantization bank.
    sections: list[str] = [
        "### Table 1: Synthetic Expert-Bank Quantization (CPU 1-thread; Slot/Latency Columns Analytical)",
        "",
        (
            f"> Measured on `{cfg.num_experts}` heavy-tailed `(64, 64)` Student-t (`df=3.5`) matrices with "
            "correlated outlier activations (`n_cal=128`, `n_eval=64`, `seed=0`). "
            "Slot capacities and PCIe/NVMe transfer times are **analytical simulation, not hardware measurement** "
            f"assuming `48 MB` FP8 base expert, `{cfg.gpu_slots * cfg.expert_size_mb / 1000:.3f} GB`/layer GPU, "
            f"`{cfg.ram_slots * cfg.expert_size_mb / 1000:.3f} GB`/layer RAM, "
            f"`pcie_bw={cfg.pcie_bw_gbps:.0f} GB/s`, `nvme_bw={cfg.nvme_bw_gbps:.0f} GB/s`."
        ),
        "",
        "| Format | Eff. bpw | Exp. MB | Eq. GPU | Eq. RAM | PCIe (ms) | NVMe (ms) | Mean W SQNR (dB) | Mean Out SQNR (dB) | Quant (ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    gpu_b = cfg.gpu_slots * cfg.expert_size_bytes
    ram_b = cfg.ram_slots * cfg.expert_size_bytes
    for nm in bench_formats:
        spec = PRECISION_FORMATS[nm]
        bs = bank[nm]
        exp_b = spec.expert_bytes(cfg.expert_size_bytes)
        sections.append(
            f"| `{nm}` | {bs.effective_bpw:.4g} | {spec.expert_mb(cfg.expert_size_mb):.2f} "
            f"| {gpu_b // exp_b} | {ram_b // exp_b} "
            f"| {_transfer_ms(exp_b, cfg.pcie_bw_gbps):.3f} | {_transfer_ms(exp_b, cfg.nvme_bw_gbps):.3f} "
            f"| {bs.mean_weight_sqnr_db:.2f} | {bs.mean_output_sqnr_db:.2f} | {bs.quant_time_ms:.0f} |"
        )
    sections.append("")

    # Table 2: Stationary Zipf(alpha=1.25).
    fp8_lfu_z = simulate_dynamic_precision_moe(zipf_trace, cfg, pol_fp8, lh_off, bank)
    fp8_lru_z = simulate_dynamic_precision_moe(zipf_trace, cfg, pol_fp8, lh_off_lru, bank)
    fp8_react_z = aggregate_baseline_tiering(zipf_trace, cfg, policy="frequency_prefetch")
    fp8_la_ref_z = simulate_router_lookahead(
        zipf_trace, cfg, LookaheadConfig(lookahead_depth=1, p_hit=0.85, bus_idle_only=True, base_policy="lfu", seed=seed)
    )
    zipf_rows: list[tuple[str, str, str, float, float, float, float, float, str, str, str]] = [
        (
            "uniform_fp8_lru", "-", "-", fp8_lru_z.tokens_per_sec,
            fp8_lru_z.tokens_per_sec / fp8_lfu_z.tokens_per_sec,
            100.0 * fp8_lru_z.gpu_hit_rate, 100.0 * fp8_lru_z.ram_hit_rate, 100.0 * fp8_lru_z.nvme_miss_rate,
            f"{fp8_lru_z.p95_step_latency_ms:.2f}",
            _fmt_db(fp8_lru_z.activation_weighted_output_sqnr_db),
            _fmt_db(fp8_lru_z.p05_lookup_output_sqnr_db),
        ),
        (
            "uniform_fp8_lfu", "-", "-", fp8_lfu_z.tokens_per_sec, 1.0,
            100.0 * fp8_lfu_z.gpu_hit_rate, 100.0 * fp8_lfu_z.ram_hit_rate, 100.0 * fp8_lfu_z.nvme_miss_rate,
            f"{fp8_lfu_z.p95_step_latency_ms:.2f}",
            _fmt_db(fp8_lfu_z.activation_weighted_output_sqnr_db),
            _fmt_db(fp8_lfu_z.p05_lookup_output_sqnr_db),
        ),
        (
            "uniform_fp8_freq_prefetch", "-", "-", fp8_react_z.tokens_per_sec,
            fp8_react_z.tokens_per_sec / fp8_lfu_z.tokens_per_sec,
            100.0 * fp8_react_z.gpu_hit_rate, 100.0 * fp8_react_z.ram_hit_rate, 100.0 * fp8_react_z.nvme_miss_rate,
            f"{fp8_react_z.p95_step_latency_ms:.2f}", "-", "-",
        ),
        (
            "fp8_la_bus_idle (moe_prefetch)", "1", "0.85", fp8_la_ref_z.tokens_per_sec,
            fp8_la_ref_z.tokens_per_sec / fp8_lfu_z.tokens_per_sec,
            100.0 * fp8_la_ref_z.gpu_hit_rate, 100.0 * fp8_la_ref_z.ram_hit_rate, 100.0 * fp8_la_ref_z.nvme_miss_rate,
            f"{fp8_la_ref_z.p95_step_latency_ms:.2f}", "-", "-",
        ),
    ]
    zipf_dyn_specs = [
        ("uniform_nvfp4_lfu", pol_nvfp4, lh_off),
        ("fp8_nvfp4_hqq2_static", pol_hybrid_static, lh_off),
        ("fp8_nvfp4_hqq2_deg", pol_hybrid_deg, lh_off),
        ("fp8_nvfp4_hqq2_block", pol_hybrid_blk, lh_off),
        ("fp8_nvfp4_hqq2_wide", pol_hybrid_wide, lh_off),
        ("fp8_nvfp4_hqq3_deg", pol_hybrid_w3, lh_off),
        ("nvfp4_mxfp4_awq3_deg", pol_alt_awq3, lh_off),
        (
            "fp8_nvfp4_hqq2_la_eager",
            pol_hybrid_deg_uncond,
            LookaheadConfig(lookahead_depth=1, p_hit=0.85, base_policy="lfu", seed=seed),
        ),
        (
            "fp8_nvfp4_hqq2_la_gated",
            pol_hybrid_deg,
            LookaheadConfig(lookahead_depth=1, p_hit=0.85, bus_idle_only=True, base_policy="lfu", seed=seed),
        ),
        (
            "fp8_nvfp4_hqq2_wide_la_gated",
            pol_hybrid_wide,
            LookaheadConfig(lookahead_depth=1, p_hit=0.85, bus_idle_only=True, base_policy="lfu", seed=seed),
        ),
        (
            "fp8_nvfp4_hqq2_la_oracle",
            pol_hybrid_deg,
            LookaheadConfig(lookahead_depth=1, p_hit=1.00, bus_idle_only=True, base_policy="lfu", seed=seed),
        ),
    ]
    for label, pol, lh in zipf_dyn_specs:
        r = simulate_dynamic_precision_moe(zipf_trace, cfg, pol, lh, bank)
        zipf_rows.append(
            (
                label,
                "-" if lh.lookahead_depth == 0 else str(lh.lookahead_depth),
                "-" if lh.lookahead_depth == 0 else f"{lh.p_hit:.2f}",
                r.tokens_per_sec,
                r.tokens_per_sec / fp8_lfu_z.tokens_per_sec,
                100.0 * r.gpu_hit_rate,
                100.0 * r.ram_hit_rate,
                100.0 * r.nvme_miss_rate,
                f"{r.p95_step_latency_ms:.2f}",
                _fmt_db(r.activation_weighted_output_sqnr_db),
                _fmt_db(r.p05_lookup_output_sqnr_db),
            )
        )

    sections.extend(
        [
            "### Table 2: Stationary Zipf(alpha=1.25) 3-Tier Dynamic Precision (analytical simulation, not hardware measurement)",
            "",
            (
                f"> `{cfg.num_experts}` experts, top-{cfg.active_k}, `{num_layers}` layers, `{num_tokens}` tokens, "
                f"`{cfg.gpu_slots * cfg.expert_size_mb / 1000:.3f} GB`/layer GPU, "
                f"`{cfg.ram_slots * cfg.expert_size_mb / 1000:.3f} GB`/layer RAM, `nvme_bw={cfg.nvme_bw_gbps:.0f} GB/s`, "
                "`pcie_bw=32 GB/s`. SQNR columns use Table 1's real CPU synthetic expert bank weighted by exact lookup counts."
            ),
            "",
            "| Policy | d | p_hit | tok/s | vs FP8 LFU | GPU Hit | RAM Hit | NVMe Miss | p95 (ms) | Out SQNR (dB) | p05 SQNR (dB) |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in zipf_rows:
        sections.append(
            f"| `{row[0]}` | {row[1]} | {row[2]} | {row[3]:.2f} | {row[4]:.2f}x "
            f"| {row[5]:.1f}% | {row[6]:.1f}% | {row[7]:.1f}% | {row[8]} | {row[9]} | {row[10]} |"
        )
    sections.append("")

    # Table 3: Topic-shifting Zipf(topic_shift_at=200).
    fp8_lfu_s = simulate_dynamic_precision_moe(shift_trace, cfg, pol_fp8, lh_off, bank)
    fp8_lru_s = simulate_dynamic_precision_moe(shift_trace, cfg, pol_fp8, lh_off_lru, bank)
    fp8_react_s = aggregate_baseline_tiering(shift_trace, cfg, policy="frequency_prefetch")

    sections.extend(
        [
            "### Table 3: Topic-Shifting Zipf (topic_shift_at=200, alpha=1.25) Lookahead vs. Reactive (analytical simulation, not hardware measurement)",
            "",
            "| Policy | d | p_hit | tok/s | vs FP8 LFU | GPU Hit | NVMe Miss | Prefetch Acc | Wasted BW (GB) | Out SQNR (dB) | p05 SQNR (dB) | Upgrades |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for label, tps, ghr, nmr, pfa, wbw, ysq, p05, upg in (
        (
            "uniform_fp8_lfu", fp8_lfu_s.tokens_per_sec, fp8_lfu_s.gpu_hit_rate, fp8_lfu_s.nvme_miss_rate,
            "-", "0.00", _fmt_db(fp8_lfu_s.activation_weighted_output_sqnr_db),
            _fmt_db(fp8_lfu_s.p05_lookup_output_sqnr_db), "0",
        ),
        (
            "uniform_fp8_lru", fp8_lru_s.tokens_per_sec, fp8_lru_s.gpu_hit_rate, fp8_lru_s.nvme_miss_rate,
            "-", "0.00", _fmt_db(fp8_lru_s.activation_weighted_output_sqnr_db),
            _fmt_db(fp8_lru_s.p05_lookup_output_sqnr_db), "0",
        ),
        (
            "uniform_fp8_freq_prefetch", fp8_react_s.tokens_per_sec, fp8_react_s.gpu_hit_rate, fp8_react_s.nvme_miss_rate,
            f"{100.0 * fp8_react_s.prefetch_accuracy:.1f}%", f"{fp8_react_s.wasted_bandwidth_gb:.2f}*", "-", "-", "0",
        ),
    ):
        sections.append(
            f"| `{label}` | - | - | {tps:.2f} | {tps / fp8_lfu_s.tokens_per_sec:.2f}x "
            f"| {100.0 * ghr:.1f}% | {100.0 * nmr:.1f}% | {pfa} | {wbw} | {ysq} | {p05} | {upg} |"
        )

    shift_runs = [
        ("fp8_la_gated", pol_fp8_conf, LookaheadConfig(lookahead_depth=1, p_hit=0.75, bus_idle_only=True, base_policy="lfu", seed=seed)),
        ("fp8_la_gated", pol_fp8_conf, LookaheadConfig(lookahead_depth=1, p_hit=0.85, bus_idle_only=True, base_policy="lfu", seed=seed)),
        ("fp8_la_gated", pol_fp8_conf, LookaheadConfig(lookahead_depth=1, p_hit=0.95, bus_idle_only=True, base_policy="lfu", seed=seed)),
        ("fp8_nvfp4_hqq2_static", pol_hybrid_static, lh_off),
        ("fp8_nvfp4_hqq2_deg", pol_hybrid_deg, lh_off),
        ("fp8_nvfp4_hqq2_la_eager", pol_hybrid_deg_uncond, LookaheadConfig(lookahead_depth=1, p_hit=0.75, base_policy="lfu", seed=seed)),
        ("fp8_nvfp4_hqq2_la_gated", pol_hybrid_deg, LookaheadConfig(lookahead_depth=1, p_hit=0.75, bus_idle_only=True, base_policy="lfu", seed=seed)),
        ("fp8_nvfp4_hqq2_la_gated", pol_hybrid_deg, LookaheadConfig(lookahead_depth=1, p_hit=0.85, bus_idle_only=True, base_policy="lfu", seed=seed)),
        ("fp8_nvfp4_hqq2_la_gated", pol_hybrid_deg, LookaheadConfig(lookahead_depth=1, p_hit=0.95, bus_idle_only=True, base_policy="lfu", seed=seed)),
        ("fp8_nvfp4_hqq2_wide_la_gated", pol_hybrid_wide, LookaheadConfig(lookahead_depth=1, p_hit=0.85, bus_idle_only=True, base_policy="lfu", seed=seed)),
        ("fp8_nvfp4_hqq2_la_oracle", pol_hybrid_deg, LookaheadConfig(lookahead_depth=1, p_hit=1.00, bus_idle_only=True, base_policy="lfu", seed=seed)),
    ]
    for label, pol, lh in shift_runs:
        r = simulate_dynamic_precision_moe(shift_trace, cfg, pol, lh, bank)
        d_s = "-" if lh.lookahead_depth == 0 else str(lh.lookahead_depth)
        p_s = "-" if lh.lookahead_depth == 0 else f"{lh.p_hit:.2f}"
        pf_acc = "-" if r.prefetch_issued == 0 else f"{100.0 * r.prefetch_accuracy:.1f}%"
        sections.append(
            f"| `{label}` | {d_s} | {p_s} | {r.tokens_per_sec:.2f} | {r.tokens_per_sec / fp8_lfu_s.tokens_per_sec:.2f}x "
            f"| {100.0 * r.gpu_hit_rate:.1f}% | {100.0 * r.nvme_miss_rate:.1f}% | {pf_acc} "
            f"| {r.wasted_bandwidth_gb:.2f} | {_fmt_db(r.activation_weighted_output_sqnr_db)} "
            f"| {_fmt_db(r.p05_lookup_output_sqnr_db)} | {r.upgrades_completed} |"
        )
    sections.append("")

    # Table 4: Temporal-bursty trace.
    fp8_lfu_b = simulate_dynamic_precision_moe(bursty_trace, cfg, pol_fp8, lh_off, bank)
    fp8_lru_b = simulate_dynamic_precision_moe(bursty_trace, cfg, pol_fp8, lh_off_lru, bank)
    fp8_react_b = aggregate_baseline_tiering(bursty_trace, cfg, policy="frequency_prefetch")

    sections.extend(
        [
            "### Table 4: Temporal-Bursty Trace (burst_len=24, hot_pool=20, burst_prob=0.85) (analytical simulation, not hardware measurement)",
            "",
            "| Policy | Base | d | p_hit | tok/s | vs FP8 LFU | GPU Hit | NVMe Miss | p95 (ms) | Out SQNR (dB) | Degraded |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            f"| `uniform_fp8_lfu` | `lfu` | - | - | {fp8_lfu_b.tokens_per_sec:.2f} | 1.00x "
            f"| {100.0 * fp8_lfu_b.gpu_hit_rate:.1f}% | {100.0 * fp8_lfu_b.nvme_miss_rate:.1f}% "
            f"| {fp8_lfu_b.p95_step_latency_ms:.2f} | {_fmt_db(fp8_lfu_b.activation_weighted_output_sqnr_db)} | 0 |",
            f"| `uniform_fp8_lru` | `lru` | - | - | {fp8_lru_b.tokens_per_sec:.2f} | {fp8_lru_b.tokens_per_sec / fp8_lfu_b.tokens_per_sec:.2f}x "
            f"| {100.0 * fp8_lru_b.gpu_hit_rate:.1f}% | {100.0 * fp8_lru_b.nvme_miss_rate:.1f}% "
            f"| {fp8_lru_b.p95_step_latency_ms:.2f} | {_fmt_db(fp8_lru_b.activation_weighted_output_sqnr_db)} | 0 |",
            f"| `uniform_fp8_freq_prefetch` | `ewma` | - | - | {fp8_react_b.tokens_per_sec:.2f} | {fp8_react_b.tokens_per_sec / fp8_lfu_b.tokens_per_sec:.2f}x "
            f"| {100.0 * fp8_react_b.gpu_hit_rate:.1f}% | {100.0 * fp8_react_b.nvme_miss_rate:.1f}% "
            f"| {fp8_react_b.p95_step_latency_ms:.2f} | - | 0 |",
        ]
    )
    bursty_runs = [
        ("fp8_nvfp4_hqq2_deg", pol_hybrid_deg, lh_off),
        ("fp8_nvfp4_hqq2_deg", pol_hybrid_deg, lh_off_lru),
        ("fp8_nvfp4_hqq2_block", pol_hybrid_blk, lh_off),
        ("fp8_nvfp4_hqq2_la_gated", pol_hybrid_deg, LookaheadConfig(lookahead_depth=1, p_hit=0.85, bus_idle_only=True, base_policy="lru", seed=seed)),
        ("nvfp4_mxfp4_awq3_la_gated", pol_alt_awq3, LookaheadConfig(lookahead_depth=1, p_hit=0.85, bus_idle_only=True, base_policy="lru", seed=seed)),
    ]
    for label, pol, lh in bursty_runs:
        r = simulate_dynamic_precision_moe(bursty_trace, cfg, pol, lh, bank)
        d_s = "-" if lh.lookahead_depth == 0 else str(lh.lookahead_depth)
        p_s = "-" if lh.lookahead_depth == 0 else f"{lh.p_hit:.2f}"
        sections.append(
            f"| `{label}` | `{lh.base_policy}` | {d_s} | {p_s} | {r.tokens_per_sec:.2f} "
            f"| {r.tokens_per_sec / fp8_lfu_b.tokens_per_sec:.2f}x "
            f"| {100.0 * r.gpu_hit_rate:.1f}% | {100.0 * r.nvme_miss_rate:.1f}% "
            f"| {r.p95_step_latency_ms:.2f} | {_fmt_db(r.activation_weighted_output_sqnr_db)} | {r.degraded_serves} |"
        )
    sections.append("")

    # Table 5: Gating & upgrade ablations on stationary Zipf (d=1, p_hit=0.75).
    sections.extend(
        [
            "### Table 5: Lookahead Gating & Cold-Prefetch Ablation on Zipf (d=1, p_hit=0.75) (analytical simulation, not hardware measurement)",
            "",
            "| Variant | tok/s | Prefetch Acc | Issued / Skipped | Wasted BW (GB) | Contention (ms) | Out SQNR (dB) | Degraded |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    pol_idle_only = DynamicPrecisionPolicy(
        name="ablate_idle_only",
        hot_format="fp8",
        warm_format="nvfp4",
        cold_format="hqq_w2_g64",
        hot_gpu_count=16,
        warm_ram_count=112,
        upgrade_mode="degraded_first",
        master_copy_on_nvme=True,
        store_warm_on_nvme=False,
        upgrade_freq_threshold=2,
        hot_freq_threshold=4,
        prefetch_in_cold_format=False,
        confidence_threshold=0.0,
    )
    pol_idle_conf = DynamicPrecisionPolicy(
        name="ablate_idle_conf",
        hot_format="fp8",
        warm_format="nvfp4",
        cold_format="hqq_w2_g64",
        hot_gpu_count=16,
        warm_ram_count=112,
        upgrade_mode="degraded_first",
        master_copy_on_nvme=True,
        store_warm_on_nvme=False,
        upgrade_freq_threshold=2,
        hot_freq_threshold=4,
        prefetch_in_cold_format=False,
        confidence_threshold=0.60,
    )
    pol_idle_conf_cold = pol_hybrid_deg
    ablation_specs = [
        ("eager (no gating)", pol_hybrid_deg_uncond, LookaheadConfig(lookahead_depth=1, p_hit=0.75, bus_idle_only=False, base_policy="lfu", seed=seed)),
        ("bus_idle_only", pol_idle_only, LookaheadConfig(lookahead_depth=1, p_hit=0.75, bus_idle_only=True, base_policy="lfu", seed=seed)),
        ("bus_idle + conf(0.60)", pol_idle_conf, LookaheadConfig(lookahead_depth=1, p_hit=0.75, bus_idle_only=True, base_policy="lfu", seed=seed)),
        ("bus_idle + conf(0.60) + cold_pf", pol_idle_conf_cold, LookaheadConfig(lookahead_depth=1, p_hit=0.75, bus_idle_only=True, base_policy="lfu", seed=seed)),
        ("block_for_upgrade + gated", pol_hybrid_blk, LookaheadConfig(lookahead_depth=1, p_hit=0.75, bus_idle_only=True, base_policy="lfu", seed=seed)),
    ]
    for label, pol, lh in ablation_specs:
        r = simulate_dynamic_precision_moe(zipf_trace, cfg, pol, lh, bank)
        pf_acc = "-" if r.prefetch_issued == 0 else f"{100.0 * r.prefetch_accuracy:.1f}%"
        sections.append(
            f"| {label} | {r.tokens_per_sec:.2f} | {pf_acc} "
            f"| {r.prefetch_issued} / {r.prefetch_skipped_confidence} "
            f"| {r.wasted_bandwidth_gb:.2f} | {r.contention_stall_ms:.1f} "
            f"| {_fmt_db(r.activation_weighted_output_sqnr_db)} | {r.degraded_serves} |"
        )
    sections.append("")

    # Table 6: Explicit SSD footprint & slot accounting.
    sections.extend(
        [
            "### Table 6: Per-Layer Dual-Precision SSD Footprint Accounting (analytical simulation, not hardware measurement)",
            "",
            "| Profile | Hot / Warm / Cold | Master+Cold (GB) | Mult | All Distinct (GB) | Mult | Static Part. (GB) | Mult | Eq. GPU Slots (H/W/C) |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for pol in (pol_fp8, pol_nvfp4, pol_hybrid_deg, pol_hybrid_wide, pol_hybrid_w3, pol_alt_awq3):
        fp = compute_ssd_footprint(cfg, pol)
        sections.append(
            f"| `{pol.name}` | `{pol.hot_format}` / `{pol.warm_format}` / `{pol.cold_format}` "
            f"| {fp.master_plus_cold_gb:.3f} | {fp.master_plus_cold_mult:.4f}x "
            f"| {fp.all_distinct_copies_gb:.3f} | {fp.all_distinct_copies_mult:.4f}x "
            f"| {fp.static_partitioned_gb:.3f} | {fp.static_partitioned_mult:.4f}x "
            f"| {fp.eq_gpu_slots_hot} / {fp.eq_gpu_slots_warm} / {fp.eq_gpu_slots_cold} |"
        )

    return "\n".join(sections)


if __name__ == "__main__":
    print(run_benchmark())
