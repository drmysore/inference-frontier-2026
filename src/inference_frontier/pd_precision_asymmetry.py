"""Disaggregated Prefill/Decode Precision Asymmetry & Quantized Draft Matching.

Wave-2 composite module implementing Idea 7:
- Heterogeneous P/D phase pairing ``(hw_P, prec_P, prec_KV_wire, hw_D, prec_D)``
  optimizing ``TFLOPS/$`` on compute-bound prefill and ``GB/s/$`` on
  memory-bandwidth-bound decode independently, with cost-ratio sweeps
  ``c_prefill / c_decode``, KV-wire requantization overhead (fused epilogue vs
  unfused HBM round-trips), and Pareto frontier extraction (``$/1M`` vs
  TTFT / TPOT / E2E latency).
- Real CPU PyTorch 2-layer P -> KV-wire -> D scale-drift experiment using
  ``nvfp4.py`` (``NVFP4`` static prefill ``s_32`` vs dynamic ``s_32`` vs
  ``MXFP4`` vs ``MixFP4`` vs ``FP8 E4M3``) and ``weight_quant.py``
  (weight-only INT4/INT3), flagging any configuration with logit cosine
  similarity ``< 0.99``.
- Lossless quantized-draft speculative verification pairing quantized
  ``DFlashBlockDrafter`` weights (``fp32``, ``fp8_e4m3``, ``nvfp4``, ``mxfp4``,
  ``mixfp4``, ``w4_rtn``, ``w4_hqq``) against an FP32 target via
  ``dflash_spec.exact_speculative_verify``, measuring empirical ``delta_alpha``,
  total variation (TV) distance, and exact break-even draft cost ratio
  ``c_d' / c_d``.

Reuses existing functions and dataclasses from ``hw_sim``, ``cost_model``,
``nvfp4``, ``weight_quant``, ``dflash_spec``, and ``spec_compare`` without
duplicating core roofline, pricing, quantization, or rejection-sampling logic.

DISCLAIMER:
    All throughput, latency, cost (``$/1M`` tokens), pool-share, and Pareto
    numbers are **analytical simulation, not hardware measurement**. Hardware
    and cloud pricing snapshots come from ``hw_sim.py`` and ``cost_model.py``
    (published/approximate specs as of ``2026-12-24``). Only the 2-layer
    P -> KV -> D quantization-drift table and the ``DFlashBlockDrafter``
    rejection-sampling table execute live single-threaded CPU PyTorch code.
"""

from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass, replace
from typing import Any, Literal, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from inference_frontier.cost_model import (
    DEFAULT_INPUT_OUTPUT_RATIO,
    DEFAULT_UTILIZATION,
    HARDWARE_COST_META,
    estimate_token_cost,
)
from inference_frontier.dflash_spec import (
    DFlashBlockDrafter,
    exact_speculative_verify,
    expected_accepted_length,
)
from inference_frontier.hw_sim import (
    HARDWARE_PRESETS,
    KV_BYTES_PER_ELEM,
    MODEL_PRESETS,
    WEIGHT_BYTES_PER_PARAM,
    HardwareSpec,
    ModelSpec,
    Precision,
    estimate_roofline,
)
from inference_frontier.nvfp4 import (
    FP4_E2M1_CODEBOOK,
    FP4_E2M1_MAX,
    FP8_E4M3_MAX,
    NVFP4Tensor,
    _pad_to_blocks,
    dequantize_mixfp4,
    dequantize_mxfp4,
    dequantize_nvfp4,
    quantize_fp8_e4m3,
    quantize_mixfp4,
    quantize_mxfp4,
    quantize_nvfp4,
    quantize_to_codebook,
)
from inference_frontier.spec_compare import (
    DEFAULT_VOCAB_SIZE,
    WorkloadKey,
    compute_expected_tau,
    estimate_draft_params_b,
    get_method_config,
    simulate_spec_method,
)
from inference_frontier.weight_quant import (
    dequantize_weight,
    estimate_weight_memory_gb,
    quantize_hqq,
    quantize_rtn,
)

SIMULATION_TAG = "analytical_pd_precision_asymmetry"
RequantMode = Literal["fused", "unfused"]
ParetoLatencyMetric = Literal["ttft_ms", "tpot_ms", "e2e_ms"]

# Representative pricing reference from cost_model.HARDWARE_COST_META (2026-12-24).
DEFAULT_H200_USD_HR = HARDWARE_COST_META["h200"].cloud_usd_per_hr
DEFAULT_GB200_USD_HR = HARDWARE_COST_META["gb200_nvl72_gpu"].cloud_usd_per_hr
DEFAULT_MI355X_USD_HR = HARDWARE_COST_META["mi355x"].cloud_usd_per_hr


@dataclass(frozen=True)
class PhasePrecisionSpec:
    """Storage, KV-wire, and roofline mapping for one phase precision format."""

    key: str
    label: str
    hw_sim_precision: Precision
    weight_bytes_per_param: float
    kv_bytes_per_elem: float
    is_weight_only_int: bool = False
    bits: int = 16
    group_size: int = 0


PHASE_PREC_SPECS: dict[str, PhasePrecisionSpec] = {
    "bf16": PhasePrecisionSpec(
        key="bf16",
        label="BF16",
        hw_sim_precision="bf16",
        weight_bytes_per_param=WEIGHT_BYTES_PER_PARAM["bf16"],
        kv_bytes_per_elem=KV_BYTES_PER_ELEM["bf16"],
        bits=16,
    ),
    "fp8": PhasePrecisionSpec(
        key="fp8",
        label="FP8 (E4M3)",
        hw_sim_precision="fp8",
        weight_bytes_per_param=WEIGHT_BYTES_PER_PARAM["fp8"],
        kv_bytes_per_elem=KV_BYTES_PER_ELEM["fp8"],
        bits=8,
    ),
    "nvfp4": PhasePrecisionSpec(
        key="nvfp4",
        label="NVFP4 (g=16, 4.50b)",
        hw_sim_precision="fp4",
        weight_bytes_per_param=WEIGHT_BYTES_PER_PARAM["fp4"],
        kv_bytes_per_elem=4.50 / 8.0,
        bits=4,
        group_size=16,
    ),
    "mxfp4": PhasePrecisionSpec(
        key="mxfp4",
        label="MXFP4 (g=32, 4.25b)",
        hw_sim_precision="fp4",
        weight_bytes_per_param=4.25 / 8.0,
        kv_bytes_per_elem=4.25 / 8.0,
        bits=4,
        group_size=32,
    ),
    "mixfp4": PhasePrecisionSpec(
        key="mixfp4",
        label="MixFP4 (g=16, 4.5625b)",
        hw_sim_precision="fp4",
        weight_bytes_per_param=4.5625 / 8.0,
        kv_bytes_per_elem=4.5625 / 8.0,
        bits=4,
        group_size=16,
    ),
    "w4_g128": PhasePrecisionSpec(
        key="w4_g128",
        label="W4 INT (g=128, 4.25b)",
        hw_sim_precision="fp4",
        weight_bytes_per_param=estimate_weight_memory_gb(1.0, bits=4, group_size=128),
        kv_bytes_per_elem=KV_BYTES_PER_ELEM["fp8"],
        is_weight_only_int=True,
        bits=4,
        group_size=128,
    ),
    "w3_g128": PhasePrecisionSpec(
        key="w3_g128",
        label="W3 INT (g=128, 3.25b)",
        hw_sim_precision="fp4",
        weight_bytes_per_param=estimate_weight_memory_gb(1.0, bits=3, group_size=128),
        kv_bytes_per_elem=KV_BYTES_PER_ELEM["fp8"],
        is_weight_only_int=True,
        bits=3,
        group_size=128,
    ),
}


@dataclass(frozen=True)
class HeteroPDConfig:
    """Configuration for a heterogeneous disaggregated P/D deployment."""

    model: str
    prefill_hw: str
    prefill_prec: str
    kv_wire_prec: str
    decode_hw: str
    decode_prec: str
    decode_kv_prec: str | None = None
    batch_size: int = 16
    seq_len: int = 8192
    prefill_tp: int = 1
    decode_tp: int = 1
    mla_ratio: float | None = None
    spec_speedup: float = 1.0
    prefix_hit_rate: float = 0.0
    utilization: float = DEFAULT_UTILIZATION
    input_output_ratio: float = DEFAULT_INPUT_OUTPUT_RATIO
    prefill_usd_per_hr: float | None = None
    decode_usd_per_hr: float | None = None
    requant_mode: RequantMode = "fused"
    requant_extra_passes: int = 1
    wire_bw_gbs: float | None = None
    wire_usd_per_gb: float = 0.0
    scale_inclusive_kv: bool = True
    target_osl_for_e2e: int = 256


@dataclass(frozen=True)
class HeteroPDResult:
    """Analytical cost, latency, and regime output for one P/D pairing."""

    config: HeteroPDConfig
    label: str
    prefill_compute_prec: str
    decode_compute_prec: str
    prefill_native_fp: bool
    decode_native_fp: bool
    prefill_fits_hbm: bool
    decode_fits_hbm: bool
    fits_both_hbm: bool
    prefill_regime: str
    decode_regime: str
    prefill_compute_ms: float
    requant_p_ms: float
    kv_wire_ms: float
    requant_d_ms: float
    ttft_ms: float
    tpot_ms: float
    e2e_ms: float
    prefill_tok_s: float
    decode_tok_s: float
    kv_prefill_gb: float
    kv_wire_gb: float
    kv_decode_gb: float
    wire_bw_gbs: float
    prefill_usd_per_hr_total: float
    decode_usd_per_hr_total: float
    prefill_usd_per_1m_in: float
    wire_usd_per_1m_in: float
    input_usd_per_1m: float
    output_usd_per_1m: float
    blended_usd_per_1m: float
    prefill_cost_share: float
    simulation_tag: str = SIMULATION_TAG


@dataclass(frozen=True)
class QuantDraftCostResult:
    """Analytical quantized-drafter latency/speedup vs FP8/BF16 target verify."""

    method: str
    target_hw: str
    target_prec: str
    draft_prec: str
    batch_size: int
    seq_len: int
    alpha_fp: float
    delta_alpha: float
    alpha_q: float
    tau_fp: float
    tau_q: float
    draft_params_b: float
    draft_ms_fp: float
    draft_ms_q: float
    verify_ms: float
    c_d: float
    c_d_prime: float
    draft_cost_ratio_q_over_fp: float
    breakeven_c_d_prime_over_c_d: float
    max_delta_alpha_for_speedup: float
    speedup_fp: float
    speedup_q: float
    breaks_even: bool
    simulation_tag: str = SIMULATION_TAG


@dataclass(frozen=True)
class PDDriftResult:
    """Executed CPU PyTorch P -> KV-wire -> D quantization drift metrics."""

    label: str
    prefill_act_fmt: str
    kv_wire_fmt: str
    decode_weight_fmt: str
    outlier_scale: float
    scale_drift_ratio: float
    kv_clip_fraction: float
    kv_rel_l2_prefill: float
    kv_rel_l2_decode: float
    logit_cos_sim_mean: float
    logit_cos_sim_min: float
    logit_rel_l2_mean: float
    flagged: bool


@dataclass(frozen=True)
class QuantizedDraftVerifyResult:
    """Executed CPU PyTorch quantized DFlashBlockDrafter + exact verify result."""

    draft_fmt: str
    bits_per_param: float
    weight_rel_l2: float
    draft_kl_from_fp32: float
    alpha_fp32: float
    alpha_q: float
    delta_alpha: float
    tau_theoretical: float
    tau_empirical: float
    slot0_tv_distance: float
    n_trials: int
    lossless_pass: bool
    breakeven_c_d_prime_over_c_d: float


def _resolve_phase_prec(prec: str) -> PhasePrecisionSpec:
    if prec not in PHASE_PREC_SPECS:
        raise KeyError(
            f"Unknown phase precision {prec!r}. Available: {sorted(PHASE_PREC_SPECS)}"
        )
    return PHASE_PREC_SPECS[prec]


def _resolve_hw(hw: HardwareSpec | str) -> HardwareSpec:
    if isinstance(hw, HardwareSpec):
        return hw
    if hw in HARDWARE_PRESETS:
        return HARDWARE_PRESETS[hw]
    raise KeyError(f"Unknown hardware preset {hw!r}. Available: {sorted(HARDWARE_PRESETS)}")


def _resolve_model(model: ModelSpec | str) -> ModelSpec:
    if isinstance(model, ModelSpec):
        return model
    if model in MODEL_PRESETS:
        return MODEL_PRESETS[model]
    raise KeyError(f"Unknown model preset {model!r}. Available: {sorted(MODEL_PRESETS)}")


def _scale_hw_for_tp(hw: HardwareSpec, tp: int) -> HardwareSpec:
    """Ideal linear TP/EP pool scaling (zero collective overhead; tp=1 is identity)."""
    if tp < 1:
        raise ValueError(f"tp must be >= 1, got {tp}")
    if tp == 1:
        return hw
    return replace(
        hw,
        hbm_capacity_gb=hw.hbm_capacity_gb * tp,
        hbm_bw_gbs=hw.hbm_bw_gbs * tp,
        ram_capacity_gb=hw.ram_capacity_gb * tp,
        ram_bw_gbs=hw.ram_bw_gbs * tp,
        nvme_bw_gbs=hw.nvme_bw_gbs * tp,
        bf16_tflops=hw.bf16_tflops * tp,
        fp8_tflops=(hw.fp8_tflops * tp) if hw.fp8_tflops is not None else None,
        fp4_tflops=(hw.fp4_tflops * tp) if hw.fp4_tflops is not None else None,
        interconnect_gbs=hw.interconnect_gbs * tp,
        interconnect_bi_gbs=hw.interconnect_bi_gbs * tp,
    )


def _kv_bytes_for_spec(
    model: ModelSpec,
    batch_size: int,
    seq_len: int,
    mla_ratio: float,
    prec_spec: PhasePrecisionSpec,
    scale_inclusive_kv: bool,
) -> float:
    elem_bytes = (
        prec_spec.kv_bytes_per_elem
        if scale_inclusive_kv
        else KV_BYTES_PER_ELEM[prec_spec.hw_sim_precision]
    )
    return (
        batch_size
        * seq_len
        * 2.0
        * model.n_layers
        * model.n_kv_heads
        * model.head_dim
        * elem_bytes
        / mla_ratio
    ) / 1e9


def evaluate_hetero_pd(cfg: HeteroPDConfig) -> HeteroPDResult:
    """Evaluate a heterogeneous disaggregated P/D pairing analytically.

    Reuses ``hw_sim.estimate_roofline`` and ``cost_model.estimate_token_cost``
    for prefill and decode pools independently, then attaches exact KV-wire
    sizing, fused vs unfused requantization HBM round-trips, and optional wire
    transfer pricing. All outputs are analytical simulations, not measurements.
    """
    m = _resolve_model(cfg.model)
    hw_p_unit = _resolve_hw(cfg.prefill_hw)
    hw_d_unit = _resolve_hw(cfg.decode_hw)
    p_spec = _resolve_phase_prec(cfg.prefill_prec)
    kw_spec = _resolve_phase_prec(cfg.kv_wire_prec)
    d_spec = _resolve_phase_prec(cfg.decode_prec)
    d_kv_key = cfg.kv_wire_prec if cfg.decode_kv_prec is None else cfg.decode_kv_prec
    d_kv_spec = _resolve_phase_prec(d_kv_key)

    if cfg.requant_mode not in ("fused", "unfused"):
        raise ValueError(f"Unsupported requant_mode {cfg.requant_mode!r}")
    if cfg.requant_extra_passes < 0:
        raise ValueError(f"requant_extra_passes must be >= 0, got {cfg.requant_extra_passes}")
    if cfg.target_osl_for_e2e < 1:
        raise ValueError(f"target_osl_for_e2e must be >= 1, got {cfg.target_osl_for_e2e}")
    if cfg.wire_usd_per_gb < 0.0:
        raise ValueError(f"wire_usd_per_gb must be >= 0, got {cfg.wire_usd_per_gb}")

    mla_ratio = m.default_mla_ratio if cfg.mla_ratio is None else float(cfg.mla_ratio)
    hw_p = _scale_hw_for_tp(hw_p_unit, cfg.prefill_tp)
    hw_d = _scale_hw_for_tp(hw_d_unit, cfg.decode_tp)

    unit_p_usd = (
        HARDWARE_COST_META[hw_p_unit.key].cloud_usd_per_hr
        if cfg.prefill_usd_per_hr is None
        else float(cfg.prefill_usd_per_hr)
    )
    unit_d_usd = (
        HARDWARE_COST_META[hw_d_unit.key].cloud_usd_per_hr
        if cfg.decode_usd_per_hr is None
        else float(cfg.decode_usd_per_hr)
    )
    p_usd_hr = unit_p_usd * cfg.prefill_tp
    d_usd_hr = unit_d_usd * cfg.decode_tp

    # Prefill pool baseline via cost_model / hw_sim (disagg_pd=True isolates prefill).
    p_cost = estimate_token_cost(
        hardware=hw_p,
        model=m,
        precision=p_spec.hw_sim_precision,
        batch_size=cfg.batch_size,
        seq_len=cfg.seq_len,
        mla_ratio=mla_ratio,
        spec_speedup=1.0,
        prefix_hit_rate=cfg.prefix_hit_rate,
        utilization=cfg.utilization,
        cloud_usd_per_hr=p_usd_hr,
        input_output_ratio=cfg.input_output_ratio,
        tdp_watts=HARDWARE_COST_META[hw_p_unit.key].tdp_watts * cfg.prefill_tp,
        disagg_pd=True,
    )
    p_rf = estimate_roofline(
        model=m,
        hw=hw_p,
        precision=p_spec.hw_sim_precision,
        batch_size=cfg.batch_size,
        seq_len=cfg.seq_len,
        mla_ratio=mla_ratio,
        spec_speedup=1.0,
        disagg_pd=True,
    )

    kv_prefill_gb = _kv_bytes_for_spec(
        m, cfg.batch_size, cfg.seq_len, mla_ratio, p_spec, cfg.scale_inclusive_kv
    )
    kv_wire_gb = _kv_bytes_for_spec(
        m, cfg.batch_size, cfg.seq_len, mla_ratio, kw_spec, cfg.scale_inclusive_kv
    )
    kv_decode_gb = _kv_bytes_for_spec(
        m, cfg.batch_size, cfg.seq_len, mla_ratio, d_kv_spec, cfg.scale_inclusive_kv
    )

    # Adjust prefill HBM fit and compute time when exact phase precision bytes differ
    # from hw_sim's default table (e.g., MXFP4 4.25b vs NVFP4 4.50b, scale-inclusive KV).
    p_weights_gb = m.total_params_b * p_spec.weight_bytes_per_param
    p_active_w_gb = m.active_params_b * p_spec.weight_bytes_per_param
    p_total_mem_gb = p_weights_gb + kv_prefill_gb
    p_fits_hbm = p_total_mem_gb <= hw_p.hbm_capacity_gb
    p_prefill_w_gb = (
        p_weights_gb if (m.is_moe and cfg.batch_size * cfg.seq_len >= 128) else p_active_w_gb
    )
    p_bytes = (p_prefill_w_gb + kv_prefill_gb) * 1e9
    p_ai = p_rf.prefill_flops / p_bytes
    p_regime = "compute_bound" if p_ai >= p_rf.ridge_point else "memory_bound"

    if p_spec.weight_bytes_per_param == WEIGHT_BYTES_PER_PARAM[p_spec.hw_sim_precision] and (
        not cfg.scale_inclusive_kv
        or p_spec.kv_bytes_per_elem == KV_BYTES_PER_ELEM[p_spec.hw_sim_precision]
    ):
        prefill_compute_ms = p_rf.ttft_ms - p_rf.kv_transfer_ms
    else:
        if not p_fits_hbm and p_rf.fits_in_hbm:
            # Query hw_sim offload tier BW via a total_params_b proxy matching p_total_mem_gb.
            kv_hw_sim = _kv_bytes_for_spec(m, cfg.batch_size, cfg.seq_len, mla_ratio, p_spec, False)
            w_scale = WEIGHT_BYTES_PER_PARAM[p_spec.hw_sim_precision]
            m_proxy = replace(m, total_params_b=max(1e-6, (p_total_mem_gb - kv_hw_sim) / w_scale))
            p_bw_gbs = estimate_roofline(
                m_proxy, hw_p, precision=p_spec.hw_sim_precision,
                batch_size=cfg.batch_size, seq_len=cfg.seq_len,
                mla_ratio=mla_ratio, spec_speedup=1.0, disagg_pd=True,
            ).effective_bw_gbs
        else:
            p_bw_gbs = p_rf.effective_bw_gbs
        prefill_compute_ms = (
            max(
                p_rf.prefill_flops / (p_rf.effective_tflops * 1e12),
                p_bytes / (p_bw_gbs * 1e9),
            )
            * 1000.0
        )

    # Decode pool baseline via cost_model / hw_sim.
    # Weight-only integer formats (W4/W3) use FP8/BF16 Tensor Core compute instead of
    # crediting native FP4 Tensor Cores to integer weights.
    d_compute_query_prec: Precision = (
        "fp8" if d_spec.is_weight_only_int else d_spec.hw_sim_precision
    )
    d_cost = estimate_token_cost(
        hardware=hw_d,
        model=m,
        precision=d_compute_query_prec,
        batch_size=cfg.batch_size,
        seq_len=cfg.seq_len,
        mla_ratio=mla_ratio,
        spec_speedup=cfg.spec_speedup,
        prefix_hit_rate=cfg.prefix_hit_rate,
        utilization=cfg.utilization,
        cloud_usd_per_hr=d_usd_hr,
        input_output_ratio=cfg.input_output_ratio,
        tdp_watts=HARDWARE_COST_META[hw_d_unit.key].tdp_watts * cfg.decode_tp,
        disagg_pd=True,
    )
    d_rf = estimate_roofline(
        model=m,
        hw=hw_d,
        precision=d_compute_query_prec,
        batch_size=cfg.batch_size,
        seq_len=cfg.seq_len,
        mla_ratio=mla_ratio,
        spec_speedup=cfg.spec_speedup,
        disagg_pd=True,
    )

    d_weights_gb = m.total_params_b * d_spec.weight_bytes_per_param
    d_active_w_gb = m.active_params_b * d_spec.weight_bytes_per_param
    d_total_mem_gb = d_weights_gb + kv_decode_gb
    d_fits_hbm = d_total_mem_gb <= hw_d.hbm_capacity_gb

    # If decode triggers offload while hw_sim's query prec fit (or vice versa), grab
    # offload-aware effective BW via hw_sim at the storage-closest precision.
    if d_fits_hbm != d_rf.fits_in_hbm:
        d_bw_ref = estimate_roofline(
            model=m,
            hw=hw_d,
            precision=d_spec.hw_sim_precision,
            batch_size=cfg.batch_size,
            seq_len=cfg.seq_len,
            mla_ratio=mla_ratio,
            spec_speedup=cfg.spec_speedup,
            disagg_pd=True,
        )
        d_eff_bw_gbs = d_bw_ref.effective_bw_gbs
    else:
        d_eff_bw_gbs = d_rf.effective_bw_gbs

    d_bytes = (d_active_w_gb + kv_decode_gb) * 1e9
    d_ai = d_rf.decode_flops / d_bytes
    d_regime = "compute_bound" if d_ai >= d_rf.ridge_point else "memory_bound"

    if (
        d_spec.key == d_compute_query_prec
        and d_kv_spec.key == d_spec.key
        and not cfg.scale_inclusive_kv
    ):
        tpot_ms = d_rf.tpot_ms
    elif (
        d_spec.weight_bytes_per_param == WEIGHT_BYTES_PER_PARAM[d_compute_query_prec]
        and d_kv_spec.kv_bytes_per_elem == KV_BYTES_PER_ELEM[d_compute_query_prec]
        and not cfg.scale_inclusive_kv
    ):
        tpot_ms = d_rf.tpot_ms
    else:
        t_decode_s = max(
            d_rf.decode_flops / (d_rf.effective_tflops * 1e12),
            d_bytes / (d_eff_bw_gbs * 1e9),
        )
        tpot_ms = (t_decode_s * 1000.0) / cfg.spec_speedup

    # Wire bandwidth & transfer latency (defaults to slower endpoint interconnect).
    if cfg.wire_bw_gbs is not None:
        if cfg.wire_bw_gbs <= 0.0:
            raise ValueError(f"wire_bw_gbs must be > 0, got {cfg.wire_bw_gbs}")
        wire_bw = float(cfg.wire_bw_gbs)
    else:
        endpoints = [bw for bw in (hw_p.interconnect_gbs, hw_d.interconnect_gbs) if bw > 0.0]
        wire_bw = min(endpoints) if endpoints else 0.0
    kv_wire_ms = (kv_wire_gb / wire_bw) * 1000.0 if wire_bw > 0.0 else 0.0

    # Requantization HBM round-trip overhead when precisions cross format boundaries.
    if cfg.requant_mode == "fused" or cfg.requant_extra_passes == 0:
        requant_p_ms = 0.0
        requant_d_ms = 0.0
    else:
        passes = float(cfg.requant_extra_passes)
        requant_p_ms = (
            passes * ((kv_prefill_gb + kv_wire_gb) / p_rf.effective_bw_gbs) * 1000.0
            if cfg.prefill_prec != cfg.kv_wire_prec
            else 0.0
        )
        requant_d_ms = (
            passes * ((kv_wire_gb + kv_decode_gb) / d_eff_bw_gbs) * 1000.0
            if cfg.kv_wire_prec != d_kv_key
            else 0.0
        )

    ttft_ms = prefill_compute_ms + requant_p_ms + kv_wire_ms + requant_d_ms
    e2e_ms = ttft_ms + cfg.target_osl_for_e2e * tpot_ms

    # Sustained pool throughput and $/1M token cost (reusing cost_model formulas).
    prefill_busy_ms = prefill_compute_ms + requant_p_ms
    prefill_tok_s = ((cfg.batch_size * cfg.seq_len) / (prefill_busy_ms / 1000.0)) * cfg.utilization
    decode_tok_s = ((cfg.batch_size * 1000.0) / tpot_ms) * cfg.utilization

    uncached_frac = 1.0 - cfg.prefix_hit_rate
    prefill_usd_per_1m_in = ((p_usd_hr / 3600.0) * 1e6 / prefill_tok_s) * uncached_frac
    kv_gb_per_in_tok = (kv_wire_gb / (cfg.batch_size * cfg.seq_len)) * uncached_frac
    wire_usd_per_1m_in = kv_gb_per_in_tok * 1e6 * cfg.wire_usd_per_gb
    input_usd_per_1m = prefill_usd_per_1m_in + wire_usd_per_1m_in

    # Decode setup requantization amortized over target_osl_for_e2e output tokens per seq.
    d_setup_frac = requant_d_ms / max(cfg.target_osl_for_e2e * tpot_ms, 1e-12)
    decode_eff_tok_s = decode_tok_s / (1.0 + d_setup_frac)
    output_usd_per_1m = (d_usd_hr / 3600.0) * 1e6 / decode_eff_tok_s

    r = cfg.input_output_ratio
    w_in = r / (r + 1.0)
    w_out = 1.0 / (r + 1.0)
    blended_usd_per_1m = w_in * input_usd_per_1m + w_out * output_usd_per_1m
    prefill_cost_share = (
        (w_in * prefill_usd_per_1m_in) / blended_usd_per_1m
        if blended_usd_per_1m > 0.0
        else 0.0
    )

    # Keep references to cost_model return fields verified (native support flag etc.).
    _ = (p_cost.simulation_tag, d_cost.simulation_tag)

    hw_p_short = "gb200" if cfg.prefill_hw == "gb200_nvl72_gpu" else cfg.prefill_hw
    hw_d_short = "gb200" if cfg.decode_hw == "gb200_nvl72_gpu" else cfg.decode_hw
    kv_suffix = "" if d_kv_key == cfg.kv_wire_prec else f"->{d_kv_key}"
    label = (
        f"({hw_p_short}:{cfg.prefill_prec}-P, {cfg.kv_wire_prec}{kv_suffix}-KV, "
        f"{hw_d_short}:{cfg.decode_prec}-D)"
    )

    return HeteroPDResult(
        config=cfg,
        label=label,
        prefill_compute_prec=p_rf.compute_precision_used,
        decode_compute_prec=d_rf.compute_precision_used,
        prefill_native_fp=p_rf.native_compute_supported,
        decode_native_fp=(
            d_rf.native_compute_supported and not d_spec.is_weight_only_int
        ),
        prefill_fits_hbm=p_fits_hbm,
        decode_fits_hbm=d_fits_hbm,
        fits_both_hbm=(p_fits_hbm and d_fits_hbm),
        prefill_regime=p_regime,
        decode_regime=d_regime,
        prefill_compute_ms=prefill_compute_ms,
        requant_p_ms=requant_p_ms,
        kv_wire_ms=kv_wire_ms,
        requant_d_ms=requant_d_ms,
        ttft_ms=ttft_ms,
        tpot_ms=tpot_ms,
        e2e_ms=e2e_ms,
        prefill_tok_s=prefill_tok_s,
        decode_tok_s=decode_eff_tok_s,
        kv_prefill_gb=kv_prefill_gb,
        kv_wire_gb=kv_wire_gb,
        kv_decode_gb=kv_decode_gb,
        wire_bw_gbs=wire_bw,
        prefill_usd_per_hr_total=p_usd_hr,
        decode_usd_per_hr_total=d_usd_hr,
        prefill_usd_per_1m_in=prefill_usd_per_1m_in,
        wire_usd_per_1m_in=wire_usd_per_1m_in,
        input_usd_per_1m=input_usd_per_1m,
        output_usd_per_1m=output_usd_per_1m,
        blended_usd_per_1m=blended_usd_per_1m,
        prefill_cost_share=prefill_cost_share,
    )


def compute_pareto_frontier(
    results: Sequence[HeteroPDResult],
    latency_metric: ParetoLatencyMetric = "tpot_ms",
    require_fit: bool = True,
) -> list[HeteroPDResult]:
    """Return non-dominated frontier minimizing ``(blended_usd_per_1m, latency_metric)``.

    Sorted by ascending ``latency_metric`` (fastest latency first; highest cost
    at left, lowest cost at right along the frontier).
    """
    if latency_metric not in ("ttft_ms", "tpot_ms", "e2e_ms"):
        raise ValueError(f"Unsupported latency_metric {latency_metric!r}")

    pool = [r for r in results if (r.fits_both_hbm if require_fit else True)]
    if not pool:
        return []

    def _lat(r: HeteroPDResult) -> float:
        return float(getattr(r, latency_metric))

    ordered = sorted(pool, key=lambda r: (_lat(r), r.blended_usd_per_1m))
    frontier: list[HeteroPDResult] = []
    best_cost = float("inf")
    eps = 1e-12
    for r in ordered:
        if r.blended_usd_per_1m < best_cost - eps:
            frontier.append(r)
            best_cost = r.blended_usd_per_1m
    return frontier


def build_default_pd_candidates(
    model: str = "llama3_70b",
    batch_size: int = 16,
    seq_len: int = 8192,
    prefill_tp: int = 1,
    decode_tp: int = 1,
    input_output_ratio: float = DEFAULT_INPUT_OUTPUT_RATIO,
    requant_mode: RequantMode = "fused",
    wire_bw_gbs: float | None = None,
    prefill_usd_per_hr: float | None = None,
    decode_usd_per_hr: float | None = None,
    target_osl_for_e2e: int = 256,
) -> list[HeteroPDConfig]:
    """Construct symmetric baselines + asymmetric P/D ablations (Idea 7 grid)."""
    specs: list[tuple[str, str, str, str, str]] = [
        # Symmetric homogeneous baselines
        ("gb200_nvl72_gpu", "bf16", "bf16", "gb200_nvl72_gpu", "bf16"),
        ("gb200_nvl72_gpu", "fp8", "fp8", "gb200_nvl72_gpu", "fp8"),
        ("gb200_nvl72_gpu", "nvfp4", "nvfp4", "gb200_nvl72_gpu", "nvfp4"),
        ("mi355x", "bf16", "bf16", "mi355x", "bf16"),
        ("mi355x", "fp8", "fp8", "mi355x", "fp8"),
        ("mi355x", "mxfp4", "mxfp4", "mi355x", "mxfp4"),
        ("h200", "fp8", "fp8", "h200", "fp8"),
        ("h200", "nvfp4", "nvfp4", "h200", "nvfp4"),
        ("h200", "w4_g128", "fp8", "h200", "w4_g128"),
        # Key precision ablations from Idea 7
        ("gb200_nvl72_gpu", "nvfp4", "fp8", "h200", "nvfp4"),
        ("gb200_nvl72_gpu", "fp8", "fp8", "h200", "nvfp4"),
        ("gb200_nvl72_gpu", "nvfp4", "nvfp4", "h200", "fp8"),
        # Heterogeneous compute-matched pairings (GB200/MI355X FP4 P + H200 FP4/W4/W3 D)
        ("gb200_nvl72_gpu", "nvfp4", "nvfp4", "h200", "nvfp4"),
        ("gb200_nvl72_gpu", "mxfp4", "mxfp4", "h200", "mxfp4"),
        ("gb200_nvl72_gpu", "nvfp4", "fp8", "h200", "w4_g128"),
        ("gb200_nvl72_gpu", "nvfp4", "fp8", "h200", "w3_g128"),
        ("mi355x", "mxfp4", "mxfp4", "h200", "mxfp4"),
        ("mi355x", "mxfp4", "fp8", "h200", "w3_g128"),
        ("gb200_nvl72_gpu", "nvfp4", "nvfp4", "mi355x", "mxfp4"),
        ("gb200_nvl72_gpu", "nvfp4", "fp8", "mi355x", "w3_g128"),
        ("mi355x", "mxfp4", "fp8", "mi355x", "w3_g128"),
    ]
    configs: list[HeteroPDConfig] = []
    for hw_p, pp, kw, hw_d, dp in specs:
        # Skip h200 w4_g128 prefill (not a valid prefill precision ablation; use fp8).
        if pp == "w4_g128":
            pp = "fp8"
        configs.append(
            HeteroPDConfig(
                model=model,
                prefill_hw=hw_p,
                prefill_prec=pp,
                kv_wire_prec=kw,
                decode_hw=hw_d,
                decode_prec=dp,
                decode_kv_prec=kw,
                batch_size=batch_size,
                seq_len=seq_len,
                prefill_tp=prefill_tp,
                decode_tp=decode_tp,
                input_output_ratio=input_output_ratio,
                prefill_usd_per_hr=prefill_usd_per_hr,
                decode_usd_per_hr=decode_usd_per_hr,
                requant_mode=requant_mode,
                wire_bw_gbs=wire_bw_gbs,
                target_osl_for_e2e=target_osl_for_e2e,
            )
        )
    return configs


def sweep_cost_ratio(
    ratios: Sequence[float] = (1.0, 1.25, 1.5, 1.75, 2.0, 2.5),
    h200_usd_per_hr: float = DEFAULT_H200_USD_HR,
    model: str = "llama3_70b",
    batch_size: int = 16,
    seq_len: int = 8192,
    input_output_ratio: float = DEFAULT_INPUT_OUTPUT_RATIO,
    prefill_tp: int = 1,
    decode_tp: int = 1,
    requant_mode: RequantMode = "fused",
) -> list[dict[str, Any]]:
    """Sweep ``c_GB200 / c_H200`` and compare homogeneous vs heterogeneous P/D."""
    rows: list[dict[str, Any]] = []
    for ratio in ratios:
        if ratio <= 0.0:
            raise ValueError(f"cost ratio must be > 0, got {ratio}")
        gb200_hr = h200_usd_per_hr * ratio
        pair_defs = (
            ("gb200_fp8_sym", "gb200_nvl72_gpu", "fp8", "fp8", "gb200_nvl72_gpu", "fp8", gb200_hr, gb200_hr),
            ("h200_fp8_sym", "h200", "fp8", "fp8", "h200", "fp8", h200_usd_per_hr, h200_usd_per_hr),
            ("gb200_fp4_sym", "gb200_nvl72_gpu", "nvfp4", "nvfp4", "gb200_nvl72_gpu", "nvfp4", gb200_hr, gb200_hr),
            ("h200_fp4_sym", "h200", "nvfp4", "nvfp4", "h200", "nvfp4", h200_usd_per_hr, h200_usd_per_hr),
            ("het_fp4_fp4_fp4", "gb200_nvl72_gpu", "nvfp4", "nvfp4", "h200", "nvfp4", gb200_hr, h200_usd_per_hr),
            ("het_fp4_fp8_fp4", "gb200_nvl72_gpu", "nvfp4", "fp8", "h200", "nvfp4", gb200_hr, h200_usd_per_hr),
            ("het_fp4_fp8_w3", "gb200_nvl72_gpu", "nvfp4", "fp8", "h200", "w3_g128", gb200_hr, h200_usd_per_hr),
        )
        costs: dict[str, HeteroPDResult] = {}
        for key, hp, pp, kw, hd, dp, cp, cd in pair_defs:
            costs[key] = evaluate_hetero_pd(
                HeteroPDConfig(
                    model=model,
                    prefill_hw=hp,
                    prefill_prec=pp,
                    kv_wire_prec=kw,
                    decode_hw=hd,
                    decode_prec=dp,
                    decode_kv_prec=kw,
                    batch_size=batch_size,
                    seq_len=seq_len,
                    prefill_tp=prefill_tp,
                    decode_tp=decode_tp,
                    input_output_ratio=input_output_ratio,
                    prefill_usd_per_hr=cp,
                    decode_usd_per_hr=cd,
                    requant_mode=requant_mode,
                )
            )
        best_sym = min(
            ("gb200_fp8_sym", "h200_fp8_sym", "gb200_fp4_sym", "h200_fp4_sym"),
            key=lambda k: costs[k].blended_usd_per_1m,
        )
        best_het = min(
            ("het_fp4_fp4_fp4", "het_fp4_fp8_fp4", "het_fp4_fp8_w3"),
            key=lambda k: costs[k].blended_usd_per_1m,
        )
        gb_fp8 = costs["gb200_fp8_sym"].blended_usd_per_1m
        h_fp8 = costs["h200_fp8_sym"].blended_usd_per_1m
        het_fp4 = costs["het_fp4_fp4_fp4"].blended_usd_per_1m
        het_w3 = costs["het_fp4_fp8_w3"].blended_usd_per_1m
        rows.append(
            {
                "ratio": ratio,
                "gb200_usd_per_hr": gb200_hr,
                "h200_usd_per_hr": h200_usd_per_hr,
                "results": costs,
                "best_sym_key": best_sym,
                "best_het_key": best_het,
                "het_fp4_savings_vs_gb200_fp8_pct": 100.0 * (1.0 - het_fp4 / gb_fp8),
                "het_fp4_savings_vs_h200_fp8_pct": 100.0 * (1.0 - het_fp4 / h_fp8),
                "het_fp4_savings_vs_best_fp4_sym_pct": 100.0
                * (
                    1.0
                    - het_fp4
                    / min(
                        costs["gb200_fp4_sym"].blended_usd_per_1m,
                        costs["h200_fp4_sym"].blended_usd_per_1m,
                    )
                ),
                "het_w3_savings_vs_gb200_fp8_pct": 100.0 * (1.0 - het_w3 / gb_fp8),
            }
        )
    return rows


# ---------------------------------------------------------------------------
# Component 2: Real CPU Quantization Parity & P -> KV-wire -> D Scale Drift
# ---------------------------------------------------------------------------

def _quantize_fp8_scaled(x: torch.Tensor) -> torch.Tensor:
    """Per-tensor scaled IEEE/NVIDIA FP8 E4M3fn round-trip via ``nvfp4.quantize_fp8_e4m3``."""
    xf = x.to(dtype=torch.float32)
    amax = float(xf.abs().amax().item())
    if amax == 0.0:
        return torch.zeros_like(x)
    scale = amax / FP8_E4M3_MAX
    return (quantize_fp8_e4m3(xf / scale) * scale).to(dtype=x.dtype)


def _quantize_nvfp4_with_fixed_scale(
    x: torch.Tensor,
    global_scale: torch.Tensor,
    block_size: int = 16,
) -> tuple[torch.Tensor, float]:
    """Quantize tensor to NVFP4 reusing a frozen prefill ``s_32`` global scale.

    Returns ``(dequantized_tensor, clip_fraction)``, where ``clip_fraction`` is
    the fraction of elements exceeding ``6 * 448 * s_32``.
    """
    blocks, orig_shape, orig_numel, orig_dtype = _pad_to_blocks(x, block_size)
    g = global_scale.to(device=blocks.device, dtype=torch.float32)
    max_repr = FP4_E2M1_MAX * FP8_E4M3_MAX * float(g.item())
    if max_repr <= 0.0:
        zeros = torch.zeros(orig_shape, dtype=orig_dtype, device=x.device)
        clip_frac = float((x.abs() > 0.0).to(torch.float32).mean().item())
        return zeros, clip_frac

    flat_orig = x.reshape(-1).to(dtype=torch.float32)
    clip_frac = float((flat_orig.abs() > max_repr).to(torch.float32).mean().item())

    block_amax = blocks.abs().amax(dim=-1)
    raw_block_scales = block_amax / (FP4_E2M1_MAX * g)
    block_scales = quantize_fp8_e4m3(raw_block_scales)
    eff_scales = block_scales * g
    safe_eff = torch.where(eff_scales > 0.0, eff_scales, torch.ones_like(eff_scales))
    scaled = blocks / safe_eff.unsqueeze(-1)
    _, indices = quantize_to_codebook(scaled, FP4_E2M1_CODEBOOK)
    zero_mask = eff_scales == 0.0
    if zero_mask.any():
        indices = torch.where(
            zero_mask.unsqueeze(-1), torch.full_like(indices, 7), indices
        )
    q = NVFP4Tensor(
        indices=indices,
        block_scales=block_scales,
        global_scale=g,
        block_size=block_size,
        orig_shape=orig_shape,
        orig_numel=orig_numel,
        orig_dtype=orig_dtype,
    )
    return dequantize_nvfp4(q), clip_frac


def _quantize_tensor_by_fmt(
    x: torch.Tensor,
    fmt: str,
    fixed_nvfp4_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, float, torch.Tensor | None]:
    """Quantize/dequantize a tensor by format name; returns ``(x_hat, clip_frac, s32)``."""
    if fmt == "fp32":
        return x, 0.0, None
    if fmt == "fp8_e4m3":
        return _quantize_fp8_scaled(x), 0.0, None
    if fmt in ("nvfp4", "nvfp4_dynamic"):
        q = quantize_nvfp4(x, block_size=16)
        return dequantize_nvfp4(q), 0.0, q.global_scale
    if fmt == "nvfp4_static":
        if fixed_nvfp4_scale is None:
            q = quantize_nvfp4(x, block_size=16)
            return dequantize_nvfp4(q), 0.0, q.global_scale
        x_hat, clip_frac = _quantize_nvfp4_with_fixed_scale(x, fixed_nvfp4_scale, block_size=16)
        return x_hat, clip_frac, fixed_nvfp4_scale
    if fmt == "mxfp4":
        q = quantize_mxfp4(x, block_size=32)
        return dequantize_mxfp4(q), 0.0, None
    if fmt == "mixfp4":
        q = quantize_mixfp4(x, block_size=16)
        return dequantize_mixfp4(q), 0.0, q.global_scale
    if fmt == "w4_rtn" and x.ndim == 2:
        qw = quantize_rtn(x, bits=4, group_size=16)
        return dequantize_weight(qw), 0.0, None
    if fmt == "w4_hqq" and x.ndim == 2:
        qw = quantize_hqq(x, bits=4, group_size=16, iters=12)
        return dequantize_weight(qw), 0.0, None
    if fmt == "w3_rtn" and x.ndim == 2:
        qw = quantize_rtn(x, bits=3, group_size=16)
        return dequantize_weight(qw), 0.0, None
    if fmt == "w3_hqq" and x.ndim == 2:
        qw = quantize_hqq(x, bits=3, group_size=16, iters=12)
        return dequantize_weight(qw), 0.0, None
    raise ValueError(f"Unsupported quantization format {fmt!r} for shape {tuple(x.shape)}")


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt() * self.weight


class _TinyGQALayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int, mlp_mult: int = 2) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = d_model // n_heads
        self.n_rep = n_heads // n_kv_heads
        self.norm1 = _RMSNorm(d_model)
        self.q_proj = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = _RMSNorm(d_model)
        h_dim = d_model * mlp_mult
        self.gate_proj = nn.Linear(d_model, h_dim, bias=False)
        self.up_proj = nn.Linear(d_model, h_dim, bias=False)
        self.down_proj = nn.Linear(h_dim, d_model, bias=False)

    def forward_with_cache(
        self,
        x: torch.Tensor,
        past_k: torch.Tensor | None = None,
        past_v: torch.Tensor | None = None,
        is_causal: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, seq, d = x.shape
        h = self.norm1(x)
        q = self.q_proj(h).view(bsz, seq, self.n_heads, self.head_dim).transpose(1, 2)
        k_new = self.k_proj(h).view(bsz, seq, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v_new = self.v_proj(h).view(bsz, seq, self.n_kv_heads, self.head_dim).transpose(1, 2)

        k_all = k_new if past_k is None else torch.cat([past_k, k_new], dim=2)
        v_all = v_new if past_v is None else torch.cat([past_v, v_new], dim=2)

        if self.n_rep > 1:
            k_rep = k_all.repeat_interleave(self.n_rep, dim=1)
            v_rep = v_all.repeat_interleave(self.n_rep, dim=1)
        else:
            k_rep, v_rep = k_all, v_all

        attn = F.scaled_dot_product_attention(q, k_rep, v_rep, is_causal=is_causal)
        attn = attn.transpose(1, 2).contiguous().view(bsz, seq, d)
        x = x + self.o_proj(attn)
        ff = self.norm2(x)
        x = x + self.down_proj(F.silu(self.gate_proj(ff)) * self.up_proj(ff))
        return x, k_new, v_new


class TinyTwoLayerCausalLM(nn.Module):
    """Minimal 2-layer GQA causal LM for CPU P -> KV-wire -> D mismatch tests."""

    def __init__(
        self,
        vocab_size: int = 64,
        d_model: int = 64,
        n_heads: int = 4,
        n_kv_heads: int = 2,
        max_len: int = 128,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.layers = nn.ModuleList(
            [_TinyGQALayer(d_model, n_heads, n_kv_heads) for _ in range(2)]
        )
        self.final_norm = _RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def embed(self, tokens: torch.Tensor, start_pos: int) -> torch.Tensor:
        pos = torch.arange(start_pos, start_pos + tokens.shape[1], device=tokens.device)
        return self.token_emb(tokens) + self.pos_emb(pos).unsqueeze(0)


def _quantize_module_linears_(module: nn.Module, fmt: str) -> float:
    """In-place simulate weight quantization on all ``nn.Linear`` layers; returns rel L2."""
    if fmt == "fp32":
        return 0.0
    sig_sq = 0.0
    err_sq = 0.0
    with torch.no_grad():
        for m in module.modules():
            if isinstance(m, nn.Linear):
                w = m.weight.data
                w_hat, _, _ = _quantize_tensor_by_fmt(w, fmt)
                sig_sq += float(w.to(torch.float64).pow(2).sum().item())
                err_sq += float((w - w_hat).to(torch.float64).pow(2).sum().item())
                m.weight.data.copy_(w_hat)
    return math.sqrt(err_sq / max(sig_sq, 1e-30))


def evaluate_pd_kv_drift(
    prefill_act_fmt: str = "fp32",
    kv_wire_fmt: str = "nvfp4_static",
    decode_weight_fmt: str = "fp32",
    outlier_scale: float = 12.0,
    prefill_len: int = 32,
    decode_steps: int = 8,
    seed: int = 2026,
    cos_sim_threshold: float = 0.99,
    label: str | None = None,
) -> PDDriftResult:
    """Run a live CPU 2-layer P -> KV-wire -> D test with decode-time outliers.

    Injects a sparse outlier spike during decode (unseen in prefill) to expose
    ``NVFP4`` frozen prefill ``s_32`` clipping vs dynamic ``s_32`` and ``MXFP4``
    power-of-two ``E8M0`` block scaling. Flags any combo with min logit cosine
    similarity ``< cos_sim_threshold`` (default ``0.99``).
    """
    torch.set_num_threads(1)
    gen = torch.Generator().manual_seed(seed)

    ref_model = TinyTwoLayerCausalLM(vocab_size=64, d_model=64, n_heads=4, n_kv_heads=2)
    with torch.no_grad():
        for p in ref_model.parameters():
            if p.ndim >= 2:
                p.copy_(torch.randn(p.shape, generator=gen, dtype=torch.float32) * (0.5 / math.sqrt(p.shape[-1])))

    prefill_ids = torch.randint(0, 64, (1, prefill_len), generator=gen)
    decode_ids = torch.randint(0, 64, (1, decode_steps), generator=gen)

    # Sparse post-projection KV outlier channels during decode (unseen in prefill),
    # modeling massive-activation / attention-sink spikes that bypass input RMSNorm.
    outlier_step = decode_steps // 3
    kv_outlier_dims = torch.tensor([1, 7], dtype=torch.long)

    def _inject_kv_outlier(k: torch.Tensor, v: torch.Tensor, step: int) -> tuple[torch.Tensor, torch.Tensor]:
        if outlier_scale > 1.0 and step in (outlier_step, outlier_step + 2):
            k = k.clone()
            v = v.clone()
            k[:, :, :, kv_outlier_dims] = k[:, :, :, kv_outlier_dims] * outlier_scale
            v[:, :, :, kv_outlier_dims] = v[:, :, :, kv_outlier_dims] * outlier_scale
        return k, v

    # 1. Exact FP32 reference trajectory.
    ref_k: list[torch.Tensor] = []
    ref_v: list[torch.Tensor] = []
    ref_logits: list[torch.Tensor] = []
    with torch.no_grad():
        h_ref = ref_model.embed(prefill_ids, 0)
        for layer in ref_model.layers:
            h_ref, k_p, v_p = layer.forward_with_cache(h_ref, None, None, is_causal=True)
            ref_k.append(k_p)
            ref_v.append(v_p)

        for t in range(decode_steps):
            h_step = ref_model.embed(decode_ids[:, t : t + 1], prefill_len + t)
            for li, layer in enumerate(ref_model.layers):
                h_step, k_d, v_d = layer.forward_with_cache(
                    h_step, ref_k[li], ref_v[li], is_causal=False
                )
                k_d, v_d = _inject_kv_outlier(k_d, v_d, t)
                ref_k[li] = torch.cat([ref_k[li], k_d], dim=2)
                ref_v[li] = torch.cat([ref_v[li], v_d], dim=2)
            ref_logits.append(ref_model.lm_head(ref_model.final_norm(h_step)).squeeze(1))

    # 2. Asymmetric P -> KV-wire -> D trajectory.
    prefill_model = copy.deepcopy(ref_model)
    decode_model = copy.deepcopy(ref_model)
    _quantize_module_linears_(prefill_model, "fp32" if prefill_act_fmt == "fp32" else prefill_act_fmt)
    _quantize_module_linears_(decode_model, decode_weight_fmt)

    wire_k: list[torch.Tensor] = []
    wire_v: list[torch.Tensor] = []
    k_scales: list[torch.Tensor | None] = []
    v_scales: list[torch.Tensor | None] = []
    prefill_kv_err_sq = 0.0
    prefill_kv_sig_sq = 0.0
    decode_kv_err_sq = 0.0
    decode_kv_sig_sq = 0.0
    prefill_amax = 0.0
    decode_amax = 0.0
    clip_count = 0.0
    clip_total = 0.0

    with torch.no_grad():
        h_p = prefill_model.embed(prefill_ids, 0)
        for li, layer in enumerate(prefill_model.layers):
            if prefill_act_fmt != "fp32":
                h_p, _, _ = _quantize_tensor_by_fmt(h_p, prefill_act_fmt)
            h_p, k_p, v_p = layer.forward_with_cache(h_p, None, None, is_causal=True)
            prefill_amax = max(prefill_amax, float(k_p.abs().amax().item()), float(v_p.abs().amax().item()))
            kq, _, ks = _quantize_tensor_by_fmt(k_p, kv_wire_fmt)
            vq, _, vs = _quantize_tensor_by_fmt(v_p, kv_wire_fmt)
            prefill_kv_err_sq += float((k_p - kq).to(torch.float64).pow(2).sum().item())
            prefill_kv_err_sq += float((v_p - vq).to(torch.float64).pow(2).sum().item())
            prefill_kv_sig_sq += float(k_p.to(torch.float64).pow(2).sum().item())
            prefill_kv_sig_sq += float(v_p.to(torch.float64).pow(2).sum().item())
            wire_k.append(kq)
            wire_v.append(vq)
            k_scales.append(ks if kv_wire_fmt == "nvfp4_static" else None)
            v_scales.append(vs if kv_wire_fmt == "nvfp4_static" else None)

        cos_sims: list[float] = []
        rel_l2s: list[float] = []
        for t in range(decode_steps):
            h_step = decode_model.embed(decode_ids[:, t : t + 1], prefill_len + t)
            for li, layer in enumerate(decode_model.layers):
                h_step, k_d, v_d = layer.forward_with_cache(
                    h_step, wire_k[li], wire_v[li], is_causal=False
                )
                k_d, v_d = _inject_kv_outlier(k_d, v_d, t)
                decode_amax = max(decode_amax, float(k_d.abs().amax().item()), float(v_d.abs().amax().item()))
                kq, kc, _ = _quantize_tensor_by_fmt(k_d, kv_wire_fmt, fixed_nvfp4_scale=k_scales[li])
                vq, vc, _ = _quantize_tensor_by_fmt(v_d, kv_wire_fmt, fixed_nvfp4_scale=v_scales[li])
                clip_count += kc * k_d.numel() + vc * v_d.numel()
                clip_total += float(k_d.numel() + v_d.numel())
                decode_kv_err_sq += float((k_d - kq).to(torch.float64).pow(2).sum().item())
                decode_kv_err_sq += float((v_d - vq).to(torch.float64).pow(2).sum().item())
                decode_kv_sig_sq += float(k_d.to(torch.float64).pow(2).sum().item())
                decode_kv_sig_sq += float(v_d.to(torch.float64).pow(2).sum().item())
                wire_k[li] = torch.cat([wire_k[li], kq], dim=2)
                wire_v[li] = torch.cat([wire_v[li], vq], dim=2)

            logits_q = decode_model.lm_head(decode_model.final_norm(h_step)).squeeze(1)
            lr = ref_logits[t].to(torch.float64).reshape(-1)
            lq = logits_q.to(torch.float64).reshape(-1)
            cos = float(F.cosine_similarity(lr.unsqueeze(0), lq.unsqueeze(0)).item())
            rel = float((lr - lq).norm().item() / max(lr.norm().item(), 1e-30))
            cos_sims.append(cos)
            rel_l2s.append(rel)

    cos_min = min(cos_sims)
    cos_mean = sum(cos_sims) / len(cos_sims)
    l2_mean = sum(rel_l2s) / len(rel_l2s)
    kv_rel_p = math.sqrt(prefill_kv_err_sq / max(prefill_kv_sig_sq, 1e-30))
    kv_rel_d = math.sqrt(decode_kv_err_sq / max(decode_kv_sig_sq, 1e-30))
    drift_ratio = decode_amax / max(prefill_amax, 1e-30)
    clip_frac = clip_count / max(clip_total, 1.0)
    row_label = label or f"P={prefill_act_fmt} / KV={kv_wire_fmt} / D={decode_weight_fmt}"

    return PDDriftResult(
        label=row_label,
        prefill_act_fmt=prefill_act_fmt,
        kv_wire_fmt=kv_wire_fmt,
        decode_weight_fmt=decode_weight_fmt,
        outlier_scale=outlier_scale,
        scale_drift_ratio=drift_ratio,
        kv_clip_fraction=clip_frac,
        kv_rel_l2_prefill=kv_rel_p,
        kv_rel_l2_decode=kv_rel_d,
        logit_cos_sim_mean=cos_mean,
        logit_cos_sim_min=cos_min,
        logit_rel_l2_mean=l2_mean,
        flagged=(cos_min < cos_sim_threshold),
    )


# ---------------------------------------------------------------------------
# Component 3: Lossless Quantized-Draft Speculation & Break-Even Analysis
# ---------------------------------------------------------------------------

def draft_breakeven_cost_ratio(
    block_size: int,
    alpha: float,
    delta_alpha: float,
    c_d: float,
) -> dict[str, float | bool]:
    """Exact break-even condition for quantized drafting under lossless verify.

    Reuses ``dflash_spec.expected_accepted_length``. Break-even requires:
        ``tau(B, alpha - delta_alpha) / (1 + c_d') > tau(B, alpha) / (1 + c_d)``
    which rearranges to:
        ``c_d' / c_d < ((tau_q / tau) * (1 + c_d) - 1) / c_d``.
    """
    if c_d <= 0.0:
        raise ValueError(f"c_d must be > 0, got {c_d}")
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    if delta_alpha < 0.0 or delta_alpha > alpha:
        raise ValueError(f"delta_alpha must be in [0, alpha={alpha}], got {delta_alpha}")

    alpha_q = alpha - delta_alpha
    tau_fp = expected_accepted_length(block_size, alpha)
    tau_q = expected_accepted_length(block_size, alpha_q)
    c_d_prime_max = (tau_q / tau_fp) * (1.0 + c_d) - 1.0
    max_ratio = c_d_prime_max / c_d
    return {
        "tau_fp": tau_fp,
        "tau_q": tau_q,
        "c_d": c_d,
        "c_d_prime_max": c_d_prime_max,
        "breakeven_c_d_prime_over_c_d": max_ratio,
        "feasible": c_d_prime_max > 0.0,
    }


def evaluate_quantized_draft_cost(
    method: str = "dflash",
    target_hw: str = "gb200_nvl72_gpu",
    target_prec: str = "fp8",
    draft_prec: str = "nvfp4",
    batch_size: int = 4,
    seq_len: int = 2048,
    workload: WorkloadKey = "general",
    delta_alpha: float = 0.02,
    vocab_size: int = DEFAULT_VOCAB_SIZE,
    model: str = "llama3_70b",
) -> QuantDraftCostResult:
    """Analytical quantized-drafter speedup & break-even reusing ``spec_compare``."""
    t_spec = _resolve_phase_prec(target_prec)
    d_spec = _resolve_phase_prec(draft_prec)
    m = _resolve_model(model)
    hw = _resolve_hw(target_hw)

    base_res = simulate_spec_method(
        method=method,
        model=m,
        hw=hw,
        precision=t_spec.hw_sim_precision,
        batch_size=batch_size,
        seq_len=seq_len,
        workload=workload,
        disagg_pd=True,
        vocab_size=vocab_size,
    )
    cfg = get_method_config(method, workload)
    verify_ms = base_res.verify_ms
    draft_ms_fp = base_res.draft_ms

    # Compute quantized drafter latency using hw_sim effective BW/TFLOPS for target HW
    # and quantized drafter weight/KV bytes (keeping kernel launch overhead fixed to
    # capture launch-bound floor noted in Idea 7 Failure Mode #4).
    rf_t = estimate_roofline(m, hw, precision=t_spec.hw_sim_precision, batch_size=batch_size, seq_len=seq_len, disagg_pd=True)
    rf_d_comp = estimate_roofline(m, hw, precision=d_spec.hw_sim_precision, batch_size=batch_size, seq_len=seq_len, disagg_pd=True)

    draft_params_b = estimate_draft_params_b(m, cfg, vocab_size=vocab_size)
    draft_w_bytes_q = draft_params_b * d_spec.weight_bytes_per_param * 1e9
    draft_kv_per_tok_q = 2.0 * cfg.draft_layers * m.n_kv_heads * m.head_dim * d_spec.kv_bytes_per_elem
    draft_kv_base_q = batch_size * seq_len * draft_kv_per_tok_q

    draft_ms_q = cfg.host_draft_base_ms + cfg.host_draft_per_seq_ms * batch_size
    for step in range(cfg.serial_draft_passes):
        toks = batch_size * cfg.draft_beam_tokens
        lin_flops = 2.0 * (draft_params_b * 1e9) * toks
        if cfg.draft_layers > 0:
            ctx_len = seq_len + (step + 1) * cfg.draft_beam_tokens
            attn_flops = 2.0 * cfg.draft_layers * toks * ctx_len * m.d_model
            kv_bytes = draft_kv_base_q + toks * draft_kv_per_tok_q
        else:
            attn_flops = 0.0
            kv_bytes = 0.0
        pass_s = max(
            (lin_flops + attn_flops) / (rf_d_comp.effective_tflops * 1e12),
            (draft_w_bytes_q + kv_bytes) / (rf_t.effective_bw_gbs * 1e9),
        )
        draft_ms_q += pass_s * 1000.0 + cfg.kernel_launch_ms

    # Use the exact same spec_compare.compute_expected_tau model for break-even so
    # breaks_even == (draft_cost_ratio_q_over_fp < breakeven_c_d_prime_over_c_d).
    alpha_q = max(0.0, cfg.alpha_base - delta_alpha)
    tau_fp = compute_expected_tau(cfg)
    tau_q = compute_expected_tau(replace(cfg, alpha_base=alpha_q))

    c_d = draft_ms_fp / max(verify_ms, 1e-12)
    c_d_prime = draft_ms_q / max(verify_ms, 1e-12)
    ratio_q = c_d_prime / max(c_d, 1e-12)

    c_d_prime_max = (tau_q / tau_fp) * (1.0 + c_d) - 1.0
    breakeven_ratio = c_d_prime_max / max(c_d, 1e-12)

    # Bisection for max tolerable delta_alpha under cfg's alpha_decay.
    if c_d_prime >= c_d:
        max_da = 0.0
    else:
        target_rate = tau_fp / (1.0 + c_d)
        lo, hi = 0.0, cfg.alpha_base
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            rate = compute_expected_tau(replace(cfg, alpha_base=cfg.alpha_base - mid)) / (1.0 + c_d_prime)
            if rate > target_rate:
                lo = mid
            else:
                hi = mid
        max_da = lo

    speedup_fp = base_res.ar_baseline_ms / ((draft_ms_fp + verify_ms) / tau_fp)
    speedup_q = base_res.ar_baseline_ms / ((draft_ms_q + verify_ms) / tau_q)

    return QuantDraftCostResult(
        method=method,
        target_hw=target_hw,
        target_prec=target_prec,
        draft_prec=draft_prec,
        batch_size=batch_size,
        seq_len=seq_len,
        alpha_fp=cfg.alpha_base,
        delta_alpha=delta_alpha,
        alpha_q=alpha_q,
        tau_fp=tau_fp,
        tau_q=tau_q,
        draft_params_b=draft_params_b,
        draft_ms_fp=draft_ms_fp,
        draft_ms_q=draft_ms_q,
        verify_ms=verify_ms,
        c_d=c_d,
        c_d_prime=c_d_prime,
        draft_cost_ratio_q_over_fp=ratio_q,
        breakeven_c_d_prime_over_c_d=breakeven_ratio,
        max_delta_alpha_for_speedup=max_da,
        speedup_fp=speedup_fp,
        speedup_q=speedup_q,
        breaks_even=(speedup_q > speedup_fp),
    )


def evaluate_quantized_drafter_verify(
    formats: Sequence[str] = ("fp32", "fp8_e4m3", "nvfp4", "mxfp4", "mixfp4", "w4_rtn", "w4_hqq"),
    n_trials: int = 16000,
    vocab_size: int = 4,
    block_size: int = 3,
    d_model: int = 32,
    c_d: float = 0.08,
    tv_threshold: float = 0.01,
    seed: int = 2026,
) -> list[QuantizedDraftVerifyResult]:
    """Run live CPU ``DFlashBlockDrafter`` quantization + exact lossless verification.

    Builds an FP32 target distribution closely aligned with the FP32 drafter,
    quantizes all 2D linear weights in a copy of ``DFlashBlockDrafter`` per format,
    and executes ``n_trials`` calls to ``dflash_spec.exact_speculative_verify``
    confirming slot-0 marginal TV distance ``<= tv_threshold`` (default ``0.01``).
    """
    torch.set_num_threads(1)
    gen = torch.Generator().manual_seed(seed)

    base_drafter = DFlashBlockDrafter(
        vocab_size=vocab_size,
        d_model=d_model,
        block_size=block_size,
        num_layers=2,
        num_heads=4,
        target_dim=d_model,
    )
    with torch.no_grad():
        for p in base_drafter.parameters():
            if p.ndim >= 2:
                p.copy_(torch.randn(p.shape, generator=gen, dtype=torch.float32) * 0.35)

    draft_in = torch.randint(0, vocab_size, (1, block_size), generator=gen)
    target_hidden = torch.randn(1, 6, d_model, generator=gen, dtype=torch.float32)

    with torch.no_grad():
        fp32_logits = base_drafter(draft_in, target_hidden).squeeze(0).to(torch.float64)
        # Target logits = sharpened FP32 drafter + small perturbation (realistic mismatch).
        perturb = torch.randn((block_size, vocab_size), generator=gen, dtype=torch.float64) * 0.35
        target_logits_b = fp32_logits * 1.4 + perturb
        bonus_logits = torch.randn((1, vocab_size), generator=gen, dtype=torch.float64) * 0.8
        p_target = F.softmax(torch.cat([target_logits_b, bonus_logits], dim=0), dim=-1)
        q_fp32 = F.softmax(fp32_logits, dim=-1)

    alpha_fp32 = float(
        sum(float(torch.minimum(p_target[k], q_fp32[k]).sum().item()) for k in range(block_size))
        / block_size
    )

    bpp_map = {
        "fp32": 32.0,
        "fp8_e4m3": 8.0,
        "nvfp4": 4.50,
        "mxfp4": 4.25,
        "mixfp4": 4.5625,
        "w4_rtn": 4.0 + 32.0 / 16.0,
        "w4_hqq": 4.0 + 32.0 / 16.0,
    }

    results: list[QuantizedDraftVerifyResult] = []
    for fmt_idx, fmt in enumerate(formats):
        drafter_q = copy.deepcopy(base_drafter)
        w_rel_l2 = _quantize_module_linears_(drafter_q, fmt)
        with torch.no_grad():
            q_logits = drafter_q(draft_in, target_hidden).squeeze(0).to(torch.float64)
            q_draft = F.softmax(q_logits, dim=-1)

        kl_val = float(
            (q_fp32 * (torch.log(q_fp32.clamp_min(1e-12)) - torch.log(q_draft.clamp_min(1e-12))))
            .sum(dim=-1)
            .mean()
            .item()
        )
        slot_alphas = [
            float(torch.minimum(p_target[k], q_draft[k]).sum().item()) for k in range(block_size)
        ]
        alpha_q = sum(slot_alphas) / block_size
        delta_alpha = max(0.0, alpha_fp32 - alpha_q)

        tau_theo = 1.0
        surv = 1.0
        for a_k in slot_alphas:
            surv *= a_k
            tau_theo += surv

        # Deterministic independent Monte Carlo stream per format (no PYTHONHASHSEED drift).
        mc_gen = torch.Generator().manual_seed(seed + fmt_idx * 1009)
        # Pre-draw draft proposals in one batched call to reduce Python overhead while
        # still calling dflash_spec.exact_speculative_verify for every trial.
        all_drafts = torch.multinomial(q_draft, num_samples=n_trials, replacement=True, generator=mc_gen).T
        counts = torch.zeros(vocab_size, dtype=torch.float64)
        emitted_total = 0.0
        for i in range(n_trials):
            res = exact_speculative_verify(p_target, q_draft, all_drafts[i], generator=mc_gen)
            counts[int(res.tokens[0].item())] += 1.0
            emitted_total += float(res.tokens.numel())

        tv = 0.5 * float((counts / n_trials - p_target[0]).abs().sum().item())
        tau_emp = emitted_total / n_trials
        be = draft_breakeven_cost_ratio(
            block_size=block_size,
            alpha=alpha_fp32,
            delta_alpha=delta_alpha,
            c_d=c_d,
        )
        results.append(
            QuantizedDraftVerifyResult(
                draft_fmt=fmt,
                bits_per_param=bpp_map.get(fmt, 4.5),
                weight_rel_l2=w_rel_l2,
                draft_kl_from_fp32=kl_val,
                alpha_fp32=alpha_fp32,
                alpha_q=alpha_q,
                delta_alpha=delta_alpha,
                tau_theoretical=tau_theo,
                tau_empirical=tau_emp,
                slot0_tv_distance=tv,
                n_trials=n_trials,
                lossless_pass=(tv <= tv_threshold),
                breakeven_c_d_prime_over_c_d=float(be["breakeven_c_d_prime_over_c_d"]),
            )
        )
    return results


# ---------------------------------------------------------------------------
# Benchmark Report Generator (strictly `### ` headings, not `## `)
# ---------------------------------------------------------------------------

def run_benchmark(mc_trials: int = 16000) -> str:
    """Return markdown report covering heterogeneous P/D sweeps, drift, and drafting.

    Uses ``### `` headings (never ``## ``). Labels all throughput, latency,
    cost, and Pareto numbers explicitly as analytical simulation, not hardware
    measurement.
    """
    torch.set_num_threads(1)
    t0 = time.perf_counter()

    lines: list[str] = [
        "> **Disclaimer:** All throughput, latency (`TTFT`/`TPOT`), `$/1M`-token cost, "
        "pool-share, break-even, and Pareto frontier numbers below are **analytical "
        "simulation, not hardware measurement**, built from `hw_sim.py` (`COMPUTE_EFFICIENCY=0.60`, "
        "`MEMORY_EFFICIENCY=0.80`) and `cost_model.py` pricing snapshots (`2026-12-24`: "
        f"`gb200_nvl72_gpu=${DEFAULT_GB200_USD_HR:.2f}/hr`, `mi355x=${DEFAULT_MI355X_USD_HR:.2f}/hr`, "
        f"`h200=${DEFAULT_H200_USD_HR:.2f}/hr`, `utilization={DEFAULT_UTILIZATION:.2f}`). "
        "Scale-inclusive KV bytes (`NVFP4=4.50 bpe`, `MXFP4=4.25 bpe`, `MixFP4=4.5625 bpe`) "
        "are used unless noted. Only the final two tables execute live single-threaded CPU PyTorch code.",
        "",
    ]

    # Table 1: Baseline + Asymmetric P/D Pairing & Pareto Frontier (L3-70B, B=16, L=8192, r=3:1)
    l3_cfgs = build_default_pd_candidates(
        model="llama3_70b", batch_size=16, seq_len=8192, input_output_ratio=3.0, requant_mode="fused"
    )
    l3_results = [evaluate_hetero_pd(c) for c in l3_cfgs]
    l3_frontier_tpot = compute_pareto_frontier(l3_results, latency_metric="tpot_ms", require_fit=True)
    l3_frontier_e2e = compute_pareto_frontier(l3_results, latency_metric="e2e_ms", require_fit=True)
    frontier_keys = {r.label for r in l3_frontier_e2e}

    lines.append(
        "### 1. Heterogeneous P/D Pairing & Pareto Frontier — `llama3_70b` (`B=16`, `seq=8192`, `in:out=3:1`, fused KV; analytical simulation)"
    )
    lines.append("")
    lines.append(
        "| Configuration | Fit | TTFT (ms) | KV Xfer (ms) | TPOT (ms) | E2E-256 (ms) | KV Wire (GB) | In $/1M | Out $/1M | Blend $/1M | P-Share | Pareto (E2E) |"
    )
    lines.append("| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |")
    for r in sorted(l3_results, key=lambda x: x.blended_usd_per_1m):
        fit_txt = "Yes" if r.fits_both_hbm else "No*"
        p_txt = "YES" if r.label in frontier_keys else "-"
        lines.append(
            f"| `{r.label}` | {fit_txt} | {r.ttft_ms:,.1f} | {r.kv_wire_ms:.1f} | "
            f"{r.tpot_ms:.2f} | {r.e2e_ms:,.1f} | {r.kv_wire_gb:.2f} | "
            f"${r.input_usd_per_1m:.4f} | ${r.output_usd_per_1m:.3f} | "
            f"${r.blended_usd_per_1m:.4f} | {r.prefill_cost_share * 100:.1f}% | {p_txt} |"
        )
    lines.append("")
    lines.append(
        f"> **Pareto (`tpot_ms`, in-HBM, snapshot rates):** {len(l3_frontier_tpot)} points — "
        + " -> ".join(f"`{r.label}` ({r.tpot_ms:.2f}ms, ${r.blended_usd_per_1m:.4f})" for r in l3_frontier_tpot)
    )
    gb200_2x_hr = DEFAULT_H200_USD_HR * 2.0
    nv_rate = {"gb200_nvl72_gpu": gb200_2x_hr, "h200": DEFAULT_H200_USD_HR}
    nv_cfgs = [
        replace(
            c,
            prefill_usd_per_hr=nv_rate[c.prefill_hw],
            decode_usd_per_hr=nv_rate[c.decode_hw],
        )
        for c in build_default_pd_candidates(
            model="llama3_70b",
            batch_size=16,
            seq_len=8192,
            input_output_ratio=3.0,
        )
        if c.prefill_hw in nv_rate and c.decode_hw in nv_rate
    ]
    nv_frontier = compute_pareto_frontier(
        [evaluate_hetero_pd(c) for c in nv_cfgs], latency_metric="tpot_ms", require_fit=True
    )
    lines.append(
        f"> **Pareto (`tpot_ms`, NVIDIA-only, `c_GB200/c_H200=2.0x` = ${gb200_2x_hr:.2f}/${DEFAULT_H200_USD_HR:.2f}):** "
        f"{len(nv_frontier)} points — "
        + " -> ".join(f"`{r.label}` ({r.tpot_ms:.2f}ms, ${r.blended_usd_per_1m:.4f})" for r in nv_frontier)
    )
    lines.append("")

    # Table 2: DSv4.1-763B (MoE, MLA=8x, TP=4 so in-HBM across B=16, L=8192) & Requant Overhead Ablation
    ds_cfgs = build_default_pd_candidates(
        model="deepseek_v4_1_flash_763b_a16b",
        batch_size=16,
        seq_len=8192,
        prefill_tp=4,
        decode_tp=4,
        input_output_ratio=32.0,
        requant_mode="fused",
    )
    ds_selected = [evaluate_hetero_pd(c) for c in ds_cfgs]
    ds_frontier = compute_pareto_frontier(ds_selected, latency_metric="e2e_ms", require_fit=True)
    ds_fkeys = {r.label for r in ds_frontier}

    lines.append(
        "### 2. Sparse MoE Pairing — `deepseek_v4_1_flash_763b_a16b` (`TP=4` P & D, `MLA=8x`, `B=16`, `seq=8192`, `in:out=32:1`; analytical simulation)"
    )
    lines.append("")
    lines.append(
        "| Configuration | Fit | TTFT (ms) | TPOT (ms) | E2E-256 (ms) | In $/1M | Out $/1M | Blend $/1M | P-Share | Pareto |"
    )
    lines.append("| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |")
    for r in sorted(ds_selected, key=lambda x: x.blended_usd_per_1m)[:10]:
        fit_txt = "Yes" if r.fits_both_hbm else "No*"
        p_txt = "YES" if r.label in ds_fkeys else "-"
        lines.append(
            f"| `{r.label}` | {fit_txt} | {r.ttft_ms:,.1f} | {r.tpot_ms:.2f} | "
            f"{r.e2e_ms:,.1f} | ${r.input_usd_per_1m:.4f} | ${r.output_usd_per_1m:.3f} | "
            f"${r.blended_usd_per_1m:.4f} | {r.prefill_cost_share * 100:.1f}% | {p_txt} |"
        )
    lines.append("")

    # Table 3: Cost-ratio sweep c_GB200 / c_H200 in [1.0, 2.5] (balanced 3:1 and prompt-heavy 32:1)
    lines.append(
        "### 3. Price-Ratio Sweep `c_GB200 / c_H200` (`llama3_70b`, `B=16`, `seq=8192`, `h200=$4.39/hr`; analytical simulation)"
    )
    lines.append("")
    lines.append(
        "| `in:out` | `c_GB/c_H` | GB200 $/hr | GB200 FP8 | H200 FP8 | GB200 FP4 | H200 FP4 | Het FP4/FP4 | Het FP4/W3 | Het FP4 vs GB-FP8 | Het FP4 vs Best-FP4-Sym |"
    )
    lines.append("| :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for io_ratio in (3.0, 32.0):
        sweep = sweep_cost_ratio(
            ratios=(1.0, 1.25, 1.5, 1.75, 2.0, 2.5),
            h200_usd_per_hr=DEFAULT_H200_USD_HR,
            model="llama3_70b",
            batch_size=16,
            seq_len=8192,
            input_output_ratio=io_ratio,
        )
        for row in sweep:
            res = row["results"]
            lines.append(
                f"| `{int(io_ratio)}:1` | {row['ratio']:.2f}x | ${row['gb200_usd_per_hr']:.2f} | "
                f"${res['gb200_fp8_sym'].blended_usd_per_1m:.4f} | "
                f"${res['h200_fp8_sym'].blended_usd_per_1m:.4f} | "
                f"${res['gb200_fp4_sym'].blended_usd_per_1m:.4f} | "
                f"${res['h200_fp4_sym'].blended_usd_per_1m:.4f} | "
                f"${res['het_fp4_fp4_fp4'].blended_usd_per_1m:.4f} | "
                f"${res['het_fp4_fp8_w3'].blended_usd_per_1m:.4f} | "
                f"{row['het_fp4_savings_vs_gb200_fp8_pct']:+.1f}% | "
                f"{row['het_fp4_savings_vs_best_fp4_sym_pct']:+.1f}% |"
            )
    lines.append("")

    # Table 4: KV Requantization Overhead (Fused vs Unfused round-trips, NVLink vs 50 GB/s RDMA)
    lines.append(
        "### 4. KV Requantization & Wire-Bandwidth Sweep (`llama3_70b`, `B=16`, `seq=8192`, `in:out=32:1`; analytical simulation)"
    )
    lines.append("")
    lines.append(
        "| Pairing | Requant Mode | Passes | Wire BW (GB/s) | Req-P (ms) | Wire (ms) | Req-D (ms) | TTFT (ms) | Blend $/1M |"
    )
    lines.append("| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for kw, dp in (("fp8", "nvfp4"), ("nvfp4", "fp8"), ("fp8", "w3_g128")):
        d_kv = "nvfp4" if (kw == "fp8" and dp == "nvfp4") else "fp8"
        for mode, passes, bw in (
            ("fused", 0, None),
            ("unfused", 1, None),
            ("unfused", 2, None),
            ("unfused", 1, 50.0),
        ):
            r = evaluate_hetero_pd(
                HeteroPDConfig(
                    model="llama3_70b",
                    prefill_hw="gb200_nvl72_gpu",
                    prefill_prec="nvfp4",
                    kv_wire_prec=kw,
                    decode_hw="h200",
                    decode_prec=dp,
                    decode_kv_prec=d_kv,
                    batch_size=16,
                    seq_len=8192,
                    input_output_ratio=32.0,
                    requant_mode=mode,  # type: ignore[arg-type]
                    requant_extra_passes=passes,
                    wire_bw_gbs=bw,
                )
            )
            lines.append(
                f"| `nvfp4-P -> {kw}-KV -> {dp}-D/{d_kv}-KV` | `{mode}` | {passes} | "
                f"{r.wire_bw_gbs:.0f} | {r.requant_p_ms:.2f} | {r.kv_wire_ms:.1f} | "
                f"{r.requant_d_ms:.2f} | {r.ttft_ms:,.1f} | ${r.blended_usd_per_1m:.4f} |"
            )
    lines.append("")

    # Table 5: Analytical Quantized-Draft Speculative Speedup & Break-Even
    lines.append(
        "### 5. Quantized-Draft Speculation Break-Even (`llama3_70b`, `seq=2048`, `general`; analytical simulation)"
    )
    lines.append("")
    lines.append(
        "| Method | Target HW/Prec | Draft Prec | B | `d_ms` FP->Q | `c_d` | `c_d'/c_d` | `da` | BE `c_d'/c_d` | Max `da` | Spd FP->Q | BE? |"
    )
    lines.append("| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |")
    for method, hw_key, t_prec, d_prec, bsz, da in (
        ("dflash", "gb200_nvl72_gpu", "fp8", "nvfp4", 1, 0.01),
        ("dflash", "gb200_nvl72_gpu", "fp8", "nvfp4", 1, 0.03),
        ("dflash", "gb200_nvl72_gpu", "fp8", "mxfp4", 4, 0.01),
        ("dflash", "gb200_nvl72_gpu", "fp8", "nvfp4", 16, 0.01),
        ("dflash", "h200", "bf16", "nvfp4", 1, 0.02),
        ("eagle3", "gb200_nvl72_gpu", "fp8", "nvfp4", 1, 0.01),
        ("eagle3", "gb200_nvl72_gpu", "fp8", "nvfp4", 4, 0.01),
    ):
        qd = evaluate_quantized_draft_cost(
            method=method,
            target_hw=hw_key,
            target_prec=t_prec,
            draft_prec=d_prec,
            batch_size=bsz,
            seq_len=2048,
            workload="general",
            delta_alpha=da,
        )
        hw_s = "gb200" if hw_key == "gb200_nvl72_gpu" else hw_key
        lines.append(
            f"| `{method}` | `{hw_s}/{t_prec}` | `{d_prec}` | {bsz} | "
            f"{qd.draft_ms_fp:.2f}->{qd.draft_ms_q:.2f} | {qd.c_d:.3f} | "
            f"{qd.draft_cost_ratio_q_over_fp:.3f} | {da:.2f} | "
            f"{qd.breakeven_c_d_prime_over_c_d:.3f} | {qd.max_delta_alpha_for_speedup:.4f} | "
            f"{qd.speedup_fp:.2f}->{qd.speedup_q:.2f}x | {'YES' if qd.breaks_even else 'NO'} |"
        )
    lines.append("")

    # Table 6: Real CPU PyTorch 2-Layer P -> KV-wire -> D Quantization Scale-Drift Test
    drift_configs = (
        ("fp32", "fp32", "fp32", 12.0, "FP32 ref (outlier 12x)"),
        ("fp8_e4m3", "fp8_e4m3", "fp8_e4m3", 12.0, "FP8 P/KV/D (outlier 12x)"),
        ("nvfp4", "nvfp4_static", "fp32", 12.0, "NVFP4 static s_32 KV (12x)"),
        ("nvfp4", "nvfp4_dynamic", "fp32", 12.0, "NVFP4 dynamic s_32 KV (12x)"),
        ("mxfp4", "mxfp4", "fp32", 12.0, "MXFP4 E8M0 KV (12x)"),
        ("mixfp4", "mixfp4", "fp32", 12.0, "MixFP4 KV (12x)"),
        ("nvfp4", "nvfp4_dynamic", "w4_rtn", 12.0, "NVFP4-P/dyn-KV/W4-RTN-D"),
        ("nvfp4", "nvfp4_dynamic", "w4_hqq", 12.0, "NVFP4-P/dyn-KV/W4-HQQ-D"),
        ("nvfp4", "nvfp4_dynamic", "w3_rtn", 12.0, "NVFP4-P/dyn-KV/W3-RTN-D"),
    )
    drift_rows = [
        evaluate_pd_kv_drift(pa, kw, dw, outlier_scale=os_, label=lbl)
        for pa, kw, dw, os_, lbl in drift_configs
    ]
    lines.append(
        "### 6. CPU 2-Layer P -> KV-Wire -> D Scale-Drift Check (executed locally, post-projection KV `outlier_scale=12x`, flag if min cos < 0.99)"
    )
    lines.append("")
    lines.append(
        "| Case | Drift `D/P amax` | KV Clip % | KV L2 (P) | KV L2 (D) | Logit Cos (mean) | Logit Cos (min) | Logit Rel L2 | Flag `<0.99` |"
    )
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |")
    for dr in drift_rows:
        lines.append(
            f"| `{dr.label}` | {dr.scale_drift_ratio:.2f}x | {dr.kv_clip_fraction * 100:.2f}% | "
            f"{dr.kv_rel_l2_prefill:.4f} | {dr.kv_rel_l2_decode:.4f} | "
            f"{dr.logit_cos_sim_mean:.4f} | {dr.logit_cos_sim_min:.4f} | "
            f"{dr.logit_rel_l2_mean:.4f} | {'FLAG' if dr.flagged else 'OK'} |"
        )
    lines.append("")

    # Table 7: Real CPU PyTorch Quantized DFlashBlockDrafter Lossless Verification
    dv_rows = evaluate_quantized_drafter_verify(
        formats=("fp32", "fp8_e4m3", "nvfp4", "mxfp4", "mixfp4", "w4_rtn", "w4_hqq"),
        n_trials=mc_trials,
    )
    lines.append(
        f"### 7. CPU Quantized `DFlashBlockDrafter` Lossless Verify (executed locally, `n_trials={mc_trials}`, `exact_speculative_verify`, TV <= 0.01)"
    )
    lines.append("")
    lines.append(
        "| Draft Format | bpp | W Rel L2 | KL vs FP32 | `alpha_q` | `delta_alpha` | `tau` (theo/emp) | Slot-0 TV | BE `c_d'/c_d` (`c_d=0.08`) | Pass |"
    )
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |")
    for dv in dv_rows:
        lines.append(
            f"| `{dv.draft_fmt}` | {dv.bits_per_param:.2f} | {dv.weight_rel_l2:.4f} | "
            f"{dv.draft_kl_from_fp32:.5f} | {dv.alpha_q:.4f} | {dv.delta_alpha:.4f} | "
            f"{dv.tau_theoretical:.3f} / {dv.tau_empirical:.3f} | {dv.slot0_tv_distance:.4f} | "
            f"{dv.breakeven_c_d_prime_over_c_d:.3f} | {'PASS' if dv.lossless_pass else 'FAIL'} |"
        )
    lines.append("")
    lines.append(f"_Total benchmark elapsed (CPU, 1 thread): {time.perf_counter() - t0:.2f}s_")
    return "\n".join(lines)


if __name__ == "__main__":
    print(run_benchmark())
