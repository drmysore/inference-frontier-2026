"""Wave-2 analytical extension of ``cost_model``: TP scaling, INT8 tier, and TCO.

DISCLAIMER:
    Every number produced by this module is an **analytical simulation, not
    hardware measurement**. Hardware specs, roofline math, pricing snapshots,
    TDP figures, and cited INT8 TOPS values are reused directly from
    ``hw_sim.py`` and ``cost_model.py`` without modifying those files.
    All CapEx, colocation, operations, maintenance, PUE, electricity, financing,
    and collective-latency parameters are explicitly marked **illustrative
    assumptions** (not vendor quotes or measured cluster telemetry).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Literal, Sequence

from inference_frontier.cost_model import (
    COST_HARDWARE_PRESETS,
    DEFAULT_INPUT_OUTPUT_RATIO,
    DEFAULT_SEQ_LEN,
    DEFAULT_UTILIZATION,
    HARDWARE_COST_META,
    HardwareCostMeta,
    _fmt_j,
    _fmt_usd,
    _resolve_hw_and_meta,
    _resolve_model,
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

SIMULATION_TAG = "analytical_cost_model_tco"
TCO_SIMULATION_TAG = "analytical_tco_simulation"

SUPPORTED_TP_SIZES: tuple[int, ...] = (1, 2, 4, 8)
ExtendedPrecision = Literal["bf16", "fp8", "fp4", "int8"]
InterconnectKey = Literal[
    "native",
    "nvlink4",
    "nvlink5",
    "pcie_gen4",
    "pcie_gen5",
    "ib_ndr_400g",
    "ib_xdr_800g",
]
Int8ComputeSource = Literal[
    "not_applicable",
    "cited_int8_tops",
    "fp8_proxy",
    "bf16_fallback_npu_excluded",
    "bf16_fallback",
]
PricingMode = Literal["cloud", "self_hosted_clock", "self_hosted_utilized"]

# Reused precision storage mapping (no duplicated constants; INT8 uses 1 B/param & 1 B/KV elem).
EXTENDED_WEIGHT_BYTES_PER_PARAM: dict[str, float] = {
    **WEIGHT_BYTES_PER_PARAM,
    "int8": WEIGHT_BYTES_PER_PARAM["fp8"],
}
EXTENDED_KV_BYTES_PER_ELEM: dict[str, float] = {
    **KV_BYTES_PER_ELEM,
    "int8": KV_BYTES_PER_ELEM["fp8"],
}

# cost_model.py notes m4_max_128gb's 38 TOPS INT8 is the 16-core Neural Engine rating;
# LLM inference runs primarily on the GPU (~54 TFLOPS BF16/FP16 in hw_sim), so do not
# route W8A8 GPU compute onto the slower NPU figure.
EXCLUDED_NPU_INT8_KEYS: frozenset[str] = frozenset({"m4_max_128gb"})

# Illustrative non-ideal TP overhead per doubling of TP size (eta_tp = 1 / (1 + alpha * log2(TP))).
# Captures smaller GEMM wave quantization, kernel launch overhead, and replicated norms/routers.
DEFAULT_TP_ALPHA = 0.04
# Standard BF16/FP16 residual-stream activation size in bytes for TP AllReduce payloads.
DEFAULT_ALLREDUCE_BYTES_PER_ELEM = 2.0
# Illustrative high-speed vs host/fabric collective parameters (alpha-beta ring model).
DEFAULT_FAST_ALPHA_US = 0.5
DEFAULT_FABRIC_ALPHA_US = 3.0
DEFAULT_FAST_COLLECTIVE_EFF = 0.85
DEFAULT_FABRIC_COLLECTIVE_EFF = 0.80
FAST_INTERCONNECT_THRESHOLD_GBS = 100.0

HOURS_PER_YEAR = 8760.0
MONTHS_PER_YEAR = 12.0
HOURS_PER_MONTH = HOURS_PER_YEAR / MONTHS_PER_YEAR


@dataclass(frozen=True)
class InterconnectProfile:
    """Analytical unidirectional ring-AllReduce interconnect profile."""

    key: str
    label: str
    uni_bw_gbs: float | None  # None -> reuse hw.interconnect_gbs from hw_sim / cost_model
    alpha_us: float  # Illustrative per-step ring collective latency (microseconds)
    collective_eff: float  # Illustrative fraction of unidirectional BW sustained in AllReduce
    bw_source: str


# Interconnect bandwidths for native/nvlink4/nvlink5/pcie_gen4 are read directly from
# hw_sim.HARDWARE_PRESETS (no duplicated constants); other rates and alpha/eff are illustrative.
INTERCONNECT_PROFILES: dict[str, InterconnectProfile] = {
    "native": InterconnectProfile(
        key="native",
        label="Hardware native (hw_sim)",
        uni_bw_gbs=None,
        alpha_us=DEFAULT_FAST_ALPHA_US,  # Adjusted to DEFAULT_FABRIC_ALPHA_US if bw < 100 GB/s
        collective_eff=DEFAULT_FAST_COLLECTIVE_EFF,
        bw_source="reused from hw_sim/cost_model HardwareSpec.interconnect_gbs",
    ),
    "nvlink4": InterconnectProfile(
        key="nvlink4",
        label="NVLink 4 (450 GB/s uni)",
        uni_bw_gbs=HARDWARE_PRESETS["h200"].interconnect_gbs,
        alpha_us=DEFAULT_FAST_ALPHA_US,
        collective_eff=DEFAULT_FAST_COLLECTIVE_EFF,
        bw_source="reused from hw_sim.HARDWARE_PRESETS['h200'].interconnect_gbs; alpha/eff illustrative",
    ),
    "nvlink5": InterconnectProfile(
        key="nvlink5",
        label="NVLink 5 (900 GB/s uni)",
        uni_bw_gbs=HARDWARE_PRESETS["gb200_nvl72_gpu"].interconnect_gbs,
        alpha_us=DEFAULT_FAST_ALPHA_US,
        collective_eff=DEFAULT_FAST_COLLECTIVE_EFF,
        bw_source="reused from hw_sim.HARDWARE_PRESETS['gb200_nvl72_gpu'].interconnect_gbs; alpha/eff illustrative",
    ),
    "pcie_gen4": InterconnectProfile(
        key="pcie_gen4",
        label="PCIe Gen4 x16 (32 GB/s uni)",
        uni_bw_gbs=HARDWARE_PRESETS["consumer_rtx_12gb_nvme"].interconnect_gbs,
        alpha_us=DEFAULT_FABRIC_ALPHA_US,
        collective_eff=DEFAULT_FABRIC_COLLECTIVE_EFF,
        bw_source="reused from hw_sim.HARDWARE_PRESETS['consumer_rtx_12gb_nvme'].interconnect_gbs; alpha/eff illustrative",
    ),
    "pcie_gen5": InterconnectProfile(
        key="pcie_gen5",
        label="PCIe Gen5 x16 (64 GB/s uni)",
        uni_bw_gbs=HARDWARE_PRESETS["consumer_rtx_12gb_nvme"].interconnect_gbs * 2.0,
        alpha_us=2.5,
        collective_eff=DEFAULT_FABRIC_COLLECTIVE_EFF,
        bw_source="illustrative 2x PCIe Gen4 rate; alpha/eff illustrative",
    ),
    "ib_ndr_400g": InterconnectProfile(
        key="ib_ndr_400g",
        label="InfiniBand NDR 400G (50 GB/s uni)",
        uni_bw_gbs=50.0,
        alpha_us=3.5,
        collective_eff=DEFAULT_FABRIC_COLLECTIVE_EFF,
        bw_source="illustrative 400 Gb/s wire-rate proxy (50 GB/s uni); alpha/eff illustrative",
    ),
    "ib_xdr_800g": InterconnectProfile(
        key="ib_xdr_800g",
        label="InfiniBand XDR 800G (100 GB/s uni)",
        uni_bw_gbs=100.0,
        alpha_us=3.0,
        collective_eff=DEFAULT_FABRIC_COLLECTIVE_EFF,
        bw_source="illustrative 800 Gb/s wire-rate proxy (100 GB/s uni); alpha/eff illustrative",
    ),
}


@dataclass(frozen=True)
class SelfHostedCapexProfile:
    """Illustrative per-GPU CapEx & hosting/ops defaults (NOT vendor quotes)."""

    key: str
    self_hosted_available: bool
    capex_per_gpu_usd: float | None  # All-in allocated GPU + host/chassis/NIC/fabric share
    server_power_overhead_factor: float  # Host CPU/DRAM/NIC/PSU multiplier on chip TDP
    colocation_usd_per_gpu_mo: float  # Rack/space/security base fee (excl. metered electricity)
    ops_usd_per_gpu_mo: float  # SRE/sysadmin/operations labor allocation
    annual_maintenance_frac: float  # Warranty/RMA/spares as annual fraction of CapEx
    is_illustrative: bool = True
    assumption_note: str = ""


# ILLUSTRATIVE ASSUMPTIONS ONLY (NOT vendor quotes or measured datacenter contracts).
# TDP watts and cloud $/hr are reused directly from cost_model.HARDWARE_COST_META.
ILLUSTRATIVE_CAPEX_PROFILES: dict[str, SelfHostedCapexProfile] = {
    "gb200_nvl72_gpu": SelfHostedCapexProfile(
        key="gb200_nvl72_gpu",
        self_hosted_available=True,
        capex_per_gpu_usd=50_000.0,
        server_power_overhead_factor=1.25,
        colocation_usd_per_gpu_mo=75.0,
        ops_usd_per_gpu_mo=120.0,
        annual_maintenance_frac=0.05,
        assumption_note=(
            "Illustrative allocated B200-class 8-GPU node share (GPU + chassis/host/fabric). "
            "Note: cost_model.py cites full GB200 NVL72 rack envelope at 120-130 kW / 72 GPUs "
            "(~1667-1806 W/GPU incl. Grace CPU, NVLink switches, and cooling)."
        ),
    ),
    "mi355x": SelfHostedCapexProfile(
        key="mi355x",
        self_hosted_available=True,
        capex_per_gpu_usd=42_000.0,
        server_power_overhead_factor=1.25,
        colocation_usd_per_gpu_mo=75.0,
        ops_usd_per_gpu_mo=120.0,
        annual_maintenance_frac=0.05,
        assumption_note=(
            "Illustrative allocated 8-GPU MI355X server share (GPU + host/chassis/fabric). "
            "TDP reused from cost_model.py (1400 W; Dell measured 943-1256 W runtime power)."
        ),
    ),
    "h200": SelfHostedCapexProfile(
        key="h200",
        self_hosted_available=True,
        capex_per_gpu_usd=38_000.0,
        server_power_overhead_factor=1.25,
        colocation_usd_per_gpu_mo=65.0,
        ops_usd_per_gpu_mo=110.0,
        annual_maintenance_frac=0.05,
        assumption_note=(
            "Illustrative allocated 8-GPU H200 SXM node share (GPU + host/chassis/fabric). "
            "TDP (700 W) and cloud $/hr ($4.39) reused from cost_model.py."
        ),
    ),
    "m4_max_128gb": SelfHostedCapexProfile(
        key="m4_max_128gb",
        self_hosted_available=True,
        capex_per_gpu_usd=4_999.0,
        server_power_overhead_factor=1.20,
        colocation_usd_per_gpu_mo=25.0,
        ops_usd_per_gpu_mo=20.0,
        annual_maintenance_frac=0.03,
        assumption_note=(
            "Illustrative Mac Studio M4 Max 128 GB purchase price within cost_model.py's cited "
            "$1,999-$5,999 range (compute-market.com); lower colo/ops assume compact Mac hosting."
        ),
    ),
    "consumer_rtx_12gb_nvme": SelfHostedCapexProfile(
        key="consumer_rtx_12gb_nvme",
        self_hosted_available=True,
        capex_per_gpu_usd=1_600.0,
        server_power_overhead_factor=1.45,
        colocation_usd_per_gpu_mo=0.0,
        ops_usd_per_gpu_mo=0.0,
        annual_maintenance_frac=0.03,
        assumption_note=(
            "Illustrative RTX 4070-class GPU + DDR5/NVMe desktop build. "
            "Zero colo/ops assumes unmanaged local desk hosting (excl. operator labor)."
        ),
    ),
    "rtx_a6000_48gb": SelfHostedCapexProfile(
        key="rtx_a6000_48gb",
        self_hosted_available=True,
        capex_per_gpu_usd=6_500.0,
        server_power_overhead_factor=1.25,
        colocation_usd_per_gpu_mo=25.0,
        ops_usd_per_gpu_mo=40.0,
        annual_maintenance_frac=0.05,
        assumption_note=(
            "Illustrative workstation/server RTX A6000 share (card + host chassis/PCIe share). "
            "TDP (300 W) and cloud $/hr ($0.69) reused from cost_model.py."
        ),
    ),
    "nvidia_l4_24gb": SelfHostedCapexProfile(
        key="nvidia_l4_24gb",
        self_hosted_available=True,
        capex_per_gpu_usd=3_500.0,
        server_power_overhead_factor=1.25,
        colocation_usd_per_gpu_mo=20.0,
        ops_usd_per_gpu_mo=30.0,
        annual_maintenance_frac=0.05,
        assumption_note=(
            "Illustrative passive L4 card + multi-GPU PCIe server share. "
            "TDP (72 W) and GCP VM cloud $/hr ($0.707) reused from cost_model.py."
        ),
    ),
    "nvidia_t4_16gb": SelfHostedCapexProfile(
        key="nvidia_t4_16gb",
        self_hosted_available=True,
        capex_per_gpu_usd=1_800.0,
        server_power_overhead_factor=1.25,
        colocation_usd_per_gpu_mo=20.0,
        ops_usd_per_gpu_mo=30.0,
        annual_maintenance_frac=0.05,
        assumption_note=(
            "Illustrative secondary-market/depreciated T4 card + host server share. "
            "TDP (70 W) and AWS VM cloud $/hr ($0.526) reused from cost_model.py."
        ),
    ),
    "tpu_v5e": SelfHostedCapexProfile(
        key="tpu_v5e",
        self_hosted_available=False,
        capex_per_gpu_usd=None,
        server_power_overhead_factor=1.25,
        colocation_usd_per_gpu_mo=0.0,
        ops_usd_per_gpu_mo=0.0,
        annual_maintenance_frac=0.0,
        assumption_note=(
            "Cloud-exclusive Google Cloud ASIC; not sold for on-prem self-hosting. "
            "Pass explicit capex_per_gpu_usd override to run hypothetical ASIC TCO."
        ),
    ),
    "tpu_v6e": SelfHostedCapexProfile(
        key="tpu_v6e",
        self_hosted_available=False,
        capex_per_gpu_usd=None,
        server_power_overhead_factor=1.25,
        colocation_usd_per_gpu_mo=0.0,
        ops_usd_per_gpu_mo=0.0,
        annual_maintenance_frac=0.0,
        assumption_note=(
            "Cloud-exclusive Google Cloud ASIC; not sold for on-prem self-hosting. "
            "Pass explicit capex_per_gpu_usd override to run hypothetical ASIC TCO."
        ),
    ),
}


@dataclass(frozen=True)
class SelfHostedTcoConfig:
    """Global facility, depreciation, and power parameters (all illustrative defaults)."""

    depreciation_years: float = 3.0  # Illustrative 3-year AI hardware economic life
    annual_hours: float = HOURS_PER_YEAR
    pue: float = 1.25  # Illustrative modern colocation/enterprise Power Usage Effectiveness
    electricity_usd_per_kwh: float = 0.10  # Illustrative industrial/DC tariff ($/kWh)
    idle_power_fraction: float = 0.35  # Illustrative fraction of TDP drawn at 0% utilization
    active_power_fraction: float = 0.80  # Illustrative fraction of TDP drawn at 100% utilization
    salvage_value_frac: float = 0.0  # Illustrative residual value fraction at end of life
    annual_interest_rate: float = 0.0  # 0.0 = straight-line depreciation; >0 uses CRF


@dataclass(frozen=True)
class SelfHostedTcoResult:
    """Amortized self-hosted CapEx + OpEx vs cloud on-demand $/hr (analytical simulation)."""

    hardware: str
    utilization: float
    cloud_usd_per_hr: float
    tdp_watts: float
    capex_per_gpu_usd: float
    depreciation_years: float
    pue: float
    electricity_usd_per_kwh: float
    server_power_overhead_factor: float
    it_watts_per_gpu: float
    facility_watts_per_gpu: float
    capex_usd_per_hr: float
    power_usd_per_hr: float
    colocation_usd_per_hr: float
    ops_usd_per_hr: float
    maintenance_usd_per_hr: float
    self_hosted_usd_per_clock_hr: float
    self_hosted_usd_per_utilized_hr: float
    savings_vs_cloud_utilized_pct: float
    break_even_utilization: float | None
    breaks_even_below_100pct: bool
    capex_is_illustrative: bool = True
    simulation_tag: str = TCO_SIMULATION_TAG


@dataclass(frozen=True)
class TpTokenCostResult:
    """Output of multi-GPU TP, INT8-aware, and optional self-hosted TCO token cost simulation."""

    hardware: str
    model: str
    precision: str
    compute_precision_used: str
    native_compute_supported: bool
    int8_compute_source: str
    tp_size: int
    interconnect: str
    interconnect_bw_gbs: float
    collective_eff: float
    alpha_us: float
    tp_efficiency: float
    allreduce_bytes_per_elem: float
    batch_size: int
    seq_len: int
    mla_ratio: float
    spec_speedup: float
    prefix_hit_rate: float
    utilization: float
    input_output_ratio: float
    pricing_mode: str
    hourly_usd_per_gpu: float
    hourly_usd_cluster: float
    tdp_watts_per_gpu: float
    fits_in_hbm: bool
    requires_offload: bool
    offload_tier: str
    per_gpu_mem_gb: float
    cluster_mem_gb: float
    per_gpu_kv_cache_gb: float
    prefill_compute_ms: float
    prefill_allreduce_ms: float
    prefill_comm_fraction: float
    ttft_ms: float
    decode_compute_step_ms: float
    decode_allreduce_ms: float
    decode_comm_fraction: float
    tpot_ms: float
    prefill_tok_s: float
    decode_tok_s: float
    prefill_regime: str
    decode_regime: str
    input_usd_per_1m: float
    output_usd_per_1m: float
    blended_usd_per_1m: float
    energy_j_per_input_token: float
    energy_j_per_output_token: float
    facility_energy_j_per_input_token: float | None = None
    facility_energy_j_per_output_token: float | None = None
    tco_per_gpu: SelfHostedTcoResult | None = None
    simulation_tag: str = SIMULATION_TAG


def _validate_tco_config(cfg: SelfHostedTcoConfig) -> None:
    if cfg.depreciation_years <= 0.0 or not math.isfinite(cfg.depreciation_years):
        raise ValueError(f"depreciation_years must be finite and > 0, got {cfg.depreciation_years}")
    if cfg.annual_hours <= 0.0 or not math.isfinite(cfg.annual_hours):
        raise ValueError(f"annual_hours must be finite and > 0, got {cfg.annual_hours}")
    if cfg.pue < 1.0 or not math.isfinite(cfg.pue):
        raise ValueError(f"pue must be finite and >= 1.0, got {cfg.pue}")
    if cfg.electricity_usd_per_kwh < 0.0 or not math.isfinite(cfg.electricity_usd_per_kwh):
        raise ValueError(
            f"electricity_usd_per_kwh must be finite and >= 0, got {cfg.electricity_usd_per_kwh}"
        )
    if not (0.0 <= cfg.idle_power_fraction <= cfg.active_power_fraction <= 2.0):
        raise ValueError(
            "Expected 0 <= idle_power_fraction <= active_power_fraction <= 2.0, got "
            f"idle={cfg.idle_power_fraction}, active={cfg.active_power_fraction}"
        )
    if not (0.0 <= cfg.salvage_value_frac < 1.0):
        raise ValueError(f"salvage_value_frac must be in [0, 1), got {cfg.salvage_value_frac}")
    if cfg.annual_interest_rate < 0.0 or not math.isfinite(cfg.annual_interest_rate):
        raise ValueError(
            f"annual_interest_rate must be finite and >= 0, got {cfg.annual_interest_rate}"
        )


def _annual_capex_cost(
    capex_usd: float,
    years: float,
    salvage_frac: float,
    interest_rate: float,
) -> float:
    """Straight-line depreciation when rate == 0, else capital recovery factor (CRF)."""
    salvage = capex_usd * salvage_frac
    if interest_rate == 0.0:
        return (capex_usd - salvage) / years
    growth = (1.0 + interest_rate) ** years
    return ((capex_usd * growth - salvage) * interest_rate) / (growth - 1.0)


def estimate_self_hosted_tco(
    hardware: HardwareSpec | str,
    utilization: float = DEFAULT_UTILIZATION,
    tco_config: SelfHostedTcoConfig | None = None,
    capex_per_gpu_usd: float | None = None,
    server_power_overhead_factor: float | None = None,
    colocation_usd_per_gpu_mo: float | None = None,
    ops_usd_per_gpu_mo: float | None = None,
    annual_maintenance_frac: float | None = None,
    cloud_usd_per_hr: float | None = None,
    tdp_watts: float | None = None,
) -> SelfHostedTcoResult:
    """Estimate amortized self-hosted CapEx + OpEx $/GPU-hr vs cloud on-demand $/hr.

    Analytical simulation, not hardware measurement or vendor quote.
    Reuses ``cloud_usd_per_hr`` and ``tdp_watts`` from ``cost_model.HARDWARE_COST_META``;
    all CapEx, colo, ops, maintenance, PUE, electricity, and duty assumptions are illustrative.
    """
    hw_spec, meta = _resolve_hw_and_meta(hardware)
    cfg = SelfHostedTcoConfig() if tco_config is None else tco_config
    _validate_tco_config(cfg)

    if not (0.0 < utilization <= 1.0):
        raise ValueError(f"utilization must be in (0, 1], got {utilization}")

    profile = ILLUSTRATIVE_CAPEX_PROFILES.get(hw_spec.key)
    if capex_per_gpu_usd is None:
        if profile is None or not profile.self_hosted_available or profile.capex_per_gpu_usd is None:
            raise ValueError(
                f"Hardware {hw_spec.key!r} is cloud-exclusive (no illustrative on-prem CapEx). "
                "Pass capex_per_gpu_usd explicitly for hypothetical ASIC TCO analysis."
            )
        capex = profile.capex_per_gpu_usd
    else:
        capex = float(capex_per_gpu_usd)
    if capex <= 0.0 or not math.isfinite(capex):
        raise ValueError(f"capex_per_gpu_usd must be finite and > 0, got {capex}")

    overhead = (
        (profile.server_power_overhead_factor if profile is not None else 1.25)
        if server_power_overhead_factor is None
        else float(server_power_overhead_factor)
    )
    colo_mo = (
        (profile.colocation_usd_per_gpu_mo if profile is not None else 50.0)
        if colocation_usd_per_gpu_mo is None
        else float(colocation_usd_per_gpu_mo)
    )
    ops_mo = (
        (profile.ops_usd_per_gpu_mo if profile is not None else 50.0)
        if ops_usd_per_gpu_mo is None
        else float(ops_usd_per_gpu_mo)
    )
    maint_frac = (
        (profile.annual_maintenance_frac if profile is not None else 0.05)
        if annual_maintenance_frac is None
        else float(annual_maintenance_frac)
    )
    cloud_hr = meta.cloud_usd_per_hr if cloud_usd_per_hr is None else float(cloud_usd_per_hr)
    watts = meta.tdp_watts if tdp_watts is None else float(tdp_watts)

    if overhead < 1.0 or not math.isfinite(overhead):
        raise ValueError(f"server_power_overhead_factor must be finite and >= 1.0, got {overhead}")
    if colo_mo < 0.0 or not math.isfinite(colo_mo):
        raise ValueError(f"colocation_usd_per_gpu_mo must be finite and >= 0, got {colo_mo}")
    if ops_mo < 0.0 or not math.isfinite(ops_mo):
        raise ValueError(f"ops_usd_per_gpu_mo must be finite and >= 0, got {ops_mo}")
    if maint_frac < 0.0 or not math.isfinite(maint_frac):
        raise ValueError(f"annual_maintenance_frac must be finite and >= 0, got {maint_frac}")
    if cloud_hr <= 0.0 or not math.isfinite(cloud_hr):
        raise ValueError(f"cloud_usd_per_hr must be finite and > 0, got {cloud_hr}")
    if watts <= 0.0 or not math.isfinite(watts):
        raise ValueError(f"tdp_watts must be finite and > 0, got {watts}")

    annual_capex = _annual_capex_cost(
        capex_usd=capex,
        years=cfg.depreciation_years,
        salvage_frac=cfg.salvage_value_frac,
        interest_rate=cfg.annual_interest_rate,
    )
    capex_usd_per_hr = annual_capex / cfg.annual_hours

    months_hr = cfg.annual_hours / MONTHS_PER_YEAR
    colocation_usd_per_hr = colo_mo / months_hr
    ops_usd_per_hr = ops_mo / months_hr
    maintenance_usd_per_hr = (capex * maint_frac) / cfg.annual_hours

    # Linear idle-to-active IT power model: P_it(u) = TDP * overhead * (p_idle + (p_active - p_idle) * u).
    power_frac = cfg.idle_power_fraction + (
        cfg.active_power_fraction - cfg.idle_power_fraction
    ) * utilization
    it_watts = watts * overhead * power_frac
    facility_watts = it_watts * cfg.pue
    power_usd_per_hr = (facility_watts / 1000.0) * cfg.electricity_usd_per_kwh

    idle_facility_watts = watts * overhead * cfg.idle_power_fraction * cfg.pue
    idle_power_usd_per_hr = (idle_facility_watts / 1000.0) * cfg.electricity_usd_per_kwh
    active_marginal_power_usd_per_hr = (
        watts * overhead * (cfg.active_power_fraction - cfg.idle_power_fraction) * cfg.pue / 1000.0
    ) * cfg.electricity_usd_per_kwh

    fixed_usd_per_hr = (
        capex_usd_per_hr
        + colocation_usd_per_hr
        + ops_usd_per_hr
        + maintenance_usd_per_hr
        + idle_power_usd_per_hr
    )
    clock_usd_per_hr = fixed_usd_per_hr + active_marginal_power_usd_per_hr * utilization
    utilized_usd_per_hr = clock_usd_per_hr / utilization
    savings_pct = (cloud_hr - utilized_usd_per_hr) / cloud_hr * 100.0

    denom = cloud_hr - active_marginal_power_usd_per_hr
    if denom <= 0.0:
        break_even_u: float | None = None
        breaks_even_le_1 = False
    else:
        break_even_u = fixed_usd_per_hr / denom
        breaks_even_le_1 = break_even_u <= 1.0

    return SelfHostedTcoResult(
        hardware=hw_spec.key,
        utilization=utilization,
        cloud_usd_per_hr=cloud_hr,
        tdp_watts=watts,
        capex_per_gpu_usd=capex,
        depreciation_years=cfg.depreciation_years,
        pue=cfg.pue,
        electricity_usd_per_kwh=cfg.electricity_usd_per_kwh,
        server_power_overhead_factor=overhead,
        it_watts_per_gpu=it_watts,
        facility_watts_per_gpu=facility_watts,
        capex_usd_per_hr=capex_usd_per_hr,
        power_usd_per_hr=power_usd_per_hr,
        colocation_usd_per_hr=colocation_usd_per_hr,
        ops_usd_per_hr=ops_usd_per_hr,
        maintenance_usd_per_hr=maintenance_usd_per_hr,
        self_hosted_usd_per_clock_hr=clock_usd_per_hr,
        self_hosted_usd_per_utilized_hr=utilized_usd_per_hr,
        savings_vs_cloud_utilized_pct=savings_pct,
        break_even_utilization=break_even_u,
        breaks_even_below_100pct=breaks_even_le_1,
        capex_is_illustrative=(capex_per_gpu_usd is None),
    )


def _resolve_int8_hw(
    hw: HardwareSpec,
    meta: HardwareCostMeta,
) -> tuple[HardwareSpec, Precision, str, Int8ComputeSource, bool]:
    """Map INT8 W8A8/W8A16 onto hw_sim's fp8 slot without modifying hw_sim.py.

    Returns (effective_hw, roofline_precision, compute_precision_label, source, native_flag).
    """
    if meta.int8_tops is not None and meta.int8_tops > 0.0:
        if meta.key in EXCLUDED_NPU_INT8_KEYS:
            # Weight-only INT8 storage (1 B/param), GPU BF16/FP16 compute fallback.
            return (
                replace(hw, fp8_tflops=None),
                "fp8",
                "bf16",
                "bf16_fallback_npu_excluded",
                False,
            )
        return (
            replace(hw, fp8_tflops=meta.int8_tops),
            "fp8",
            "int8",
            "cited_int8_tops",
            True,
        )
    if hw.fp8_tflops is not None and hw.fp8_tflops > 0.0:
        # 8-bit Tensor Core throughput proxy reusing hw_sim's published FP8 spec directly.
        return hw, "fp8", "int8", "fp8_proxy", True
    return replace(hw, fp8_tflops=None), "fp8", "bf16", "bf16_fallback", False


def _resolve_interconnect(
    hw: HardwareSpec,
    interconnect: str,
    bw_override: float | None,
    alpha_us_override: float | None,
    eff_override: float | None,
) -> tuple[float, float, float]:
    if interconnect not in INTERCONNECT_PROFILES:
        raise KeyError(
            f"Unknown interconnect {interconnect!r}. Available: {sorted(INTERCONNECT_PROFILES)}"
        )
    prof = INTERCONNECT_PROFILES[interconnect]
    bw = hw.interconnect_gbs if prof.uni_bw_gbs is None else prof.uni_bw_gbs
    if bw_override is not None:
        bw = float(bw_override)
    if prof.uni_bw_gbs is None and bw_override is None and bw < FAST_INTERCONNECT_THRESHOLD_GBS:
        alpha_us = DEFAULT_FABRIC_ALPHA_US
        eff = DEFAULT_FABRIC_COLLECTIVE_EFF
    else:
        alpha_us = prof.alpha_us
        eff = prof.collective_eff
    if alpha_us_override is not None:
        alpha_us = float(alpha_us_override)
    if eff_override is not None:
        eff = float(eff_override)

    if alpha_us < 0.0 or not math.isfinite(alpha_us):
        raise ValueError(f"alpha_us must be finite and >= 0, got {alpha_us}")
    if not (0.0 < eff <= 1.0) or not math.isfinite(eff):
        raise ValueError(f"collective_eff must be finite and in (0, 1], got {eff}")
    return bw, alpha_us, eff


def _ring_allreduce_ms(
    tp_size: int,
    n_layers: int,
    n_tokens: int,
    d_model: int,
    bytes_per_elem: float,
    uni_bw_gbs: float,
    collective_eff: float,
    alpha_us: float,
) -> float:
    """Alpha-beta ring AllReduce latency (ms) for 2 AllReduces per transformer layer.

    Standard Megatron-LM TP places 2 AllReduces per layer (attention O_proj + MLP down_proj):
      t_ar = 2*(P - 1)*alpha + 2*((P - 1)/P) * (N_tokens * d_model * bytes) / (BW * eff)
    """
    if tp_size <= 1:
        return 0.0
    if uni_bw_gbs <= 0.0 or not math.isfinite(uni_bw_gbs):
        raise ValueError(
            f"tp_size={tp_size} requires positive interconnect bandwidth (got {uni_bw_gbs} GB/s). "
            "Pick an interconnect profile or pass interconnect_bw_gbs_override."
        )
    payload_bytes = float(n_tokens) * float(d_model) * bytes_per_elem
    eff_bw_bps = uni_bw_gbs * collective_eff * 1e9
    ring_factor = (tp_size - 1.0) / float(tp_size)
    latency_s = 2.0 * (tp_size - 1.0) * (alpha_us * 1e-6)
    bandwidth_s = (2.0 * ring_factor * payload_bytes) / eff_bw_bps
    allreduces_per_step = 2.0 * float(n_layers)
    return allreduces_per_step * (latency_s + bandwidth_s) * 1000.0


def estimate_tp_token_cost(
    hardware: HardwareSpec | str,
    model: ModelSpec | str,
    precision: ExtendedPrecision = "fp8",
    tp_size: int = 1,
    interconnect: InterconnectKey = "native",
    batch_size: int = 16,
    seq_len: int = DEFAULT_SEQ_LEN,
    mla_ratio: float = 1.0,
    spec_speedup: float = 1.0,
    prefix_hit_rate: float = 0.0,
    utilization: float = DEFAULT_UTILIZATION,
    input_output_ratio: float = DEFAULT_INPUT_OUTPUT_RATIO,
    disagg_pd: bool = False,
    expert_offload_fast_hit: float = 1.0,
    tp_alpha: float = DEFAULT_TP_ALPHA,
    allreduce_bytes_per_elem: float = DEFAULT_ALLREDUCE_BYTES_PER_ELEM,
    interconnect_bw_gbs_override: float | None = None,
    interconnect_alpha_us_override: float | None = None,
    collective_eff_override: float | None = None,
    pricing_mode: PricingMode = "cloud",
    tco_config: SelfHostedTcoConfig | None = None,
    cloud_usd_per_hr: float | None = None,
    tdp_watts: float | None = None,
    capex_per_gpu_usd: float | None = None,
) -> TpTokenCostResult:
    """Analytical multi-GPU TP, INT8-tier, and cloud-vs-self-hosted token cost model.

    Analytical simulation, not hardware measurement.
    At ``tp_size=1``, ``pricing_mode="cloud"``, and ``precision in ("bf16", "fp8", "fp4")``,
    results match ``cost_model.estimate_token_cost`` identically.
    """
    hw_spec, meta = _resolve_hw_and_meta(hardware)
    model_spec = _resolve_model(model)

    if tp_size not in SUPPORTED_TP_SIZES:
        raise ValueError(f"tp_size must be one of {SUPPORTED_TP_SIZES}, got {tp_size}")
    if precision not in EXTENDED_WEIGHT_BYTES_PER_PARAM:
        raise ValueError(
            f"Unsupported precision {precision!r}; expected 'bf16', 'fp8', 'fp4', or 'int8'."
        )
    if not (0.0 <= prefix_hit_rate <= 1.0):
        raise ValueError(f"prefix_hit_rate must be in [0, 1], got {prefix_hit_rate}")
    if not (0.0 < utilization <= 1.0):
        raise ValueError(f"utilization must be in (0, 1], got {utilization}")
    if input_output_ratio < 0.0:
        raise ValueError(f"input_output_ratio must be >= 0, got {input_output_ratio}")
    if tp_alpha < 0.0 or not math.isfinite(tp_alpha):
        raise ValueError(f"tp_alpha must be finite and >= 0, got {tp_alpha}")
    if allreduce_bytes_per_elem <= 0.0 or not math.isfinite(allreduce_bytes_per_elem):
        raise ValueError(
            f"allreduce_bytes_per_elem must be finite and > 0, got {allreduce_bytes_per_elem}"
        )
    if pricing_mode not in ("cloud", "self_hosted_clock", "self_hosted_utilized"):
        raise ValueError(
            f"pricing_mode must be 'cloud', 'self_hosted_clock', or 'self_hosted_utilized', "
            f"got {pricing_mode!r}"
        )

    bw_gbs, alpha_us, coll_eff = _resolve_interconnect(
        hw_spec,
        interconnect,
        interconnect_bw_gbs_override,
        interconnect_alpha_us_override,
        collective_eff_override,
    )
    if tp_size > 1 and (bw_gbs <= 0.0 or not math.isfinite(bw_gbs)):
        raise ValueError(
            f"tp_size={tp_size} on {hw_spec.key!r} with interconnect={interconnect!r} has "
            f"bw={bw_gbs} GB/s. Pick another interconnect or pass interconnect_bw_gbs_override."
        )

    # Resolve INT8 tier via hw_sim's fp8 slot (1 B/param & 1 B/KV elem match INT8 storage).
    if precision == "int8":
        rf_hw, rf_precision, comp_label, int8_source, native_flag = _resolve_int8_hw(hw_spec, meta)
    else:
        rf_hw = hw_spec
        rf_precision = precision
        comp_label = ""
        int8_source = "not_applicable"
        native_flag = True

    # Construct TP-sharded per-GPU ModelSpec to reuse hw_sim.estimate_roofline verbatim.
    kv_shard_factor = min(tp_size, max(1, model_spec.n_kv_heads))
    sharded_d_model = (
        model_spec.d_model // tp_size
        if model_spec.d_model % tp_size == 0
        else model_spec.d_model / tp_size
    )
    sharded_model = ModelSpec(
        key=model_spec.key,
        label=model_spec.label,
        total_params_b=model_spec.total_params_b / tp_size,
        active_params_b=model_spec.active_params_b / tp_size,
        n_layers=model_spec.n_layers,
        n_kv_heads=model_spec.n_kv_heads,
        head_dim=model_spec.head_dim,
        d_model=sharded_d_model,  # type: ignore[arg-type]
        is_moe=model_spec.is_moe,
        default_mla_ratio=model_spec.default_mla_ratio,
        notes=model_spec.notes,
    )
    rf = estimate_roofline(
        model=sharded_model,
        hw=rf_hw,
        precision=rf_precision,
        batch_size=batch_size,
        seq_len=seq_len,
        mla_ratio=mla_ratio * kv_shard_factor,
        spec_speedup=spec_speedup,
        disagg_pd=disagg_pd,
        expert_offload_fast_hit=expert_offload_fast_hit,
    )

    if precision != "int8":
        comp_label = rf.compute_precision_used
        native_flag = rf.native_compute_supported

    # Non-ideal TP efficiency (exact 1.0 when tp_size == 1).
    tp_efficiency = 1.0 / (1.0 + tp_alpha * math.log2(tp_size))

    prefill_compute_ms = rf.ttft_ms / tp_efficiency
    # rf.tpot_ms already divides by spec_speedup; undo to add per-verification-step AllReduce.
    decode_compute_step_ms = (rf.tpot_ms * spec_speedup) / tp_efficiency

    prefill_ar_ms = _ring_allreduce_ms(
        tp_size=tp_size,
        n_layers=model_spec.n_layers,
        n_tokens=batch_size * seq_len,
        d_model=model_spec.d_model,
        bytes_per_elem=allreduce_bytes_per_elem,
        uni_bw_gbs=bw_gbs,
        collective_eff=coll_eff,
        alpha_us=alpha_us,
    )
    decode_ar_ms = _ring_allreduce_ms(
        tp_size=tp_size,
        n_layers=model_spec.n_layers,
        n_tokens=batch_size,
        d_model=model_spec.d_model,
        bytes_per_elem=allreduce_bytes_per_elem,
        uni_bw_gbs=bw_gbs,
        collective_eff=coll_eff,
        alpha_us=alpha_us,
    )

    ttft_ms = prefill_compute_ms + prefill_ar_ms
    tpot_ms = (decode_compute_step_ms + decode_ar_ms) / spec_speedup

    prefill_comm_frac = prefill_ar_ms / ttft_ms if ttft_ms > 0.0 else 0.0
    decode_step_ms = decode_compute_step_ms + decode_ar_ms
    decode_comm_frac = decode_ar_ms / decode_step_ms if decode_step_ms > 0.0 else 0.0

    raw_prefill_tok_s = (batch_size * seq_len) / (ttft_ms / 1000.0)
    raw_decode_tok_s = (batch_size * 1000.0) / tpot_ms
    prefill_tok_s = raw_prefill_tok_s * utilization
    decode_tok_s = raw_decode_tok_s * utilization

    watts_per_gpu = meta.tdp_watts if tdp_watts is None else float(tdp_watts)
    if watts_per_gpu <= 0.0 or not math.isfinite(watts_per_gpu):
        raise ValueError(f"tdp_watts must be finite and > 0, got {watts_per_gpu}")

    tco_res: SelfHostedTcoResult | None = None
    if pricing_mode == "cloud":
        hourly_per_gpu = meta.cloud_usd_per_hr if cloud_usd_per_hr is None else float(cloud_usd_per_hr)
        if hourly_per_gpu <= 0.0 or not math.isfinite(hourly_per_gpu):
            raise ValueError(f"cloud_usd_per_hr must be finite and > 0, got {hourly_per_gpu}")
    else:
        tco_res = estimate_self_hosted_tco(
            hardware=hw_spec,
            utilization=utilization,
            tco_config=tco_config,
            capex_per_gpu_usd=capex_per_gpu_usd,
            cloud_usd_per_hr=cloud_usd_per_hr,
            tdp_watts=watts_per_gpu,
        )
        hourly_per_gpu = (
            tco_res.self_hosted_usd_per_clock_hr
            if pricing_mode == "self_hosted_clock"
            else tco_res.self_hosted_usd_per_utilized_hr
        )

    hourly_cluster = hourly_per_gpu * tp_size
    usd_per_sec_cluster = hourly_cluster / 3600.0
    uncached_fraction = 1.0 - prefix_hit_rate

    input_usd_per_1m = (usd_per_sec_cluster * 1e6 / prefill_tok_s) * uncached_fraction
    output_usd_per_1m = usd_per_sec_cluster * 1e6 / decode_tok_s
    w_in = input_output_ratio / (input_output_ratio + 1.0)
    w_out = 1.0 / (input_output_ratio + 1.0)
    blended_usd_per_1m = w_in * input_usd_per_1m + w_out * output_usd_per_1m

    # Chip-TDP envelope energy across the TP group (exact match to cost_model.py at TP=1).
    cluster_tdp_watts = watts_per_gpu * tp_size
    energy_j_in = (cluster_tdp_watts / prefill_tok_s) * uncached_fraction
    energy_j_out = cluster_tdp_watts / decode_tok_s

    facility_j_in: float | None = None
    facility_j_out: float | None = None
    if tco_res is not None:
        cluster_facility_watts = tco_res.facility_watts_per_gpu * tp_size
        facility_j_in = (cluster_facility_watts / prefill_tok_s) * uncached_fraction
        facility_j_out = cluster_facility_watts / decode_tok_s

    # Cluster memory accounts for sharded weights plus possibly replicated KV heads.
    cluster_weights_gb = rf.weights_gb * tp_size
    cluster_kv_gb = rf.kv_cache_gb * tp_size
    cluster_mem_gb = cluster_weights_gb + cluster_kv_gb

    return TpTokenCostResult(
        hardware=hw_spec.key,
        model=model_spec.key,
        precision=precision,
        compute_precision_used=comp_label,
        native_compute_supported=native_flag,
        int8_compute_source=int8_source,
        tp_size=tp_size,
        interconnect=interconnect,
        interconnect_bw_gbs=bw_gbs,
        collective_eff=coll_eff,
        alpha_us=alpha_us,
        tp_efficiency=tp_efficiency,
        allreduce_bytes_per_elem=allreduce_bytes_per_elem,
        batch_size=batch_size,
        seq_len=seq_len,
        mla_ratio=mla_ratio,
        spec_speedup=spec_speedup,
        prefix_hit_rate=prefix_hit_rate,
        utilization=utilization,
        input_output_ratio=input_output_ratio,
        pricing_mode=pricing_mode,
        hourly_usd_per_gpu=hourly_per_gpu,
        hourly_usd_cluster=hourly_cluster,
        tdp_watts_per_gpu=watts_per_gpu,
        fits_in_hbm=rf.fits_in_hbm,
        requires_offload=rf.requires_offload,
        offload_tier=rf.offload_tier,
        per_gpu_mem_gb=rf.total_mem_gb,
        cluster_mem_gb=cluster_mem_gb,
        per_gpu_kv_cache_gb=rf.kv_cache_gb,
        prefill_compute_ms=prefill_compute_ms,
        prefill_allreduce_ms=prefill_ar_ms,
        prefill_comm_fraction=prefill_comm_frac,
        ttft_ms=ttft_ms,
        decode_compute_step_ms=decode_compute_step_ms,
        decode_allreduce_ms=decode_ar_ms,
        decode_comm_fraction=decode_comm_frac,
        tpot_ms=tpot_ms,
        prefill_tok_s=prefill_tok_s,
        decode_tok_s=decode_tok_s,
        prefill_regime=rf.prefill_regime,
        decode_regime=rf.decode_regime,
        input_usd_per_1m=input_usd_per_1m,
        output_usd_per_1m=output_usd_per_1m,
        blended_usd_per_1m=blended_usd_per_1m,
        energy_j_per_input_token=energy_j_in,
        energy_j_per_output_token=energy_j_out,
        facility_energy_j_per_input_token=facility_j_in,
        facility_energy_j_per_output_token=facility_j_out,
        tco_per_gpu=tco_res,
    )


def sweep_tp_scaling(
    hardware: HardwareSpec | str,
    model: ModelSpec | str,
    precision: ExtendedPrecision = "fp8",
    tp_sizes: Sequence[int] = SUPPORTED_TP_SIZES,
    interconnect: InterconnectKey = "native",
    **kwargs: object,
) -> list[TpTokenCostResult]:
    """Run ``estimate_tp_token_cost`` across ``tp_sizes`` (analytical simulation)."""
    return [
        estimate_tp_token_cost(
            hardware=hardware,
            model=model,
            precision=precision,
            tp_size=tp,
            interconnect=interconnect,
            **kwargs,  # type: ignore[arg-type]
        )
        for tp in tp_sizes
    ]


def sweep_tco_utilization(
    hardware: HardwareSpec | str,
    utilizations: Sequence[float] = (0.20, 0.35, 0.50, 0.70, 0.90),
    tco_config: SelfHostedTcoConfig | None = None,
    **kwargs: object,
) -> list[SelfHostedTcoResult]:
    """Run ``estimate_self_hosted_tco`` across a utilization sweep (analytical simulation)."""
    return [
        estimate_self_hosted_tco(
            hardware=hardware,
            utilization=u,
            tco_config=tco_config,
            **kwargs,  # type: ignore[arg-type]
        )
        for u in utilizations
    ]


def run_benchmark() -> str:
    """Return markdown tables (``###`` headings) for TP scaling, INT8 tier, and self-hosted TCO."""
    try:
        import torch

        torch.set_num_threads(1)
    except ImportError:
        pass

    lines: list[str] = [
        "> **Disclaimer:** Analytical simulation, not hardware measurement. "
        "Reuses `hw_sim.py` roofline constants (60% compute, 80% memory), "
        f"`cost_model.py` cloud pricing/TDP/INT8-TOPS snapshots, `utilization={DEFAULT_UTILIZATION:.2f}`, "
        f"`seq_len={DEFAULT_SEQ_LEN}`, and `input:output = {DEFAULT_INPUT_OUTPUT_RATIO:.0f}:1`. "
        "All CapEx, PUE, power-tariff, colo, ops, maintenance, and collective-latency values "
        "are **illustrative assumptions** (not vendor quotes).",
        "",
        "### Multi-GPU TP Scaling — Llama-3 70B (FP8, B=32, L=4096, u=0.50)",
        "",
        "| Hardware | Interconnect | TP | TP Eff | Pre tok/s | Pre AR% | Dec tok/s | Dec AR% | TPOT (ms) | Dec Spdup | Out $/1M | Blend 3:1 $/1M |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    tp_configs: tuple[tuple[str, InterconnectKey, tuple[int, ...]], ...] = (
        ("gb200_nvl72_gpu", "native", (1, 2, 4, 8)),
        ("h200", "native", (1, 2, 4, 8)),
        ("h200", "ib_ndr_400g", (2, 4, 8)),
        ("h200", "pcie_gen4", (2, 4, 8)),
    )
    tp1_decode_cache: dict[str, float] = {}
    for hw_key, ic_key, tps in tp_configs:
        if hw_key not in tp1_decode_cache:
            base = estimate_tp_token_cost(
                hardware=hw_key,
                model="llama3_70b",
                precision="fp8",
                tp_size=1,
                interconnect="native",
                batch_size=32,
                seq_len=DEFAULT_SEQ_LEN,
            )
            tp1_decode_cache[hw_key] = base.decode_tok_s
        for r in sweep_tp_scaling(
            hardware=hw_key,
            model="llama3_70b",
            precision="fp8",
            tp_sizes=tps,
            interconnect=ic_key,
            batch_size=32,
            seq_len=DEFAULT_SEQ_LEN,
        ):
            spdup = r.decode_tok_s / tp1_decode_cache[hw_key]
            ic_label = "nvlink5" if (hw_key == "gb200_nvl72_gpu" and ic_key == "native") else (
                "nvlink4" if (hw_key == "h200" and ic_key == "native") else ic_key
            )
            lines.append(
                f"| `{hw_key}` | `{ic_label}` | {r.tp_size} | {r.tp_efficiency:.3f} | "
                f"{r.prefill_tok_s:,.0f} | {r.prefill_comm_fraction * 100:.1f}% | "
                f"{r.decode_tok_s:,.1f} | {r.decode_comm_fraction * 100:.1f}% | "
                f"{r.tpot_ms:.2f} | {spdup:.2f}x | "
                f"{_fmt_usd(r.output_usd_per_1m)} | {_fmt_usd(r.blended_usd_per_1m)} |"
            )

    lines.extend(
        [
            "",
            "### HBM Overflow Cliff Relief via TP — H200 Llama-3 70B (BF16, B=32, L=4096, NVLink 4, u=0.50)",
            "",
            "| TP | Fit HBM | Mem/GPU (GB) | Tier | Pre tok/s | Dec tok/s | Dec Spdup | Dec AR% | Out $/1M | Blend 3:1 $/1M |",
            "|---:|:---:|---:|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    h200_bf16_rows = sweep_tp_scaling(
        hardware="h200",
        model="llama3_70b",
        precision="bf16",
        tp_sizes=SUPPORTED_TP_SIZES,
        interconnect="native",
        batch_size=32,
        seq_len=DEFAULT_SEQ_LEN,
    )
    bf16_base_dec = h200_bf16_rows[0].decode_tok_s
    for r in h200_bf16_rows:
        fit_txt = "Yes" if r.fits_in_hbm else "No*"
        lines.append(
            f"| {r.tp_size} | {fit_txt} | {r.per_gpu_mem_gb:.1f} | `{r.offload_tier}` | "
            f"{r.prefill_tok_s:,.0f} | {r.decode_tok_s:,.1f} | {r.decode_tok_s / bf16_base_dec:.2f}x | "
            f"{r.decode_comm_fraction * 100:.1f}% | "
            f"{_fmt_usd(r.output_usd_per_1m)} | {_fmt_usd(r.blended_usd_per_1m)} |"
        )

    lines.extend(
        [
            "",
            "### INT8 Compute Tier vs FP8 — Qwen3 32B (B=32, L=4096, TP=1, u=0.50)",
            "",
            "| Hardware | FP8 Comp | INT8 Comp | INT8 Source | FP8 Pre tok/s | INT8 Pre tok/s | Pre Gain | Dec tok/s | FP8 In $/1M | INT8 In $/1M | INT8 In J/tok |",
            "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    int8_hws = (
        "rtx_a6000_48gb",
        "nvidia_l4_24gb",
        "nvidia_t4_16gb",
        "tpu_v5e",
        "tpu_v6e",
        "m4_max_128gb",
        "h200",
        "gb200_nvl72_gpu",
    )
    for hw_key in int8_hws:
        r_fp8 = estimate_tp_token_cost(
            hardware=hw_key, model="qwen3_32b", precision="fp8", tp_size=1, batch_size=32, seq_len=DEFAULT_SEQ_LEN
        )
        r_i8 = estimate_tp_token_cost(
            hardware=hw_key, model="qwen3_32b", precision="int8", tp_size=1, batch_size=32, seq_len=DEFAULT_SEQ_LEN
        )
        fp8_comp = r_fp8.compute_precision_used + ("" if r_fp8.native_compute_supported else " (fb)")
        i8_comp = r_i8.compute_precision_used + ("" if r_i8.native_compute_supported else " (fb)")
        pre_gain = r_i8.prefill_tok_s / r_fp8.prefill_tok_s
        lines.append(
            f"| `{hw_key}` | `{fp8_comp}` | `{i8_comp}` | `{r_i8.int8_compute_source}` | "
            f"{r_fp8.prefill_tok_s:,.0f} | {r_i8.prefill_tok_s:,.0f} | {pre_gain:.2f}x | "
            f"{r_i8.decode_tok_s:,.1f} | {_fmt_usd(r_fp8.input_usd_per_1m)} | "
            f"{_fmt_usd(r_i8.input_usd_per_1m)} | {_fmt_j(r_i8.energy_j_per_input_token)} |"
        )

    tco_cfg = SelfHostedTcoConfig()
    lines.extend(
        [
            "",
            f"### Self-Hosted CapEx + OpEx TCO vs Cloud On-Demand ({tco_cfg.depreciation_years:.0f}-yr, PUE={tco_cfg.pue:.2f}, ${tco_cfg.electricity_usd_per_kwh:.2f}/kWh, u={DEFAULT_UTILIZATION:.2f})",
            "",
            "| Hardware | CapEx* ($/GPU) | CapEx $/hr | Power $/hr | Colo $/hr | Ops+Maint $/hr | Self Clock $/hr | Self @50% $/hr | Cloud $/hr | BE Util |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for hw_key in COST_HARDWARE_PRESETS:
        prof = ILLUSTRATIVE_CAPEX_PROFILES[hw_key]
        if not prof.self_hosted_available:
            cloud_hr = HARDWARE_COST_META[hw_key].cloud_usd_per_hr
            lines.append(
                f"| `{hw_key}` | N/A (cloud-only) | — | — | — | — | — | — | ${cloud_hr:.3f} | — |"
            )
            continue
        t = estimate_self_hosted_tco(hw_key, utilization=DEFAULT_UTILIZATION, tco_config=tco_cfg)
        be_txt = "never" if t.break_even_utilization is None else (
            f"{t.break_even_utilization * 100:.1f}%"
            + ("" if t.breaks_even_below_100pct else " (>100%)")
        )
        lines.append(
            f"| `{hw_key}` | ${t.capex_per_gpu_usd:,.0f} | ${t.capex_usd_per_hr:.3f} | "
            f"${t.power_usd_per_hr:.3f} | ${t.colocation_usd_per_hr:.3f} | "
            f"${(t.ops_usd_per_hr + t.maintenance_usd_per_hr):.3f} | "
            f"${t.self_hosted_usd_per_clock_hr:.3f} | ${t.self_hosted_usd_per_utilized_hr:.3f} | "
            f"${t.cloud_usd_per_hr:.3f} | {be_txt} |"
        )

    utils = (0.20, 0.35, 0.50, 0.70, 0.90)
    lines.extend(
        [
            "",
            f"### Self-Hosted Utilization Sweep — Effective $/Utilized-hr vs Cloud ({tco_cfg.depreciation_years:.0f}-yr, PUE={tco_cfg.pue:.2f}, ${tco_cfg.electricity_usd_per_kwh:.2f}/kWh)",
            "",
            "| Hardware | u=20% | u=35% | u=50% | u=70% | u=90% | Cloud $/hr | BE Util |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for hw_key in (
        "gb200_nvl72_gpu",
        "mi355x",
        "h200",
        "rtx_a6000_48gb",
        "nvidia_l4_24gb",
        "m4_max_128gb",
    ):
        rows = sweep_tco_utilization(hw_key, utilizations=utils, tco_config=tco_cfg)
        be = rows[0].break_even_utilization
        be_txt = "never" if be is None else (
            f"{be * 100:.1f}%" + ("" if rows[0].breaks_even_below_100pct else " (>100%)")
        )
        vals = " | ".join(f"${r.self_hosted_usd_per_utilized_hr:.3f}" for r in rows)
        lines.append(
            f"| `{hw_key}` | {vals} | ${rows[0].cloud_usd_per_hr:.3f} | {be_txt} |"
        )

    lines.extend(
        [
            "",
            "### End-to-End Token Cost: Cloud vs Self-Hosted Clock — Llama-3 70B (FP8, B=32, L=4096, u=0.50)",
            "",
            "| Hardware | TP | Dec tok/s | Cloud Out $/1M | Self Out $/1M | Cloud Blend $/1M | Self Blend $/1M | Chip Out J/tok | Facility Out J/tok |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for hw_key in ("gb200_nvl72_gpu", "h200"):
        for tp in SUPPORTED_TP_SIZES:
            rc = estimate_tp_token_cost(
                hardware=hw_key,
                model="llama3_70b",
                precision="fp8",
                tp_size=tp,
                interconnect="native",
                batch_size=32,
                seq_len=DEFAULT_SEQ_LEN,
                pricing_mode="cloud",
            )
            rs = estimate_tp_token_cost(
                hardware=hw_key,
                model="llama3_70b",
                precision="fp8",
                tp_size=tp,
                interconnect="native",
                batch_size=32,
                seq_len=DEFAULT_SEQ_LEN,
                pricing_mode="self_hosted_clock",
                tco_config=tco_cfg,
            )
            fac_j = _fmt_j(rs.facility_energy_j_per_output_token or 0.0)
            lines.append(
                f"| `{hw_key}` | {tp} | {rc.decode_tok_s:,.1f} | "
                f"{_fmt_usd(rc.output_usd_per_1m)} | {_fmt_usd(rs.output_usd_per_1m)} | "
                f"{_fmt_usd(rc.blended_usd_per_1m)} | {_fmt_usd(rs.blended_usd_per_1m)} | "
                f"{_fmt_j(rc.energy_j_per_output_token)} | {fac_j} |"
            )

    lines.append("")
    lines.append(
        "*`CapEx*` values are illustrative assumptions (not vendor quotes). "
        "`No*` indicates per-GPU weights + KV exceed HBM capacity and trigger tiered offload in `hw_sim`. "
        "Analytical simulation, not hardware measurement.*"
    )
    return "\n".join(lines)


if __name__ == "__main__":
    print(run_benchmark())
