"""Analytical $/1M-token and J/token cost model for LLM inference serving.

DISCLAIMER:
    Every number produced by this module is an **analytical simulation, not
    hardware measurement**. Throughput comes from first-order roofline models in
    ``hw_sim.estimate_roofline``; pricing and TDP figures come from cited
    published cloud pricing snapshots and vendor datasheets (with secondary
    estimates explicitly marked approximate where vendors omit official TDP or
    hourly list prices).
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

from inference_frontier.hw_sim import (
    COMPUTE_EFFICIENCY,
    HARDWARE_PRESETS,
    KV_BYTES_PER_ELEM,
    MEMORY_EFFICIENCY,
    MODEL_PRESETS,
    WEIGHT_BYTES_PER_PARAM,
    HardwareSpec,
    ModelSpec,
    Precision,
    estimate_roofline,
)

SIMULATION_TAG = "analytical_cost_model"
PRICING_SNAPSHOT_DATE = "2026-12-24"

# Default serving assumptions (documented in JSON formula metadata and docs).
DEFAULT_UTILIZATION = 0.50
DEFAULT_SEQ_LEN = 4096
DEFAULT_INPUT_OUTPUT_RATIO = 3.0


@dataclass(frozen=True)
class HardwareCostMeta:
    """Published/approximate cloud pricing, power (TDP), and source citations."""

    key: str
    cloud_usd_per_hr: float
    cloud_usd_range: tuple[float, float]
    pricing_tier_note: str
    pricing_source_url: str
    pricing_source_date: str
    tdp_watts: float
    tdp_is_approximate: bool
    tdp_source_url: str
    tdp_source_date: str
    spec_source_url: str
    spec_source_date: str
    int8_tops: float | None = None
    notes: str = ""


@dataclass(frozen=True)
class TokenCostResult:
    """Output of the analytical $/1M-token and energy cost model (not measured)."""

    input_usd_per_1m: float
    output_usd_per_1m: float
    blended_usd_per_1m: float
    energy_j_per_output_token: float
    energy_j_per_input_token: float
    prefill_tok_s: float
    decode_tok_s: float
    fits_in_hbm: bool
    requires_offload: bool
    simulation_tag: str = SIMULATION_TAG
    hardware: str = ""
    model: str = ""
    precision: str = ""
    compute_precision_used: str = ""
    native_compute_supported: bool = True
    batch_size: int = 1
    seq_len: int = DEFAULT_SEQ_LEN
    mla_ratio: float = 1.0
    spec_speedup: float = 1.0
    prefix_hit_rate: float = 0.0
    utilization: float = DEFAULT_UTILIZATION
    input_output_ratio: float = DEFAULT_INPUT_OUTPUT_RATIO
    cloud_usd_per_hr: float = 0.0
    tdp_watts: float = 0.0
    offload_tier: str = "hbm_only"
    total_mem_gb: float = 0.0
    kv_cache_gb: float = 0.0
    prefill_regime: str = "compute_bound"
    decode_regime: str = "memory_bound"
    ttft_ms: float = 0.0
    tpot_ms: float = 0.0


# Additional accelerators extending hw_sim.HARDWARE_PRESETS (read-only reuse).
# Host RAM/NVMe figures for PCIe GPUs represent typical single-GPU cloud VM allocations.
ADDITIONAL_HARDWARE_PRESETS: dict[str, HardwareSpec] = {
    "rtx_a6000_48gb": HardwareSpec(
        key="rtx_a6000_48gb",
        label="NVIDIA RTX A6000 (48 GB)",
        hbm_capacity_gb=48.0,
        hbm_bw_gbs=768.0,
        ram_capacity_gb=128.0,
        ram_bw_gbs=80.0,
        nvme_bw_gbs=7.0,
        bf16_tflops=154.8,
        fp8_tflops=None,
        fp4_tflops=None,
        interconnect_gbs=56.25,
        interconnect_bi_gbs=112.5,
        is_unified_memory=False,
        notes=(
            "NVIDIA Ampere workstation GPU: 48 GB GDDR6 ECC @ 768 GB/s, "
            "154.8 TFLOPS dense BF16/FP16 (309.7 sparse), 309.7 TOPS INT8, "
            "no native FP8/FP4; optional 2-way NVLink bridge 112.5 GB/s bidi "
            "(PCIe Gen4 x16 ~32 GB/s uni without bridge)."
        ),
    ),
    "nvidia_l4_24gb": HardwareSpec(
        key="nvidia_l4_24gb",
        label="NVIDIA L4 (24 GB)",
        hbm_capacity_gb=24.0,
        hbm_bw_gbs=300.0,
        ram_capacity_gb=64.0,
        ram_bw_gbs=80.0,
        nvme_bw_gbs=7.0,
        bf16_tflops=121.0,
        fp8_tflops=242.5,
        fp4_tflops=None,
        interconnect_gbs=16.0,
        interconnect_bi_gbs=32.0,
        is_unified_memory=False,
        notes=(
            "NVIDIA Ada Lovelace inference GPU: 24 GB GDDR6 @ 300 GB/s, "
            "121 TFLOPS dense BF16/FP16 (242 sparse), 242.5 TFLOPS dense FP8 "
            "(485 sparse), 72 W TDP, PCIe Gen4 x8."
        ),
    ),
    "nvidia_t4_16gb": HardwareSpec(
        key="nvidia_t4_16gb",
        label="NVIDIA T4 (16 GB)",
        hbm_capacity_gb=16.0,
        hbm_bw_gbs=300.0,
        ram_capacity_gb=64.0,
        ram_bw_gbs=50.0,
        nvme_bw_gbs=3.5,
        bf16_tflops=65.0,
        fp8_tflops=None,
        fp4_tflops=None,
        interconnect_gbs=16.0,
        interconnect_bi_gbs=32.0,
        is_unified_memory=False,
        notes=(
            "NVIDIA Turing inference GPU: 16 GB GDDR6 @ 300 GB/s (official datasheet; "
            "some third-party sites misquote 320 GB/s). 65 TFLOPS mixed-precision FP16 "
            "Tensor Core mapped to bf16_tflops slot (no native BF16 or FP8); "
            "130 TOPS INT8 / 260 TOPS INT4, 70 W TDP, PCIe Gen3 x16."
        ),
    ),
    "tpu_v5e": HardwareSpec(
        key="tpu_v5e",
        label="Google Cloud TPU v5e (1 chip)",
        hbm_capacity_gb=16.0,
        hbm_bw_gbs=819.0,
        ram_capacity_gb=64.0,
        ram_bw_gbs=32.0,
        nvme_bw_gbs=3.0,
        bf16_tflops=197.0,
        fp8_tflops=None,
        fp4_tflops=None,
        interconnect_gbs=200.0,
        interconnect_bi_gbs=400.0,
        is_unified_memory=False,
        notes=(
            "Google Cloud TPU v5e per chip: 16 GiB HBM @ 819 GB/s, 197 TFLOPS BF16, "
            "393 TOPS INT8 (no native FP8 published; fp8 falls back to BF16 compute in hw_sim), "
            "400 GB/s bidi ICI; 512 GiB host DRAM per 8-chip host (64 GiB/chip)."
        ),
    ),
    "tpu_v6e": HardwareSpec(
        key="tpu_v6e",
        label="Google Cloud TPU v6e Trillium (1 chip)",
        hbm_capacity_gb=32.0,
        hbm_bw_gbs=1638.0,
        ram_capacity_gb=192.0,
        ram_bw_gbs=64.0,
        nvme_bw_gbs=6.0,
        bf16_tflops=918.0,
        fp8_tflops=None,
        fp4_tflops=None,
        interconnect_gbs=400.0,
        interconnect_bi_gbs=800.0,
        is_unified_memory=False,
        notes=(
            "Google Cloud TPU v6e (Trillium) per chip: 32 GB physical HBM (31.25 GiB allocatable) "
            "@ 1638 GB/s, 918 TFLOPS BF16, 1836 TOPS INT8 (no native FP8 published; fp8 falls back "
            "to BF16 compute in hw_sim), 800 GB/s bidi ICI; 1536 GiB host DRAM per 8-chip host (192 GiB/chip)."
        ),
    ),
}

COST_HARDWARE_PRESETS: dict[str, HardwareSpec] = {
    **HARDWARE_PRESETS,
    **ADDITIONAL_HARDWARE_PRESETS,
}

# All pricing and TDP citations verified via web search on 2026-12-24.
HARDWARE_COST_META: dict[str, HardwareCostMeta] = {
    "gb200_nvl72_gpu": HardwareCostMeta(
        key="gb200_nvl72_gpu",
        cloud_usd_per_hr=6.69,
        cloud_usd_range=(3.50, 16.11),
        pricing_tier_note=(
            "Representative Lambda B200 SXM6 on-demand ($6.69-$6.99/GPU-hr). "
            "Broader B200 range: $3.50-$14.38 across 15 providers (cloud-gpus.com) and "
            "$5.99-$16.11 (Thunder Compute). Full GB200 NVL72 racks command higher rates "
            "($10.50-$27.00/GPU-hr on-demand reported by gpusmith)."
        ),
        pricing_source_url="https://gpusmith.com/articles/en/nvidia-data-center-gpu-pricing-guide",
        pricing_source_date="2026-07-14",
        tdp_watts=1000.0,
        tdp_is_approximate=True,
        tdp_source_url="https://www.thundercompute.com/blog/nvidia-h200-pricing",
        tdp_source_date="2026-12-18",
        spec_source_url="https://gpusmith.com/articles/en/nvidia-data-center-gpu-pricing-guide",
        spec_source_date="2026-07-14",
        notes=(
            "1000 W is approx. B200 SXM GPU TDP; GB200 NVL72 rack envelope is 120-130 kW "
            "per 72 GPUs (~1667-1806 W/GPU incl. Grace CPU, NVLink switches, and cooling)."
        ),
    ),
    "mi355x": HardwareCostMeta(
        key="mi355x",
        cloud_usd_per_hr=5.99,
        cloud_usd_range=(3.56, 8.60),
        pricing_tier_note=(
            "Daytona on-demand rate ($5.99/GPU-hr, Coloprice Dec 11, 2026). "
            "Market range spans $3.56/hr floor (ComputePrices 6-provider index), "
            "$4.50/hr DigitalOcean, to $8.60/hr Oracle Cloud on-demand."
        ),
        pricing_source_url="https://coloprice.com/gpu/",
        pricing_source_date="2026-12-11",
        tdp_watts=1400.0,
        tdp_is_approximate=False,
        tdp_source_url=(
            "https://www.dell.com/en-us/infohub/articles/"
            "the-tco-titan-mi355x-vs-mi300x-on-dell-poweredge-tm-servers-with-amd-instinct-tm-gpus"
        ),
        tdp_source_date="2026-10-20",
        spec_source_url="https://computeprices.com/providers/oracle/gpus/mi355x",
        spec_source_date="2026-12-20",
        notes=(
            "Dell measured 943-1256 W/GPU runtime power at FP8 production concurrency "
            "on an 8x MI355X PowerEdge node vs. 1400 W nameplate TDP."
        ),
    ),
    "h200": HardwareCostMeta(
        key="h200",
        cloud_usd_per_hr=4.39,
        cloud_usd_range=(3.82, 10.85),
        pricing_tier_note=(
            "Representative RunPod on-demand ($4.31-$4.39/GPU-hr, Jarvislabs survey). "
            "Neoclouds run $3.99-$5.40/hr (Hyperbolic $3.99, Nebius $4.50, Jarvislabs $4.59); "
            "hyperscalers run $7.91-$10.85/hr (AWS p5en $7.91, Azure ND96isr ~$10.60)."
        ),
        pricing_source_url="https://jarvislabs.ai/blog/h200-price",
        pricing_source_date="2026-10",
        tdp_watts=700.0,
        tdp_is_approximate=False,
        tdp_source_url="https://www.thundercompute.com/blog/nvidia-h200-pricing",
        tdp_source_date="2026-12-18",
        spec_source_url="https://www.thundercompute.com/blog/nvidia-h200-pricing",
        spec_source_date="2026-12-18",
        notes="H200 SXM 700 W TDP (PCIe H200 NVL variant is 600 W).",
    ),
    "m4_max_128gb": HardwareCostMeta(
        key="m4_max_128gb",
        cloud_usd_per_hr=471.0 / 730.0,
        cloud_usd_range=(400.0 / 730.0, 4563.0 / 730.0),
        pricing_tier_note=(
            "Dedicated monthly Mac Studio M4 Max 128 GB hosting amortized over 730 hr/mo: "
            "Macyou $471/mo (~$0.645/hr; alternative $400/mo annual/promo tier ~$0.548/hr). "
            "Upper bound is AWS EC2 Mac M4 Max 128 GB ($4,563/mo = ~$6.25/hr, 24-hr min). "
            "Purchase price for local ownership: $1,999-$5,999 (compute-market.com)."
        ),
        pricing_source_url="https://macyou.co/blog/aws-ec2-mac-pricing-explained",
        pricing_source_date="2026-09-10",
        tdp_watts=92.0,
        tdp_is_approximate=True,
        tdp_source_url="https://www.madebyagents.com/hardware/apple-m4-max-40-core-gpu",
        tdp_source_date="2026-12-24",
        spec_source_url="https://www.madebyagents.com/hardware/apple-m4-max-40-core-gpu",
        spec_source_date="2026-12-24",
        int8_tops=38.0,
        notes=(
            "92 W approx. SoC peak TDP (Apple does not publish official TDP). "
            "38 TOPS INT8 is the 16-core Neural Engine rating; LLM decode runs primarily on GPU."
        ),
    ),
    "consumer_rtx_12gb_nvme": HardwareCostMeta(
        key="consumer_rtx_12gb_nvme",
        cloud_usd_per_hr=0.1237,
        cloud_usd_range=(0.0956, 0.2215),
        pricing_tier_note=(
            "Vast.ai community host listing for RTX 4070 12 GB ($0.0956-$0.2215/hr; "
            "$0.1237/hr mid-low listing on gpu-cli.sh). Does not represent enterprise SLA; "
            "local electricity-only cost at $0.15/kWh would be ~$0.03/hr (excl. CapEx)."
        ),
        pricing_source_url="https://gpu-cli.sh/rent/rtx_4070",
        pricing_source_date="2026-12-24",
        tdp_watts=200.0,
        tdp_is_approximate=False,
        tdp_source_url="https://gpu-cli.sh/rent/rtx_4070",
        tdp_source_date="2026-12-24",
        spec_source_url="https://gpu-cli.sh/rent/rtx_4070",
        spec_source_date="2026-12-24",
        notes="Proxy for RTX 4070-class 12 GB card (200 W TDP) + DDR5 + Gen4 NVMe.",
    ),
    "rtx_a6000_48gb": HardwareCostMeta(
        key="rtx_a6000_48gb",
        cloud_usd_per_hr=0.69,
        cloud_usd_range=(0.50, 1.89),
        pricing_tier_note=(
            "RunPod Secure Cloud on-demand ($0.69/hr, Dec 15, 2026). "
            "12-provider public on-demand range: $0.50-$1.89/hr, median $0.88/hr "
            "(amcompute.com, Dec 1, 2026); marketplace spot floors down to ~$0.33/hr."
        ),
        pricing_source_url="https://www.runpod.io/pricing",
        pricing_source_date="2026-12-15",
        tdp_watts=300.0,
        tdp_is_approximate=False,
        tdp_source_url=(
            "https://www.nvidia.com/content/dam/en-zz/Solutions/design-visualization/"
            "quadro-product-literature/proviz-print-nvidia-rtx-a6000-datasheet-us-nvidia-1454980-r9-web%20(1).pdf"
        ),
        tdp_source_date="2021-01",
        spec_source_url="https://quantacloud.net/compare/rtx-a6000-vs-rtx-5090",
        spec_source_date="2026-12-03",
        int8_tops=309.7,
        notes="Datasheet total board power 300 W; dense BF16/FP16 is 154.8 TFLOPS (309.7 sparse).",
    ),
    "nvidia_l4_24gb": HardwareCostMeta(
        key="nvidia_l4_24gb",
        cloud_usd_per_hr=0.707,
        cloud_usd_range=(0.39, 0.805),
        pricing_tier_note=(
            "GCP g2-standard-4 on-demand full VM (~$0.707/hr). Range spans RunPod Community "
            "Cloud ($0.39/hr), Jarvislabs ($0.44/hr), to AWS g6.xlarge ($0.805/hr)."
        ),
        pricing_source_url="https://www.spheron.network/blog/nvidia-l4-vs-l40s-cheapest-gpu-inference-2026/",
        pricing_source_date="2026-07-13",
        tdp_watts=72.0,
        tdp_is_approximate=False,
        tdp_source_url="https://lenovopress.lenovo.com/lp1717-thinksystem-nvidia-l4-24gb-pcie-gen4-passive-gpu",
        tdp_source_date="2026-12-24",
        spec_source_url="https://lenovopress.lenovo.com/lp1717-thinksystem-nvidia-l4-24gb-pcie-gen4-passive-gpu",
        spec_source_date="2026-12-24",
        int8_tops=242.5,
        notes="72 W passive single-slot card; dense FP8/INT8 242.5 TFLOPS/TOPS (485 sparse).",
    ),
    "nvidia_t4_16gb": HardwareCostMeta(
        key="nvidia_t4_16gb",
        cloud_usd_per_hr=0.526,
        cloud_usd_range=(0.35, 0.64),
        pricing_tier_note=(
            "AWS g4dn.xlarge full VM on-demand ($0.526/hr, Jul 31, 2026). "
            "GCP N1+T4 spans ~$0.35/hr GPU-only (Qovery), $0.39/hr n1-standard-1, "
            "to $0.54-$0.64/hr larger N1 shapes (Thunder Compute)."
        ),
        pricing_source_url=(
            "https://www.spheron.network/blog/nvidia-a10g-vs-t4-cheapest-gpu-for-small-model-inference-2026/"
        ),
        pricing_source_date="2026-07-31",
        tdp_watts=70.0,
        tdp_is_approximate=False,
        tdp_source_url="https://www.pny.com/nvidia-tesla-t4",
        tdp_source_date="2026-12-24",
        spec_source_url="https://www.pny.com/nvidia-tesla-t4",
        spec_source_date="2026-12-24",
        int8_tops=130.0,
        notes="70 W max power; Turing lacks native BF16/FP8 (65 TFLOPS FP16, 130 TOPS INT8).",
    ),
    "tpu_v5e": HardwareCostMeta(
        key="tpu_v5e",
        cloud_usd_per_hr=1.20,
        cloud_usd_range=(0.60, 1.20),
        pricing_tier_note=(
            "GCP on-demand list (~$1.20/chip-hr, includes host VM). "
            "Flex-start lowers cost to ~$0.60/chip-hr (dev.to GDE, Aug 2026)."
        ),
        pricing_source_url="https://www.thundercompute.com/blog/tpu-vs-gpu-for-ai",
        pricing_source_date="2026-12-24",
        tdp_watts=200.0,
        tdp_is_approximate=True,
        tdp_source_url=(
            "https://massedcompute.com/faq-answers/"
            "?question=What%20is%20the%20power%20efficiency%20of%20Google's%20TPUs%20in%20terms%20of%20FLOPS%20per%20watt?"
        ),
        tdp_source_date="2026-12-24",
        spec_source_url="https://docs.cloud.google.com/tpu/docs/v5e",
        spec_source_date="2026-12-17",
        int8_tops=393.0,
        notes=(
            "APPROXIMATE TDP: Google does not publish official per-chip TDP for TPU v5e; "
            "secondary sources estimate ~197-200 W/chip. Peak 8-bit spec is 393 TOPS INT8, not FP8."
        ),
    ),
    "tpu_v6e": HardwareCostMeta(
        key="tpu_v6e",
        cloud_usd_per_hr=2.70,
        cloud_usd_range=(1.22, 3.24),
        pricing_tier_note=(
            "GCP us-east1 on-demand list ($2.70/chip-hr, includes host VM; Safeguard.sh Oct 25, 2026). "
            "Range spans 3-yr CUD ($1.22), flex-start ($1.35), 1-yr CUD ($1.89), to $3.24 on-demand."
        ),
        pricing_source_url=(
            "https://safeguard.sh/resources/blog/"
            "how-to-estimate-ai-training-and-inference-cost-for-any-model-and-chip-formulas-and-a-python-calculator"
        ),
        pricing_source_date="2026-10-25",
        tdp_watts=300.0,
        tdp_is_approximate=True,
        tdp_source_url="https://www.thundercompute.com/blog/tpu-vs-gpu-for-ai",
        tdp_source_date="2026-12-24",
        spec_source_url="https://docs.cloud.google.com/tpu/docs/v6e",
        spec_source_date="2026-12-18",
        int8_tops=1836.0,
        notes=(
            "APPROXIMATE TDP: Google does not publish official per-chip TDP for TPU v6e; "
            "Thunder Compute cites ~300 W/chip. Peak 8-bit spec is 1836 TOPS INT8, not FP8. "
            "Usable HBM is 31.25 GiB out of 32 GB physical."
        ),
    ),
}


def _resolve_hw_and_meta(hardware: HardwareSpec | str) -> tuple[HardwareSpec, HardwareCostMeta]:
    if isinstance(hardware, HardwareSpec):
        if hardware.key not in HARDWARE_COST_META:
            raise KeyError(
                f"No cost metadata for hardware {hardware.key!r}. "
                f"Pass cloud_usd_per_hr and tdp_watts via a known key in {sorted(HARDWARE_COST_META)}."
            )
        return hardware, HARDWARE_COST_META[hardware.key]
    if hardware in COST_HARDWARE_PRESETS:
        return COST_HARDWARE_PRESETS[hardware], HARDWARE_COST_META[hardware]
    raise KeyError(
        f"Unknown hardware preset {hardware!r}. Available: {sorted(COST_HARDWARE_PRESETS)}"
    )


def _resolve_model(model: ModelSpec | str) -> ModelSpec:
    if isinstance(model, ModelSpec):
        return model
    if model in MODEL_PRESETS:
        return MODEL_PRESETS[model]
    raise KeyError(f"Unknown model preset {model!r}. Available: {sorted(MODEL_PRESETS)}")


def estimate_token_cost(
    hardware: HardwareSpec | str,
    model: ModelSpec | str,
    precision: Precision = "fp8",
    batch_size: int = 16,
    seq_len: int = DEFAULT_SEQ_LEN,
    mla_ratio: float = 1.0,
    spec_speedup: float = 1.0,
    prefix_hit_rate: float = 0.0,
    utilization: float = DEFAULT_UTILIZATION,
    cloud_usd_per_hr: float | None = None,
    input_output_ratio: float = DEFAULT_INPUT_OUTPUT_RATIO,
    tdp_watts: float | None = None,
    disagg_pd: bool = False,
    expert_offload_fast_hit: float = 1.0,
) -> TokenCostResult:
    """Estimate $/1M tokens and J/token analytically (NOT a hardware measurement).

    Args:
        hardware: ``HardwareSpec`` or key in ``COST_HARDWARE_PRESETS``.
        model: ``ModelSpec`` or key in ``MODEL_PRESETS``.
        precision: ``"bf16"``, ``"fp8"``, or ``"fp4"``.
        batch_size: Concurrent decode/prefill batch size (>= 1).
        seq_len: Prompt / context sequence length in tokens (>= 1).
        mla_ratio: KV-cache compression divisor (> 0).
        spec_speedup: Speculative decoding decode throughput multiplier (> 0).
        prefix_hit_rate: Fraction of input prompt tokens served from prefix cache
            in ``[0.0, 1.0]``. Scales uncached prefill compute, input $/1M, and
            input J/token by ``(1 - prefix_hit_rate)``; decode still reads the
            full ``seq_len`` KV cache.
        utilization: Sustained duty-cycle / serving utilization factor in ``(0, 1]``
            applied on top of ``hw_sim`` kernel efficiencies (0.60 compute, 0.80 memory).
        cloud_usd_per_hr: Optional override for hourly accelerator rental cost (> 0).
        input_output_ratio: Input-to-output token ratio for ``blended_usd_per_1m``
            (default ``3.0``, i.e. 75% input / 25% output; >= 0).
        tdp_watts: Optional override for accelerator power envelope in watts (> 0).
        disagg_pd: Passthrough to ``hw_sim.estimate_roofline``.
        expert_offload_fast_hit: Passthrough to ``hw_sim.estimate_roofline``.
    """
    hw_spec, meta = _resolve_hw_and_meta(hardware)
    model_spec = _resolve_model(model)

    if not (0.0 <= prefix_hit_rate <= 1.0):
        raise ValueError(f"prefix_hit_rate must be in [0, 1], got {prefix_hit_rate}")
    if not (0.0 < utilization <= 1.0):
        raise ValueError(f"utilization must be in (0, 1], got {utilization}")
    if input_output_ratio < 0.0:
        raise ValueError(f"input_output_ratio must be >= 0, got {input_output_ratio}")

    hourly_usd = meta.cloud_usd_per_hr if cloud_usd_per_hr is None else float(cloud_usd_per_hr)
    watts = meta.tdp_watts if tdp_watts is None else float(tdp_watts)
    if hourly_usd <= 0.0 or not math.isfinite(hourly_usd):
        raise ValueError(f"cloud_usd_per_hr must be finite and > 0, got {hourly_usd}")
    if watts <= 0.0 or not math.isfinite(watts):
        raise ValueError(f"tdp_watts must be finite and > 0, got {watts}")

    rf = estimate_roofline(
        model=model_spec,
        hw=hw_spec,
        precision=precision,
        batch_size=batch_size,
        seq_len=seq_len,
        mla_ratio=mla_ratio,
        spec_speedup=spec_speedup,
        disagg_pd=disagg_pd,
        expert_offload_fast_hit=expert_offload_fast_hit,
    )

    # Sustained throughput after billing duty cycle / serving utilization.
    raw_prefill_tok_s = (batch_size * seq_len) / (rf.ttft_ms / 1000.0)
    prefill_tok_s = raw_prefill_tok_s * utilization
    decode_tok_s = rf.decode_tok_s * utilization

    usd_per_sec = hourly_usd / 3600.0
    uncached_fraction = 1.0 - prefix_hit_rate

    raw_input_usd_per_1m = (usd_per_sec * 1e6) / prefill_tok_s
    input_usd_per_1m = raw_input_usd_per_1m * uncached_fraction
    output_usd_per_1m = (usd_per_sec * 1e6) / decode_tok_s

    w_in = input_output_ratio / (input_output_ratio + 1.0)
    w_out = 1.0 / (input_output_ratio + 1.0)
    blended_usd_per_1m = w_in * input_usd_per_1m + w_out * output_usd_per_1m

    # Conservative TDP-envelope energy per token (J/token = W / (tok/s)).
    energy_j_per_input_token = (watts / prefill_tok_s) * uncached_fraction
    energy_j_per_output_token = watts / decode_tok_s

    return TokenCostResult(
        input_usd_per_1m=input_usd_per_1m,
        output_usd_per_1m=output_usd_per_1m,
        blended_usd_per_1m=blended_usd_per_1m,
        energy_j_per_output_token=energy_j_per_output_token,
        energy_j_per_input_token=energy_j_per_input_token,
        prefill_tok_s=prefill_tok_s,
        decode_tok_s=decode_tok_s,
        fits_in_hbm=rf.fits_in_hbm,
        requires_offload=rf.requires_offload,
        simulation_tag=SIMULATION_TAG,
        hardware=hw_spec.key,
        model=model_spec.key,
        precision=precision,
        compute_precision_used=rf.compute_precision_used,
        native_compute_supported=rf.native_compute_supported,
        batch_size=batch_size,
        seq_len=seq_len,
        mla_ratio=mla_ratio,
        spec_speedup=spec_speedup,
        prefix_hit_rate=prefix_hit_rate,
        utilization=utilization,
        input_output_ratio=input_output_ratio,
        cloud_usd_per_hr=hourly_usd,
        tdp_watts=watts,
        offload_tier=rf.offload_tier,
        total_mem_gb=rf.total_mem_gb,
        kv_cache_gb=rf.kv_cache_gb,
        prefill_regime=rf.prefill_regime,
        decode_regime=rf.decode_regime,
        ttft_ms=rf.ttft_ms,
        tpot_ms=rf.tpot_ms,
    )


def _round_sig(val: float, digits: int = 6) -> float:
    if val == 0.0:
        return 0.0
    return float(f"{val:.{digits}g}")


def build_export_payload(
    hw_keys: Sequence[str] | None = None,
    model_keys: Sequence[str] | None = None,
    precisions: Sequence[Precision] = ("bf16", "fp8", "fp4"),
    batch_sizes: Sequence[int] = (1, 8, 32, 128),
    spec_speedups: Sequence[float] = (1.0, 2.0, 3.0),
    prefix_hit_rates: Sequence[float] = (0.0, 0.5, 0.9),
    seq_len: int = DEFAULT_SEQ_LEN,
    utilization: float = DEFAULT_UTILIZATION,
    input_output_ratio: float = DEFAULT_INPUT_OUTPUT_RATIO,
) -> dict[str, Any]:
    """Build a self-contained JSON-serializable payload for interactive cost exploration."""
    selected_hw = list(hw_keys) if hw_keys is not None else list(COST_HARDWARE_PRESETS.keys())
    selected_models = list(model_keys) if model_keys is not None else list(MODEL_PRESETS.keys())

    hardware_list: list[dict[str, Any]] = []
    for key in selected_hw:
        spec, meta = _resolve_hw_and_meta(key)
        spec_dict = asdict(spec)
        hardware_list.append(
            {
                **spec_dict,
                "from_hw_sim": key in HARDWARE_PRESETS,
                "cloud_usd_per_hr": round(meta.cloud_usd_per_hr, 4),
                "cloud_usd_range": [round(meta.cloud_usd_range[0], 4), round(meta.cloud_usd_range[1], 4)],
                "pricing_tier_note": meta.pricing_tier_note,
                "tdp_watts": meta.tdp_watts,
                "tdp_is_approximate": meta.tdp_is_approximate,
                "int8_tops": meta.int8_tops,
                "sources": {
                    "pricing_url": meta.pricing_source_url,
                    "pricing_date": meta.pricing_source_date,
                    "tdp_url": meta.tdp_source_url,
                    "tdp_date": meta.tdp_source_date,
                    "spec_url": meta.spec_source_url,
                    "spec_date": meta.spec_source_date,
                },
                "cost_notes": meta.notes,
            }
        )

    models_list: list[dict[str, Any]] = [
        asdict(_resolve_model(key)) for key in selected_models
    ]

    grid: list[dict[str, Any]] = []
    for hw_key in selected_hw:
        for model_key in selected_models:
            mla_ratio = MODEL_PRESETS[model_key].default_mla_ratio
            for prec in precisions:
                for bs in batch_sizes:
                    for sp in spec_speedups:
                        for phr in prefix_hit_rates:
                            res = estimate_token_cost(
                                hardware=hw_key,
                                model=model_key,
                                precision=prec,
                                batch_size=bs,
                                seq_len=seq_len,
                                mla_ratio=mla_ratio,
                                spec_speedup=sp,
                                prefix_hit_rate=phr,
                                utilization=utilization,
                                input_output_ratio=input_output_ratio,
                            )
                            grid.append(
                                {
                                    "hw": hw_key,
                                    "m": model_key,
                                    "p": prec,
                                    "b": bs,
                                    "sp": sp,
                                    "ph": phr,
                                    "in_usd": _round_sig(res.input_usd_per_1m),
                                    "out_usd": _round_sig(res.output_usd_per_1m),
                                    "bl_usd": _round_sig(res.blended_usd_per_1m),
                                    "j_in": _round_sig(res.energy_j_per_input_token),
                                    "j_out": _round_sig(res.energy_j_per_output_token),
                                    "p_tps": _round_sig(res.prefill_tok_s),
                                    "d_tps": _round_sig(res.decode_tok_s),
                                    "fit": res.fits_in_hbm,
                                    "off": res.requires_offload,
                                    "tier": res.offload_tier,
                                    "cp": res.compute_precision_used,
                                }
                            )

    return {
        "schema_version": "1.0.0",
        "simulation_tag": SIMULATION_TAG,
        "disclaimer": (
            "Analytical simulation, not hardware measurement. Derived from published or "
            "approximate hardware specs, cloud pricing snapshots, and first-order roofline models."
        ),
        "generated_date": PRICING_SNAPSHOT_DATE,
        "constants": {
            "compute_efficiency": COMPUTE_EFFICIENCY,
            "memory_efficiency": MEMORY_EFFICIENCY,
            "weight_bytes_per_param": dict(WEIGHT_BYTES_PER_PARAM),
            "kv_bytes_per_elem": dict(KV_BYTES_PER_ELEM),
            "default_seq_len": seq_len,
            "default_utilization": utilization,
            "default_input_output_ratio": input_output_ratio,
            "prefill_contention_cap": 1.6,
            "prefill_contention_slope": 0.015,
            "decode_contention_cap": 2.5,
            "decode_contention_slope": 0.03,
        },
        "formulas": {
            "weights_gb": "total_params_b * weight_bytes_per_param[precision]",
            "kv_cache_gb": "(batch_size * seq_len * 2 * n_layers * n_kv_heads * head_dim * kv_bytes_per_elem[precision] / mla_ratio) / 1e9",
            "effective_tflops": "peak_tflops_for_supported_precision * compute_efficiency",
            "effective_bw_gbs": "harmonic_tiered_bw_gbs * memory_efficiency",
            "prefill_flops": "2 * active_params_b * 1e9 * (batch_size * seq_len) + 2 * n_layers * batch_size * seq_len^2 * d_model",
            "prefill_bytes": "((weights_gb if is_moe and batch_size * seq_len >= 128 else active_weights_gb) + kv_cache_gb) * 1e9",
            "decode_flops": "2 * active_params_b * 1e9 * batch_size + 2 * n_layers * batch_size * seq_len * d_model",
            "decode_bytes": "(active_weights_gb + kv_cache_gb) * 1e9",
            "ttft_ms": "max(prefill_flops / (effective_tflops * 1e12), prefill_bytes / (effective_bw_gbs * 1e9)) * min(1.6, 1 + 0.015 * (batch_size - 1)) * 1000",
            "tpot_ms": "max(decode_flops / (effective_tflops * 1e12), decode_bytes / (effective_bw_gbs * 1e9)) * min(2.5, 1 + 0.03 * (batch_size - 1)) * 1000 / spec_speedup",
            "prefill_tok_s": "(batch_size * seq_len) / (ttft_ms / 1000) * utilization",
            "decode_tok_s": "(batch_size * 1000 / tpot_ms) * utilization",
            "input_usd_per_1m": "(cloud_usd_per_hr / 3600) * 1e6 / prefill_tok_s * (1 - prefix_hit_rate)",
            "output_usd_per_1m": "(cloud_usd_per_hr / 3600) * 1e6 / decode_tok_s",
            "blended_usd_per_1m": "(r / (r + 1)) * input_usd_per_1m + (1 / (r + 1)) * output_usd_per_1m, where r = input_output_ratio",
            "energy_j_per_input_token": "(tdp_watts / prefill_tok_s) * (1 - prefix_hit_rate)",
            "energy_j_per_output_token": "tdp_watts / decode_tok_s",
            "note_prefix_hit_rate": "Skips prompt prefill compute/cost/energy only; decode still attends over full seq_len KV cache. Zero lookup/reload overhead assumed (lower bound at high hit rates).",
            "note_utilization": "Serving duty-cycle multiplier applied on top of hw_sim kernel efficiency factors (0.60 compute, 0.80 memory).",
        },
        "grid_legend": {
            "hw": "hardware key",
            "m": "model key (uses model.default_mla_ratio)",
            "p": "precision",
            "b": "batch_size",
            "sp": "spec_speedup",
            "ph": "prefix_hit_rate",
            "in_usd": "input_usd_per_1m",
            "out_usd": "output_usd_per_1m",
            "bl_usd": "blended_usd_per_1m (3:1 in:out)",
            "j_in": "energy_j_per_input_token",
            "j_out": "energy_j_per_output_token",
            "p_tps": "prefill_tok_s",
            "d_tps": "decode_tok_s",
            "fit": "fits_in_hbm",
            "off": "requires_offload",
            "tier": "offload_tier",
            "cp": "compute_precision_used",
        },
        "grid_axes": {
            "hardware": selected_hw,
            "model": selected_models,
            "precision": list(precisions),
            "batch_size": list(batch_sizes),
            "spec_speedup": list(spec_speedups),
            "prefix_hit_rate": list(prefix_hit_rates),
        },
        "hardware": hardware_list,
        "models": models_list,
        "grid": grid,
    }


def export_json(path: str | Path, **kwargs: Any) -> Path:
    """Write the self-contained Cost-per-token Explorer JSON payload to ``path``."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = build_export_payload(**kwargs)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return out_path


def _fmt_usd(val: float) -> str:
    if val >= 100.0:
        return f"${val:,.1f}"
    if val >= 1.0:
        return f"${val:.3f}"
    return f"${val:.4f}"


def _fmt_j(val: float) -> str:
    if val >= 10.0:
        return f"{val:.2f}"
    if val >= 0.1:
        return f"{val:.3f}"
    return f"{val:.4f}"


def run_benchmark() -> str:
    """Return markdown tables comparing $/1M tokens and J/token across hardware, quant, and prefix hit."""
    try:
        import torch

        torch.set_num_threads(1)
    except ImportError:
        pass

    lines: list[str] = [
        "# Analytical Cost-per-Token Benchmark",
        "",
        "> **Disclaimer:** Analytical simulation, not hardware measurement. "
        "Assumes `hw_sim` kernel efficiencies (60% compute, 80% memory) × "
        f"`utilization={DEFAULT_UTILIZATION:.2f}` serving duty cycle, "
        f"`seq_len={DEFAULT_SEQ_LEN}`, `input:output = {DEFAULT_INPUT_OUTPUT_RATIO:.0f}:1`, "
        "and TDP nameplate power envelopes (see code docstrings for cited pricing/TDP URLs).",
        "",
        "## 1. Hardware Sweep — Qwen3 32B (FP4, B=32, L=4096, 0% prefix hit)",
        "",
        "| Hardware | $/hr | TDP (W) | Fit HBM | Tier | Pre tok/s | Dec tok/s | In $/1M | Out $/1M | Blend 3:1 $/1M | In J/tok | Out J/tok |",
        "|---|---:|---:|:---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for hw_key in COST_HARDWARE_PRESETS:
        meta = HARDWARE_COST_META[hw_key]
        r = estimate_token_cost(
            hardware=hw_key,
            model="qwen3_32b",
            precision="fp4",
            batch_size=32,
            seq_len=DEFAULT_SEQ_LEN,
        )
        tdp_txt = f"~{meta.tdp_watts:.0f}" if meta.tdp_is_approximate else f"{meta.tdp_watts:.0f}"
        fit_txt = "Yes" if r.fits_in_hbm else "No*"
        lines.append(
            f"| `{hw_key}` | ${r.cloud_usd_per_hr:.3f} | {tdp_txt} | {fit_txt} | `{r.offload_tier}` | "
            f"{r.prefill_tok_s:,.0f} | {r.decode_tok_s:,.1f} | {_fmt_usd(r.input_usd_per_1m)} | "
            f"{_fmt_usd(r.output_usd_per_1m)} | {_fmt_usd(r.blended_usd_per_1m)} | "
            f"{_fmt_j(r.energy_j_per_input_token)} | {_fmt_j(r.energy_j_per_output_token)} |"
        )

    lines.extend(
        [
            "",
            "## 2. Quantization Sweep — Llama-3 70B (B=32, L=4096, 0% prefix hit)",
            "",
            "| Hardware | Prec | Comp | Fit HBM | Pre tok/s | Dec tok/s | In $/1M | Out $/1M | Blend 3:1 $/1M | Out J/tok |",
            "|---|---|---|:---:|---:|---:|---:|---:|---:|---:|",
        ]
    )

    quant_hws = ("gb200_nvl72_gpu", "mi355x", "h200", "m4_max_128gb", "rtx_a6000_48gb", "tpu_v6e")
    for hw_key in quant_hws:
        for prec in ("bf16", "fp8", "fp4"):
            r = estimate_token_cost(
                hardware=hw_key,
                model="llama3_70b",
                precision=prec,
                batch_size=32,
                seq_len=DEFAULT_SEQ_LEN,
            )
            fit_txt = "Yes" if r.fits_in_hbm else "No*"
            comp_txt = r.compute_precision_used + ("" if r.native_compute_supported else " (fb)")
            lines.append(
                f"| `{hw_key}` | `{prec}` | `{comp_txt}` | {fit_txt} | "
                f"{r.prefill_tok_s:,.0f} | {r.decode_tok_s:,.1f} | {_fmt_usd(r.input_usd_per_1m)} | "
                f"{_fmt_usd(r.output_usd_per_1m)} | {_fmt_usd(r.blended_usd_per_1m)} | "
                f"{_fmt_j(r.energy_j_per_output_token)} |"
            )

    lines.extend(
        [
            "",
            "## 3. Prefix Hit Rate Sweep — Llama-3 70B (FP8, B=32, L=8192)",
            "",
            "| Hardware | Prefix Hit | In $/1M | Out $/1M | Blend 3:1 $/1M | In J/tok | Out J/tok |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )

    for hw_key in ("gb200_nvl72_gpu", "mi355x", "h200"):
        for phr in (0.0, 0.50, 0.80, 0.90, 0.95):
            r = estimate_token_cost(
                hardware=hw_key,
                model="llama3_70b",
                precision="fp8",
                batch_size=32,
                seq_len=8192,
                prefix_hit_rate=phr,
            )
            lines.append(
                f"| `{hw_key}` | {phr * 100:.0f}% | {_fmt_usd(r.input_usd_per_1m)} | "
                f"{_fmt_usd(r.output_usd_per_1m)} | {_fmt_usd(r.blended_usd_per_1m)} | "
                f"{_fmt_j(r.energy_j_per_input_token)} | {_fmt_j(r.energy_j_per_output_token)} |"
            )

    lines.extend(
        [
            "",
            "## 4. Batch Size & Speculative Decoding — GB200 Llama-3 70B (FP8, L=4096)",
            "",
            "| Batch | Spec Speedup | Dec tok/s | TPOT (ms) | Out $/1M | Blend 3:1 $/1M | Out J/tok |",
            "|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )

    for bs in (1, 8, 32, 128):
        for sp in (1.0, 3.0):
            r = estimate_token_cost(
                hardware="gb200_nvl72_gpu",
                model="llama3_70b",
                precision="fp8",
                batch_size=bs,
                seq_len=DEFAULT_SEQ_LEN,
                spec_speedup=sp,
            )
            lines.append(
                f"| {bs} | {sp:.1f}x | {r.decode_tok_s:,.1f} | {r.tpot_ms:.2f} | "
                f"{_fmt_usd(r.output_usd_per_1m)} | {_fmt_usd(r.blended_usd_per_1m)} | "
                f"{_fmt_j(r.energy_j_per_output_token)} |"
            )

    lines.append("")
    lines.append("*Note: `No*` indicates weights + KV exceed HBM/VRAM capacity and trigger tiered offload in `hw_sim`.")
    return "\n".join(lines)


if __name__ == "__main__":
    print(run_benchmark())
