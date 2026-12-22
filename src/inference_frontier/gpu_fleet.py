"""Heterogeneous GPU Fleet Orchestrator, Dynamic P/D Planner, and vLLM AFD Simulator.

Models late-2026 datacenter inference orchestration across heterogeneous accelerator
fleets (NVIDIA GB200 NVL72, H100 SXM5, AMD Instinct MI350X ROCm, Google TPU v6e):
  1. NVIDIA Dynamo 1.0 / llm-d 1.0 SLO-aware dynamic Prefill/Decode pool rebalancing
     with live XID GPU fault injection and graceful in-flight draining.
  2. vLLM Attention-FFN Disaggregation (AFD, Jul–Dec 2026 / FastAFD arXiv:2611.07149)
     separating memory-bound Attention ranks from compute-bound MoE FFN ranks.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

import numpy as np

AcceleratorType = Literal["gb200_nvl72", "h100_sxm5", "mi350x_rocm", "tpu_v6e"]


@dataclass(frozen=True)
class AcceleratorProfile:
    """Hardware performance and cost specification for an accelerator node."""

    name: AcceleratorType
    hbm_gb: float
    hbm_bw_tbps: float
    prefill_tok_per_ms: float
    decode_tok_per_ms: float
    interconnect_gbps: float
    hourly_cost_usd: float


ACCELERATOR_CATALOG: dict[AcceleratorType, AcceleratorProfile] = {
    "gb200_nvl72": AcceleratorProfile(
        name="gb200_nvl72",
        hbm_gb=192.0,
        hbm_bw_tbps=8.0,
        prefill_tok_per_ms=115.0,
        decode_tok_per_ms=7.2,
        interconnect_gbps=900.0,
        hourly_cost_usd=9.50,
    ),
    "h100_sxm5": AcceleratorProfile(
        name="h100_sxm5",
        hbm_gb=80.0,
        hbm_bw_tbps=3.35,
        prefill_tok_per_ms=42.0,
        decode_tok_per_ms=2.4,
        interconnect_gbps=450.0,
        hourly_cost_usd=3.20,
    ),
    "mi350x_rocm": AcceleratorProfile(
        name="mi350x_rocm",
        hbm_gb=288.0,
        hbm_bw_tbps=8.0,
        prefill_tok_per_ms=72.0,
        decode_tok_per_ms=6.4,
        interconnect_gbps=400.0,
        hourly_cost_usd=4.80,
    ),
    "tpu_v6e": AcceleratorProfile(
        name="tpu_v6e",
        hbm_gb=32.0,
        hbm_bw_tbps=1.6,
        prefill_tok_per_ms=30.0,
        decode_tok_per_ms=1.6,
        interconnect_gbps=200.0,
        hourly_cost_usd=1.80,
    ),
}


@dataclass(frozen=True)
class FleetWindowDemand:
    """Workload demand over one control-loop window (e.g., 60 seconds)."""

    name: str
    arrival_rps: float
    mean_prompt_tokens: int
    mean_output_tokens: int
    prefix_hit_rate: float = 0.72
    inject_xid_faults: int = 0


@dataclass(frozen=True)
class FleetSimulationResult:
    """Aggregate SLO, throughput, elasticity, and cost metrics for a fleet policy."""

    policy: str
    total_gpus: int
    ttft_slo_attainment_pct: float
    tpot_slo_attainment_pct: float
    mean_ttft_ms: float
    mean_tpot_ms: float
    total_output_tokens: int
    cost_per_million_output_usd: float
    pool_rebalances: int
    faults_drained_cleanly: int
    dropped_requests: int


def default_mixed_fleet() -> list[AcceleratorProfile]:
    """8-node heterogeneous fleet mixing GB200, MI350X, H100, and TPU v6e."""
    return [
        ACCELERATOR_CATALOG["gb200_nvl72"],
        ACCELERATOR_CATALOG["gb200_nvl72"],
        ACCELERATOR_CATALOG["mi350x_rocm"],
        ACCELERATOR_CATALOG["mi350x_rocm"],
        ACCELERATOR_CATALOG["h100_sxm5"],
        ACCELERATOR_CATALOG["h100_sxm5"],
        ACCELERATOR_CATALOG["tpu_v6e"],
        ACCELERATOR_CATALOG["tpu_v6e"],
    ]


def default_shifting_workload() -> list[FleetWindowDemand]:
    """4-phase enterprise traffic shifting from long-prompt RAG to long-CoT reasoning."""
    return [
        FleetWindowDemand("RAG Prefill Burst", arrival_rps=28.0, mean_prompt_tokens=6144, mean_output_tokens=96, prefix_hit_rate=0.65),
        FleetWindowDemand("Agent Multi-Turn", arrival_rps=24.0, mean_prompt_tokens=3072, mean_output_tokens=220, prefix_hit_rate=0.82, inject_xid_faults=1),
        FleetWindowDemand("Reasoning CoT Burst", arrival_rps=16.0, mean_prompt_tokens=1024, mean_output_tokens=1024, prefix_hit_rate=0.75),
        FleetWindowDemand("Mixed Peak + Drain", arrival_rps=22.0, mean_prompt_tokens=4096, mean_output_tokens=384, prefix_hit_rate=0.78, inject_xid_faults=1),
    ]


def simulate_gpu_fleet(
    fleet: Sequence[AcceleratorProfile],
    windows: Sequence[FleetWindowDemand],
    *,
    mode: Literal["colocated_static", "disagg_static", "dynamo_llmd_elastic"] = "dynamo_llmd_elastic",
    ttft_slo_ms: float = 150.0,
    tpot_slo_ms: float = 28.0,
    window_duration_sec: float = 60.0,
) -> FleetSimulationResult:
    """Simulate heterogeneous GPU fleet serving under shifting workloads and XID faults.

    - ``colocated_static``: every node runs mixed prefill + decode (interference penalty).
    - ``disagg_static``: fixed 50/50 Prefill/Decode split with no dynamic rebalancing.
    - ``dynamo_llmd_elastic``: NVIDIA Dynamo / llm-d planner places compute-oriented
      nodes in Prefill and HBM-bandwidth-rich nodes (MI350X/GB200) in Decode, rebalances
      P/D ratio per window to meet TTFT/TPOT SLOs, and gracefully drains on XID faults.
    """
    if len(fleet) < 2:
        raise ValueError("fleet must contain at least 2 accelerators")
    if not windows:
        raise ValueError("windows must be non-empty")

    n_gpu = len(fleet)
    # Place compute-heavy/lower-BW-ratio nodes on the left (Prefill) and highest HBM-BW nodes on the right (Decode).
    ordered = sorted(fleet, key=lambda g: g.hbm_bw_tbps / max(g.prefill_tok_per_ms, 1e-6))
    hourly_fleet_cost = sum(g.hourly_cost_usd for g in ordered)

    p_count = max(1, n_gpu // 2)
    rebalances = 0
    faults_drained = 0
    dropped = 0

    ttft_samples: list[float] = []
    tpot_samples: list[float] = []
    ttft_ok = 0
    tpot_ok = 0
    total_reqs = 0
    total_out_tokens = 0

    def _estimate_pool_latencies(
        p_nodes: Sequence[AcceleratorProfile],
        d_nodes: Sequence[AcceleratorProfile],
        eff_prompt: float,
        prefill_dem: float,
        decode_dem: float,
        prompt_tokens: int,
    ) -> tuple[float, float]:
        cap_p = sum(g.prefill_tok_per_ms for g in p_nodes)
        cap_d = sum(g.decode_tok_per_ms for g in d_nodes)
        rho_p = min(0.96, prefill_dem / max(cap_p, 1e-6))
        rho_d = min(0.96, decode_dem / max(cap_d, 1e-6))
        avg_p = cap_p / len(p_nodes)
        avg_d_bw = sum(g.hbm_bw_tbps for g in d_nodes) / len(d_nodes)
        min_bw = min(g.interconnect_gbps for g in (*p_nodes, *d_nodes))
        rdma_ms = 0.25 + ((prompt_tokens * 0.04) / min_bw) * 8.0
        ttft = (eff_prompt / avg_p) * (1.0 + 0.55 * rho_p / (1.0 - rho_p)) + rdma_ms
        # Base decode step scales inversely with HBM bandwidth (e.g. ~11 ms at 8 TB/s) + smooth load factor
        base_tpot = 10.0 * (8.0 / max(avg_d_bw, 1.0)) ** 0.45
        tpot = base_tpot * (1.0 + 0.55 * rho_d / (1.0 - 0.7 * rho_d))
        return ttft, tpot

    for win in windows:
        n_reqs = max(1, int(round(win.arrival_rps * window_duration_sec)))
        total_reqs += n_reqs
        total_out_tokens += n_reqs * win.mean_output_tokens

        # Fault handling: quarantine faulty nodes (drain cleanly in elastic mode)
        faulty = min(win.inject_xid_faults, max(0, n_gpu - 2))
        healthy_nodes = ordered[faulty:] if faulty > 0 else ordered
        if faulty > 0:
            if mode == "dynamo_llmd_elastic":
                faults_drained += faulty
            else:
                dropped += int(max(1, round(win.arrival_rps * 0.8 * faulty)))

        eff_prompt = max(64.0, win.mean_prompt_tokens * (1.0 - win.prefix_hit_rate))
        prefill_demand_tok_ms = (win.arrival_rps * eff_prompt) / 1000.0
        decode_demand_tok_ms = (win.arrival_rps * win.mean_output_tokens) / 1000.0

        if mode == "colocated_static":
            cap_p = sum(g.prefill_tok_per_ms for g in healthy_nodes) * 0.62
            cap_d = sum(g.decode_tok_per_ms for g in healthy_nodes) * 0.68
            rho_p = min(0.96, prefill_demand_tok_ms / max(cap_p, 1e-6))
            rho_d = min(0.96, decode_demand_tok_ms / max(cap_d, 1e-6))
            avg_bw = sum(g.hbm_bw_tbps for g in healthy_nodes) / len(healthy_nodes)
            mean_ttft = (eff_prompt / (cap_p / len(healthy_nodes))) * (1.0 + 1.5 * rho_p / (1.0 - rho_p))
            base_tpot = 10.0 * (8.0 / max(avg_bw, 1.0)) ** 0.45
            # Colocated prefill-blocks-decode interference stalls TPOT
            mean_tpot = base_tpot * (1.0 + 1.2 * rho_d + 1.4 * rho_p)
        else:
            if mode == "dynamo_llmd_elastic":
                best_p = min(p_count, len(healthy_nodes) - 1)
                best_score = float("inf")
                for cand_p in range(1, len(healthy_nodes)):
                    est_ttft, est_tpot = _estimate_pool_latencies(
                        healthy_nodes[:cand_p],
                        healthy_nodes[cand_p:],
                        eff_prompt,
                        prefill_demand_tok_ms,
                        decode_demand_tok_ms,
                        win.mean_prompt_tokens,
                    )
                    slo_pen = max(0.0, est_ttft / ttft_slo_ms - 1.0) * 6.0 + max(0.0, est_tpot / tpot_slo_ms - 1.0) * 6.0
                    score = slo_pen + 0.5 * (est_ttft / ttft_slo_ms + est_tpot / tpot_slo_ms)
                    if score < best_score:
                        best_score = score
                        best_p = cand_p
                if best_p != p_count:
                    rebalances += 1
                    p_count = best_p
                cur_p = min(p_count, len(healthy_nodes) - 1)
            else:
                cur_p = max(1, min(len(healthy_nodes) - 1, n_gpu // 2))

            mean_ttft, mean_tpot = _estimate_pool_latencies(
                healthy_nodes[:cur_p],
                healthy_nodes[cur_p:],
                eff_prompt,
                prefill_demand_tok_ms,
                decode_demand_tok_ms,
                win.mean_prompt_tokens,
            )

        ttft_samples.append(mean_ttft)
        tpot_samples.append(mean_tpot)
        # Smooth attainment estimate using log-normal tail factor around window mean
        p_ttft_pass = float(np.clip(1.0 - max(0.0, (mean_ttft - 0.65 * ttft_slo_ms) / (0.75 * ttft_slo_ms)), 0.05, 1.0))
        p_tpot_pass = float(np.clip(1.0 - max(0.0, (mean_tpot - 0.65 * tpot_slo_ms) / (0.75 * tpot_slo_ms)), 0.05, 1.0))
        ttft_ok += int(round(n_reqs * p_ttft_pass))
        tpot_ok += int(round(n_reqs * p_tpot_pass))

    total_hours = (len(windows) * window_duration_sec) / 3600.0
    total_cost = hourly_fleet_cost * total_hours
    cost_per_m = (total_cost / max(total_out_tokens, 1)) * 1_000_000.0

    return FleetSimulationResult(
        policy=mode,
        total_gpus=n_gpu,
        ttft_slo_attainment_pct=(ttft_ok / max(total_reqs, 1)) * 100.0,
        tpot_slo_attainment_pct=(tpot_ok / max(total_reqs, 1)) * 100.0,
        mean_ttft_ms=float(np.mean(ttft_samples)),
        mean_tpot_ms=float(np.mean(tpot_samples)),
        total_output_tokens=total_out_tokens,
        cost_per_million_output_usd=cost_per_m,
        pool_rebalances=rebalances,
        faults_drained_cleanly=faults_drained,
        dropped_requests=dropped,
    )


@dataclass(frozen=True)
class AFDComparisonResult:
    """vLLM Attention-FFN Disaggregation (AFD) vs. colocated MoE serving benchmark."""

    context_len: int
    total_dies: int
    attn_dies: int
    ffn_dies: int
    colocated_tok_s_per_die: float
    afd_tok_s_per_die: float
    throughput_gain_pct: float
    colocated_hbm_util_pct: float
    afd_hbm_util_pct: float


def simulate_afd_vs_colocated(
    *,
    total_dies: int = 16,
    attn_dies: int = 10,
    context_len: int = 32768,
    batch_size: int = 128,
    kv_bytes_per_tok: int = 40960,
    die_hbm_gb: float = 80.0,
    die_hbm_bw_tbps: float = 3.35,
    die_tflops: float = 989.0,
    nvlink_bw_gbps: float = 900.0,
) -> AFDComparisonResult:
    """Model vLLM AFD Plugin (Attention-FFN Disaggregation) for large MoE decoding.

    Attention scales with context length and HBM bandwidth/capacity, while MoE FFN
    scales with active expert FLOPs and benefits from high batch aggregation across
    shared FFN dies (Jul–Dec 2026 vLLM AFD / FastAFD arXiv:2611.07149).
    """
    if not (1 <= attn_dies < total_dies):
        raise ValueError("attn_dies must be in [1, total_dies - 1]")
    ffn_dies = total_dies - attn_dies

    # Per-token memory read for attention (KV cache across context_len) & FFN FLOPs
    kv_per_req_gb = (context_len * kv_bytes_per_tok) / 1e9
    # Colocated: every die holds both full MoE expert shard (34 GB) and its slice of KV cache
    moe_weight_gb_colocated = 34.0
    max_batch_per_die_colo = max(1, int((die_hbm_gb * 0.88 - moe_weight_gb_colocated) / max(kv_per_req_gb, 1e-6)))
    eff_batch_colo = min(batch_size, max_batch_per_die_colo * total_dies)
    attn_time_colo_ms = ((eff_batch_colo / total_dies) * kv_per_req_gb / (die_hbm_bw_tbps * 1000.0)) * 1000.0
    ffn_time_colo_ms = 2.6 + (eff_batch_colo / total_dies) * 0.09
    colo_step_ms = attn_time_colo_ms + ffn_time_colo_ms
    colo_tok_s_per_die = (eff_batch_colo / (colo_step_ms / 1000.0)) / total_dies
    colo_hbm_util = min(98.0, ((moe_weight_gb_colocated + (eff_batch_colo / total_dies) * kv_per_req_gb) / die_hbm_gb) * 100.0)

    # AFD: Attention dies store ONLY lightweight attention weights (4 GB) -> ~2x KV batch capacity;
    # FFN dies aggregate full batch into compute-dense grouped GEMMs overlapped with NVLink activation xfer.
    attn_weight_gb = 4.0
    max_batch_per_attn = max(1, int((die_hbm_gb * 0.88 - attn_weight_gb) / max(kv_per_req_gb, 1e-6)))
    eff_batch_afd = min(batch_size * 2, max_batch_per_attn * attn_dies)
    attn_time_afd_ms = ((eff_batch_afd / attn_dies) * kv_per_req_gb / (die_hbm_bw_tbps * 1000.0)) * 1000.0
    # Activation transfer (batch * d_model=7168 * 2B * 2 ways) over NVLink/RDMA
    act_xfer_ms = ((eff_batch_afd * 7168 * 4) / (nvlink_bw_gbps * 1e9)) * 1000.0 + 0.18
    ffn_time_afd_ms = 1.9 + (eff_batch_afd / ffn_dies) * 0.065
    # Dual-microbatch pipelining overlaps attention, activation transport, and FFN
    afd_step_ms = max(attn_time_afd_ms, ffn_time_afd_ms) + 0.35 * act_xfer_ms
    afd_tok_s_per_die = (eff_batch_afd / (afd_step_ms / 1000.0)) / total_dies
    afd_hbm_util = min(98.0, ((attn_weight_gb + (eff_batch_afd / attn_dies) * kv_per_req_gb) / die_hbm_gb) * 100.0)

    gain_pct = ((afd_tok_s_per_die / max(colo_tok_s_per_die, 1e-9)) - 1.0) * 100.0
    return AFDComparisonResult(
        context_len=context_len,
        total_dies=total_dies,
        attn_dies=attn_dies,
        ffn_dies=ffn_dies,
        colocated_tok_s_per_die=colo_tok_s_per_die,
        afd_tok_s_per_die=afd_tok_s_per_die,
        throughput_gain_pct=gain_pct,
        colocated_hbm_util_pct=colo_hbm_util,
        afd_hbm_util_pct=afd_hbm_util,
    )
