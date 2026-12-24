"""Unit tests for Wave-2 analytical TP scaling, INT8 tier, and self-hosted TCO model."""

from __future__ import annotations

import math

import pytest
import torch

from inference_frontier.cost_model import (
    COST_HARDWARE_PRESETS,
    HARDWARE_COST_META,
    estimate_token_cost,
)
from inference_frontier.cost_model_tco import (
    ILLUSTRATIVE_CAPEX_PROFILES,
    INTERCONNECT_PROFILES,
    SIMULATION_TAG,
    SUPPORTED_TP_SIZES,
    TCO_SIMULATION_TAG,
    SelfHostedTcoConfig,
    estimate_self_hosted_tco,
    estimate_tp_token_cost,
    run_benchmark,
    sweep_tco_utilization,
    sweep_tp_scaling,
)
from inference_frontier.hw_sim import HARDWARE_PRESETS, MODEL_PRESETS, ModelSpec


@pytest.fixture(autouse=True)
def _single_thread_torch() -> None:
    torch.set_num_threads(1)


def test_presets_and_profiles_aligned_without_duplication() -> None:
    assert set(ILLUSTRATIVE_CAPEX_PROFILES.keys()) == set(COST_HARDWARE_PRESETS.keys())
    assert set(ILLUSTRATIVE_CAPEX_PROFILES.keys()) == set(HARDWARE_COST_META.keys())
    assert INTERCONNECT_PROFILES["nvlink4"].uni_bw_gbs == HARDWARE_PRESETS["h200"].interconnect_gbs
    assert (
        INTERCONNECT_PROFILES["nvlink5"].uni_bw_gbs
        == HARDWARE_PRESETS["gb200_nvl72_gpu"].interconnect_gbs
    )
    assert (
        INTERCONNECT_PROFILES["pcie_gen4"].uni_bw_gbs
        == HARDWARE_PRESETS["consumer_rtx_12gb_nvme"].interconnect_gbs
    )
    # TPUs are cloud-exclusive; no fabricated street CapEx should be set.
    assert ILLUSTRATIVE_CAPEX_PROFILES["tpu_v5e"].self_hosted_available is False
    assert ILLUSTRATIVE_CAPEX_PROFILES["tpu_v5e"].capex_per_gpu_usd is None
    assert ILLUSTRATIVE_CAPEX_PROFILES["tpu_v6e"].self_hosted_available is False
    assert ILLUSTRATIVE_CAPEX_PROFILES["tpu_v6e"].capex_per_gpu_usd is None


def test_tp1_exact_parity_with_cost_model() -> None:
    for hw_key in COST_HARDWARE_PRESETS:
        for model_key in ("llama3_70b", "qwen3_32b", "deepseek_v4_1_flash_763b_a16b"):
            for prec in ("bf16", "fp8", "fp4"):
                base = estimate_token_cost(
                    hardware=hw_key,
                    model=model_key,
                    precision=prec,
                    batch_size=16,
                    seq_len=4096,
                    mla_ratio=MODEL_PRESETS[model_key].default_mla_ratio,
                    spec_speedup=2.0,
                    prefix_hit_rate=0.35,
                    utilization=0.55,
                    input_output_ratio=4.0,
                )
                ext = estimate_tp_token_cost(
                    hardware=hw_key,
                    model=model_key,
                    precision=prec,
                    tp_size=1,
                    interconnect="native",
                    batch_size=16,
                    seq_len=4096,
                    mla_ratio=MODEL_PRESETS[model_key].default_mla_ratio,
                    spec_speedup=2.0,
                    prefix_hit_rate=0.35,
                    utilization=0.55,
                    input_output_ratio=4.0,
                    pricing_mode="cloud",
                )
                assert ext.simulation_tag == SIMULATION_TAG
                assert ext.tp_efficiency == 1.0
                assert ext.prefill_allreduce_ms == 0.0
                assert ext.decode_allreduce_ms == 0.0
                assert ext.fits_in_hbm == base.fits_in_hbm
                assert ext.offload_tier == base.offload_tier
                assert ext.compute_precision_used == base.compute_precision_used
                assert ext.native_compute_supported == base.native_compute_supported
                assert math.isclose(ext.ttft_ms, base.ttft_ms, rel_tol=1e-12)
                assert math.isclose(ext.tpot_ms, base.tpot_ms, rel_tol=1e-12)
                assert math.isclose(ext.prefill_tok_s, base.prefill_tok_s, rel_tol=1e-12)
                assert math.isclose(ext.decode_tok_s, base.decode_tok_s, rel_tol=1e-12)
                assert math.isclose(ext.input_usd_per_1m, base.input_usd_per_1m, rel_tol=1e-12)
                assert math.isclose(ext.output_usd_per_1m, base.output_usd_per_1m, rel_tol=1e-12)
                assert math.isclose(ext.blended_usd_per_1m, base.blended_usd_per_1m, rel_tol=1e-12)
                assert math.isclose(
                    ext.energy_j_per_input_token, base.energy_j_per_input_token, rel_tol=1e-12
                )
                assert math.isclose(
                    ext.energy_j_per_output_token, base.energy_j_per_output_token, rel_tol=1e-12
                )


def test_tp_scaling_allreduce_and_interconnect_ordering() -> None:
    nvl_rows = sweep_tp_scaling(
        hardware="h200",
        model="llama3_70b",
        precision="fp8",
        tp_sizes=SUPPORTED_TP_SIZES,
        interconnect="native",
        batch_size=32,
        seq_len=4096,
    )
    assert [r.tp_size for r in nvl_rows] == [1, 2, 4, 8]
    # Non-ideal TP efficiency strictly decreases with TP size.
    for i in range(len(nvl_rows) - 1):
        assert nvl_rows[i + 1].tp_efficiency < nvl_rows[i].tp_efficiency
        assert nvl_rows[i + 1].decode_allreduce_ms > nvl_rows[i].decode_allreduce_ms
        assert nvl_rows[i + 1].prefill_allreduce_ms > nvl_rows[i].prefill_allreduce_ms

    # Sub-linear scaling when already fitting in HBM -> output $/1M increases vs TP=1.
    assert nvl_rows[3].decode_tok_s > nvl_rows[0].decode_tok_s
    assert nvl_rows[3].decode_tok_s < 8.0 * nvl_rows[0].decode_tok_s
    assert nvl_rows[3].output_usd_per_1m > nvl_rows[0].output_usd_per_1m

    # Interconnect ordering at TP=8: NVLink 5 > NVLink 4 > IB XDR 800G > IB NDR 400G > PCIe Gen4.
    ordered_ics = ("nvlink5", "nvlink4", "ib_xdr_800g", "ib_ndr_400g", "pcie_gen4")
    results = [
        estimate_tp_token_cost(
            "h200", "llama3_70b", "fp8", tp_size=8, interconnect=ic, batch_size=32, seq_len=4096
        )
        for ic in ordered_ics
    ]
    for i in range(len(results) - 1):
        assert results[i].decode_allreduce_ms < results[i + 1].decode_allreduce_ms
        assert results[i].prefill_allreduce_ms < results[i + 1].prefill_allreduce_ms
        assert results[i].decode_tok_s > results[i + 1].decode_tok_s

    # Exact ring AllReduce analytical identity check (2 * n_layers collectives per step).
    r8 = results[1]
    n_layers = MODEL_PRESETS["llama3_70b"].n_layers
    d_model = MODEL_PRESETS["llama3_70b"].d_model
    payload = 32 * d_model * r8.allreduce_bytes_per_elem
    eff_bw = r8.interconnect_bw_gbs * r8.collective_eff * 1e9
    expected_ms = (
        2.0 * n_layers * (2.0 * 7.0 * r8.alpha_us * 1e-6 + 2.0 * (7.0 / 8.0) * payload / eff_bw)
    ) * 1000.0
    assert math.isclose(r8.decode_allreduce_ms, expected_ms, rel_tol=1e-12)


def test_tp_hbm_overflow_relief_and_kv_replication() -> None:
    # H200 Llama-3 70B BF16 overflows at TP=1 (141.2 GB+ > 141 GB), fits cleanly at TP=2.
    tp1 = estimate_tp_token_cost("h200", "llama3_70b", "bf16", tp_size=1, batch_size=32, seq_len=4096)
    tp2 = estimate_tp_token_cost("h200", "llama3_70b", "bf16", tp_size=2, batch_size=32, seq_len=4096)
    assert tp1.fits_in_hbm is False
    assert tp2.fits_in_hbm is True
    assert tp2.decode_tok_s > 2.0 * tp1.decode_tok_s
    assert tp2.output_usd_per_1m < tp1.output_usd_per_1m

    # Custom model with n_kv_heads=2 at TP=8 replicates KV heads across 4x ranks.
    gqa2 = ModelSpec(
        key="custom_gqa2",
        label="Custom GQA-2",
        total_params_b=32.0,
        active_params_b=32.0,
        n_layers=32,
        n_kv_heads=2,
        head_dim=128,
        d_model=4096,
    )
    r_tp1 = estimate_tp_token_cost("h200", gqa2, "fp8", tp_size=1, batch_size=16, seq_len=4096)
    r_tp2 = estimate_tp_token_cost("h200", gqa2, "fp8", tp_size=2, batch_size=16, seq_len=4096)
    r_tp8 = estimate_tp_token_cost("h200", gqa2, "fp8", tp_size=8, batch_size=16, seq_len=4096)
    assert math.isclose(r_tp2.per_gpu_kv_cache_gb, r_tp1.per_gpu_kv_cache_gb / 2.0, rel_tol=1e-12)
    assert math.isclose(r_tp8.per_gpu_kv_cache_gb, r_tp2.per_gpu_kv_cache_gb, rel_tol=1e-12)
    assert r_tp8.cluster_mem_gb > r_tp1.cluster_mem_gb


def test_int8_compute_tier_and_npu_exclusion() -> None:
    # Accelerators with cited INT8 TOPS (and no FP8 Tensor Core) get ~2x prefill over fp8->bf16 fallback.
    for hw_key in ("rtx_a6000_48gb", "nvidia_t4_16gb", "tpu_v5e", "tpu_v6e"):
        r_fp8 = estimate_tp_token_cost(hw_key, "qwen3_32b", "fp8", batch_size=32, seq_len=4096)
        r_i8 = estimate_tp_token_cost(hw_key, "qwen3_32b", "int8", batch_size=32, seq_len=4096)
        assert r_fp8.compute_precision_used == "bf16"
        assert r_i8.compute_precision_used == "int8"
        assert r_i8.native_compute_supported is True
        assert r_i8.int8_compute_source == "cited_int8_tops"
        assert math.isclose(r_i8.per_gpu_mem_gb, r_fp8.per_gpu_mem_gb, rel_tol=1e-12)
        expected_ratio = HARDWARE_COST_META[hw_key].int8_tops / COST_HARDWARE_PRESETS[hw_key].bf16_tflops
        assert math.isclose(r_i8.prefill_tok_s / r_fp8.prefill_tok_s, expected_ratio, rel_tol=1e-12)

    # Hopper/Blackwell/MI355X/L4/consumer reuse fp8_tflops proxy (or cited L4 int8_tops == fp8_tflops).
    for hw_key in ("gb200_nvl72_gpu", "mi355x", "h200", "consumer_rtx_12gb_nvme"):
        r_i8 = estimate_tp_token_cost(hw_key, "qwen3_32b", "int8", batch_size=32, seq_len=4096)
        r_fp8 = estimate_tp_token_cost(hw_key, "qwen3_32b", "fp8", batch_size=32, seq_len=4096)
        assert r_i8.int8_compute_source == "fp8_proxy"
        assert r_i8.compute_precision_used == "int8"
        assert math.isclose(r_i8.prefill_tok_s, r_fp8.prefill_tok_s, rel_tol=1e-12)
        assert math.isclose(r_i8.decode_tok_s, r_fp8.decode_tok_s, rel_tol=1e-12)

    # M4 Max excludes 38 TOPS Neural Engine from GPU W8A8 compute and falls back to 54 TFLOPS BF16/FP16.
    m4_i8 = estimate_tp_token_cost("m4_max_128gb", "qwen3_32b", "int8", batch_size=8, seq_len=2048)
    m4_fp8 = estimate_tp_token_cost("m4_max_128gb", "qwen3_32b", "fp8", batch_size=8, seq_len=2048)
    assert m4_i8.int8_compute_source == "bf16_fallback_npu_excluded"
    assert m4_i8.compute_precision_used == "bf16"
    assert m4_i8.native_compute_supported is False
    assert math.isclose(m4_i8.prefill_tok_s, m4_fp8.prefill_tok_s, rel_tol=1e-12)


def test_self_hosted_tco_identities_and_utilization_sweep() -> None:
    cfg = SelfHostedTcoConfig(
        depreciation_years=3.0,
        pue=1.25,
        electricity_usd_per_kwh=0.10,
        idle_power_fraction=0.35,
        active_power_fraction=0.80,
        salvage_value_frac=0.0,
        annual_interest_rate=0.0,
    )
    t = estimate_self_hosted_tco("h200", utilization=0.50, tco_config=cfg)
    assert t.simulation_tag == TCO_SIMULATION_TAG
    assert t.capex_is_illustrative is True
    assert math.isclose(
        t.self_hosted_usd_per_clock_hr,
        t.capex_usd_per_hr
        + t.power_usd_per_hr
        + t.colocation_usd_per_hr
        + t.ops_usd_per_hr
        + t.maintenance_usd_per_hr,
        rel_tol=1e-12,
    )
    assert math.isclose(
        t.self_hosted_usd_per_utilized_hr,
        t.self_hosted_usd_per_clock_hr / 0.50,
        rel_tol=1e-12,
    )
    assert t.break_even_utilization is not None and 0.0 < t.break_even_utilization < 1.0
    # At exact break-even utilization, utilized $/hr equals cloud on-demand $/hr.
    at_be = estimate_self_hosted_tco("h200", utilization=t.break_even_utilization, tco_config=cfg)
    assert math.isclose(at_be.self_hosted_usd_per_utilized_hr, t.cloud_usd_per_hr, rel_tol=1e-12)

    # Higher utilization monotonically lowers effective $/utilized-hr while raising clock power draw.
    sweep = sweep_tco_utilization("gb200_nvl72_gpu", (0.20, 0.50, 0.80), tco_config=cfg)
    assert sweep[0].self_hosted_usd_per_utilized_hr > sweep[1].self_hosted_usd_per_utilized_hr
    assert sweep[1].self_hosted_usd_per_utilized_hr > sweep[2].self_hosted_usd_per_utilized_hr
    assert sweep[0].power_usd_per_hr < sweep[1].power_usd_per_hr < sweep[2].power_usd_per_hr

    # Financing (interest > 0) raises amortized CapEx; salvage > 0 lowers it.
    fin = estimate_self_hosted_tco(
        "h200",
        utilization=0.50,
        tco_config=SelfHostedTcoConfig(annual_interest_rate=0.08),
    )
    salv = estimate_self_hosted_tco(
        "h200",
        utilization=0.50,
        tco_config=SelfHostedTcoConfig(salvage_value_frac=0.20),
    )
    assert fin.capex_usd_per_hr > t.capex_usd_per_hr
    assert salv.capex_usd_per_hr < t.capex_usd_per_hr

    # Verify self_hosted_clock vs cloud token cost scaling and facility energy > chip energy.
    r_cloud = estimate_tp_token_cost(
        "h200", "llama3_70b", "fp8", tp_size=4, batch_size=32, pricing_mode="cloud"
    )
    r_self = estimate_tp_token_cost(
        "h200",
        "llama3_70b",
        "fp8",
        tp_size=4,
        batch_size=32,
        pricing_mode="self_hosted_clock",
        tco_config=cfg,
    )
    r_self_u = estimate_tp_token_cost(
        "h200",
        "llama3_70b",
        "fp8",
        tp_size=4,
        batch_size=32,
        pricing_mode="self_hosted_utilized",
        tco_config=cfg,
    )
    assert math.isclose(
        r_self.output_usd_per_1m / r_cloud.output_usd_per_1m,
        t.self_hosted_usd_per_clock_hr / t.cloud_usd_per_hr,
        rel_tol=1e-12,
    )
    assert math.isclose(r_self_u.output_usd_per_1m, r_self.output_usd_per_1m / 0.50, rel_tol=1e-12)
    assert r_self.facility_energy_j_per_output_token is not None
    assert r_self.tco_per_gpu is not None
    assert r_self.facility_energy_j_per_output_token > 0.0

    # Cloud-exclusive TPUs refuse self-hosted TCO without explicit CapEx override.
    with pytest.raises(ValueError, match="cloud-exclusive"):
        estimate_self_hosted_tco("tpu_v6e")
    hyp = estimate_self_hosted_tco("tpu_v6e", utilization=0.50, capex_per_gpu_usd=10_000.0)
    assert hyp.capex_is_illustrative is False
    assert math.isfinite(hyp.self_hosted_usd_per_utilized_hr)


def test_input_validation_errors() -> None:
    with pytest.raises(ValueError, match="tp_size"):
        estimate_tp_token_cost("h200", "llama3_70b", tp_size=3)
    with pytest.raises(ValueError, match="precision"):
        estimate_tp_token_cost("h200", "llama3_70b", precision="int4")  # type: ignore[arg-type]
    with pytest.raises(KeyError, match="interconnect"):
        estimate_tp_token_cost("h200", "llama3_70b", interconnect="eth_1g")  # type: ignore[arg-type]
    # M4 Max has 0 GB/s native interconnect, so TP>1 must fail closed unless overridden.
    with pytest.raises(ValueError, match="bw=0.0 GB/s"):
        estimate_tp_token_cost("m4_max_128gb", "qwen3_32b", tp_size=2, interconnect="native")
    with pytest.raises(ValueError, match="pricing_mode"):
        estimate_tp_token_cost("h200", "llama3_70b", pricing_mode="spot")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="pue"):
        estimate_self_hosted_tco("h200", tco_config=SelfHostedTcoConfig(pue=0.9))
    with pytest.raises(ValueError, match="depreciation_years"):
        estimate_self_hosted_tco("h200", tco_config=SelfHostedTcoConfig(depreciation_years=0.0))


def test_run_benchmark_markdown_and_heading_level() -> None:
    md = run_benchmark()
    assert "analytical simulation, not hardware measurement" in md.lower()
    # Must use '### ' headings and NOT '## ' or '# '.
    heading_lines = [line for line in md.splitlines() if line.startswith("#")]
    assert len(heading_lines) >= 5
    for line in heading_lines:
        assert line.startswith("### "), f"Expected ### heading, got: {line!r}"
    assert "Multi-GPU TP Scaling" in md
    assert "INT8 Compute Tier" in md
    assert "Self-Hosted CapEx + OpEx TCO" in md
    assert "cloud-only" in md
