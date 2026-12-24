"""Unit tests for the analytical $/1M-token and energy cost model."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch

from inference_frontier.cost_model import (
    COST_HARDWARE_PRESETS,
    HARDWARE_COST_META,
    SIMULATION_TAG,
    TokenCostResult,
    estimate_token_cost,
    export_json,
    run_benchmark,
)
from inference_frontier.hw_sim import HARDWARE_PRESETS, MODEL_PRESETS, estimate_roofline


@pytest.fixture(autouse=True)
def _single_thread_torch() -> None:
    torch.set_num_threads(1)


def test_hardware_presets_and_metadata_complete() -> None:
    required_new = {
        "rtx_a6000_48gb",
        "nvidia_l4_24gb",
        "nvidia_t4_16gb",
        "tpu_v5e",
        "tpu_v6e",
    }
    expected = set(HARDWARE_PRESETS.keys()) | required_new
    assert set(COST_HARDWARE_PRESETS.keys()) == expected
    assert set(HARDWARE_COST_META.keys()) == expected

    for key, meta in HARDWARE_COST_META.items():
        lo, hi = meta.cloud_usd_range
        assert 0.0 < lo <= meta.cloud_usd_per_hr <= hi, f"Price out of range for {key}"
        assert meta.tdp_watts > 0.0
        assert meta.pricing_source_url.startswith("https://")
        assert meta.tdp_source_url.startswith("https://")
        assert meta.spec_source_url.startswith("https://")
        assert meta.pricing_source_date
        assert meta.tdp_source_date

    # Google does not publish official chip TDP for TPU v5e/v6e.
    assert HARDWARE_COST_META["tpu_v5e"].tdp_is_approximate is True
    assert HARDWARE_COST_META["tpu_v6e"].tdp_is_approximate is True


def test_all_hardware_model_precision_finite() -> None:
    for hw_key in COST_HARDWARE_PRESETS:
        for model_key in MODEL_PRESETS:
            for prec in ("bf16", "fp8", "fp4"):
                res = estimate_token_cost(
                    hardware=hw_key,
                    model=model_key,
                    precision=prec,
                    batch_size=8,
                    seq_len=2048,
                )
                assert isinstance(res, TokenCostResult)
                assert res.simulation_tag == SIMULATION_TAG
                for val in (
                    res.input_usd_per_1m,
                    res.output_usd_per_1m,
                    res.blended_usd_per_1m,
                    res.energy_j_per_input_token,
                    res.energy_j_per_output_token,
                    res.prefill_tok_s,
                    res.decode_tok_s,
                ):
                    assert math.isfinite(val) and val > 0.0


def test_exact_cost_and_energy_identities() -> None:
    res = estimate_token_cost(
        hardware="h200",
        model="llama3_70b",
        precision="fp8",
        batch_size=16,
        seq_len=4096,
        prefix_hit_rate=0.4,
        utilization=0.6,
        cloud_usd_per_hr=5.0,
        input_output_ratio=3.0,
        tdp_watts=700.0,
    )
    usd_per_sec = 5.0 / 3600.0
    expected_in = (usd_per_sec * 1e6 / res.prefill_tok_s) * 0.6
    expected_out = usd_per_sec * 1e6 / res.decode_tok_s
    expected_blended = 0.75 * expected_in + 0.25 * expected_out
    expected_j_in = (700.0 / res.prefill_tok_s) * 0.6
    expected_j_out = 700.0 / res.decode_tok_s

    assert math.isclose(res.input_usd_per_1m, expected_in, rel_tol=1e-12)
    assert math.isclose(res.output_usd_per_1m, expected_out, rel_tol=1e-12)
    assert math.isclose(res.blended_usd_per_1m, expected_blended, rel_tol=1e-12)
    assert math.isclose(res.energy_j_per_input_token, expected_j_in, rel_tol=1e-12)
    assert math.isclose(res.energy_j_per_output_token, expected_j_out, rel_tol=1e-12)

    out_only = estimate_token_cost("h200", "llama3_70b", input_output_ratio=0.0)
    assert math.isclose(out_only.blended_usd_per_1m, out_only.output_usd_per_1m, rel_tol=1e-12)

    even = estimate_token_cost("h200", "llama3_70b", input_output_ratio=1.0)
    assert math.isclose(
        even.blended_usd_per_1m,
        0.5 * (even.input_usd_per_1m + even.output_usd_per_1m),
        rel_tol=1e-12,
    )


def test_overrides_and_monotonic_levers() -> None:
    base = estimate_token_cost("gb200_nvl72_gpu", "llama3_70b", "fp8", batch_size=16, seq_len=4096)

    # Cloud $/hr override scales $/1M linearly, leaves throughput and energy invariant.
    pricy = estimate_token_cost(
        "gb200_nvl72_gpu",
        "llama3_70b",
        "fp8",
        batch_size=16,
        seq_len=4096,
        cloud_usd_per_hr=base.cloud_usd_per_hr * 2.0,
    )
    assert math.isclose(pricy.output_usd_per_1m / base.output_usd_per_1m, 2.0, rel_tol=1e-12)
    assert math.isclose(pricy.input_usd_per_1m / base.input_usd_per_1m, 2.0, rel_tol=1e-12)
    assert math.isclose(pricy.energy_j_per_output_token, base.energy_j_per_output_token, rel_tol=1e-12)

    # TDP override scales J/tok linearly, leaves $/1M invariant.
    hot = estimate_token_cost(
        "gb200_nvl72_gpu",
        "llama3_70b",
        "fp8",
        batch_size=16,
        seq_len=4096,
        tdp_watts=base.tdp_watts * 1.5,
    )
    assert math.isclose(hot.energy_j_per_output_token / base.energy_j_per_output_token, 1.5, rel_tol=1e-12)
    assert math.isclose(hot.output_usd_per_1m, base.output_usd_per_1m, rel_tol=1e-12)

    # Utilization scales throughput linearly and cost/energy inversely.
    half_u = estimate_token_cost(
        "gb200_nvl72_gpu",
        "llama3_70b",
        "fp8",
        batch_size=16,
        seq_len=4096,
        utilization=base.utilization * 0.5,
    )
    assert math.isclose(half_u.decode_tok_s / base.decode_tok_s, 0.5, rel_tol=1e-12)
    assert math.isclose(half_u.output_usd_per_1m / base.output_usd_per_1m, 2.0, rel_tol=1e-12)
    assert math.isclose(half_u.energy_j_per_output_token / base.energy_j_per_output_token, 2.0, rel_tol=1e-12)

    # Prefix hit rate reduces input cost & energy proportionally, leaves output unchanged.
    hit80 = estimate_token_cost(
        "gb200_nvl72_gpu", "llama3_70b", "fp8", batch_size=16, seq_len=4096, prefix_hit_rate=0.8
    )
    hit100 = estimate_token_cost(
        "gb200_nvl72_gpu", "llama3_70b", "fp8", batch_size=16, seq_len=4096, prefix_hit_rate=1.0
    )
    assert math.isclose(hit80.input_usd_per_1m / base.input_usd_per_1m, 0.2, rel_tol=1e-12)
    assert math.isclose(hit80.energy_j_per_input_token / base.energy_j_per_input_token, 0.2, rel_tol=1e-12)
    assert math.isclose(hit80.output_usd_per_1m, base.output_usd_per_1m, rel_tol=1e-12)
    assert hit100.input_usd_per_1m == 0.0
    assert hit100.energy_j_per_input_token == 0.0
    assert math.isfinite(hit100.prefill_tok_s) and hit100.prefill_tok_s > 0.0

    # Speculative decoding cuts output cost & energy inversely, leaves prefill unchanged.
    spec3 = estimate_token_cost(
        "gb200_nvl72_gpu", "llama3_70b", "fp8", batch_size=16, seq_len=4096, spec_speedup=3.0
    )
    assert math.isclose(spec3.decode_tok_s / base.decode_tok_s, 3.0, rel_tol=1e-12)
    assert math.isclose(base.output_usd_per_1m / spec3.output_usd_per_1m, 3.0, rel_tol=1e-12)
    assert math.isclose(spec3.input_usd_per_1m, base.input_usd_per_1m, rel_tol=1e-12)


def test_quantization_monotonicity_and_offload_flags() -> None:
    for hw_key in ("gb200_nvl72_gpu", "mi355x"):
        bf16 = estimate_token_cost(hw_key, "llama3_70b", "bf16", batch_size=16, seq_len=4096)
        fp8 = estimate_token_cost(hw_key, "llama3_70b", "fp8", batch_size=16, seq_len=4096)
        fp4 = estimate_token_cost(hw_key, "llama3_70b", "fp4", batch_size=16, seq_len=4096)
        assert fp4.output_usd_per_1m < fp8.output_usd_per_1m < bf16.output_usd_per_1m
        assert fp4.energy_j_per_output_token < fp8.energy_j_per_output_token < bf16.energy_j_per_output_token

    # Qwen3-32B FP4 (~18.45 GB weights + KV): fits in L4 (24 GB), TPU v6e (32 GB), A6000 (48 GB);
    # overflows T4 (16 GB) and TPU v5e (16 GiB).
    for hw_key in ("nvidia_l4_24gb", "tpu_v6e", "rtx_a6000_48gb"):
        res = estimate_token_cost(hw_key, "qwen3_32b", "fp4", batch_size=1, seq_len=4096)
        assert res.fits_in_hbm is True and res.requires_offload is False
    for hw_key in ("nvidia_t4_16gb", "tpu_v5e"):
        res = estimate_token_cost(hw_key, "qwen3_32b", "fp4", batch_size=1, seq_len=4096)
        assert res.fits_in_hbm is False and res.requires_offload is True

    # Explicit fallback when hardware lacks native FP8 compute.
    for hw_key in ("rtx_a6000_48gb", "nvidia_t4_16gb", "tpu_v5e", "tpu_v6e"):
        res = estimate_token_cost(hw_key, "qwen3_32b", "fp8", batch_size=1, seq_len=2048)
        assert res.native_compute_supported is False
        assert res.compute_precision_used == "bf16"

    # Matches hw_sim.estimate_roofline KV compression via mla_ratio.
    rf = estimate_roofline("deepseek_v4_1_flash_763b_a16b", "gb200_nvl72_gpu", "fp8", 8, 4096, mla_ratio=8.0)
    cm = estimate_token_cost("gb200_nvl72_gpu", "deepseek_v4_1_flash_763b_a16b", "fp8", 8, 4096, mla_ratio=8.0)
    assert math.isclose(cm.kv_cache_gb, rf.kv_cache_gb, rel_tol=1e-12)
    assert cm.fits_in_hbm == rf.fits_in_hbm


def test_input_validation_errors() -> None:
    with pytest.raises(KeyError):
        estimate_token_cost("unknown_gpu", "llama3_70b")
    with pytest.raises(KeyError):
        estimate_token_cost("h200", "unknown_model")
    with pytest.raises(ValueError):
        estimate_token_cost("h200", "llama3_70b", prefix_hit_rate=1.2)
    with pytest.raises(ValueError):
        estimate_token_cost("h200", "llama3_70b", utilization=0.0)
    with pytest.raises(ValueError):
        estimate_token_cost("h200", "llama3_70b", cloud_usd_per_hr=-1.0)
    with pytest.raises(ValueError):
        estimate_token_cost("h200", "llama3_70b", tdp_watts=0.0)
    with pytest.raises(ValueError):
        estimate_token_cost("h200", "llama3_70b", input_output_ratio=-0.5)


def test_export_json_self_contained_and_matches_model(tmp_path: Path) -> None:
    out_file = tmp_path / "nested" / "cost_explorer.json"
    written = export_json(out_file)
    assert written == out_file
    assert out_file.exists()

    data = json.loads(out_file.read_text(encoding="utf-8"))
    assert data["simulation_tag"] == SIMULATION_TAG
    assert "not hardware measurement" in data["disclaimer"].lower()
    assert len(data["hardware"]) == 10
    assert len(data["models"]) == 4
    assert "formulas" in data and "constants" in data and "grid_axes" in data

    expected_rows = 10 * 4 * 3 * 4 * 3 * 3
    assert len(data["grid"]) == expected_rows

    hw_by_key = {h["key"]: h for h in data["hardware"]}
    assert hw_by_key["tpu_v5e"]["tdp_is_approximate"] is True
    assert hw_by_key["tpu_v6e"]["tdp_is_approximate"] is True
    assert hw_by_key["rtx_a6000_48gb"]["sources"]["pricing_url"].startswith("https://")

    # Verify a few representative grid points match estimate_token_cost exactly (up to 6 sig figs).
    sample_rows = [data["grid"][0], data["grid"][len(data["grid"]) // 2], data["grid"][-1]]
    for row in sample_rows:
        mla = MODEL_PRESETS[row["m"]].default_mla_ratio
        res = estimate_token_cost(
            hardware=row["hw"],
            model=row["m"],
            precision=row["p"],
            batch_size=row["b"],
            seq_len=data["constants"]["default_seq_len"],
            mla_ratio=mla,
            spec_speedup=row["sp"],
            prefix_hit_rate=row["ph"],
            utilization=data["constants"]["default_utilization"],
            input_output_ratio=data["constants"]["default_input_output_ratio"],
        )
        assert math.isclose(row["in_usd"], res.input_usd_per_1m, rel_tol=1e-5, abs_tol=1e-12)
        assert math.isclose(row["out_usd"], res.output_usd_per_1m, rel_tol=1e-5, abs_tol=1e-12)
        assert math.isclose(row["bl_usd"], res.blended_usd_per_1m, rel_tol=1e-5, abs_tol=1e-12)
        assert math.isclose(row["j_out"], res.energy_j_per_output_token, rel_tol=1e-5, abs_tol=1e-12)
        assert row["fit"] == res.fits_in_hbm
        assert row["off"] == res.requires_offload


def test_run_benchmark_markdown_output() -> None:
    md = run_benchmark()
    assert "analytical simulation, not hardware measurement" in md.lower()
    for hw_key in COST_HARDWARE_PRESETS:
        assert hw_key in md
    assert "Prefix Hit Rate Sweep" in md
    assert "Quantization Sweep" in md
