"""Unit tests for analytical multi-hardware roofline & Top-30 repo simulator."""

from __future__ import annotations

import math

import pytest

from inference_frontier.hw_sim import (
    DEFAULT_MATRIX_HARDWARE,
    HARDWARE_PRESETS,
    MODEL_PRESETS,
    REPO_PROFILES,
    estimate_roofline,
    format_top30_summary_table,
    simulate_top30_matrix,
)


def test_hardware_and_model_presets_present() -> None:
    expected_hw = {
        "gb200_nvl72_gpu",
        "mi355x",
        "h200",
        "m4_max_128gb",
        "consumer_rtx_12gb_nvme",
    }
    assert expected_hw.issubset(HARDWARE_PRESETS.keys())
    assert HARDWARE_PRESETS["h200"].fp4_tflops is None

    expected_models = {
        "llama3_70b",
        "deepseek_v4_1_flash_763b_a16b",
        "qwen3_32b",
        "kimi_k3_2_78t_moe",
    }
    assert expected_models.issubset(MODEL_PRESETS.keys())


@pytest.mark.parametrize("hw_key", ["gb200_nvl72_gpu", "mi355x"])
@pytest.mark.parametrize("model_key", ["llama3_70b", "qwen3_32b"])
def test_memory_bound_decode_precision_monotonicity(hw_key: str, model_key: str) -> None:
    bf16 = estimate_roofline(model_key, hw_key, precision="bf16", batch_size=1, seq_len=4096)
    fp8 = estimate_roofline(model_key, hw_key, precision="fp8", batch_size=1, seq_len=4096)
    fp4 = estimate_roofline(model_key, hw_key, precision="fp4", batch_size=1, seq_len=4096)

    assert bf16.decode_regime == "memory_bound"
    assert fp8.decode_regime == "memory_bound"
    assert fp4.decode_regime == "memory_bound"
    assert fp4.native_compute_supported and fp8.native_compute_supported

    assert fp4.decode_tok_s > fp8.decode_tok_s > bf16.decode_tok_s
    assert fp4.tpot_ms < fp8.tpot_ms < bf16.tpot_ms
    assert fp4.weights_gb < fp8.weights_gb < bf16.weights_gb


def test_h200_fp4_fallback_is_explicit() -> None:
    fp4 = estimate_roofline("llama3_70b", "h200", precision="fp4", batch_size=1, seq_len=4096)
    assert fp4.native_compute_supported is False
    assert fp4.compute_precision_used == "fp8"
    assert fp4.simulation_tag == "analytical_roofline_simulation"


@pytest.mark.parametrize("precision", ["bf16", "fp8", "fp4"])
def test_mla_ratio_exact_kv_reduction(precision: str) -> None:
    base = estimate_roofline(
        "deepseek_v4_1_flash_763b_a16b",
        "gb200_nvl72_gpu",
        precision=precision,
        batch_size=8,
        seq_len=8192,
        mla_ratio=1.0,
    )
    mla = estimate_roofline(
        "deepseek_v4_1_flash_763b_a16b",
        "gb200_nvl72_gpu",
        precision=precision,
        batch_size=8,
        seq_len=8192,
        mla_ratio=8.0,
    )
    assert math.isclose(base.kv_cache_gb / mla.kv_cache_gb, 8.0, rel_tol=1e-12, abs_tol=0.0)


def test_hbm_overflow_flags_requires_offload() -> None:
    # Llama-3 70B BF16 (~141.2 GB weights + KV) overflows H200 (141 GB), M4 Max (128 GB), RTX 12 GB.
    for hw_key in ("h200", "m4_max_128gb", "consumer_rtx_12gb_nvme"):
        res = estimate_roofline("llama3_70b", hw_key, precision="bf16", batch_size=1, seq_len=4096)
        assert res.total_mem_gb > HARDWARE_PRESETS[hw_key].hbm_capacity_gb
        assert res.fits_in_hbm is False
        assert res.requires_offload is True
        assert res.effective_bw_gbs < HARDWARE_PRESETS[hw_key].hbm_bw_gbs

    # Llama-3 70B FP8 (~70.6 GB + small KV) fits comfortably in GB200 (192 GB) and MI355X (288 GB).
    for hw_key in ("gb200_nvl72_gpu", "mi355x"):
        res = estimate_roofline("llama3_70b", hw_key, precision="fp8", batch_size=1, seq_len=4096)
        assert res.fits_in_hbm is True
        assert res.requires_offload is False
        assert res.offload_tier == "hbm_only"

    # DeepSeek-V4.1-Flash 763B FP4 (~429 GB) overflows every single-GPU preset.
    for hw_key in HARDWARE_PRESETS:
        res = estimate_roofline(
            "deepseek_v4_1_flash_763b_a16b", hw_key, precision="fp4", batch_size=1, seq_len=4096
        )
        assert res.requires_offload is True


@pytest.mark.parametrize(
    ("model_key", "precision"),
    [("llama3_70b", "fp8"), ("deepseek_v4_1_flash_763b_a16b", "fp4")],
)
def test_datacenter_gpus_beat_local_hardware(model_key: str, precision: str) -> None:
    gb200 = estimate_roofline(model_key, "gb200_nvl72_gpu", precision=precision, batch_size=1, seq_len=4096)
    mi355x = estimate_roofline(model_key, "mi355x", precision=precision, batch_size=1, seq_len=4096)
    m4 = estimate_roofline(model_key, "m4_max_128gb", precision=precision, batch_size=1, seq_len=4096)
    rtx = estimate_roofline(
        model_key, "consumer_rtx_12gb_nvme", precision=precision, batch_size=1, seq_len=4096
    )

    for fast in (gb200, mi355x):
        for slow in (m4, rtx):
            assert fast.decode_tok_s > slow.decode_tok_s
            assert fast.ttft_ms < slow.ttft_ms


def test_disagg_pd_and_spec_speedup_effects() -> None:
    coloc = estimate_roofline("llama3_70b", "gb200_nvl72_gpu", "fp8", batch_size=32, seq_len=4096, disagg_pd=False)
    disagg = estimate_roofline("llama3_70b", "gb200_nvl72_gpu", "fp8", batch_size=32, seq_len=4096, disagg_pd=True)
    assert disagg.tpot_ms < coloc.tpot_ms
    assert disagg.kv_transfer_ms > 0.0
    assert coloc.kv_transfer_ms == 0.0

    base = estimate_roofline("llama3_70b", "gb200_nvl72_gpu", "fp8", batch_size=4, seq_len=4096, spec_speedup=1.0)
    spec = estimate_roofline("llama3_70b", "gb200_nvl72_gpu", "fp8", batch_size=4, seq_len=4096, spec_speedup=3.0)
    assert math.isclose(spec.decode_tok_s / base.decode_tok_s, 3.0, rel_tol=1e-9)


def test_simulate_top30_matrix_complete_and_finite() -> None:
    assert len(REPO_PROFILES) == 30
    ranks = [p.rank for p in REPO_PROFILES]
    repos = [p.repo for p in REPO_PROFILES]
    assert ranks == list(range(1, 31))
    assert len(set(repos)) == 30

    rows = simulate_top30_matrix()
    assert len(rows) == 30
    for row in rows:
        assert set(row["hardware"].keys()) == set(DEFAULT_MATRIX_HARDWARE)
        for hw_key, metrics in row["hardware"].items():
            for field in ("tok_s", "per_stream_tok_s", "ttft_ms", "tpot_ms", "total_mem_gb", "kv_cache_gb", "effective_bw_gbs"):
                val = metrics[field]
                assert math.isfinite(val), f"Non-finite {field} for {row['repo']} on {hw_key}: {val}"
                assert val > 0.0, f"Non-positive {field} for {row['repo']} on {hw_key}: {val}"

    table = format_top30_summary_table(rows)
    assert "ANALYTICAL ROOFLINE" in table
    for p in REPO_PROFILES:
        assert p.repo in table
