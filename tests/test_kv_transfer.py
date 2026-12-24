"""Unit tests for analytical disaggregated KV-cache transfer simulation."""

from __future__ import annotations

import math

import pytest
import torch

from inference_frontier.hw_sim import (
    HARDWARE_PRESETS,
    MEMORY_EFFICIENCY,
    MODEL_PRESETS,
    estimate_roofline,
)
from inference_frontier.kv_transfer import (
    DEFAULT_SWEEP_TRANSPORTS,
    KV_FORMAT_PRESETS,
    SIMULATION_TAG,
    TRANSPORT_PRESETS,
    TransportSpec,
    run_benchmark,
    simulate_kv_transfer,
    sweep_chunk_sizes,
    sweep_kv_transfer,
)


@pytest.fixture(autouse=True)
def _single_thread_torch() -> None:
    torch.set_num_threads(1)


def test_presets_and_hw_sim_consistency() -> None:
    expected_transports = {
        "nvlink",
        "ib_400g",
        "rocev2_100g",
        "tcp_25g",
        "pcie_gen5_x16",
        "host_ddr5_staging",
    }
    assert expected_transports.issubset(TRANSPORT_PRESETS.keys())
    assert {"fp16", "fp8", "mla_fp8"}.issubset(KV_FORMAT_PRESETS.keys())

    # Llama-3 70B FP16 at 128K tokens (131,072) = 40.00 GiB (42,949.67296 decimal MB).
    res = simulate_kv_transfer(
        model="llama3_70b",
        hw="gb200_nvl72_gpu",
        transport="ib_400g",
        kv_format="fp16",
        seq_len=131072,
        mode="blocking",
    )
    roof = estimate_roofline(
        model="llama3_70b",
        hw="gb200_nvl72_gpu",
        precision="bf16",
        batch_size=1,
        seq_len=131072,
        disagg_pd=True,
    )
    assert math.isclose(res.payload_mb, roof.kv_cache_gb * 1000.0, rel_tol=1e-12)
    assert math.isclose(res.payload_mib, 40.0 * 1024.0, rel_tol=1e-12)
    assert math.isclose(
        res.prefill_compute_ms, roof.ttft_ms - roof.kv_transfer_ms, rel_tol=1e-12
    )
    assert res.offload_tier == "hbm_only"
    assert res.simulation_tag == SIMULATION_TAG


@pytest.mark.parametrize("transport_key", DEFAULT_SWEEP_TRANSPORTS)
@pytest.mark.parametrize("seq_len", [4096, 131072])
def test_pipelined_never_worse_than_blocking_invariant(
    transport_key: str, seq_len: int
) -> None:
    blk = simulate_kv_transfer(
        model="llama3_70b",
        hw="gb200_nvl72_gpu",
        transport=transport_key,
        kv_format="fp16",
        seq_len=seq_len,
        mode="blocking",
    )
    pip = simulate_kv_transfer(
        model="llama3_70b",
        hw="gb200_nvl72_gpu",
        transport=transport_key,
        kv_format="fp16",
        seq_len=seq_len,
        mode="pipelined",
    )

    assert math.isclose(blk.exposed_transfer_ms, blk.transfer_ms, rel_tol=1e-12)
    assert math.isclose(blk.overlapped_ms, 0.0, abs_tol=1e-12)
    assert math.isclose(pip.transfer_ms, blk.transfer_ms, rel_tol=1e-12)
    assert 0.0 <= pip.exposed_transfer_ms <= blk.exposed_transfer_ms + 1e-12
    assert math.isclose(
        pip.overlapped_ms, pip.transfer_ms - pip.exposed_transfer_ms, abs_tol=1e-12
    )
    assert pip.ttft_ms <= blk.ttft_ms + 1e-12
    assert math.isclose(
        pip.pct_of_ttft, 100.0 * pip.exposed_transfer_ms / pip.ttft_ms, rel_tol=1e-12
    )

    assert len(pip.schedule) == MODEL_PRESETS["llama3_70b"].n_layers
    prev_tx_start = -1.0
    for slot in pip.schedule:
        assert slot.tx_ready_ms <= slot.tx_start_ms + 1e-12
        assert slot.tx_start_ms <= slot.tx_end_ms + 1e-12
        assert slot.tx_end_ms <= slot.rx_done_ms + 1e-12
        assert slot.tx_start_ms >= prev_tx_start - 1e-12
        prev_tx_start = slot.tx_start_ms


def test_closed_form_single_hop_overlap_formula() -> None:
    # Fast link: only final layer's transfer time is exposed.
    fast_spec = TransportSpec(
        key="test_fast",
        label="Test Fast",
        raw_bw_gbs=1000.0,
        link_utilization=1.0,
        header_overhead_frac=0.0,
        handshake_us=0.0,
        per_chunk_overhead_us=0.0,
        max_chunk_mb=1024.0,
        staging_hops=1,
    )
    fast = simulate_kv_transfer(
        model="llama3_70b",
        hw="gb200_nvl72_gpu",
        transport=fast_spec,
        kv_format="fp16",
        seq_len=16384,
        mode="pipelined",
    )
    layer_tx_fast = fast.wire_transfer_ms / fast.n_layers
    assert layer_tx_fast < fast.prefill_compute_ms / fast.n_layers
    assert math.isclose(fast.exposed_transfer_ms, layer_tx_fast, rel_tol=1e-9)

    # Slow link: L * layer_tx - (L - 1) * layer_compute is exposed.
    slow_spec = TransportSpec(
        key="test_slow",
        label="Test Slow",
        raw_bw_gbs=1.0,
        link_utilization=1.0,
        header_overhead_frac=0.0,
        handshake_us=0.0,
        per_chunk_overhead_us=0.0,
        max_chunk_mb=1024.0,
        staging_hops=1,
    )
    slow = simulate_kv_transfer(
        model="llama3_70b",
        hw="gb200_nvl72_gpu",
        transport=slow_spec,
        kv_format="fp16",
        seq_len=4096,
        mode="pipelined",
    )
    layer_tx_slow = slow.wire_transfer_ms / slow.n_layers
    layer_c = slow.prefill_compute_ms / slow.n_layers
    assert layer_tx_slow > layer_c
    expected_exposed = slow.n_layers * layer_tx_slow - (slow.n_layers - 1) * layer_c
    assert math.isclose(slow.exposed_transfer_ms, expected_exposed, rel_tol=1e-9)


def test_multi_hop_store_and_forward_adds_extra_hop() -> None:
    one_hop = TransportSpec(
        key="h1",
        label="1-hop",
        raw_bw_gbs=50.0,
        link_utilization=1.0,
        header_overhead_frac=0.0,
        handshake_us=50.0,
        per_chunk_overhead_us=10.0,
        max_chunk_mb=64.0,
        staging_hops=1,
    )
    two_hop = TransportSpec(
        key="h2",
        label="2-hop",
        raw_bw_gbs=50.0,
        link_utilization=1.0,
        header_overhead_frac=0.0,
        handshake_us=50.0,
        per_chunk_overhead_us=10.0,
        max_chunk_mb=64.0,
        staging_hops=2,
    )
    r1 = simulate_kv_transfer("llama3_70b", "gb200_nvl72_gpu", one_hop, seq_len=16384, mode="pipelined")
    r2 = simulate_kv_transfer("llama3_70b", "gb200_nvl72_gpu", two_hop, seq_len=16384, mode="pipelined")
    single_hop_layer_ms = (r1.wire_transfer_ms + r1.chunk_overhead_ms) / r1.n_layers
    assert math.isclose(r2.exposed_transfer_ms - r1.exposed_transfer_ms, single_hop_layer_ms, rel_tol=1e-9)
    assert math.isclose(r2.transfer_ms - r1.transfer_ms, single_hop_layer_ms, rel_tol=1e-9)


def test_transport_ordering_and_mla_fp8_reduction() -> None:
    res_by_tr = {
        t: simulate_kv_transfer("llama3_70b", "gb200_nvl72_gpu", t, seq_len=131072, mode="blocking")
        for t in DEFAULT_SWEEP_TRANSPORTS
    }
    assert (
        res_by_tr["nvlink"].transfer_ms
        < res_by_tr["pcie_gen5_x16"].transfer_ms
        < res_by_tr["ib_400g"].transfer_ms
        < res_by_tr["host_ddr5_staging"].transfer_ms
        < res_by_tr["rocev2_100g"].transfer_ms
        < res_by_tr["tcp_25g"].transfer_ms
    )

    fp16 = simulate_kv_transfer(
        "deepseek_v4_1_flash_763b_a16b", "gb200_nvl72_gpu", "ib_400g",
        kv_format="fp16", seq_len=16384, prefill_gpus=8, mla_ratio_override=1.0,
    )
    fp8_no_mla = simulate_kv_transfer(
        "deepseek_v4_1_flash_763b_a16b", "gb200_nvl72_gpu", "ib_400g",
        kv_format="fp8", seq_len=16384, prefill_gpus=8, mla_ratio_override=1.0,
    )
    mla_fp8 = simulate_kv_transfer(
        "deepseek_v4_1_flash_763b_a16b", "gb200_nvl72_gpu", "ib_400g",
        kv_format="mla_fp8", seq_len=16384, prefill_gpus=8,
    )
    assert mla_fp8.mla_ratio_used == 8.0
    assert math.isclose(fp8_no_mla.payload_mb / mla_fp8.payload_mb, 8.0, rel_tol=1e-12)
    assert mla_fp8.payload_mb < fp8_no_mla.payload_mb < fp16.payload_mb


def test_wire_cast_overhead_and_chunking_sensitivity() -> None:
    native = simulate_kv_transfer(
        "llama3_70b", "gb200_nvl72_gpu", "ib_400g", kv_format="fp8",
        seq_len=16384, mode="blocking", quantize_on_wire=False,
    )
    cast = simulate_kv_transfer(
        "llama3_70b", "gb200_nvl72_gpu", "ib_400g", kv_format="fp8",
        seq_len=16384, mode="blocking", quantize_on_wire=True,
    )
    assert native.serialize_ms == 0.0 and native.dequant_ms == 0.0
    assert cast.serialize_ms > 0.0 and cast.dequant_ms == cast.serialize_ms
    n_elems = 2.0 * 80 * 16384 * 8 * 128
    expected_ser = (n_elems * 3.0 / 1e9) / (HARDWARE_PRESETS["gb200_nvl72_gpu"].hbm_bw_gbs * MEMORY_EFFICIENCY) * 1000.0
    assert math.isclose(cast.serialize_ms, expected_ser, rel_tol=1e-12)

    chunks = sweep_chunk_sizes(
        chunk_sizes_mb=(0.25, 1.0, 64.0, 537.0),
        transports=("ib_400g",),
        seq_len=131072,
    )
    for earlier, later in zip(chunks, chunks[1:]):
        assert earlier.total_chunks > later.total_chunks
        assert earlier.chunk_overhead_ms > later.chunk_overhead_ms
        assert earlier.transfer_ms > later.transfer_ms
        assert math.isclose(earlier.payload_mb, later.payload_mb, rel_tol=1e-12)
        assert math.isclose(earlier.wire_transfer_ms, later.wire_transfer_ms, rel_tol=1e-12)


def test_sweep_counts_and_input_validation() -> None:
    rows = sweep_kv_transfer(
        transports=("nvlink", "ib_400g"),
        context_lengths=(4096, 16384),
    )
    assert len(rows) == 8

    with pytest.raises(KeyError):
        simulate_kv_transfer("llama3_70b", "gb200_nvl72_gpu", "unknown_fabric")
    with pytest.raises(ValueError):
        simulate_kv_transfer("llama3_70b", "gb200_nvl72_gpu", "ib_400g", mode="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        simulate_kv_transfer("llama3_70b", "gb200_nvl72_gpu", "ib_400g", seq_len=0)
    with pytest.raises(ValueError):
        simulate_kv_transfer("llama3_70b", "gb200_nvl72_gpu", "ib_400g", chunk_size_mb=0.0)
    with pytest.raises(ValueError):
        simulate_kv_transfer("llama3_70b", "gb200_nvl72_gpu", "ib_400g", tp_efficiency=1.5)
    with pytest.raises(ValueError):
        TransportSpec("bad", "Bad", 10.0, 1.2, 0.0, 0.0, 0.0, 16.0)


def test_run_benchmark_markdown_output() -> None:
    report = run_benchmark()
    assert "analytical simulation, not hardware measurement" in report.lower()
    for t_key in DEFAULT_SWEEP_TRANSPORTS:
        assert f"`{t_key}`" in report
    for heading in (
        "## 1. Transport Fabric Assumptions",
        "## 2. Context-Length & Transport Sweep",
        "## 3. Serialization / Quantization Sweep",
        "## 4. Multi-GPU Prefill Node Sensitivity",
        "## 5. Per-Layer Chunking & Protocol Overhead",
    ):
        assert heading in report
    assert "MLA-FP8" in report
