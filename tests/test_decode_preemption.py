"""Tests for paged-KV decode-pool preemption, host DDR5 swap, and recompute policies."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from inference_frontier.decode_preemption import (
    PreemptionConfig,
    PreemptionPolicy,
    _build_layout_aware_profile,
    estimate_swap_time_ms,
    estimate_swap_vs_recompute,
    generate_long_output_burst_workload,
    run_benchmark,
    simulate_decode_preemption,
)
from inference_frontier.kv_transfer import TRANSPORT_PRESETS
from inference_frontier.paged_kv import KVPageLayout
from inference_frontier.slo_scheduler import SLORequest
from inference_frontier.traces import TraceRecord

_ALL_POLICIES: tuple[PreemptionPolicy, ...] = (
    "reject_only",
    "preempt_recompute",
    "preempt_swap_cpu",
    "adaptive_swap_or_recompute",
)


@pytest.fixture(autouse=True)
def _single_thread_torch() -> None:
    torch.set_num_threads(1)


def _make_layouts() -> tuple[KVPageLayout, KVPageLayout]:
    gqa = KVPageLayout.from_model_preset("llama3_70b", block_size=16, precision="fp8", mode="gqa")
    mla = KVPageLayout.from_model_preset(
        "llama3_70b", block_size=16, precision="fp8", mode="mla", mla_ratio=8.0
    )
    return gqa, mla


def test_swap_time_matches_pcie_gen5_x16_spec() -> None:
    tr = TRANSPORT_PRESETS["pcie_gen5_x16"]
    assert estimate_swap_time_ms(0, tr) == 0.0

    payload_bytes = 256_000_000  # 256 MB -> 4 chunks of 64 MB
    expected_ms = (
        (tr.handshake_us + 4 * tr.per_chunk_overhead_us) / 1000.0
        + (0.256 / tr.effective_bw_gbs) * 1000.0
    )
    assert estimate_swap_time_ms(payload_bytes, tr, host_ram_bw_gbs=450.0) == pytest.approx(expected_ms)

    # Capped by slower host RAM bandwidth.
    capped_ms = (
        (tr.handshake_us + 4 * tr.per_chunk_overhead_us) / 1000.0
        + (0.256 / 20.0) * 1000.0
    )
    assert estimate_swap_time_ms(payload_bytes, tr, host_ram_bw_gbs=20.0) == pytest.approx(capped_ms)


def test_breakeven_estimate_switches_between_swap_and_recompute() -> None:
    gqa, mla = _make_layouts()
    cfg = PreemptionConfig()
    tr = TRANSPORT_PRESETS[cfg.transport_key]
    gqa_prof = _build_layout_aware_profile(cfg, gqa)
    mla_prof = _build_layout_aware_profile(cfg, mla)

    # Short sequence riding inside a memory-bound decode batch favors marginal recompute.
    short_est = estimate_swap_vs_recompute(
        seq_len=128,
        layout=gqa,
        profile=gqa_prof,
        transport=tr,
        decode_ctx_lens=[1024] * 8,
        recompute_cost_mode="marginal",
    )
    assert short_est.t_recompute_ms < short_est.t_swap_ms
    assert short_est.chosen == "recompute"
    assert short_est.reason == "t_recompute_le_t_swap"

    # Long uncached sequence favors PCIe Gen5 x16 swap.
    long_gqa = estimate_swap_vs_recompute(
        seq_len=4096,
        layout=gqa,
        profile=gqa_prof,
        transport=tr,
        decode_ctx_lens=[1024] * 8,
        recompute_cost_mode="marginal",
    )
    assert long_gqa.t_swap_ms < long_gqa.t_recompute_ms
    assert long_gqa.chosen == "swap"
    assert long_gqa.reason == "t_swap_lt_t_recompute"

    # MLA-8.0x reduces swap payload and DMA time by ~8x relative to GQA-8.
    long_mla = estimate_swap_vs_recompute(
        seq_len=4096,
        layout=mla,
        profile=mla_prof,
        transport=tr,
        decode_ctx_lens=[1024] * 8,
        recompute_cost_mode="marginal",
    )
    assert long_gqa.swap_bytes / long_mla.swap_bytes == pytest.approx(8.0)
    assert long_mla.t_swap_ms < long_gqa.t_swap_ms / 7.0

    # High PCIe queue delay flips long sequence to recompute.
    congested = estimate_swap_vs_recompute(
        seq_len=1024,
        layout=gqa,
        profile=gqa_prof,
        transport=tr,
        decode_ctx_lens=[1024] * 8,
        queue_delay_ms=100.0,
        recompute_cost_mode="marginal",
    )
    assert congested.chosen == "recompute"
    assert congested.t_swap_ms >= 100.0

    # Full host DDR5 swap pool forces recompute fallback.
    host_full = estimate_swap_vs_recompute(
        seq_len=4096,
        layout=gqa,
        profile=gqa_prof,
        transport=tr,
        decode_ctx_lens=[1024] * 8,
        host_swap_used_bytes=1000,
        host_swap_capacity_bytes=1000,
    )
    assert host_full.chosen == "recompute"
    assert host_full.reason == "host_ddr5_full"

    # Fully cached radix prefix requires zero recompute compute.
    full_pfx = estimate_swap_vs_recompute(
        seq_len=1024,
        layout=gqa,
        profile=gqa_prof,
        transport=tr,
        matched_prefix_tokens=1024,
    )
    assert full_pfx.uncached_tokens == 0
    assert full_pfx.t_recompute_ms == 0.0
    assert full_pfx.h2d_bytes == 0
    assert full_pfx.chosen == "recompute"


@pytest.mark.parametrize("policy", _ALL_POLICIES)
@pytest.mark.parametrize("mode", ("gqa", "mla"))
def test_conservation_and_exhaustion_across_policies_and_layouts(
    policy: PreemptionPolicy,
    mode: str,
) -> None:
    layout = KVPageLayout.from_model_preset(
        "llama3_70b",
        block_size=16,
        precision="fp8",
        mode=mode,  # type: ignore[arg-type]
        mla_ratio=8.0 if mode == "mla" else None,
    )
    # Tight pool forcing 100% page exhaustion on long-output burst.
    reqs = generate_long_output_burst_workload(
        num_requests=28,
        mean_arrival_rate_rps=45.0,
        burst_rate_multiplier=6.0,
        long_output_frac=0.50,
        short_prompt_range=(128, 256),
        long_prompt_range=(256, 512),
        short_output_range=(32, 64),
        long_output_range=(256, 512),
        seed=7,
    )
    cfg = PreemptionConfig(high_watermark=1.0, low_watermark=1.0, token_budget=1024)
    res = simulate_decode_preemption(reqs, layout=layout, policy=policy, config=cfg, capacity_blocks=192)

    assert res.conservation_ok
    assert res.zero_starvation_ok
    assert res.final_allocated_blocks + res.final_free_blocks == res.capacity_blocks
    assert res.final_pinned_blocks == 0
    assert res.final_allocated_blocks == res.final_cached_idle_blocks
    assert res.final_host_swap_bytes == 0
    assert res.peak_block_utilization >= 0.99
    assert res.exhaustion_steps > 0

    if policy == "reject_only":
        assert res.preemption_count == 0
        assert res.swap_out_count == 0
        assert res.recompute_count == 0
        assert (res.rejected_requests + res.aborted_oom_requests) > 0
        assert res.completed_requests + res.rejected_requests + res.aborted_oom_requests == res.total_requests
    else:
        assert res.completed_requests == res.admissible_requests
        assert res.aborted_oom_requests == 0
        assert res.preemption_count > 0
        if policy == "preempt_recompute":
            assert res.swap_out_count == 0
            assert res.swap_in_count == 0
            assert res.total_swap_bytes == 0
            assert res.recompute_count == res.preemption_count
            assert res.total_recomputed_tokens > 0
            assert res.total_recompute_overhead_ms > 0.0
        elif policy == "preempt_swap_cpu":
            assert res.swap_out_count == res.swap_in_count
            assert res.swap_out_count > 0
            assert res.total_swap_bytes > 0
            assert res.peak_host_swap_mb > 0.0
            assert res.total_swap_overhead_ms > 0.0
        else:
            assert res.swap_out_count == res.swap_in_count
            assert res.swap_out_count + res.recompute_count == res.preemption_count


def test_starvation_prevention_via_age_escalation() -> None:
    gqa, _ = _make_layouts()
    # One early low-priority long request followed by a continuous stream of high-priority requests
    # that exceed the pool unless age/priority escalation protects the low-priority job.
    reqs: list[SLORequest] = [
        SLORequest(
            timestamp_ms=0.0,
            session_id="low-0",
            prefix_hash="",
            prompt_tokens=256,
            output_tokens=256,
            priority=0,
            slo_ttft_ms=10_000.0,
            slo_tpot_ms=200.0,
        )
    ]
    for i in range(18):
        reqs.append(
            SLORequest(
                timestamp_ms=15.0 * (i + 1),
                session_id=f"hi-{i}",
                prefix_hash="",
                prompt_tokens=256,
                output_tokens=160,
                priority=1,
                slo_ttft_ms=5_000.0,
                slo_tpot_ms=200.0,
            )
        )
    cfg = PreemptionConfig(starvation_age_ms=250.0, max_preemptions_per_req=2, token_budget=512)
    for policy in ("preempt_recompute", "preempt_swap_cpu", "adaptive_swap_or_recompute"):
        res = simulate_decode_preemption(reqs, layout=gqa, policy=policy, config=cfg, capacity_blocks=96)
        assert res.conservation_ok
        assert res.zero_starvation_ok
        assert res.completed_requests == len(reqs)
        # Shielded runners can still yield if >3 concurrently active sequences exceed 96 blocks.
        assert res.max_preemptions_single_req <= cfg.max_preemptions_per_req + 2


def test_reject_full_output_reservation_has_zero_oom_aborts() -> None:
    gqa, _ = _make_layouts()
    reqs = generate_long_output_burst_workload(
        num_requests=24,
        mean_arrival_rate_rps=50.0,
        long_output_frac=0.50,
        short_prompt_range=(128, 256),
        long_prompt_range=(256, 384),
        short_output_range=(64, 96),
        long_output_range=(256, 384),
        seed=11,
    )
    cfg = PreemptionConfig(reject_reserve_mode="prompt_plus_full_output")
    res = simulate_decode_preemption(reqs, layout=gqa, policy="reject_only", config=cfg, capacity_blocks=128)
    assert res.conservation_ok
    assert res.aborted_oom_requests == 0
    assert res.rejected_requests > 0
    assert res.preemption_count == 0


def test_host_ddr5_swap_cap_triggers_recompute_fallback() -> None:
    gqa, _ = _make_layouts()
    reqs = generate_long_output_burst_workload(
        num_requests=24,
        mean_arrival_rate_rps=50.0,
        long_output_frac=0.60,
        short_prompt_range=(128, 256),
        long_prompt_range=(256, 512),
        short_output_range=(48, 96),
        long_output_range=(256, 512),
        seed=19,
    )
    # 50 MB DDR5 swap cap holds < 1 GQA-8 victim (~80+ MB), forcing recompute fallback.
    cfg = PreemptionConfig(host_swap_capacity_mb=50.0)
    res = simulate_decode_preemption(
        reqs, layout=gqa, policy="preempt_swap_cpu", config=cfg, capacity_blocks=160
    )
    assert res.conservation_ok
    assert res.zero_starvation_ok
    assert res.preemption_count > 0
    assert res.host_full_fallback_count > 0
    assert res.recompute_count > 0
    assert res.peak_host_swap_mb <= 50.0


def test_adaptive_uses_both_swap_and_recompute_under_mixed_prefix_and_cap() -> None:
    gqa, _ = _make_layouts()
    # Mix short shared-prefix sequences (favor recompute) and long unique sequences (favor swap).
    reqs: list[SLORequest] = []
    for i in range(12):
        reqs.append(
            SLORequest(
                timestamp_ms=float(i * 4),
                session_id=f"s-{i}",
                prefix_hash="shared-sys" if i < 6 else f"uniq-{i}",
                prompt_tokens=256 if i < 6 else 512,
                output_tokens=48 if i < 6 else 384,
                priority=0 if i < 6 else 1,
                slo_ttft_ms=5000.0,
                slo_tpot_ms=200.0,
            )
        )
    # Use enough DDR5 for swap on long victims, plus marginal recompute for short/shared victims.
    cfg = PreemptionConfig(shared_prefix_tokens=256, recompute_cost_mode="marginal", token_budget=1024)
    res = simulate_decode_preemption(
        reqs, layout=gqa, policy="adaptive_swap_or_recompute", config=cfg, capacity_blocks=160
    )
    assert res.conservation_ok
    assert res.zero_starvation_ok
    assert res.completed_requests == len(reqs)
    assert res.preemption_count > 0
    assert res.recompute_count > 0
    assert res.swap_out_count > 0


def test_oversized_request_rejected_and_empty_and_trace_record_inputs() -> None:
    gqa, _ = _make_layouts()
    empty = simulate_decode_preemption([], layout=gqa, capacity_blocks=64)
    assert empty.total_requests == 0
    assert empty.conservation_ok
    assert empty.zero_starvation_ok

    # Mix TraceRecord (duck-typed without priority/SLO fields) + an oversized request.
    reqs = [
        TraceRecord(timestamp_ms=0.0, session_id="ok-0", prefix_hash="", prompt_tokens=128, output_tokens=32),
        TraceRecord(timestamp_ms=5.0, session_id="huge", prefix_hash="", prompt_tokens=2048, output_tokens=128),
        TraceRecord(timestamp_ms=10.0, session_id="ok-1", prefix_hash="", prompt_tokens=128, output_tokens=32),
    ]
    res = simulate_decode_preemption(reqs, layout=gqa, policy="adaptive_swap_or_recompute", capacity_blocks=64)
    assert res.conservation_ok
    assert res.zero_starvation_ok
    assert res.total_requests == 3
    assert res.admissible_requests == 2
    assert res.completed_requests == 2
    assert res.rejected_requests == 1


def test_block_size_16_vs_64_and_invalid_inputs() -> None:
    for bs in (16, 64):
        layout = KVPageLayout.from_model_preset("llama3_70b", block_size=bs, precision="fp8", mode="gqa")
        reqs = generate_long_output_burst_workload(
            num_requests=16, mean_arrival_rate_rps=40.0, long_output_frac=0.5, seed=3
        )
        cap_blks = 2048 // bs
        res = simulate_decode_preemption(
            reqs, layout=layout, policy="adaptive_swap_or_recompute", capacity_blocks=cap_blks
        )
        assert res.conservation_ok
        assert res.zero_starvation_ok

    gqa, _ = _make_layouts()
    with pytest.raises(ValueError):
        simulate_decode_preemption([], layout=gqa, policy="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        PreemptionConfig(high_watermark=0.5, low_watermark=0.8)
    with pytest.raises(ValueError):
        PreemptionConfig(swap_overlap_frac=1.0)
    with pytest.raises(KeyError):
        simulate_decode_preemption([], layout=gqa, config=PreemptionConfig(transport_key="nope"))


def test_mla_beats_gqa_at_fixed_hbm_budget() -> None:
    gqa, mla = _make_layouts()
    reqs = generate_long_output_burst_workload(
        num_requests=32,
        mean_arrival_rate_rps=32.0,
        burst_rate_multiplier=5.0,
        long_output_frac=0.45,
        seed=2026,
    )
    cfg = replace(PreemptionConfig(), token_budget=512)
    gqa_res = simulate_decode_preemption(reqs, layout=gqa, policy="preempt_swap_cpu", config=cfg, pool_mb=1536.0)
    mla_res = simulate_decode_preemption(reqs, layout=mla, policy="preempt_swap_cpu", config=cfg, pool_mb=1536.0)

    assert gqa_res.conservation_ok and mla_res.conservation_ok
    assert gqa_res.zero_starvation_ok and mla_res.zero_starvation_ok
    assert mla_res.capacity_blocks > gqa_res.capacity_blocks * 7
    assert gqa_res.preemption_count > mla_res.preemption_count
    assert mla_res.preemption_count == 0
    assert mla_res.makespan_ms < gqa_res.makespan_ms
    assert mla_res.output_tok_s > gqa_res.output_tok_s
    assert mla_res.goodput_pct >= gqa_res.goodput_pct
    assert mla_res.max_wait_ms < gqa_res.max_wait_ms


def test_run_benchmark_markdown_contract() -> None:
    md = run_benchmark()
    assert "### " in md
    assert "\n## " not in f"\n{md}"
    assert "analytical simulation, not hardware measurement" in md.lower()
    assert "reject_only" in md
    assert "preempt_recompute" in md
    assert "preempt_swap_cpu" in md
    assert "adaptive_swap_or_recompute" in md
    assert "GQA" in md and "MLA" in md
