"""Unit tests for GPU Fleet Orchestrator, vLLM AFD, Mooncake KV Router/EP, and DeepMind 2026 modules."""

from __future__ import annotations

import torch

from inference_frontier import (
    Gemma4SharedKVStack,
    Genie4WorldSimulator,
    MooncakeGlobalKVStore,
    benchmark_genie4_rollout,
    compute_chained_block_hashes,
    default_mixed_fleet,
    default_shifting_workload,
    generate_agent_workload,
    run_alphaevolve_router_search,
    simulate_afd_vs_colocated,
    simulate_gpu_fleet,
    simulate_kv_aware_cluster,
    simulate_mooncake_ep_rebalance,
)


def test_gpu_fleet_elastic_beats_static_and_drains_xid_faults():
    fleet = default_mixed_fleet()
    windows = default_shifting_workload()
    colo = simulate_gpu_fleet(fleet, windows, mode="colocated_static")
    disagg = simulate_gpu_fleet(fleet, windows, mode="disagg_static")
    elastic = simulate_gpu_fleet(fleet, windows, mode="dynamo_llmd_elastic")

    assert elastic.dropped_requests == 0
    assert elastic.faults_drained_cleanly == 2
    assert colo.dropped_requests > 0
    assert elastic.mean_ttft_ms < colo.mean_ttft_ms
    assert elastic.tpot_slo_attainment_pct >= colo.tpot_slo_attainment_pct
    assert disagg.total_gpus == elastic.total_gpus == 8


def test_vllm_afd_improves_long_context_moe_throughput():
    res = simulate_afd_vs_colocated(total_dies=16, attn_dies=10, context_len=32768, batch_size=128)
    assert res.afd_tok_s_per_die > res.colocated_tok_s_per_die
    assert res.throughput_gain_pct > 10.0


def test_mooncake_kv_store_and_cluster_router_outperform_rr():
    hashes = compute_chained_block_hashes(list(range(256)), block_size=64)
    assert len(hashes) == 4
    assert len(set(hashes)) == 4

    store = MooncakeGlobalKVStore(dram_blocks=2, nvme_blocks=4)
    store.put_blocks(hashes)
    d_hits, n_hits = store.lookup_prefix(hashes)
    assert d_hits + n_hits == 4

    reqs = generate_agent_workload(num_requests=72, num_sessions=6, arrival_rate_rps=22.0, seed=3)
    rr = simulate_kv_aware_cluster(reqs, num_workers=6, policy="round_robin")
    pure = simulate_kv_aware_cluster(reqs, num_workers=6, policy="pure_kv_affinity")
    smart = simulate_kv_aware_cluster(reqs, num_workers=6, policy="dynamo_llmd_mooncake")

    assert smart.total_effective_hit_rate > rr.total_effective_hit_rate
    assert smart.ttft_p50_ms < rr.ttft_p50_ms
    assert smart.worker_load_imbalance <= pure.worker_load_imbalance


def test_mooncake_ep_rebalance_cuts_straggler_tail():
    res = simulate_mooncake_ep_rebalance(num_ranks=8, num_experts=128, extra_replica_budget=16, seed=1)
    assert res.hot_experts_replicated > 0
    assert res.elastic_imbalance < res.static_imbalance
    assert res.elastic_p99_step_ms < res.static_p99_step_ms
    assert res.tail_speedup > 1.2


def test_gemma4_ple_and_type_safe_shared_kv_stack():
    torch.manual_seed(0)
    model = Gemma4SharedKVStack(
        vocab_size=256, d_model=64, n_heads=4, n_kv_heads=2, num_layers=12, num_shared_kv_layers=5, global_every=4
    )
    # Type-safety check: shared layers only share with matching attention type
    for idx, layer in enumerate(model.layers):
        if layer.share_kv:
            src_idx = model.kv_source_map[idx]
            assert src_idx < idx
            assert model.layers[src_idx].attn_type == layer.attn_type
            assert not model.layers[src_idx].share_kv

    ids = torch.randint(0, 256, (2, 24))
    out = model(ids)
    assert out.shape == (2, 24, 64)
    out.sum().backward()
    assert model.token_emb.weight.grad is not None

    sav = model.kv_cache_savings(seq_len=32768)
    assert sav["shared_kv_layers"] == 5
    assert sav["kv_savings_pct"] > 40.0


def test_genie4_world_model_anchoring_reduces_drift():
    sim = Genie4WorldSimulator(latent_dim=32, action_dim=6, prompt_dim=16)
    z = torch.randn((2, 32))
    a = torch.randn((2, 6))
    p = torch.randn((2, 16))
    z_next = sim.step(z, a, p, anchor_z=z)
    assert z_next.shape == (2, 32)

    bench = benchmark_genie4_rollout(horizon_steps=48, seed=0)
    assert bench.anchored_final_mse < bench.unanchored_final_mse
    assert bench.drift_reduction_ratio > 1.5
    assert bench.consistent_horizon_anchored >= bench.consistent_horizon_unanchored


def test_alphaevolve_router_search_improves_or_matches_baseline():
    reqs = generate_agent_workload(num_requests=48, num_sessions=6, arrival_rate_rps=28.0, seed=5)
    res = run_alphaevolve_router_search(reqs, num_workers=6, generations=4, population_size=4, seed=2)
    assert res.evaluations > 1
    assert res.evolved_ttft_p99_ms <= res.baseline_ttft_p99_ms
