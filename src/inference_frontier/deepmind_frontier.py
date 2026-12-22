"""Google DeepMind & Frontier Lab 2026 Reference Implementations & Benchmarks.

CPU-verifiable PyTorch implementations of three major 2026 Google DeepMind
architectural & algorithmic breakthroughs:
  1. Gemma 4 Per-Layer Embeddings (PLE) + Type-Safe Cross-Layer Shared KV Cache
     (arXiv:2607.02770): sliding-window layers share KV only with preceding local
     layers, global layers share KV only with preceding global layers (dual RoPE).
  2. Genie 4 Interactive World Model Dynamics (Oct–Nov 2026): action-conditioned
     spatiotemporal latent predictor with live prompt-steering cross-attention and
     keyframe anchor conditioning to curb long-horizon rollout drift (2x horizon).
  3. AlphaEvolve Closed-Loop Evolutionary Policy Search (May–Nov 2026): automated
     evaluator-driven evolutionary search over KV-cache-aware routing policies.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from inference_frontier.kv_router_mooncake import simulate_kv_aware_cluster
from inference_frontier.mla_kv import apply_rope
from inference_frontier.pd_scheduler import Request


# ---------------------------------------------------------------------------
# 1. Google DeepMind Gemma 4: Per-Layer Embeddings (PLE) + Shared KV Cache
# ---------------------------------------------------------------------------


class Gemma4Layer(nn.Module):
    """Single Gemma 4 transformer block with optional Cross-Layer KV Sharing and PLE."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        ple_dim: int = 32,
        attn_type: Literal["sliding", "global"] = "sliding",
        window_size: int = 16,
        share_kv: bool = False,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0 or n_heads % n_kv_heads != 0:
            raise ValueError("Invalid d_model / n_heads / n_kv_heads ratio")
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = d_model // n_heads
        self.group_size = n_heads // n_kv_heads
        self.attn_type = attn_type
        self.window_size = window_size
        self.share_kv = share_kv
        self.rope_base = 10000.0 if attn_type == "sliding" else 1_000_000.0
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.q_proj = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        if not share_kv:
            self.k_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
            self.v_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        else:
            self.k_proj = None
            self.v_proj = None
        self.o_proj = nn.Linear(n_heads * self.head_dim, d_model, bias=False)

        # SwiGLU FFN
        ffn_dim = d_model * 2
        self.gate_proj = nn.Linear(d_model, ffn_dim, bias=False)
        self.up_proj = nn.Linear(d_model, ffn_dim, bias=False)
        self.down_proj = nn.Linear(ffn_dim, d_model, bias=False)

        # Per-Layer Embedding (PLE) gated residual adapter (Gemma 4 E2B/E4B style)
        self.ple_gate = nn.Linear(d_model, ple_dim, bias=False)
        self.ple_proj = nn.Linear(ple_dim, d_model, bias=False)

    @staticmethod
    def _rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)

    def forward(
        self,
        x: torch.Tensor,
        ple_vec: torch.Tensor,
        shared_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        bsz, seq_len, _ = x.shape
        h = self._rms_norm(x)
        q = self.q_proj(h).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        q = apply_rope(q, base=self.rope_base)

        if self.share_kv:
            if shared_kv is None:
                raise ValueError("shared_kv must be provided when share_kv=True")
            k, v = shared_kv
        else:
            assert self.k_proj is not None and self.v_proj is not None
            k = self.k_proj(h).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
            v = self.v_proj(h).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
            k = apply_rope(k, base=self.rope_base)

        k_exp = k.repeat_interleave(self.group_size, dim=1)
        v_exp = v.repeat_interleave(self.group_size, dim=1)

        scores = torch.matmul(q, k_exp.transpose(-2, -1)) * self.scale
        pos = torch.arange(seq_len, device=x.device)
        dist = pos[:, None] - pos[None, :]
        mask = dist < 0
        if self.attn_type == "sliding":
            mask = mask | (dist >= self.window_size)
        scores = scores.masked_fill(mask, float("-inf"))
        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, v_exp).transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        x = x + self.o_proj(out)

        # SwiGLU residual
        h2 = self._rms_norm(x)
        x = x + self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))

        # Per-Layer Embedding (PLE) gated residual update
        ple_update = self.ple_proj(F.gelu(self.ple_gate(self._rms_norm(x))) * ple_vec)
        x = x + ple_update
        return x, (k, v)


class Gemma4SharedKVStack(nn.Module):
    """Multi-layer Gemma 4 stack enforcing type-safe sliding/global cross-layer KV sharing."""

    def __init__(
        self,
        vocab_size: int = 512,
        d_model: int = 64,
        n_heads: int = 4,
        n_kv_heads: int = 2,
        num_layers: int = 12,
        num_shared_kv_layers: int = 5,
        ple_dim: int = 24,
        global_every: int = 4,
        window_size: int = 16,
    ) -> None:
        super().__init__()
        if not (0 <= num_shared_kv_layers < num_layers):
            raise ValueError("num_shared_kv_layers must be in [0, num_layers - 1]")
        self.num_layers = num_layers
        self.num_shared_kv_layers = num_shared_kv_layers
        self.n_kv_heads = n_kv_heads
        self.head_dim = d_model // n_heads
        self.ple_dim = ple_dim

        self.token_emb = nn.Embedding(vocab_size, d_model)
        # Per-layer embedding table (can live in CPU DRAM/offloaded on edge devices)
        self.ple_embs = nn.ModuleList([nn.Embedding(vocab_size, ple_dim) for _ in range(num_layers)])

        first_shared = num_layers - num_shared_kv_layers
        self.layers = nn.ModuleList()
        self.kv_source_map: list[int] = []
        last_non_shared: dict[str, int] = {}

        for idx in range(num_layers):
            atype: Literal["sliding", "global"] = "global" if ((idx + 1) % global_every == 0) else "sliding"
            can_share = (idx >= first_shared) and (atype in last_non_shared)
            layer = Gemma4Layer(
                d_model=d_model,
                n_heads=n_heads,
                n_kv_heads=n_kv_heads,
                ple_dim=ple_dim,
                attn_type=atype,
                window_size=window_size,
                share_kv=can_share,
            )
            self.layers.append(layer)
            if can_share:
                self.kv_source_map.append(last_non_shared[atype])
            else:
                self.kv_source_map.append(idx)
                last_non_shared[atype] = idx

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.token_emb(input_ids)
        kv_bank: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        for idx, layer in enumerate(self.layers):
            ple_vec = self.ple_embs[idx](input_ids)
            src = self.kv_source_map[idx]
            if layer.share_kv:
                x, _ = layer(x, ple_vec, shared_kv=kv_bank[src])
            else:
                x, kv = layer(x, ple_vec)
                kv_bank[idx] = kv
        return x

    def kv_cache_savings(self, seq_len: int = 32768, dtype_bytes: int = 2) -> dict[str, float | int]:
        unique_kv_layers = sum(1 for layer in self.layers if not layer.share_kv)
        bytes_per_layer = seq_len * 2 * self.n_kv_heads * self.head_dim * dtype_bytes
        standard_mb = (self.num_layers * bytes_per_layer) / 1e6
        shared_mb = (unique_kv_layers * bytes_per_layer) / 1e6
        return {
            "total_layers": self.num_layers,
            "unique_kv_layers": unique_kv_layers,
            "shared_kv_layers": self.num_layers - unique_kv_layers,
            "standard_kv_mb": standard_mb,
            "shared_kv_mb": shared_mb,
            "kv_savings_pct": (1.0 - unique_kv_layers / float(self.num_layers)) * 100.0,
        }


# ---------------------------------------------------------------------------
# 2. Google DeepMind Genie 4: Action-Conditioned Latent World Simulator
# ---------------------------------------------------------------------------


class Genie4WorldSimulator(nn.Module):
    """Action + live-prompt-steered latent world model with keyframe drift anchoring."""

    def __init__(self, latent_dim: int = 48, action_dim: int = 8, prompt_dim: int = 32) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.action_enc = nn.Linear(action_dim, latent_dim)
        self.prompt_enc = nn.Linear(prompt_dim, latent_dim)
        self.dynamics = nn.Sequential(
            nn.Linear(latent_dim * 2, latent_dim * 2),
            nn.SiLU(),
            nn.Linear(latent_dim * 2, latent_dim),
        )
        # Residual stability scaling mimicking Genie 4's anchored continuity head
        self.anchor_gate = nn.Linear(latent_dim * 2, latent_dim)

    def step(
        self,
        z_t: torch.Tensor,
        action_t: torch.Tensor,
        prompt_emb: torch.Tensor,
        anchor_z: torch.Tensor | None = None,
        anchor_strength: float = 0.25,
    ) -> torch.Tensor:
        act = self.action_enc(action_t)
        prm = self.prompt_enc(prompt_emb)
        cond = act + prm
        delta = 0.1 * torch.tanh(self.dynamics(torch.cat((z_t, cond), dim=-1)))
        z_next = z_t + delta
        if anchor_z is not None:
            g = torch.sigmoid(self.anchor_gate(torch.cat((z_next, anchor_z), dim=-1))) * anchor_strength
            z_next = (1.0 - g) * z_next + g * anchor_z
        return z_next


@dataclass(frozen=True)
class Genie4RolloutBenchmark:
    """Comparison of unanchored (Genie 3-style) vs. anchored (Genie 4-style) world rollout."""

    horizon_steps: int
    unanchored_final_mse: float
    anchored_final_mse: float
    drift_reduction_ratio: float
    consistent_horizon_unanchored: int
    consistent_horizon_anchored: int


def benchmark_genie4_rollout(
    horizon_steps: int = 48,
    drift_threshold: float = 0.08,
    seed: int = 0,
) -> Genie4RolloutBenchmark:
    """Measure long-horizon latent world-model stability with periodic keyframe anchoring."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    sim = Genie4WorldSimulator(latent_dim=48, action_dim=8, prompt_dim=32)

    z0 = torch.randn((4, 48), generator=gen) * 0.5
    prompt_a = torch.randn((4, 32), generator=gen) * 0.5
    prompt_b = torch.randn((4, 32), generator=gen) * 0.5
    actions = torch.randn((horizon_steps, 4, 8), generator=gen) * 0.5

    # Ground-truth noise-free trajectory under live mid-session prompt steering at t=horizon//2
    z_true_seq: list[torch.Tensor] = []
    z_cur = z0.clone()
    with torch.no_grad():
        for t in range(horizon_steps):
            prm = prompt_a if t < horizon_steps // 2 else prompt_b
            z_cur = sim.step(z_cur, actions[t], prm, anchor_z=None)
            z_true_seq.append(z_cur.clone())

        # Autoregressive rollout with per-step quantization/sampling perturbation
        z_un = z0.clone()
        z_an = z0.clone()
        cons_un = horizon_steps
        cons_an = horizon_steps
        for t in range(horizon_steps):
            prm = prompt_a if t < horizon_steps // 2 else prompt_b
            noise = torch.randn((4, 48), generator=gen) * 0.055
            z_un = sim.step(z_un, actions[t], prm, anchor_z=None) + noise
            # Genie 4 style periodic anchor re-conditioning every 4 steps
            anchor = z_true_seq[t] if (t % 4 == 0) else None
            z_an = sim.step(z_an, actions[t], prm, anchor_z=anchor, anchor_strength=0.45) + noise

            mse_un = float(F.mse_loss(z_un, z_true_seq[t]).item())
            mse_an = float(F.mse_loss(z_an, z_true_seq[t]).item())
            if cons_un == horizon_steps and mse_un > drift_threshold:
                cons_un = t
            if cons_an == horizon_steps and mse_an > drift_threshold:
                cons_an = t

    final_un = float(F.mse_loss(z_un, z_true_seq[-1]).item())
    final_an = float(F.mse_loss(z_an, z_true_seq[-1]).item())
    return Genie4RolloutBenchmark(
        horizon_steps=horizon_steps,
        unanchored_final_mse=final_un,
        anchored_final_mse=final_an,
        drift_reduction_ratio=final_un / max(final_an, 1e-12),
        consistent_horizon_unanchored=cons_un,
        consistent_horizon_anchored=cons_an,
    )


# ---------------------------------------------------------------------------
# 3. Google DeepMind AlphaEvolve: Evolutionary KV-Router Policy Discovery
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AlphaEvolveResult:
    """Result of closed-loop AlphaEvolve-style evolutionary search over KV router weights."""

    generations: int
    evaluations: int
    baseline_params: tuple[float, float, float]
    best_params: tuple[float, float, float]
    baseline_ttft_p99_ms: float
    evolved_ttft_p99_ms: float
    p99_improvement_pct: float
    evolved_imbalance: float


def run_alphaevolve_router_search(
    requests: Sequence[Request],
    *,
    num_workers: int = 6,
    generations: int = 8,
    population_size: int = 6,
    seed: int = 0,
) -> AlphaEvolveResult:
    """AlphaEvolve-style closed-loop evaluator search for Dynamo/llm-d KV-router weights.

    Evolves ``(alpha_hit, beta_queue, gamma_rdma)`` using an automated multi-objective
    evaluator minimizing ``ttft_p99_ms + 8.0 * max(0, imbalance - 1.35)``.
    """
    rng = np.random.default_rng(seed)

    def _eval(params: tuple[float, float, float]) -> tuple[float, float, float]:
        a, b, g = params
        res = simulate_kv_aware_cluster(
            requests,
            num_workers=num_workers,
            policy="dynamo_llmd_mooncake",
            alpha_hit=a,
            beta_queue=b,
            gamma_rdma=g,
        )
        obj = res.ttft_p99_ms + 8.0 * max(0.0, res.worker_load_imbalance - 1.35)
        return obj, res.ttft_p99_ms, res.worker_load_imbalance

    baseline = (1.0, 0.005, 0.05)  # Hand-tuned cache-heavy baseline
    base_obj, base_p99, base_imb = _eval(baseline)

    archive: list[tuple[float, float, float, tuple[float, float, float]]] = [
        (base_obj, base_p99, base_imb, baseline)
    ]
    evals = 1

    for gen_idx in range(generations):
        step_scale = 0.55 * (0.82**gen_idx)
        # Keep top-2 elites as parents (AlphaEvolve island elitism)
        archive.sort(key=lambda item: item[0])
        parents = archive[: min(2, len(archive))]
        for _ in range(population_size):
            parent_params = parents[int(rng.integers(0, len(parents)))][3]
            cand = (
                float(np.clip(parent_params[0] + rng.normal(0.0, 0.45 * step_scale), 0.1, 3.0)),
                float(np.clip(parent_params[1] * math.exp(float(rng.normal(0.0, 0.8 * step_scale))), 0.001, 0.25)),
                float(np.clip(parent_params[2] + rng.normal(0.0, 0.25 * step_scale), 0.0, 1.5)),
            )
            obj, p99, imb = _eval(cand)
            evals += 1
            archive.append((obj, p99, imb, cand))

    archive.sort(key=lambda item: item[0])
    _, best_p99, best_imb, best_params = archive[0]
    imp_pct = ((base_p99 - best_p99) / max(base_p99, 1e-9)) * 100.0
    return AlphaEvolveResult(
        generations=generations,
        evaluations=evals,
        baseline_params=baseline,
        best_params=best_params,
        baseline_ttft_p99_ms=base_p99,
        evolved_ttft_p99_ms=best_p99,
        p99_improvement_pct=imp_pct,
        evolved_imbalance=best_imb,
    )
