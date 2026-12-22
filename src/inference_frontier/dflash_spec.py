"""DFlash Block-Diffusion Speculative Decoding (`arXiv:2602.06036`, ICML 2026).

Includes:
- `exact_speculative_verify`: Lossless multi-token rejection sampling preserving
  the exact target distribution (accept w.p. `min(1, p/q)`, resample from
  `norm(max(0, p - q))` on first rejection, else sample bonus token from target).
- `dflash_early_position_loss`: Exponentially decayed position weighting
  `w_k = exp(-k / gamma)` emphasizing earlier draft positions.
- `DFlashBlockDrafter`: Lightweight parallel block-diffusion drafter with target
  hidden-state KV injection into every draft layer's K/V projections.
- `simulate_dflash_vs_eagle`: Exact expected acceptance length
  `tau = (1 - alpha^(B+1)) / (1 - alpha)` and speedup comparison against serial
  EAGLE-style autoregressive drafting.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class SpecVerifyResult:
    """Output of exact lossless speculative verification."""

    tokens: torch.Tensor  # 1D long tensor of emitted tokens (accepted + correction/bonus)
    num_accepted: int  # Number of accepted draft tokens in [0, B]
    accepted_all: bool
    reject_index: Optional[int]  # First rejected slot in [0, B-1], or None
    bonus_token: Optional[int]  # Sampled bonus token when accepted_all and p_target has B+1 rows
    accept_probs: torch.Tensor  # 1D float64 tensor of min(1, p_k[t_k] / q_k[t_k]) for each slot


def _normalize_probs(p: torch.Tensor, name: str) -> torch.Tensor:
    pf = p.to(dtype=torch.float64)
    if (pf < -1e-9).any():
        raise ValueError(f"{name} contains negative probabilities")
    pf = pf.clamp_min(0.0)
    sums = pf.sum(dim=-1, keepdim=True)
    if (sums <= 0.0).any():
        raise ValueError(f"{name} has a row with zero total probability mass")
    return pf / sums


def exact_speculative_verify(
    p_target: torch.Tensor,
    q_draft: torch.Tensor,
    draft_tokens: Union[torch.Tensor, Sequence[int]],
    generator: Optional[torch.Generator] = None,
) -> SpecVerifyResult:
    """Exact lossless multi-token speculative rejection sampling.

    Args:
        p_target: Target probability distributions of shape `(B+1, V)` (or `(B, V)`
            when no bonus-token distribution is provided).
        q_draft: Draft probability distributions of shape `(B, V)`.
        draft_tokens: Proposed draft token IDs of length `B`.
        generator: Optional `torch.Generator` for reproducible sampling.

    Returns:
        `SpecVerifyResult` whose emitted tokens follow the exact target marginals.
    """
    if q_draft.ndim != 2 or p_target.ndim != 2:
        raise ValueError("p_target and q_draft must be 2D tensors (seq, vocab)")

    block_size, vocab_size = q_draft.shape
    if p_target.shape[1] != vocab_size:
        raise ValueError("p_target and q_draft must share vocab size")
    if p_target.shape[0] not in (block_size, block_size + 1):
        raise ValueError(
            f"p_target must have {block_size} or {block_size + 1} rows, got {p_target.shape[0]}"
        )

    draft_t = torch.as_tensor(draft_tokens, dtype=torch.long, device=q_draft.device)
    if draft_t.ndim != 1 or draft_t.shape[0] != block_size:
        raise ValueError(f"draft_tokens must have shape ({block_size},)")

    p = _normalize_probs(p_target, "p_target")
    q = _normalize_probs(q_draft, "q_draft")

    emitted = []
    accept_probs = torch.empty(block_size, dtype=torch.float64, device=p.device)
    for k in range(block_size):
        tok = int(draft_t[k].item())
        p_tok = float(p[k, tok].item())
        q_tok = float(q[k, tok].item())
        if q_tok <= 0.0:
            alpha = 1.0 if p_tok > 0.0 else 0.0
        else:
            alpha = min(1.0, p_tok / q_tok)
        accept_probs[k] = alpha

    reject_index: Optional[int] = None
    bonus_token: Optional[int] = None
    num_accepted = 0

    for k in range(block_size):
        tok = int(draft_t[k].item())
        u = float(torch.rand((), generator=generator, device=p.device, dtype=torch.float64).item())
        if u <= float(accept_probs[k].item()):
            emitted.append(tok)
            num_accepted += 1
        else:
            reject_index = k
            residual = (p[k] - q[k]).clamp_min(0.0)
            res_sum = residual.sum()
            if float(res_sum.item()) <= 0.0:
                resample_dist = p[k]
            else:
                resample_dist = residual / res_sum
            resampled = int(
                torch.multinomial(resample_dist, num_samples=1, generator=generator).item()
            )
            emitted.append(resampled)
            break

    accepted_all = reject_index is None
    if accepted_all and p.shape[0] == block_size + 1:
        bonus_token = int(
            torch.multinomial(p[block_size], num_samples=1, generator=generator).item()
        )
        emitted.append(bonus_token)

    return SpecVerifyResult(
        tokens=torch.tensor(emitted, dtype=torch.long, device=p.device),
        num_accepted=num_accepted,
        accepted_all=accepted_all,
        reject_index=reject_index,
        bonus_token=bonus_token,
        accept_probs=accept_probs,
    )


def early_position_weights(
    block_size: int,
    gamma: float = 4.0,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Compute exponentially decayed early-position weights `w_k = exp(-k / gamma)`."""
    if block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")
    if gamma <= 0.0:
        raise ValueError(f"gamma must be positive, got {gamma}")
    positions = torch.arange(block_size, device=device, dtype=dtype)
    return torch.exp(-positions / gamma)


def dflash_early_position_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    gamma: float = 4.0,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Early-position exponentially weighted cross-entropy for parallel block drafting.

    Weights slot `k` by `w_k = exp(-k / gamma)` (normalized across positions)
    so the drafter prioritizes earlier slots whose rejection invalidates the tail.

    Supports `logits` of shape `(batch, block_size, vocab)` or `(block_size, vocab)`
    with matching `targets` of shape `(batch, block_size)` or `(block_size,)`.
    """
    if logits.ndim == 2:
        logits_3d = logits.unsqueeze(0)
        targets_2d = targets.unsqueeze(0)
    elif logits.ndim == 3:
        logits_3d = logits
        targets_2d = targets
    else:
        raise ValueError(f"Expected logits with 2 or 3 dims, got shape {tuple(logits.shape)}")

    batch_size, block_size, vocab_size = logits_3d.shape
    if targets_2d.shape != (batch_size, block_size):
        raise ValueError(
            f"Expected targets shape {(batch_size, block_size)}, got {tuple(targets_2d.shape)}"
        )

    weights = early_position_weights(
        block_size, gamma=gamma, device=logits.device, dtype=logits.dtype
    )  # (B,)

    ce = F.cross_entropy(
        logits_3d.reshape(-1, vocab_size),
        targets_2d.reshape(-1),
        reduction="none",
        ignore_index=ignore_index,
    ).view(batch_size, block_size)

    valid_mask = (targets_2d != ignore_index).to(dtype=logits.dtype)
    weighted_mask = valid_mask * weights.unsqueeze(0)
    denom = weighted_mask.sum()
    if float(denom.item()) == 0.0:
        return ce.sum() * 0.0
    return (ce * weighted_mask).sum() / denom


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return x * rms * self.weight


class _DFlashDraftLayer(nn.Module):
    """Single parallel draft layer with target hidden-state KV injection.

    Queries originate strictly from the parallel draft block tokens `X_d`, while
    Keys and Values are projected from the concatenation `[C_target, X_d]` so
    every draft layer directly attends to the fused target context features.
    """

    def __init__(self, d_model: int, num_heads: int, mlp_ratio: float = 2.0) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads})")
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.norm_q = _RMSNorm(d_model)
        self.norm_ctx = _RMSNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        hidden_dim = int(d_model * mlp_ratio)
        self.norm_ffn = _RMSNorm(d_model)
        self.gate_proj = nn.Linear(d_model, hidden_dim, bias=False)
        self.up_proj = nn.Linear(d_model, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, d_model, bias=False)

    def forward(self, x_draft: torch.Tensor, target_ctx: torch.Tensor) -> torch.Tensor:
        batch, block_len, _ = x_draft.shape
        ctx_len = target_ctx.shape[1]

        q_in = self.norm_q(x_draft)
        # Inject fused target context hidden states into K and V of EVERY draft layer.
        kv_in = torch.cat([self.norm_ctx(target_ctx), q_in], dim=1)  # (batch, ctx + B, d_model)
        kv_len = ctx_len + block_len

        q = self.q_proj(q_in).view(batch, block_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(kv_in).view(batch, kv_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(kv_in).view(batch, kv_len, self.num_heads, self.head_dim).transpose(1, 2)

        # Bidirectional attention across the entire draft block + full target KV context.
        attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        attn_out = attn_out.transpose(1, 2).contiguous().view(batch, block_len, self.d_model)
        x = x_draft + self.o_proj(attn_out)

        # SwiGLU feed-forward network.
        h = self.norm_ffn(x)
        x = x + self.down_proj(F.silu(self.gate_proj(h)) * self.up_proj(h))
        return x


class DFlashBlockDrafter(nn.Module):
    """Lightweight parallel block-diffusion drafter with target KV injection.

    Generates all `block_size` draft token logit distributions in ONE parallel
    forward pass, conditioned on target hidden states injected into every layer's
    key/value projections (`arXiv:2602.06036`).
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 64,
        block_size: int = 8,
        num_layers: int = 2,
        num_heads: int = 4,
        target_dim: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.block_size = block_size
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.target_dim = d_model if target_dim is None else target_dim

        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.slot_emb = nn.Parameter(torch.randn(1, block_size, d_model) * 0.02)

        # Fuse target hidden features into shared context KV space.
        self.ctx_proj = nn.Linear(self.target_dim, d_model, bias=False)
        self.ctx_norm = _RMSNorm(d_model)

        self.layers = nn.ModuleList(
            [_DFlashDraftLayer(d_model=d_model, num_heads=num_heads) for _ in range(num_layers)]
        )
        self.final_norm = _RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def fuse_target_context(self, target_hidden: torch.Tensor) -> torch.Tensor:
        """Project and normalize target hidden states for per-layer KV injection."""
        if target_hidden.ndim != 3:
            raise ValueError(
                f"Expected target_hidden of shape (batch, ctx_len, target_dim), got {tuple(target_hidden.shape)}"
            )
        if target_hidden.shape[-1] != self.target_dim:
            raise ValueError(
                f"Expected target_dim={self.target_dim}, got {target_hidden.shape[-1]}"
            )
        return self.ctx_norm(self.ctx_proj(target_hidden))

    def forward(
        self,
        draft_tokens: torch.Tensor,
        target_hidden: torch.Tensor,
    ) -> torch.Tensor:
        """Predict logits for all `block_size` draft slots in a single parallel pass.

        Args:
            draft_tokens: Long tensor `(batch, block_size)` (e.g., anchor + masked slots).
            target_hidden: Target hidden states `(batch, ctx_len, target_dim)`.

        Returns:
            Logits tensor of shape `(batch, block_size, vocab_size)`.
        """
        if draft_tokens.ndim != 2 or draft_tokens.shape[1] != self.block_size:
            raise ValueError(
                f"Expected draft_tokens shape (batch, {self.block_size}), got {tuple(draft_tokens.shape)}"
            )
        if target_hidden.shape[0] != draft_tokens.shape[0]:
            raise ValueError("Batch size mismatch between draft_tokens and target_hidden")

        x = self.token_emb(draft_tokens) + self.slot_emb
        target_ctx = self.fuse_target_context(target_hidden)
        for layer in self.layers:
            x = layer(x, target_ctx)
        return self.lm_head(self.final_norm(x))


def expected_accepted_length(block_len: int, accept_rate: float) -> float:
    """Exact expected tokens per verification step: `tau = (1 - alpha^(B+1)) / (1 - alpha)`."""
    if block_len < 0:
        raise ValueError(f"block_len must be non-negative, got {block_len}")
    if not (0.0 <= accept_rate <= 1.0):
        raise ValueError(f"accept_rate must be in [0, 1], got {accept_rate}")
    if accept_rate == 1.0:
        return float(block_len + 1)
    return float((1.0 - (accept_rate ** (block_len + 1))) / (1.0 - accept_rate))


def simulate_dflash_vs_eagle(
    block_size: int = 8,
    accept_rate_dflash: float = 0.78,
    accept_rate_eagle: float = 0.80,
    draft_cost_ratio: float = 0.04,
    serial_steps_eagle: int = 4,
) -> Dict[str, float]:
    """Compare theoretical throughput and speedup of parallel DFlash vs serial EAGLE.

    In units of 1 target forward pass:
      - DFlash drafts all `block_size` tokens in **1** parallel forward pass:
        cycle cost = `1.0 + draft_cost_ratio`.
      - EAGLE drafts `serial_steps_eagle` tokens in `K` serial forward passes:
        cycle cost = `1.0 + serial_steps_eagle * draft_cost_ratio`.
    """
    tau_dflash = expected_accepted_length(block_size, accept_rate_dflash)
    tau_eagle = expected_accepted_length(serial_steps_eagle, accept_rate_eagle)

    cost_dflash = 1.0 + draft_cost_ratio
    cost_eagle = 1.0 + serial_steps_eagle * draft_cost_ratio

    speedup_dflash = tau_dflash / cost_dflash
    speedup_eagle = tau_eagle / cost_eagle

    return {
        "block_size": float(block_size),
        "serial_steps_eagle": float(serial_steps_eagle),
        "draft_passes_dflash": 1.0,
        "draft_passes_eagle": float(serial_steps_eagle),
        "draft_cost_ratio": float(draft_cost_ratio),
        "accept_rate_dflash": float(accept_rate_dflash),
        "accept_rate_eagle": float(accept_rate_eagle),
        "tau_dflash": tau_dflash,
        "tau_eagle": tau_eagle,
        "cycle_cost_dflash": cost_dflash,
        "cycle_cost_eagle": cost_eagle,
        "speedup_dflash": speedup_dflash,
        "speedup_eagle": speedup_eagle,
        "dflash_vs_eagle_ratio": speedup_dflash / speedup_eagle,
    }


def expected_accepted_length_vector(accept_rates: Sequence[float]) -> float:
    """Exact expected accepted tokens per cycle for position-varying ``alpha[0..B-1]``.

    With per-slot acceptance probabilities ``alpha_0, ..., alpha_{B-1}``, the expected
    number of emitted tokens (accepted draft tokens + 1 correction/bonus token) is:
        ``tau = 1 + sum_{k=0}^{B-1} prod_{j=0}^{k} alpha_j``.
    """
    tau = 1.0
    prefix_prod = 1.0
    for idx, rate in enumerate(accept_rates):
        r = float(rate)
        if not (0.0 <= r <= 1.0):
            raise ValueError(f"accept_rates[{idx}] must be in [0, 1], got {r}")
        prefix_prod *= r
        tau += prefix_prod
    return tau


@dataclass(frozen=True)
class DFlash2AlignmentResult:
    """Comparison of static DFlash vs. DFlash2 online drafter alignment under drift."""

    num_steps: int
    static_mean_tau: float
    static_amortized_cost: float
    static_speedup: float
    aligned_mean_tau: float
    aligned_amortized_cost: float
    aligned_speedup: float
    alignment_gain_ratio: float
    num_online_refreshes: int
    final_block_size: int
    final_gamma: float


def simulate_dflash2_online_alignment(
    domain_accept_profiles: Sequence[Sequence[float]],
    steps_per_domain: int = 80,
    initial_block_size: int = 8,
    initial_gamma: float = 4.0,
    draft_cost_ratio: float = 0.04,
    refresh_cost: float = 0.65,
    refresh_recovery: float = 0.55,
    trigger_threshold: float = 0.58,
    seed: int = 0,
) -> DFlash2AlignmentResult:
    """Simulate DFlash2 online drafter alignment over drifting domains.

    Tracks per-slot acceptance telemetry via ``SpecVerifyResult`` semantics across
    sequential domain segments whose acceptance decays down the block ``alpha[0..B-1]``.
    When trailing mean acceptance drops below ``trigger_threshold``, the online loop
    adapts block size ``B``, tightens early-position decay ``gamma``, and pays a
    bounded ``refresh_cost`` (in target-pass units) to partially realign the drafter.
    """
    if not domain_accept_profiles:
        raise ValueError("domain_accept_profiles must be non-empty")
    if steps_per_domain <= 0:
        raise ValueError("steps_per_domain must be positive")

    gen = torch.Generator().manual_seed(seed)
    max_b = min(len(p) for p in domain_accept_profiles)
    if max_b < 2:
        raise ValueError("each domain acceptance profile must have length >= 2")
    static_b = min(initial_block_size, max_b)

    static_tokens = 0
    static_cost = 0.0

    aligned_tokens = 0
    aligned_cost = 0.0
    cur_b = static_b
    cur_gamma = float(initial_gamma)
    num_refreshes = 0
    total_steps = len(domain_accept_profiles) * steps_per_domain

    for seg_idx, raw_profile in enumerate(domain_accept_profiles):
        base_prof = [max(0.0, min(1.0, float(v))) for v in raw_profile[:max_b]]
        # Online alignment boost resets on each new domain shift until triggered.
        aligned_boost = 0.0
        ewma_accept = base_prof[0]

        for _ in range(steps_per_domain):
            # 1) Static DFlash: fixed block size, no domain refresh.
            u_static = torch.rand(static_b, generator=gen, dtype=torch.float64)
            s_acc = 0
            for k in range(static_b):
                if float(u_static[k].item()) <= base_prof[k]:
                    s_acc += 1
                else:
                    break
            static_tokens += s_acc + 1
            static_cost += 1.0 + draft_cost_ratio

            # 2) Online-aligned DFlash2: adapts B, gamma, and triggers online refresh on drift.
            eff_prof = [
                min(0.95, base_prof[k] + aligned_boost * (1.0 - 0.06 * k))
                for k in range(cur_b)
            ]
            u_al = torch.rand(cur_b, generator=gen, dtype=torch.float64)
            a_acc = 0
            for k in range(cur_b):
                if float(u_al[k].item()) <= eff_prof[k]:
                    a_acc += 1
                else:
                    break
            aligned_tokens += a_acc + 1
            # Slightly lower draft compute when block size shrinks.
            step_draft_cost = draft_cost_ratio * (0.5 + 0.5 * (cur_b / float(static_b)))
            aligned_cost += 1.0 + step_draft_cost

            obs_rate = a_acc / float(cur_b)
            ewma_accept = 0.85 * ewma_accept + 0.15 * obs_rate

            # Trigger online alignment refresh if EWMA acceptance drops under drift.
            if ewma_accept < trigger_threshold and aligned_boost == 0.0 and seg_idx > 0:
                num_refreshes += 1
                aligned_cost += refresh_cost
                # Recover a fraction of the acceptance gap toward 0.85 via online distillation.
                gap = max(0.0, 0.85 - base_prof[0])
                aligned_boost = refresh_recovery * gap
                cur_gamma = max(1.5, cur_gamma * 0.8)
                cur_b = max(4, min(max_b, static_b if (base_prof[0] + aligned_boost) >= 0.72 else 6))
                ewma_accept = min(0.95, base_prof[0] + aligned_boost)
            elif ewma_accept > 0.76 and cur_b < max_b:
                cur_b = min(max_b, cur_b + 1)
                cur_gamma = min(6.0, cur_gamma + 0.25)

    static_tau = static_tokens / float(total_steps)
    aligned_tau = aligned_tokens / float(total_steps)
    static_unit_cost = static_cost / float(total_steps)
    aligned_unit_cost = aligned_cost / float(total_steps)
    static_speedup = static_tokens / static_cost
    aligned_speedup = aligned_tokens / aligned_cost

    return DFlash2AlignmentResult(
        num_steps=total_steps,
        static_mean_tau=static_tau,
        static_amortized_cost=static_unit_cost,
        static_speedup=static_speedup,
        aligned_mean_tau=aligned_tau,
        aligned_amortized_cost=aligned_unit_cost,
        aligned_speedup=aligned_speedup,
        alignment_gain_ratio=aligned_speedup / static_speedup,
        num_online_refreshes=num_refreshes,
        final_block_size=cur_b,
        final_gamma=cur_gamma,
    )

