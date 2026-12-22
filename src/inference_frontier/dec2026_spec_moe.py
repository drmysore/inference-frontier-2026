"""Late-December 2026 Inference Systems Breakthroughs: Spec-MK & Adaptive MoE.

CPU-verifiable PyTorch implementations and analytical/empirical benchmarks for
two late-December 2026 inference systems papers:

1. **Spec-MK (`arXiv:2612.30452`, Dec 18, 2026) — Fused Persistent MegaKernel
   Speculative Decoding**:
   - Compares serial speculative decoding (vLLM, SGLang with CUDA/HIP graphs,
     and Serial-MegaKernel) against Spec-MK fused persistent MegaKernel
     execution where target verification, exact rejection sampling, KV-cache
     rollback/correction, and draft continuation overlap inside a single
     persistent GPU launch.
   - Prearranges a **skippable fallback chain** across every possible stopping
     position ``k in {0, ..., gamma}`` so device-side atomic flags execute only
     the winning branch ``k*`` and skip all ``gamma`` unused branches without
     host synchronization, while slicing draft operators into freed SMs during
     target tail waves.
   - Proves exact mathematical equivalence (``0.0`` token, logit, and KV-cache
     divergence) between ``serial_step`` and ``fused_spec_mk_step``.

2. **Adaptive Progressive 2/3/4-Bit On-Device MoE (`arXiv:2612.31103`,
   Dec 21, 2026)**:
   - Stores each MoE expert weight tensor as a bit-packed **2-bit base plane**
     plus incremental **+1-bit (3-bit)** and **+1-bit (4-bit)** progressive
     refinement bit-planes with monotonically increasing SQNR
     (``2-bit < 3-bit < 4-bit``).
   - Dynamically allocates precision tiers (``skip / 2-bit / 3-bit / 4-bit``)
     per token and per MoE layer via rate-distortion optimal DP under a target
     bit-budget ``B_target``, and fetches from storage **only the bit-planes
     missing from cache** (delta reads + cache-hit amplification).
"""

from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass
import math
from typing import Any, Iterator, Literal, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


@contextmanager
def _single_thread_cpu() -> Iterator[None]:
    """Avoid OpenMP barrier spin-wait overhead on small CPU matmuls in containers."""
    prev = torch.get_num_threads()
    if prev > 1:
        torch.set_num_threads(1)
    try:
        yield
    finally:
        if prev > 1:
            torch.set_num_threads(prev)


# ===========================================================================
# PART 1: Spec-MK (arXiv:2612.30452) — Fused Persistent MegaKernel SpecDecode
# ===========================================================================


@dataclass(frozen=True)
class HardwareProfile:
    """GPU architecture profile for Spec-MK persistent MegaKernel scheduling."""

    name: str
    num_sms: int
    hbm_bw_tbps: float
    fp16_tflops: float
    kernel_launch_overhead_us: float
    graph_replay_overhead_us: float
    cpu_verify_sync_us: float
    megakernel_sync_us: float
    hbm_efficiency: float = 0.78
    tail_wave_free_sm_fraction: float = 0.34

    def __post_init__(self) -> None:
        if self.num_sms <= 0:
            raise ValueError("num_sms must be positive")
        if self.hbm_bw_tbps <= 0.0 or self.fp16_tflops <= 0.0:
            raise ValueError("hbm_bw_tbps and fp16_tflops must be positive")
        if not (0.0 < self.hbm_efficiency <= 1.0):
            raise ValueError("hbm_efficiency must be in (0, 1]")
        if not (0.0 <= self.tail_wave_free_sm_fraction < 1.0):
            raise ValueError("tail_wave_free_sm_fraction must be in [0, 1)")

    @classmethod
    def nvidia_b200(cls) -> HardwareProfile:
        """NVIDIA Blackwell B200 SXM profile (148 SMs, 8.0 TB/s HBM3e)."""
        return cls(
            name="nvidia_b200",
            num_sms=148,
            hbm_bw_tbps=8.0,
            fp16_tflops=2250.0,
            kernel_launch_overhead_us=5.5,
            graph_replay_overhead_us=22.0,
            cpu_verify_sync_us=65.0,
            megakernel_sync_us=0.7,
            hbm_efficiency=0.78,
            tail_wave_free_sm_fraction=0.34,
        )

    @classmethod
    def amd_mi350x(cls) -> HardwareProfile:
        """AMD Instinct MI350X CDNA4 profile (256 CUs, 8.0 TB/s HBM3e)."""
        return cls(
            name="amd_mi350x",
            num_sms=256,
            hbm_bw_tbps=8.0,
            fp16_tflops=2300.0,
            kernel_launch_overhead_us=7.2,
            graph_replay_overhead_us=30.0,
            cpu_verify_sync_us=78.0,
            megakernel_sync_us=0.9,
            hbm_efficiency=0.76,
            tail_wave_free_sm_fraction=0.38,
        )

    @classmethod
    def from_name(cls, name: str) -> HardwareProfile:
        key = name.strip().lower()
        if key in ("nvidia_b200", "b200"):
            return cls.nvidia_b200()
        if key in ("amd_mi350x", "mi350x"):
            return cls.amd_mi350x()
        raise ValueError(f"Unknown hardware profile: {name!r}")


@dataclass(frozen=True)
class SpecMKConfig:
    """Configuration for Spec-MK speculative decoding and scheduling."""

    gamma: int = 4
    batch_size: int = 1
    acceptance_rate: float = 0.78
    target_layers: int = 32
    draft_layers: int = 4
    target_weight_gb: float = 16.0
    draft_weight_gb: float = 1.0
    kv_len: int = 2048
    kv_bytes_per_token_per_layer: int = 4096  # GQA-8, head_dim=128, K+V, FP16
    target_kernels_per_layer: int = 7
    draft_kernels_per_layer: int = 6
    fallback_skip_check_us: float = 0.35
    fallback_branch_select_us: float = 2.5
    enable_fallback_skip: bool = True

    def __post_init__(self) -> None:
        if self.gamma < 1:
            raise ValueError("gamma must be >= 1")
        if self.batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        if not (0.0 < self.acceptance_rate <= 1.0):
            raise ValueError("acceptance_rate must be in (0, 1]")
        if self.target_layers < 1 or self.draft_layers < 1:
            raise ValueError("target_layers and draft_layers must be >= 1")
        if self.target_weight_gb <= 0.0 or self.draft_weight_gb <= 0.0:
            raise ValueError("model weight sizes must be positive")
        if self.kv_len < 0:
            raise ValueError("kv_len must be non-negative")

    @property
    def expected_tokens_per_step(self) -> float:
        """Exact expected emitted tokens per speculative step:
        E[tau] = (1 - alpha^(gamma + 1)) / (1 - alpha).
        """
        a = self.acceptance_rate
        if abs(1.0 - a) < 1e-12:
            return float(self.gamma + 1)
        return (1.0 - a ** (self.gamma + 1)) / (1.0 - a)

    @property
    def analytical_fallback_skip_rate(self) -> float:
        """Fraction of prearranged fallback branches skipped per step: gamma / (gamma + 1)."""
        if not self.enable_fallback_skip:
            return 0.0
        return self.gamma / float(self.gamma + 1)


@dataclass
class SpecMKStepResult:
    """Exact output and telemetry of one speculative verification + draft step."""

    mode: Literal["serial", "spec_mk"]
    emitted_tokens: list[int]
    num_accepted: int
    stopping_position: int
    bonus_or_correction_token: int
    rollback_tokens: int
    target_kv_len: int
    draft_kv_len: int
    target_logits: torch.Tensor
    next_draft_tokens: list[int]
    next_draft_probs: torch.Tensor
    executed_fallback_branches: int
    skipped_fallback_branches: int
    total_fallback_slots: int
    speculative_early_hit: bool = False

    @property
    def fallback_skip_rate(self) -> float:
        if self.total_fallback_slots <= 0:
            return 0.0
        return self.skipped_fallback_branches / float(self.total_fallback_slots)


@dataclass(frozen=True)
class FallbackBranchSpec:
    """Prearranged skippable branch slot for stopping position ``stop_k``."""

    stop_k: int
    target_kv_len: int
    rollback_tokens: int


@dataclass(frozen=True)
class SchedulerEngineMetrics:
    """Analytical step latency and utilization breakdown for one execution engine."""

    engine: Literal["serial_vllm", "serial_sglang", "serial_megakernel", "spec_mk"]
    hardware: str
    batch_size: int
    gamma: int
    step_latency_ms: float
    target_ms: float
    exposed_draft_ms: float
    overlapped_draft_ms: float
    launch_and_sync_ms: float
    sm_utilization: float
    fallback_skip_rate: float
    tokens_per_sec: float


@dataclass(frozen=True)
class SpecMKComparisonResult:
    """Head-to-head comparison of Spec-MK vs serial vLLM, SGLang, and Serial-MegaKernel."""

    hardware: str
    batch_size: int
    gamma: int
    expected_tokens_per_step: float
    vllm: SchedulerEngineMetrics
    sglang: SchedulerEngineMetrics
    serial_megakernel: SchedulerEngineMetrics
    spec_mk: SchedulerEngineMetrics
    speedup_vs_vllm: float
    speedup_vs_sglang: float
    speedup_vs_serial_mk: float
    launch_overhead_saved_ms_vs_vllm: float
    launch_overhead_saved_ms_vs_sglang: float
    sm_utilization_gain_vs_vllm: float
    fallback_skip_rate: float


KVCache = list[tuple[torch.Tensor, torch.Tensor]]


class _TinyCausalKVModel(nn.Module):
    """Lightweight causal Transformer with explicit per-layer KV cache."""

    def __init__(
        self,
        vocab_size: int = 64,
        d_model: int = 32,
        n_heads: int = 2,
        n_layers: int = 2,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.n_layers = n_layers
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.emb = nn.Embedding(vocab_size, d_model)
        self.q_projs = nn.ModuleList([nn.Linear(d_model, d_model, bias=False) for _ in range(n_layers)])
        self.k_projs = nn.ModuleList([nn.Linear(d_model, d_model, bias=False) for _ in range(n_layers)])
        self.v_projs = nn.ModuleList([nn.Linear(d_model, d_model, bias=False) for _ in range(n_layers)])
        self.o_projs = nn.ModuleList([nn.Linear(d_model, d_model, bias=False) for _ in range(n_layers)])
        self.ffn_in = nn.ModuleList([nn.Linear(d_model, d_model * 2, bias=False) for _ in range(n_layers)])
        self.ffn_out = nn.ModuleList([nn.Linear(d_model * 2, d_model, bias=False) for _ in range(n_layers)])
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    @staticmethod
    def _rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)

    @torch.no_grad()
    def forward_with_kv(
        self,
        token_ids: torch.Tensor,
        kv_cache: KVCache | None = None,
    ) -> tuple[torch.Tensor, KVCache]:
        """Forward pass on a 1D tensor of token IDs, appending to ``kv_cache``."""
        if token_ids.ndim != 1:
            raise ValueError(f"Expected 1D token_ids, got shape {tuple(token_ids.shape)}")
        seq_new = token_ids.shape[0]
        h = self.emb(token_ids).unsqueeze(0)  # (1, seq_new, d_model)

        new_cache: KVCache = []
        past_len = 0 if kv_cache is None or len(kv_cache) == 0 else kv_cache[0][0].shape[2]
        total_len = past_len + seq_new

        # Build causal mask for queries at positions [past_len, ..., total_len - 1]
        q_pos = torch.arange(past_len, total_len, device=token_ids.device)[:, None]
        k_pos = torch.arange(0, total_len, device=token_ids.device)[None, :]
        causal_mask = k_pos > q_pos  # (seq_new, total_len)

        for idx in range(self.n_layers):
            normed = self._rms_norm(h)
            q = self.q_projs[idx](normed).view(1, seq_new, self.n_heads, self.head_dim).transpose(1, 2)
            k = self.k_projs[idx](normed).view(1, seq_new, self.n_heads, self.head_dim).transpose(1, 2)
            v = self.v_projs[idx](normed).view(1, seq_new, self.n_heads, self.head_dim).transpose(1, 2)

            if kv_cache is not None and len(kv_cache) > idx:
                k_prev, v_prev = kv_cache[idx]
                k = torch.cat([k_prev, k], dim=2)
                v = torch.cat([v_prev, v], dim=2)
            new_cache.append((k, v))

            scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
            scores = scores.masked_fill(causal_mask.unsqueeze(0).unsqueeze(0), float("-inf"))
            attn = F.softmax(scores, dim=-1)
            out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(1, seq_new, self.d_model)
            h = h + self.o_projs[idx](out)
            h = h + self.ffn_out[idx](F.silu(self.ffn_in[idx](self._rms_norm(h))))

        logits = self.lm_head(self._rms_norm(h)).squeeze(0)  # (seq_new, vocab_size)
        return logits, new_cache


def _clone_kv(kv_cache: KVCache) -> KVCache:
    return [(k.clone(), v.clone()) for k, v in kv_cache]


def _truncate_kv(kv_cache: KVCache, new_len: int) -> KVCache:
    if new_len < 0:
        raise ValueError("new_len must be non-negative")
    return [(k[:, :, :new_len, :].contiguous(), v[:, :, :new_len, :].contiguous()) for k, v in kv_cache]


def _kv_max_abs_diff(kv_a: KVCache, kv_b: KVCache) -> float:
    if len(kv_a) != len(kv_b):
        raise ValueError("KV cache layer count mismatch")
    max_diff = 0.0
    for (ka, va), (kb, vb) in zip(kv_a, kv_b):
        if ka.shape != kb.shape or va.shape != vb.shape:
            return float("inf")
        kd = float((ka - kb).abs().max().item()) if ka.numel() > 0 else 0.0
        vd = float((va - vb).abs().max().item()) if va.numel() > 0 else 0.0
        max_diff = max(max_diff, kd, vd)
    return max_diff


def _sample_from_probs(probs: torch.Tensor, u: float) -> int:
    """Exact inverse-CDF categorical sample from 1D probability vector using scalar u in [0, 1)."""
    cdf = torch.cumsum(probs.to(torch.float64), dim=-1)
    cdf[-1] = 1.0
    idx = int(torch.searchsorted(cdf, torch.tensor(u, dtype=torch.float64), right=True).item())
    return min(max(idx, 0), probs.shape[0] - 1)


class ExactSpeculativeVerifier:
    """Exact token-level rejection sampling + KV-cache rollback verifier.

    Compares standard serial speculative decoding (``serial_step``) against
    Spec-MK fused persistent MegaKernel execution with a prearranged skippable
    fallback chain across ``k in {0, ..., gamma}`` (``fused_spec_mk_step``).
    """

    def __init__(
        self,
        vocab_size: int = 64,
        d_model: int = 32,
        n_heads: int = 2,
        target_layers: int = 2,
        draft_layers: int = 1,
        draft_noise_std: float = 0.08,
        temperature: float = 1.0,
        seed: int = 42,
    ) -> None:
        if temperature <= 0.0:
            raise ValueError("temperature must be positive")
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.temperature = temperature

        gen = torch.Generator().manual_seed(seed)
        torch.manual_seed(seed)
        self.target_model = _TinyCausalKVModel(
            vocab_size=vocab_size, d_model=d_model, n_heads=n_heads, n_layers=target_layers
        ).eval()
        self.draft_model = _TinyCausalKVModel(
            vocab_size=vocab_size, d_model=d_model, n_heads=n_heads, n_layers=draft_layers
        ).eval()

        # Align draft model weights with target model + small perturbation so
        # acceptance rates are realistic (~0.65-0.85) and exercise all stop_k values.
        with torch.no_grad():
            self.draft_model.emb.weight.copy_(self.target_model.emb.weight)
            self.draft_model.lm_head.weight.copy_(
                self.target_model.lm_head.weight
                + draft_noise_std * torch.randn(self.target_model.lm_head.weight.shape, generator=gen)
            )
            for idx in range(min(draft_layers, target_layers)):
                for name in ("q_projs", "k_projs", "v_projs", "o_projs", "ffn_in", "ffn_out"):
                    t_w = getattr(self.target_model, name)[idx].weight
                    d_w = getattr(self.draft_model, name)[idx].weight
                    d_w.copy_(t_w + draft_noise_std * torch.randn(t_w.shape, generator=gen))

    @torch.no_grad()
    def _draft_gamma_tokens(
        self,
        anchor_token: int,
        draft_kv: KVCache,
        gamma: int,
        draft_u: Sequence[float],
    ) -> tuple[list[int], torch.Tensor, KVCache]:
        """Autoregressively draft ``gamma`` tokens from ``anchor_token``."""
        cur_kv = draft_kv
        cur_tok = anchor_token
        draft_tokens: list[int] = []
        draft_probs: list[torch.Tensor] = []

        for j in range(gamma):
            logits, cur_kv = self.draft_model.forward_with_kv(
                torch.tensor([cur_tok], dtype=torch.long), cur_kv
            )
            probs = F.softmax(logits[0].to(torch.float64) / self.temperature, dim=-1)
            next_tok = _sample_from_probs(probs, float(draft_u[j]))
            draft_tokens.append(next_tok)
            draft_probs.append(probs)
            cur_tok = next_tok

        return draft_tokens, torch.stack(draft_probs, dim=0), cur_kv

    @staticmethod
    def _exact_rejection_decide(
        target_probs: torch.Tensor,
        draft_probs: torch.Tensor,
        draft_tokens: Sequence[int],
        u_accept: Sequence[float],
        u_resample: float,
    ) -> tuple[int, list[int], int]:
        """Lossless rejection sampling preserving exact target marginals.

        Returns ``(stopping_position k*, emitted_tokens, bonus_or_correction_token)``.
        """
        gamma = len(draft_tokens)
        emitted: list[int] = []
        for k in range(gamma):
            tok = int(draft_tokens[k])
            p_k = float(target_probs[k, tok].item())
            q_k = float(draft_probs[k, tok].item())
            alpha = 1.0 if q_k <= 0.0 and p_k > 0.0 else (0.0 if q_k <= 0.0 else min(1.0, p_k / q_k))
            if float(u_accept[k]) <= alpha:
                emitted.append(tok)
            else:
                residual = torch.clamp(target_probs[k] - draft_probs[k], min=0.0)
                res_sum = float(residual.sum().item())
                if res_sum > 1e-15:
                    residual = residual / res_sum
                else:
                    residual = target_probs[k]
                corr_tok = _sample_from_probs(residual, u_resample)
                emitted.append(corr_tok)
                return k, emitted, corr_tok

        bonus_tok = _sample_from_probs(target_probs[gamma], u_resample)
        emitted.append(bonus_tok)
        return gamma, emitted, bonus_tok

    @torch.no_grad()
    def _sync_draft_kv_after_verify(
        self,
        draft_kv: KVCache,
        draft_tokens: Sequence[int],
        base_prefix_len: int,
        stop_k: int,
    ) -> KVCache:
        """Align draft KV cache to length ``base_prefix_len + stop_k + 1``.

        Before verification, ``draft_kv`` holds ``[prefix, anchor, d_0, ..., d_{gamma-2}]``
        (length ``base_prefix_len + gamma``).
        - If ``stop_k < gamma``, rolling back to ``base_prefix_len + stop_k + 1``
          discards invalid draft entries.
        - If ``stop_k == gamma``, ``d_{gamma-1}`` is appended to reach
          ``base_prefix_len + gamma + 1``.
        """
        gamma = len(draft_tokens)
        target_len = base_prefix_len + stop_k + 1
        if stop_k < gamma:
            return _truncate_kv(draft_kv, target_len)
        _, updated_kv = self.draft_model.forward_with_kv(
            torch.tensor([draft_tokens[gamma - 1]], dtype=torch.long), draft_kv
        )
        return updated_kv

    @torch.no_grad()
    def init_state(
        self,
        prompt_tokens: Sequence[int],
        gamma: int,
        seed: int = 0,
    ) -> tuple[int, list[int], torch.Tensor, KVCache, KVCache]:
        """Prefill target and draft KV caches on prompt and draft initial ``gamma`` tokens."""
        if len(prompt_tokens) < 1:
            raise ValueError("prompt_tokens must be non-empty")
        with _single_thread_cpu():
            prefix = list(prompt_tokens[:-1])
            anchor = int(prompt_tokens[-1])

            if len(prefix) > 0:
                prefix_t = torch.tensor(prefix, dtype=torch.long)
                _, target_kv = self.target_model.forward_with_kv(prefix_t, None)
                _, draft_kv_base = self.draft_model.forward_with_kv(prefix_t, None)
            else:
                target_kv = []
                draft_kv_base = []

            gen = torch.Generator().manual_seed(seed)
            draft_u = torch.rand(gamma, generator=gen, dtype=torch.float64).tolist()
            draft_tokens, draft_probs, draft_kv = self._draft_gamma_tokens(
                anchor_token=anchor, draft_kv=draft_kv_base, gamma=gamma, draft_u=draft_u
            )
            return anchor, draft_tokens, draft_probs, target_kv, draft_kv

    @torch.no_grad()
    def serial_step(
        self,
        anchor_token: int,
        draft_tokens: Sequence[int],
        draft_probs: torch.Tensor,
        target_kv: KVCache,
        draft_kv: KVCache,
        u_accept: Sequence[float],
        u_resample: float,
        next_draft_u: Sequence[float],
    ) -> tuple[SpecMKStepResult, KVCache, KVCache]:
        """Standard serial speculative decoding step: verify -> rollback -> serial draft."""
        with _single_thread_cpu():
            gamma = len(draft_tokens)
            base_len = 0 if len(target_kv) == 0 else target_kv[0][0].shape[2]

            verify_ids = torch.tensor([anchor_token, *draft_tokens], dtype=torch.long)
            target_logits, target_kv_full = self.target_model.forward_with_kv(verify_ids, target_kv)
            target_probs = F.softmax(target_logits.to(torch.float64) / self.temperature, dim=-1)

            stop_k, emitted, next_anchor = self._exact_rejection_decide(
                target_probs=target_probs,
                draft_probs=draft_probs,
                draft_tokens=draft_tokens,
                u_accept=u_accept,
                u_resample=u_resample,
            )

            new_prefix_len = base_len + stop_k + 1
            target_kv_rolled = _truncate_kv(target_kv_full, new_prefix_len)
            draft_kv_synced = self._sync_draft_kv_after_verify(
                draft_kv=draft_kv,
                draft_tokens=draft_tokens,
                base_prefix_len=base_len,
                stop_k=stop_k,
            )

            next_draft_tokens, next_draft_probs, next_draft_kv = self._draft_gamma_tokens(
                anchor_token=next_anchor,
                draft_kv=draft_kv_synced,
                gamma=gamma,
                draft_u=next_draft_u,
            )

            result = SpecMKStepResult(
                mode="serial",
                emitted_tokens=emitted,
                num_accepted=stop_k,
                stopping_position=stop_k,
                bonus_or_correction_token=next_anchor,
                rollback_tokens=gamma - stop_k,
                target_kv_len=new_prefix_len,
                draft_kv_len=next_draft_kv[0][0].shape[2],
                target_logits=target_logits,
                next_draft_tokens=next_draft_tokens,
                next_draft_probs=next_draft_probs,
                executed_fallback_branches=0,
                skipped_fallback_branches=0,
                total_fallback_slots=0,
                speculative_early_hit=False,
            )
            return result, target_kv_rolled, next_draft_kv

    @torch.no_grad()
    def fused_spec_mk_step(
        self,
        anchor_token: int,
        draft_tokens: Sequence[int],
        draft_probs: torch.Tensor,
        target_kv: KVCache,
        draft_kv: KVCache,
        u_accept: Sequence[float],
        u_resample: float,
        next_draft_u: Sequence[float],
        enable_fallback_skip: bool = True,
        speculative_early_draft: bool = True,
    ) -> tuple[SpecMKStepResult, KVCache, KVCache]:
        """Spec-MK fused persistent MegaKernel step with prearranged fallback chain.

        Prearranges ``gamma + 1`` skippable fallback branches for every stopping
        position ``k in {0, ..., gamma}``. On device-side verification completion,
        atomic branch predicates skip all ``gamma`` non-matching branches and
        commit only the exact winning branch ``k*``, guaranteeing 0.0 divergence
        from serial speculative decoding.
        """
        with _single_thread_cpu():
            return self._fused_spec_mk_step_impl(
                anchor_token=anchor_token,
                draft_tokens=draft_tokens,
                draft_probs=draft_probs,
                target_kv=target_kv,
                draft_kv=draft_kv,
                u_accept=u_accept,
                u_resample=u_resample,
                next_draft_u=next_draft_u,
                enable_fallback_skip=enable_fallback_skip,
                speculative_early_draft=speculative_early_draft,
            )

    @torch.no_grad()
    def _fused_spec_mk_step_impl(
        self,
        anchor_token: int,
        draft_tokens: Sequence[int],
        draft_probs: torch.Tensor,
        target_kv: KVCache,
        draft_kv: KVCache,
        u_accept: Sequence[float],
        u_resample: float,
        next_draft_u: Sequence[float],
        enable_fallback_skip: bool = True,
        speculative_early_draft: bool = True,
    ) -> tuple[SpecMKStepResult, KVCache, KVCache]:
        gamma = len(draft_tokens)
        base_len = 0 if len(target_kv) == 0 else target_kv[0][0].shape[2]

        # 1. Prearrange the skippable fallback chain across k in {0, ..., gamma}.
        fallback_chain = [
            FallbackBranchSpec(
                stop_k=k,
                target_kv_len=base_len + k + 1,
                rollback_tokens=gamma - k,
            )
            for k in range(gamma + 1)
        ]

        # 2. Target verification waves inside the persistent MegaKernel.
        verify_ids = torch.tensor([anchor_token, *draft_tokens], dtype=torch.long)
        target_logits, target_kv_full = self.target_model.forward_with_kv(verify_ids, target_kv)
        target_probs = F.softmax(target_logits.to(torch.float64) / self.temperature, dim=-1)

        # Optional optimistic overlap of the k=gamma branch on freed SMs using
        # an isolated scratch KV view (committed only if stop_k == gamma).
        optimistic_scratch: tuple[int, list[int], torch.Tensor, KVCache] | None = None
        if speculative_early_draft:
            opt_bonus = _sample_from_probs(target_probs[gamma], u_resample)
            opt_draft_kv_synced = self._sync_draft_kv_after_verify(
                draft_kv=_clone_kv(draft_kv),
                draft_tokens=draft_tokens,
                base_prefix_len=base_len,
                stop_k=gamma,
            )
            opt_tokens, opt_probs, opt_kv = self._draft_gamma_tokens(
                anchor_token=opt_bonus,
                draft_kv=opt_draft_kv_synced,
                gamma=gamma,
                draft_u=next_draft_u,
            )
            optimistic_scratch = (opt_bonus, opt_tokens, opt_probs, opt_kv)

        # 3. Device-side rejection sampling resolves exact stopping position k*.
        stop_k, emitted, next_anchor = self._exact_rejection_decide(
            target_probs=target_probs,
            draft_probs=draft_probs,
            draft_tokens=draft_tokens,
            u_accept=u_accept,
            u_resample=u_resample,
        )

        # 4. Walk prearranged fallback chain with device-side skip predicates.
        executed_branches = 0
        skipped_branches = 0
        speculative_early_hit = False

        target_kv_rolled: KVCache | None = None
        next_draft_tokens: list[int] | None = None
        next_draft_probs: torch.Tensor | None = None
        next_draft_kv: KVCache | None = None

        for branch in fallback_chain:
            if branch.stop_k != stop_k:
                if enable_fallback_skip:
                    skipped_branches += 1
                    continue
                # Fallback-skip disabled: execute non-matching branch on scratch and discard.
                executed_branches += 1
                scratch_kv = self._sync_draft_kv_after_verify(
                    draft_kv=_clone_kv(draft_kv),
                    draft_tokens=draft_tokens,
                    base_prefix_len=base_len,
                    stop_k=branch.stop_k,
                )
                self._draft_gamma_tokens(
                    anchor_token=next_anchor,
                    draft_kv=scratch_kv,
                    gamma=gamma,
                    draft_u=next_draft_u,
                )
                continue

            # Winning branch k == stop_k: commit rolled-back KV and draft output.
            executed_branches += 1
            target_kv_rolled = _truncate_kv(target_kv_full, branch.target_kv_len)

            if optimistic_scratch is not None and stop_k == gamma and optimistic_scratch[0] == next_anchor:
                # Optimistic overlapped draft matches exact decision: commit directly!
                speculative_early_hit = True
                _, next_draft_tokens, next_draft_probs, next_draft_kv = optimistic_scratch
            else:
                # Discard any optimistic scratch buffer and run exact fallback branch k*.
                draft_kv_synced = self._sync_draft_kv_after_verify(
                    draft_kv=draft_kv,
                    draft_tokens=draft_tokens,
                    base_prefix_len=base_len,
                    stop_k=stop_k,
                )
                next_draft_tokens, next_draft_probs, next_draft_kv = self._draft_gamma_tokens(
                    anchor_token=next_anchor,
                    draft_kv=draft_kv_synced,
                    gamma=gamma,
                    draft_u=next_draft_u,
                )

        assert target_kv_rolled is not None
        assert next_draft_tokens is not None
        assert next_draft_probs is not None
        assert next_draft_kv is not None

        result = SpecMKStepResult(
            mode="spec_mk",
            emitted_tokens=emitted,
            num_accepted=stop_k,
            stopping_position=stop_k,
            bonus_or_correction_token=next_anchor,
            rollback_tokens=gamma - stop_k,
            target_kv_len=base_len + stop_k + 1,
            draft_kv_len=next_draft_kv[0][0].shape[2],
            target_logits=target_logits,
            next_draft_tokens=next_draft_tokens,
            next_draft_probs=next_draft_probs,
            executed_fallback_branches=executed_branches,
            skipped_fallback_branches=skipped_branches,
            total_fallback_slots=len(fallback_chain),
            speculative_early_hit=speculative_early_hit,
        )
        return result, target_kv_rolled, next_draft_kv

    @torch.no_grad()
    def verify_equivalence(
        self,
        num_steps: int = 100,
        gamma: int = 4,
        prompt_tokens: Sequence[int] = (1, 5, 9, 13),
        seed: int = 42,
        speculative_early_draft: bool = True,
    ) -> dict[str, Any]:
        """Prove 0.0 token, logit, and KV-cache divergence over ``num_steps`` steps."""
        with _single_thread_cpu():
            return self._verify_equivalence_impl(
                num_steps=num_steps,
                gamma=gamma,
                prompt_tokens=prompt_tokens,
                seed=seed,
                speculative_early_draft=speculative_early_draft,
            )

    @torch.no_grad()
    def _verify_equivalence_impl(
        self,
        num_steps: int,
        gamma: int,
        prompt_tokens: Sequence[int],
        seed: int,
        speculative_early_draft: bool,
    ) -> dict[str, Any]:
        s_anchor, s_draft, s_q, s_tkv, s_dkv = self.init_state(prompt_tokens, gamma=gamma, seed=seed)
        f_anchor = s_anchor
        f_draft = list(s_draft)
        f_q = s_q.clone()
        f_tkv = _clone_kv(s_tkv)
        f_dkv = _clone_kv(s_dkv)

        rng = torch.Generator().manual_seed(seed + 10_000)

        max_logit_diff = 0.0
        max_kv_diff = 0.0
        max_draft_prob_diff = 0.0
        token_mismatches = 0
        next_draft_mismatches = 0
        total_emitted = 0
        total_accepted = 0
        total_skipped = 0
        total_slots = 0
        early_hits = 0
        stop_histogram = [0 for _ in range(gamma + 1)]

        for _ in range(num_steps):
            u_accept = torch.rand(gamma, generator=rng, dtype=torch.float64).tolist()
            u_resample = float(torch.rand(1, generator=rng, dtype=torch.float64).item())
            next_draft_u = torch.rand(gamma, generator=rng, dtype=torch.float64).tolist()

            s_res, s_tkv, s_dkv = self.serial_step(
                anchor_token=s_anchor,
                draft_tokens=s_draft,
                draft_probs=s_q,
                target_kv=s_tkv,
                draft_kv=s_dkv,
                u_accept=u_accept,
                u_resample=u_resample,
                next_draft_u=next_draft_u,
            )
            f_res, f_tkv, f_dkv = self.fused_spec_mk_step(
                anchor_token=f_anchor,
                draft_tokens=f_draft,
                draft_probs=f_q,
                target_kv=f_tkv,
                draft_kv=f_dkv,
                u_accept=u_accept,
                u_resample=u_resample,
                next_draft_u=next_draft_u,
                enable_fallback_skip=True,
                speculative_early_draft=speculative_early_draft,
            )

            if s_res.emitted_tokens != f_res.emitted_tokens:
                token_mismatches += 1
            if s_res.next_draft_tokens != f_res.next_draft_tokens:
                next_draft_mismatches += 1

            logit_diff = float((s_res.target_logits - f_res.target_logits).abs().max().item())
            prob_diff = float((s_res.next_draft_probs - f_res.next_draft_probs).abs().max().item())
            tkv_diff = _kv_max_abs_diff(s_tkv, f_tkv)
            dkv_diff = _kv_max_abs_diff(s_dkv, f_dkv)

            max_logit_diff = max(max_logit_diff, logit_diff)
            max_draft_prob_diff = max(max_draft_prob_diff, prob_diff)
            max_kv_diff = max(max_kv_diff, tkv_diff, dkv_diff)

            total_emitted += len(f_res.emitted_tokens)
            total_accepted += f_res.num_accepted
            total_skipped += f_res.skipped_fallback_branches
            total_slots += f_res.total_fallback_slots
            early_hits += int(f_res.speculative_early_hit)
            stop_histogram[f_res.stopping_position] += 1

            s_anchor, s_draft, s_q = (
                s_res.bonus_or_correction_token,
                s_res.next_draft_tokens,
                s_res.next_draft_probs,
            )
            f_anchor, f_draft, f_q = (
                f_res.bonus_or_correction_token,
                f_res.next_draft_tokens,
                f_res.next_draft_probs,
            )

        return {
            "num_steps": num_steps,
            "gamma": gamma,
            "token_mismatches": token_mismatches,
            "next_draft_mismatches": next_draft_mismatches,
            "max_logit_diff": max_logit_diff,
            "max_draft_prob_diff": max_draft_prob_diff,
            "max_kv_diff": max_kv_diff,
            "total_emitted_tokens": total_emitted,
            "mean_accepted_tokens": total_accepted / float(num_steps),
            "mean_emitted_tokens": total_emitted / float(num_steps),
            "fallback_skip_rate": total_skipped / float(total_slots) if total_slots > 0 else 0.0,
            "speculative_early_hit_rate": early_hits / float(num_steps),
            "stop_position_histogram": stop_histogram,
        }


class SpecMKPersistentScheduler:
    """Analytical GPU SM-partitioning & wave-overlap simulator for Spec-MK."""

    def __init__(self, hardware: HardwareProfile | str = "nvidia_b200") -> None:
        self.hardware = (
            HardwareProfile.from_name(hardware) if isinstance(hardware, str) else hardware
        )

    def _roofline_body_ms(
        self,
        weight_gb: float,
        kv_gb: float,
        num_tokens: int,
        bw_efficiency: float,
    ) -> float:
        """Memory + compute roofline execution time in milliseconds."""
        hw = self.hardware
        # Assume BF16 (2 bytes/param) => params = weight_gb * 0.5e9
        params = weight_gb * 0.5e9
        mem_gb = weight_gb + kv_gb
        mem_ms = (mem_gb / (hw.hbm_bw_tbps * 1000.0 * bw_efficiency)) * 1000.0
        comp_flops = 2.0 * params * num_tokens
        comp_ms = (comp_flops / (hw.fp16_tflops * 1e12 * 0.65)) * 1000.0
        # Smooth roofline blend capturing mixed attention/GEMM phases
        return max(mem_ms, comp_ms) + 0.12 * min(mem_ms, comp_ms)

    def compare(self, config: SpecMKConfig) -> SpecMKComparisonResult:
        """Simulate and compare vLLM, SGLang, Serial-MegaKernel, and Spec-MK."""
        hw = self.hardware
        b = config.batch_size
        g = config.gamma
        expected_tau = config.expected_tokens_per_step

        # KV cache read volume per target verification forward pass (GB)
        target_kv_gb = (
            b * config.target_layers * config.kv_len * config.kv_bytes_per_token_per_layer
        ) / 1e9
        draft_kv_gb = (
            b * config.draft_layers * config.kv_len * (config.kv_bytes_per_token_per_layer // 2)
        ) / 1e9

        # Core roofline times (ms)
        target_core_ms = self._roofline_body_ms(
            weight_gb=config.target_weight_gb,
            kv_gb=target_kv_gb,
            num_tokens=b * (g + 1),
            bw_efficiency=hw.hbm_efficiency,
        )
        # Small draft tensors achieve slightly lower HBM saturation at tiny batch
        draft_bw_eff = hw.hbm_efficiency * (0.84 + 0.025 * min(b, 4))
        draft_step_core_ms = self._roofline_body_ms(
            weight_gb=config.draft_weight_gb,
            kv_gb=draft_kv_gb,
            num_tokens=b,
            bw_efficiency=min(draft_bw_eff, hw.hbm_efficiency),
        )

        # Unfused activation writeback & wave-quantization overhead vs persistent fusion
        unfused_target_act_ms = 0.11 * target_core_ms
        fused_target_act_ms = 0.02 * target_core_ms
        unfused_draft_step_act_ms = 0.14 * draft_step_core_ms
        fused_draft_step_act_ms = 0.03 * draft_step_core_ms

        target_unfused_ms = target_core_ms + unfused_target_act_ms
        target_fused_ms = target_core_ms + fused_target_act_ms
        draft_unfused_total_ms = g * (draft_step_core_ms + unfused_draft_step_act_ms)
        draft_fused_total_ms = g * (draft_step_core_ms + fused_draft_step_act_ms)

        # Kernel counts per speculative step
        target_kernels = config.target_layers * config.target_kernels_per_layer + 4
        draft_kernels = g * (config.draft_layers * config.draft_kernels_per_layer + 3)
        verify_kernels = 4  # rejection sampling, prefix scan, KV rollback, token scatter
        total_kernels = target_kernels + draft_kernels + verify_kernels

        # 1. Serial vLLM: eager kernel launches + host verification & KV rollback sync
        vllm_launch_ms = (
            total_kernels * hw.kernel_launch_overhead_us + hw.cpu_verify_sync_us + 25.0
        ) / 1000.0
        vllm_step_ms = target_unfused_ms + draft_unfused_total_ms + vllm_launch_ms

        # 2. Serial SGLang: CUDA/HIP Graph replay reduces launch overhead, still serial
        #    with graph dispatch per phase + intra-graph kernel gaps + host sync
        sglang_launch_ms = (
            (1 + g) * hw.graph_replay_overhead_us
            + total_kernels * (0.14 * hw.kernel_launch_overhead_us)
            + hw.cpu_verify_sync_us
            + 35.0
        ) / 1000.0
        sglang_step_ms = target_unfused_ms + draft_unfused_total_ms + sglang_launch_ms

        # 3. Serial MegaKernel: persistent target + persistent draft + device-side sync,
        #    but no SM-slicing overlap across target and draft waves
        serial_mk_launch_ms = (
            2.0 * hw.kernel_launch_overhead_us + 2.0 * hw.megakernel_sync_us + 12.0
        ) / 1000.0
        serial_mk_step_ms = target_fused_ms + draft_fused_total_ms + serial_mk_launch_ms

        # 4. Spec-MK: single persistent launch + prearranged skippable fallback chain +
        #    draft operators sliced into freed SMs during target tail waves
        # Available freed SM fraction decreases gently as batch size fills more SMs.
        batch_sm_pressure = min(0.14, 0.03 * (b - 1))
        free_sm_frac = max(0.18, hw.tail_wave_free_sm_fraction - batch_sm_pressure)
        # Capacity of freed target SMs (in SM-equivalent ms) that can absorb sliced draft ops
        overlap_capacity_ms = target_fused_ms * free_sm_frac * 0.72
        # Structural dependency cap: first verification wave + sequential draft chain limits max overlap
        max_structural_overlap_frac = 0.62 if config.enable_fallback_skip else 0.30
        overlapped_draft_ms = min(
            draft_fused_total_ms * max_structural_overlap_frac,
            overlap_capacity_ms,
        )
        exposed_draft_ms = draft_fused_total_ms - overlapped_draft_ms

        # Small co-execution L2/HBM contention penalty proportional to overlap
        contention_ms = 0.07 * overlapped_draft_ms

        if config.enable_fallback_skip:
            fallback_ctrl_us = (
                g * config.fallback_skip_check_us + config.fallback_branch_select_us
            )
        else:
            # Without skipping, all gamma unused fallback branches also consume SM time
            fallback_ctrl_us = g * config.fallback_branch_select_us
            exposed_draft_ms += 0.25 * g * draft_step_core_ms

        spec_mk_launch_ms = (
            hw.kernel_launch_overhead_us + hw.megakernel_sync_us + fallback_ctrl_us
        ) / 1000.0
        spec_mk_step_ms = target_fused_ms + exposed_draft_ms + contention_ms + spec_mk_launch_ms

        # Analytical SM utilization across each full speculative step
        # Base active SM fraction during busy compute waves scales gently with batch size
        base_target_sm_util = min(0.88, (1.0 - free_sm_frac) + 0.06)
        base_draft_sm_util = min(0.75, 0.48 + 0.05 * min(b, 4))

        def _compute_sm_util(
            t_ms: float,
            d_exposed_ms: float,
            d_overlapped_ms: float,
            total_ms: float,
        ) -> float:
            active_sm_ms = (
                t_ms * base_target_sm_util
                + d_exposed_ms * base_draft_sm_util
                + d_overlapped_ms * min(0.95 - base_target_sm_util, free_sm_frac * 0.85)
            )
            return min(0.96, active_sm_ms / total_ms)

        vllm_sm_util = _compute_sm_util(target_core_ms, draft_unfused_total_ms, 0.0, vllm_step_ms)
        sglang_sm_util = _compute_sm_util(target_core_ms, draft_unfused_total_ms, 0.0, sglang_step_ms)
        serial_mk_sm_util = _compute_sm_util(target_core_ms, draft_fused_total_ms, 0.0, serial_mk_step_ms)
        spec_mk_sm_util = _compute_sm_util(
            target_core_ms, exposed_draft_ms, overlapped_draft_ms, spec_mk_step_ms
        )

        def _tps(step_ms: float) -> float:
            return (b * expected_tau) / (step_ms / 1000.0)

        vllm_m = SchedulerEngineMetrics(
            engine="serial_vllm",
            hardware=hw.name,
            batch_size=b,
            gamma=g,
            step_latency_ms=vllm_step_ms,
            target_ms=target_unfused_ms,
            exposed_draft_ms=draft_unfused_total_ms,
            overlapped_draft_ms=0.0,
            launch_and_sync_ms=vllm_launch_ms,
            sm_utilization=vllm_sm_util,
            fallback_skip_rate=0.0,
            tokens_per_sec=_tps(vllm_step_ms),
        )
        sglang_m = SchedulerEngineMetrics(
            engine="serial_sglang",
            hardware=hw.name,
            batch_size=b,
            gamma=g,
            step_latency_ms=sglang_step_ms,
            target_ms=target_unfused_ms,
            exposed_draft_ms=draft_unfused_total_ms,
            overlapped_draft_ms=0.0,
            launch_and_sync_ms=sglang_launch_ms,
            sm_utilization=sglang_sm_util,
            fallback_skip_rate=0.0,
            tokens_per_sec=_tps(sglang_step_ms),
        )
        serial_mk_m = SchedulerEngineMetrics(
            engine="serial_megakernel",
            hardware=hw.name,
            batch_size=b,
            gamma=g,
            step_latency_ms=serial_mk_step_ms,
            target_ms=target_fused_ms,
            exposed_draft_ms=draft_fused_total_ms,
            overlapped_draft_ms=0.0,
            launch_and_sync_ms=serial_mk_launch_ms,
            sm_utilization=serial_mk_sm_util,
            fallback_skip_rate=0.0,
            tokens_per_sec=_tps(serial_mk_step_ms),
        )
        spec_mk_m = SchedulerEngineMetrics(
            engine="spec_mk",
            hardware=hw.name,
            batch_size=b,
            gamma=g,
            step_latency_ms=spec_mk_step_ms,
            target_ms=target_fused_ms + contention_ms,
            exposed_draft_ms=exposed_draft_ms,
            overlapped_draft_ms=overlapped_draft_ms,
            launch_and_sync_ms=spec_mk_launch_ms,
            sm_utilization=spec_mk_sm_util,
            fallback_skip_rate=config.analytical_fallback_skip_rate,
            tokens_per_sec=_tps(spec_mk_step_ms),
        )

        return SpecMKComparisonResult(
            hardware=hw.name,
            batch_size=b,
            gamma=g,
            expected_tokens_per_step=expected_tau,
            vllm=vllm_m,
            sglang=sglang_m,
            serial_megakernel=serial_mk_m,
            spec_mk=spec_mk_m,
            speedup_vs_vllm=vllm_step_ms / spec_mk_step_ms,
            speedup_vs_sglang=sglang_step_ms / spec_mk_step_ms,
            speedup_vs_serial_mk=serial_mk_step_ms / spec_mk_step_ms,
            launch_overhead_saved_ms_vs_vllm=vllm_launch_ms - spec_mk_launch_ms,
            launch_overhead_saved_ms_vs_sglang=sglang_launch_ms - spec_mk_launch_ms,
            sm_utilization_gain_vs_vllm=spec_mk_sm_util - vllm_sm_util,
            fallback_skip_rate=config.analytical_fallback_skip_rate,
        )

    def sweep(
        self,
        batch_sizes: Sequence[int] = (1, 2, 3, 4),
        gammas: Sequence[int] = (3, 4, 6),
        acceptance_rate: float = 0.78,
    ) -> list[SpecMKComparisonResult]:
        """Sweep batch sizes and draft lengths on this hardware profile."""
        results: list[SpecMKComparisonResult] = []
        for bs in batch_sizes:
            for g in gammas:
                cfg = SpecMKConfig(
                    gamma=g,
                    batch_size=bs,
                    acceptance_rate=acceptance_rate,
                )
                results.append(self.compare(cfg))
        return results


# ===========================================================================
# PART 2: Adaptive Progressive 2/3/4-Bit On-Device MoE (arXiv:2612.31103)
# ===========================================================================


@dataclass(frozen=True)
class QuantizedBitPlanes:
    """Bit-packed progressive 2/3/4-bit tensor representation.

    - ``base_2bit_packed``: 2 bits/weight (4 weights per ``uint8`` byte) + group
      FP16 ``mins`` and ``scales``.
    - ``refine_3bit_packed``: +1 bit/weight (8 weights per ``uint8`` byte).
    - ``refine_4bit_packed``: +1 bit/weight (8 weights per ``uint8`` byte).
    """

    shape: tuple[int, ...]
    group_size: int
    num_elements: int
    padded_elements: int
    base_2bit_packed: torch.Tensor  # uint8, ceil(padded_elements / 4)
    refine_3bit_packed: torch.Tensor  # uint8, ceil(padded_elements / 8)
    refine_4bit_packed: torch.Tensor  # uint8, ceil(padded_elements / 8)
    mins: torch.Tensor  # float16, (num_groups,)
    scales: torch.Tensor  # float16, (num_groups,)

    @property
    def metadata_bytes(self) -> int:
        return int(self.mins.numel() * self.mins.element_size() + self.scales.numel() * self.scales.element_size())

    def plane_bytes(self, tier: Literal[2, 3, 4]) -> int:
        """Storage bytes of an individual progressive plane."""
        if tier == 2:
            return int(self.base_2bit_packed.numel()) + self.metadata_bytes
        if tier == 3:
            return int(self.refine_3bit_packed.numel())
        if tier == 4:
            return int(self.refine_4bit_packed.numel())
        raise ValueError(f"Invalid plane tier {tier}; expected 2, 3, or 4")

    def cumulative_bytes(self, bits: int) -> int:
        """Total bytes required for precision ``bits in {0, 2, 3, 4}``."""
        if bits == 0:
            return 0
        if bits == 2:
            return self.plane_bytes(2)
        if bits == 3:
            return self.plane_bytes(2) + self.plane_bytes(3)
        if bits == 4:
            return self.plane_bytes(2) + self.plane_bytes(3) + self.plane_bytes(4)
        raise ValueError(f"Unsupported bit precision {bits}; expected 0, 2, 3, or 4")

    def delta_bytes(self, cached_bits: int, target_bits: int) -> int:
        """Incremental bytes to read from storage when ``cached_bits`` is already cached."""
        if cached_bits not in (0, 2, 3, 4) or target_bits not in (0, 2, 3, 4):
            raise ValueError("cached_bits and target_bits must be in {0, 2, 3, 4}")
        if target_bits <= cached_bits:
            return 0
        return self.cumulative_bytes(target_bits) - self.cumulative_bytes(cached_bits)


class ProgressiveBitPlaneQuantizer:
    """Real PyTorch progressive bit-plane pack/reconstruct for 2, 3, and 4 bits.

    Uses nested mid-riser binary-tree quantization per group:
    - 4-bit code ``q4 = floor(16 * u) in {0, ..., 15}`` with bits ``(b3, b2, b1, b0)``.
    - 2-bit base plane stores ``(b3, b2)`` -> midpoint ``(c2 + 0.5) / 4``.
    - +1-bit (3-bit) residual plane stores ``b1`` -> midpoint ``(c3 + 0.5) / 8``.
    - +1-bit (4-bit) residual plane stores ``b0`` -> midpoint ``(c4 + 0.5) / 16``.
    """

    def __init__(self, group_size: int = 64) -> None:
        if group_size <= 0 or group_size % 8 != 0:
            raise ValueError("group_size must be a positive multiple of 8")
        self.group_size = group_size

    @staticmethod
    def _pack_2bit(codes_2bit: torch.Tensor) -> torch.Tensor:
        """Pack 1D uint8 tensor of 2-bit codes (length divisible by 4) into uint8 bytes."""
        grouped = codes_2bit.view(-1, 4)
        packed = (
            (grouped[:, 0] & 0x03)
            | ((grouped[:, 1] & 0x03) << 2)
            | ((grouped[:, 2] & 0x03) << 4)
            | ((grouped[:, 3] & 0x03) << 6)
        )
        return packed.to(torch.uint8).contiguous()

    @staticmethod
    def _unpack_2bit(packed: torch.Tensor, length: int) -> torch.Tensor:
        """Unpack 2-bit codes from uint8 bytes."""
        p = packed.to(torch.uint8)
        b0 = p & 0x03
        b1 = (p >> 2) & 0x03
        b2 = (p >> 4) & 0x03
        b3 = (p >> 6) & 0x03
        return torch.stack([b0, b1, b2, b3], dim=-1).view(-1)[:length]

    @staticmethod
    def _pack_1bit(bits: torch.Tensor) -> torch.Tensor:
        """Pack 1D uint8 tensor of 1-bit flags (length divisible by 8) into uint8 bytes."""
        grouped = bits.view(-1, 8).to(torch.uint8)
        shifts = torch.arange(8, dtype=torch.uint8, device=bits.device)
        packed = ((grouped & 0x01) << shifts).sum(dim=-1, dtype=torch.uint8)
        return packed.contiguous()

    @staticmethod
    def _unpack_1bit(packed: torch.Tensor, length: int) -> torch.Tensor:
        """Unpack 1-bit flags from uint8 bytes."""
        shifts = torch.arange(8, dtype=torch.uint8, device=packed.device)
        unpacked = ((packed.unsqueeze(-1) >> shifts) & 0x01).view(-1)
        return unpacked[:length]

    @torch.no_grad()
    def pack(self, weight: torch.Tensor, group_size: int | None = None) -> QuantizedBitPlanes:
        """Quantize and bit-pack ``weight`` into 2-bit base + 3-bit + 4-bit planes."""
        gs = self.group_size if group_size is None else group_size
        if gs <= 0 or gs % 8 != 0:
            raise ValueError("group_size must be a positive multiple of 8")

        orig_shape = tuple(weight.shape)
        flat = weight.detach().to(torch.float32).reshape(-1)
        num_elements = flat.numel()
        if num_elements == 0:
            raise ValueError("Cannot pack an empty tensor")

        # Pad to a multiple of gs (which is also a multiple of 8 and 4)
        rem = num_elements % gs
        pad = 0 if rem == 0 else gs - rem
        if pad > 0:
            flat_padded = F.pad(flat, (0, pad), value=0.0)
        else:
            flat_padded = flat
        padded_elements = flat_padded.numel()

        groups = flat_padded.view(-1, gs)
        w_min = groups.min(dim=-1).values
        w_max = groups.max(dim=-1).values
        w_scale = w_max - w_min

        # Store metadata in FP16 and use the exact FP16-rounded values during quantization
        # so pack and reconstruct share identical affine endpoints.
        mins_fp16 = w_min.to(torch.float16)
        scales_fp16 = w_scale.to(torch.float16)
        mins_f32 = mins_fp16.to(torch.float32).unsqueeze(-1)
        scales_f32 = scales_fp16.to(torch.float32).unsqueeze(-1)

        safe_scales = torch.where(scales_f32 > 1e-12, scales_f32, torch.ones_like(scales_f32))
        u = (groups - mins_f32) / safe_scales
        u = torch.where(scales_f32 > 1e-12, u.clamp(0.0, 1.0 - 1e-7), torch.zeros_like(u))

        q4 = torch.floor(u * 16.0).to(torch.uint8).clamp(0, 15).view(-1)
        base_2 = (q4 >> 2) & 0x03
        bit_3 = (q4 >> 1) & 0x01
        bit_4 = q4 & 0x01

        return QuantizedBitPlanes(
            shape=orig_shape,
            group_size=gs,
            num_elements=num_elements,
            padded_elements=padded_elements,
            base_2bit_packed=self._pack_2bit(base_2),
            refine_3bit_packed=self._pack_1bit(bit_3),
            refine_4bit_packed=self._pack_1bit(bit_4),
            mins=mins_fp16.contiguous(),
            scales=scales_fp16.contiguous(),
        )

    @torch.no_grad()
    def reconstruct(
        self,
        planes: QuantizedBitPlanes,
        bits: Literal[2, 3, 4],
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """Reconstruct weight tensor using only the planes up to ``bits``."""
        if bits not in (2, 3, 4):
            raise ValueError(f"bits must be 2, 3, or 4; got {bits}")

        c2 = self._unpack_2bit(planes.base_2bit_packed, planes.padded_elements).to(torch.int32)
        if bits == 2:
            u_hat = (c2.to(torch.float32) + 0.5) / 4.0
        elif bits == 3:
            b1 = self._unpack_1bit(planes.refine_3bit_packed, planes.padded_elements).to(torch.int32)
            c3 = (c2 << 1) | b1
            u_hat = (c3.to(torch.float32) + 0.5) / 8.0
        else:
            b1 = self._unpack_1bit(planes.refine_3bit_packed, planes.padded_elements).to(torch.int32)
            b0 = self._unpack_1bit(planes.refine_4bit_packed, planes.padded_elements).to(torch.int32)
            c4 = (c2 << 2) | (b1 << 1) | b0
            u_hat = (c4.to(torch.float32) + 0.5) / 16.0

        u_groups = u_hat.view(-1, planes.group_size)
        mins_f32 = planes.mins.to(torch.float32).unsqueeze(-1)
        scales_f32 = planes.scales.to(torch.float32).unsqueeze(-1)
        w_hat = torch.where(scales_f32 > 1e-12, mins_f32 + u_groups * scales_f32, mins_f32)
        return w_hat.view(-1)[: planes.num_elements].view(planes.shape).to(dtype)

    @staticmethod
    def compute_sqnr_db(original: torch.Tensor, reconstructed: torch.Tensor) -> float:
        """Signal-to-Quantization-Noise Ratio in decibels."""
        orig = original.detach().to(torch.float64)
        rec = reconstructed.detach().to(torch.float64)
        signal_power = float(orig.pow(2).sum().item())
        noise_power = float((orig - rec).pow(2).sum().item())
        if signal_power == 0.0:
            return float("inf") if noise_power == 0.0 else 0.0
        if noise_power <= 1e-30:
            return 120.0
        return 10.0 * math.log10(signal_power / noise_power)

    def evaluate_tiers(self, weight: torch.Tensor) -> dict[int, float]:
        """Pack ``weight`` and return SQNR (dB) at 2-bit, 3-bit, and 4-bit."""
        planes = self.pack(weight)
        return {
            b: self.compute_sqnr_db(weight, self.reconstruct(planes, b))
            for b in (2, 3, 4)
        }


class ProgressivePlaneCache:
    """Byte-budgeted LRU cache storing individual expert bit-planes ``(expert_id, tier)``.

    Only missing bit-planes are fetched from storage:
    - Requesting 4-bit when 2-bit is already cached reads ONLY the 3-bit and
      4-bit delta planes (2 bits/weight instead of 4 bits/weight).
    - Requesting 2-bit when 4-bit (or 2-bit) is already cached reads 0 bytes.
    - Under memory pressure, refinement planes (4-bit, then 3-bit) are placed
      older in LRU order than the compact 2-bit base plane so higher refinement
      planes are shed first while preserving the base plane in RAM.
    - When ``atomic_monolithic=True`` (used for non-progressive uniform baselines),
      each expert is stored and evicted as a single monolithic blob.
    """

    def __init__(self, capacity_bytes: int, atomic_monolithic: bool = False) -> None:
        if capacity_bytes < 0:
            raise ValueError("capacity_bytes must be non-negative")
        self.capacity_bytes = int(capacity_bytes)
        self.atomic_monolithic = atomic_monolithic
        self.used_bytes = 0
        self._entries: OrderedDict[tuple[int, int], int] = OrderedDict()

        # Telemetry
        self.total_requested_bytes = 0
        self.storage_bytes_read = 0
        self.plane_hits = 0
        self.plane_misses = 0
        self.delta_upgrade_reads = 0

    def _evict_for(self, needed_bytes: int) -> None:
        while self.used_bytes + needed_bytes > self.capacity_bytes and self._entries:
            _, evicted_size = self._entries.popitem(last=False)
            self.used_bytes -= evicted_size

    def access_expert(
        self,
        expert_id: int,
        target_bits: int,
        plane_sizes: dict[int, int],
    ) -> int:
        """Access ``expert_id`` at precision ``target_bits in {0, 2, 3, 4}``.

        Returns the exact number of bytes read from backing storage.
        """
        if target_bits == 0:
            return 0
        if target_bits not in (2, 3, 4):
            raise ValueError(f"Unsupported target_bits {target_bits}")

        required_tiers = [t for t in (2, 3, 4) if t <= target_bits]

        if self.atomic_monolithic:
            blob_size = sum(int(plane_sizes[t]) for t in required_tiers)
            self.total_requested_bytes += blob_size
            key = (expert_id, target_bits)
            if key in self._entries:
                self._entries.move_to_end(key)
                self.plane_hits += 1
                return 0
            self.plane_misses += 1
            self.storage_bytes_read += blob_size
            if blob_size <= self.capacity_bytes:
                self._evict_for(blob_size)
                self._entries[key] = blob_size
                self.used_bytes += blob_size
            return blob_size

        # Progressive bit-plane caching: check hit/miss first before updating LRU.
        base_was_cached = (expert_id, 2) in self._entries
        missing_tiers = [t for t in required_tiers if (expert_id, t) not in self._entries]
        bytes_read_this_access = 0

        for tier in required_tiers:
            size = int(plane_sizes[tier])
            self.total_requested_bytes += size
            if tier in missing_tiers:
                self.plane_misses += 1
                self.storage_bytes_read += size
                bytes_read_this_access += size
            else:
                self.plane_hits += 1

        # Insert/touch in descending tier order (4 -> 3 -> 2) so the compact
        # 2-bit base plane is always newest (evicted last) and refinement planes
        # shed gracefully first without leaving orphaned upper planes.
        for tier in reversed(required_tiers):
            size = int(plane_sizes[tier])
            key = (expert_id, tier)
            if key in self._entries:
                self._entries.move_to_end(key)
            elif size <= self.capacity_bytes:
                self._evict_for(size)
                self._entries[key] = size
                self.used_bytes += size

        if base_was_cached and len(missing_tiers) > 0:
            self.delta_upgrade_reads += 1
        return bytes_read_this_access

    def cached_precision(self, expert_id: int) -> int:
        """Return highest contiguous precision ``{0, 2, 3, 4}`` currently cached for ``expert_id``."""
        if self.atomic_monolithic:
            for b in (4, 3, 2):
                if (expert_id, b) in self._entries:
                    return b
            return 0
        if (expert_id, 2) not in self._entries:
            return 0
        if (expert_id, 3) not in self._entries:
            return 2
        if (expert_id, 4) not in self._entries:
            return 3
        return 4

    @property
    def byte_cache_hit_rate(self) -> float:
        if self.total_requested_bytes == 0:
            return 0.0
        return (self.total_requested_bytes - self.storage_bytes_read) / float(
            self.total_requested_bytes
        )


@dataclass(frozen=True)
class MoEEvalResult:
    """Measured accuracy, bit usage, and storage-traffic metrics for an MoE pass."""

    mode: str
    bit_budget: int
    num_tokens: int
    cosine_similarity: float
    mse: float
    relative_mse: float
    mean_bits_per_token: float
    mean_active_experts: float
    total_requested_bytes: int
    storage_bytes_read: int
    byte_cache_hit_rate: float
    plane_hits: int
    plane_misses: int
    delta_upgrade_reads: int
    tier_counts: dict[int, int]


def allocate_expert_bits_dp(
    router_weights: Sequence[float] | torch.Tensor,
    bit_budget: int,
    distortion_by_bits: dict[int, float] | None = None,
) -> list[int]:
    """Rate-distortion optimal precision assignment ``b_i in {0, 2, 3, 4}``.

    Solves ``min sum_i w_i^2 * D(b_i)`` subject to ``sum_i b_i <= bit_budget``
    for a single token's top-K router probabilities using exact dynamic programming.
    """
    if isinstance(router_weights, torch.Tensor):
        weights = [float(x) for x in router_weights.detach().cpu().tolist()]
    else:
        weights = [float(x) for x in router_weights]
    k = len(weights)
    if k == 0 or bit_budget <= 0:
        return [0] * k

    d_map = (
        distortion_by_bits
        if distortion_by_bits is not None
        else {0: 1.0, 2: 0.125, 3: 0.031, 4: 0.0078}
    )
    choices = (0, 2, 3, 4)
    max_b = min(bit_budget, 4 * k)
    inf = float("inf")

    # dp[i][b] = min distortion using first i experts with exact cost b
    dp = [[inf] * (max_b + 1) for _ in range(k + 1)]
    parent = [[0] * (max_b + 1) for _ in range(k + 1)]
    dp[0][0] = 0.0

    for i in range(k):
        w2 = weights[i] * weights[i]
        for b_prev in range(max_b + 1):
            cur = dp[i][b_prev]
            if cur == inf:
                continue
            for choice in choices:
                b_next = b_prev + choice
                if b_next <= max_b:
                    cand = cur + w2 * d_map[choice]
                    if cand < dp[i + 1][b_next]:
                        dp[i + 1][b_next] = cand
                        parent[i + 1][b_next] = choice

    # Pick lowest-distortion total budget <= max_b (preferring fewer bits on ties)
    best_b = 0
    best_val = inf
    for b_tot in range(max_b + 1):
        if dp[k][b_tot] < best_val - 1e-15:
            best_val = dp[k][b_tot]
            best_b = b_tot

    assignment = [0] * k
    cur_b = best_b
    for i in range(k, 0, -1):
        choice = parent[i][cur_b]
        assignment[i - 1] = choice
        cur_b -= choice
    return assignment


class _SwiGLUExpert(nn.Module):
    """Single SwiGLU MoE expert (gate, up, down projections)."""

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class AdaptiveBitBudgetMoELayer(nn.Module):
    """On-device MoE layer supporting Uniform and Adaptive Progressive 2/3/4-Bit execution.

    Each expert's weight matrices (``w_gate``, ``w_up``, ``w_down``) are packed
    into 2-bit base + 3-bit + 4-bit progressive bit-planes via
    :class:`ProgressiveBitPlaneQuantizer`.
    """

    def __init__(
        self,
        d_model: int = 96,
        d_ff: int = 192,
        num_experts: int = 32,
        top_k: int = 8,
        group_size: int = 32,
        router_temperature: float = 0.35,
        seed: int = 42,
    ) -> None:
        super().__init__()
        if not (1 <= top_k <= num_experts):
            raise ValueError("top_k must be in [1, num_experts]")
        if router_temperature <= 0.0:
            raise ValueError("router_temperature must be positive")

        self.d_model = d_model
        self.d_ff = d_ff
        self.num_experts = num_experts
        self.top_k = top_k
        self.group_size = group_size
        self.router_temperature = router_temperature
        self.quantizer = ProgressiveBitPlaneQuantizer(group_size=group_size)

        torch.manual_seed(seed)
        self.router = nn.Linear(d_model, num_experts, bias=True)
        # Mild Zipf-like popularity prior in router bias (typical of real MoE models
        # where hot experts are routed more frequently across tokens).
        with torch.no_grad():
            ranks = torch.arange(1, num_experts + 1, dtype=torch.float32)
            pop_bias = 0.65 * torch.log(1.0 / (ranks ** 0.75))
            pop_bias = pop_bias - pop_bias.mean()
            self.router.bias.copy_(pop_bias)

        self.experts = nn.ModuleList([_SwiGLUExpert(d_model, d_ff) for _ in range(num_experts)])

        self._packed_experts: list[dict[str, QuantizedBitPlanes]] = []
        self._expert_plane_bytes: list[dict[int, int]] = []
        self._calibrated_distortion: dict[int, float] = {0: 1.0, 2: 0.125, 3: 0.031, 4: 0.0078}
        self._reconstructed_cache: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

        self.quantize_experts()

    @torch.no_grad()
    def quantize_experts(self) -> None:
        """Pack all expert weights into progressive 2/3/4-bit bit-planes and calibrate distortion."""
        with _single_thread_cpu():
            self._packed_experts = []
            self._expert_plane_bytes = []
            self._reconstructed_cache.clear()

            rel_mse_sums = {2: 0.0, 3: 0.0, 4: 0.0}
            count = 0

            for expert in self.experts:
                assert isinstance(expert, _SwiGLUExpert)
                packed = {
                    "w_gate": self.quantizer.pack(expert.w_gate.weight, group_size=self.group_size),
                    "w_up": self.quantizer.pack(expert.w_up.weight, group_size=self.group_size),
                    "w_down": self.quantizer.pack(expert.w_down.weight, group_size=self.group_size),
                }
                self._packed_experts.append(packed)

                plane_sizes = {
                    tier: sum(p.plane_bytes(tier) for p in packed.values())
                    for tier in (2, 3, 4)
                }
                self._expert_plane_bytes.append(plane_sizes)

                # Calibrate empirical relative MSE on first 4 experts for fast DP setup
                if count < 4:
                    for name, w_tensor in (
                        ("w_gate", expert.w_gate.weight),
                        ("w_up", expert.w_up.weight),
                        ("w_down", expert.w_down.weight),
                    ):
                        denom = float(w_tensor.pow(2).sum().item()) + 1e-12
                        for b in (2, 3, 4):
                            w_rec = self.quantizer.reconstruct(packed[name], b, dtype=w_tensor.dtype)
                            rel_mse_sums[b] += float((w_tensor - w_rec).pow(2).sum().item()) / denom
                    count += 1

            norm = max(1, count * 3)
            self._calibrated_distortion = {
                0: 1.0,
                2: rel_mse_sums[2] / norm,
                3: rel_mse_sums[3] / norm,
                4: rel_mse_sums[4] / norm,
            }

    @property
    def total_4bit_model_bytes(self) -> int:
        """Total storage footprint of all experts at full 4-bit precision."""
        return sum(sum(sizes.values()) for sizes in self._expert_plane_bytes)

    @torch.no_grad()
    def _get_expert_weights(
        self, expert_id: int, bits: Literal[2, 3, 4]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        key = (expert_id, bits)
        cached = self._reconstructed_cache.get(key)
        if cached is not None:
            return cached
        packed = self._packed_experts[expert_id]
        weights = (
            self.quantizer.reconstruct(packed["w_gate"], bits),
            self.quantizer.reconstruct(packed["w_up"], bits),
            self.quantizer.reconstruct(packed["w_down"], bits),
        )
        self._reconstructed_cache[key] = weights
        return weights

    @torch.no_grad()
    def route(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute Top-K expert indices and normalized router weights."""
        logits = self.router(x) / self.router_temperature
        topk_logits, topk_indices = torch.topk(logits, k=self.top_k, dim=-1)
        topk_weights = F.softmax(topk_logits, dim=-1)
        return topk_indices, topk_weights

    @torch.no_grad()
    def forward_fp32(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Reference full-precision Top-K MoE forward pass."""
        if x.ndim != 2 or x.shape[1] != self.d_model:
            raise ValueError(f"Expected x of shape (T, {self.d_model}), got {tuple(x.shape)}")
        with _single_thread_cpu():
            topk_indices, topk_weights = self.route(x)
            out = torch.zeros_like(x)
            buckets: dict[int, list[tuple[int, float]]] = {}
            for t in range(x.shape[0]):
                for slot in range(self.top_k):
                    eid = int(topk_indices[t, slot].item())
                    w = float(topk_weights[t, slot].item())
                    buckets.setdefault(eid, []).append((t, w))
            for eid, items in buckets.items():
                tok_idx = torch.tensor([t for t, _ in items], dtype=torch.long, device=x.device)
                w_vec = torch.tensor([w for _, w in items], dtype=x.dtype, device=x.device).unsqueeze(-1)
                exp_out = self.experts[eid](x[tok_idx]) * w_vec
                out.index_add_(0, tok_idx, exp_out)
            return out, topk_indices, topk_weights

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _, _ = self.forward_fp32(x)
        return out

    def allocate_bit_budget(
        self,
        topk_weights: torch.Tensor,
        bit_budget: int,
        mode: Literal["adaptive", "uniform_4bit", "uniform_3bit", "uniform_2bit"] = "adaptive",
    ) -> torch.Tensor:
        """Assign precision tier ``{0, 2, 3, 4}`` for every ``(token, top_k_slot)``."""
        num_tokens, k = topk_weights.shape
        if mode == "uniform_4bit":
            return torch.full((num_tokens, k), 4, dtype=torch.long)
        if mode == "uniform_3bit":
            return torch.full((num_tokens, k), 3, dtype=torch.long)
        if mode == "uniform_2bit":
            return torch.full((num_tokens, k), 2, dtype=torch.long)
        if mode == "adaptive":
            alloc = torch.zeros((num_tokens, k), dtype=torch.long)
            for t in range(num_tokens):
                bits_list = allocate_expert_bits_dp(
                    topk_weights[t],
                    bit_budget=bit_budget,
                    distortion_by_bits=self._calibrated_distortion,
                )
                alloc[t] = torch.tensor(bits_list, dtype=torch.long)
            return alloc
        raise ValueError(f"Unknown allocation mode: {mode!r}")

    @torch.no_grad()
    def evaluate_mode(
        self,
        x: torch.Tensor,
        mode: Literal["adaptive", "uniform_4bit", "uniform_3bit", "uniform_2bit"],
        bit_budget: int = 20,
        cache_budget_bytes: int | None = None,
        fp32_reference: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> MoEEvalResult:
        """Execute quantized MoE forward pass and measure accuracy + storage traffic."""
        with _single_thread_cpu():
            if fp32_reference is None:
                ref_out, topk_indices, topk_weights = self.forward_fp32(x)
            else:
                ref_out, topk_indices, topk_weights = fp32_reference

            num_tokens = x.shape[0]
            if cache_budget_bytes is None:
                # Realistic on-device RAM cache holding 30% of full 4-bit expert weights
                cache_budget_bytes = int(round(0.30 * self.total_4bit_model_bytes))

            alloc = self.allocate_bit_budget(topk_weights, bit_budget=bit_budget, mode=mode)
            cache = ProgressivePlaneCache(
                capacity_bytes=cache_budget_bytes,
                atomic_monolithic=(mode != "adaptive"),
            )

            tier_counts = {0: 0, 2: 0, 3: 0, 4: 0}
            buckets: dict[tuple[int, int], list[tuple[int, float]]] = {}

            # Replay exact token-by-token cache accesses in temporal decode order
            for t in range(num_tokens):
                for slot in range(self.top_k):
                    eid = int(topk_indices[t, slot].item())
                    bits = int(alloc[t, slot].item())
                    tier_counts[bits] += 1
                    if bits == 0:
                        continue
                    cache.access_expert(eid, bits, self._expert_plane_bytes[eid])
                    w = float(topk_weights[t, slot].item())
                    buckets.setdefault((eid, bits), []).append((t, w))

            out = torch.zeros_like(ref_out)
            for (eid, bits), items in buckets.items():
                tok_idx = torch.tensor([t for t, _ in items], dtype=torch.long, device=x.device)
                w_vec = torch.tensor([w for _, w in items], dtype=x.dtype, device=x.device).unsqueeze(-1)
                w_gate, w_up, w_down = self._get_expert_weights(eid, bits)  # type: ignore[arg-type]
                xt = x[tok_idx]
                hidden = F.silu(F.linear(xt, w_gate)) * F.linear(xt, w_up)
                expert_out = F.linear(hidden, w_down) * w_vec
                out.index_add_(0, tok_idx, expert_out)

            cos_sim = float(F.cosine_similarity(out, ref_out, dim=-1).mean().item())
            mse = float(F.mse_loss(out, ref_out).item())
            ref_power = float(ref_out.pow(2).mean().item()) + 1e-12
            rel_mse = mse / ref_power
            mean_bits = float(alloc.sum(dim=-1).to(torch.float64).mean().item())
            mean_active = float((alloc > 0).sum(dim=-1).to(torch.float64).mean().item())

        label = f"{mode}_{bit_budget}" if mode == "adaptive" else mode
        effective_budget = bit_budget if mode == "adaptive" else int(round(mean_bits))

        return MoEEvalResult(
            mode=label,
            bit_budget=effective_budget,
            num_tokens=num_tokens,
            cosine_similarity=cos_sim,
            mse=mse,
            relative_mse=rel_mse,
            mean_bits_per_token=mean_bits,
            mean_active_experts=mean_active,
            total_requested_bytes=cache.total_requested_bytes,
            storage_bytes_read=cache.storage_bytes_read,
            byte_cache_hit_rate=cache.byte_cache_hit_rate,
            plane_hits=cache.plane_hits,
            plane_misses=cache.plane_misses,
            delta_upgrade_reads=cache.delta_upgrade_reads,
            tier_counts=tier_counts,
        )

    @torch.no_grad()
    def benchmark_budgets(
        self,
        x: torch.Tensor,
        budgets: Sequence[int] = (16, 20, 24),
        cache_fraction: float = 0.30,
    ) -> dict[str, Any]:
        """Compare Uniform 4/3/2-Bit Top-K against Adaptive Progressive 2/3/4-Bit budgets."""
        cache_bytes = int(round(cache_fraction * self.total_4bit_model_bytes))
        ref = self.forward_fp32(x)

        uniform4 = self.evaluate_mode(
            x, mode="uniform_4bit", bit_budget=4 * self.top_k, cache_budget_bytes=cache_bytes, fp32_reference=ref
        )
        uniform3 = self.evaluate_mode(
            x, mode="uniform_3bit", bit_budget=3 * self.top_k, cache_budget_bytes=cache_bytes, fp32_reference=ref
        )
        uniform2 = self.evaluate_mode(
            x, mode="uniform_2bit", bit_budget=2 * self.top_k, cache_budget_bytes=cache_bytes, fp32_reference=ref
        )

        adaptive_results = [
            self.evaluate_mode(
                x, mode="adaptive", bit_budget=b, cache_budget_bytes=cache_bytes, fp32_reference=ref
            )
            for b in budgets
        ]

        def _serialize(res: MoEEvalResult) -> dict[str, Any]:
            traffic_red = (
                uniform4.storage_bytes_read / float(res.storage_bytes_read)
                if res.storage_bytes_read > 0
                else float("inf")
            )
            hit_amp = (
                res.byte_cache_hit_rate / uniform4.byte_cache_hit_rate
                if uniform4.byte_cache_hit_rate > 1e-12
                else 1.0
            )
            return {
                "mode": res.mode,
                "bit_budget": res.bit_budget,
                "cosine_similarity": round(res.cosine_similarity, 6),
                "mse": round(res.mse, 8),
                "relative_mse": round(res.relative_mse, 6),
                "mean_bits_per_token": round(res.mean_bits_per_token, 3),
                "mean_active_experts": round(res.mean_active_experts, 3),
                "total_requested_bytes": res.total_requested_bytes,
                "storage_bytes_read": res.storage_bytes_read,
                "byte_cache_hit_rate": round(res.byte_cache_hit_rate, 4),
                "cache_hit_amplification_vs_uniform4": round(hit_amp, 4),
                "delta_upgrade_reads": res.delta_upgrade_reads,
                "storage_traffic_reduction_vs_uniform4": round(traffic_red, 4),
                "tier_counts": dict(res.tier_counts),
            }

        modes_dict: dict[str, Any] = {
            "uniform_4bit": _serialize(uniform4),
            "uniform_3bit": _serialize(uniform3),
            "uniform_2bit": _serialize(uniform2),
        }
        for res in adaptive_results:
            modes_dict[res.mode] = _serialize(res)

        return {
            "num_tokens": int(x.shape[0]),
            "num_experts": self.num_experts,
            "top_k": self.top_k,
            "total_4bit_model_bytes": self.total_4bit_model_bytes,
            "cache_budget_bytes": cache_bytes,
            "cache_fraction": cache_fraction,
            "modes": modes_dict,
        }


# ===========================================================================
# PART 3: Unified End-to-End Benchmark Runner
# ===========================================================================


def _generate_realistic_moe_inputs(
    num_tokens: int,
    d_model: int,
    num_clusters: int = 6,
    seed: int = 42,
) -> torch.Tensor:
    """Generate token hidden states with realistic topical/sequence locality."""
    gen = torch.Generator().manual_seed(seed)
    centers = torch.randn((num_clusters, d_model), generator=gen) * 1.4
    # Assign tokens in short topical bursts (modeling decode sequence locality)
    xs = []
    cluster = 0
    for t in range(num_tokens):
        if t % 8 == 0:
            cluster = int(torch.randint(0, num_clusters, (1,), generator=gen).item())
        noise = torch.randn(d_model, generator=gen) * 0.55
        xs.append(centers[cluster] + noise)
    return torch.stack(xs, dim=0)


def run_dec2026_spec_moe_benchmarks(seed: int = 42) -> dict[str, Any]:
    """Run all late-December 2026 Spec-MK and Adaptive MoE benchmarks on CPU.

    Returns a clean JSON-serializable dictionary of exact measured numbers.
    """
    # 1. Spec-MK exact token & KV-cache equivalence across 100 steps
    verifier = ExactSpeculativeVerifier(
        vocab_size=64,
        d_model=32,
        n_heads=2,
        target_layers=2,
        draft_layers=1,
        draft_noise_std=0.08,
        seed=seed,
    )
    equiv = verifier.verify_equivalence(num_steps=100, gamma=4, seed=seed)

    # 2. Spec-MK persistent scheduler sweep on B200 & MI350X
    scheduler_results: dict[str, Any] = {}
    for hw_name in ("nvidia_b200", "amd_mi350x"):
        sched = SpecMKPersistentScheduler(hw_name)
        sweep = sched.sweep(batch_sizes=(1, 2, 3, 4), gammas=(3, 4, 6), acceptance_rate=0.78)
        rows = [
            {
                "batch_size": r.batch_size,
                "gamma": r.gamma,
                "vllm_ms": round(r.vllm.step_latency_ms, 4),
                "sglang_ms": round(r.sglang.step_latency_ms, 4),
                "serial_mk_ms": round(r.serial_megakernel.step_latency_ms, 4),
                "spec_mk_ms": round(r.spec_mk.step_latency_ms, 4),
                "speedup_vs_vllm": round(r.speedup_vs_vllm, 4),
                "speedup_vs_sglang": round(r.speedup_vs_sglang, 4),
                "speedup_vs_serial_mk": round(r.speedup_vs_serial_mk, 4),
                "launch_saved_vs_vllm_ms": round(r.launch_overhead_saved_ms_vs_vllm, 4),
                "vllm_sm_util": round(r.vllm.sm_utilization, 4),
                "spec_mk_sm_util": round(r.spec_mk.sm_utilization, 4),
                "fallback_skip_rate": round(r.fallback_skip_rate, 4),
                "spec_mk_tok_s": round(r.spec_mk.tokens_per_sec, 1),
            }
            for r in sweep
        ]
        scheduler_results[hw_name] = {
            "min_speedup_vs_vllm": round(min(r.speedup_vs_vllm for r in sweep), 4),
            "max_speedup_vs_vllm": round(max(r.speedup_vs_vllm for r in sweep), 4),
            "min_speedup_vs_sglang": round(min(r.speedup_vs_sglang for r in sweep), 4),
            "max_speedup_vs_sglang": round(max(r.speedup_vs_sglang for r in sweep), 4),
            "min_speedup_vs_serial_mk": round(min(r.speedup_vs_serial_mk for r in sweep), 4),
            "max_speedup_vs_serial_mk": round(max(r.speedup_vs_serial_mk for r in sweep), 4),
            "mean_sm_util_gain_vs_vllm": round(
                sum(r.sm_utilization_gain_vs_vllm for r in sweep) / len(sweep), 4
            ),
            "rows": rows,
        }

    # 3. Progressive 2/3/4-bit bit-plane quantizer SQNR verification
    with _single_thread_cpu():
        gen = torch.Generator().manual_seed(seed)
        sample_weight = torch.randn((256, 256), generator=gen) * 0.05
        quantizer = ProgressiveBitPlaneQuantizer(group_size=64)
        planes = quantizer.pack(sample_weight)
        sqnrs = {
            b: round(quantizer.compute_sqnr_db(sample_weight, quantizer.reconstruct(planes, b)), 4)
            for b in (2, 3, 4)
        }
    quant_summary = {
        "tensor_shape": list(sample_weight.shape),
        "group_size": 64,
        "sqnr_2bit_db": sqnrs[2],
        "sqnr_3bit_db": sqnrs[3],
        "sqnr_4bit_db": sqnrs[4],
        "gain_2_to_3_db": round(sqnrs[3] - sqnrs[2], 4),
        "gain_3_to_4_db": round(sqnrs[4] - sqnrs[3], 4),
        "monotonic_sqnr": sqnrs[2] < sqnrs[3] < sqnrs[4],
        "bytes_2bit": planes.cumulative_bytes(2),
        "bytes_3bit": planes.cumulative_bytes(3),
        "bytes_4bit": planes.cumulative_bytes(4),
        "delta_2_to_3_bytes": planes.delta_bytes(2, 3),
        "delta_3_to_4_bytes": planes.delta_bytes(3, 4),
    }

    # 4. Adaptive Progressive 2/3/4-bit On-Device MoE benchmark
    moe = AdaptiveBitBudgetMoELayer(
        d_model=96,
        d_ff=192,
        num_experts=32,
        top_k=8,
        group_size=32,
        router_temperature=0.35,
        seed=seed,
    )
    x_tokens = _generate_realistic_moe_inputs(num_tokens=96, d_model=96, num_clusters=6, seed=seed)
    moe_bench = moe.benchmark_budgets(x_tokens, budgets=(16, 20, 24), cache_fraction=0.30)

    return {
        "seed": seed,
        "spec_mk_equivalence": equiv,
        "spec_mk_scheduler": scheduler_results,
        "progressive_quantizer": quant_summary,
        "adaptive_moe": moe_bench,
    }


__all__ = [
    "HardwareProfile",
    "SpecMKConfig",
    "SpecMKStepResult",
    "FallbackBranchSpec",
    "SchedulerEngineMetrics",
    "SpecMKComparisonResult",
    "ExactSpeculativeVerifier",
    "SpecMKPersistentScheduler",
    "QuantizedBitPlanes",
    "ProgressiveBitPlaneQuantizer",
    "ProgressivePlaneCache",
    "MoEEvalResult",
    "allocate_expert_bits_dp",
    "AdaptiveBitBudgetMoELayer",
    "run_dec2026_spec_moe_benchmarks",
]
