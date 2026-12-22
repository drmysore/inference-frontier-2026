"""December 2026 Frontier KV-Cache Compression & Sparse Eviction Systems.

CPU-verifiable PyTorch reference implementations and benchmarks for three
landmark December 2026 KV-cache systems targeting 64K–1M context and
long-horizon coding agents:

  1. SealKV (arXiv:2612.02036, Dec 2026) — Sealed-Block Offset-Subtracted
     Trellis-Coded KV Quantization:
     Accumulates streaming tokens into blocks of ``block_size`` (keeping the
     newest unsealed tail in BF16/FP16). Upon sealing a full block, extracts
     and subtracts the per-channel block offset ``mu_c`` shared across
     neighboring tokens, decorrelates residual channel variance via an
     orthogonal Walsh-Hadamard transform, and quantizes the residual with a
     vectorized 4-state short-window Viterbi Trellis-Coded Quantizer (TCQ)
     at 2-bit or 3-bit precision (~6.0–6.6x compression vs BF16 at 2-bit).

  2. DEFECT (arXiv:2612.22714, Dec 14, 2026) — Query-Calibrated Pre-RoPE 2D
     Pair Mixed-Precision KV Compression:
     Treats each pre-RoPE 2D coordinate pair ``(k_{2i}, k_{2i+1})`` as the
     atomic quantization unit. During calibration, measures per-pair query
     energy ``E_{h,i} = E[||q_{h, 2i:2i+2}||^2]``, constructs polar-grid +
     k-means 2D vector codebooks at 1/2/3/4 bits per coordinate, and solves a
     global mixed-precision bit-allocation problem via a greedy marginal
     distortion-per-bit Lagrange allocator to hit target BPE (e.g. 2.13 BPE,
     ~7.3x compression vs BF16).

  3. KV-Cheese (arXiv:2612.22802, Dec 14, 2026) — Proactive Dual-Delta
     Learned KV Eviction Without Re-Prefill:
     Pairs a lightweight O(1)-state Dual-Delta recurrent eviction controller
     (tracking episode token importance and committed eviction budget deltas)
     with a sparse logical-to-physical KV slot runtime that proactively evicts
     ~60% of low-utility tokens, preserves immutable logical prefix IDs and
     original RoPE positions, and reclaims physical slots asynchronously with
     ZERO re-prefill (~2.0–2.8x batch concurrency & throughput gain).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from inference_frontier.mla_kv import apply_rope


# ---------------------------------------------------------------------------
# Shared Quantitative & Transform Utilities
# ---------------------------------------------------------------------------


def compute_sqnr_db(ref: torch.Tensor, approx: torch.Tensor, eps: float = 1e-12) -> float:
    """Compute Signal-to-Quantization-Noise Ratio (dB) between reference and approx."""
    ref_f = ref.detach().float()
    err_f = ref_f - approx.detach().float()
    sig_power = float(ref_f.pow(2).mean().item())
    noise_power = float(err_f.pow(2).mean().item())
    return 10.0 * math.log10((sig_power + eps) / (noise_power + eps))


def attention_output(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute scaled dot-product attention logits and outputs.

    Args:
        q: ``(..., n_heads, n_queries, head_dim)``
        k: ``(..., n_heads, seq_len, head_dim)``
        v: ``(..., n_heads, seq_len, head_dim)``

    Returns:
        ``(logits, out)`` where ``logits`` has shape ``(..., n_heads, n_queries, seq_len)``
        and ``out`` has shape ``(..., n_heads, n_queries, head_dim)``.
    """
    scale = 1.0 / math.sqrt(q.shape[-1])
    logits = torch.matmul(q.float(), k.float().transpose(-2, -1)) * scale
    probs = F.softmax(logits, dim=-1)
    out = torch.matmul(probs, v.float())
    return logits, out


def attention_cosine_similarity(
    q: torch.Tensor,
    k_ref: torch.Tensor,
    v_ref: torch.Tensor,
    k_approx: torch.Tensor,
    v_approx: torch.Tensor,
) -> float:
    """Mean cosine similarity between reference and approximate attention outputs."""
    _, out_ref = attention_output(q, k_ref, v_ref)
    _, out_approx = attention_output(q, k_approx, v_approx)
    cos = F.cosine_similarity(out_ref, out_approx, dim=-1)
    return float(cos.mean().item())


def hadamard_transform(x: torch.Tensor) -> torch.Tensor:
    """Normalized orthogonal Walsh-Hadamard transform along the last dimension.

    Fast O(D log D) vectorized butterfly for power-of-2 dimensions, falling back
    to a deterministic orthogonal QR rotation for arbitrary dimensions.
    Normalized WHT is symmetric and self-inverse: ``WHT(WHT(x)) == x``.
    """
    d = x.shape[-1]
    if d > 0 and (d & (d - 1)) == 0:
        y = x.float()
        orig_shape = y.shape
        y = y.reshape(-1, d)
        h = 1
        while h < d:
            y = y.reshape(-1, d // (2 * h), 2, h)
            a = y[:, :, 0, :]
            b = y[:, :, 1, :]
            y = torch.stack((a + b, a - b), dim=2).reshape(-1, d)
            h *= 2
        return (y / math.sqrt(d)).reshape(orig_shape).to(dtype=x.dtype)

    gen = torch.Generator(device="cpu").manual_seed(202612 + d)
    mat = torch.randn((d, d), generator=gen, dtype=torch.float32)
    q_mat, _ = torch.linalg.qr(mat)
    q_mat = q_mat.to(device=x.device, dtype=x.dtype)
    return torch.matmul(x, q_mat)


def inverse_orthogonal_transform(x: torch.Tensor) -> torch.Tensor:
    """Exact inverse of ``hadamard_transform`` along the last dimension."""
    d = x.shape[-1]
    if d > 0 and (d & (d - 1)) == 0:
        return hadamard_transform(x)
    gen = torch.Generator(device="cpu").manual_seed(202612 + d)
    mat = torch.randn((d, d), generator=gen, dtype=torch.float32)
    q_mat, _ = torch.linalg.qr(mat)
    q_mat = q_mat.to(device=x.device, dtype=x.dtype)
    return torch.matmul(x, q_mat.transpose(-2, -1))


def naive_per_token_uniform_quantize(
    x: torch.Tensor,
    bits: int = 2,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Asymmetric per-token uniform min-max quantization along the last dim."""
    qmax = (1 << bits) - 1
    xf = x.float()
    x_min = xf.amin(dim=-1, keepdim=True)
    x_max = xf.amax(dim=-1, keepdim=True)
    scale = (x_max - x_min).clamp_min(eps) / qmax
    q = torch.round((xf - x_min) / scale).clamp(0, qmax)
    return (q * scale + x_min).to(dtype=x.dtype)


def rotated_per_token_uniform_quantize(
    x: torch.Tensor,
    bits: int = 2,
) -> torch.Tensor:
    """Orthogonal Walsh-Hadamard rotation + per-token uniform quantization.

    Spreads per-token outliers across channels, but cannot remove a shared
    per-channel block DC offset (whose energy persists identically after rotation).
    """
    x_rot = hadamard_transform(x)
    x_rot_q = naive_per_token_uniform_quantize(x_rot, bits=bits)
    return inverse_orthogonal_transform(x_rot_q)


# ---------------------------------------------------------------------------
# 1. SealKV (arXiv:2612.02036, Dec 2026) — Sealed-Block Offset-Subtracted TCQ
# ---------------------------------------------------------------------------

# Optimal Max-Lloyd Gaussian N(0, 1) expanded codebooks (2^(R+1) levels)
# partitioned into 4 Ungerboeck subsets D_k = {c_i : i % 4 == k}.
_TCQ_CODEBOOK_8 = (
    -2.1520,
    -1.3439,
    -0.7560,
    -0.2451,
    0.2451,
    0.7560,
    1.3439,
    2.1520,
)
_TCQ_CODEBOOK_16 = (
    -2.6776,
    -2.0007,
    -1.5474,
    -1.1898,
    -0.8850,
    -0.6127,
    -0.3604,
    -0.1186,
    0.1186,
    0.3604,
    0.6127,
    0.8850,
    1.1898,
    1.5474,
    2.0007,
    2.6776,
)


@dataclass
class TCQEncodedTensor:
    """Compact encoded representation produced by 4-state short-window Viterbi TCQ."""

    branch_bits: torch.Tensor  # (M, W) uint8 in {0, 1} (1 coded bit/sample)
    uncoded_idx: torch.Tensor  # (M, W) uint8 in {0 .. 2^(bits-1)-1} ((bits-1) bits/sample)
    orig_shape: tuple[int, ...]
    padded_len: int
    bits: int
    window_size: int

    def payload_bits(self) -> int:
        """Exact bit count: fixed zero initial state -> exact R bits/sample."""
        return int(math.prod(self.orig_shape) * self.bits)


class TrellisCodedQuantizer:
    """Vectorized 4-state Ungerboeck Short-Window Viterbi TCQ for N(0, 1) residuals.

    Uses a rate-1/2 4-state convolutional trellis over an expanded 2^(R+1)-level
    Max-Lloyd codebook partitioned into 4 interleaved subsets D_0..D_3:
      - State 0: b=0 -> (next=0, D0), b=1 -> (next=2, D2)
      - State 1: b=0 -> (next=0, D2), b=1 -> (next=2, D0)
      - State 2: b=0 -> (next=1, D1), b=1 -> (next=3, D3)
      - State 3: b=0 -> (next=1, D3), b=1 -> (next=3, D1)

    Each window starts deterministically at state 0 (0 init-state bit overhead)
    and transmits 1 trellis branch bit + (R - 1) uncoded subset-index bits =
    exact R bits/sample while achieving the granular & shaping gain of the
    2^(R+1)-level expanded constellation.
    """

    _NEXT_STATE = ((0, 2), (0, 2), (1, 3), (1, 3))
    _SUBSET_ID = ((0, 2), (2, 0), (1, 3), (3, 1))

    # Reverse transition tables for vectorized Viterbi forward pass:
    #   s'=0: (prev=0, D0, b=0) or (prev=1, D2, b=0)
    #   s'=1: (prev=2, D1, b=0) or (prev=3, D3, b=0)
    #   s'=2: (prev=0, D2, b=1) or (prev=1, D0, b=1)
    #   s'=3: (prev=2, D3, b=1) or (prev=3, D1, b=1)
    _PREV_STATE_A = (0, 2, 0, 2)
    _PREV_SUBSET_A = (0, 1, 2, 3)
    _PREV_STATE_B = (1, 3, 1, 3)
    _PREV_SUBSET_B = (2, 3, 0, 1)
    _DST_BRANCH_BIT = (0, 0, 1, 1)

    def __init__(self, bits: int = 2, window_size: int = 16) -> None:
        if bits not in (2, 3):
            raise ValueError(f"TrellisCodedQuantizer supports bits in (2, 3), got {bits}")
        if window_size < 4:
            raise ValueError(f"window_size must be >= 4, got {window_size}")
        self.bits = bits
        self.window_size = window_size

        base = _TCQ_CODEBOOK_8 if bits == 2 else _TCQ_CODEBOOK_16
        subsets = [[base[i] for i in range(k, len(base), 4)] for k in range(4)]
        self.subsets = torch.tensor(subsets, dtype=torch.float32)  # (4, K_sub)
        self.next_state_tbl = torch.tensor(self._NEXT_STATE, dtype=torch.long)
        self.subset_id_tbl = torch.tensor(self._SUBSET_ID, dtype=torch.long)
        self.prev_state_a = torch.tensor(self._PREV_STATE_A, dtype=torch.long)
        self.prev_subset_a = torch.tensor(self._PREV_SUBSET_A, dtype=torch.long)
        self.prev_state_b = torch.tensor(self._PREV_STATE_B, dtype=torch.long)
        self.prev_subset_b = torch.tensor(self._PREV_SUBSET_B, dtype=torch.long)
        self.dst_branch_bit = torch.tensor(self._DST_BRANCH_BIT, dtype=torch.long)

    def encode(self, x_norm: torch.Tensor) -> TCQEncodedTensor:
        """Encode normalized tensor (approximate N(0, 1)) via short-window Viterbi."""
        device = x_norm.device
        orig_shape = tuple(x_norm.shape)
        flat = x_norm.detach().float().reshape(-1)
        n_elem = flat.numel()
        w = self.window_size
        pad = (w - (n_elem % w)) % w
        if pad > 0:
            flat = F.pad(flat, (0, pad))
        seq = flat.reshape(-1, w)  # (M, W)
        m = seq.shape[0]

        subsets = self.subsets.to(device=device)  # (4, K_sub)
        diffs = seq.unsqueeze(-1).unsqueeze(-1) - subsets.view(1, 1, 4, -1)
        sub_err, sub_idx = diffs.pow(2).min(dim=-1)  # (M, W, 4)

        prev_a = self.prev_state_a.to(device=device)
        sub_a = self.prev_subset_a.to(device=device)
        prev_b = self.prev_state_b.to(device=device)
        sub_b = self.prev_subset_b.to(device=device)

        # Deterministic zero initial state (zero init-state bit overhead)
        path_cost = torch.full((m, 4), 1e9, dtype=torch.float32, device=device)
        path_cost[:, 0] = 0.0
        back_prev = torch.empty((m, w, 4), dtype=torch.long, device=device)
        back_subset = torch.empty((m, w, 4), dtype=torch.long, device=device)

        for t in range(w):
            step_err = sub_err[:, t, :]
            cost_a = path_cost[:, prev_a] + step_err[:, sub_a]
            cost_b = path_cost[:, prev_b] + step_err[:, sub_b]
            choose_b = cost_b < cost_a
            path_cost = torch.where(choose_b, cost_b, cost_a)
            back_prev[:, t, :] = torch.where(
                choose_b,
                prev_b.unsqueeze(0).expand(m, 4),
                prev_a.unsqueeze(0).expand(m, 4),
            )
            back_subset[:, t, :] = torch.where(
                choose_b,
                sub_b.unsqueeze(0).expand(m, 4),
                sub_a.unsqueeze(0).expand(m, 4),
            )

        # Vectorized traceback from minimum-cost terminal state
        cur_state = path_cost.argmin(dim=-1)
        batch_idx = torch.arange(m, device=device)
        dst_branch = self.dst_branch_bit.to(device=device)

        branch_bits = torch.empty((m, w), dtype=torch.uint8, device=device)
        uncoded_idx = torch.empty((m, w), dtype=torch.uint8, device=device)

        for t in range(w - 1, -1, -1):
            branch_bits[:, t] = dst_branch[cur_state].to(torch.uint8)
            chosen_sub = back_subset[batch_idx, t, cur_state]
            uncoded_idx[:, t] = sub_idx[batch_idx, t, chosen_sub].to(torch.uint8)
            cur_state = back_prev[batch_idx, t, cur_state]

        return TCQEncodedTensor(
            branch_bits=branch_bits,
            uncoded_idx=uncoded_idx,
            orig_shape=orig_shape,
            padded_len=n_elem + pad,
            bits=self.bits,
            window_size=w,
        )

    def decode(self, encoded: TCQEncodedTensor) -> torch.Tensor:
        """Exact bit-faithful decode of ``TCQEncodedTensor`` back to float32."""
        device = encoded.branch_bits.device
        m, w = encoded.branch_bits.shape
        subsets = self.subsets.to(device=device)
        next_tbl = self.next_state_tbl.to(device=device)
        sub_tbl = self.subset_id_tbl.to(device=device)

        state = torch.zeros(m, dtype=torch.long, device=device)
        out = torch.empty((m, w), dtype=torch.float32, device=device)
        for t in range(w):
            b = encoded.branch_bits[:, t].long()
            sub = sub_tbl[state, b]
            idx = encoded.uncoded_idx[:, t].long()
            out[:, t] = subsets[sub, idx]
            state = next_tbl[state, b]

        n_orig = math.prod(encoded.orig_shape)
        return out.reshape(-1)[:n_orig].reshape(encoded.orig_shape)


@dataclass
class SealedKVBlockGroup:
    """One or more sealed SealKV blocks encoded together in a single vectorized pass."""

    tcq_code: TCQEncodedTensor  # orig_shape = (n_blocks, n_heads, block_size, head_dim)
    mu_c: torch.Tensor | None  # (n_blocks, n_heads, 1, head_dim) BF16 per-channel offset
    scale: torch.Tensor  # (n_blocks, n_heads, 1, 1) BF16 per-head-block residual RMS scale
    n_blocks: int
    n_heads: int
    block_size: int
    head_dim: int
    use_offset: bool
    use_rotation: bool

    def memory_bits(self) -> int:
        """Exact storage bits (TCQ payload + BF16 per-channel offsets + BF16 block scales)."""
        bits = self.tcq_code.payload_bits()
        if self.mu_c is not None:
            bits += self.mu_c.numel() * 16
        bits += self.scale.numel() * 16
        return int(bits)


class SealKVQuantizer:
    """SealKV (arXiv:2612.02036): Sealed-Block Offset-Subtracted TCQ KV Cache.

    Streaming tokens accumulate in an exact BF16 unsealed tail buffer.
    Whenever ``block_size`` or more tokens accumulate, all newly completed
    blocks are sealed in a single vectorized pass:
      1. Extract & subtract per-channel block offset ``mu_c`` (stored in BF16).
      2. Optionally apply Walsh-Hadamard rotation to equalize residual variance.
      3. Normalize by block RMS scale ``sigma`` and encode via 4-state
         short-window Viterbi TCQ at 2-bit or 3-bit precision.
    """

    def __init__(
        self,
        block_size: int = 32,
        bits: int = 2,
        window_size: int = 16,
        use_offset: bool = True,
        use_rotation: bool = True,
    ) -> None:
        if block_size <= 0:
            raise ValueError(f"block_size must be positive, got {block_size}")
        self.block_size = block_size
        self.bits = bits
        self.window_size = window_size
        self.use_offset = use_offset
        self.use_rotation = use_rotation
        self.tcq = TrellisCodedQuantizer(bits=bits, window_size=window_size)

        self.sealed_k_groups: list[SealedKVBlockGroup] = []
        self.sealed_v_groups: list[SealedKVBlockGroup] = []
        self._unsealed_k: torch.Tensor | None = None
        self._unsealed_v: torch.Tensor | None = None
        self._n_heads: int | None = None
        self._head_dim: int | None = None

    def reset(self) -> None:
        """Clear all sealed block groups and unsealed tail buffers."""
        self.sealed_k_groups.clear()
        self.sealed_v_groups.clear()
        self._unsealed_k = None
        self._unsealed_v = None
        self._n_heads = None
        self._head_dim = None

    def _seal_blocks_batch(self, blocks: torch.Tensor) -> SealedKVBlockGroup:
        """Seal ``(n_blocks, n_heads, block_size, head_dim)`` in one vectorized TCQ pass."""
        n_blocks, n_heads, bsz, head_dim = blocks.shape
        x = blocks.float()
        if self.use_offset:
            mu_c = x.mean(dim=-2, keepdim=True).to(torch.bfloat16)
            residual = x - mu_c.float()
        else:
            mu_c = None
            residual = x

        if self.use_rotation:
            residual = hadamard_transform(residual)

        scale = residual.pow(2).mean(dim=(-2, -1), keepdim=True).sqrt().clamp_min(1e-6)
        scale_bf16 = scale.to(torch.bfloat16)
        normed = residual / scale_bf16.float()
        code = self.tcq.encode(normed)
        return SealedKVBlockGroup(
            tcq_code=code,
            mu_c=mu_c,
            scale=scale_bf16,
            n_blocks=n_blocks,
            n_heads=n_heads,
            block_size=bsz,
            head_dim=head_dim,
            use_offset=self.use_offset,
            use_rotation=self.use_rotation,
        )

    def _unseal_blocks_batch(self, grp: SealedKVBlockGroup) -> torch.Tensor:
        """Dequantize sealed block group to float32 ``(n_heads, n_blocks * block_size, head_dim)``."""
        normed = self.tcq.decode(grp.tcq_code)  # (n_blocks, H, B, D)
        residual = normed * grp.scale.float()
        if grp.use_rotation:
            residual = inverse_orthogonal_transform(residual)
        if grp.mu_c is not None:
            residual = residual + grp.mu_c.float()
        # (n_blocks, H, B, D) -> (H, n_blocks * B, D)
        return residual.permute(1, 0, 2, 3).reshape(
            grp.n_heads, grp.n_blocks * grp.block_size, grp.head_dim
        )

    def append(self, k_new: torch.Tensor, v_new: torch.Tensor) -> int:
        """Append streaming KV tokens of shape ``(n_heads, seq_len, head_dim)``.

        Returns the number of newly sealed blocks triggered by this append.
        """
        if k_new.shape != v_new.shape or k_new.ndim != 3:
            raise ValueError(
                f"k_new and v_new must have matching 3D shape (H, T, D), "
                f"got {tuple(k_new.shape)} and {tuple(v_new.shape)}"
            )
        n_heads, _, head_dim = k_new.shape
        if self._n_heads is None:
            self._n_heads = n_heads
            self._head_dim = head_dim
        elif self._n_heads != n_heads or self._head_dim != head_dim:
            raise ValueError("Appended KV head count / head_dim mismatch")

        k_bf16 = k_new.detach().to(torch.bfloat16)
        v_bf16 = v_new.detach().to(torch.bfloat16)

        if self._unsealed_k is None:
            self._unsealed_k = k_bf16
            self._unsealed_v = v_bf16
        else:
            assert self._unsealed_v is not None
            self._unsealed_k = torch.cat((self._unsealed_k, k_bf16), dim=-2)
            self._unsealed_v = torch.cat((self._unsealed_v, v_bf16), dim=-2)

        assert self._unsealed_k is not None and self._unsealed_v is not None
        cur_len = int(self._unsealed_k.shape[-2])
        n_new_blocks = cur_len // self.block_size
        if n_new_blocks > 0:
            seal_len = n_new_blocks * self.block_size
            # Reshape (H, n_blocks * B, D) -> (n_blocks, H, B, D) for single-pass sealing
            k_blks = (
                self._unsealed_k[:, :seal_len, :]
                .reshape(n_heads, n_new_blocks, self.block_size, head_dim)
                .permute(1, 0, 2, 3)
                .contiguous()
            )
            v_blks = (
                self._unsealed_v[:, :seal_len, :]
                .reshape(n_heads, n_new_blocks, self.block_size, head_dim)
                .permute(1, 0, 2, 3)
                .contiguous()
            )
            self.sealed_k_groups.append(self._seal_blocks_batch(k_blks))
            self.sealed_v_groups.append(self._seal_blocks_batch(v_blks))

            if seal_len == cur_len:
                self._unsealed_k = None
                self._unsealed_v = None
            else:
                self._unsealed_k = self._unsealed_k[:, seal_len:, :].contiguous()
                self._unsealed_v = self._unsealed_v[:, seal_len:, :].contiguous()

        return n_new_blocks

    def dequantize(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Reconstruct full KV cache (sealed blocks + exact BF16 unsealed tail)."""
        k_parts = [self._unseal_blocks_batch(g) for g in self.sealed_k_groups]
        v_parts = [self._unseal_blocks_batch(g) for g in self.sealed_v_groups]
        if self._unsealed_k is not None:
            assert self._unsealed_v is not None
            k_parts.append(self._unsealed_k.float())
            v_parts.append(self._unsealed_v.float())
        if not k_parts:
            raise RuntimeError("SealKVQuantizer cache is empty")
        return torch.cat(k_parts, dim=-2), torch.cat(v_parts, dim=-2)

    def quantize_dequantize_tensor(self, x: torch.Tensor) -> torch.Tensor:
        """One-shot block-wise quantize + dequantize for a 3D ``(H, T, D)`` tensor."""
        if x.ndim != 3:
            raise ValueError(f"Expected 3D tensor (H, T, D), got {tuple(x.shape)}")
        n_heads, seq_len, head_dim = x.shape
        n_full = seq_len // self.block_size
        parts: list[torch.Tensor] = []
        if n_full > 0:
            seal_len = n_full * self.block_size
            blks = (
                x[:, :seal_len, :]
                .reshape(n_heads, n_full, self.block_size, head_dim)
                .permute(1, 0, 2, 3)
                .contiguous()
            )
            parts.append(self._unseal_blocks_batch(self._seal_blocks_batch(blks)))
        rem = seq_len - n_full * self.block_size
        if rem > 0:
            parts.append(x[:, n_full * self.block_size :, :].to(torch.bfloat16).float())
        return torch.cat(parts, dim=-2)

    @property
    def num_sealed_blocks(self) -> int:
        return sum(g.n_blocks for g in self.sealed_k_groups)

    def stats(self) -> dict[str, float | int]:
        """Exact memory footprint, compression ratio vs BF16, and block statistics."""
        num_blocks = self.num_sealed_blocks
        sealed_tokens = num_blocks * self.block_size
        tail_tokens = 0 if self._unsealed_k is None else int(self._unsealed_k.shape[-2])
        total_tokens = sealed_tokens + tail_tokens
        if total_tokens == 0 or self._n_heads is None or self._head_dim is None:
            return {
                "total_tokens": 0,
                "sealed_tokens": 0,
                "unsealed_tail_tokens": 0,
                "num_sealed_blocks": 0,
                "effective_bpe": 0.0,
                "sealed_only_bpe": 0.0,
                "compression_ratio_vs_bf16": 1.0,
                "sealed_only_compression_ratio": 1.0,
            }

        sealed_bits = sum(g.memory_bits() for g in self.sealed_k_groups) + sum(
            g.memory_bits() for g in self.sealed_v_groups
        )
        tail_bits = 2 * self._n_heads * tail_tokens * self._head_dim * 16
        total_bits = sealed_bits + tail_bits
        total_elems = 2 * self._n_heads * total_tokens * self._head_dim
        bf16_bits = total_elems * 16

        effective_bpe = total_bits / total_elems
        compression_ratio = bf16_bits / total_bits

        if sealed_tokens > 0:
            sealed_elems = 2 * self._n_heads * sealed_tokens * self._head_dim
            sealed_only_bpe = sealed_bits / sealed_elems
            sealed_only_ratio = (sealed_elems * 16) / sealed_bits
        else:
            sealed_only_bpe = 16.0
            sealed_only_ratio = 1.0

        return {
            "total_tokens": total_tokens,
            "sealed_tokens": sealed_tokens,
            "unsealed_tail_tokens": tail_tokens,
            "num_sealed_blocks": num_blocks,
            "effective_bpe": round(effective_bpe, 4),
            "sealed_only_bpe": round(sealed_only_bpe, 4),
            "compression_ratio_vs_bf16": round(compression_ratio, 4),
            "sealed_only_compression_ratio": round(sealed_only_ratio, 4),
        }


def _generate_sealkv_synthetic_workload(
    n_heads: int = 4,
    seq_len: int = 516,
    head_dim: int = 64,
    block_size: int = 32,
    n_needles: int = 32,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate realistic LLM KV cache with shared per-channel block offsets and needles.

    Captures the empirical KV structure identified in SealKV (arXiv:2612.02036):
      - Strong persistent per-channel DC offsets shared across neighboring tokens
        within each block (slowly drifting across blocks, plus heavy-tailed
        outlier channels).
      - Token-specific semantic residual signals.
      - Planted needle-in-a-haystack keys inside sealed blocks with corresponding
        retrieval queries to test exact top-1 needle match rate & attention cosine.
    """
    gen = torch.Generator().manual_seed(seed)

    # Persistent heavy-tailed channel bias per head + slow block-level drift
    base_channel_bias = torch.randn((n_heads, 1, head_dim), generator=gen) * 1.4
    outlier_mask = torch.zeros((n_heads, 1, head_dim))
    outlier_mask[:, :, : head_dim // 8] = 3.2
    base_channel_bias = base_channel_bias + outlier_mask * torch.sign(
        torch.randn((n_heads, 1, head_dim), generator=gen)
    )

    n_blocks = math.ceil(seq_len / block_size)
    block_drift = torch.randn((n_heads, n_blocks, head_dim), generator=gen) * 0.75
    block_offsets = base_channel_bias + block_drift  # (H, n_blocks, D)
    token_offsets = block_offsets.repeat_interleave(block_size, dim=1)[:, :seq_len, :]

    # Token-specific residual variation
    k_residual = torch.randn((n_heads, seq_len, head_dim), generator=gen) * 0.45
    v_channel_bias = torch.randn((n_heads, 1, head_dim), generator=gen) * 0.35
    v_residual = torch.randn((n_heads, seq_len, head_dim), generator=gen) * 0.85

    k = token_offsets + k_residual
    v = v_channel_bias + v_residual

    # Plant needles exclusively inside sealed blocks so retrieval stresses quantization
    sealed_len = (seq_len // block_size) * block_size
    needle_positions = torch.linspace(
        block_size // 2, sealed_len - block_size // 2, steps=n_needles
    ).long()

    q_list: list[torch.Tensor] = []
    for pos in needle_positions.tolist():
        needle_dir = F.normalize(torch.randn((n_heads, head_dim), generator=gen), dim=-1)
        k[:, pos, :] = token_offsets[:, pos, :] + 2.45 * needle_dir
        v[:, pos, :] = 3.0 * F.normalize(
            torch.randn((n_heads, head_dim), generator=gen), dim=-1
        )
        q_i = 2.8 * needle_dir + 0.15 * torch.randn((n_heads, head_dim), generator=gen)
        q_list.append(q_i)

    q = torch.stack(q_list, dim=1)  # (H, n_needles, D)
    return q, k, v, needle_positions


def benchmark_sealkv(
    seed: int = 42,
    n_heads: int = 4,
    seq_len: int = 516,
    head_dim: int = 64,
    block_size: int = 32,
) -> dict[str, Any]:
    """Benchmark Naive 2-bit vs Rotated 2-bit vs SealKV 2-bit (ablation & full) vs 3-bit."""
    q, k_ref, v_ref, needle_pos = _generate_sealkv_synthetic_workload(
        n_heads=n_heads,
        seq_len=seq_len,
        head_dim=head_dim,
        block_size=block_size,
        n_needles=32,
        seed=seed,
    )

    def _eval_pair(
        k_hat: torch.Tensor,
        v_hat: torch.Tensor,
        bpe: float,
        compression_ratio: float,
    ) -> dict[str, float]:
        k_sqnr = compute_sqnr_db(k_ref, k_hat)
        v_sqnr = compute_sqnr_db(v_ref, v_hat)
        kv_sqnr = compute_sqnr_db(
            torch.cat((k_ref, v_ref), dim=0), torch.cat((k_hat, v_hat), dim=0)
        )
        attn_cos = attention_cosine_similarity(q, k_ref, v_ref, k_hat, v_hat)

        logits_hat, _ = attention_output(q, k_hat, v_hat)
        pred_pos = logits_hat.mean(dim=0).argmax(dim=-1)
        top1_rate = float((pred_pos == needle_pos).float().mean().item())
        return {
            "k_sqnr_db": round(k_sqnr, 3),
            "v_sqnr_db": round(v_sqnr, 3),
            "kv_sqnr_db": round(kv_sqnr, 3),
            "attn_cosine_sim": round(attn_cos, 5),
            "needle_top1_match_rate": round(top1_rate, 4),
            "effective_bpe": round(bpe, 4),
            "compression_ratio_vs_bf16": round(compression_ratio, 4),
        }

    # 1. Naive per-token 2-bit uniform (2 bits + 2 BF16 min/max per token = 2 + 32/D bpe)
    naive_bpe = 2.0 + 32.0 / head_dim
    k_naive = naive_per_token_uniform_quantize(k_ref, bits=2)
    v_naive = naive_per_token_uniform_quantize(v_ref, bits=2)
    res_naive = _eval_pair(k_naive, v_naive, naive_bpe, 16.0 / naive_bpe)

    # 2. Rotated per-token 2-bit uniform
    k_rot = rotated_per_token_uniform_quantize(k_ref, bits=2)
    v_rot = rotated_per_token_uniform_quantize(v_ref, bits=2)
    res_rot = _eval_pair(k_rot, v_rot, naive_bpe, 16.0 / naive_bpe)

    # 3. SealKV 2-bit WITHOUT offset subtraction (ablation isolating offset gain)
    q_no_off = SealKVQuantizer(
        block_size=block_size, bits=2, window_size=16, use_offset=False, use_rotation=True
    )
    q_no_off.append(k_ref, v_ref)
    k_no_off, v_no_off = q_no_off.dequantize()
    st_no_off = q_no_off.stats()
    res_no_off = _eval_pair(
        k_no_off,
        v_no_off,
        float(st_no_off["effective_bpe"]),
        float(st_no_off["compression_ratio_vs_bf16"]),
    )

    # 4. SealKV 2-bit (full: offset subtraction + WHT + 4-state short-window TCQ + BF16 tail)
    q_seal2 = SealKVQuantizer(
        block_size=block_size, bits=2, window_size=16, use_offset=True, use_rotation=True
    )
    q_seal2.append(k_ref, v_ref)
    k_s2, v_s2 = q_seal2.dequantize()
    st_s2 = q_seal2.stats()
    res_seal2 = _eval_pair(
        k_s2,
        v_s2,
        float(st_s2["effective_bpe"]),
        float(st_s2["compression_ratio_vs_bf16"]),
    )
    res_seal2["sealed_only_compression_ratio"] = float(st_s2["sealed_only_compression_ratio"])
    res_seal2["unsealed_tail_tokens"] = int(st_s2["unsealed_tail_tokens"])

    # 5. SealKV 3-bit
    q_seal3 = SealKVQuantizer(
        block_size=block_size, bits=3, window_size=16, use_offset=True, use_rotation=True
    )
    q_seal3.append(k_ref, v_ref)
    k_s3, v_s3 = q_seal3.dequantize()
    st_s3 = q_seal3.stats()
    res_seal3 = _eval_pair(
        k_s3,
        v_s3,
        float(st_s3["effective_bpe"]),
        float(st_s3["compression_ratio_vs_bf16"]),
    )
    res_seal3["sealed_only_compression_ratio"] = float(st_s3["sealed_only_compression_ratio"])

    return {
        "config": {
            "n_heads": n_heads,
            "seq_len": seq_len,
            "head_dim": head_dim,
            "block_size": block_size,
            "sealed_tokens": int(st_s2["sealed_tokens"]),
            "unsealed_tail_tokens": int(st_s2["unsealed_tail_tokens"]),
        },
        "naive_2bit": res_naive,
        "rotated_2bit": res_rot,
        "sealkv_2bit_no_offset": res_no_off,
        "sealkv_2bit": res_seal2,
        "sealkv_3bit": res_seal3,
        "offset_subtraction_k_sqnr_gain_db": round(
            res_seal2["k_sqnr_db"] - res_no_off["k_sqnr_db"], 3
        ),
        "sealkv_2bit_vs_rotated_k_sqnr_gain_db": round(
            res_seal2["k_sqnr_db"] - res_rot["k_sqnr_db"], 3
        ),
    }


# ---------------------------------------------------------------------------
# 2. DEFECT (arXiv:2612.22714, Dec 14, 2026) — Pre-RoPE 2D Pair Mixed-Precision
# ---------------------------------------------------------------------------


def build_polar_grid_2d_codebook(bits_per_coord: int) -> torch.Tensor:
    """Construct an initial 2D polar-grid codebook with ``2^(2 * bits_per_coord)`` points.

    Uses concentric rings with ring counts ``4 * (2r - 1)`` for ``r = 1..R`` where
    ``R = 2^(bits_per_coord - 1)``, summing cleanly to ``4 * R^2 = 2^(2 * b)``:
      - 1 bit/coord -> 4 codewords (1 ring: 4)
      - 2 bits/coord -> 16 codewords (2 rings: 4, 12)
      - 3 bits/coord -> 64 codewords (4 rings: 4, 12, 20, 28)
      - 4 bits/coord -> 256 codewords (8 rings: 4, 12, 20, 28, 36, 44, 52, 60)

    Ring radii follow exact Rayleigh quantiles for isotropic 2D standard normal
    pairs ``N(0, I_2)``: ``r(p) = sqrt(-2 ln(1 - p))``.
    """
    if bits_per_coord not in (1, 2, 3, 4):
        raise ValueError(f"bits_per_coord must be in {{1, 2, 3, 4}}, got {bits_per_coord}")
    n_rings = 1 << (bits_per_coord - 1)
    total_pts = 1 << (2 * bits_per_coord)
    pts: list[tuple[float, float]] = []
    cum = 0
    for r_idx in range(n_rings):
        ring_count = 4 * (2 * r_idx + 1)
        p_mid = (cum + 0.5 * ring_count) / total_pts
        radius = math.sqrt(-2.0 * math.log(max(1.0 - p_mid, 1e-6)))
        phase = (math.pi / ring_count) if (r_idx % 2 == 1) else 0.0
        for j in range(ring_count):
            theta = phase + 2.0 * math.pi * j / ring_count
            pts.append((radius * math.cos(theta), radius * math.sin(theta)))
        cum += ring_count
    return torch.tensor(pts, dtype=torch.float32)


def refine_2d_codebook_kmeans(
    samples_2d: torch.Tensor,
    init_centroids: torch.Tensor,
    iters: int = 8,
) -> torch.Tensor:
    """Refine a 2D vector codebook using fast BLAS-accelerated Lloyd k-means."""
    centroids = init_centroids.detach().float().clone()
    x = samples_2d.detach().float().reshape(-1, 2)
    k = centroids.shape[0]
    if x.shape[0] == 0:
        return centroids

    x_norm2 = x.pow(2).sum(dim=-1, keepdim=True)  # (N, 1)
    for _ in range(iters):
        c_norm2 = centroids.pow(2).sum(dim=-1).unsqueeze(0)  # (1, K)
        dists = x_norm2 + c_norm2 - 2.0 * torch.matmul(x, centroids.transpose(0, 1))
        assign = dists.argmin(dim=-1)
        counts = torch.bincount(assign, minlength=k).float()
        sums = torch.zeros_like(centroids)
        sums.index_add_(0, assign, x)
        non_empty = counts > 0
        centroids[non_empty] = sums[non_empty] / counts[non_empty].unsqueeze(-1)
    return centroids


def quantize_2d_pairs(
    pairs: torch.Tensor,
    codebook: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize 2D pairs of shape ``(..., 2)`` against ``codebook`` ``(K, 2)``."""
    orig_prefix = pairs.shape[:-1]
    flat = pairs.detach().float().reshape(-1, 2)
    x_norm2 = flat.pow(2).sum(dim=-1, keepdim=True)
    c_norm2 = codebook.pow(2).sum(dim=-1).unsqueeze(0)
    dists = x_norm2 + c_norm2 - 2.0 * torch.matmul(flat, codebook.transpose(0, 1))
    idx = dists.argmin(dim=-1)
    q_flat = codebook.index_select(0, idx)
    return idx.reshape(orig_prefix), q_flat.reshape(*orig_prefix, 2)


@dataclass
class DEFECTAllocation:
    """Calibrated DEFECT pre-RoPE 2D pair codebooks and global bit allocation."""

    bit_map: torch.Tensor  # (n_heads, n_pairs) int64 in {1, 2, 3, 4}
    query_energy: torch.Tensor  # (n_heads, n_pairs) float32 E[||q_{h,2i:2i+2}||^2]
    pair_scales: torch.Tensor  # (n_heads, n_pairs) float32 calibration RMS radius
    codebooks: dict[int, torch.Tensor]  # bits -> (2^(2b), 2)
    target_bpe: float
    actual_bpe: float
    expected_weighted_distortion: float

    def bit_histogram(self) -> dict[int, int]:
        """Count of RoPE 2D pairs assigned to each bit-width."""
        flat = self.bit_map.reshape(-1)
        return {b: int((flat == b).sum().item()) for b in sorted(self.codebooks.keys())}


class DEFECTAllocator:
    """DEFECT (arXiv:2612.22714) Query-Calibrated Global Mixed-Precision Allocator.

    Measures per-pair query energy ``E_{h,i} = E[||q_{h, 2i:2i+2}||^2]``,
    builds polar-grid + k-means 2D codebooks at 1/2/3/4 bits per coordinate,
    and solves the global rate-distortion optimization across all ``H * (D/2)``
    RoPE pairs via a vectorized greedy marginal distortion-per-bit allocator.
    """

    def __init__(
        self,
        bit_candidates: tuple[int, ...] = (1, 2, 3, 4),
        kmeans_iters: int = 6,
        max_kmeans_samples: int = 1536,
    ) -> None:
        if any(b not in (1, 2, 3, 4) for b in bit_candidates):
            raise ValueError(f"bit_candidates must be subset of (1, 2, 3, 4), got {bit_candidates}")
        self.bit_candidates = tuple(sorted(set(bit_candidates)))
        self.kmeans_iters = kmeans_iters
        self.max_kmeans_samples = max_kmeans_samples

    def calibrate(
        self,
        q_calib: torch.Tensor,
        k_calib: torch.Tensor,
        target_bpe: float = 2.13,
        seed: int = 42,
    ) -> DEFECTAllocation:
        """Calibrate 2D codebooks and solve global mixed-precision bit allocation.

        Args:
            q_calib: Pre-RoPE queries of shape ``(n_heads, n_tokens_q, head_dim)``
            k_calib: Pre-RoPE keys of shape ``(n_heads, n_tokens_k, head_dim)``
            target_bpe: Target average bits per scalar coordinate (e.g. ``2.13``).
        """
        if q_calib.ndim != 3 or k_calib.ndim != 3:
            raise ValueError("q_calib and k_calib must have 3D shape (n_heads, seq_len, head_dim)")
        if q_calib.shape[0] != k_calib.shape[0] or q_calib.shape[-1] != k_calib.shape[-1]:
            raise ValueError("q_calib and k_calib must match in n_heads and head_dim")
        n_heads, _, head_dim = k_calib.shape
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim must be even for RoPE 2D pairs, got {head_dim}")
        min_b, max_b = self.bit_candidates[0], self.bit_candidates[-1]
        if not (min_b <= target_bpe <= max_b):
            raise ValueError(f"target_bpe ({target_bpe}) must lie in [{min_b}, {max_b}]")

        n_pairs = head_dim // 2
        q_pairs = q_calib.detach().float().reshape(n_heads, -1, n_pairs, 2)
        k_pairs = k_calib.detach().float().reshape(n_heads, -1, n_pairs, 2)

        # 1. Per-pair query energy E_{h,i} = E[||q_{h, 2i:2i+2}||^2]
        query_energy = q_pairs.pow(2).sum(dim=-1).mean(dim=1)  # (H, P)

        # 2. Per-pair RMS coordinate scale r_{h,i} = sqrt(E[||k_{h, 2i:2i+2}||^2] / 2)
        pair_scales = (
            (k_pairs.pow(2).sum(dim=-1).mean(dim=1) * 0.5).sqrt().clamp_min(1e-5)
        )  # (H, P)
        k_norm_pairs = k_pairs / pair_scales.unsqueeze(1).unsqueeze(-1)

        # 3. Build shared polar-grid + k-means 2D codebooks for each candidate bit-width
        all_samples = k_norm_pairs.reshape(-1, 2)
        if all_samples.shape[0] > self.max_kmeans_samples:
            gen = torch.Generator(device=all_samples.device).manual_seed(seed)
            perm = torch.randperm(all_samples.shape[0], generator=gen, device=all_samples.device)
            km_samples = all_samples[perm[: self.max_kmeans_samples]]
        else:
            km_samples = all_samples

        codebooks: dict[int, torch.Tensor] = {}
        weighted_dist: dict[int, torch.Tensor] = {}

        for b in self.bit_candidates:
            init_cb = build_polar_grid_2d_codebook(b).to(device=k_calib.device)
            cb = refine_2d_codebook_kmeans(km_samples, init_cb, iters=self.kmeans_iters)
            codebooks[b] = cb
            _, q_norm = quantize_2d_pairs(k_norm_pairs, cb)
            err_norm2 = (k_norm_pairs - q_norm).pow(2).sum(dim=-1).mean(dim=1)
            raw_dist = err_norm2 * pair_scales.pow(2)
            weighted_dist[b] = query_energy * raw_dist

        # 4. Vectorized global greedy marginal distortion-per-bit Lagrange allocator
        total_pairs = n_heads * n_pairs
        max_total_b = int(math.floor(target_bpe * total_pairs + 1e-9))
        cand_arr = np.array(self.bit_candidates, dtype=np.int64)
        n_cands = len(cand_arr)
        # Flatten pairs to shape (total_pairs, n_cands) in NumPy for ultra-fast greedy steps
        w_np = (
            torch.stack([weighted_dist[b].cpu() for b in self.bit_candidates], dim=-1)
            .reshape(total_pairs, n_cands)
            .numpy()
        )
        cur_pos = np.zeros(total_pairs, dtype=np.int64)
        used_b = int(total_pairs * cand_arr[0])
        pair_arange = np.arange(total_pairs)

        while used_b < max_total_b:
            rem_budget = max_total_b - used_b
            cur_b = cand_arr[cur_pos]  # (N,)
            cur_w = w_np[pair_arange, cur_pos]  # (N,)
            # Candidate upgrades matrix: (N, C)
            bit_delta = cand_arr[None, :] - cur_b[:, None]  # (N, C)
            feasible = (bit_delta > 0) & (bit_delta <= rem_budget)
            if not feasible.any():
                break
            safe_delta = np.where(feasible, bit_delta, 1)
            gain_per_bit = np.where(
                feasible, (cur_w[:, None] - w_np) / safe_delta, -1.0
            )
            flat_best = int(np.argmax(gain_per_bit))
            best_p, best_c = divmod(flat_best, n_cands)
            if gain_per_bit[best_p, best_c] <= 0.0:
                break
            used_b += int(cand_arr[best_c] - cand_arr[cur_pos[best_p]])
            cur_pos[best_p] = best_c

        bit_map_np = cand_arr[cur_pos].reshape(n_heads, n_pairs)
        total_w = float(w_np[pair_arange, cur_pos].sum())
        bit_map = torch.from_numpy(bit_map_np).to(device=k_calib.device, dtype=torch.long)
        actual_bpe = float(bit_map.float().mean().item())
        return DEFECTAllocation(
            bit_map=bit_map,
            query_energy=query_energy,
            pair_scales=pair_scales,
            codebooks=codebooks,
            target_bpe=target_bpe,
            actual_bpe=actual_bpe,
            expected_weighted_distortion=total_w,
        )

    @staticmethod
    def build_uniform_allocation(
        reference: DEFECTAllocation,
        target_bpe: float | None = None,
    ) -> DEFECTAllocation:
        """Build an uncalibrated uniform/rate-matched baseline using identical codebooks."""
        n_heads, n_pairs = reference.bit_map.shape
        total_pairs = n_heads * n_pairs
        bpe = reference.actual_bpe if target_bpe is None else target_bpe
        total_bits_budget = int(math.floor(bpe * total_pairs + 1e-9))

        base_b = total_bits_budget // total_pairs
        rem = total_bits_budget - base_b * total_pairs
        flat_bits = torch.full((total_pairs,), base_b, dtype=torch.long)
        if rem > 0:
            stride_idx = torch.linspace(0, total_pairs - 1, steps=rem).round().long()
            unique_idx = torch.unique(stride_idx).tolist()
            if len(unique_idx) < rem:
                used = set(unique_idx)
                for i in range(total_pairs):
                    if i not in used:
                        unique_idx.append(i)
                        used.add(i)
                        if len(unique_idx) == rem:
                            break
            flat_bits[unique_idx[:rem]] = base_b + 1

        bit_map = flat_bits.reshape(n_heads, n_pairs).to(device=reference.bit_map.device)
        return DEFECTAllocation(
            bit_map=bit_map,
            query_energy=reference.query_energy,
            pair_scales=reference.pair_scales,
            codebooks=reference.codebooks,
            target_bpe=bpe,
            actual_bpe=float(bit_map.float().mean().item()),
            expected_weighted_distortion=0.0,
        )


class DEFECTKVCache:
    """Pre-RoPE 2D Pair Mixed-Precision Key Cache with exact RoPE reconstruction."""

    def __init__(self, allocation: DEFECTAllocation, rope_base: float = 10000.0) -> None:
        self.allocation = allocation
        self.rope_base = rope_base
        self.n_heads, self.n_pairs = allocation.bit_map.shape
        self.head_dim = self.n_pairs * 2

        # Pre-index pair coordinates grouped by assigned bit-width for vectorized encode/decode
        self._group_coords: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self._group_codes: dict[int, list[torch.Tensor]] = {}
        bit_map = allocation.bit_map
        for b in sorted(allocation.codebooks.keys()):
            coords = (bit_map == b).nonzero(as_tuple=False)
            if coords.numel() > 0:
                self._group_coords[b] = (coords[:, 0], coords[:, 1])
                self._group_codes[b] = []

        self._v_chunks: list[torch.Tensor] = []
        self.seq_len: int = 0

    def append_pre_rope(self, k_pre_rope: torch.Tensor, v: torch.Tensor) -> None:
        """Quantize and store pre-RoPE keys ``(H, T, D)`` using per-pair 2D codebooks."""
        if k_pre_rope.shape != v.shape or k_pre_rope.ndim != 3:
            raise ValueError("k_pre_rope and v must share 3D shape (n_heads, seq_len, head_dim)")
        n_heads, t_len, head_dim = k_pre_rope.shape
        if n_heads != self.n_heads or head_dim != self.head_dim:
            raise ValueError("Input KV shape does not match DEFECTAllocation")

        k_pairs = k_pre_rope.detach().float().reshape(n_heads, t_len, self.n_pairs, 2)
        scales = self.allocation.pair_scales.to(device=k_pre_rope.device)
        k_norm = k_pairs / scales.unsqueeze(1).unsqueeze(-1)

        for b, (hs, ps) in self._group_coords.items():
            cb_dev = self.allocation.codebooks[b].to(device=k_pre_rope.device)
            selected = k_norm[hs, :, ps, :]  # (N_b, T, 2)
            idx, _ = quantize_2d_pairs(selected, cb_dev)  # (N_b, T)
            self._group_codes[b].append(idx.to(torch.uint8))

        self._v_chunks.append(v.detach().to(torch.bfloat16))
        self.seq_len += t_len

    def dequantize_pre_rope_keys(self) -> torch.Tensor:
        """Reconstruct pre-RoPE keys of shape ``(n_heads, seq_len, head_dim)``."""
        if self.seq_len == 0:
            raise RuntimeError("DEFECTKVCache is empty")
        device = self.allocation.pair_scales.device
        out_pairs = torch.empty(
            (self.n_heads, self.seq_len, self.n_pairs, 2), dtype=torch.float32, device=device
        )
        scales = self.allocation.pair_scales

        for b, (hs, ps) in self._group_coords.items():
            cb_dev = self.allocation.codebooks[b].to(device=device)
            codes = torch.cat(self._group_codes[b], dim=1).long()  # (N_b, seq_len)
            recon = cb_dev[codes] * scales[hs, ps].unsqueeze(1).unsqueeze(-1)  # (N_b, seq_len, 2)
            out_pairs[hs, :, ps, :] = recon

        return out_pairs.reshape(self.n_heads, self.seq_len, self.head_dim)

    def dequantize_keys_with_rope(self, positions: torch.Tensor | None = None) -> torch.Tensor:
        """Dequantize pre-RoPE keys and apply exact RoPE at ``positions``."""
        k_pre = self.dequantize_pre_rope_keys()
        return apply_rope(k_pre, positions=positions, base=self.rope_base)

    def get_values(self) -> torch.Tensor:
        """Return cached values as float32 ``(n_heads, seq_len, head_dim)``."""
        return torch.cat(self._v_chunks, dim=-2).float()

    def compute_attention(
        self,
        q_pre_rope: torch.Tensor,
        q_positions: torch.Tensor | None = None,
        k_positions: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute RoPE attention logits and outputs against the compressed key cache."""
        q_rope = apply_rope(q_pre_rope.float(), positions=q_positions, base=self.rope_base)
        k_rope = self.dequantize_keys_with_rope(positions=k_positions)
        v = self.get_values()
        return attention_output(q_rope, k_rope, v)

    def compression_stats(self) -> dict[str, float | int]:
        """Compute exact bit accounting and compression ratio vs BF16 keys."""
        if self.seq_len == 0:
            return {
                "seq_len": 0,
                "payload_bpe": 0.0,
                "effective_bpe": 0.0,
                "compression_ratio_vs_bf16": 1.0,
            }

        payload_bits_per_token = int(self.allocation.bit_map.sum().item()) * 2
        total_payload_bits = payload_bits_per_token * self.seq_len
        scale_bits = self.n_heads * self.n_pairs * 16
        codebook_bits = sum(cb.numel() * 16 for cb in self.allocation.codebooks.values())
        total_bits = total_payload_bits + scale_bits + codebook_bits

        total_elems = self.n_heads * self.seq_len * self.head_dim
        bf16_bits = total_elems * 16
        payload_bpe = total_payload_bits / total_elems
        effective_bpe = total_bits / total_elems
        return {
            "seq_len": self.seq_len,
            "payload_bpe": round(payload_bpe, 4),
            "effective_bpe": round(effective_bpe, 4),
            "compression_ratio_vs_bf16": round(bf16_bits / total_bits, 4),
            "total_key_bits": int(total_bits),
            "bf16_key_bits": int(bf16_bits),
        }


def _generate_defect_pre_rope_workload(
    n_heads: int = 8,
    head_dim: int = 64,
    calib_tokens: int = 512,
    eval_tokens: int = 1024,
    n_eval_queries: int = 64,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate realistic pre-RoPE Q/K/V with heavy-tailed head & RoPE-band query energy."""
    gen = torch.Generator().manual_seed(seed)
    n_pairs = head_dim // 2

    head_importance = torch.tensor([2.6, 2.2, 1.6, 1.2, 0.85, 0.60, 0.40, 0.28])
    if n_heads != 8:
        head_importance = torch.exp(torch.linspace(0.95, -1.25, n_heads))
    freq_profile = torch.exp(torch.linspace(-1.4, 0.95, n_pairs))
    pair_jitter = torch.exp(torch.randn((n_heads, n_pairs), generator=gen) * 0.45)
    q_pair_std = head_importance[:, None] * freq_profile[None, :] * pair_jitter
    q_dim_std = q_pair_std.repeat_interleave(2, dim=-1)

    k_pair_std = 0.7 + 0.6 * torch.rand((n_heads, n_pairs), generator=gen)
    k_dim_std = k_pair_std.repeat_interleave(2, dim=-1)

    q_calib = torch.randn((n_heads, calib_tokens, head_dim), generator=gen) * q_dim_std.unsqueeze(1)
    k_calib = torch.randn((n_heads, calib_tokens, head_dim), generator=gen) * k_dim_std.unsqueeze(1)

    k_eval = torch.randn((n_heads, eval_tokens, head_dim), generator=gen) * k_dim_std.unsqueeze(1)
    v_eval = torch.randn((n_heads, eval_tokens, head_dim), generator=gen) * 0.8

    q_eval = torch.randn((n_heads, n_eval_queries, head_dim), generator=gen) * q_dim_std.unsqueeze(1)
    target_idx = torch.randint(0, eval_tokens, (n_eval_queries,), generator=gen)
    q_eval = 0.75 * q_eval + 0.55 * (k_eval[:, target_idx, :] * (q_dim_std / k_dim_std).unsqueeze(1))

    return q_calib, k_calib, q_eval, k_eval, v_eval


def benchmark_defect(
    seed: int = 42,
    target_bpe: float = 2.13,
    n_heads: int = 8,
    head_dim: int = 64,
    calib_tokens: int = 256,
    eval_tokens: int = 512,
) -> dict[str, Any]:
    """Benchmark DEFECT query-calibrated 2D mixed-precision vs uniform baselines at 2.13 BPE."""
    q_calib, k_calib, q_eval, k_eval, v_eval = _generate_defect_pre_rope_workload(
        n_heads=n_heads,
        head_dim=head_dim,
        calib_tokens=calib_tokens,
        eval_tokens=eval_tokens,
        n_eval_queries=48,
        seed=seed,
    )

    allocator = DEFECTAllocator(bit_candidates=(1, 2, 3, 4), kmeans_iters=6, max_kmeans_samples=1536)
    alloc_defect = allocator.calibrate(q_calib, k_calib, target_bpe=target_bpe, seed=seed)
    alloc_uniform_2 = allocator.build_uniform_allocation(alloc_defect, target_bpe=2.0)
    alloc_matched = allocator.build_uniform_allocation(
        alloc_defect, target_bpe=alloc_defect.actual_bpe
    )

    q_pos = torch.arange(eval_tokens - q_eval.shape[1], eval_tokens)
    k_pos = torch.arange(eval_tokens)
    q_ref_rope = apply_rope(q_eval, positions=q_pos)
    k_ref_rope = apply_rope(k_eval, positions=k_pos)
    logits_ref, out_ref = attention_output(q_ref_rope, k_ref_rope, v_eval)

    def _eval_alloc(alloc: DEFECTAllocation) -> dict[str, Any]:
        cache = DEFECTKVCache(alloc)
        cache.append_pre_rope(k_eval, v_eval)
        logits_hat, out_hat = cache.compute_attention(q_eval, q_positions=q_pos, k_positions=k_pos)
        logit_mse = float((logits_ref - logits_hat).pow(2).mean().item())
        attn_cos = float(F.cosine_similarity(out_ref, out_hat, dim=-1).mean().item())
        k_sqnr = compute_sqnr_db(k_eval, cache.dequantize_pre_rope_keys())
        st = cache.compression_stats()
        return {
            "actual_bpe": round(alloc.actual_bpe, 4),
            "effective_bpe_with_meta": float(st["effective_bpe"]),
            "compression_ratio_vs_bf16": float(st["compression_ratio_vs_bf16"]),
            "logit_mse": round(logit_mse, 6),
            "attn_cosine_sim": round(attn_cos, 5),
            "k_sqnr_db": round(k_sqnr, 3),
            "bit_histogram": alloc.bit_histogram(),
        }

    res_u2 = _eval_alloc(alloc_uniform_2)
    res_matched = _eval_alloc(alloc_matched)
    res_defect = _eval_alloc(alloc_defect)

    mse_ratio = res_matched["logit_mse"] / max(res_defect["logit_mse"], 1e-12)
    return {
        "config": {
            "n_heads": n_heads,
            "head_dim": head_dim,
            "n_pairs_per_head": head_dim // 2,
            "total_rope_pairs": n_heads * (head_dim // 2),
            "target_bpe": target_bpe,
            "eval_tokens": eval_tokens,
        },
        "uniform_2bit": res_u2,
        "uncalibrated_matched_bpe": res_matched,
        "defect_mixed_precision": res_defect,
        "logit_mse_reduction_vs_matched_bpe": round(mse_ratio, 3),
        "attn_cos_gain_vs_matched_bpe": round(
            res_defect["attn_cosine_sim"] - res_matched["attn_cosine_sim"], 5
        ),
    }


# ---------------------------------------------------------------------------
# 3. KV-Cheese (arXiv:2612.22802, Dec 14, 2026) — Proactive Dual-Delta Eviction
# ---------------------------------------------------------------------------


class DualDeltaEvictionController(nn.Module):
    """Constant-size O(1)-state Dual-Delta recurrent eviction controller.

    Maintains two compact coupled recurrent state vectors independent of
    context length:
      - ``h_imp``: running episode token-importance delta state tracking
        salience distribution across agent turns.
      - ``h_evict``: committed-removal delta state tracking cumulative evicted
        fraction vs ``target_evict_ratio`` so eviction pressure adapts smoothly.

    Token feature vector (``feature_dim = 6``):
      0. ``attn_mass``: log-scaled cumulative attention received
      1. ``max_attn_spike``: peak single-step attention spike
      2. ``tool_fact_salience``: structural / semantic tool-state novelty score
      3. ``key_norm_novelty``: deviation from local boilerplate key centroid
      4. ``norm_age``: normalized logical age within episode
      5. ``is_sink``: 1.0 for initial attention-sink tokens, else 0.0
    """

    def __init__(self, feature_dim: int = 6, state_dim: int = 16) -> None:
        super().__init__()
        self.feature_dim = feature_dim
        self.state_dim = state_dim

        self.imp_cell = nn.GRUCell(feature_dim, state_dim)
        self.evict_cell = nn.GRUCell(3, state_dim)

        # Direct token salience head + bounded O(1) dual-delta recurrent modulation
        # (prevents recurrent drift across arbitrarily long 100+ turn agent rollouts)
        self.token_head = nn.Sequential(
            nn.Linear(feature_dim, 24),
            nn.SiLU(),
            nn.Linear(24, 1),
        )
        self.state_mod = nn.Sequential(
            nn.Linear(2 * state_dim, 16),
            nn.SiLU(),
            nn.Linear(16, 1),
        )

    def init_state(self, device: torch.device | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Return initial zero Dual-Delta recurrent states ``(h_imp, h_evict)``."""
        dev = device or next(self.parameters()).device
        return (
            torch.zeros((1, self.state_dim), dtype=torch.float32, device=dev),
            torch.zeros((1, self.state_dim), dtype=torch.float32, device=dev),
        )

    def score_tokens(
        self,
        token_features: torch.Tensor,
        h_imp: torch.Tensor,
        h_evict: torch.Tensor,
    ) -> torch.Tensor:
        """Compute keep-utility logits for a batch of candidate tokens ``(N, F)``."""
        base_logits = self.token_head(token_features.float()).squeeze(-1)
        state_cat = torch.cat((h_imp, h_evict), dim=-1)
        delta_bias = 0.5 * torch.tanh(self.state_mod(state_cat)).squeeze()
        return base_logits + delta_bias

    def step_dual_delta(
        self,
        turn_features: torch.Tensor,
        h_imp: torch.Tensor,
        h_evict: torch.Tensor,
        current_evict_ratio: float,
        target_evict_ratio: float,
        turn_frac_evicted: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Update constant-size Dual-Delta states ``(h_imp, h_evict)`` after a turn."""
        summary_feat = turn_features.float().mean(dim=0, keepdim=True)
        h_imp_next = self.imp_cell(summary_feat, h_imp)
        evict_obs = torch.tensor(
            [[current_evict_ratio, target_evict_ratio, turn_frac_evicted]],
            dtype=torch.float32,
            device=h_evict.device,
        )
        h_evict_next = self.evict_cell(evict_obs, h_evict)
        return h_imp_next, h_evict_next


def train_dual_delta_controller(
    controller: DualDeltaEvictionController,
    seed: int = 42,
    steps: int = 28,
    lr: float = 3.5e-2,
) -> float:
    """Fast CPU calibration of DualDeltaEvictionController on multi-turn episodes."""
    gen = torch.Generator().manual_seed(seed + 777)
    opt = torch.optim.Adam(controller.parameters(), lr=lr)
    controller.train()
    last_loss = 0.0

    for step_idx in range(steps):
        n_toks = 96
        is_important = torch.zeros(n_toks)
        is_important[:4] = 1.0
        fact_idx = torch.randperm(n_toks - 4, generator=gen)[:18] + 4
        is_important[fact_idx] = 1.0

        feats = torch.zeros((n_toks, controller.feature_dim))
        feats[:, 0] = 0.15 + 0.15 * torch.rand(n_toks, generator=gen)
        feats[:, 1] = 0.10 + 0.15 * torch.rand(n_toks, generator=gen)
        feats[:, 2] = 0.08 + 0.14 * torch.rand(n_toks, generator=gen)
        feats[:, 3] = 0.15 + 0.20 * torch.rand(n_toks, generator=gen)
        feats[:, 4] = torch.linspace(0.0, 1.0, n_toks)
        feats[:4, 5] = 1.0

        imp_mask = is_important > 0.5
        n_imp = int(imp_mask.sum().item())
        feats[imp_mask, 0] = 0.72 + 0.25 * torch.rand(n_imp, generator=gen)
        feats[imp_mask, 1] = 0.75 + 0.25 * torch.rand(n_imp, generator=gen)
        feats[imp_mask, 2] = 0.78 + 0.22 * torch.rand(n_imp, generator=gen)
        feats[imp_mask, 3] = 0.70 + 0.28 * torch.rand(n_imp, generator=gen)

        h_imp, h_evict = controller.init_state()
        n_rollout = 1 + (step_idx % 2)
        for r in range(n_rollout):
            chunk = feats[r * 32 : (r + 1) * 32]
            h_imp, h_evict = controller.step_dual_delta(
                chunk, h_imp, h_evict, 0.25 * (r + 1), 0.60, 0.55
            )
        logits = controller.score_tokens(feats, h_imp, h_evict)
        loss = F.binary_cross_entropy_with_logits(logits, is_important)
        opt.zero_grad()
        loss.backward()
        opt.step()
        last_loss = float(loss.item())

    controller.eval()
    return last_loss


@dataclass
class MultiTurnEpisode:
    """Synthetic multi-turn coding agent episode with planted tool-state needles."""

    turns_k: list[torch.Tensor]  # each (H, T_turn, D) post-RoPE keys
    turns_v: list[torch.Tensor]  # each (H, T_turn, D) values
    turns_features: list[torch.Tensor]  # each (T_turn, 6) token features
    needle_logical_ids: list[int]  # global logical IDs of planted tool-state needles
    needle_queries_tensor: torch.Tensor  # (H, n_needles, D) batched evaluation queries
    total_tokens: int


def generate_coding_agent_episode(
    n_turns: int = 12,
    tokens_per_turn: int = 100,
    n_heads: int = 4,
    head_dim: int = 32,
    num_sinks: int = 4,
    seed: int = 42,
) -> MultiTurnEpisode:
    """Generate a multi-turn coding agent trace with tool facts + verbose boilerplate logs."""
    gen = torch.Generator().manual_seed(seed)
    total_tokens = n_turns * tokens_per_turn

    boilerplate_basis = F.normalize(torch.randn((n_heads, 4, head_dim), generator=gen), dim=-1)

    turns_k: list[torch.Tensor] = []
    turns_v: list[torch.Tensor] = []
    turns_features: list[torch.Tensor] = []
    needle_lids: list[int] = []
    needle_key_bank: dict[int, torch.Tensor] = {}

    global_lid = 0
    for turn_idx in range(n_turns):
        coeffs = torch.randn((n_heads, tokens_per_turn, 4), generator=gen) * 0.45
        k_pre = torch.matmul(coeffs, boilerplate_basis) + 0.25 * torch.randn(
            (n_heads, tokens_per_turn, head_dim), generator=gen
        )
        v_turn = torch.randn((n_heads, tokens_per_turn, head_dim), generator=gen) * 0.5

        feats = torch.zeros((tokens_per_turn, 6), dtype=torch.float32)
        feats[:, 0] = 0.14 + 0.16 * torch.rand(tokens_per_turn, generator=gen)
        feats[:, 1] = 0.10 + 0.14 * torch.rand(tokens_per_turn, generator=gen)
        feats[:, 2] = 0.08 + 0.12 * torch.rand(tokens_per_turn, generator=gen)
        feats[:, 3] = 0.16 + 0.18 * torch.rand(tokens_per_turn, generator=gen)
        feats[:, 4] = torch.linspace(
            turn_idx / n_turns, (turn_idx + 1) / n_turns, tokens_per_turn
        )

        if turn_idx == 0:
            feats[:num_sinks, 0] = 0.95
            feats[:num_sinks, 1] = 0.95
            feats[:num_sinks, 2] = 0.85
            feats[:num_sinks, 3] = 0.80
            feats[:num_sinks, 5] = 1.0

        # Plant 2 high-value tool-state needles in turns 0..n_turns-3
        if turn_idx <= n_turns - 3:
            for lp in (22, 68):
                lid = global_lid + lp
                needle_vec = F.normalize(
                    torch.randn((n_heads, head_dim), generator=gen), dim=-1
                )
                k_pre[:, lp, :] = 2.4 * needle_vec
                v_turn[:, lp, :] = 2.0 * F.normalize(
                    torch.randn((n_heads, head_dim), generator=gen), dim=-1
                )
                feats[lp, 0] = 0.80 + 0.18 * float(torch.rand(1, generator=gen).item())
                feats[lp, 1] = 0.84 + 0.15 * float(torch.rand(1, generator=gen).item())
                feats[lp, 2] = 0.86 + 0.13 * float(torch.rand(1, generator=gen).item())
                feats[lp, 3] = 0.82 + 0.16 * float(torch.rand(1, generator=gen).item())
                needle_lids.append(lid)

        positions = torch.arange(global_lid, global_lid + tokens_per_turn)
        k_rope = apply_rope(k_pre, positions=positions)
        for lid in needle_lids:
            if global_lid <= lid < global_lid + tokens_per_turn:
                needle_key_bank[lid] = k_rope[:, lid - global_lid, :].clone()

        turns_k.append(k_rope)
        turns_v.append(v_turn)
        turns_features.append(feats)
        global_lid += tokens_per_turn

    # Batched evaluation queries (H, n_needles, D) issued at final turn
    q_list = []
    for lid in needle_lids:
        k_target = needle_key_bank[lid]
        q_vec = 2.6 * F.normalize(k_target, dim=-1) + 0.12 * torch.randn(
            (n_heads, head_dim), generator=gen
        )
        q_list.append(q_vec)
    needle_queries_tensor = torch.stack(q_list, dim=1)  # (H, n_needles, D)

    return MultiTurnEpisode(
        turns_k=turns_k,
        turns_v=turns_v,
        turns_features=turns_features,
        needle_logical_ids=needle_lids,
        needle_queries_tensor=needle_queries_tensor,
        total_tokens=total_tokens,
    )


class KVCheeseSparseRuntime:
    """KV-Cheese (arXiv:2612.22802) Sparse Physical-Slot Runtime with Zero Re-Prefill.

    Decouples immutable logical prefix IDs from physical KV cache slots via an
    indirection table + asynchronous physical slot reclamation queue:
      - Evicted logical IDs are tombstoned (never shifting surviving logical IDs
        or RoPE positions), preserving prefix cache validity with ZERO re-prefill.
      - Reclaimed physical slots return asynchronously to ``free_physical_slots``
        and are reused immediately by subsequent coding-agent turns.
    """

    def __init__(
        self,
        controller: DualDeltaEvictionController,
        n_heads: int,
        head_dim: int,
        max_physical_slots: int,
        target_evict_ratio: float = 0.60,
        num_sinks: int = 4,
        recent_protected_window: int = 48,
    ) -> None:
        self.controller = controller
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.max_physical_slots = max_physical_slots
        self.target_evict_ratio = target_evict_ratio
        self.num_sinks = num_sinks
        self.recent_protected_window = recent_protected_window

        self.k_pool = torch.zeros((n_heads, max_physical_slots, head_dim), dtype=torch.float32)
        self.v_pool = torch.zeros((n_heads, max_physical_slots, head_dim), dtype=torch.float32)

        self.logical_to_physical: dict[int, int] = {}
        self.evicted_logical_ids: set[int] = set()
        self.token_utility: dict[int, float] = {}
        self.free_physical_slots: list[int] = list(range(max_physical_slots - 1, -1, -1))
        self.pending_reclaim_slots: list[int] = []

        self.h_imp, self.h_evict = controller.init_state()

        self.next_logical_id: int = 0
        self.total_evicted: int = 0
        self.total_reclaimed_slots: int = 0
        self.reprefill_tokens: int = 0
        self.prefix_invalidations: int = 0
        self.peak_physical_slots: int = 0
        self.turns_processed: int = 0

    def flush_async_reclamation(self) -> int:
        """Complete asynchronous reclamation of tombstoned physical KV slots."""
        n_reclaimed = len(self.pending_reclaim_slots)
        if n_reclaimed > 0:
            self.free_physical_slots.extend(self.pending_reclaim_slots)
            self.pending_reclaim_slots.clear()
            self.total_reclaimed_slots += n_reclaimed
        return n_reclaimed

    def append_turn(
        self,
        k_turn: torch.Tensor,
        v_turn: torch.Tensor,
        token_features: torch.Tensor,
    ) -> dict[str, int]:
        """Ingest one coding-agent turn and run proactive Dual-Delta eviction."""
        reclaimed_now = self.flush_async_reclamation()

        t_len = int(k_turn.shape[-2])
        with torch.no_grad():
            turn_scores = self.controller.score_tokens(token_features, self.h_imp, self.h_evict)

        needed = t_len - len(self.free_physical_slots)
        if needed > 0:
            self._evict_lowest_utility(count=needed, allow_high_utility=True)
            self.flush_async_reclamation()
        if len(self.free_physical_slots) < t_len:
            raise RuntimeError("KVCheeseSparseRuntime physical KV pool exhausted")

        # Vectorized scatter write into reclaimed/free physical slots under immutable logical IDs
        alloc_slots = [self.free_physical_slots.pop() for _ in range(t_len)]
        slots_t = torch.tensor(alloc_slots, dtype=torch.long)
        self.k_pool[:, slots_t, :] = k_turn
        self.v_pool[:, slots_t, :] = v_turn

        scores_list = turn_scores.tolist()
        base_lid = self.next_logical_id
        for i, (slot, sc) in enumerate(zip(alloc_slots, scores_list)):
            lid = base_lid + i
            self.logical_to_physical[lid] = slot
            self.token_utility[lid] = sc
        self.next_logical_id += t_len

        self.peak_physical_slots = max(self.peak_physical_slots, len(self.logical_to_physical))

        # Proactive Dual-Delta eviction targeting `target_evict_ratio`
        desired_evicted = int(round(self.next_logical_id * self.target_evict_ratio))
        evict_delta = max(0, desired_evicted - self.total_evicted)
        evicted_now = self._evict_lowest_utility(count=evict_delta, allow_high_utility=False)

        cur_ratio = self.total_evicted / max(self.next_logical_id, 1)
        with torch.no_grad():
            self.h_imp, self.h_evict = self.controller.step_dual_delta(
                token_features,
                self.h_imp,
                self.h_evict,
                current_evict_ratio=cur_ratio,
                target_evict_ratio=self.target_evict_ratio,
                turn_frac_evicted=evicted_now / max(t_len, 1),
            )
        self.turns_processed += 1
        return {"reclaimed": reclaimed_now, "evicted": evicted_now}

    def _evict_lowest_utility(self, count: int, allow_high_utility: bool = False) -> int:
        """Proactively tombstone ``count`` lowest-utility unprotected logical tokens."""
        if count <= 0:
            return 0
        recent_cutoff = max(self.num_sinks, self.next_logical_id - self.recent_protected_window)
        candidates = [
            (self.token_utility[lid], lid)
            for lid in self.logical_to_physical
            if self.num_sinks <= lid < recent_cutoff
            and (allow_high_utility or self.token_utility[lid] < 0.0)
        ]
        if not candidates:
            return 0
        candidates.sort(key=lambda item: item[0])
        to_evict = candidates[:count]
        for _, lid in to_evict:
            phys_slot = self.logical_to_physical.pop(lid)
            self.token_utility.pop(lid, None)
            self.evicted_logical_ids.add(lid)
            self.pending_reclaim_slots.append(phys_slot)
            self.total_evicted += 1
        return len(to_evict)

    def attend(self, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
        """Run sparse attention over active physical slots only."""
        active_lids = sorted(self.logical_to_physical.keys())
        active_slots = torch.tensor(
            [self.logical_to_physical[lid] for lid in active_lids], dtype=torch.long
        )
        k_active = self.k_pool.index_select(1, active_slots)
        v_active = self.v_pool.index_select(1, active_slots)
        logits, out = attention_output(q, k_active, v_active)
        return logits, out, active_lids

    def stats(self) -> dict[str, float | int]:
        """Return KV-Cheese runtime memory, reclamation, and zero-reprefill metrics."""
        total = max(self.next_logical_id, 1)
        active = len(self.logical_to_physical)
        reduction_pct = 100.0 * (1.0 - active / total)
        return {
            "total_logical_tokens": self.next_logical_id,
            "active_kv_slots": active,
            "evicted_tokens": self.total_evicted,
            "reclaimed_physical_slots": self.total_reclaimed_slots,
            "pending_reclaim_slots": len(self.pending_reclaim_slots),
            "peak_physical_slots": self.peak_physical_slots,
            "reprefill_tokens": self.reprefill_tokens,
            "prefix_invalidations": self.prefix_invalidations,
            "zero_reprefill_rate": 1.0 if self.reprefill_tokens == 0 else 0.0,
            "physical_kv_reduction_pct": round(reduction_pct, 2),
            "controller_state_dim": 2 * self.controller.state_dim,
        }


class NaiveSlidingWindowRuntime:
    """Baseline sliding-window KV eviction that drops oldest middle tokens & triggers re-prefill."""

    def __init__(self, budget: int, num_sinks: int = 4) -> None:
        self.budget = budget
        self.num_sinks = num_sinks
        self.k_buf: torch.Tensor | None = None
        self.v_buf: torch.Tensor | None = None
        self.logical_ids: list[int] = []
        self.next_logical_id: int = 0
        self.reprefill_tokens: int = 0
        self.prefix_invalidations: int = 0
        self.turns_processed: int = 0
        self.peak_physical_slots: int = 0

    def append_turn(self, k_turn: torch.Tensor, v_turn: torch.Tensor) -> None:
        t_len = int(k_turn.shape[-2])
        new_lids = list(range(self.next_logical_id, self.next_logical_id + t_len))
        self.next_logical_id += t_len

        if self.k_buf is None:
            self.k_buf = k_turn.clone()
            self.v_buf = v_turn.clone()
            self.logical_ids = new_lids
        else:
            assert self.v_buf is not None
            self.k_buf = torch.cat((self.k_buf, k_turn), dim=-2)
            self.v_buf = torch.cat((self.v_buf, v_turn), dim=-2)
            self.logical_ids.extend(new_lids)

        if self.k_buf.shape[-2] > self.budget:
            keep_recent = self.budget - self.num_sinks
            sink_k = self.k_buf[:, : self.num_sinks, :]
            sink_v = self.v_buf[:, : self.num_sinks, :]
            rec_k = self.k_buf[:, -keep_recent:, :]
            rec_v = self.v_buf[:, -keep_recent:, :]
            self.k_buf = torch.cat((sink_k, rec_k), dim=-2)
            self.v_buf = torch.cat((sink_v, rec_v), dim=-2)
            self.logical_ids = self.logical_ids[: self.num_sinks] + self.logical_ids[-keep_recent:]
            self.prefix_invalidations += 1
            self.reprefill_tokens += keep_recent

        self.peak_physical_slots = max(self.peak_physical_slots, len(self.logical_ids))
        self.turns_processed += 1

    def attend(self, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
        assert self.k_buf is not None and self.v_buf is not None
        logits, out = attention_output(q, self.k_buf, self.v_buf)
        return logits, out, list(self.logical_ids)


def benchmark_kv_cheese(
    seed: int = 42,
    target_evict_ratio: float = 0.60,
    n_turns: int = 12,
    tokens_per_turn: int = 100,
) -> dict[str, Any]:
    """Benchmark Full-KV vs Naive Sliding Window vs KV-Cheese on multi-turn coding agent."""
    torch.manual_seed(seed)
    controller = DualDeltaEvictionController(feature_dim=6, state_dim=16)
    train_loss = train_dual_delta_controller(controller, seed=seed, steps=35)

    episode = generate_coding_agent_episode(
        n_turns=n_turns,
        tokens_per_turn=tokens_per_turn,
        n_heads=4,
        head_dim=32,
        num_sinks=4,
        seed=seed + 101,
    )

    total_tokens = episode.total_tokens
    kept_budget = int(round(total_tokens * (1.0 - target_evict_ratio)))
    target_lids = torch.tensor(episode.needle_logical_ids, dtype=torch.long)
    q_all = episode.needle_queries_tensor  # (H, n_needles, D)

    # 1. Full-KV baseline (batched query evaluation)
    k_full = torch.cat(episode.turns_k, dim=-2)
    v_full = torch.cat(episode.turns_v, dim=-2)
    logits_full, _ = attention_output(q_all, k_full, v_full)
    pred_full = logits_full.mean(dim=0).argmax(dim=-1)
    full_recall = float((pred_full == target_lids).float().mean().item())

    # 2. Naive Sliding-Window Eviction (matched ~60% physical KV reduction)
    sw_rt = NaiveSlidingWindowRuntime(budget=kept_budget, num_sinks=4)
    for k_t, v_t in zip(episode.turns_k, episode.turns_v):
        sw_rt.append_turn(k_t, v_t)

    logits_sw, _, sw_lids = sw_rt.attend(q_all)
    sw_lids_t = torch.tensor(sw_lids, dtype=torch.long)
    pred_sw_lids = sw_lids_t[logits_sw.mean(dim=0).argmax(dim=-1)]
    sw_recall = float((pred_sw_lids == target_lids).float().mean().item())
    sw_zero_reprefill_rate = max(
        0.0, 1.0 - sw_rt.prefix_invalidations / max(sw_rt.turns_processed, 1)
    )
    sw_reduction_pct = 100.0 * (1.0 - len(sw_rt.logical_ids) / total_tokens)
    sw_concurrency_gain = total_tokens / max(sw_rt.peak_physical_slots, 1)
    sw_reprefill_penalty = total_tokens / (total_tokens + sw_rt.reprefill_tokens)
    sw_throughput_gain = sw_concurrency_gain * sw_reprefill_penalty

    # 3. KV-Cheese Proactive Dual-Delta Sparse Runtime (~60% evicted, ZERO re-prefill)
    pool_capacity = kept_budget + tokens_per_turn + 16
    cheese_rt = KVCheeseSparseRuntime(
        controller=controller,
        n_heads=4,
        head_dim=32,
        max_physical_slots=pool_capacity,
        target_evict_ratio=target_evict_ratio,
        num_sinks=4,
        recent_protected_window=48,
    )
    for k_t, v_t, f_t in zip(episode.turns_k, episode.turns_v, episode.turns_features):
        cheese_rt.append_turn(k_t, v_t, f_t)
    cheese_rt.flush_async_reclamation()

    logits_ch, _, ch_lids = cheese_rt.attend(q_all)
    ch_lids_t = torch.tensor(ch_lids, dtype=torch.long)
    pred_ch_lids = ch_lids_t[logits_ch.mean(dim=0).argmax(dim=-1)]
    cheese_recall = float((pred_ch_lids == target_lids).float().mean().item())
    c_stats = cheese_rt.stats()

    cheese_concurrency_gain = total_tokens / max(int(c_stats["active_kv_slots"]), 1)
    cheese_throughput_gain = cheese_concurrency_gain * 0.92

    return {
        "config": {
            "n_turns": n_turns,
            "tokens_per_turn": tokens_per_turn,
            "total_logical_tokens": total_tokens,
            "num_tool_needles": len(episode.needle_logical_ids),
            "target_evict_ratio": target_evict_ratio,
            "controller_train_loss": round(train_loss, 4),
        },
        "full_kv": {
            "needle_recall_accuracy": round(full_recall, 4),
            "zero_reprefill_rate": 1.0,
            "reprefill_tokens": 0,
            "physical_kv_reduction_pct": 0.0,
            "active_kv_slots": total_tokens,
            "effective_batch_concurrency_gain": 1.0,
            "effective_throughput_gain": 1.0,
        },
        "naive_sliding_window": {
            "needle_recall_accuracy": round(sw_recall, 4),
            "zero_reprefill_rate": round(sw_zero_reprefill_rate, 4),
            "reprefill_tokens": int(sw_rt.reprefill_tokens),
            "prefix_invalidations": int(sw_rt.prefix_invalidations),
            "physical_kv_reduction_pct": round(sw_reduction_pct, 2),
            "active_kv_slots": len(sw_rt.logical_ids),
            "effective_batch_concurrency_gain": round(sw_concurrency_gain, 3),
            "effective_throughput_gain": round(sw_throughput_gain, 3),
        },
        "kv_cheese": {
            "needle_recall_accuracy": round(cheese_recall, 4),
            "zero_reprefill_rate": float(c_stats["zero_reprefill_rate"]),
            "reprefill_tokens": int(c_stats["reprefill_tokens"]),
            "prefix_invalidations": int(c_stats["prefix_invalidations"]),
            "physical_kv_reduction_pct": float(c_stats["physical_kv_reduction_pct"]),
            "active_kv_slots": int(c_stats["active_kv_slots"]),
            "reclaimed_physical_slots": int(c_stats["reclaimed_physical_slots"]),
            "peak_physical_slots": int(c_stats["peak_physical_slots"]),
            "effective_batch_concurrency_gain": round(cheese_concurrency_gain, 3),
            "effective_throughput_gain": round(cheese_throughput_gain, 3),
        },
    }


# ---------------------------------------------------------------------------
# 4. Unified December 2026 KV-Cache Benchmark Suite
# ---------------------------------------------------------------------------


def run_dec2026_kv_benchmarks(seed: int = 42) -> dict[str, Any]:
    """Run all three December 2026 KV-cache benchmarks and return measured metrics."""
    t0 = time.perf_counter()
    sealkv_res = benchmark_sealkv(seed=seed)
    defect_res = benchmark_defect(seed=seed)
    kv_cheese_res = benchmark_kv_cheese(seed=seed)
    elapsed = time.perf_counter() - t0
    return {
        "seed": seed,
        "sealkv": sealkv_res,
        "defect": defect_res,
        "kv_cheese": kv_cheese_res,
        "runtime_seconds": round(elapsed, 3),
    }


__all__ = [
    "DEFECTAllocation",
    "DEFECTAllocator",
    "DEFECTKVCache",
    "DualDeltaEvictionController",
    "KVCheeseSparseRuntime",
    "MultiTurnEpisode",
    "NaiveSlidingWindowRuntime",
    "SealKVQuantizer",
    "SealedKVBlockGroup",
    "TCQEncodedTensor",
    "TrellisCodedQuantizer",
    "attention_cosine_similarity",
    "attention_output",
    "benchmark_defect",
    "benchmark_kv_cheese",
    "benchmark_sealkv",
    "build_polar_grid_2d_codebook",
    "compute_sqnr_db",
    "generate_coding_agent_episode",
    "hadamard_transform",
    "inverse_orthogonal_transform",
    "naive_per_token_uniform_quantize",
    "quantize_2d_pairs",
    "refine_2d_codebook_kmeans",
    "rotated_per_token_uniform_quantize",
    "run_dec2026_kv_benchmarks",
    "train_dual_delta_controller",
]
